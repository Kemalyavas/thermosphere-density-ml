"""
MAX BUILD - data preparation + feature/baseline cache (run once).
Loads ALL 6 missions (CHAMP, GRACE-A, GRACE-FO, GOCE, Swarm A/B/C), merges OMNI drivers
(causal, backward), 60-day history, NRLMSIS baseline -> caches to features_all.parquet.
Robust loader: POD products = 9 cols; ACC products >=11 cols (uses col9 density + col11 flag==0).
"""
import glob, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT=r"C:\Users\Kemal\Desktop\storm-ai-nowcast"; DATA=os.path.join(ROOT,"data"); STEP=30

SATS={"champ":[("CHAMP","CH_DNS_")],
      "grace":[("GRACE","GA_DNS_")],
      "gracefo":[("GRACEFO","GC_DNS_")],
      "goce":[("GOCE","GO_DNS_")],
      "swarm":[("SWARMA","SA_DNS_"),("SWARMB","SB_DNS_"),("SWARMC","SC_DNS_")]}

def load_one(path,sat):
    raw=pd.read_csv(path,sep=r"\s+",comment="#",header=None)
    if raw.shape[1]<9: return None
    d=pd.DataFrame({"date":raw[0].astype(str),"time":raw[1].astype(str),"alt_m":raw[3],
                    "lon":raw[4],"lat":raw[5],"lst":raw[6],"arglat":raw[7],"dens":raw[8]})
    if raw.shape[1]>=11:                     # ACC missions carry a quality flag at col index 10
        d=d[pd.to_numeric(raw[10],errors="coerce")==0]
    d=d.iloc[::STEP].copy(); d["sat"]=sat
    return d

def load_all():
    fr=[]
    for sub,lst in SATS.items():
        for sat,pre in lst:
            for f in sorted(glob.glob(os.path.join(DATA,sub,pre+"*.txt"))):
                try:
                    x=load_one(f,sat)
                    if x is not None and len(x): fr.append(x)
                except Exception as e:
                    print("  skip",os.path.basename(f),repr(e))
    df=pd.concat(fr,ignore_index=True)
    df["datetime"]=pd.to_datetime(df["date"]+" "+df["time"],utc=True,errors="coerce")
    df=df.dropna(subset=["datetime","dens"])
    df=df[(df["dens"]>0)&(df["dens"]<1e-8)]
    return df.sort_values("datetime").reset_index(drop=True)

def fetch_omni(t0,t1):
    from hapiclient import hapi
    p='BZ_GSM1800,N1800,V1800,E1800,F10_INDEX1800,KP1800,DST1800,AE1800'
    data,_=hapi('https://cdaweb.gsfc.nasa.gov/hapi','OMNI2_H0_MRG1HR',p,t0,t1)
    o=pd.DataFrame({k:np.asarray(data[k],float) for k in ['BZ_GSM1800','N1800','V1800','E1800','DST1800','AE1800','KP1800','F10_INDEX1800']})
    o["t"]=pd.to_datetime(np.asarray(data['Time']).astype(str),utc=True,errors="coerce")
    for k,v in {'BZ_GSM1800':999.,'N1800':999.,'V1800':9999.,'E1800':999.,'DST1800':99990.,'AE1800':9990.,'KP1800':99.,'F10_INDEX1800':999.}.items():
        o.loc[o[k].abs()>=v,k]=np.nan
    o=o.sort_values("t").set_index("t").interpolate(method="time",limit=72).ffill().bfill()
    o["EY"]=-(o["V1800"]*o["BZ_GSM1800"])/1000.0
    o["DST_min24"]=o["DST1800"].rolling("24h").min()
    o["AE_mean6"]=o["AE1800"].rolling("6h").mean()
    o["EY_mean6"]=o["EY"].rolling("6h").mean()
    o["F107_60mean"]=o["F10_INDEX1800"].rolling("60D").mean()
    o["F107_trend"]=o["F10_INDEX1800"]-o["F10_INDEX1800"].shift(60*24)
    o["KP_60mean"]=o["KP1800"].rolling("60D").mean()
    o["DST_60min"]=o["DST1800"].rolling("60D").min()
    return o.reset_index()

def main():
    print("[1] loading all missions ...")
    df=load_all()
    rep=df.groupby("sat").agg(n=("dens","size"),dens_med=("dens","median"),
                              alt_km_med=("alt_m",lambda s:np.median(s)/1000),
                              t0=("datetime","min"),t1=("datetime","max"))
    print(rep); print("  TOTAL rows:",len(df))
    print("[2] OMNI drivers (2000-2026) ...")
    o=fetch_omni("2000-01-01T00:00:00","2026-06-01T00:00:00")
    o.to_parquet(os.path.join(DATA,"omni_all.parquet"),index=False)
    df=pd.merge_asof(df.sort_values("datetime"),o.sort_values("t"),left_on="datetime",right_on="t",direction="backward")
    print("[3] NRLMSIS baseline ...")
    from pymsis import utils, calculate
    dts=df["datetime"].dt.tz_convert(None).values.astype("datetime64[s]")
    f107,f107a,ap=utils.get_f107_ap(dts); ap=np.asarray(ap)
    df["f107"]=np.ravel(f107); df["f107a"]=np.ravel(f107a)
    for i in range(7): df[f"ap{i}"]=ap[:,i]
    dns=df["datetime"].dt.tz_convert(None).values.astype("datetime64[ns]")
    df["msis"]=np.asarray(calculate(dns,df["lon"].values,df["lat"].values,(df["alt_m"]/1000).values))[...,0]
    df=df[df["msis"]>0].reset_index(drop=True)
    out=os.path.join(DATA,"features_all.parquet")
    df.to_parquet(out,index=False)
    print("[4] saved",out," rows:",len(df)," cols:",df.shape[1])

if __name__=="__main__":
    main()
