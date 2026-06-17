"""
Final model + publication figures + headline metrics for the writeup/repo.
Density SPECIFICATION (estimate given observed drivers), multi-mission, strict OOS.
"""
import os, warnings
import numpy as np, pandas as pd
from scipy.signal import lfilter
warnings.filterwarnings("ignore")
ROOT=r"C:\Users\Kemal\Desktop\storm-ai-nowcast"; DATA=os.path.join(ROOT,"data")
FIG=os.path.join(ROOT,"repo","figures"); os.makedirs(FIG,exist_ok=True)
import lightgbm as lgb
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rmse=lambda a,b: float(np.sqrt(np.mean((a-b)**2)))

df=pd.read_parquet(os.path.join(DATA,"features_all.parquet")); df["datetime"]=pd.to_datetime(df["datetime"],utc=True)
from hapiclient import hapi
d,_=hapi('https://cdaweb.gsfc.nasa.gov/hapi','OMNI2_H0_MRG1HR','BY_GSM1800,BZ_GSM1800,V1800','2000-01-01T00:00:00','2026-06-01T00:00:00')
o=pd.DataFrame({k:np.asarray(d[k],float) for k in ['BY_GSM1800','BZ_GSM1800','V1800']}); o["t"]=pd.to_datetime(np.asarray(d['Time']).astype(str),utc=True)
for k,v in {'BY_GSM1800':999.,'BZ_GSM1800':999.,'V1800':9999.}.items(): o.loc[o[k].abs()>=v,k]=np.nan
o=o.sort_values("t").set_index("t").interpolate(method="time",limit=72).ffill().bfill()
By,Bz,V=o["BY_GSM1800"].values,o["BZ_GSM1800"].values,o["V1800"].values
BT=np.sqrt(By**2+Bz**2); sh=np.abs(np.sin(np.arctan2(By,Bz)/2))
o["Em"]=V*BT*sh**2/1000.0; o["Newell"]=(V**(4/3))*(BT**(2/3))*(sh**(8/3))
acc=lambda x,tau:(lambda a:lfilter([1-a],[1,-a],np.nan_to_num(x)))(np.exp(-1/tau))
TAUS=[3,6,12,24]
for t in TAUS: o[f"Em_t{t}"]=acc(o["Em"].values,t); o[f"New_t{t}"]=acc(o["Newell"].values,t)
cpl=["Em","Newell"]+[f"Em_t{t}" for t in TAUS]+[f"New_t{t}" for t in TAUS]
df=pd.merge_asof(df.sort_values("datetime"),o.reset_index()[["t"]+cpl].sort_values("t"),left_on="datetime",right_on="t",direction="backward")
doy=df["datetime"].dt.dayofyear.values
df["alt_km"]=df["alt_m"]/1000
for c,f in [("doy_sin",np.sin),("doy_cos",np.cos)]: df[c]=f(2*np.pi*doy/365.25)
df["lst_sin"]=np.sin(2*np.pi*df["lst"]/24); df["lst_cos"]=np.cos(2*np.pi*df["lst"]/24)
df["lon_sin"]=np.sin(np.radians(df["lon"])); df["lon_cos"]=np.cos(np.radians(df["lon"]))
df["arglat_sin"]=np.sin(np.radians(df["arglat"])); df["arglat_cos"]=np.cos(np.radians(df["arglat"]))
SATS=["CHAMP","GRACE","GRACEFO","SWARMA"]
for s in SATS: df[f"is_{s}"]=(df["sat"]==s).astype(int)
df["y"]=np.log10(df["dens"]); df["ym"]=np.log10(df["msis"])
df=df.dropna(subset=["y","ym"]+cpl)
GEO=["alt_km","lat","doy_sin","doy_cos","lst_sin","lst_cos","lon_sin","lon_cos","arglat_sin","arglat_cos"]+[f"is_{s}" for s in SATS]
SW=["f107","f107a","ap0","ap1","ap2","ap3","ap4","ap5","ap6"]
STORM=["DST1800","BZ_GSM1800","V1800","N1800","E1800","AE1800","EY","DST_min24","AE_mean6","EY_mean6"]
FEATS=GEO+SW+STORM+cpl
yr=df["datetime"].dt.year; tr=df[yr<=2021]; te=df[(yr>=2022)&(df["sat"]=="SWARMA")].copy()
m=lgb.LGBMRegressor(n_estimators=1400,learning_rate=0.03,num_leaves=128,subsample=0.8,colsample_bytree=0.8,min_child_samples=80,n_jobs=-1,verbose=-1).fit(tr[FEATS],(tr["y"]-tr["ym"]).values)
te["pred"]=te["ym"].values+m.predict(te[FEATS]); yt=te["y"].values; ymv=te["ym"].values
sk=lambda M:1-rmse(te["pred"].values[M],yt[M])/rmse(ymv[M],yt[M])
allm=np.ones(len(te),bool); st=te["DST1800"].values<=-50; sst=te["DST1800"].values<=-100
print("==== HEADLINE (density specification, strict OOS Swarm-A 2022-2024) ====")
print(f"  overall {sk(allm)*100:+.1f}%  | storm(Dst<=-50) {sk(st)*100:+.1f}%  | strong(Dst<=-100) {sk(sst)*100:+.1f}%  | n_test={len(te):,}")

# Fig 1: Gannon May 2024 daily-mean
te["day"]=te["datetime"].dt.floor("D")
g=te[(te["datetime"]>="2024-05-06")&(te["datetime"]<"2024-05-16")].groupby("day").agg(t=("y","mean"),mm=("ym","mean"),pp=("pred","mean"))
plt.figure(figsize=(9,4.2))
plt.plot(g.index,10**g["t"],"o-",label="Swarm-A measured",lw=2)
plt.plot(g.index,10**g["mm"],"s--",label="NRLMSIS",alpha=.8)
plt.plot(g.index,10**g["pp"],"^--",label="Our model",alpha=.8)
plt.ylabel("orbit-mean density [kg/m^3]"); plt.title("May 2024 Gannon superstorm (held-out)"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIG,"fig1_gannon.png"),dpi=130); plt.close()

# Fig 2: per-storm skill
s=te[te["DST1800"]<=-50].sort_values("datetime"); newe=s["datetime"].diff().dt.total_seconds().fillna(1e9)>2*86400
s=s.assign(ep=newe.cumsum()); rows=[]
for ep,gg in s.groupby("ep"):
    if len(gg)<200: continue
    rows.append((gg["datetime"].min().date(),float(gg["DST1800"].min()),1-rmse(gg["pred"],gg["y"])/rmse(gg["ym"],gg["y"])))
rows=sorted(rows,key=lambda x:x[1]); lab=[f"{d}\nDst{int(dm)}" for d,dm,_ in rows]; val=[k*100 for _,_,k in rows]
plt.figure(figsize=(11,4)); c=["#2a9d8f" if v>0 else "#e76f51" for v in val]
plt.bar(range(len(val)),val,color=c); plt.axhline(0,color="k",lw=.8)
plt.xticks(range(len(val)),lab,fontsize=7,rotation=0); plt.ylabel("skill vs NRLMSIS [%]")
plt.title(f"Per-storm density-specification skill, held-out 2022-2024 ({sum(v>0 for v in val)}/{len(val)} improved)")
plt.tight_layout(); plt.savefig(os.path.join(FIG,"fig2_perstorm.png"),dpi=130); plt.close()

# Fig 3: coupling timescale (physics feature importance)
imp=dict(zip(FEATS,m.feature_importances_)); ph=[(k,imp[k]) for k in cpl]
ph=sorted(ph,key=lambda x:-x[1])
plt.figure(figsize=(8,4)); plt.barh([k for k,_ in ph][::-1],[v for _,v in ph][::-1],color="#264653")
plt.xlabel("LightGBM importance"); plt.title("Physics drivers: 12-24h coupling accumulators dominate"); plt.tight_layout()
plt.savefig(os.path.join(FIG,"fig3_timescale.png"),dpi=130); plt.close()
print("  saved 3 figures ->", FIG)
print("  per-storm improved:", sum(v>0 for v in val), "/", len(val))
