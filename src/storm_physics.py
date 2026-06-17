"""
ENGINEERING AN IMPROVEMENT (not reproduction): physics-informed storm drivers.
Hypothesis: storm-time density failure comes from (1) using crude ap instead of the
solar-wind COUPLING function (Joule heating), and (2) ignoring the delayed/damped
dynamical response. Fix: proper clock-angle coupling (merging E-field, Newell dPhi/dt)
+ exponential leaky-integrator accumulators (several response timescales tau).
Test: does BASE+PHYSICS beat BASE on STORM-time density specification? (multi-mission, OOS)
"""
import os, warnings
import numpy as np, pandas as pd
from scipy.signal import lfilter
warnings.filterwarnings("ignore")
ROOT=r"C:\Users\Kemal\Desktop\storm-ai-nowcast"; DATA=os.path.join(ROOT,"data")
import lightgbm as lgb
rmse=lambda a,b: float(np.sqrt(np.mean((a-b)**2)))

print("[1] load density cache"); df=pd.read_parquet(os.path.join(DATA,"features_all.parquet"))
df["datetime"]=pd.to_datetime(df["datetime"],utc=True)

print("[2] OMNI coupling inputs (By,Bz,V)")
from hapiclient import hapi
data,_=hapi('https://cdaweb.gsfc.nasa.gov/hapi','OMNI2_H0_MRG1HR','BY_GSM1800,BZ_GSM1800,V1800','2000-01-01T00:00:00','2026-06-01T00:00:00')
o=pd.DataFrame({k:np.asarray(data[k],float) for k in ['BY_GSM1800','BZ_GSM1800','V1800']})
o["t"]=pd.to_datetime(np.asarray(data['Time']).astype(str),utc=True)
for k,v in {'BY_GSM1800':999.,'BZ_GSM1800':999.,'V1800':9999.}.items(): o.loc[o[k].abs()>=v,k]=np.nan
o=o.sort_values("t").set_index("t").interpolate(method="time",limit=72).ffill().bfill()

print("[3] coupling functions + dynamical accumulators")
By=o["BY_GSM1800"].values; Bz=o["BZ_GSM1800"].values; V=o["V1800"].values
BT=np.sqrt(By**2+Bz**2); theta=np.arctan2(By,Bz); sh=np.abs(np.sin(theta/2))
o["Em"]=V*BT*sh**2/1000.0                                   # merging E-field
o["Newell"]=(V**(4/3))*(BT**(2/3))*(sh**(8/3))             # Newell dPhi/dt coupling
def accum(x,tau):
    a=np.exp(-1.0/tau); return lfilter([1-a],[1,-a],np.nan_to_num(x))
TAUS=[3,6,12,24]
for tau in TAUS:
    o[f"Em_t{tau}"]=accum(o["Em"].values,tau); o[f"New_t{tau}"]=accum(o["Newell"].values,tau)
o=o.reset_index()
cpl=["Em","Newell"]+[f"Em_t{t}" for t in TAUS]+[f"New_t{t}" for t in TAUS]

print("[4] merge coupling (concurrent) + features")
df=pd.merge_asof(df.sort_values("datetime"),o[["t"]+cpl].sort_values("t"),left_on="datetime",right_on="t",direction="backward")
doy=df["datetime"].dt.dayofyear.values
df["alt_km"]=df["alt_m"]/1000
df["doy_sin"]=np.sin(2*np.pi*doy/365.25); df["doy_cos"]=np.cos(2*np.pi*doy/365.25)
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
BASE=GEO+SW+STORM

yr=df["datetime"].dt.year; tr=df[yr<=2021]; te=df[(yr>=2022)&(df["sat"]=="SWARMA")]
print(f"  train={len(tr):,} test={len(te):,}")
st=te["DST1800"].values<=-50; sst=te["DST1800"].values<=-100
P=dict(n_estimators=1200,learning_rate=0.03,num_leaves=128,subsample=0.8,colsample_bytree=0.8,min_child_samples=80,n_jobs=-1,verbose=-1)
def run(feats,label):
    m=lgb.LGBMRegressor(**P).fit(tr[feats],(tr["y"]-tr["ym"]).values)
    pred=te["ym"].values+m.predict(te[feats]); yt=te["y"].values
    rm=rmse(te["ym"].values,yt)
    sk=lambda mask: 1-rmse(pred[mask],yt[mask])/rmse(te["ym"].values[mask],yt[mask])
    print(f"  {label:20s} all {1-rmse(pred,yt)/rm:+.3f} | STORM {sk(st):+.3f} | STRONG {sk(sst):+.3f}")
    return m
print("\n==== STORM-TIME density specification: physics improvement? ====")
mB=run(BASE,"BASE (my drivers)")
mP=run(BASE+cpl,"BASE + PHYSICS")
imp=sorted(zip(BASE+cpl,mP.feature_importances_),key=lambda x:-x[1])
print("  top physics feats:", [(k,int(v)) for k,v in imp if k in cpl][:6])
print("  (positive STORM delta => the coupling physics genuinely helps)")
