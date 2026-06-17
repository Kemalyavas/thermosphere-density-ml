"""
MAX BUILD - modeling + evaluation (reads features_all.parquet + omni_all.parquet).
Two products, reported separately and honestly (strict, causal, per-storm):
  NOWCAST  : density at t from drivers at t (real-time specification / assimilation).
  FORECAST : 3-day-ahead daily-mean density from ONLY info at t0=target-72h
             (60-day causal history + current-state anchor + persisted drivers).
Train = ALL missions before 2022; Test = Swarm A/B/C 2022-2026 (incl. May-2024 Gannon).
skill = 1 - ML_RMSE/NRLMSIS_RMSE (log10). general vs STORM (Dst<=-50) separate.
"""
import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT=r"C:\Users\Kemal\Desktop\storm-ai-nowcast"; DATA=os.path.join(ROOT,"data")
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

SATLIST=["CHAMP","GRACE","GRACEFO","GOCE","SWARMA","SWARMB","SWARMC"]
GEO=["alt_km","lat","doy_sin","doy_cos","lst_sin","lst_cos","lon_sin","lon_cos","arglat_sin","arglat_cos"]+[f"is_{s}" for s in SATLIST]
SW=["f107","f107a","ap0","ap1","ap2","ap3","ap4","ap5","ap6"]
STORM=["DST1800","BZ_GSM1800","V1800","N1800","E1800","AE1800","EY","DST_min24","AE_mean6","EY_mean6"]
HIST=["F107_60mean","F107_trend","KP_60mean","DST_60min"]
rmse=lambda a,b: float(np.sqrt(np.mean((a-b)**2)))

def add_geo(df):
    doy=df["datetime"].dt.dayofyear.values
    df["alt_km"]=df["alt_m"]/1000.0
    df["doy_sin"]=np.sin(2*np.pi*doy/365.25); df["doy_cos"]=np.cos(2*np.pi*doy/365.25)
    df["lst_sin"]=np.sin(2*np.pi*df["lst"]/24); df["lst_cos"]=np.cos(2*np.pi*df["lst"]/24)
    df["lon_sin"]=np.sin(np.radians(df["lon"])); df["lon_cos"]=np.cos(np.radians(df["lon"]))
    df["arglat_sin"]=np.sin(np.radians(df["arglat"])); df["arglat_cos"]=np.cos(np.radians(df["arglat"]))
    for s in SATLIST: df[f"is_{s}"]=(df["sat"]==s).astype(int)
    return df

def ensemble_fit_pred(tr,te,feats):
    resid=(tr["y"]-tr["ym"]).values
    m1=lgb.LGBMRegressor(n_estimators=1400,learning_rate=0.03,num_leaves=200,subsample=0.8,
                         colsample_bytree=0.8,min_child_samples=120,n_jobs=-1,verbose=-1).fit(tr[feats],resid)
    m2=HGB(max_iter=700,learning_rate=0.04,max_leaf_nodes=128,l2_regularization=1.0,
           early_stopping=False).fit(tr[feats].values,resid)
    p=0.5*(m1.predict(te[feats])+m2.predict(te[feats].values))
    return te["ym"].values+p,m1

def report(te,pred,label):
    yt=te["y"].values; rm=rmse(te["ym"].values,yt)
    st=te["DST_act"].values<=-50
    rms=rmse(te["ym"].values[st],yt[st]); rs=rmse(pred[st],yt[st])
    print(f"  {label:30s} skill_all {1-rmse(pred,yt)/rm:+.3f} | STORM {1-rs/rms:+.3f}  (NRLMSIS RMSE {rm:.4f}, n_storm={int(st.sum())})")
    return st,pred,yt

def per_storm(te,pred):
    t=te.sort_values("datetime").copy(); t["pred"]=pred
    s=t[t["DST_act"]<=-50]
    if not len(s): return
    newep=s["datetime"].diff().dt.total_seconds().fillna(1e9)>18*3600
    s=s.assign(ep=newep.cumsum()); rows=[]
    for ep,g in s.groupby("ep"):
        if len(g)<40: continue
        rows.append((g["datetime"].min().date(),int(len(g)),float(g["DST_act"].min()),
                     1-rmse(g["pred"].values,g["y"].values)/max(rmse(g["ym"].values,g["y"].values),1e-9)))
    if rows:
        sk=np.array([r[3] for r in rows])
        print(f"     per-storm: {len(rows)} episodes, improved {int((sk>0).sum())}/{len(rows)}, median {np.median(sk):+.3f}")
        for d,n,dm,k in sorted(rows,key=lambda x:x[2])[:6]:
            print(f"       {d}  Dstmin {dm:5.0f}  n={n:4d}  skill {k:+.3f}")

def split(df):
    yr=df["datetime"].dt.year
    tr=df[df["datetime"]<pd.Timestamp("2022-01-01",tz="UTC")]
    te=df[(yr>=2022)&(df["sat"].isin(["SWARMA","SWARMB","SWARMC"]))]
    return tr,te

def run_nowcast():
    print("\n================  NOWCAST (real-time specification)  ================")
    df=pd.read_parquet(os.path.join(DATA,"features_all.parquet"))
    df=add_geo(df); df["y"]=np.log10(df["dens"]); df["ym"]=np.log10(df["msis"]); df["DST_act"]=df["DST1800"]
    tr,te=split(df); print(f"  train={len(tr):,}  test={len(te):,}")
    report(*( (te,)+(ensemble_fit_pred(tr,te,GEO+SW+HIST)[0],) ),label="BASE (MSIS-inputs)")
    pred,_=ensemble_fit_pred(tr,te,GEO+SW+HIST+STORM)
    st,pred,yt=report(te,pred,"+ STORM drivers"); per_storm(te,pred)

def run_forecast(H=72):
    print(f"\n================  FORECAST  ({H}h ahead, daily-mean, causal)  ================")
    from pymsis import utils, calculate
    df=pd.read_parquet(os.path.join(DATA,"features_all.parquet"))[["datetime","alt_m","lon","lat","lst","arglat","dens","sat"]].copy()
    df=add_geo(df); df["y"]=np.log10(df["dens"])
    o=pd.read_parquet(os.path.join(DATA,"omni_all.parquet"))
    df["DST_act"]=pd.merge_asof(df.sort_values("datetime"),o[["t","DST1800"]].sort_values("t"),
                                left_on="datetime",right_on="t",direction="backward")["DST1800"].values
    df["t_info"]=df["datetime"]-pd.Timedelta(hours=H)
    d=pd.merge_asof(df.sort_values("t_info"),o.sort_values("t"),left_on="t_info",right_on="t",direction="backward")
    ti=d["t_info"].dt.tz_convert(None).values.astype("datetime64[s]")
    f107,f107a,ap=utils.get_f107_ap(ti); ap=np.asarray(ap)
    d["f107"]=np.ravel(f107); d["f107a"]=np.ravel(f107a)
    for i in range(7): d[f"ap{i}"]=ap[:,i]
    tgt=d["datetime"].dt.tz_convert(None).values.astype("datetime64[ns]")
    d["ym"]=np.log10(np.asarray(calculate(tgt,d["lon"].values,d["lat"].values,(d["alt_m"]/1000).values,
                                          f107s=np.ravel(f107),f107as=np.ravel(f107a),aps=ap))[...,0])
    d["y_anchor"]=pd.merge_asof(d[["t_info"]].sort_values("t_info"),
                    df[["datetime","y"]].rename(columns={"datetime":"ta","y":"ya"}).sort_values("ta"),
                    left_on="t_info",right_on="ta",direction="backward")["ya"].values
    d=d.replace([np.inf,-np.inf],np.nan).dropna(subset=["ym","y","y_anchor","F107_60mean","DST1800"])
    d["tday"]=d["datetime"].dt.floor("D")
    feats=GEO+["f107","f107a","ap0","ap1"]+STORM+HIST+["y_anchor"]
    aggc={c:"mean" for c in set(feats+["y","ym"])}; aggc["DST_act"]="min"; aggc["datetime"]="first"
    g=d.groupby(["sat","tday"]).agg(aggc).reset_index()
    tr,te=split(g); print(f"  train_days={len(tr):,}  test_days={len(te):,}")
    pred,_=ensemble_fit_pred(tr,te,feats)
    st,pred,yt=report(te,pred,"forecast +full features"); per_storm(te,pred)

if __name__=="__main__":
    run_nowcast()
    run_forecast(72)
