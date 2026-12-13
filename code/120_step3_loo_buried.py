#!/usr/bin/env python3
"""Step 3 (CPU): LOO Ridge, buried tercile, and Track B ladders.

Reads the fixed ProteinMPNN output and FP32 ESM-2 650M output.
Writes results/final_checks/120_step3_loo_buried.json.
"""
import csv, json, os, pickle
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata, chi2

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
import importlib.util
spec=importlib.util.spec_from_file_location("F","code/_features.py"); F=importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
S=pickle.load(open("results/positions_features.pkl","rb"))
DOMAIN_OF={k:v["dom"] for k,v in S.items()}
AA20="ACDEFGHIKLMNPQRSTVWY"

def rp(x): x=np.asarray(x,float); return (x.argsort().argsort()+.5)/len(x)
def au(y,x): return F.auroc(np.asarray(y,int),np.asarray(x,float))

def rank_model(path,col):
    by=defaultdict(list)
    for r in csv.DictReader(open(path),delimiter="\t"):
        if r["uniprot"]=="NA" or r["uniprot_pos"] in ("NA","0"): continue
        k=(r["uniprot"],int(r["uniprot_pos"]))
        if k not in S or DOMAIN_OF[k]!=r["domain"]: continue
        by[r["domain"]].append((k,float(r[col])))
    out={}
    for d,v in by.items():
        r=rp([x[1] for x in v])
        for (k,_),rv in zip(v,r): out.setdefault(k,float(rv))
    return out

def raw_model(path,col):
    km={}
    for r in csv.DictReader(open("results/residue_slopes.tsv"),delimiter="\t"):
        if r["uniprot_pos"]!="NA": km[(r["domain"],int(r["res_index"]))]=(r["uniprot"],int(r["uniprot_pos"]))
    by=defaultdict(list)
    for r in csv.DictReader(open(path),delimiter="\t"):
        k=km.get((r["domain"],int(r["res_index"])))
        if k is None or k not in S or DOMAIN_OF[k]!=r["domain"]: continue
        by[r["domain"]].append((k,float(r[col])))
    out={}
    for d,v in by.items():
        r=rp([x[1] for x in v])
        for (k,_),rv in zip(v,r): out.setdefault(k,float(rv))
    return out

E35=raw_model("results/esm2_zeroshot_raw.tsv","entropy")
E650=rank_model("results/esm2_650m_zeroshot_fp32.tsv","entropy_rank")
MPNN=rank_model("results/proteinmpnn_zeroshot.tsv","bb_entropy_rank")
MPNN_TF=rank_model("results/proteinmpnn_zeroshot.tsv","tf_entropy_rank")
SD=raw_model("results/seqdance_raw.tsv","seqdance_rmsf")
ESMD=raw_model("results/esmdance_raw.tsv","esmdance_rmsf")

def build_dom():
    site={(r["uniprot"],int(r["pos"])):r for r in csv.DictReader(open("results/figure_data/site_table_661.tsv"),delimiter="\t")}
    out=defaultdict(list)
    for k,r in site.items():
        if k not in S: continue
        rec=S[k]; d={f:-float(rec[("rank",f)]) for f in ("rsa","rmsf320","slope")}
        d["esm35"]=-E35.get(k,np.nan); d["esm650"]=-E650.get(k,np.nan)
        d["mpnn"]=-MPNN.get(k,np.nan); d["mpnn_tf"]=-MPNN_TF.get(k,np.nan)
        d["seqdance"]=-SD.get(k,np.nan); d["esmdance"]=-ESMD.get(k,np.nan)
        if any(v!=v for v in d.values()): continue
        out[k[0]].append((k[1],int(r["is_positive"]),d))
    return {u:v for u,v in out.items() if 0<sum(t[1] for t in v)<len(v)}

def build_pt():
    raw=defaultdict(list)
    for r in csv.DictReader(open("data/raw/fp_labels.tsv"),delimiter="\t"):
        if r["type"]=="DDG": raw[(r["uniprot"],int(r["position"]))].append(float(r["mean"]))
    prots=defaultdict(list)
    for k,v in raw.items():
        if k not in S or not S[k]["stable"]: continue
        if any(S[k][("rank",f)]!=S[k][("rank",f)] for f in ("rsa","rmsf320","slope")): continue
        prots[k[0]].append((k[1],abs(float(np.mean(v)))>=1.0,S[k]))
    prots={u:v for u,v in prots.items() if 0<sum(t[1] for t in v)<len(v)}
    out=defaultdict(list)
    for u,v in prots.items():
        for p,y,rec in v:
            k=(u,p); d={f:-float(rec[("rank",f)]) for f in ("rsa","rmsf320","slope")}
            d["esm35"]=-E35.get(k,np.nan); d["esm650"]=-E650.get(k,np.nan)
            d["mpnn"]=-MPNN.get(k,np.nan); d["mpnn_tf"]=-MPNN_TF.get(k,np.nan)
            d["seqdance"]=-SD.get(k,np.nan); d["esmdance"]=-ESMD.get(k,np.nan)
            if any(vv!=vv for vv in d.values()): continue
            out[u].append((p,int(y),d))
    return {u:v for u,v in out.items() if 0<sum(t[1] for t in v)<len(v)}

DOM=build_dom(); PT=build_pt()

def matrices(prots,feats):
    units=sorted(prots); rows=[]; y=[]; pidx=[]
    for j,u in enumerate(units):
        for p,lab,d in prots[u]:
            rows.append([d[f] for f in feats]); y.append(int(lab)); pidx.append(j)
    Xf=np.array(rows,float) if feats else np.zeros((len(y),0))
    y=np.array(y,int); pidx=np.array(pidx)
    # z-score continuous features within protein; no aa dummies in this script
    z=np.zeros_like(Xf); start=0
    for u in units:
        n=len(prots[u]); block=Xf[start:start+n]
        z[start:start+n]=(block-block.mean(0))/(block.std(0)+1e-12); start+=n
    D=np.array([(pidx==j).astype(float) for j in range(1,len(units))]).T if len(units)>1 else np.zeros((len(y),0))
    return z,D,y,pidx,units


def fit(X,y,lam=1e-3,iters=60):
    Xb=np.hstack([np.ones((len(y),1)),X]); b=np.zeros(Xb.shape[1]); pen=np.full(Xb.shape[1],lam); pen[0]=0
    for _ in range(iters):
        mu=1/(1+np.exp(-(Xb@b))); W=mu*(1-mu)+1e-9
        g=Xb.T@(y-mu)-pen*b; H=(Xb*W[:,None]).T@Xb+np.diag(pen)
        step=np.linalg.solve(H,g); b+=step
        if np.max(np.abs(step))<1e-8: break
    eta=Xb@b; ll=float(np.sum(y*eta-np.logaddexp(0.0,eta)))
    return b,ll


BOOT={}
def sels_for(pool):
    key=id(pool)
    if key in BOOT: return BOOT[key]
    units=sorted(pool); rng=np.random.default_rng(20261203)
    idx=rng.integers(0,len(units),size=(2000,len(units)))
    BOOT[key]=(units,idx); return BOOT[key]


def loo_detail(pool,feats):
    units=sorted(pool); Xf,D,y,pidx,units=matrices(pool,feats)
    pred=np.zeros(len(y)); per_n=np.zeros(len(units)); per_au=np.zeros(len(units)); coefs=[]
    for j,u in enumerate(units):
        mask=pidx!=j
        Xtr=np.hstack([Xf[mask],D[mask]]) if Xf.shape[1]+D.shape[1] else np.zeros((mask.sum(),0))
        b,ll=fit(Xtr,y[mask]); pfeat=Xf.shape[1]
        eta=(Xf[~mask]@b[1:1+pfeat]) if pfeat else np.zeros((~mask).sum())
        yj=y[~mask]; per_n[j]=len(yj); per_au[j]=au(yj,eta)
        coefs.append(b[1:1+pfeat].copy())
        pred[~mask]=eta
        pred[~mask]=(rankdata(eta,method="average")-0.5)/len(eta) if len(eta) else 0.0
    Xfull=np.hstack([Xf,D]) if Xf.shape[1]+D.shape[1] else np.zeros((len(y),0))
    bf,ll=fit(Xfull,y)
    return {"weighted":float(np.sum(per_n*per_au)/per_n.sum()),"pooled":float(au(y,pred)),
            "per_n":per_n,"per_au":per_au,"coefs":np.array(coefs),"ll":ll,"k":Xfull.shape[1]+1}


def boot_weighted(det,pool):
    units,idx=sels_for(pool); n=det["per_n"]; a=det["per_au"]
    vals=np.sum(n[idx]*a[idx],axis=1)/np.sum(n[idx],axis=1)
    return float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5)),vals


def boot_delta(d1,d2,pool):
    units,idx=sels_for(pool); n=d1["per_n"]; a1=d1["per_au"]; a2=d2["per_au"]
    v1=np.sum(n[idx]*a1[idx],axis=1)/np.sum(n[idx],axis=1)
    v2=np.sum(n[idx]*a2[idx],axis=1)/np.sum(n[idx],axis=1)
    d=v1-v2; lo,hi=np.percentile(d,[2.5,97.5])
    p=min(1.0,2*(min((d<=0).sum(),(d>=0).sum())+1)/(len(d)+1))
    return float(lo),float(hi),float(p),float((d<=0).mean())

def auroc_legacy(y,x):
    y=np.asarray(y,int); x=np.asarray(x,float); npos=int(y.sum()); nneg=len(y)-npos
    r=rp(x)*len(x); return float((r[y==1].sum()-npos*(npos+1)/2)/(npos*nneg))

def feature_auroc(pool,feat):
    y=[]; x=[]
    for u in sorted(pool):
        for p,yy,d in pool[u]: y.append(int(yy)); x.append(d[feat])
    return float(au(y,x)), auroc_legacy(y,x)

# Track A: LOO Ridge
trackA=[]; sign_diag={}
for backbone in ("esm35","esm650"):
    for name,fs in [(backbone,[backbone]),(backbone+"+rmsf",[backbone,"rmsf320"]),
                    (backbone+"+seqdance",[backbone,"seqdance"]),
                    (backbone+"+rmsf+slope",[backbone,"rmsf320","slope"])]:
        d1=loo_detail(DOM,fs); d2=loo_detail(PT,fs)
        for poolname,pool,det in (("Domainome",DOM,d1),("ProTherm",PT,d2)):
            lo,hi,_=boot_weighted(det,pool)
            trackA.append({"pool":poolname,"model":name,"loo_auroc_weighted":round(det["weighted"],4),
                           "loo_auroc_pooled":round(det["pooled"],4),"ci_lo":round(lo,4),"ci_hi":round(hi,4)})
            if poolname=="ProTherm" and name in ("esm35","esm35+rmsf"):
                c=det["coefs"][:,0]; sign_diag[name]={"n_pos":int((c>0).sum()),"n_neg":int((c<0).sum()),
                    "mean_coef":round(float(c.mean()),4),"min_coef":round(float(c.min()),4),"max_coef":round(float(c.max()),4)}

# Track B ladders
trackB=[]
for backbone in ("esm35","esm650"):
    ladder=[("M0'",[]),("M1'+RSA",["rsa"]),("M2'+"+backbone,["rsa",backbone]),
            ("M3'+MPNN",["rsa",backbone,"mpnn"]),("M4'+RMSF",["rsa",backbone,"mpnn","rmsf320"]),
            ("M5'+slope",["rsa",backbone,"mpnn","rmsf320","slope"])]
    for poolname,pool in (("Domainome",DOM),("ProTherm",PT)):
        prev=None; prev_ll=None; prev_k=None
        for name,fs in ladder:
            det=loo_detail(pool,fs); lo,hi,_=boot_weighted(det,pool)
            rec={"pool":poolname,"backbone":backbone,"model":name,
                 "loo_auroc_weighted":round(det["weighted"],4),"loo_auroc_pooled":round(det["pooled"],4),
                 "ci_lo":round(lo,4),"ci_hi":round(hi,4),"delta":None,"delta_ci_lo":None,
                 "delta_ci_hi":None,"delta_p":None,"LR_chi2":None,"LR_p":None}
            if prev is not None:
                dlo,dhi,dp,fle=boot_delta(det,prev,pool)
                rec.update({"delta":round(det["weighted"]-prev["weighted"],4),
                            "delta_ci_lo":round(dlo,4),"delta_ci_hi":round(dhi,4),"delta_p":round(dp,4)})
                lr=2*(det["ll"]-prev_ll); df=max(det["k"]-prev_k,1)
                rec.update({"LR_chi2":round(float(lr),4),"LR_p":round(float(chi2.sf(max(lr,0.0),df)),6)})
            trackB.append(rec); prev=det; prev_ll=det["ll"]; prev_k=det["k"]

# Buried tercile: exact reconstruction of code/64 / code/115
Fstatic=pickle.load(open("results/static_features.pkl","rb"))
KEEP={r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"),delimiter="\t")
      if float(r["identity_fixed"])>=0.90}
S2={}; bydom=defaultdict(list)
for r in csv.DictReader(open("results/residue_slopes.tsv"),delimiter="\t"):
    if r["domain"] in KEEP and r["uniprot_pos"]!="NA": bydom[r["domain"]].append(r)
for dom,rs in bydom.items():
    if dom not in Fstatic: continue
    f=Fstatic[dom]; sl=np.array([float(x["slope"]) for x in rs]); bb=np.array([float(x["rmsf320"]) for x in rs])
    sr,br=rp(sl),rp(bb)
    for i,x in enumerate(rs):
        S2[(x["uniprot"],int(x["uniprot_pos"]))]={"slope":sr[i],"rmsf320":br[i],
            "rsa":f["rsa"].get(x["resseq"],np.nan),
            "stable":bool(float(x["slope_min_rep"])>0 or float(x["slope_max_rep"])<0)}
lab=defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"),delimiter="\t"):
    k=(r["uniprot"],int(r["position"]))
    if r["type"]=="DOMAINOME_DDG" and k in S2: lab[k].append(float(r["mean"]))
rows=[(k,float(np.mean(v)),S2[k]) for k,v in lab.items() if S2[k]["stable"] and S2[k]["rsa"]==S2[k]["rsa"]]
byp=defaultdict(list)
for k,v,rec in rows: byp[k[0]].append((k[1],v,rec["rsa"]))
strata=defaultdict(list)
for u,lst in byp.items():
    if len(lst)<12: continue
    rs=np.array([x[2] for x in lst]); q1,q2=np.percentile(rs,[33.3,66.7])
    for p,v,r in lst:
        b=0 if r<=q1 else (1 if r<=q2 else 2)
        strata[b].append((u,p,v))
n_sites={b:len(strata[b]) for b in (0,1,2)}
n_pos={b:sum(1 for _,_,v in strata[b] if v>=0.5) for b in (0,1,2)}
assert n_sites=={0:211,1:212,2:211},n_sites
assert n_pos=={0:64,1:8,2:2},n_pos
buried={(u,p) for u,p,v in strata[0]}
# attach buried features from DOM pool
bur_pool={u:[(p,y,d) for p,y,d in v if (u,p) in buried] for u,v in DOM.items()}
bur_pool={u:v for u,v in bur_pool.items() if v}
buried_features={}
for f in ("rsa","rmsf320","mpnn","mpnn_tf","esm35","esm650","esmdance"):
    try:
        tie,leg=feature_auroc(bur_pool,f); buried_features[f]={"auroc_tie":round(tie,4),"auroc_legacy":round(leg,4)}
    except Exception as e: buried_features[f]=str(e)
# within-protein permutation p for rmsf320 and mpnn
def perm_p(pool,feat,n=10000,seed=7):
    rng=np.random.default_rng(seed); y=[];x=[];groups=[]
    for u in sorted(pool):
        for p,yy,d in pool[u]: y.append(int(yy)); x.append(d[feat]); groups.append(u)
    y=np.array(y); x=np.array(x); obs=au(y,x); by=defaultdict(list)
    for i,g in enumerate(groups): by[g].append(i)
    null=[]
    for _ in range(n):
        yp=y.copy()
        for g,ii in by.items(): yp[ii]=rng.permutation(yp[ii])
        null.append(au(yp,x))
    null=np.array(null); p=(np.sum(np.abs(null-.5)>=abs(obs-.5))+1)/(n+1)
    return float(obs),float(p)
buried_perm={f:perm_p(bur_pool,f) for f in ("rmsf320","mpnn")}

def paired_buried(pool,f1,f2,nboot=2000,seed=20261203):
    units=sorted(pool); rng=np.random.default_rng(seed)
    by=defaultdict(list)
    for u in units:
        for p,y,d in pool[u]: by[u].append((int(y),d[f1],d[f2]))
    def calc(sel):
        y=[];x1=[];x2=[]
        for ui in sel:
            for yy,a,b in by[units[ui]]: y.append(yy);x1.append(a);x2.append(b)
        return au(y,x1),auroc_legacy(y,x1),au(y,x2),auroc_legacy(y,x2)
    obs=calc(np.arange(len(units)))
    ds_t=[]; ds_l=[]
    for _ in range(nboot):
        sel=rng.integers(0,len(units),len(units)); r=calc(sel)
        ds_t.append(r[0]-r[2]); ds_l.append(r[1]-r[3])
    def summ(obsd,ds):
        ds=np.asarray(ds,float); lo,hi=np.percentile(ds,[2.5,97.5])
        p=min(1.0,2*(min((ds<=0).sum(),(ds>=0).sum())+1)/(len(ds)+1))
        return {"delta":round(float(obsd),4),"ci_lo":round(float(lo),4),"ci_hi":round(float(hi),4),"p":round(float(p),4)}
    return {"tie":summ(obs[0]-obs[2],ds_t),"legacy":summ(obs[1]-obs[3],ds_l)}

buried_paired={}
for a_,b_ in (("mpnn","rmsf320"),("mpnn_tf","rmsf320"),("esm35","rmsf320"),("rmsf320","esmdance")):
    buried_paired[f"{a_} - {b_}"]=paired_buried(bur_pool,a_,b_)

out={"trackA":trackA,"trackB":trackB,"buried_n":len(buried),"buried_features":buried_features,
     "buried_paired":buried_paired,"protherm_esm35_coef_signs":sign_diag,
     "buried_perm":buried_perm,"note":"buried from site_table RSA terciles; n should match 634/211/64"}
json.dump(out,open("results/final_checks/120_step3_loo_buried.json","w"),indent=1)
print(json.dumps(out,indent=1))
