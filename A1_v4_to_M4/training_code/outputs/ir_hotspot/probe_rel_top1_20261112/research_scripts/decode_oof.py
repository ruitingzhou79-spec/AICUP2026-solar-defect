"""Nested, leakage-safe test of 'image presence + within-image top-1' decoding on OOF detector candidates.
Outer fold k: models trained on GT crops of folds != k. Presence threshold chosen on inner OOF GT (folds != k only)."""
import json, sys, copy, collections, pickle, os
import numpy as np
sys.path.insert(0, os.environ.get('AICUP_ROOT', '.'))
from aicup.official_eval import evaluate
from sklearn.ensemble import HistGradientBoostingClassifier
root=os.environ.get('AICUP_ROOT', '.').rstrip('/')+'/'   # repository root
SP=os.environ.get('P4_WORK', 'p4_work').rstrip('/')+'/'   # folder for intermediate .pkl/.npz files
T=root+'train_set/9_16_train_set/train/'
def relz(X, stems):
    Xz=np.zeros_like(X); idx=collections.defaultdict(list)
    for i,s in enumerate(stems): idx[s].append(i)
    for s,ii in idx.items():
        a=X[ii]; med=np.median(a,0); mad=np.median(np.abs(a-med),0)*1.4826+1e-6; sd=a.std(0)+1e-6
        Xz[ii]=np.clip((a-med)/np.maximum(mad,0.1*sd),-20,20)
    return Xz
G=np.load(root+'datasets/ir_hotspot_thermal/v1/gt.npz',allow_pickle=True)
gv=G['valid']; GX=G['features'].astype(np.float64)[gv]; Gy=G['labels'].astype(int)[gv]; Gf=G['folds'][gv]; Gg=G['groups'][gv]; Gs=G['stems'][gv]
GZ=relz(GX,Gs)
C=np.load(root+'datasets/ir_hotspot_thermal/v1/candidates.npz',allow_pickle=True)
cv_=C['valid']; CX=C['features'].astype(np.float64); Cs=C['stems']; Cf=C['folds']; Cids=C['ids']; Coi=C['object_indices']
# relz over valid candidates per image
CZ=np.zeros_like(CX); CZ[cv_]=relz(CX[cv_],Cs[cv_])
def hgb(): return HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=7,min_samples_leaf=40,l2_regularization=10,random_state=0)
def weights(yy,gg):
    w=np.zeros(len(yy))
    for c in (0,1):
        m=yy==c; groups=np.unique(gg[m]); tot=sum(np.sqrt((gg[m]==q).sum()) for q in groups)
        for q in groups:
            mm=m&(gg==q); w[mm]=(len(yy)/2)*np.sqrt(mm.sum())/tot/mm.sum()
    return w
cache=SP+'decode_cache.pkl'
if os.path.exists(cache): M=pickle.load(open(cache,'rb'))
else: M={}
def fit(name,folds_tr):
    key=(name,tuple(sorted(folds_tr)))
    if key not in M:
        tr=np.isin(Gf,folds_tr); X=GX if name=='abs' else GZ
        M[key]=hgb().fit(X[tr],Gy[tr],sample_weight=weights(Gy[tr],Gg[tr]))
        pickle.dump(M,open(cache,'wb'))
    return M[key]
def img_stats(scores, stems, labels=None):
    out={}
    for s in np.unique(stems):
        m=stems==s; out[s]=(scores[m].max(), labels[m].any() if labels is not None else None)
    return out
def best_presence_thr(pres):  # maximize image-level F1 on inner OOF
    v=np.array([p for p,_ in pres.values()]); l=np.array([q for _,q in pres.values()])
    best=(-1,None)
    for t in np.unique(v):
        pr=v>=t; tp=(pr&l).sum(); f1=2*tp/(pr.sum()+l.sum())
        if f1>best[0]: best=(f1,t)
    return best[1]
def load_gt(key):
    stem=key.split('/')[-1][:-4]
    return [{'label':s['label'],'points':s['points']} for s in json.load(open(T+f'IR/label/{stem}.json',encoding='utf-8'))['shapes']]
pool=collections.defaultdict(lambda: np.zeros(4)); log=[]
for k in range(5):
    others=[j for j in range(5) if j!=k]
    m_abs=fit('abs',others); m_rel=fit('rel',others)
    # inner OOF for presence threshold
    inner_abs={};inner_rel={}
    for j in others:
        tr=[q for q in others if q!=j]; te=Gf==j
        sa=fit('abs',tr).predict_proba(GX[te])[:,1]; sr=fit('rel',tr).predict_proba(GZ[te])[:,1]
        inner_abs.update(img_stats(sa,Gs[te],Gy[te])); inner_rel.update(img_stats(sr,Gs[te],Gy[te]))
    t_abs=best_presence_thr(inner_abs); t_rel=best_presence_thr(inner_rel)
    # candidates of outer k
    preds=json.load(open(root+f'outputs/ir_hotspot/reclassification_v4/fold{k}/tempered_prior_dedup/predictions.json',encoding='utf-8'))
    ir={kk:v for kk,v in preds.items() if '/IR/' in kk}
    gts={kk:load_gt(kk) for kk in ir}
    sel=(Cf==k)&cv_
    sa=m_abs.predict_proba(CX[sel])[:,1]; sr=m_rel.predict_proba(CZ[sel])[:,1]
    S=collections.defaultdict(dict)
    for i,a,r in zip(np.where(sel)[0],sa,sr): S[f'train/IR/image/{Cs[i]}.jpg'][int(Coi[i])]=(a,r)
    def decode(pres_src,pres_t,rank_src,cap=1,oracle=False):
        out={}
        for kk,objs in ir.items():
            o2=copy.deepcopy(objs)
            for o in o2:
                if o['label']=='hotspot': o['label']='solar_panel'
            s=S.get(kk,{})
            cand=[i for i in s if o2[i]['label']=='solar_panel']
            if cand:
                if oracle: present=any(g['label']=='hotspot' for g in gts[kk])
                else: present=max(s[i][pres_src] for i in cand)>=pres_t
                if present:
                    for i in sorted(cand,key=lambda i:-s[i][rank_src])[:cap]: o2[i]['label']='hotspot'
            out[kk]=o2
        return out
    V={'v4_tempered_as_saved':ir,
       'presAbs_rankAbs':decode(0,t_abs,0),'presRel_rankRel':decode(1,t_rel,1),'presAbs_rankRel':decode(0,t_abs,1),
       'ORACLEpres_rankRel':decode(1,0,1,oracle=True),'ORACLEpres_rankAbs':decode(0,0,0,oracle=True),
       'presAbs_rankRel_cap2':decode(0,t_abs,1,cap=2)}
    for name,v in V.items():
        r=evaluate(v,gts,with_text=False)['per_class']['hotspot']
        pool[name]+=np.array([r['R']*r['n_gt'],r['P']*r['n_pred'],r['n_gt'],r['n_pred']])
        log.append((k,name,round(r['F1'],4),r['n_gt'],r['n_pred']))
    print('fold',k,'t_abs',round(t_abs,4),'t_rel',round(t_rel,4),flush=True)
for l in log: print(l)
print(f"{'variant':24s} TIoU_hot   R      P    n_gt n_pred")
for name,(sr,ss,ng,npd) in pool.items():
    R=sr/ng; P=ss/npd if npd else 0; F=2*R*P/(R+P) if R+P else 0
    print(f'{name:24s} {F:.4f}  {R:.4f} {P:.4f} {int(ng)} {int(npd)}')
