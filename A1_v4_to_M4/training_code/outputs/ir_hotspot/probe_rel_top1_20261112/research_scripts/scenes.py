"""Label-free scene clustering by thumbnail correlation; report presence purity per scene on train, sizes on test."""
import numpy as np, cv2, csv, json, glob, os, collections, sys, pickle
root=os.environ.get('AICUP_ROOT', '.').rstrip('/')+'/'   # repository root
SP=os.environ.get('P4_WORK', 'p4_work').rstrip('/')+'/'   # folder for intermediate .pkl/.npz files
def cluster(paths, dom, thr):
    stems=sorted(paths)
    A=np.stack([cv2.resize(cv2.imread(paths[s],cv2.IMREAD_GRAYSCALE),(64,52),interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for s in stems])
    A=(A-A.mean(1,keepdims=True))/(A.std(1,keepdims=True)+1e-6); C=A@A.T/A.shape[1]; np.fill_diagonal(C,-1)
    par=list(range(len(stems)))
    def f(i):
        while par[i]!=i: par[i]=par[par[i]]; i=par[i]
        return i
    for i in range(len(stems)):
        for j in np.where(C[i]>=thr)[0]:
            if dom[stems[i]]==dom[stems[j]]: par[f(i)]=f(j)
    return {s:stems[f(i)] for i,s in enumerate(stems)}
T=root+'train_set/9_16_train_set/train/IR/'
grp={r['frame_id']:r['group'] for r in csv.DictReader(open(root+'external/supplement/SolarDefectDataset_supplement/train_groups.csv',encoding='utf-8-sig'))}
has={os.path.basename(lp)[:-5]:any(s['label']=='hotspot' for s in json.load(open(lp,encoding='utf-8'))['shapes']) for lp in glob.glob(T+'label/*.json')}
out={}
for thr in (0.85,0.75):
    sc=cluster({s:T+f'image/{s}.jpg' for s in grp},grp,thr)
    comp=collections.defaultdict(list)
    for s,c in sc.items(): comp[c].append(s)
    big=[v for v in comp.values() if len(v)>=3]
    rates=np.array([np.mean([has[s] for s in v]) for v in big]); sizes=np.array([len(v) for v in big])
    w=sizes/sizes.sum()
    print(f'train thr {thr}: comps {len(comp)}, singletons {sum(len(v)==1 for v in comp.values())}, comps>=3: {len(big)} covering {sizes.sum()} imgs')
    print('   size-weighted share of images in scenes with rate<=0.1: %.2f, >=0.9: %.2f, between: %.2f'%(w[rates<=0.1].sum(),w[rates>=0.9].sum(),w[(rates>0.1)&(rates<0.9)].sum()))
    mixed=[(len(v),round(np.mean([has[s] for s in v]),2),collections.Counter(grp[s] for s in v).most_common(1)[0][0]) for v in big if 0.1<np.mean([has[s] for s in v])<0.9]
    print('   mixed scenes (size, rate, group):',sorted(mixed,reverse=True)[:12])
    out[('train',thr)]=sc
pc={r['stem']:int(r['pseudocolor']) for r in csv.DictReader(open(root+'outputs/phase0/07_testset/test_ir_pseudocolor.csv'))}
for thr in (0.85,0.75):
    sc=cluster({s:root+f'test_set/9_30_test_set/test/IR/image/{s}.jpg' for s in pc},pc,thr)
    comp=collections.defaultdict(list)
    for s,c in sc.items(): comp[c].append(s)
    for d in (0,1):
        sz=sorted([len(v) for v in comp.values() if pc[v[0]]==d],reverse=True)
        print(f'test thr {thr} {"pseudo" if d else "gray"}: comps {len(sz)}, singletons {sum(x==1 for x in sz)}, imgs in comps>=3: {sum(x for x in sz if x>=3)}, largest {sz[:8]}')
    out[('test',thr)]=sc
pickle.dump(out,open(SP+'scenes.pkl','wb'))
