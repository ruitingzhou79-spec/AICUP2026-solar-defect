"""Training-free bright-blob scorer per module. usage: blob.py train|test -> npz(key, idx, label, feats)"""
import sys, json, glob, os, numpy as np, cv2
root=os.environ.get('AICUP_ROOT', '.').rstrip('/')+'/'   # repository root
SP=os.environ.get('P4_WORK', 'p4_work').rstrip('/')+'/'   # folder for intermediate .pkl/.npz files
split=sys.argv[1]
def lum(img):
    if np.abs(img[:,:,0].astype(int)-img[:,:,2]).mean()<1: return img[:,:,0].astype(np.float32)
    return cv2.cvtColor(img,cv2.COLOR_BGR2LAB)[:,:,0].astype(np.float32)
if split=='train':
    D=root+'train_set/9_16_train_set/train/IR/'
    items=[(f'train/IR/image/{os.path.basename(lp)[:-5]}.jpg',D+'image/'+os.path.basename(lp)[:-5]+'.jpg',
            [(i,x['points'],int(x['label']=='hotspot')) for i,x in enumerate(json.load(open(lp,encoding='utf-8'))['shapes']) if x['label'] in('solar_panel','hotspot')])
           for lp in sorted(glob.glob(D+'label/*.json'))]
elif split=='cand':
    items=[]
    for k in range(5):
        P=json.load(open(root+f'outputs/ir_hotspot/reclassification_v4/fold{k}/tempered_prior_dedup/predictions.json',encoding='utf-8'))
        for kk,v in P.items():
            if '/IR/' in kk: items.append((kk,root+'train_set/9_16_train_set/'+kk.replace('train/','train/',1),[(i,o['points'],-1) for i,o in enumerate(v) if o['label'] in('solar_panel','hotspot')]))
else:
    sub=json.load(open(root+'outputs/ir_hotspot/test_tempered_v4_20261111/submission_ir_hotspot_tempered_5fold.json',encoding='utf-8'))
    items=[(k,root+'test_set/9_30_test_set/test/'+k.split('test/',1)[1],[(i,o['points'],-1) for i,o in enumerate(v) if o['label'] in('solar_panel','hotspot')]) for k,v in sub.items() if '/IR/' in k]
out={'key':[],'idx':[],'label':[],'f':[]}
for key,path,objs in items:
    if not objs: continue
    L=lum(cv2.imread(path))
    resp=[]
    for s in (1.5,2.5):
        g1=cv2.GaussianBlur(L,(0,0),s); g2=cv2.GaussianBlur(L,(0,0),s*3)
        resp.append(g1-g2)  # DoG: bright blob on darker local background
    R=np.maximum(*resp)
    fg=np.zeros(L.shape,np.uint8)
    masks=[]
    for i,pts,l in objs:
        m=np.zeros(L.shape,np.uint8); cv2.fillPoly(m,[np.round(np.float32(pts)).astype(np.int32)],1)
        (_, (w,h), _)=cv2.minAreaRect(np.float32(pts)); e=max(1,int(round(min(w,h)*0.06)))
        me=cv2.erode(m,np.ones((2*e+1,2*e+1),np.uint8)); masks.append(me if me.sum()>20 else m); fg|=m
    vals=R[fg>0]; med=np.median(vals); mad=np.median(np.abs(vals-med))+1e-3
    Lv=L[fg>0]; Lmed=np.median(Lv); Lmad=np.median(np.abs(Lv-Lmed))+1e-3
    for (i,pts,l),m in zip(objs,masks):
        r=R[m>0]; lm=L[m>0]
        if r.size==0: f=[0,0,0,0]
        else: f=[(r.max()-med)/mad,(np.sort(r)[-5:].mean()-med)/mad,(lm.max()-Lmed)/Lmad,(np.percentile(lm,99.5)-np.median(lm))/Lmad]
        out['key'].append(key);out['idx'].append(i);out['label'].append(l);out['f'].append(f)
np.savez(SP+f'blob_{split}.npz',key=np.array(out['key']),idx=np.array(out['idx']),label=np.array(out['label']),f=np.array(out['f'],np.float32))
print('done',len(out['key']))
