"""Kaggle run of GPT handoff run_density.py (read and reviewed), modified: numerics kept as exact values; GRU; 5 folds + test."""
"""Field-aware class-conditional autoregressive density model for S6E11.
Run --help. No submissions, no external data. CPU allowed for smoke tests only.
"""
import argparse, json, time, hashlib, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
from scipy.special import logit

class Encoder:
    def __init__(self, bins): self.bins = bins
    def fit(self, frame):
        self.cols = list(frame.columns); self.spec = []; self.sizes = []
        for col in self.cols:
            s = frame[col]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.nunique() > 100000:
                a = pd.to_numeric(s, errors='coerce').to_numpy(dtype=float)
                finite = a[np.isfinite(a)]
                cuts = np.unique(np.quantile(finite, np.linspace(0,1,self.bins+1)[1:-1])) if len(finite) else np.array([])
                if len(finite): cuts = cuts[(cuts > finite.min()) & (cuts < finite.max())]
                self.spec.append(('num', cuts)); self.sizes.append(len(cuts)+2)
            else:
                vals = pd.Index(s.dropna().astype(str).unique()).sort_values()
                self.spec.append(('cat', vals)); self.sizes.append(len(vals)+2)
        return self
    def transform(self, frame):
        x = np.zeros((len(frame), len(self.cols)), dtype=np.int32)
        for j,(col,(kind,info)) in enumerate(zip(self.cols,self.spec)):
            s=frame[col]
            if kind=='num':
                a=pd.to_numeric(s,errors='coerce').to_numpy(dtype=float); ok=np.isfinite(a)
                x[ok,j]=np.searchsorted(info,a[ok],side='right')+1
            else:
                ok=s.notna().to_numpy(); x[ok,j]=info.get_indexer(s[ok].astype(str))+2
        return x

class FieldAR(nn.Module):
    def __init__(self,sizes,d=128,layers=4,heads=4,dropout=.1):
        super().__init__(); self.n=len(sizes)
        offsets=np.cumsum([0]+sizes[:-1]); self.register_buffer('offsets',torch.tensor(offsets,dtype=torch.long))
        self.xemb=nn.Embedding(sum(sizes),d); self.yemb=nn.Embedding(2,d)
        self.pos=nn.Parameter(torch.randn(1,self.n,d)*.02)
        self.register_buffer('mask',torch.triu(torch.ones(self.n,self.n,dtype=torch.bool),diagonal=1))
        layer=nn.TransformerEncoderLayer(d,heads,4*d,dropout,batch_first=True,norm_first=True,activation='gelu')
        self.net=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(d); self.heads=nn.ModuleList(nn.Linear(d,k) for k in sizes)
    def loglik(self,x,y):
        # Position 0 sees y only; position j sees y and fields 0..j-1.
        h=torch.cat([self.yemb(y)[:,None,:], self.xemb(x[:,:-1]+self.offsets[:-1])],dim=1)+self.pos
        h=self.norm(self.net(h,mask=self.mask,is_causal=True))
        out=torch.zeros(len(x),device=x.device,dtype=torch.float32)
        for j,head in enumerate(self.heads):
            out=out+F.log_softmax(head(h[:,j]).float(),dim=-1).gather(1,x[:,j:j+1]).squeeze(1)
        return out

@torch.no_grad()
def score(model,x,device,batch,amp):
    model.eval(); out=[]
    for i in range(0,len(x),batch):
        b=torch.as_tensor(x[i:i+batch],device=device,dtype=torch.long)
        z=torch.zeros(len(b),device=device,dtype=torch.long)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=amp):
            s=model.loglik(b,z+1)-model.loglik(b,z)
        out.append(s.cpu().numpy())
    return np.concatenate(out).astype(np.float32)

class FieldGRU(FieldAR):
    def __init__(self,sizes,d=128,layers=2,heads=4,dropout=.1):
        super().__init__(sizes,d,1,heads,dropout)
        del self.net
        self.rnn=nn.GRU(d,d,num_layers=layers,batch_first=True,dropout=dropout if layers>1 else 0.)
    def loglik(self,x,y):
        h=torch.cat([self.yemb(y)[:,None,:],self.xemb(x[:,:-1]+self.offsets[:-1])],1)+self.pos
        h=self.norm(self.rnn(h)[0]); out=torch.zeros(len(x),device=x.device,dtype=torch.float32)
        for j,head in enumerate(self.heads):
            out+=F.log_softmax(head(h[:,j]).float(),-1).gather(1,x[:,j:j+1]).squeeze(1)
        return out

def fr(x):
    return logit((rankdata(x,method='average')-.5)/len(x)).astype(np.float32)

def aggregate(scores):
    # Rank each constituent before averaging so differing likelihood scales do not dominate.
    return np.mean([fr(x) for x in scores],axis=0,dtype=np.float64).astype(np.float32)

def fit_one(X,y,targets,a,seed,device,folder):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type=='cuda': torch.cuda.manual_seed_all(seed)
    rng=np.random.default_rng(seed); enc=Encoder(a.bins).fit(X)
    x=enc.transform(X); target_codes=[enc.transform(t) for t in targets]
    model=(FieldAR if a.arch=="transformer" else FieldGRU)(enc.sizes,a.width,a.layers,4,a.dropout).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    amp=device.type=='cuda' and torch.cuda.is_bf16_supported() and a.arch=="transformer"
    for epoch in range(a.epochs):
        model.train(); order=rng.permutation(len(x)); loss_sum=0.; start=time.time()
        for i in range(0,len(x),a.batch):
            ix=order[i:i+a.batch]; b=torch.as_tensor(x[ix],device=device,dtype=torch.long)
            t=torch.as_tensor(y[ix],device=device,dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=amp):
                ll=model.loglik(b,t); w=1+(a.fraud_weight-1)*t.float(); loss=-(w*ll).sum()/w.sum()
                if a.posterior_weight>0:
                    # Auxiliary discriminative loss uses the same class-conditioned densities,
                    # not a separate classifier. Constant prior does not affect AUC.
                    other=model.loglik(b,1-t)
                    odds=(2*t.float()-1)*(ll-other)
                    prior=np.log((y.sum()+.5)/(len(y)-y.sum()+.5)*a.fraud_weight)
                    aux=F.binary_cross_entropy_with_logits(odds+prior,t.float(),reduction='none')
                    loss=loss+a.posterior_weight*(w*aux).sum()/w.sum()
            if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            loss_sum+=float(loss.detach())*len(ix)
        print(f'{folder.name} seed={seed} epoch={epoch+1} NLL={loss_sum/len(x):.5f} seconds={time.time()-start:.1f}',flush=True)
    # Encoder spec saved as plain data, no executable pickle.
    spec=[(kind,info.tolist()) for kind,info in enc.spec]
    (folder/f'encoder_{seed}.json').write_text(json.dumps({'columns':enc.cols,'spec':spec,'sizes':enc.sizes}))
    torch.save(model.state_dict(),folder/f'model_{seed}.pt')
    result=[score(model,t,device,a.batch,amp) for t in target_codes]
    del model,opt
    if device.type=='cuda': torch.cuda.empty_cache()
    return result

def run_group(X,y,fit_idx,targets,a,device,folder):
    folder.mkdir(parents=True,exist_ok=False)
    scores=[]
    for s in range(a.seeds):
        scores.append(fit_one(X.iloc[fit_idx],y[fit_idx],targets,a,a.seed+s,device,folder))
    return [aggregate([r[j] for r in scores]) for j in range(len(targets))]

def save_pred(path,ids,scores,fold=None):
    assert np.isfinite(scores).all()
    data={'id':ids,'score':scores}
    if fold is not None: data['fold']=fold
    pd.DataFrame(data).to_csv(path,index=False)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--out',required=True)
    p.add_argument('--epochs',type=int,default=2); p.add_argument('--bins',type=int,default=128)
    p.add_argument('--width',type=int,default=128); p.add_argument('--layers',type=int,default=4)
    p.add_argument('--batch',type=int,default=512); p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--dropout',type=float,default=.1); p.add_argument('--fraud-weight',type=float,default=4.)
    p.add_argument('--seed',type=int,default=2026); p.add_argument('--seeds',type=int,default=1)
    p.add_argument('--posterior-weight',type=float,default=0.); p.add_argument('--arch',choices=['transformer','gru'],default='transformer'); p.add_argument('--order',choices=['csv','reverse','categorical-first'],default='csv')
    p.add_argument('--screen-fold',type=int,choices=range(5)); p.add_argument('--nested-outer',type=int,choices=range(5))
    p.add_argument('--skip-test',action='store_true'); p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    a=p.parse_args(); assert a.width%4==0 and a.seeds>=1 and a.epochs>=1 and a.fraud_weight>0 and a.bins>=2 and a.posterior_weight>=0
    if a.screen_fold is not None and a.nested_outer is not None: p.error('Select only one mode')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('Select a Colab GPU runtime')
    if device.type=='cuda': torch.set_float32_matmul_precision('high')
    else: torch.set_num_threads(min(4,torch.get_num_threads()))
    tr=pd.read_csv(Path(a.data)/'train.csv'); te=pd.read_csv(Path(a.data)/'test.csv')
    assert tr.id.is_unique and te.id.is_unique and tr.id.notna().all() and te.id.notna().all()
    assert set(tr.is_fraud.unique())=={0,1} and not tr.is_fraud.isna().any()
    y=tr.is_fraud.to_numpy(dtype=np.int64); X=tr.drop(columns=['id','is_fraud']); T=te[X.columns]
    assert set(te.columns)==set(X.columns)|{'id'}
    if a.order=='reverse': X=X[X.columns[::-1]]
    elif a.order=='categorical-first': X=X[sorted(X.columns,key=lambda c: (pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]),))]
    T=te[X.columns]
    splits=list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y)); fold=np.full(len(X),-1,dtype=int)
    for f,(_,v) in enumerate(splits): fold[v]=f
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    (out/'config.json').write_text(json.dumps({**vars(a),'torch':torch.__version__,'features':list(X.columns),'fold_sha256':hashlib.sha256(fold.astype('<i8').tobytes()).hexdigest()},indent=2))
    save_pred(out/'folds.csv',tr.id.to_numpy(),np.zeros(len(tr)),fold)
    if a.nested_outer is not None:
        # Outer validation labels never enter any fit or encoder in this run.
        outer=a.nested_outer; outer_v=np.flatnonzero(fold==outer); inner_oof=np.full(len(X),np.nan,dtype=np.float32); outer_preds=[]; test_preds=[]
        for inner in range(5):
            if inner==outer: continue
            fit=np.flatnonzero((fold!=outer)&(fold!=inner)); val=np.flatnonzero(fold==inner)
            targets=[X.iloc[val],X.iloc[outer_v]]+([] if a.skip_test else [T])
            r=run_group(X,y,fit,targets,a,device,out/f'inner_{inner}'); inner_oof[val]=r[0]; outer_preds.append(r[1])
            save_pred(out/f'outer_pred_inner_{inner}.csv',tr.id.to_numpy()[outer_v],r[1],outer)
            if not a.skip_test: test_preds.append(r[2]); save_pred(out/f'test_inner_{inner}.csv',te.id.to_numpy(),r[2])
        k=np.flatnonzero(fold!=outer); save_pred(out/'inner_oof.csv',tr.id.to_numpy()[k],inner_oof[k],fold[k])
        op=aggregate(outer_preds); save_pred(out/'outer_pred.csv',tr.id.to_numpy()[outer_v],op,outer)
        print('Outer AUC (base model only):',roc_auc_score(y[outer_v],op))
        if test_preds: save_pred(out/'test.csv',te.id.to_numpy(),aggregate(test_preds))
        return
    chosen=[a.screen_fold] if a.screen_fold is not None else list(range(5)); oof=np.full(len(X),np.nan,dtype=np.float32); test_preds=[]; aucs=[]
    for f in chosen:
        fit,val=splits[f]; targets=[X.iloc[val]]+([] if a.skip_test else [T])
        r=run_group(X,y,fit,targets,a,device,out/f'fold_{f}'); oof[val]=r[0]; auc=roc_auc_score(y[val],r[0]); aucs.append(auc)
        print(f'fold {f}: base AUC={auc:.8f}',flush=True)
        save_pred(out/f'oof_fold_{f}.csv',tr.id.to_numpy()[val],r[0],f)
        if not a.skip_test: test_preds.append(r[1]); save_pred(out/f'test_fold_{f}.csv',te.id.to_numpy(),r[1])
    k=np.flatnonzero(np.isfinite(oof)); save_pred(out/('oof.csv' if len(chosen)==5 else 'screen_oof.csv'),tr.id.to_numpy()[k],oof[k],fold[k])
    if test_preds: save_pred(out/('test.csv' if len(chosen)==5 else 'screen_test.csv'),te.id.to_numpy(),aggregate(test_preds))
    (out/'metrics.json').write_text(json.dumps({'folds':chosen,'base_aucs':aucs,'base_mean_auc':float(np.mean(aucs))},indent=2))
if __name__=='__main__':
    import sys, glob, os
    D = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])
    print("data", D, torch.cuda.get_device_name(0), flush=True)
    sys.argv = ["run", "--data", D, "--out", "/kaggle/working/E27x", "--device", "cuda", "--arch", "gru", "--layers", "2",
                "--width", "128", "--epochs", "4", "--batch", "1024", "--seeds", "2"]
    main()
