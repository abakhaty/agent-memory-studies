import os
os.environ['OPENBLAS_NUM_THREADS']='4'
import numpy as np,json,time
from pathlib import Path
from scipy.optimize import minimize
def read():
    files=sorted(Path('cache').glob('[0-9]*.npz'))
    i=0;d={k:[] for k in ['h','z','y','g','l']}
    for file in files:
        assert int(file.stem)==i
        with np.load(file) as f:
            for key in d:d[key].append(f[key])
            i+=len(d['l'][-1])
    assert i==10700
    return [np.concatenate(d[k]) for k in d]
def predict(h,z,y,g,cols,A,B):
    raw=h@A@B
    delta=raw.clip(-3,3)
    p=np.exp(z[:,:-3].astype('d'))
    ll=-z[:,-3]+np.log1p((p*np.expm1(delta)).sum(1))-(delta*(y[:,None]==cols)).sum(1)
    inside=z[:,:-3]+delta
    top=inside.argmax(1)
    good=np.where(inside.max(1)>z[:,-1],cols[top]==y,(~np.isin(y,cols))&(g==y))
    return ll,good
def main():
    np.random.seed(27)
    H,Z,Y,G,L=read();cols=np.load('cols.npy')
    offs=np.r_[0,L.cumsum()];n=offs[10000];v=offs[10200]
    assert offs[-1]==len(Y)==len(H)==len(Z)==len(G)
    assert np.isin(Y[:n],cols).all()
    print('train',n,'val',v-n,'test',len(H)-v,flush=True)
    p=np.exp(Z[:n,:-3].copy());targets=(Y[:n,None]==cols).astype('f')
    scale=float(np.sqrt((H[:n]**2).sum()/n))
    X=H[:n]/scale
    # Estimate a 32-dimensional output subspace from training gradients.
    B=np.linalg.svd(X.T@(p-targets),full_matrices=False)[2][:32].copy()
    D,R=H.shape[1],len(B)
    def fit(lam,w):
        def obj(w):
            A=w.astype('f').reshape(D,R)
            raw=(X@A)@B;delta=raw.clip(-3,3)
            den=1+(p.astype('d')*np.expm1(delta)).sum(1)
            loss=np.log(den).sum()-(targets*delta).sum(dtype='d')+.5*lam*(w@w)
            grad=(p*np.exp(delta)/den[:,None].astype('f')-targets)*(abs(raw)<3)
            return loss, (X.T@(grad@B.T)).ravel().astype('d')+lam*w
        return minimize(obj,w,jac=True,method='L-BFGS-B',options={'maxiter':52,'ftol':2e-7})
    grid=[];w=np.zeros(D*R);best=None
    for lam in [4.,.4,.04]:
        t=time.time();res=fit(lam,w);w=res.x
        A=w.astype('f').reshape(D,R)/scale
        val=predict(H[n:v],Z[n:v],Y[n:v],G[n:v],cols,A,B)[0].mean()
        grid.append(dict(l2=lam,nll=float(val),steps=int(res.nit),status=str(res.message),seconds=time.time()-t))
        print(grid[-1],flush=True)
        if best is None or val<best[0]:best=(val,A.copy(),lam)
    _,A,lam=best
    np.savez('personal.npz',cols=cols,A=A,B=B)
    report=dict(rank=R,rows=len(cols),training_prompts=10000,selected_l2=lam,validation_grid=grid)
    for s,a,b in [('train',0,10000),('validation',10000,10200),('test',10200,10700)]:
        sl=slice(offs[a],offs[b]);ll,ok=predict(H[sl],Z[sl],Y[sl],G[sl],cols,A,B)
        base=-Z[sl,-3];old=G[sl]==Y[sl];ix=offs[a:b]-offs[a]
        old_exact=np.logical_and.reduceat(old,ix);new_exact=np.logical_and.reduceat(ok,ix)
        report[s]=dict(tokens=len(base),base_nll=float(base.mean()),tuned_nll=float(ll.mean()),base_exact=int(old_exact.sum()),tuned_exact=int(new_exact.sum()))
        if s=='test':
            rows=list(map(json.loads,open('test.jsonl')))
            with open('paired.jsonl','w') as f:
                for j,(row,left,right) in enumerate(zip(rows,old_exact,new_exact,strict=True)):
                    k=slice(ix[j],ix[j]+L[a+j])
                    print(json.dumps(dict(**row,base_exact=bool(left),tuned_exact=bool(right),base_loss=float(base[k].sum()),tuned_loss=float(ll[k].sum()),tokens=int(L[a+j]))),file=f)
        print(s,report[s],flush=True)
    Path('metrics.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
