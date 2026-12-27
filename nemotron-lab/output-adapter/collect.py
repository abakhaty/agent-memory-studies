from pack import *
from pathlib import Path
import json,hashlib,collections
def run():
 net=Engine()
 rows=[json.loads(x) for s in ('train','validation','test') for x in open(s+'.jsonl')]
 assert len(rows)==len({r['prompt'] for r in rows})==10700
 data=[(net.prompt([('user',r['prompt'])]),net.enc(r['answer'])+net.end) for r in rows]
 cols=np.array(sorted(set(t for _,r in data[:10000] for t in r)),dtype='i')
 print('tokens',sum(len(p)+len(r)-1 for p,r in data),'cols',len(cols),'targets',sum(len(r) for p,r in data),flush=True)
 np.save('cols.npy',cols)
 t=time.time();Path('cache').mkdir(exist_ok=True)
 i=0
 while i<len(data):
    j=i;n=0
    while j<len(data) and j-i<48 and n+len(data[j][0])+len(data[j][1])-1<=768:
        n+=len(data[j][0])+len(data[j][1])-1;j+=1
    file=Path(f'cache/{i:05d}.npz')
    if not file.exists():
        h,z,g,y,l=batch(net,data[i:j],cols)
        assert np.isfinite(h).all() and np.isfinite(z).all() and z[:,-2].max()<.001
        np.savez('cache/tmp.npz',h=h,z=z,g=g,y=y,l=l)
        Path('cache/tmp.npz').replace(file)
        print(j,n,round(time.time()-t,1),round((g==y).mean(),3),flush=True)
    i=j
if __name__=='__main__':run()
