from engine import Engine,load,C,np
from checks import cases
import json,re,time,collections
from pathlib import Path
def paired(net,items,cap):
    cols,A,B=load();lib=net.lib;lib.reset()
    p=C.c_void_p;i=C.c_int;lib.streams.argtypes=[i,p,p,p,p,i,p,p,p,p]
    prompts=[net.prompt([('user',q)]) for q in items for _ in range(2)]
    ids=prompts.copy();alive=list(range(len(ids)));out=[[] for _ in ids]
    assert len(ids)<=48 and sum(map(len,ids))+cap*len(ids)<=4096
    for step in range(cap):
        if not alive:break
        ts=[];pos=[];seq=[];em=[]
        for k in alive:
            x=ids[k];start=0 if step==0 else len(prompts[k])+step-1
            ts+=x;pos+=list(range(start,start+len(x)));seq+=[k]*len(x);em+=[0]*(len(x)-1)+[1]
        assert len(ts)<=768
        arr=[np.array(t,dtype='i') for t in (ts,pos,seq,em)]
        h=np.empty((len(alive),net.dim),'f');z=np.empty((len(alive),len(cols)+1),'f');other=np.empty(len(alive),'i')
        rc=lib.streams(len(ts),*[a.ctypes.data for a in arr],len(cols),cols.ctypes.data,h.ctypes.data,z.ctypes.data,other.ctypes.data)
        if rc:raise RuntimeError(rc)
        z[:,:-1]+=(h@A@B).clip(-3,3)*(np.array(alive)%2)[:,None]
        nxt=[]
        for k,j,rest in zip(alive,z.argmax(1),other):
            token=int(rest if j==len(cols) else cols[j])
            if token==net.end[0] or lib.stop(token):continue
            out[k].append(token);nxt.append(k);ids[k]=[token]
        alive=nxt
    return [dict(answer=net.text(x),tokens=len(x),at_cap=len(x)==cap) for x in out]
def run(net,rows,cap,path):
    done=sum(1 for _ in open(path)) if Path(path).exists() else 0
    with open(path,'a') as f:
        while done<len(rows):
            end=done;size=0
            while end<len(rows):
                n=2*len(net.prompt([('user',rows[end]['prompt'])]))
                if size+n>768 or size+n+2*(end-done+1)*cap>4000 or end-done>=20:break
                size+=n;end+=1
            assert end>done
            group=rows[done:end]
            results=paired(net,[r['prompt'] for r in group],cap)
            for r,b,t in zip(group,results[::2],results[1::2],strict=True):
                print(json.dumps(dict(**r,base=b,tuned=t)),file=f,flush=True)
            done=end;print(path,done,flush=True)
if __name__=='__main__':
    net=Engine();counts=collections.Counter();subset=[]
    for i,r in enumerate(map(json.loads,open('test.jsonl'))):
        k=r['task'];counts[k]+=1
        if counts[k]<=(2 if k<40 else 1):subset.append(dict(index=i,**r))
    run(net,subset,48,'free.jsonl')
    run(net,[dict(prompt=q,pattern=v) for q,v in cases],144,'controls.jsonl')
