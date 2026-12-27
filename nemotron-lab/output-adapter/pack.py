from engine import Engine,C,np
import time
def batch(net,data,cols):
    L=net.lib
    p=C.c_void_p;i=C.c_int
    L.packed.argtypes=[i,p,p,p,p,i,p,p,p,p]
    ids=[];pos=[];seq=[];yy=[];ln=[]
    for k,(x,r) in enumerate(data):
        n=len(x)+len(r)-1
        ids+=x+r[:-1];pos+=list(range(n));seq+=[k]*n;yy+=[-1]*(len(x)-1)+r;ln.append(len(r))
    assert len(ids)<=768 and len(data)<=48
    n=sum(ln)
    H=np.empty((n,net.dim),'f');z=np.empty((n,len(cols)+3),'f');g=np.empty(n,'i')
    a=[np.asarray(x,dtype='i') for x in (ids,pos,seq,yy,cols)]
    rc=L.packed(len(ids),*[x.ctypes.data for x in a[:4]],len(cols),a[4].ctypes.data,H.ctypes.data,z.ctypes.data,g.ctypes.data)
    if rc:raise RuntimeError(rc)
    return H,z,g,np.array(yy,dtype='i')[a[3]>=0],np.array(ln,dtype='i')
if __name__=='__main__':
    net=Engine();cols=list(range(100))
    a=[(net.prompt([('user',f'What is {i} + 3?')]),net.enc(str(i+3))+net.end) for i in range(24)]
    for n in [24,24,1]:
        t=time.time();h,z,g,y,l=batch(net,a[:n],cols);print(n,time.time()-t,h.shape,z[0,-3:],g[:12],flush=True)
