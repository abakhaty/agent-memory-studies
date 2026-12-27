from pack import *
import json
net=Engine()
cols=np.load('cols.npy')
items=list(map(json.loads,open('train.jsonl')))[:25]
a=[(net.prompt([('user',r['prompt'])]),net.enc(r['answer'])+net.end) for r in items]
h,z,g,y,l=batch(net,a,cols)
old=np.load('cache/00000.npz')
print('cache reproducibility',float(np.max(abs(h-old['h']))),float(np.max(abs(z-old['z']))))
b=[(x,[net.enc('7')[0]]*len(r)) for x,r in a]
H,Z,G,_,_=batch(net,b,cols)
idx=np.r_[0,l.cumsum()[:-1]]
print('changed suffixes, max abs difference in hidden states and restricted log probabilities before first answers',abs(h[idx]-H[idx]).max(),abs(z[idx,:-3]-Z[idx,:-3]).max())
# Independent sequence isolation, change other prompts and preserve shape
c=[a[0]]+[([net.enc('8')[0]]*len(x),r) for x,r in a[1:]]
H,Z,G,_,_=batch(net,c,cols)
print('changed neighbors, max abs difference on first sequence',abs(h[:l[0]]-H[:l[0]]).max(),abs(z[:l[0]]-Z[:l[0]]).max())
net.lib.reset();x,r=a[0]
hh,zz=net.decode(x,0,len(x)-1)
print('single first token:',net.text([zz[0].argmax()]),'packed:',net.text([g[0]]),'hidden cosine:',(h[0]@hh[0])/(np.linalg.norm(h[0])*np.linalg.norm(hh[0])))
