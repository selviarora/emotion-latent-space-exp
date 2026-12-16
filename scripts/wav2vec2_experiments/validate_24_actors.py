"""Does the angry - happy direction hold for actors it was not built from?
Uses the 384 clip embeddings in embeddings/ (24 RAVDESS actors). Needs only numpy.
Run from the repo root: python scripts/wav2vec2_experiments/validate_24_actors.py
"""
import glob, os, re
import numpy as np
u=lambda v:v/np.linalg.norm(v,axis=-1,keepdims=True); rng=np.random.default_rng(0)
def data(kind):
    X=[];y=[];a=[];m=[]
    for f in sorted(glob.glob(f'embeddings/actor*/*_i*_{kind}.npy')):
        e,i,s,r=re.search(r'(\w+?)_i(\d+)_s(\d+)_r(\d+)_',os.path.basename(f)).groups()
        X.append(np.load(f,allow_pickle=False).ravel()); y.append(e=='angry'); a.append(re.search(r'actor(\d+)',f)[1]); m.append((i,s,r))
    return np.array(X,float),np.array(y),np.array(a),np.array(m)
def loao(X,y,a,cent):
    # axis from the other actors; paired = same actor, sentence, intensity, take
    ok=[];pr=[]
    for k in np.unique(a):
        tr=a!=k; ax=np.mean([u(X[(a==j)&y].mean(0)-X[(a==j)&~y].mean(0)) for j in np.unique(a[tr])],0)
        t=a==k; s=X[t]@ax; pr.append(np.mean([s[y[t]][i]>s[~y[t]][i] for i in range(y[t].sum())]))
        if cent: ok.append(np.mean((s>s.mean())==y[t]))
        else:
            q=X[tr]@ax; th=(q[y[tr]].mean()+q[~y[tr]].mean())/2; ok.append(np.mean((s>th)==y[t]))
    return np.mean(ok),np.mean(pr),sum(p>.5 for p in pr)
for kind in('layer5','prosody'):
    X,y,a,m=data(kind); print(kind,X.shape,'clips',y.sum(),(~y).sum(),'norms %.2f'%np.linalg.norm(X,axis=1).mean())
    if kind=='prosody': X=(X-X.mean(0))/(X.std(0)+1e-9); Pz=X.copy()
    else: L=X
    print('  new-actor accuracy, fixed cutoff %.3f'%loao(X,y,a,False)[0],'| centred per actor %.3f paired %.3f actors>half %d'%loao(X,y,a,True))
    N=[]
    for _ in range(200):
        z=y.copy()
        for k in np.unique(a):
            i=np.where((a==k)&y)[0]; j=np.where((a==k)&~y)[0]; f=rng.random(len(i))<.5; z[i[f]]=False; z[j[f]]=True
        N.append(loao(X,z,a,True)[1])
    print('  shuffled paired: mean %.3f, max of 200 %.3f'%(np.mean(N),max(N)))
# remove what the 8 prosody numbers explain, fit on other actors only
X,y,a=L,y,a; ok=[]
for k in np.unique(a):
    tr=a!=k; B=np.c_[Pz,np.ones(len(Pz))]; W=np.linalg.lstsq(B[tr],X[tr],rcond=None)[0]; Rz=X-B@W
    ax=np.mean([u(Rz[(a==j)&y].mean(0)-Rz[(a==j)&~y].mean(0)) for j in np.unique(a[tr])],0); s=Rz[a==k]@ax; yy=y[a==k]; ok.append(np.mean(s[yy]>s[~yy]))
print('layer5 with prosody numbers regressed out: paired %.3f'%np.mean(ok),'actors>half',sum(o>.5 for o in ok))
A = np.stack([u(L[(a == k) & y].mean(0) - L[(a == k) & ~y].mean(0)) for k in np.unique(a)])
off = (A @ A.T)[~np.eye(len(A), dtype=bool)]
print('agreement across %d actors: cosine %.2f, R %.2f (random about %.2f)' % (len(A), off.mean(), np.linalg.norm(A.mean(0)), len(A) ** -.5))
