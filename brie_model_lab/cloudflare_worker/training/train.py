"""Train the BRIE professional practice word decoder on CPU. Requires NumPy."""
from pathlib import Path
import numpy as np, json,base64
here=Path(__file__).parent
rng=np.random.default_rng(29)
vocab=['<s>','.']
def ids(words):
    for w in words:
        if w not in vocab:vocab.append(w)
    return [vocab.index(w) for w in words]
topics=[];facts=[]; examples=[]
prefixes=['','you should','the team should','and','','a first step is to']
for block in (here/'ethics.txt').read_text().strip().split('\n\n'):
    header,*lines=block.splitlines()
    key,title,aliases=header.split('|')
    topics.append(dict(id=key,title=title,aliases=aliases.split(','),source='acm',ids=[]))
    for line in lines:
        hints,text=line[1:].split('|')
        f=len(facts);topics[-1]['ids'].append(f)
        words=ids(text.split())
        facts.append(dict(kind=line[0],hints=hints,words=sorted(words)))
        for style in ([0,1,2,3,5] if line[0]=='!' else [0]):
            history=[0]*3
            for y in ids(prefixes[style].split())+words+[1]:
                examples.append([*history,f,style,y])
                history=[y,*history[:2]]
V=len(vocab);F=len(facts);N=3*V+F+6;D=768
data=np.array(examples)
x=data[:,:5]+[0,V,2*V,3*V,3*V+F];y=data[:,5]
coef=np.array([1,.75,.5,1.4,.65],dtype='f')[None,:,None]
W=rng.normal(0,.045,(N+V,D)).astype('f')
def pack():
    scale=np.max(abs(W),axis=1)/7
    q=np.rint(W/scale[:,None]).astype('int8')
    b=(q[:,::2]&15)|((q[:,1::2]&15)<<4)
    return q*scale[:,None],scale,base64.b64encode(b.tobytes()).decode()
for epoch in range(60):
    for batch in np.array_split(rng.permutation(len(x)),16):
        X=x[batch];Y=y[batch]
        h=np.tanh((W[X]*coef).sum(1))
        p=h@W[N:].T
        p=np.exp(p-p.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        p[np.arange(len(Y)),Y]-=1
        dh=(p@W[N:])*(1-h*h)
        lr=.041
        W[N:]-=lr*(p.T@h)
        for j in range(5):
            np.add.at(W,X[:,j],-lr*coef[0,j]*dh)
    Q,scale,packed=pack()
    pred=(np.tanh((Q[x]*coef).sum(1))@Q[N:].T).argmax(1)
    errors=int((pred!=y).sum())
    print(epoch+1,errors,flush=True)
    if errors==0:break
assert errors==0
model=dict(d=D,n=W.size,vocab=vocab,topics=topics,facts=facts,scale=scale.tolist(),packed=packed,epochs=epoch+1,examples=len(x))
out=here.parent/'src'/'practice_weights.js'
out.write_text('export default '+json.dumps(model,separators=(',',':'))+';\n')
print(W.size,len(x),out.stat().st_size)
