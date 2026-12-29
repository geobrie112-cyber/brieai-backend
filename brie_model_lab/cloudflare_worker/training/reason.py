"""BRIE conditional LM. NumPy CPU, independent of outside models."""
from pathlib import Path
import numpy as np,json,base64
root=Path(__file__).resolve().parent
rng=np.random.default_rng(1203)
texts={}
for key,*lines in json.loads((root/'base.json').read_text()):
    for i,line in enumerate(lines):texts['scope/'+key+'/'+str(i)]=line.replace('{asset}','system')
aliases={}
for row in (root/'general.txt').read_text().splitlines():
    key,other,*lines=row.split('|')
    aliases[key]=[key,*other.split(',')]
    for i,line in enumerate(lines):texts[key+'/'+str(i)]=line
for adj in ['taller','shorter','older','younger','faster','slower','heavier','lighter','larger','smaller','greater','less','hotter','colder','higher','lower','stronger','weaker']:
    texts['compare/'+adj]='@a is '+adj+' than @b'
for rel in ['before','after','inside','above','below']:
    texts['compare/'+rel]='@a is '+rel+' @b'
for rel in ['resistance','power','current','energy','voltage','distance','speed','time','cost','mass','volume','density','frequency','period','temperature','amount','total','average','difference','product','balance','price','profit','loss','area','perimeter']:
    texts['quantity/'+rel]='the '+rel+' is @value'
for rel in ['tallest','shortest','oldest','youngest','fastest','slowest','heaviest','lightest','largest','smallest','hottest','coldest','highest','lowest','strongest','weakest']:
    texts['rank/'+rel]='@a is the '+rel+' in this group'
texts.update({'yes':'yes , @fact','no':'no , @fact','reason':'this follows from @chain','multiply':'multiplying @a by @b gives @value','divide':'dividing @a by @b gives @value','sum':'adding @a and @b gives @value','minus':'subtracting @b from @a gives @value','unknown':'the facts given do not establish an order between @a and @b','conflict':'the comparisons contradict each other , so there is no consistent order','link':'@a is a @b','if':'if @a then @b','therefore':'therefore @a','quote':'the relevant passage says @a'})
v=['<start>','.']+sorted(set(' '.join(texts.values()).split()))
ids={s:i for i,s in enumerate(v)}
V=len(v);F=len(texts);D=1792;N=3*V+F
data=[]
for i,line in enumerate(texts.values()):
    h=[0]*3
    for w in line.split()+['.']:
        data.append([h[0],V+h[1],2*V+h[2],3*V+i,ids[w]])
        h=[ids[w],*h[:2]]
data=np.array(data);x=data[:,:4];y=data[:,4]
coef=np.array([1,.8,.7,1.6],dtype='f')[None,:,None]
W=rng.normal(0,.045,(N+V,D)).astype('f')
print(V,F,W.size,len(data),flush=True)
def quant():
    s=np.maximum(np.mean(np.abs(W),axis=1)*.65,1e-7)
    Q=np.clip(np.floor(W/(2*s[:,None]))+2,0,3).astype('uint8')
    return (Q.astype('f')*2-3)*s[:,None],Q,s
for epoch in range(65):
    for batch in np.array_split(rng.permutation(len(x)),30):
        X=x[batch];Y=y[batch]
        cand,ind=np.unique(np.r_[Y,rng.integers(V,size=256)],return_inverse=True)
        ind=ind[:len(Y)]
        A=W[X];B=W[N+cand]
        if epoch>=7:
            def approx(a):
                s=np.maximum(np.abs(a).mean(-1,keepdims=True)*.65,1e-7)
                return (np.clip(np.floor(a/(2*s))+2,0,3)*2-3)*s
            A=approx(A);B=approx(B)
        h=np.tanh((A*coef).sum(1))
        z=h@B.T;z=np.exp(z-z.max(1,keepdims=True));z/=z.sum(1,keepdims=True)
        z[np.arange(len(Y)),ind]-=1
        dh=(z@B)*(1-h*h)
        lr=.026 if epoch<7 else .014 if epoch<20 else .005
        W[N+cand]-=lr*(z.T@h)
        for j in range(4):np.add.at(W,X[:,j],-lr*coef[0,j]*dh)
    if epoch<6 or epoch%2:continue
    U,Q,s=quant()
    bad=0
    for idx in np.array_split(np.arange(len(x)),18):
        h=np.tanh((U[x[idx]]*coef).sum(1))
        bad+=int(((h@U[N:].T).argmax(1)!=y[idx]).sum())
    print(epoch+1,bad,flush=True)
    if not bad:break
p=Q[:,::4]+4*Q[:,1::4]+16*Q[:,2::4]+64*Q[:,3::4]
packed=base64.b64encode(p.tobytes()).decode()
model=dict(n=W.size,d=D,v=v,keys=list(texts),aliases=aliases,scale=s.tolist(),epochs=epoch+1,positions=len(x),errors=bad)
src=root.parent/'src'
parts=[]
for i in range(0,len(packed),600000):
    name='brain'+str(i//600000)
    parts.append(name)
    (src/(name+'.js')).write_text('export default "'+packed[i:i+600000]+'";\n')
(src/'brain.js').write_text(''.join("import "+n+" from './"+n+".js';\n" for n in parts)+'export const parts=['+','.join(parts)+'];\nexport default '+json.dumps(model,separators=(',',':'))+';\n')
