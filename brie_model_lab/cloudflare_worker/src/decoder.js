import model,{parts} from './brain.js';
const {d,v,keys,shortlist,scale,residual}=model;
const V=v.length,N=3*V+keys.length;
const packed=new Uint8Array(model.n/4);
let pos=0;
for(const part of parts){
  const s=atob(part);
  for(let i=0;i<s.length;i++)packed[pos++]=s.charCodeAt(i);
}
if(pos*4!==model.n||model.n!==(N+V)*d)throw Error('BRIE reasoning checkpoint mismatch');
const lookup=new Map(keys.map((k,i)=>[k,i]));
export const metadata={name:'brie-reason-1',parameters:model.n,words:V,contexts:keys.length,aliases:model.aliases};
const cache=new Map();
function row(i){
  if(cache.has(i))return cache.get(i);
  const a=new Float32Array(d),r=residual[i-N];
  for(let j=0,k=i*d/4;j<d;j+=4){
    const b=packed[k++];
    for(let z=0;z<4;z++)a[j+z]=(2*((b>>(2*z))&3)-3)*scale[i]+(r?r[j+z]:0);
  }
  if(cache.size>=768)cache.delete(cache.keys().next().value);
  cache.set(i,a);
  return a;
}
// Only numeric activations are cached. Names and calculated results never enter model state.
export function speak(key,slots={}){
  const i=lookup.get(key);
  if(i===undefined)throw Error('Uncertain prediction');
  const f=row(3*V+i),options=shortlist[i].map(id=>[id,row(N+id)]);
  const h=new Float32Array(d),out=[];
  let a=0,b=0,c=0;
  for(let step=0;step<48;step++){
    const u=row(a),w=row(V+b),x=row(2*V+c);
    for(let k=0;k<d;k++)h[k]=Math.tanh(u[k]+.8*w[k]+.7*x[k]+1.6*f[k]);
    let best=-Infinity,t;
    for(const [id,r] of options){
      let score=0;
      for(let k=0;k<d;k++)score+=r[k]*h[k];
      if(score>best){best=score;t=id;}
    }
    if(t===1&&out.length)return out.join(' ').replaceAll(' ,',',');
    const word=v[t];
    if(!word||word.startsWith('@')&&slots[word.slice(1)]==null)throw Error('Uncertain prediction');
    out.push(word.startsWith('@')?slots[word.slice(1)]:word);
    c=b;b=a;a=t;
  }
  throw Error('Uncertain prediction');
}
