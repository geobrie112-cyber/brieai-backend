import model from './practice_weights.js';
const {vocab, d, facts, scale, packed} = model;
const V=vocab.length, N=3*V+facts.length+6;
const raw=atob(packed);
const rows=new Float32Array(model.n);
if(raw.length*2!==rows.length||rows.length!==(N+V)*d)throw Error('Invalid practice model');
for(let i=0;i<rows.length;i++){
  const bits=raw.charCodeAt(i>>1)>>((i&1)*4);
  rows[i]=((bits<<28)>>28)*scale[Math.floor(i/d)];
}
export const practice=model;
// The model predicts order and stopping. Restrict decoding to the concept's
// vocabulary and check multiplicity so missing or duplicated terms fail closed.
const lead=['','you should','the team should','and','','a first step is to'];
export function practiceText(id,style){
  const f=facts[id];
  if(f.kind!=='!')style=0;
  const bag=f.words.concat(lead[style].split(' ').filter(Boolean).map(w=>vocab.indexOf(w)));
  const candidates=[1,...new Set(bag)], out=[], h=new Float32Array(d);
  let a=0,b=0,c=0;
  const fi=(3*V+id)*d, si=(3*V+facts.length+style)*d;
  for(let step=0;step<=bag.length;step++){
    for(let j=0;j<d;j++)h[j]=Math.tanh(rows[a*d+j]+.75*rows[(V+b)*d+j]+.5*rows[(2*V+c)*d+j]+1.4*rows[fi+j]+.65*rows[si+j]);
    let best=-Infinity,next;
    for(const t of candidates){
      let z=0,k=(N+t)*d;
      for(let j=0;j<d;j++)z+=rows[k+j]*h[j];
      if(z>best){best=z;next=t;}
    }
    if(next===1){
      if(out.length!==bag.length||out.slice().sort().join()!==bag.sort().join())return null;
      return out.map(t=>vocab[t]).join(' ');
    }
    out.push(next);
    c=b;b=a;a=next;
  }
  return null;
}
