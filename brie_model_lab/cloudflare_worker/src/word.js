import {WORD,packed} from './word_weights.js';

import {practice,practiceText} from './practice.js';
const {d:D,vocab,scales,bias}=WORD;
const facts=WORD.facts.slice(), topics=WORD.topics.slice();
const V=vocab.length, F=facts.length, N=3*V+F+WORD.styles.length;
const lookup=new Map(vocab.map((w,i)=>[w,i]));
const dot=lookup.get('.'),comma=lookup.get(','),and=lookup.get('and'),then=lookup.get('then');
const auxiliaries=['you','should','the','team','.',',','then','and','a','first','step','is','to','it','helps'].map(w=>lookup.get(w)).filter(w=>w!==undefined);
const rows=new Float32Array(scales.length*D);
let cursor=0;
for(const part of packed){
  const bytes=atob(part);
  for(let i=0;i<bytes.length;i++){
    const scale=scales[Math.floor(cursor/D)], x=bytes.charCodeAt(i);
    rows[cursor++]=((x<<28)>>28)*scale;
    rows[cursor++]=((x<<24)>>28)*scale;
  }
}
if(cursor!==rows.length||rows.length+V!==WORD.n||scales.length!==N+V)throw Error('BRIE word checkpoint dimensions');
const lexicon=facts.map(f=>[...new Set(f.words.concat(auxiliaries))]);
const extended=new Set(vocab);
for(const f of practice.facts){
  const terms=f.words.map(i=>practice.vocab[i]);
  terms.forEach(w=>extended.add(w));
  facts.push({...f,words:terms.map(w=>lookup.get(w)??-1),hints:f.hints+' '+terms.join(' ')});
}
for(const t of practice.topics)topics.push({...t,ids:t.ids.map(i=>i+F)});
export const wordModel={name:'brie-scope-word-v2.2',base:WORD.name,baseParameters:WORD.n,practiceParameters:practice.n,parameters:WORD.n+practice.n,words:extended.size,topics:topics.length,concepts:facts.length};
export {topics};
export const references=WORD.sources;

// Conditional word generation. Each fact supplies an unordered local vocabulary.
// At each step the network chooses the next token and when to stop.
export function decode(fid,style=0) {
  if(fid>=F)return practiceText(fid-F,style);
  const f=facts[fid], candidates=lexicon[fid], tokens=[];
  const h=new Float32Array(D);
  const f0=(3*V+fid)*D, s0=(3*V+F+style)*D;
  let a=0,b=0,c=0;
  for(let step=0;step<=f.words.length+9;step++){
    const i1=a*D,i2=(V+b)*D,i3=(2*V+c)*D;
    for(let j=0;j<D;j++)h[j]=Math.tanh(1.45*rows[f0+j]+.6*rows[s0+j]+rows[i1+j]+.74*rows[i2+j]+.5*rows[i3+j]);
    let best=0,high=-Infinity;
    for(let i=0;i<candidates.length;i++){
      const id=candidates[i],k=(N+id)*D;
      if((step===0&&(id===dot||(style===3&&id!==comma&&id!==and)))||
         (style===3&&step===1&&a===comma&&id!==then)){
        continue;
      }
      let z=bias[id];
      for(let j=0;j<D;j++)z+=rows[k+j]*h[j];
      if(z>high){high=z;best=i;}
    }
    c=b;b=a;a=candidates[best];
    if(a===dot){
      if(!tokens.length||!f.required.every(t=>tokens.includes(t)))return null;
      const result=tokens.map(t=>vocab[t]).join(' ').replaceAll(' ,',',');
      if(style===3&&!/^(?:and |, then )/.test(result))return null;
      if(style!==3&&/^(?:and |,|then )/.test(result))return null;
      // Check subject, predicate and length without keeping ordered target strings.
      const core=result.replace(/^(?:(?:the team|you) should |and |, then |it helps to |a first step is to )/,'');
      const words=core.replaceAll(',',' ,').split(' ');
      if(words.length!==f.length||!f.initial.includes(lookup.get(words[0])))return null;
      return result;
    }
    tokens.push(a);
  }
  return null;
}

function normalize(s){
  return s.toLowerCase().replaceAll('authoris','authoriz').replaceAll('licence','license')
    .replaceAll('cybersecurity','cyber security').replace(/[^a-z0-9]+/g,' ').trim();
}
// Auxiliary question -> topic task, trained jointly with word generation.
// Score only topic tokens. Treat low confidence and unknown wording as ambiguous.
const weak=new Set(WORD.weak);
export function classify(message){
  const words=[...new Set(normalize(message).split(' '))].filter(w=>!weak.has(w));
  const ids=words.map(w=>lookup.get(w)).filter(id=>id!==undefined);
  if(!ids.length)return null;
  const offset=(N-1)*D;
  const h=new Float32Array(D);
  for(const id of ids){
    for(let j=0,k=id*D;j<D;j++,k++)h[j]+=rows[k]+rows[k+V*D]+rows[k+2*V*D];
  }
  const factor=.65/Math.sqrt(ids.length);
  for(let j=0;j<D;j++)h[j]=Math.tanh(h[j]*factor+rows[offset+j]);
  let best=0;
  const scores=WORD.topics.map((_,i)=>{
    let score=bias[1+i],k=(N+1+i)*D;
    for(let j=0;j<D;j++)score+=h[j]*rows[k+j];
    return score;
  });
  for(let i=1;i<scores.length;i++)if(scores[i]>scores[best])best=i;
  const confidence=1/scores.reduce((s,x)=>s+Math.exp(x-scores[best]),0);
  return {topic:topics[best],confidence,recognized:ids.length,coverage:ids.length/words.length};
}
const whole=(s,word)=>(' '+s+' ').includes(' '+word+' ');
const phrases=topics.map(tp=>[tp.title,...tp.aliases].map(normalize));
const matchTerms=topics.map((tp,i)=>phrases[i].map(p=>[p,p.split(' ').length]));
const generic=new Set(['assessment','ethics','security']);
export function namedTopics(message){
  const s=normalize(message);
  const matches=[];
  for(const [i,keys] of matchTerms.entries()){
    let score=0;
    for(const [term,n] of keys)if(whole(s,term))score=Math.max(score,n);
    if(score)matches.push({tp:topics[i],score});
  }
  const specific=matches.filter(x=>!generic.has(x.tp.id));
  if(specific.length>1){
    // A broad keyword inside a more precise phrase is not a second question.
    const retained=specific.filter(item=>!specific.some(other=>item.score<other.score&&
      other.tp.aliases.some(a=>whole(s,normalize(a))&&item.tp.aliases.some(b=>whole(normalize(a),normalize(b))))));
    if(retained.length)return retained.sort((a,b)=>b.score-a.score||Number(WORD.topics.includes(a.tp))-Number(WORD.topics.includes(b.tp))).map(x=>x.tp);
  }
  if(specific.length)return specific.sort((a,b)=>b.score-a.score||Number(WORD.topics.includes(a.tp))-Number(WORD.topics.includes(b.tp))).map(x=>x.tp);
  return matches.sort((a,b)=>b.score-a.score||Number(WORD.topics.includes(a.tp))-Number(WORD.topics.includes(b.tp))).map(x=>x.tp);
}
export const byTopic=new Map(topics.map(t=>[t.id,t]));
const factTerms=facts.map(f=>new Set(f.hints.split(' ')));
function relevance(words,i) {
  let score=0;
  for(const term of words){
    if(factTerms[i].has(term))score+=3;
    else if(term.length>=4&&facts[i].words.includes(lookup.get(term)))score++;
  }
  return score;
}
const entity=/\b(?:university portal|school website|web application|website|portal|application|mobile app|app|server|network|device|laptop|phone|service|account|platform|system)\b/i;
function polished(text,asset){
  const clean=text.replaceAll('{asset}',asset).replace(/\b(?:zambia|zambian|nist)\b/g,w=>w==='nist'?'NIST':'Z'+w.slice(1))
    .replace(/\b(?:cyber crimes act|cyber security act|data protection act)\b/g,v=>v.replace(/\b\w/g,c=>c.toUpperCase()))
    .replace(/\bthe act lists\b/g,'the Act lists');
  return clean.charAt(0).toUpperCase()+clean.slice(1)+'.';
}
function relevant(tp,words,kind){
  const subset=tp.ids.filter(i=>facts[i].kind===kind);
  return subset.sort((a,b)=>relevance(words,b)-relevance(words,a));
}
function plan(tp,q,profile,more){
  const words=new Set(q.split(' ').filter(w=>w.length>=3));
  const actions=relevant(tp,words,'!');
  const statements=relevant(tp,words,'=');
  const explain=/\b(?:why|meaning|define|what is|what are|explain|mean|definition|difference)\b/.test(q);
  const practical=/\b(?:steps?|checklist|how (?:do|can|to)|what should|what do|what if|guide me|action|first|start)\b/.test(q);
  const legal=tp.id.startsWith('zm');
  const comparative=/\b(?:vs|versus|difference|compare|between|together)\b/.test(q);
  const detail=more||/\b(?:detailed|detail|fully|comprehensive|all steps|checklist)\b/.test(q);
  const short=!detail&&(profile.brief||/\b(?:brief|short|one sentence|summarize)\b/.test(q));
  const reasonFirst=legal||comparative||profile.order==='reason'||(/\b(?:why|meaning|define|what is|what are)\b/.test(q)&&!/\b(?:steps?|phases|stages|checklist)\b/.test(q))||(!practical&&profile.order!=='actions'&&(profile.order==='reason'||!profile.steps));
  const selected=[];
  if(tp.id==='limits'&&/positive/.test(q)&&/negative/.test(q))return [tp.ids[1],tp.ids[2],...(!short?[tp.ids[3]]:[])];
  if(tp.id==='zmpermit')return tp.ids.slice(0,short?1:detail?4:3);
  if(tp.id==='cia')return tp.ids.slice(0,detail?5:3);
  if(tp.id==='assessment'&&/\b(?:steps?|phases|stages)\b/.test(q))return tp.ids.slice(1,4);
  if(['identity','threat'].includes(tp.id)&&!practical&&!short&&(!/\bexample\b/.test(q)||comparative))return tp.ids.slice(0,3);
  if(reasonFirst)selected.push(statements[0]);
  if(tp.id==='intent'&&/good intent|motive/.test(q))selected.unshift(tp.ids[0]);
  if(tp.id==='mfa'&&/password/.test(q))selected.unshift(tp.ids[0],tp.ids[1]);
  if(tp.id==='permission'&&/who|approver|signer/.test(q))selected.unshift(tp.ids[2],tp.ids[1]);
  if(tp.id==='disclosure'&&/found|accident|notice|discovered|report/.test(q))selected.unshift(tp.ids[1],tp.ids[2],tp.ids[3]);
  if(tp.id==='privacy'&&/screenshot|unexpected/.test(q))selected.unshift(tp.ids[1],tp.ids[2]);
  if(tp.id==='contact'&&/permission|testing|authorize/.test(q))selected.unshift(tp.ids[1]);
  if(tp.id==='schedule'&&/expired|ended|closed|overrun|extension|continue/.test(q))selected.unshift(tp.ids[1],tp.ids[3]);
  if(tp.id==='change'&&/revok|withdr|cancel/.test(q))selected.unshift(tp.ids[1]);
  if(tp.id==='pause')selected.unshift(tp.ids[1],tp.ids[2]);
  if(tp.id==='scope'&&/staging|production/.test(q))selected.unshift(tp.ids[3],tp.ids[5]);
  if(tp.id==='permission'&&/university|college|school|classmate/.test(q))selected.unshift(tp.ids[5],tp.ids[1]);
  if(tp.id==='permission'&&/verbal|phone|call|oral/.test(q))selected.unshift(tp.ids[1],tp.ids[2]);
  if(tp.id==='retest'&&/expir|closed|ended/.test(q))selected.unshift(tp.ids[5]);
  if(tp.id==='evidence'&&/custody|collected|trace|hand/.test(q))selected.push(tp.ids[3]);
  if(tp.id==='confidentiality'&&/nda|permission|authorize/.test(q))selected.unshift(tp.ids[0],tp.ids[2]);
  if(tp.id==='continuity'&&/\brto\b.*\brpo\b|\brpo\b.*\brto\b/.test(q))selected.push(statements[1]);
  const cap=short?1:detail?6:3;
  if(!reasonFirst&&!explain&&profile.order!=='actions'&&!profile.steps&&!short&&practical&&!detail){
    selected.push(actions.shift(),actions.shift(),statements[0]);
  }
  if(more&&actions.length>2)actions.push(...actions.splice(0,2));
  selected.push(...actions);
  if(detail)selected.push(...statements);
  const ordered=[...new Set(selected.filter(i=>i!=null))];
  // Preserve dependencies in a procedure. Two items about different aspects
  // of a question can both be important without implying an order in time.
  if(!legal&&profile.order==='actions'&&tp.id!=='pause'&&tp.id!=='change')
    ordered.sort((a,b)=>Number(facts[a].kind==='=')-Number(facts[b].kind==='='));
  return ordered.slice(0,cap);
}
export function generate(tps,message,profile={},more=false) {
  const q=normalize(message);
  const asset=q.match(entity)?.[0]||'system';
  const steps=profile.steps||/\bsteps?\b/.test(q);
  const bullets=profile.bullets||steps||/\b(?:bullets?|list|checklist|steps?)\b/.test(q);
  const lines=[];
  const selected=[];
  for(const tp of tps){
    let ids=plan(tp,q,profile,more);
    if(tps.length>1)ids=ids.slice(0,more?3:2);
    if(!more&&/\b(?:example|examples)\b/.test(q)){
      const example=tp.ids.find(i=>factTerms[i].has('example'));
      if(example!==undefined)ids=[example,...ids.filter(i=>i!==example)].slice(0,2);
    }
    for(let i=0;i<ids.length;i++){
      const fid=ids[i],action=facts[fid].kind==='!';
      let style=0;
      if(action&&!bullets){
        if(/\b(?:we|our|team|company)\b/.test(q))style=2;
        else if(/\b(?:start|begin)\b/.test(q)&&i===0&&!facts[fid].words.includes(lookup.get('first')))style=5;
        else if(/\b(?:i|me|my)\b/.test(q))style=1;
      }
      let clause=decode(fid,style);
      if(!clause&&style!==0)clause=decode(fid,0);
      if(!clause)return null;
      selected.push(fid);
      const next=ids[i+1];
      if(!bullets&&action&&next!=null&&next>fid&&facts[next].kind==='!'&&
          !clause.includes(' and ')&&facts[next].words.length+clause.split(' ').length<=25){
        const tail=decode(next,3);
        if(tail){
          clause+=(tail.startsWith(',')?'':' ')+tail;
          i++;
          selected.push(next);
        }
      }
      if(!bullets&&action&&ids[i+1]!=null&&facts[ids[i+1]].kind==='='){
        const why=decode(ids[i+1],4);
        if(why){
          lines.push(polished(clause,asset));
          selected.push(ids[++i]);
          clause=why;
        }
      }
      lines.push(polished(clause,asset));
    }
  }
  const text=bullets?lines.map((s,i)=>(steps?(i+1)+'. ':'• ')+s).join('\n'):lines.join(' ');
  return {text,concepts:selected};
}
