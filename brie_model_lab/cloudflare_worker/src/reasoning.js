import {speak, metadata} from './decoder.js';
import {namedTopics} from './word.js';
export {metadata};
const capitalize=s=>s.charAt(0).toUpperCase()+s.slice(1);
const sentence=s=>capitalize(s)+'.';
const pairs=[
  ['taller','shorter','tallest','shortest'],['older','younger','oldest','youngest'],
  ['faster','slower','fastest','slowest'],['heavier','lighter','heaviest','lightest'],
  ['larger','smaller','largest','smallest'],['greater','less'],['hotter','colder','hottest','coldest'],
  ['higher','lower','highest','lowest'],['stronger','weaker','strongest','weakest'],
  ['before','after'],['above','below'],['inside']
];
const relations=pairs.flatMap(p=>p.slice(0,2)).join('|');
const name='([a-z][a-z0-9_-]{0,30})';
const relation='('+relations+')(?: than)?';
const edge=new RegExp('^'+name+' (?:is |comes )?'+relation+' '+name+'$','i');
const question=new RegExp('^(?:is|does) '+name+' (?:come )?'+relation+' '+name+'$','i');
const split=s=>s.trim().replace(/^(?:given that |if |suppose |assume )/i,'').split(/(?:[.,;?!\n]+|\s+and\s+)\s*/i).map(x=>x.trim()).filter(Boolean);
const lower=s=>s.toLowerCase();
const parse=s=>split(s).map(x=>x.match(edge));
function path(graph,start,end){
  const queue=[[start]], visited=new Set([start]);
  for(const p of queue){
    if(p.at(-1)===end)return p;
    for(const n of graph.get(p.at(-1))||[])if(!visited.has(n)){
      visited.add(n);queue.push([...p,n]);
    }
  }
}
function order(q,history,brief){
  const pieces=split(q), last=pieces.pop()||'';
  const ask=last.match(question),rank=last.match(/^(?:who|what|which(?: one)?) is (?:the )?(\w+)(?: of (?:them|all))?$/i);
  if(!ask&&!rank)return;
  const term=lower(ask?.[2]||rank[1]),pair=pairs.find(p=>p.includes(term));
  if(!pair||rank&&pair.indexOf(term)<2)return;
  let facts=pieces.map(x=>x.match(edge));
  if(!facts.length){
    const lastInput=history.filter(t=>t.role==='user').at(-1)?.content||'';
    facts=parse(lastInput);
    if(!facts.at(-1))facts.pop();
  }
  if(!facts.length||facts.length>20||facts.some(m=>!m||!pair.includes(lower(m[2]))))return;
  const graph=new Map(),labels=new Map();
  const reverse=pair.indexOf(term)%2;
  for(const [,a,r,b] of facts){
    for(const x of [a,b]){labels.set(lower(x),x);if(!graph.has(lower(x)))graph.set(lower(x),new Set());}
    const [u,v]=reverse===pair.indexOf(lower(r))?[lower(a),lower(b)]:[lower(b),lower(a)];
    graph.get(u).add(v);
  }
  for(const [u,ns] of graph)for(const v of ns)if(path(graph,v,u))return sentence(speak('conflict'));
  const clause=(a,b)=>speak('compare/'+pair[reverse],{a:labels.get(a),b:labels.get(b)});
  let result,proof;
  if(rank){
    const winners=[...graph.keys()].filter(u=>[...graph.keys()].every(v=>path(graph,u,v)));
    if(winners.length!==1)return 'There is no unique '+term+' based on those comparisons.';
    result=speak('rank/'+term,{a:labels.get(winners[0])});
    proof=[...graph].flatMap(([u,ns])=>[...ns].map(v=>clause(u,v)));
  }else{
    const a=lower(ask[1]),b=lower(ask[3]);
    if(a===b)return;
    const yes=path(graph,a,b),no=path(graph,b,a);
    if(!yes&&(!no||pair.length===1))return sentence(speak('unknown',{a:ask[1],b:ask[3]}));
    const chain=yes||no;
    result=speak(yes?'yes':'no',{fact:clause(chain[0],chain.at(-1))});
    proof=chain.slice(1).map((v,i)=>clause(chain[i],v));
  }
  return sentence(result)+(brief||proof.length<2?'':' '+proof.map(capitalize).join(' → ')+'.');
}
const num=x=>String(+x.toPrecision(8));
function circuit(q,brief){
  if(!/\b(?:series|parallel)\b/i.test(q)||!/(?:ohms?\b|Ω)/i.test(q)||/\b(?:ac|inductor|capacitor|phase|branch|mixed|kilo|milli|mega)\b|[-+]/i.test(q))return;
  const series=/\bseries\b/i.test(q);
  if(series===/\bparallel\b/i.test(q))return;
  const rs=[...q.matchAll(/(\d+(?:\.\d+)?)\s*(?:ohms?\b|Ω)/gi)].map(m=>+m[1]);
  const vs=[...q.matchAll(/(\d+(?:\.\d+)?)\s*v(?:olts?)?\b/gi)].map(m=>+m[1]);
  if(rs.length<2||rs.length>12||vs.length>1||q.match(/\d+(?:\.\d+)?/g)?.length!==rs.length+vs.length||!rs.every(r=>r>0))return;
  const R=series?rs.reduce((a,b)=>a+b):1/rs.reduce((a,b)=>a+1/b,0);
  const I=vs[0]/R,P=vs[0]*I;
  if(!Number.isFinite(R)||vs.length&&!Number.isFinite(P))return;
  const lines=[sentence(speak('quantity/resistance',{value:num(R)+' Ω'}))];
  if(vs.length)lines.push(sentence(speak('quantity/current',{value:num(I)+' A'})),sentence(speak('quantity/power',{value:num(P)+' W'})));
  if(!brief){
    lines.push((series?'R = '+rs.join(' + '):'R = 1 / ('+rs.map(r=>'1/'+r).join(' + ')+')')+' = '+num(R)+' Ω');
    if(vs.length)lines.push('I = '+vs[0]+' / '+num(R)+' = '+num(I)+' A','P = '+vs[0]+' × '+num(I)+' = '+num(P)+' W');
  }
  return 'For ideal DC resistors in '+(series?'series':'parallel')+'.\n'+lines.join('\n');
}
function explain(q,h,brief,explicit){
  const follow=/^(?:why|more|example|give me an example|explain more)[?.!]*$/i.test(q);
  const source=follow?h.filter(t=>t.role==='user').at(-1)?.content||'':q;
  const clean=lower(source).replace(/^\/reason\s+/,'').replace(/[?.!]+$/,'').trim();
  const raw=clean.replace(/^(?:what is|what are|explain|define|compare|tell me about|what s|what is the difference between|difference between|how does) /,'').replace(/^the difference between /,'').replace(/ (?:work|in simple terms|in detail|briefly)$/,'');
  const terms=raw.split(/ (?:and|vs\.?|versus|with) /).map(x=>x.replace(/^(?:a|an|the) /,''));
  if(terms.length>2)return;
  const keys=terms.map(x=>Object.keys(metadata.aliases).find(k=>metadata.aliases[k].includes(x)));
  const example=/example/i.test(q);
  if(example&&keys[0]==='transformer'&&!explicit)return;
  if(keys.every(Boolean)){
    return keys.map(k=>{
      const indices=example?[2]:follow?[1,2]:brief?[0]:/in detail/.test(clean)?[0,1,2]:[0,1];
      const line=indices.map(i=>sentence(speak(k+'/'+i))).join(' ');
      return (keys.length>1?capitalize(k)+'\n':'')+line;
    }).join('\n\n').replace(/\b(tcp|udp|dns|dhcp|ram|ssd)\b/gi,w=>w.toUpperCase()).replace(/\b(newtonian|laplace|fourier)\b/g,capitalize);
  }
  if(explicit&&terms.length===2){
    const found=terms.map(t=>namedTopics(t)[0]);
    if(found.every(t=>t&&!t.id.startsWith('zm'))&&found[0]!==found[1])
      return found.map(t=>t.title+'\n'+sentence(speak('scope/'+t.id+'/0'))).join('\n\n');
  }
}
// Positive Horn clauses over short literal phrases. Treat only supplied premises as facts.
function deduce(q,history,brief){
  const phrase='[a-z][a-z0-9 -]{0,48}';
  const pieces=q.replace(/,\s*then /ig,' then ').split(/[.;?\n]+/).map(s=>s.trim()).filter(Boolean);
  let goal=pieces.pop()?.match(/^(?:is it true that |does it follow that )(.+)$/i)?.[1];
  const m=q.match(/(?:^|[.;\n]\s*)is ((?:the )?[a-z][\w-]*) ([a-z][\w -]{0,48})\??$/i);
  if(!goal&&m)goal=m[1]+' is '+m[2];
  if(!goal||pieces.length>20||/\b(?:not|never|unless|or|except|sometimes|may|some)\b/i.test(q))return;
  if(!pieces.length){
    const prior=history.filter(t=>t.role==='user').at(-1)?.content||'';
    pieces.push(...prior.replace(/,\s*then /ig,' then ').split(/[.;?\n]+/).map(s=>s.trim()).filter(Boolean).slice(0,-1));
  }
  const facts=new Map(),rules=[],classes=[];
  for(const p of pieces){
    const rule=p.match(new RegExp('^if ('+phrase+') then ('+phrase+')$','i'));
    const cls=p.match(/^all ([a-z]+) are ([a-z]+)$/i);
    if(rule)rules.push([rule[1],rule[2]]);
    else if(cls)classes.push([cls[1],cls[2]]);
    else if(new RegExp('^'+phrase+'$','i').test(p))facts.set(lower(p),[p]);
    else return;
  }
  if(!facts.size||(!rules.length&&!classes.length))return;
  const singular=w=>w.replace(/ies$/i,'y').replace(/(?<!s)s$/i,'');
  const canon=s=>lower(s).replace(/ is (an? )?/,' is ').trim();

  for(const [k,v] of [...facts])facts.set(canon(k),v);
  for(let i=0;i<=pieces.length;i++){
    const size=facts.size;
    for(const [a,b] of rules)if(facts.has(canon(a))&&!facts.has(canon(b)))facts.set(canon(b),[...facts.get(canon(a)),b]);
    for(const [k,proof] of [...facts]){
      const item=k.match(/^([a-z][\w-]*) is ([a-z]+)$/);
      if(!item)continue;
      for(const [a,b] of classes)if(lower(singular(a))===item[2]){
        const next=speak('link',{a:proof[0].split(' ')[0],b:singular(b)}).replace(/ is a (?=[aeiou])/i,' is an ');
        if(!facts.has(canon(next)))facts.set(canon(next),[...proof,next]);
      }
    }
    if(size===facts.size)break;
  }
  const proof=facts.get(canon(goal));
  if(!proof)return 'That conclusion does not follow from the supplied premises alone.';
  const result=sentence(speak('yes',{fact:proof.at(-1)}));
  return brief?result:result+'\n'+proof.join(' → ')+'.';
}
function quantities(q,brief){
  const unit='(km|m|cm|kg|g|litres?|liters?|hours?|seconds?|minutes?|kwacha|dollars?|books?|bags?|boxes|pens?|pencils?|apples?|items?|tickets?|bottles?|students?|people|seats?|packs?|days?|v|a|w|ohms?)';
  if(/[-+%]|\b(?:not|except|discount|tax|per cent|half|double|more than|less than)\b/i.test(q))return;
  const values=[...q.matchAll(new RegExp('(\\d+(?:\\.\\d+)?)\\s*'+unit+'\\b','gi'))];
  if(values.length!==2||q.match(/\d+(?:\.\d+)?/g)?.length!==2)return;
  let [[,a,u],[,b,v]]=values;
  const same=lower(u).replace(/s$/,'')===lower(v).replace(/s$/,'');
  let op,label='total',suffix=v;
  if(same&&/\b(?:difference|how many more|how much more)\b/i.test(q)){op='minus';label='difference';if(+a<+b)[a,b]=[b,a];}
  else if(same&&/\b(?:left|remaining|remain)\b/i.test(q)&&/\b(?:gave|lost|sold|spent|used)\b/i.test(q)){op='minus';label='balance';}
  else if(same&&/\b(?:altogether|total|combined|in all)\b/i.test(q))op='sum';
  else if(!same&&/\b(?:each|every|per)\b/i.test(q)&&/\b(?:total|altogether|in all|how many|how much)\b/i.test(q)){
    if(/\b(?:divide|share|split|among|equally)\b/i.test(q))return;
    if(/^(?:kwacha|dollars?)$/i.test(u)||/\bper\b.*\d/i.test(q)){[a,b]=[b,a];suffix=u;}
    if(/^(?:kwacha|dollars?)$/i.test(suffix))label='cost';
    op='multiply';
  }else return;
  const n=op==='sum'?+a + +b:op==='minus'?a-b:a*b;
  if(!Number.isFinite(n))return;
  const value=num(n)+' '+suffix;
  return sentence(speak('quantity/'+label,{value}))+(brief?'':' '+sentence(speak(op,{a,b,value})));
}

export function reasonLocally(message,history,profile,mode){
  if(profile.shortcut||message.length>1200||/^\/(?:legal|scope)\b/i.test(message))return;
  if(/^\/reason$/i.test(message))return {reply:'Give me a chain of comparisons, an if–then problem, or two concepts to compare. For example, try “Uma is older than Lily. Lily is older than Max. Who is youngest?”',answerSource:'reason_help'};
  const explicit=/^\/reason\s+/i.test(message);
  const q=message.replace(/^\/reason\s+/i,'').trim();
  const brief=profile.brief&&!profile.steps;
  try {
    const proof=order(q,history,brief)||deduce(q,history,brief)||circuit(q,brief)||quantities(q,brief);
    if(proof)return {reply:proof,answerSource:'local_inference'};
    if(!explicit&&mode==='pentest-legal')return;
    const text=explain(q,history,brief,explicit);
    if(text)return {reply:profile.bullets?text.split('\n\n').map(t=>'- '+t).join('\n'):text,answerSource:'local_generation'};
  }catch(e){if(e.message!=='Uncertain prediction')throw e;}
  if(explicit)return {reply:'I could not establish an answer from that wording. Give the facts in separate sentences, followed by one question.',answerSource:'reason_clarification'};
}
