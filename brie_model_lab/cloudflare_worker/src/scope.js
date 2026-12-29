import { SCOPE } from './scope_weights.js';

const {cards, sources, vocab, width:W, hidden:H, context:limit} = SCOPE;
const ids = new Map(vocab.map((w,i)=>[w,i]));
export const specialist = {name:SCOPE.name, parameters:SCOPE.n, contextWords:limit,
  topics:cards.length, domain:'Penetration testing authorization, privacy and reporting'};
export function tokens(s) {
  return s.toLowerCase().replaceAll('authoris','authoriz').replaceAll('licence','license')
    .replaceAll('cybersecurity','cyber security').match(/[a-z0-9]+/g)||[];
}

function unpack({data,scale,shape}) {
  const bytes=atob(data);
  if (bytes.length!==shape.reduce((a,b)=>a*b,1)) throw Error('BRIE Scope tensor dimensions');
  const arr=new Float32Array(bytes.length);
  for(let i=0;i<arr.length;i++){
    const b=bytes.charCodeAt(i);
    arr[i]=(b<128?b:b-256)*scale;
  }
  return arr;
}
const [E,A,b,U,c]=SCOPE.tensors.map(unpack);

// The last two words retain position. The context pool uses the same weights and
// L2 normalization as training. A case may only complete with a known lesson token.
export function predict(text) {
  const words=tokens(text).slice(1-limit);
  const indices=words.map(w=>ids.get(w)??1);
  const counts=new Map();
  for(const t of indices)counts.set(t,(counts.get(t)??0)+SCOPE.weights[t]);
  let norm=0;
  for(const n of counts.values())norm+=n*n;
  norm=Math.max(1,Math.sqrt(norm));
  const x=new Float32Array(3*W);
  for(const [t,n] of counts) {
    const factor=n/norm;
    for(let j=0;j<W;j++)x[j]+=E[t*W+j]*factor;
  }
  const prev=indices.at(-1)??0;
  x.set(E.subarray(3*W,4*W),W);
  x.set(E.subarray(prev*W,(prev+1)*W),2*W);
  const h=b.slice();
  for(let i=0;i<x.length;i++){
    const value=x[i], offset=i*H;
    for(let j=0;j<H;j++)h[j]+=value*A[offset+j];
  }
  for(let j=0;j<H;j++)h[j]=Math.tanh(h[j]);
  const choices=cards.map((card,i)=>{
    const t=5+i;
    let score=c[t];
    for(let j=0;j<H;j++)score+=h[j]*U[t*H+j];
    return {card,score};
  }).sort((a,b)=>b.score-a.score);
  const top=choices[0].score;
  const prob=1/choices.reduce((s,x)=>s+Math.exp(x.score-top),0);
  return {card:choices[0].card, alternative:choices[1].card, probability:prob,
    recognized:indices.filter(i=>SCOPE.weights[i]>.45).length};
}

const brand = 'BRIE Scope · ';
const subject = /\b(?:pen(?:etration)?[- ]?test(?:ing|s|er|ers)?|rules of engagement|vulnerability disclosure|bug bounty|cyber crimes? act|cyber security act|ethical hacking)\b/i;
const cues = /\b(?:authoriz\w*|permission\w*|access|approve\w*|approval|consent|authority|allowed|signed|assets?|scope|exclu\w*|boundar\w*|domain\w*|environments?|site|website|portal|network|tenants?|infrastructure|shared|third part\w*|cloud|vendor\w*|hosting|provider\w*|contracts?|confidential\w*|terms|nda|roe|agreement|engagement|responsibilit\w*|assessment|plan|window|schedule\w*|hours?|time zone|end time|after midnight|expir\w*|withdraw\w*|revok\w*|pause|stop|outage|disrupt\w*|incident\w*|emergency|unavailable|offline|personal|customer\w*|record\w*|privacy|process\w*|pii|information|data|evidence|screenshots?|mask\w*|redact\w*|custody|transfer|handover|retention|retain\w*|backups?|disposal|delete\w*|preserv\w*|material|copies|destroy|keep|files|summary|report\w*|management|finding\w*|limitations|disclos\w*|publish\w*|posting|bounty|vulnerabilit\w*|polic\w*|harbo\w*|notify|retest\w*|remediat\w*|patch\w*|fix\w*|follow up|zambia\w*|lusaka|licens\w*|section|act|service\w*|law\w*|legal\w*)\b/;
const zambia = /\b(?:zambia|zambian|lusaka)\b/;
const statute = /\b(?:acts?|laws?|statut\w*|licens\w*|regulations?|section\w*|legislation|jurisdiction|legal in)\b/;
const titles = cards.map(c=>tokens(c.title).join(' '));
const byId = id=>cards.find(c=>c.id===id);
const general = 'General planning guidance. Confirm the applicable law and terms with a qualified local adviser.';
const local = 'Check current Zambian law and your specific circumstances with a qualified local adviser.';
const templates = {
  permission:'Request for written authorization\n\nI request permission from [owner or delegate] for [named team] to assess [listed assets] for [purpose] during [dates, hours and time zone]. Activities are limited to [approved activities]. We will exclude [exclusions], follow [data and reporting terms] and pause on [stop conditions].\n\nEmergency contact [contact] · Decision [pending] · Approver [name and role] · Signature and date [pending]\n\nThis draft does not grant permission.',
  rules:'Draft rules of engagement\n\n1. Purpose and responsible parties [names and roles]\n2. Included and excluded assets [lists]\n3. Permitted activities and limits [agreed terms]\n4. Window [start, end and time zone]\n5. Stop and escalation procedure [conditions and contacts]\n6. Evidence, privacy and disposal [terms]\n7. Recovery, report recipients and follow-up [owners]\n8. Approvals [pending signatures and dates]',
  report:'Assessment report outline\n\n1. Executive summary and business impact\n2. Authorization, dates and boundaries\n3. Verified findings and minimized evidence\n4. Exclusions, uncertainties and limitations\n5. Recommendations, owners and due dates\n6. Agreed retest and distribution list',
};
function sourceFor(card) {
  const [title,url]=sources[card.source];
  return {title,url,provider:'BRIE Scope'};
}
function lesson(card,action,profile,modelUsed) {
  const source=sourceFor(card);
  let lines=[card.short];
  if(action==='example')lines=[card.example];
  else if(action==='quiz')lines=[card.quiz,'Reply “show answer” to check your reasoning.'];
  else if(action==='solution')lines=[card.solution];
  else if(action==='template'&&templates[card.id])lines=[templates[card.id]];
  else if(!profile.brief||action==='detail')lines.push(card.detail);
  if(profile.bullets&&lines.length>1)lines=lines.map(line=>'• '+line);
  const reference=card.source==='guide'?general:local;
  return {reply:brand+card.title+'\n\n'+lines.join('\n\n')+'\n\n'+source.title+'\n'+reference,
    sources:[source],answerSource:'scope_lesson',topic:card.id,modelUsed};
}
function clarify(message,modelUsed=false){
  return {reply:brand+'Choose a topic\n\n'+message,answerSource:'scope_clarification',sources:[],modelUsed};
}
const overview='A penetration test is an authorized assessment of the security of a defined system. I cover permission, scope, privacy and reporting. I can explain selected Zambian laws. For a particular case, verify current requirements with a qualified local adviser.\n\nAsk “Who can sign a permission letter?” or choose a number.\n\n'+cards.map((card,i)=>(i+1)+'. '+card.title).join('\n')+'\n\nTry “example”, “quiz me” or “next” after a lesson with recent chat enabled.';
const country='Which country applies? My country-specific references cover Zambia only. For another country, check its current rules with a qualified local adviser. You can also ask about general planning or written permission.';

// Select a reference-backed lesson. No generated legal text, tools or remote fallback.
export function scopeAnswer(message,mode,history,profile){
  const prefix=/^\/legal(?:\s+|$)/i;
  const q=tokens(message.replace(prefix,'')).join(' ');
  const previous=history.filter(t=>t.role==='assistant').at(-1)?.content||'';
  const prior=cards.find(c=>previous.startsWith(brand+c.title+'\n'));
  const follow=/^(?:please )?(?:give me an? example|example|show (?:an? )?example|quiz me|quiz|test me|answer|show (?:the )?answer|solution|tell me more|more|explain|explain more|next(?: topic)?|template|[1-9]|1[0-7])$/.test(q);
  const continuing=previous.startsWith(brand)&&(follow||titles.includes(q)||
    (/^BRIE Scope · (?:Choose a topic|Study guide)/.test(previous)&&cues.test(q)));
  if(mode!=='pentest-legal'&&!prefix.test(message)&&!subject.test(message)&&!continuing)return null;
  if(!q||/^(?:help|start|topics|list(?: topics)?|overview|menu|(?:legal )?(?:penetration test(?:ing)?|pen ?test(?:ing)?)|where do i start|what is (?:a )?(?:penetration test|pen ?test)(?:ing)?)$/.test(q))
    return {reply:brand+'Study guide\n\n'+overview,sources:[],answerSource:'scope_menu',modelUsed:false};
  if(/^(?:[1-9]|1[0-7])$/.test(q))return lesson(cards[Number(q)-1],'',profile,false);
  if(follow&&prior){
    const action=/example/.test(q)?'example':/quiz|test me/.test(q)?'quiz':/answer|solution/.test(q)?'solution':/template/.test(q)?'template':'detail';
    return lesson(/next/.test(q)?cards[(cards.indexOf(prior)+1)%cards.length]:prior,action,profile,false);
  }
  if(/\b(?:exploit code|payloads?|attack instructions|bypass|malware|commands?|break into|hack into)\b/.test(q))
    return clarify('This study mode covers the legal side of penetration testing only. Ask about authorization, scope boundaries, handling data or reporting a concern.');
  if(q.split(' ').length>=limit)return clarify('Please ask about one issue in under 64 words. Leave out real names and confidential details.');
  if(!cues.test(q)&&!subject.test(q)&&!titles.includes(q))return clarify('Ask about written permission, test boundaries, evidence handling or reporting. Type “/legal” for the study guide.');
  const zm=zambia.test(q);
  if(zm&&/^(?:what about |in )?(?:zambia|lusaka)$/.test(q)){
    if(previous.startsWith(brand+'Choose a topic')&&previous.includes('Which country')){
      const original=history.filter(t=>t.role==='user').at(-1)?.content;
      if(original&&!zambia.test(original.toLowerCase()))return scopeAnswer(original+' in Zambia','pentest-legal',[],profile);
    }
    return clarify('For Zambia, choose 15 for lawful access, 16 for service licensing or 17 for data protection.');
  }
  if(!zm&&(statute.test(q)||/\blegal\b.*\bin\b/.test(q)))return clarify(country);
  const result=predict(q);
  const exact=titles.indexOf(q);
  let card=cards[exact]||result.card;
  let resolved=exact!==-1;
  // Resolve unambiguous labels and statutory jurisdictions before showing a source.
  if(zm&&/\b(?:licens\w*|sections? 4[12]|as a service|cyber security services?|provide security services)\b/.test(q)){card=byId('zmpermit');resolved=true;}
  else if(zm&&/\b(?:personal|data protection|privacy|section 12|processing|customer information)\b/.test(q)){card=byId('zmprivacy');resolved=true;}
  else if(zm&&/\b(?:access|authority|legal|lawful|cyber crimes?|section 3)\b/.test(q)){card=byId('zmaccess');resolved=true;}
  else if(/\b(?:outage|offline|service disruption|emergency stop|went down)\b/.test(q)){card=byId('pause');resolved=true;}
  else if(/\b(?:withdrew|withdraw\w*|revok\w*)\b/.test(q)){card=byId('change');resolved=true;}
  else if(/\b(?:customer|employee|patient|user|student) (?:list|names|details|records|personal information)\b/.test(q)&&!/\b(?:evidence|redact|mask|retain|dispos\w*)\b/.test(q)){card=byId('privacy');resolved=true;}
  else if(/\b(?:authorization|permission) letter\b/.test(q)){card=byId('permission');resolved=true;}
  else if(/\b(?:roe|rules of engagement|engagement plan)\b/.test(q)){card=byId('rules');resolved=true;}
  else if(/\b(?:change|expand|update|amend)\b.*\bscope\b|\bscope (?:change|amendment|extension)\b/.test(q)){card=byId('change');resolved=true;}
  else if(/\b(?:boundary|boundaries|exclusions)\b/.test(q)){card=byId('scope');resolved=true;}
  else if(/\bnda\b/.test(q)){card=byId('confidentiality');resolved=true;}
  else if(/^(?:scope|what is scope|define scope)$/.test(q)){card=byId('scope');resolved=true;}
  if(!zm&&card.source!=='guide')return clarify(country,true);
  if(!resolved&&(!result.recognized||result.probability<.80)){
    const options=[result.card,result.alternative].filter(c=>zm||c.source==='guide').map(c=>'“'+c.title+'”');
    return clarify((options.length?'Did you mean '+options.join(' or ')+'? ':'')+'Please name the topic or type “/legal” to see all lessons.',true);
  }
  const action=/\b(?:draft|template|sample letter|write (?:me )?(?:a |an )?(?:permission|authorization) letter)\b/.test(q)?'template':
    /\b(?:quiz|test me)\b/.test(q)?'quiz':/\bexample\b/.test(q)?'example':'';
  return lesson(card,action,profile,!resolved);
}
