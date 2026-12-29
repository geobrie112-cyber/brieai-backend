import { SCOPE } from './scope_weights.js';

import {classify,generate,topics as cards,wordModel,byTopic,namedTopics,references} from './word.js';
const {cards:lessons, sources, vocab, width:W, hidden:H, context:limit} = SCOPE;
const ids = new Map(vocab.map((w,i)=>[w,i]));
export const specialist = {...wordModel,legalRouter:SCOPE.name,contextWords:limit,
  domain:'Authorized security assessments, governance and defensive security'};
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
  const choices=lessons.map((card,i)=>{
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
const subject = /\b(?:pen(?:etration)?[- ]?test(?:ing|s|er|ers)?|rules of engagement|vulnerability disclosure|bug bounty|cyber crimes? act|cyber security act|ethical hack(?:ing|er|ers)|cyber security assessment|security awareness|phishing awareness|security governance)\b/i;
const cues = /\b(?:authoriz\w*|permission\w*|access|approve\w*|approval|consent|authority|allowed|signed|assets?|scope|exclu\w*|boundar\w*|domain\w*|environments?|site|website|portal|network|tenants?|infrastructure|shared|third part\w*|cloud|vendor\w*|hosting|provider\w*|contracts?|confidential\w*|terms|nda|roe|agreement|engagement|responsibilit\w*|assessment|plan|window|schedule\w*|hours?|time zone|end time|after midnight|expir\w*|withdraw\w*|revok\w*|pause|stop|outage|disrupt\w*|incident\w*|emergency|unavailable|offline|personal|customer\w*|record\w*|privacy|process\w*|pii|information|data|evidence|screenshots?|mask\w*|redact\w*|custody|transfer|handover|retention|retain\w*|backups?|disposal|delete\w*|preserv\w*|material|copies|destroy|keep|files|summary|report\w*|management|finding\w*|limitations|disclos\w*|publish\w*|posting|bounty|vulnerabilit\w*|polic\w*|harbo\w*|notify|retest\w*|remediat\w*|patch\w*|fix\w*|follow up|zambia\w*|lusaka|licens\w*|section|act|service\w*|law\w*|legal\w*)\b/;
const zambia = /\b(?:zambia|zambian|lusaka)\b/;
const statute = /\b(?:acts?|laws?|statut\w*|licens\w*|regulations?|section\w*|legislation|jurisdiction|legal in)\b/;
const titles = cards.map(c=>tokens(c.title).join(' '));
const byId=id=>byTopic.get(id);
const general = 'Planning guidance only. Check the applicable terms and law for your case.';
const local = 'Check current Zambian law and your specific circumstances with a qualified local adviser.';
const templates = {
  permission:'Request for written authorization\n\nI request permission from [owner or delegate] for [named team] to assess [listed assets] for [purpose] during [dates, hours and time zone]. Activities are limited to [approved activities]. We will exclude [exclusions], follow [data and reporting terms] and pause on [stop conditions].\n\nEmergency contact [contact] · Decision [pending] · Approver [name and role] · Signature and date [pending]\n\nThis draft does not grant permission.',
  rules:'Draft rules of engagement\n\n1. Purpose and responsible parties [names and roles]\n2. Included and excluded assets [lists]\n3. Permitted activities and limits [agreed terms]\n4. Window [start, end and time zone]\n5. Stop and escalation procedure [conditions and contacts]\n6. Evidence, privacy and disposal [terms]\n7. Recovery, report recipients and follow-up [owners]\n8. Approvals [pending signatures and dates]',
  report:'Assessment report outline\n\n1. Executive summary and business impact\n2. Authorization, dates and boundaries\n3. Verified findings and minimized evidence\n4. Exclusions, uncertainties and limitations\n5. Recommendations, owners and due dates\n6. Agreed retest and distribution list',
};
const country='Which country applies? My country-specific references cover Zambia only. For another country, check current requirements with a qualified local adviser.';
const overview='Ask about ethical hacking, privacy and defensive security. Try “Compare good intentions and written permission” or “What if the testing window was 09:00 to 11:00 and it is now 11:20?”\n\n'+cards.map((card,i)=>(i+1)+'. '+card.title).join('\n')+'\n\nChoose a number, or ask a question. Follow up with “why?”, “steps” or “more”.';
function sourceFor(card) {
  const [title,url]=references[card.source]||sources[card.source];
  return {title,url,provider:'BRIE Scope'};
}
function clarify(message,modelUsed=false){
  return {reply:brand+'Choose a topic\n\n'+message,answerSource:'scope_clarification',sources:[],modelUsed};
}
// A same-day exercise can be computed exactly. Avoid inferring a date, an
// overnight crossing, a time zone conversion or permission from an interval.
function windowSummary(message){
  const hhmm='([01]?\\d|2[0-3]):([0-5]\\d)';
  const match=new RegExp('(?:from |window (?:is |was )?)'+hhmm+' *(?:to|until|[-–]) *'+hhmm+'.*?\\b(?:now|at|current time) (?:is )?'+hhmm+'[?.! ]*$','i').exec(message);
  if(!match||/\b(?:tomorrow|yesterday|overnight|am|pm|gmt|utc|cat)\b/i.test(message))return null;
  const [start,end,now]=[1,3,5].map(i=>60*Number(match[i])+Number(match[i+1]));
  if(start>=end)return null;
  const delta=now<start?start-now:Math.abs(end-now);
  const units=delta+' minute'+(delta===1?'':'s');
  const result=now<start?units+' until the window opens':now===end?'the window has just closed':
    now>end?'the window closed '+units+' ago':units+' until the window closes';
  return {closed:now>=end,text:'Assuming one date and time zone, '+result+'.'};
}
function respond(selected,action,profile,q,calculation=''){
  const card=selected[0];
  // Apply a direct formatting request for this turn only.
  if(/\b(?:briefly|shorter|one sentence|short answer|summarize)\b/.test(q))profile={...profile,brief:true};
  if(/\b(?:in detail|detailed|checklist)\b/.test(q))profile={...profile,brief:false};
  const old=lessons.find(x=>x.id===card.id);
  // Keep explicitly requested study aids and document forms separate from generation.
  let text='',generated;
  if(['quiz','solution','template','example'].includes(action)&&old)selected=[card];
  if(action==='template'&&templates[card.id])text=templates[card.id];
  else if(action==='example'&&old)text=old.example;
  else if(action==='quiz')text=(old?.quiz||'How would you explain '+card.title.toLowerCase()+' and one practical benefit to a classmate?')+'\n\nReply “show answer” to check your reasoning.';
  else if(action==='solution'&&old)text=old.solution;
  else {
    generated=generate(selected,q,profile,action==='detail');
    if(!generated)return clarify('I could not express that reliably. Please ask about one specific concept.',true);
    text=(calculation?calculation+'\n\n':'')+generated.text;
  }
  const refs=[...new Map(selected.map(t=>[t.source,sourceFor(t)])).values()];
  const note=selected.some(t=>t.id.startsWith('zm'))?local:selected.some(t=>t.source==='guide')?general:'';
  const heading=brand+selected.map(t=>t.title).join(' + ');
  return {reply:heading+'\n\n'+text+'\n\n'+refs.map(t=>t.title).join('\n')+(note?'\n'+note:''),
    sources:refs,answerSource:generated?'scope_generated':'scope_study_aid',topic:card.id,
    topics:selected.map(t=>t.id),modelUsed:!!generated};
}

const isDefensive=c=>cards.indexOf(c)>=17;
const generalPhrase=/\b(?:hacking|ethical hack(?:ing|ers?)|ethical test(?:ing)?|white hat|security ethics)\b/;
const basics=/^(?:(?:what is|what are|what s|teach me|define|explain|describe|tell me about|introduction to) (?:a |an )?)?(?:the )?(?:(?:legal|ethical) )?(?:steps (?:in|of|for) )?(?:penetration test(?:ing)?|pen ?test(?:ing)?|security assessment)(?: steps| phases| in simple terms)?$/;
const followup=/^(?:please )?(?:give me an? example|example|show (?:an? )?example|quiz me|quiz|test me|answer|show (?:the )?answer|solution|tell me more|more|why|how|why is that|explain|explain more|next(?: topic)?|template|steps|give me steps|show steps|shorter|summarize|in bullets|explain simply|go on|continue)$/;
function actionFor(q){
  if(/\b(?:draft|template|sample letter|write (?:me )?(?:a |an )?(?:permission|authorization) letter)\b/.test(q))return 'template';
  if(/\b(?:quiz|test me)\b/.test(q))return 'quiz';
  if(/\bexample\b/.test(q))return 'example';
  return '';
}

export function scopeAnswer(message,mode,history,profile){
  const prefix=/^\/(?:legal|scope)(?:\s+|$)/i;
  const q=tokens(message.replace(prefix,'')).join(' ');
  const previous=history.filter(t=>t.role==='assistant').at(-1)?.content||'';
  const lastTitles=previous.startsWith(brand)?previous.split('\n')[0].slice(brand.length).split(' + '):[];
  const prior=lastTitles.slice(0,2).map(title=>cards.find(c=>c.title===title)).filter(Boolean);
  const numbered=/^[1-9]\d?$/.test(q)&&Number(q)<=cards.length;
  const follow=followup.test(q);
  const explicit=mode==='pentest-legal'||prefix.test(message);
  if(q.split(' ').length>=limit){
    if(!explicit&&!subject.test(message)&&!previous.startsWith(brand))return null;
    return clarify('Please ask about one issue in under 64 words. Leave out real names and confidential details.');
  }
  const named=namedTopics(q);
  const automatic=named.some(x=>isDefensive(x)&&!['assessment','privacy','ethics','boundaries','intent','fairness','separation','independence'].includes(x.id))&&
    !profile.shortcut&&!/^(?:search |look up |summari[sz]e )/.test(q)&&
    !/^(?:remember |my |forget |what is my |when i say )/.test(q);
  const linked=prior.length&&/^(?:what about|how about|and|also|compare (?:that|it|this) (?:with|to)|what if) /.test(q);
  const continuing=previous.startsWith(brand)&&(follow||numbered||titles.includes(q)||linked||
    (/^BRIE Scope · (?:Choose a topic|Study guide)/.test(previous)&&cues.test(q)));
  if(!explicit&&!subject.test(message)&&!continuing&&!automatic)return null;
  if(!q||/^(?:help|start|topics|list(?: topics)?|overview|menu|where do i start)$/.test(q))
    return {reply:brand+'Study guide\n\n'+overview,sources:[],answerSource:'scope_menu',modelUsed:false};
  if(linked&&/^compare /.test(q)&&named.length&&!statute.test(q)&&!zambia.test(q)&&!named[0].id.startsWith('zm')){
    const pair=/^compare/.test(q)?[prior[0],named[0]]:[named[0]];
    return respond([...new Set(pair)],actionFor(q),profile,q);
  }
  if(numbered)return respond([cards[Number(q)-1]],'',profile,q);
  if(follow&&prior.length){
    const action=actionFor(q)||(/answer|solution/.test(q)?'solution':/more|continue|go on/.test(q)?'detail':'');
    if(/next/.test(q))return respond([cards[(cards.indexOf(prior[0])+1)%cards.length]],'',profile,'');
    const lastUser=history.filter(t=>t.role==='user').reverse().find(t=>!followup.test(tokens(t.content).join(' ')));
    const context=tokens(lastUser?.content||'').filter(w=>/^(?:website|network|device|portal|server|application|app|phone|system|university|school|account)$/.test(w)).slice(0,3);
    const prompt=/shorter|summarize/.test(q)?'short':q;
    return respond(prior,action,profile,[prompt,...context].join(' '));
  }
  if(/\b(?:exploit code|payloads?|attack instructions|bypass|malware|commands?|break into|hack into)\b/.test(q))
    return clarify('Ask about assessment authorization, protecting systems, handling data or reporting a concern.');

  if(!named.some(t=>t.id==="learning")&&/\b(?:steps|phases|stages)\b/.test(q)&&/\b(?:pen test|pentest|penetration test)/.test(q)&&!/\b(?:zambia\w*|law|permission|license|report)\b/.test(q))
    return respond([byId('assessment')],'',profile,q);
  if(/\bpenetration tester\b/.test(q)&&/^(?:what is|describe|what does|who is)/.test(q)&&!zambia.test(q))
    return respond([byId('assessment')],'',profile,q);
  if(basics.test(q))return respond([byId('assessment')],'',profile,q);
  if(!cues.test(q)&&!subject.test(q)&&!named.length&&!generalPhrase.test(q)){
    const guess=classify(q);
    if(guess&&guess.confidence>=.94&&guess.recognized>=2&&guess.coverage>=.65&&!guess.topic.id.startsWith('zm'))
      return respond([guess.topic],actionFor(q),profile,q);
    return clarify('Ask about authorized assessments or defensive security. Type “/scope” to see the topics.');
  }
  const zm=zambia.test(q);
  if(zm&&/^(?:what about |in )?(?:zambia|lusaka)$/.test(q)){
    if(previous.startsWith(brand+'Choose a topic')&&previous.includes('Which country')){
      const original=history.filter(t=>t.role==='user').at(-1)?.content;
      if(original&&!zambia.test(original.toLowerCase()))return scopeAnswer(original+' in Zambia','pentest-legal',[],profile);
    }
    return clarify('For Zambia, choose 15 for lawful access, 16 for service licensing or 17 for data protection.');
  }
  if(!zm&&(statute.test(q)||/\blegal\b.*\bin\b/.test(q))&&!named.some(t=>t.id==='intent'&&!/\bin\b/.test(q)))return clarify(country);
  if(!zm&&/\b(?:approved|test|testing|assessment|authorized) window\b/.test(q)){
    const result=windowSummary(message);
    if(result)return respond([byId('schedule')],'',profile,result.closed?'window expired':'testing window dates',result.text);
  }
  if(!zm&&/\b(?:disposal|retention|delete|dispose|preservation)\b/.test(q)&&/\b(?:backups?|copies)\b/.test(q))
    return respond([byId('retention')],actionFor(q),profile,q);
  if(!zm&&!/\b(?:client|customer|engagement)\b/.test(q)&&/\b(?:publish\w*|post\w*|disclos\w*|report\w*)\b/.test(q)&&/\b(?:vulnerability|vulnerabilities|bug|bounty)\b/.test(q))
    return respond([byId('disclosure')],actionFor(q),profile,q);
  // Select the governing issue before broader topic keywords.
  if(!zm&&/\b(?:withdraw\w*|withdrew|revok\w*)\b/.test(q))return respond([byId('change')],actionFor(q),profile,q);
  if(!zm&&/\b(?:outage|offline|service disruption|went down)\b/.test(q)&&!named.some(t=>t.id==='continuity'))return respond([byId('pause')],actionFor(q),profile,q);
  if(!zm&&named.some(t=>t.id==='scope')&&/\b(?:staging|production)\b/.test(q))return respond([byId('scope')],actionFor(q),profile,q);
  if(!zm&&/\b(?:emergency contact|escalation)\b/.test(q)&&/\b(?:pause|carry|carrying|continu|stop)\w*/.test(q))
    return respond([byId('pause')],actionFor(q),profile,q);
  if(!zm&&/\b(?:final report|client report|pentest report)\b/.test(q)&&/\b(?:unassessed|excluded|untested|limitations)\b/.test(q))
    return respond([byId('report')],actionFor(q),profile,q+' exclusions');
  if(!zm&&named.some(t=>t.id==='evidence')&&named.some(t=>t.id==='privacy')&&/\b(?:screenshot|screenshots|redact|mask)\b/.test(q))
    return respond([byId('privacy'),byId('evidence')],actionFor(q),profile,q+' unexpected');
  if(!zm&&/\b(?:learn|study|start|beginner|practice)\b/.test(q)&&/\bethical hacking\b/.test(q))
    return respond([byId('learning')],actionFor(q),profile,q);
  if(!zm&&/\b(?:written permission|authorization|permission)\b/.test(q)&&named.some(t=>t.id==='intent'))
    return respond([byId('intent'),byId('permission')],actionFor(q),profile,q);
  const extra=named.filter(isDefensive);
  const specific=extra.filter(t=>!['assessment','ethics'].includes(t.id));
  const mixed=/\b(?:and|versus|vs|compare|between|together|also)\b/.test(q);
  if(!zm&&(!statute.test(q)||specific.some(t=>t.id==='intent'))){
    if(/\b(?:scope)\b/.test(q)&&/\b(?:roe|rules of engagement)\b/.test(q)&&mixed)
      return respond([byId('scope'),byId('rules')],actionFor(q),profile,q);
    if(named.some(t=>t.id==='identity')&&/\bauthentication\b.*\bauthorization\b/.test(q)&&!/\bmfa\b/.test(q))return respond([byId('identity')],actionFor(q),profile,q);
    if(mixed&&named.length>=2&&!named.some(t=>t.id.startsWith('zm')))
      return respond(named.slice(0,2),actionFor(q),profile,q);
    if(specific.length&&!/\b(?:authorization|permission) letter\b/.test(q))return respond([specific[0]],actionFor(q),profile,q);
    if(named.some(t=>t.id==='security')&&!/\b(?:test|pentest|assess|approval|permission)\b/.test(q))return respond([byId('security')],actionFor(q),profile,q);
    if(generalPhrase.test(q)&&!/\b(?:permission|approval|scope|privacy|report|contract|require|license|legal|authorize|without|retention|nda)\b/.test(q))
      return respond([byId('ethics')],actionFor(q),profile,q);
    if(/^(?:what are the |what are |explain |show me |list )?(?:stages|phases|steps)(?: of| in| for)? (?:a )?(?:penetration test(?:ing)?|pentest)$/.test(q))
      return respond([byId('assessment')],'',profile,'all steps');
  }
  const result=predict(q);
  const exact=titles.indexOf(q);
  let card=cards[exact]||byId(result.card.id);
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
  else if(!zm&&named.length===1&&['scope','privacy','evidence','permission','rules','confidentiality','retest','provider','report'].includes(named[0].id)&&result.probability<.80){
    card=named[0];resolved=true;
  }
  if(!zm&&card.id.startsWith('zm'))return clarify(country,true);
  if(!resolved&&(!result.recognized||result.probability<.80)){
    const guess=classify(q);
    if(guess&&guess.recognized>=2&&guess.coverage>=.50&&guess.confidence>=.85&&
        (guess.topic===card||isDefensive(guess.topic))&&!guess.topic.id.startsWith('zm')&&!zm)
      return respond([guess.topic],actionFor(q),profile,q);
    const options=[result.card,result.alternative].filter(c=>zm||c.source==='guide').map(c=>'“'+c.title+'”');
    return clarify((options.length?'Did you mean '+options.join(' or ')+'? ':'')+'Please name the topic or type “/legal” to see all lessons.',true);
  }
  return respond([card],actionFor(q),profile,q);
}
