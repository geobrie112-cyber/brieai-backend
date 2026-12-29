import { reason } from './understand.js';

function plain(s,n=90) {
  return typeof s==='string' ? s.trim().replace(/[\u0000-\u001f\u007f<>[\]\x60*_\\]/g,' ').replace(/\s+/g,' ').slice(0,n).trim() : '';
}
const keyOf=s=>plain(s,42).toLowerCase().replace(/^my /,'');
const sensitive=/\b(password|pin|code|secret|api key|token|phone|address|account|card|bank|ssn|passport|medical|diagnosis)\b/i;

export function preferences(input) {
  const p=input && typeof input==='object' ? input : {};
  const name=plain(p.name,38);
  return {
    name:/^[\p{L}\p{N} .'’-]+$/u.test(name)?name:'',
    order:['reason','actions'].includes(p.order)?p.order:null,
    brief:p.brief===true, steps:p.steps===true, bullets:p.bullets===true,
    noWeb:p.noWeb===true, useHistory:p.useHistory!==false,
    shortcut:plain(p.shortcut,320),
    pins:Array.isArray(p.pins)?p.pins.slice(0,12).filter(f=>Array.isArray(f)&&f.length===2)
      .map(([k,v])=>[keyOf(k),plain(v,120)]).filter(([k,v])=>k&&v&&!sensitive.test(k)):[],
  };
}

// Only the current client's bounded transcript is used. Never merge anonymous histories by device ID.
export function conversation(input,message,profile){
  if(!profile.useHistory||!Array.isArray(input))return [];
  const turns=input.slice(-14).filter(t=>t && ['user','assistant'].includes(t.role)&&typeof t.content==='string'&&t.content.trim())
    .map(t=>({role:t.role,content:t.content.trim()}));
  if(turns.at(-1)?.role==='user' && turns.at(-1).content===message) turns.pop();
  let budget=7200;
  const result=[];
  for(const turn of turns.reverse()) {
    if(!budget||turn.content.startsWith('Request failed.'))continue;
    const content=turn.content.slice(0,Math.min(1600,budget));
    budget-=content.length;
    result.unshift({role:turn.role,content});
  }
  return result.slice(-12);
}

function fact(text) {
  const s=plain(text,200).replace(/[.!]+$/,'');
  const m=s.match(/^(?:please )?(?:remember (?:that )?)?my ([\p{L}0-9 '’-]{1,40}?) (?:is|=) (.{1,120})$/iu);
  if(m)return [keyOf(m[1]),plain(m[2],120)];
  const n=s.match(/^(?:please )?(?:call me |i am called |my name's )([\p{L} .'’-]{1,38})$/iu);
  if(n)return ['name',n[1]];
  const study=s.match(/^(?:i study|i am studying|i'm studying) (.{1,85})$/i);
  if(study)return ['course',study[1]];
  const remember=s.match(/^remember (?:that )?([\p{L}0-9 '’-]{1,40}?) is (.{1,120})$/iu);
  if(remember)return [keyOf(remember[1]),remember[2]];
  return null;
}
const forget=s=>s.match(/^forget (?:my )?([^?.!]{1,42})[.!]?$/i);
const recall=s=>s.match(/^(?:what(?:'s| is| was)|do you (?:remember|know)|tell me|can you remember|remind me (?:of|about)) my ([\p{L}0-9 '’-]{1,42})[?.!]*$/iu);

function summary(text) {
  if(!text||text.length<55)return null;
  const sentences=text.split(/(?<=[.!?])\s+|\n+/).map(s=>s.trim()).filter(Boolean).slice(0,70);
  const words=s=>s.toLowerCase().match(/[\p{L}\d]{4,}/gu)?.filter(x=>!['that','this','have','will','they','with','from','into','your','what','their'].includes(x))||[];
  const freq=new Map();
  for(const s of sentences)for(const w of new Set(words(s)))freq.set(w,(freq.get(w)||0)+1);
  const ranked=sentences.map((s,i)=>{
    const ws=words(s);
    return {s,i,score:[...new Set(ws)].reduce((a,w)=>a+freq.get(w),0)/Math.sqrt(ws.length+1)};
  });
  const result=ranked.sort((a,b)=>b.score-a.score).slice(0,Math.min(3,Math.ceil(ranked.length/2))).sort((a,b)=>a.i-b.i);
  return result.map(x=>x.s.slice(0,450)).join('\n\n');
}

export function personalAnswer(message,history,p) {
  const facts=new Map(p.pins);
  if(p.name)facts.set('name',p.name);
  const recent=history.filter(x=>x.role==='user');
  for(const t of recent){
    const pair=fact(t.content);
    if(pair&&!sensitive.test(pair[0]))facts.set(...pair);
    const f=forget(t.content);
    if(f)facts.delete(keyOf(f[1]));
  }
  const name=p.name||facts.get('name');
  if(p.shortcut)return p.shortcut;
  const f=forget(message);
  if(f)return 'I’ll ignore that detail in recent context. To remove a saved fact, edit My rules. To remove local chat history, clear the chat.';
  const info=fact(message);
  if(info) {
    if(sensitive.test(info[0]))return 'Please keep sensitive details out of chat and saved rules.';
    if(!p.useHistory)return 'Recent context is off. You can switch it on in My rules.';
    if(info[0]==='name')return 'Nice to meet you, '+info[1]+'.';
    return 'I’ll use that in this conversation. To keep it across chats, add it in My rules.';
  }
  if(/^(?:who am i|what(?:'s| is) my name|what do you call me|do you (?:know|remember) my name)[?.!]*$/i.test(message)){
    return name?'Your name is '+name+'.':'I don’t know your name yet. Set a name in My rules or introduce yourself here.';
  }
  if(/^(?:what (?:do you )?(?:know|remember) about me|what do you remember|show my (?:facts|memory))[?.!]*$/i.test(message)){
    return facts.size?[...facts].map(([k,v])=>k+' — '+v).join('\n\n'):'I have no personal facts in this context. You can add one in My rules.';
  }
  const query=recall(message);
  if(query && !/^(?:ip|location|age in|problem|answer to|question about)\b/i.test(query[1])){
    const k=keyOf(query[1]), v=facts.get(k);
    return v?'Your '+k+' is '+v+'.':'I don’t have that detail in the recent chat or saved facts.';
  }
  if(/^(?:what (?:did i (?:just )?(?:ask|say)(?: you)?(?: last| before| earlier)?|was my (?:last|previous) (?:question|message))|repeat my (?:last|previous) (?:message|question))[?.!]*$/i.test(message)){
    const s=recent.at(-1)?.content;
    return s&&!sensitive.test(s)?'You said “'+plain(s,300)+'”.':'I don’t have a previous message I can repeat here.';
  }
  if(/^(?:hi|hello|hey|good (?:morning|evening|afternoon))(?: brie)?[!?.]*$/i.test(message)){
    return name?'Hi, '+name+'! What would you like to work on?':'Hi! I’m BRIE. What would you like to work on?';
  }
  if(/^(?:can you remember me|how (?:does your memory|do you remember) work)[?.!]*$/i.test(message)){
    return 'I can use recent chat messages and the details you save in My rules on this browser. I don’t automatically save every detail as a permanent preference.';
  }
  const summarize=message.match(/^(?:summari[sz]e|shorten|give me a summary of)(?: this| that| it| the following| your (?:last )?answer)?(?:[:\s]+([\s\S]+))?[?.!]*$/i);
  if(summarize) {
    const text=summarize[1]?.trim() || history.at(-1)?.content || '';
    return summary(text) || (text ? plain(text,160):'Paste the text you want summarized.');
  }
  return reason(message.replace(/^(?:hi|hey|hello)(?: brie)?[,! ]+\s*/i,''),history,p);
}

export function formatAnswer(text,profile,message){
  const explicit=/\b(?:detailed|detail|step by step|show (?:the )?(?:steps|working))\b/i.test(message);
  const brief=!explicit&&(profile.brief||/\b(?:briefly|short answer|keep it short)\b/i.test(message));
  if(/^\s*[\x60#]|[\x60]{3}|^\d+\. /m.test(text))return text;
  if(!brief&&!profile.bullets)return text;
  let parts=text.trim().split(/\n+|(?<=[.!?])\s+(?=[A-Z])/).filter(Boolean);
  if(brief&&parts.length>1)parts=parts.slice(0,1);
  return profile.bullets?parts.map(s=>'- '+s).join('\n'):parts.join(' ');
}
