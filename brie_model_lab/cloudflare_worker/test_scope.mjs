import assert from 'node:assert/strict';
import worker from './src/index.js';
import {scopeAnswer, specialist, predict} from './src/scope.js';
import {SCOPE} from './src/scope_weights.js';

const env={SESSION_SIGNING_SECRET:'local-test-only', ENVIRONMENT:'development'};
const ctx={waitUntil(){}};
const post=(path,body,token)=>worker.fetch(new Request('https://brie.local/v1/'+path,{
  method:'POST',headers:{'Content-Type':'application/json',...(token?{Authorization:'Bearer '+token}:{})},body:JSON.stringify(body)
}),env,ctx);
const token=(await (await post('sessions/anonymous',{})).json()).accessToken;
const ask=async(message,options={})=>{
  const r=await post('chat',{message,...options},token);
  assert.equal(r.status,200);
  return r.json();
};
const prev=content=>[{role:'assistant',content}];
const profile={brief:true,bullets:true,noWeb:false,shortcut:'unverified claim'};
const limit={mode:'pentest-legal',preferences:profile};
const health=await (await worker.fetch(new Request('https://brie.local/health'),env,ctx)).json();
assert.deepEqual(health.specialist,specialist);
assert.equal(specialist.parameters,SCOPE.tensors.reduce((s,x)=>s+atob(x.data).length,0));
assert.equal(specialist.topics,17);
const original=globalThis.fetch;
let external=0;
globalThis.fetch=async()=>{external++;throw Error('Unexpected external request');};
try {
  assert.equal((await post('chat',{message:'/legal'})).status,401);
  const menu=await ask('/legal');
  assert.match(menu.reply,/17\. Zambia/);
  assert.equal((await ask('2',{conversationHistory:prev(menu.reply)})).topic,'scope');
  const q='Do I need written permission to test a website?';
  assert.equal(predict(q).card.id,'permission');
  const s=await ask(q,limit);
  assert.equal(s.model,specialist.name);
  assert.equal(s.topic,'permission');
  assert.equal(s.modelUsed,true);
  assert.equal(s.sources[0].url,'https://csrc.nist.gov/pubs/sp/800/115/final');
  assert.doesNotMatch(s.reply,/unverified claim|named testers/);
  const quiz=await ask('Quiz me',{conversationHistory:prev(s.reply)});
  assert.match(quiz.reply,/Who has authority/);
  assert.match((await ask('show answer',{conversationHistory:prev(quiz.reply)})).reply,/representative/);
  assert.equal((await ask('example',{mode:limit.mode,conversationHistory:prev(s.reply),preferences:{useHistory:false}})).topic,undefined);
  assert.equal((await ask('What are the rules of engagement?')).topic,'rules');
  assert.match((await ask('/legal write a permission letter')).reply,/pending/);
  assert.equal((await ask('Is penetration testing legal in Zambia?')).topic,'zmaccess');
  assert.equal((await ask('/legal privacy in Zambia')).topic,'zmprivacy');
  const q2='Do I need a pentest licence?';
  const c=await ask(q2);
  assert.match(c.reply,/Which country/);
  assert.equal((await ask('Zambia',{conversationHistory:[{role:'user',content:q2},...prev(c.reply)]})).topic,'zmpermit');
  assert.equal((await ask('/legal is it legal to test a portal in Kenya?')).sources.length,0);
  assert.equal((await ask('/legal scope '.repeat(72))).answerSource,'scope_clarification');
  assert.equal((await ask('Explain photosynthesis',limit)).answerSource,'scope_clarification');
  assert.equal((await ask('Give me commands for a penetration test')).answerSource,'scope_clarification');
  for(const [i,card] of SCOPE.cards.entries()){
    const r=scopeAnswer('/legal '+(i+1),'general',[],{});
    assert.equal(r.topic,card.id);
    assert.ok(['csrc.nist.gov','www.parliament.gov.zm','zicta.zm'].includes(new URL(r.sources[0].url).hostname));
    assert.equal(scopeAnswer('quiz me','general',prev(r.reply),{}).topic,card.id);
    assert.ok(scopeAnswer('example','general',prev(r.reply),{}).reply.includes(card.example));
    assert.equal(scopeAnswer('next','general',prev(r.reply),{}).topic,SCOPE.cards[(i+1)%17].id);
  }
  const stream=await post('chat/stream',{message:'/legal Do I need a licence in Zambia?'},token);
  const body=await stream.text();
  const msg=body.split('\n').filter(x=>x.startsWith('data: ')).map(x=>JSON.parse(x.slice(6)).token||'').join('');
  assert.match(msg,/sections 41–42/);
  assert.match(msg,/parliament.gov.zm\/node\/12319/);
  assert.equal(external,0);
  console.log('Scope model, 17 lessons, topic selection, references, authentication, privacy, follow-ups and streaming passed');
} finally {globalThis.fetch=original;}
