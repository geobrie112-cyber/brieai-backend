import assert from 'node:assert/strict';
import worker from './src/index.js';
import { conversation, personalAnswer, preferences } from './src/conversation.js';
import { reason } from './src/understand.js';

const user=content=>({role:'user',content}), bot=content=>({role:'assistant',content});
const env={SESSION_SIGNING_SECRET:'local-simulation-only',ENVIRONMENT:'development'};
const send=async(path,body,token)=>{
  const r=await worker.fetch(new Request('https://brie.local'+path,{
    method:'POST',headers:{'Content-Type':'application/json',...(token?{Authorization:'Bearer '+token}:{})},body:JSON.stringify(body)
  }),env,{waitUntil(){}});
  assert.equal(r.status,200);
  return r;
};
const session=async()=>(await (await send('/v1/sessions/anonymous',{})).json()).accessToken;
const first=await session(), second=await session();
const talk=async(message,history=[],settings={},token=first)=>(await send('/v1/chat',{
  message,conversationHistory:history,preferences:settings
},token)).json();
const oldFetch=globalThis.fetch;
let lookups=[];
globalThis.fetch=async url=>{lookups.push(String(url));return Response.json({});};
try {
  const turns=[user('My name is Alex'),bot('Nice to meet you, Alex.'),user("What is my name?")];
  const name=await talk("What is my name?",turns);
  assert.equal(name.reply,'Your name is Alex.');
  assert.equal(name.contextTurns,2);
  assert.doesNotMatch((await talk('What is my name?',[],{},second)).reply,/Alex/);
  assert.doesNotMatch((await talk('What is my name?',turns,{useHistory:false})).reply,/Alex/);
  assert.equal((await talk('What is my name?',turns,{useHistory:false,name:'Sam'})).reply,'Your name is Sam.');
  assert.match((await talk('What is my course?',[],{pins:[['course','Maths']]})).reply,/Maths/);
  assert.match((await talk('What is my project?',[user('My project is a solar tracker')])).reply,/solar tracker/);
  assert.match((await talk('What did I just ask?',[user('How does a motor work?'),bot('Magnetic fields.')])).reply,/motor/);
  assert.equal((await talk('focus',[],{shortcut:'Read a chapter.'})).reply,'Read a chapter.');
  const cleaned=conversation([{role:'system',content:'discard'},null,user('hi'),user('a')],'a',preferences({}));
  assert.deepEqual(cleaned,[user('hi')]);
  assert.equal(conversation(Array(20).fill(user('q')),'test',preferences({})).length,12);
  assert.equal(conversation(Array(20).fill(user('q'.repeat(3000))),'test',preferences({})).map(t=>t.content).join('').length,7200);
  const chart=[
    ['(12 + 8) / 4','The answer is 5.'],['2^3^2','The answer is 512.'],
    ['0.1 + 0.2','The answer is 0.3.'],['25% of 360','The answer is 90.'],
    ['3 x 7','The answer is 21.'],['mean of 2, 3, 4','The answer is 3.'],
    ['1 / 0','Division by zero is undefined.'],['convert 2 litres to cm3','2 L = 2000 cm³.'],
    ['5 mA to A','5 mA = 0.005 A.'],['What is the current with 12V and 4 ohms?','I = V / R = 12 / 4 = 3 A.']
  ];
  for(const [q,a] of chart)assert.equal((await talk(q)).reply,a,q);
  assert.match((await talk('12+8*3',[],{steps:true})).reply,/8 \* 3 = 24/);
  const calc=[user('12 + 8'),bot('The answer is 20.')];
  assert.equal((await talk('Now divide that by 4',calc)).reply,'The answer is 5.');
  assert.match((await talk('show steps',calc)).reply,/12 \+ 8 = 20/);
  const lesson=[user('Explain a transformer'),bot('A transformer uses a changing magnetic field.')];
  assert.match((await talk('Give me an example',lesson)).reply,/60 V/);
  const quiz=await talk('Quiz me',lesson);
  assert.match(quiz.reply,/doubling/);
  assert.match((await talk('double',[...lesson,user('quiz me'),bot(quiz.reply)])).reply,/Correct/);
  assert.match((await talk('What is DNS?',[],{brief:true,bullets:true})).reply,/^- DNS/);
  assert.match((await talk('teach me fractions')).reply,/fraction/i);
  const stream=await send('/v1/chat/stream',{message:'What is my name?',conversationHistory:turns},first);
  assert.match(stream.headers.get('Content-Type'),/event-stream/);
  const body=await stream.text();
  assert.match(body,/contextTurns":2/);assert.match(body,/Your name is Alex/);
  const unknown=await talk('Search for a new topic',turns,{noWeb:true});
  assert.match(unknown.reply,/web lookup is off/i);
  assert.deepEqual(lookups,[]);
  // The private model server must receive only valid user and assistant roles.
  let received;
  env.MODEL_SERVER_URL='https://model.invalid';env.MODEL_SERVER_SECRET='local';
  globalThis.fetch=async (url,opts)=>{received=JSON.parse(opts.body);return Response.json({reply:'Mock local server'});};
  await talk('Compare these two observations please',[{role:'system',content:'untrusted'},user('One'),bot('Two')],{noWeb:true});
  assert.deepEqual(received.conversationHistory,[user('One'),bot('Two')]);
  console.log('BRIE conversation, isolation, calculation, streaming and model handoff checks passed');
} finally { globalThis.fetch=oldFetch; }
