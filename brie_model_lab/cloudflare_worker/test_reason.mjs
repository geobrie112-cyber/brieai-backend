import assert from 'node:assert/strict';
import worker from './src/index.js';
import {readFileSync} from 'node:fs';
import {speak} from './src/decoder.js';
import {reasonLocally} from './src/reasoning.js';
const env={SESSION_SIGNING_SECRET:'local-test-only',ENVIRONMENT:'development'};
const post=async(path,body,token)=>{
  const r=await worker.fetch(new Request('https://brie.local/v1/'+path,{method:'POST',headers:{'Content-Type':'application/json',...(token?{Authorization:'Bearer '+token}:{})},body:JSON.stringify(body)}),env,{waitUntil(){}});
  assert.equal(r.status,200);
  return r.json();
};
const token=(await post('sessions/anonymous',{})).accessToken;
const ask=(message,options={})=>post('chat',{message,...options},token);
const read=p=>readFileSync(new URL('./training/'+p,import.meta.url),'utf8');
let count=0;
for(const [key,...lines] of JSON.parse(read('base.json')))for(const [i,s] of lines.entries()){
  assert.equal(speak('scope/'+key+'/'+i),s.replace('{asset}','system'));count++;
}
for(const line of read('general.txt').trim().split('\n')){
  const [key,,...sentences]=line.split('|');
  for(const [i,s] of sentences.entries()){assert.equal(speak(key+'/'+i),s);count++;}
}
const comparison='Leya is older than Kim. Kim is older than Niko. Who is youngest?';
const cases=[
  [comparison,/Niko is the youngest/],
  ['Rae is faster than Nils. Nils is faster than Tom. Is Tom faster than Rae?',/^No, Rae is faster than Tom/],
  ['A is above B. B is above C. C is above A. Is A above C?',/contradict/],
  ['A is taller than B. C is taller than B. Is A taller than C?',/do not establish/],
  ['P is inside Q. Q is inside R. Is P inside R?',/^Yes, P is inside R/],
  ['All robins are birds. All birds are animals. Kito is a robin. Is Kito an animal?',/Yes, Kito is an animal/],
  ['If the bell rings then the lamp glows. If the lamp glows then the room is bright. The bell rings. Is the room bright?',/Yes, the room is bright/],
  ['If the lamp glows then the room is bright. The room is bright. Is it true that the lamp glows?',/does not follow/],
  ['I have 17 boxes with 13 pens each. How many pens in total?',/221 pens/],
  ['I had 29 books and gave 7 books away. How many are left?',/22 books/],
  ['Find total power for 4 ohms and 6 ohms in parallel with 12V',/60 W/],
  ['Calculate current for 3 ohms and 9 ohms in series with 18V',/1.5 A/],
  ['Compare TCP and UDP',/TCP[\s\S]*UDP/],
  ['What is the difference between a capacitor and an inductor?',/electric field[\s\S]*magnetic field/],
  ['/reason compare privacy and evidence',/Personal information[\s\S]*Evidence/]
];
for(const [q,pattern] of cases){
  const a=await ask(q);
  assert.equal(a.model,'brie-reason-1',q);
  assert.match(a.reply,pattern,q);
}
const conversationHistory=[{role:'user',content:comparison},{role:'assistant',content:'Niko is the youngest.'}];
assert.match((await ask('Is Leya older than Niko?',{conversationHistory})).reply,/Yes, Leya/);
assert.equal(reasonLocally('Is Leya older than Niko?',[],{}),undefined);
assert.equal(reasonLocally('3 ohms and 7 ohms in parallel on AC',[],{}),undefined);
assert.equal(reasonLocally('Explain a motor',[],{shortcut:'custom'}),undefined);
assert.equal(reasonLocally('Compare TCP and UDP',[],{},'pentest-legal'),undefined);
for(let n=1;n<=25;n++){
  const a='P'+n,b='Q'+(11*n),c='R'+(n+1);
  const q=a+' is heavier than '+b+'. '+c+' is lighter than '+b+'. Is '+a+' heavier than '+c+'?';
  assert.equal(reasonLocally(q,[],{brief:true}).reply,'Yes, '+a+' is heavier than '+c+'.');
}
console.log(count,'checkpoint statements matched;',cases.length,'API cases, 25 generated chains and history checks passed');
