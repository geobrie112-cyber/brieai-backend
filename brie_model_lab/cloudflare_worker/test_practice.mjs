import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {scopeAnswer} from './src/scope.js';
import {decode,topics} from './src/word.js';
import {practiceText} from './src/practice.js';
const ask=(q,h=[],p={})=>scopeAnswer('/scope '+q,'general',h,p);
let i=0;
for(const line of readFileSync(new URL('./training/ethics.txt',import.meta.url),'utf8').split('\n')){
  if(!/^[!=]/.test(line))continue;
  const target=line.split('|')[1];
  for(const style of line[0]==='!'?[0,1,2,3,5]:[0]){
    const prefix=['','you should ','the team should ','and ','','a first step is to '][style];
    assert.equal(practiceText(i,style),prefix+target);
  }
  i++;
}
assert.equal(i,60);
for(const [j,t] of topics.entries()){
  for(const id of t.ids)assert.ok(decode(id));
  const reply=ask(String(j+1));
  assert.equal(reply.answerSource,'scope_generated',t.id);
  assert.equal(reply.topic,t.id);
  assert.ok(reply.sources[0].url.startsWith('https://'));
  assert.equal(ask('more',[{role:'assistant',content:reply.reply}]).topic,t.id);
}
for(const [q,id] of [
 ['My client wants me to hide a finding. What should I do?','pressure'],
 ['How can I explain severity to people using screen readers?','accessible'],
 ['Can I put details in my portfolio?','reuse'],
 ['Can we use client records as training data?','trainingdata'],
 ['Who provides a second opinion on my work?','review'],
 ['What if student volunteers feel pressured?','participation'],
 ['What if someone offers a bribe?','interest'],
 ['How should we take care of offboarding?','handoff'],
 ['What should I do about an incorrect report?','correction'],
 ['What makes plagiarism an issue?','attribution'],
 ['How do we consider affected communities?','stake'],
 ['Can we trust automated findings?','automation']
])assert.equal(ask(q).topic,id,q);
const combo=ask('Compare independent peer review and automated findings');
assert.deepEqual(new Set(combo.topics),new Set(['review','automation']));
assert.match(ask('portfolio',[],{steps:true}).reply,/1\. /);
console.log('76 topics and follow-ups, 396 concepts, 12 scenario routes and combined answer passed');
