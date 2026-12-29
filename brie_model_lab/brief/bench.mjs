import assert from 'node:assert/strict';
import {predict,tokens,scopeAnswer} from '../cloudflare_worker/src/scope.js';
import fs from 'node:fs';
const read = file=>fs.readFileSync(new URL(file,import.meta.url),'utf8').trim();
const norm=s=>tokens(s).join(' ');
const questions=file=>read(file).split('\n').flatMap(row=>{
  const [label,...qs]=row.split('|');
  return qs.map(q=>({label,q}));
});
const seen=new Set(questions('variants.txt').map(t=>norm(t.q)));
for(const block of read('lessons.txt').split('\n\n')){
  const lines=block.split('\n');
  seen.add(norm(lines[0].split('|')[1]));
  for(const q of lines.at(-1).split('|'))seen.add(norm(q));
  for(const line of lines.slice(1,-1))seen.add(norm(line));
}
for(const file of ['evaluation.txt','holdout.txt','final.txt']){
  let raw=0,correct=0,clarified=0,incorrect=0;
  const qs=questions(file);
  for(const {label,q} of qs){
    assert(!seen.has(norm(q)),'Duplicated text: '+q);
    seen.add(norm(q));
    const r=predict(q);
    if(label===r.card.id)raw++;
    const served=scopeAnswer(q,'pentest-legal',[],{});
    if(served.topic===label)correct++;
    else if(!served.topic)clarified++;
    else incorrect++;
    if(served.topic!==label)console.log(label,'=>',served.topic??'clarify',q);
  }
  console.log(file,{questions:qs.length,raw,correct,clarified,incorrect});
}
