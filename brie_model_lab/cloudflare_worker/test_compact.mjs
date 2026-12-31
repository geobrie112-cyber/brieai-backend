import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
const code=readFileSync(new URL("./src/index.js",import.meta.url),"utf8");
const section=(a,b)=>code.slice(code.indexOf(a),code.indexOf(b,code.indexOf(a)+1));
const calls=[];
let offline=false;
const fake=async url=>{
  calls.push(url);
  if(offline)throw Error("offline");
  if(url.includes("dictionaryapi"))return Response.json([{meanings:[{definitions:[{definition:"Detailed structure."}]}]}]);
  if(url.includes("w/api"))return Response.json({query:{search:[{title:"Granularity"}]}});
  if(url.includes("page/summary"))return Response.json({extract:"Data granularity describes the level of detail."});
  return Response.json({Heading:"Data granularity",AbstractURL:"https://example.org/article",AbstractText:"Granularity measures detail in data."});
};
const no=()=>null;
const deps={fetch:fake,brain:{name:"test"},MODEL_DATA:{name:"test"},MAX_CHAT_BYTES:128000,MAX_PROMPT_CHARS:8000,
 requireUser:()=>({user:{userId:"test"}}),checkRateLimit:()=>({}),readJson:async r=>r.json(),clampNumber:no,
 preferences:p=>p||{},conversation:()=>[],reasonLocally:no,scopeAnswer:no,personalAnswer:no,answerSimpleQuestion:no,
 findLearnedReply:no,findEnglishReply:no,chooseResponseRoute:no,formatAnswer:s=>s,jsonResponse:v=>Response.json(v),
 normalizeProjectPath:s=>s,detectLanguage:no,logError:no,shouldExposeDebug:no};
const chat=Function(...Object.keys(deps),
 section("async function handleChat(","async function handleChatStream")+
 section("function shouldSearchFirst","function cleanExtract")+
 section("function cleanExtract","function prefixScore")+
 section("function sanitizeProjectContext","function normalizeProjectPath")+
 "return handleChat")(...Object.values(deps));
async function ask(message,extra={}) {
 const r=await chat(new Request("https://test/chat",{method:"POST",body:JSON.stringify({message,...extra})}),{},{});
 return r.json();
}
for(const [q,pattern] of [
 ["what is data granuality",/1,440/],["/deep 3x + 6 = x + 14",/^x = 4/],
 ["x + 1 = x",/No solution/],["2x = 2x",/Every real/],["18% of 250",/^45/],
 ["A. B. If C then D. If A and B then C. Prove D",/^Yes/],
 ["A. Not A. Prove A",/Contradiction/],["A. If B then C. Prove C",/Insufficient/],
 ["A. If A then not B. Prove B",/^No/],["/research my password",/public topic/]
])assert.match((await ask(q)).reply,pattern,q);
const projectContext={chunks:[{filePath:"book.txt",content:"Motors consume power. Other text."}]};
assert.match((await ask("/notes motors",{projectContext})).reply,/Motors consume/);
assert.match((await ask("/research motors",{projectContext})).reply,/project text/);
assert.match((await ask("/research motors",{preferences:{noWeb:true}})).reply,/lookup is off/);
assert.equal(calls.length,0);
assert.equal((await ask("/research data granuality")).sources.length,2);
assert.equal((await ask("define granularity")).sources[0].provider,"Free Dictionary");
offline=true;
assert.equal((await ask("/research motors")).answerSource,"search_unavailable");
for(const [q,re] of [["/deep (2+3)^2",/^25/],["sqrt(81)+2",/^11/],["-2^2",/^-4/],["2x + y = 7, x - y = 2",/3, y ≈ 1/],["motor 50 Hz 4 poles 1440 rpm",/Slip 4%/],["rc 1 kohm 1 uF",/159.154/],["3-phase 400 V 10 A 0.8",/5542/],["All robins are birds. All birds are animals. Are all robins animals?",/^Yes/]])assert.match((await ask(q)).reply,re,q);
console.log("24 checks passed");