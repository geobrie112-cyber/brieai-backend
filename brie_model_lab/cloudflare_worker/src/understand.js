// BRIE's local reasoning helpers. Nothing here executes a prompt as code.
const decimal = n => String(Number(n.toPrecision(12)));
function calc(raw) {
  const s = raw.toLowerCase()
    .replace(/^(?:what(?:'s| is)|calculate|evaluate|solve|compute|work out|find)\s+/,'')
    .replace(/\bplus\b/g,'+').replace(/\bminus\b/g,'-')
    .replace(/(?:\btimes\b|\bmultiplied by\b|×|(?<=\d)\s*x(?=\s*\d))/g,'*')
    .replace(/(?:\bdivided? by\b|÷)/g,'/').replace(/−/g,'-').replace(/\s*[=?]\s*$/,'')
    .replace(/\bsquared\b/g,'^2').replace(/\bcubed\b/g,'^3').replace(/\bpi\b/g,'π').trim();
  if (!s || s.length > 220 || !/^[\d\s+\-*/^().π]+$/.test(s) || !/[+\-*/^π]/.test(s)) return null;
  const parts = s.match(/(?:\d+\.?\d*|\.\d+)|[+\-*/^()π]/g);
  if (!parts || parts.join('') !== s.replace(/\s/g,'')) return null;
  let i = 0;
  const steps = [];
  const rank = new Map([['+',1],['-',1],['*',2],['/',2],['^',3]]);
  function parse(min = 1) {
    const token = parts[i++];
    let val;
    if (token === '(') {
      val = parse();
      if (parts[i++] !== ')') throw Error('syntax');
    } else if (token === '-' || token === '+') {
      val = (token === '-' ? -1 : 1) * parse(3);
    } else val = token === 'π' ? Math.PI : Number(token);
    if (!Number.isFinite(val)) throw Error('syntax');
    while (rank.get(parts[i]) >= min) {
      const op = parts[i++], right = parse(rank.get(op) + (op === '^' ? 0 : 1));
      const left = val;
      if (op === '/' && !right) throw Error('zero');
      val = op==='+' ? left+right : op==='-' ? left-right : op==='*' ? left*right : op==='/' ? left/right : left**right;
      if (!Number.isFinite(val)) throw Error('range');
      steps.push(decimal(left)+' '+op+' '+decimal(right)+' = '+decimal(val));
    }
    return val;
  }
  try {
    const result = parse();
    if (i !== parts.length) throw Error('syntax');
    return {result,steps};
  } catch(e) {
    return {error:e.message==='zero'?'Division by zero is undefined.':e.message==='range'?'That result is outside the real numbers I can represent.':'Check the numbers, operators and brackets in your expression.'};
  }
}

function arithmetic(question, previous, steps) {
  let q=question.replace(/[?!.]+$/,'').trim().toLowerCase();
  const last = previous.match(/(?:the answer is|result is)\s+(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)/i);
  const follow = q.match(/^(?:now |then |and )?(plus|minus|times|add|subtract|multiply|divide|divided|[+\-*/])\s*(?:(?:that|it|the result|the answer)\s+)?(?:by\s+)?(-?\d+(?:\.\d+)?)(?:\s+(?:to|from) (?:it|that))?$/);
  if (follow && last && !/[eE]/.test(last[1])) {
    const op = ({plus:'+',minus:'-',times:'*',add:'+',subtract:'-',multiply:'*',divide:'/',divided:'/'})[follow[1]] || follow[1];
    if (!/^[-+]\d/.test(q)) q = '('+last[1]+')'+op+'('+follow[2]+')';
  }
  let data;
  const pct=q.match(/^(?:what is |calculate |find )?(-?\d+(?:\.\d+)?)\s*(?:%|percent)\s*of\s*(-?\d+(?:\.\d+)?)$/);
  const root=q.match(/^(?:what is |calculate )?(?:the )?(?:square root of |sqrt\s*\(?|√\s*)(-?\d+(?:\.\d+)?)\)?$/);
  const avg=q.match(/^(?:what is (?:the )?)?(mean|average|median|sum|total)(?: of)?\s+(-?[\d.,\s-]+)$/);
  if(pct) data=calc(pct[1]+' / 100 * '+pct[2]);
  else if(root) {
    const x=Number(root[1]);
    if(x<0)return 'A negative number has no real square root.';
    data={result:Math.sqrt(x),steps:['√'+x+' = '+decimal(Math.sqrt(x))]};
  } else if (avg) {
    const a=avg[2].split(/[,\s]+/).map(Number).sort((a,b)=>a-b);
    if(a.length<2||!a.every(Number.isFinite))return null;
    const sum=a.reduce((s,n)=>s+n,0),mid=Math.floor(a.length/2);
    if(avg[1]==='median')data={result:a.length%2?a[mid]:(a[mid-1]+a[mid])/2,steps:['In order: '+a.join(', ')]};
    else if(['sum','total'].includes(avg[1]))data={result:sum,steps:[a.join(' + ')+' = '+decimal(sum)]};
    else data={result:sum/a.length,steps:['Sum = '+decimal(sum),'Divide by '+a.length]};
  } else data=calc(q);
  if(!data)return null;
  if(data.error)return data.error;
  if(!Number.isFinite(data.result))return 'I cannot represent that number.';
  const result='The answer is '+decimal(data.result)+'.';
  return steps && data.steps.length ? data.steps.slice(0,24).map((s,i)=>(i+1)+'. '+s).join('\n')+'\n\n'+result : result;
}

const units=[
  ['length','m',1,'metre','meter'],['length','km',1000,'kilometre','kilometer'],['length','cm',.01,'centimetre','centimeter'],['length','mm',.001,'millimetre','millimeter'],
  ['volume','L',1,'litre','liter','l'],['volume','mL',.001,'millilitre','milliliter','ml'],['volume','cm³',.001,'cm3','cm^3'],['volume','mm³',.000001,'mm3','mm^3'],['volume','m³',1000,'m3','m^3','cubic metre','cubic meter'],
  ['current','A',1,'ampere','amp'],['current','mA',.001,'milliamp','milliampere'],
  ['power','W',1,'watt'],['power','kW',1000,'kilowatt'],['power','MW',1e6,'megawatt'],['power','mW',.001,'milliwatt'],
  ['voltage','V',1,'volt'],['voltage','mV',.001,'millivolt'],['voltage','kV',1000,'kilovolt'],
  ['pressure','Pa',1,'pascal'],['pressure','kPa',1000,'kilopascal'],['pressure','bar',1e5],
  ['mass','kg',1,'kilogram'],['mass','g',.001,'gram'],['mass','mg',.000001,'milligram'],
  ['time','s',1,'second','sec'],['time','min',60,'minute'],['time','h',3600,'hour','hr']
];
function convert(message) {
  const m=message.replace(/[?.]+$/,'').match(/^(?:convert |what is |how much is )?(-?\d+(?:\.\d+)?)\s*([a-z³^3 ]+?)\s+(?:in|to|into)\s+([a-z³^3 ]+)$/i);
  if(!m)return null;
  function unit(s) {
    return units.find(u=>u[1]===s)||units.find(u=>u.slice(3).some(k=>k.toLowerCase()===s.toLowerCase().replace(/s$/,'')))||
      units.find(u=>u[1].toLowerCase()===s.toLowerCase()&&u[1]!=='MW');
  }
  const a=unit(m[2]),b=unit(m[3]);
  if(!a||!b)return null;
  if(a[0]!==b[0])return 'Those units measure different quantities. Which quantity are you converting?';
  return m[1]+' '+a[1]+' = '+decimal(Number(m[1])*a[2]/b[2])+' '+b[1]+'.';
}

const lessons=[
  [/ohm['’]?s law|ohms law/i,"Ohm’s law","Voltage equals current times resistance, V = I × R.","For an ohmic conductor at a constant temperature, doubling the voltage doubles the current.","With 12 V across 4 Ω, I = V/R = 3 A.","What current flows through 6 Ω at 12 V?",/^(?:2|two)(?:\s*(?:a|amps?|amperes?))?$/i,"2 A, because 12/6 = 2."],
  [/\btransformers?\b/i,"electrical transformers","A transformer uses a changing magnetic field to transfer electrical energy between coils.","In an ideal transformer, the ratio of secondary to primary voltage equals the ratio of turns, Vs/Vp = Ns/Np.","If the primary has 100 turns and the secondary has 50, a 120 V AC input gives about 60 V AC.","For an ideal transformer, does doubling the secondary turns double or halve the output voltage?",/^(?:double|twice|doubles|2x)\b/i,"It doubles, because Vs is proportional to Ns at fixed input."],
  [/\b(?:electric(al)? power|power in a circuit)\b/i,"electrical power","Power measures how quickly electrical energy is transferred. One watt is one joule per second.","For steady DC, P = V × I. For a resistor you can also use P = I²R.","A 12 V device drawing 2 A uses 24 W.","How many watts does a 5 V device drawing 3 A use?",/^15(?:\s*w(?:atts?)?)?$/i,"15 W, because 5 × 3 = 15."],
  [/\b(?:capacitor[s]?|capacitance)\b/i,"capacitors","A capacitor stores energy in an electric field.","Its stored charge is Q = CV and its stored energy is CV²/2.","A 2 μF capacitor at 5 V stores 10 μC of charge.","What happens to the charge if voltage doubles at fixed capacitance?",/^(?:it )?double/i,"It doubles because Q = CV."],
  [/\b(?:dns|domain name system)\b/i,"DNS","DNS helps a device find the IP address linked to a domain name.","A resolver checks its cache and asks other name servers when needed.","When you enter example.com, your browser may request its address with DNS before connecting.","What does DNS stand for?",/^domain name system$/i,"Domain Name System."],
  [/\b(?:osi model|osi layers)\b/i,"the OSI model","The OSI model divides network communication into seven layers.","From layer 1 to 7 they are physical, data link, network, transport, session, presentation and application.","An IP address belongs to the network layer. TCP runs at the transport layer.","Which layer uses MAC addresses?",/^(?:the )?(?:data link(?: layer)?|layer 2|2)$/i,"The data link layer, layer 2."],
  [/\b(?:viscosity|viscous force[s]?)\b/i,"viscosity","Viscosity measures a fluid’s resistance to layers sliding past each other.","A Newtonian fluid has shear stress proportional to its velocity gradient.","At room temperature honey is more viscous than water.","Which is more viscous at room temperature, honey or water?",/^honey$/i,"Honey resists flow more strongly."],
  [/\b(?:loop[s]?|iteration)\b/i,"loops","A loop repeats a group of instructions.","A for loop often runs over a sequence. A while loop continues as long as a condition holds.","In Python, for i in range(3): print(i) prints 0, 1 and 2.","How many times does the body of for i in range(4) run?",/^(?:four|4)(?: times)?$/i,"Four times, for 0, 1, 2 and 3."],
  [/\b(?:gravity|gravitation)\b/i,"gravity","Gravity is the attraction between objects with mass.","Near Earth, a freely falling object's speed increases by about 9.81 metres per second each second, ignoring air resistance.","A dropped ball speeds up as it falls.","Does a falling ball speed up or slow down if we ignore air resistance?",/^(?:it )?(?:speeds? up|accelerates?)$/i,"It speeds up because Earth's gravity accelerates it downward."],
  [/\b(?:photosynthesis)\b/i,"photosynthesis","Photosynthesis lets plants use light to make sugars from water and carbon dioxide.","Chlorophyll absorbs light. The plant stores some of that energy in chemical bonds and releases oxygen.","A leaf uses light and carbon dioxide from the air to build sugars.","Which gas do plants take in for photosynthesis?",/^(?:carbon dioxide|co2|co₂)$/i,"Carbon dioxide."]
];

function tutor(q,history) {
  const prior=history.at(-1)?.role==='assistant'?history.at(-1).content:'';
  const asked=lessons.find(x=>prior.endsWith(x[5]));
  if(asked&&q.length<40&&!/[?]/.test(q)&&!/\b(?:explain|what|give|quiz|tell|next)\b/i.test(q)) {
    return (asked[6].test(q.replace(/[.!]$/,''))?'Correct. ':'The answer is ')+asked[7];
  }
  const follow=/^(?:and |now )?(?:why|how(?: does (?:it|that) work)?|more|tell me more|go on|continue|explain(?: it| that)?(?: again| simply| in simple english| further)?|(?:give|show)(?: me)? (?:another |an? )?(?:example|question)|example|quiz me|test me|what about (?:it|that)|what is (?:it|that)|simplify(?: it)?|what is the formula)[?!.]*$/i.test(q);
  const source=follow?[...history].reverse().find(x=>x.role==='user' && !/^(?:and |now )?(?:why|more|how|show me an example|give me an example|tell me more|go on|continue|explain it|explain that|quiz me|test me|example|what is the formula)[?!.]*$/i.test(x.content))?.content:q;
  if(!source||source.length>115||/transformers?\b.*\b(?:movie|film|ai|language|attention|neural)/i.test(source))return null;
  const found=lessons.filter(t=>t[0].test(source));
  if(found.length!==1)return null;
  const [,,basic,detail,example,question]=found[0];
  if(!follow && !/^(?:what|how|define|explain|describe|tell|give|show|quiz|test|teach|help|can you|please|why|i want|example|an? |the )/i.test(q) && q.split(/\s+/).length>3)return null;
  if(/quiz|test me|question/i.test(q))return question;
  if(/example/i.test(q))return example;
  if(/simpl|brief/i.test(q))return basic;
  if(follow&&!/quiz|test/i.test(q))return detail+'\n\n'+example;
  return basic+'\n\n'+detail+(/\b(?:detail|step by step|example)\b/i.test(q)?'\n\n'+example:'');
}

export function reason(message, history, preferences) {
  const last=history.at(-1)?.role==='assistant'?history.at(-1).content:'';
  const prior=[...history].reverse().find(t=>t.role==='user')?.content;
  const show=/^(?:show (?:me )?(?:the |your )?(?:work|steps|working)|how did you (?:calculate|get) (?:that|it)|explain (?:it|that) step by step)[?.!]*$/i.test(message);
  const q=show&&prior?prior:message;
  const math=arithmetic(q.replace(/\s+step by step[?.!]*$/i,''),show?history.at(-3)?.content||'':last,preferences.steps||show||/step by step/i.test(q));
  if(math)return math;
  const units=convert(q);
  if(units)return units;
  const electrical=q.match(/(\d+(?:\.\d+)?)\s*(?:v(?:olts?)?)\b/i);
  const amps=q.match(/(\d+(?:\.\d+)?)\s*(?:a(?:mps?|mperes?)?)\b/i);
  const ohms=q.match(/(\d+(?:\.\d+)?)\s*(?:ohms?\b|Ω)/i);
  if(/current|voltage|resistance|ohm|power|watts|find|calculate/i.test(q)&&!/ac\b|phase|parallel|series|\d+\s*[-+]/i.test(q)){
    if(electrical&&ohms&&!amps&&+ohms[1]>0&&/\bcurrent\b/i.test(q))return 'I = V / R = '+electrical[1]+' / '+ohms[1]+' = '+decimal(electrical[1]/ohms[1])+' A.';
    if(amps&&ohms&&!electrical&&/\bvoltage\b/i.test(q))return 'V = I × R = '+amps[1]+' × '+ohms[1]+' = '+decimal(amps[1]*ohms[1])+' V.';
    if(electrical&&amps&&/\b(?:power|watts)\b/i.test(q))return 'For DC, P = V × I = '+electrical[1]+' × '+amps[1]+' = '+decimal(electrical[1]*amps[1])+' W.';
    if(electrical&&amps&&!ohms&&+amps[1]>0&&/\bresistance\b/i.test(q))return 'R = V / I = '+electrical[1]+' / '+amps[1]+' = '+decimal(electrical[1]/amps[1])+' Ω.';
  }
  return tutor(message,history);
}
