"""Train BRIE Scope from random initialization. Only the authored training files are read.
Usage: python3 train.py     Requires Python 3.10+ and NumPy.
"""
from pathlib import Path
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import re, json, base64, time
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
EXPORT = HERE.parent / 'cloudflare_worker' / 'src'
SEED = 20261229
CONTEXT, WIDTH, HIDDEN = 64, 192, 256
EPOCHS, BATCH = 20, 192
rng = np.random.default_rng(SEED)
sources = {
    "guide": ["NIST SP 800-115 · Planning and reporting", "https://csrc.nist.gov/pubs/sp/800/115/final"],
    "access": ["Zambia · Cyber Crimes Act 2025, section 3", "https://zicta.zm/uploads/legislation/e4bd27df-c602-4c42-ab78-24d603a774bf-acts-no.-4-of-2025-the-cyber-crimes.pdf"],
    "licence": ["Zambia · Cyber Security Act 2025, sections 41–42", "https://www.parliament.gov.zm/node/12319"],
    "data": ["Zambia · Data Protection Act 2021, section 12", "https://www.parliament.gov.zm/node/8853"]
}

def tokenize(text):
    return re.findall("[a-z0-9]+", text.lower().replace("authoris","authoriz").replace("licence","license").replace("cybersecurity","cyber security"))

cards, cases, sequences = [], [], []
for block in (HERE/"lessons.txt").read_text(encoding='utf-8').strip().split("\n\n"):
    header, short, detail, example, quiz, solution, line = block.splitlines()
    tag, title, source = header[1:].split("|")
    assert source in sources
    label = "<"+tag+">"
    examples = [title, *line.split("|")]
    cards.append(dict(id=tag, title=title, source=source, short=short, detail=detail, example=example, quiz=quiz, solution=solution))
    for q in examples:
        if (tokenize(q),label) not in cases:
            cases.append((tokenize(q), label))
    for s in [short, detail, example, quiz, solution]:
        sequences.append([label, *tokenize(s), "<end>"])
for row in (HERE/"variants.txt").read_text(encoding="utf-8").strip().splitlines():
    name,*phrases=row.split("|")
    label="<"+name+">"
    assert any(k["id"]==name for k in cards)
    for q in phrases:
        if (tokenize(q),label) not in cases:
            cases.append((tokenize(q),label))
assert len(set(tuple(t) for t,_ in cases)) == len(cases)
labels = ["<"+x["id"]+">" for x in cards]
vocab = ["<pad>","<unk>","<start>","<case>","<end>"] + labels
terms = sorted({w for seq in sequences for w in seq} | {w for ws,_ in cases for w in ws})
vocab.extend(w for w in terms if w not in vocab)
idx = {w:i for i,w in enumerate(vocab)}
V=len(vocab)
df = Counter()
for ws,_ in cases: df.update(set(ws))
weights=np.array([np.clip(np.log((len(cases)+1)/(df[w]+1))/4, .12, 1.45) for w in vocab],np.float32)
weights[:5+len(cards)] = 0
weights[5:5+len(cards)] = 1.0
for w in 'a of by and for an out what when how during in my should this about the to can we me i with after who do is does why are before it as our from please on test testing penetration pentest security cyber'.split():
    if w in idx: weights[idx[w]] *= .25
weights = np.round(weights,4)
texts = sequences + [["<start>",*ws,"<end>"] for ws,_ in cases]
# Ordinary next-word loss and a next-token task with a constrained answer vocabulary.
ordinary=[]
for seq in texts:
    ids=[idx[x] for x in seq]
    for i in range(1,len(ids)):
        ordinary.append((ids[max(0,i-CONTEXT):i],ids[i]))
tagged=[([idx[w] for w in ws],idx[tag]) for ws,tag in cases]
def rand(shape,scale):
    return (rng.standard_normal(shape)*scale).astype(np.float32)
params=[rand((V,WIDTH),.065),rand((3*WIDTH,HIDDEN),.075),np.zeros(HIDDEN,'f'),
        rand((HIDDEN,V),.055),np.zeros(V,'f')]
E,A,b,U,c=params
E[0,:]=0
ms=[np.zeros_like(p) for p in params]
vs=[np.zeros_like(p) for p in params]
def features(rows):
    lengths=[len(x) for x,_ in rows]
    cols=np.array([t for x,_ in rows for t in x])
    rr=np.repeat(np.arange(len(rows)),lengths)
    # Sparse normalized context pool plus two positional embeddings.
    bag=np.zeros((len(rows),V),'f')
    np.add.at(bag,(rr,cols),weights[cols])
    bag /= np.maximum(1,np.linalg.norm(bag,axis=1,keepdims=True))
    last=np.array([x[-1] for x,_ in rows])
    prev=np.array([x[-2] if len(x)>1 else 0 for x,_ in rows])
    y=np.array([y for _,y in rows])
    return bag,last,prev,y
def task_rows():
    pool=[]
    for sent,label in tagged:
        pool.append((sent+[3], label))
        for _ in range(8):
            sample = [w for w in sent if rng.random() > (.14 if weights[w]>.4 else .45)]
            if not any(weights[w]>.4 for w in sample):sample=sent[:]
            if rng.random()<.5:rng.shuffle(sample)
            # End-position dropout encourages using the whole question.
            if rng.random()<.65:
                # Vary wording around topic cues while keeping the label fixed.
                extras=rng.choice(len(tagged),size=2)
                for extra in extras:
                    other=tagged[extra][0]
                    weak=[i for i in other if weights[i]<.8]
                    if weak:sample.append(int(rng.choice(weak)))
            elif rng.random()<.65:sample=sample+[1]
            pool.append((sample+[3], label))
    return pool
counter=0
start=time.time()
curve=[]
print(f'{V} tokens, {sum(x.size for x in params)} parameters, {len(cases)} training questions, {len(ordinary)} word transitions',flush=True)
for epoch in range(EPOCHS):
    dataset=ordinary+task_rows()
    rng.shuffle(dataset)
    losses=[]
    rate=.003*(.18+.82*(1-epoch/EPOCHS))
    for off in range(0,len(dataset),BATCH):
        bag,last,prev,y=features(dataset[off:off+BATCH])
        n=len(y)
        X=np.concatenate([bag@E,E[last],E[prev]],axis=1)
        mask=(rng.random(X.shape)>.1).astype('f')/.9
        X*=mask
        h=np.tanh(X@A+b)
        logits=h@U+c
        logits-=logits.max(axis=1,keepdims=True)
        p=np.exp(logits)
        p/=p.sum(axis=1,keepdims=True)
        losses.extend(-np.log(p[np.arange(n),y]+1e-12))
        p[np.arange(n),y]-=1
        p/=n
        z=(p@U.T)*(1-h*h)
        dX=(z@A.T)*mask
        dE=bag.T@dX[:,:WIDTH]
        np.add.at(dE,last,dX[:,WIDTH:WIDTH*2])
        np.add.at(dE,prev,dX[:,WIDTH*2:])
        dE[0]=0
        grads=[dE,X.T@z,z.sum(axis=0),h.T@p,p.sum(axis=0)]
        counter+=1
        for weight,g,m,v in zip(params,grads,ms,vs):
            m*=.9
            m+=.1*g
            v*=.999
            v+=.001*g*g
            weight-=rate*(m/(1-.9**counter))/(np.sqrt(v/(1-.999**counter))+1e-8)
    curve.append(round(float(np.mean(losses)),5))
    print(f'epoch {epoch+1:02d} loss {curve[-1]:.5f} time {time.time()-start:.1f}s',flush=True)

def q8(matrix):
    scale=float(np.max(np.abs(matrix)))/127.0
    blob=np.rint(matrix/scale).clip(-127,127).astype(np.int8).tobytes()
    return {"shape":list(matrix.shape),"scale":scale,"data":base64.b64encode(blob).decode("ascii")}

model={"name":"brie-scope-v1","context":CONTEXT,"width":WIDTH,"hidden":HIDDEN,"vocab":vocab,"weights":weights.astype(float).round(4).tolist(),"cards":cards,"sources":sources,"n":sum(x.size for x in params),
       "tensors":[q8(a) for a in [E,A,b,U.T,c]]}
EXPORT.mkdir(parents=True,exist_ok=True)
(EXPORT/'scope_weights.js').write_text("export const SCOPE = "+json.dumps(model,separators=(',',':'))+";\n",encoding='utf-8')
stats=dict(name=model['name'],seed=SEED,parameters=model['n'],vocabulary=len(vocab),topics=len(cards),training_questions=len(cases),training_texts=len(sequences),next_word_examples=len(ordinary),topic_examples_per_epoch=len(cases)*9,epochs=EPOCHS,loss=curve,optimizer="Adam",weight_format="signed int8, scale per tensor",numpy=np.__version__)
(HERE/'training.json').write_text(json.dumps(stats,indent=2)+"\n",encoding='utf-8')
