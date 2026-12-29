# BRIE Scope v1

A small BRIE language model for studying the legal and administrative side of penetration testing. It runs in the existing Worker. It uses no external model, inference API, training data service or hosted training job.

## Try it

Type `/legal` in chat to see 17 numbered lessons. Try `/legal Do I need written permission to test a website?`, `/legal What are the rules of engagement?` or `/legal Do I need a licence in Zambia?`. Follow a lesson with `example`, `quiz me`, `show answer` or `next` when recent chat is enabled. Ask for a template for a permission letter, rules of engagement or a report.

In the web app, turn on **My rules → BRIE Scope → Save rules** to keep subsequent questions in this study mode. Other clients can set `mode` to `pentest-legal`. General chat is still available when the switch is off. A matching pentest question or a lesson follow-up can also enter Scope automatically.

## Training

Run the following commands from this folder in Python 3.10+ with NumPy and Node.js 22 or newer installed. The training run used NumPy 2.3.5 and a CPU.

```sh
python3 train.py
node bench.mjs
cd ../cloudflare_worker
npm run test:local
```

The training script reads only `lessons.txt` and `variants.txt`. It uses 589 distinct labeled titles and questions, plus 85 short texts from the lessons. It writes `training.json` and `../cloudflare_worker/src/scope_weights.js`. The latter includes the quantized weights, vocabulary, lessons and source links. No user chats, stored principles, site data or pretrained weights enter training. Seeded runs can differ slightly across numerical libraries.

The 554,057 parameters include 192-dimensional embeddings, a 256-unit hidden layer and an output distribution over 905 tokens. A normalized context vector and two positional embeddings summarize up to 64 tokens. Training combines next-word prediction with predicting a lesson token following a question. Adam trains all layers from random initialization over 20 epochs. Each tensor is stored as signed 8-bit values with an independent scale.

## How replies work

The language model ranks 17 possible next lesson tokens. The Worker uses the winning lesson, explicit topic and jurisdiction cues, or a clarification. The minimum model score of 0.80 is a routing heuristic. It cannot estimate legal correctness. The actual answer text comes from the authored lessons and templates. This keeps the legal references inspectable and limits what the specialist can say. Scope has no testing tools or external search.

The Worker authenticates and rate limits requests as usual. Scope does not write the case to the messages table. The app may keep ordinary local chat history. Never enter credentials, identifiable evidence or sensitive client details. Brief answers and bullets work in Scope. Personal values and shortcuts are handled separately from the source material.

## Evaluation

These are small, author-written English topic selection tests. The benchmark rejects exact normalized duplicates across evaluation sets and the training material. Training never reads any evaluation file. The 68 development questions informed wording changes. The remaining 85 questions were written after training. We used failures to correct application routing. The final two columns are regression results for the corrected implementation.

| Set | Questions | Model alone, correct first choice | Correct lesson served | Asked for clarification |
| --- | ---: | ---: | ---: | ---: |
| Development | 68 | 63 | 62 | 6 |
| Holdout | 51 | 45 | 46 | 5 |
| Final | 34 | 31 | 31 | 3 |

Before routing fixes, the two post-training sets together produced 70 correct answers, 11 clarifications and 4 wrong lesson choices. After the fixes the same 85 cases yielded 77 correct lessons and 8 clarifications. New wording can still be misclassified. These figures measure topic selection on these examples only. They do not establish independent legal accuracy or general intelligence.

## Sources and limits

The general lessons are original educational examples informed by [NIST SP 800-115](https://csrc.nist.gov/pubs/sp/800/115/final), including its planning and reporting guidance. General planning practices are distinct from legal obligations. The Zambia lessons reference [Cyber Crimes Act 2025, section 3](https://zicta.zm/uploads/legislation/e4bd27df-c602-4c42-ab78-24d603a774bf-acts-no.-4-of-2025-the-cyber-crimes.pdf), [Cyber Security Act 2025, sections 41–42](https://www.parliament.gov.zm/node/12319) and [Data Protection Act 2021, section 12](https://www.parliament.gov.zm/node/8853).

The legal references are static and cover selected provisions in Zambia. Check the current text, regulations and any later amendments with a qualified local adviser. BRIE cannot grant permission or determine whether a particular engagement is lawful. Review the lesson text and links before retraining whenever a source changes.
