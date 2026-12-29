# BRIE Reason 1

This release adds a 11,604,992-parameter conditional neural language model trained locally from random initialization. No external model, user conversations or hosted training service is required. Existing chat features, including Scope, still use their own models and rules.

Try these prompts in general chat. Use /reason before a question to explicitly select the local path, including when Scope is enabled.

- Leya is older than Kim. Kim is older than Niko. Who is youngest?
- Is Leya older than Niko?
- All robins are birds. All birds are animals. Kito is a robin. Is Kito an animal?
- I have 17 boxes with 13 pens each. How many pens in total?
- Find total power for 4 ohms and 6 ohms in parallel with 12V.
- Compare a capacitor and an inductor.

## How it works

The planner parses bounded English patterns, computes graph paths, propagates positive implications, or evaluates numerical formulas. It passes semantic keys to the language model. The network predicts tokens conditioned on a key and the previous three tokens. A copy step inserts names, values and computed relationships. Facts are reused across comparisons. The model has a 1,466-token vocabulary, 612 conditions, 1,792 hidden units and a learned 48-token shortlist per condition. Shortlists contain token IDs in numeric order. They do not specify the order of a sentence. Most weights use two bits with per-row scales. A sparse residual restores precision where quantization changed the winning prediction.

This is a controlled generator. It memorizes many short clauses. It does not learn general logic from scratch, generate arbitrary essays or resolve every paraphrase. Some unsupported requests fall through to existing answers, retrieval or clarification. Explicit /reason requests stay local. State each fact as a separate sentence. Use simple singular names, regular plurals, consistent units and explicit quantities. Avoid ambiguous comparisons, negative premises and mixed circuits. The calculator assumes ideal DC resistors. Smoke tests do not measure accuracy on open-ended questions.

## Reproduction

Use NumPy and Python 3.12 plus Node 22 or newer from the Worker folder.

    OPENBLAS_NUM_THREADS=3 python training/reason.py
    OPENBLAS_NUM_THREADS=4 python training/compact.py
    npm run test:local

The first step fits next-token predictions on the 396 original Scope statements exported from the deployed BRIE decoders, 138 new general study statements and 78 semantic forms. The second checks predictions against the entire vocabulary, tunes output residuals and builds shortlists. This run used 65 epochs, 6,351 training positions and 16 calibration rounds. Numerical differences across BLAS builds can affect reproducibility. Only deploy a validated checkpoint. The 534 statement checks measure reproduction. The separately authored tests cover 15 API scenarios and 25 generated comparisons. No paid inference binding or change of Cloudflare plan is needed by this code. Check bundle limits before deploying to a different account.
