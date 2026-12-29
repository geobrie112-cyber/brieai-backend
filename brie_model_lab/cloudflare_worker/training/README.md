# BRIE Scope Word 2.2

Use /scope or /legal in BRIE chat. Try “Compare independent peer review and automated findings”, “more”, then “steps”. The existing pentest-legal client mode remains supported.

This release syncs the original 5,772,937 parameter BRIE Scope Word 2.1 checkpoint from brie-api. Its original training program was unavailable on main. Keep word_weights.js and all seven word_part modules together. The separate Scope v1 router handles legal topics.

The new professional practice decoder adds 1,079,808 trained parameters, 60 concepts and 12 topics. The two decoders total 6,852,745 parameters. Each runs only on its own concepts. The planner selects concepts using question terms, the existing classifiers, recent context and supported preferences. Each decoder predicts words from a restricted vocabulary given a concept, style and the previous three tokens. A response can combine two topics. The model is designed to express known concepts. It cannot reason reliably outside them. Menus, forms and some study aids are fixed. References are further reading, not verbatim sources or legal advice.

The new examples are original teaching scenarios informed by the [ACM Code](https://www.acm.org/code-of-ethics), including professional review, integrity, privacy and accessibility. They are separate from user preferences. No private conversations or user rule text were used for training.

## Rebuild and check

From cloudflare_worker, with Python, NumPy and Node 22 or later, run

    OPENBLAS_NUM_THREADS=3 python training/train.py
    npm run test:local

The CPU trainer learns next-token prediction over 2,555 training positions with SGD and exports packed 4-bit weights after checking quantized predictions. The recorded run took 11 epochs. Reproduction checks measure memorization. The 12 separately worded routing checks exercise topic selection using known aliases, not a blind benchmark. Numerical results can vary with BLAS. The local suite does not establish production latency or account quotas.
