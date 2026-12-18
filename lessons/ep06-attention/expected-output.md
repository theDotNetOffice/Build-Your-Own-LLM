# Ep 6: expected output

Real run on 18 Dec 2026 (Python 3.13, torch 2.16.0, Linux, CPU only). Both scripts use fixed seeds, so a second run on the same computer prints exactly the same output. On another computer or operating system the last decimal of a loss or weight can differ, because CPUs can add up floating-point numbers in a different order.

## Run 1: attention explained with real numbers

Command:

```
python attention_demo.py
```

Output (exit code 0, about 2 seconds):

```
Ep 6: attention explained with real numbers

1. Why RNNs struggled: one running memory, updated one token at a time
   after  2 tokens, share of the first token left in the memory: 0.250000
   after  5 tokens, share of the first token left in the memory: 0.031250
   after 10 tokens, share of the first token left in the memory: 0.000977
   after 20 tokens, share of the first token left in the memory: 0.000001
   steps that must run one after another for 20 tokens: RNN 20, attention 1 (one matrix multiply)

2. Query, key and value with library cards (hand-made numbers, d_k = 2)
   query of 'service' (what it looks for): [2.0, 0.0]
      Priya: key [0.0, 2.0]  value [0.0, 1.0]
      fixed: key [0.5, 0.5]  value [0.2, 0.2]
        the: key [0.0, 0.0]  value [0.0, 0.0]
      login: key [2.0, 0.0]  value [1.0, 0.0]
    service: key [1.0, 0.0]  value [0.5, 0.0]
   scores q.k:               [0.00, 1.00, 0.00, 4.00, 2.00]
   divided by sqrt(2) = 1.414: [0.00, 0.71, 0.00, 2.83, 1.41]
   softmax (weights):        [0.04, 0.08, 0.04, 0.68, 0.16]  sum 1.00
   output = weights x values: [0.773, 0.056]
   our attention() function gives the same output: True

3. Why divide by sqrt(d): random queries and keys, 8 keys each, 2,000 tries
   d =   2: spread of scores   1.42 -> after / sqrt(d) 1.00;  biggest weight: not scaled 0.41, scaled 0.33
   d =  16: spread of scores   3.98 -> after / sqrt(d) 0.99;  biggest weight: not scaled 0.75, scaled 0.36
   d =  64: spread of scores   8.07 -> after / sqrt(d) 1.01;  biggest weight: not scaled 0.88, scaled 0.36
   d = 512: spread of scores  22.46 -> after / sqrt(d) 0.99;  biggest weight: not scaled 0.96, scaled 0.36

4. One self-attention head (untrained, random numbers)
   ['·Priya', '·fixed', '·the', '·login', '·service'] -> ids [364, 429, 268, 301, 267]
   x (1, 5, 16) -> q (1, 5, 16), k (1, 5, 16), v (1, 5, 16)
   scores q @ k^T: (1, 5, 5) -> output (1, 5, 16)
   parameters in the head: 3 x 16 x 16 = 768
   attention matrix (row = the token that looks, column = the token it looks at):
               ·Priya   ·fixed     ·the   ·login ·service
      ·Priya     0.30     0.21     0.20     0.12     0.17
      ·fixed     0.27     0.12     0.27     0.16     0.18
        ·the     0.10     0.21     0.11     0.19     0.39
      ·login     0.17     0.17     0.21     0.22     0.23
    ·service     0.17     0.20     0.12     0.23     0.29
   every row adds up to 1: True

5. The causal mask: a token may look at itself and earlier tokens only
   mask (1 = may look):
      ·Priya  [1, 0, 0, 0, 0]
      ·fixed  [1, 1, 0, 0, 0]
        ·the  [1, 1, 1, 0, 0]
      ·login  [1, 1, 1, 1, 0]
    ·service  [1, 1, 1, 1, 1]
   row for '·fixed' before the mask: [0.38, -0.45, 0.38, -0.11, -0.05]
   row for '·fixed' after the mask:  [0.38, -0.45, -inf, -inf, -inf]
   attention matrix with the mask:
               ·Priya   ·fixed     ·the   ·login ·service
      ·Priya     1.00     0.00     0.00     0.00     0.00
      ·fixed     0.70     0.30     0.00     0.00     0.00
        ·the     0.23     0.51     0.26     0.00     0.00
      ·login     0.22     0.22     0.27     0.28     0.00
    ·service     0.17     0.20     0.12     0.23     0.29
   change the last token: '·build' instead of '·service'
   biggest change in the outputs of the first 4 tokens: with mask 0.000000, without mask 0.716241
   our masked head matches PyTorch's built-in attention: True

```

## Run 2: one attention head, trained

Command:

```
python train_attention.py
```

Output (exit code 0, about 35 seconds):

```
Ep 6: one attention head, trained on our team log

1. Two small language models, same size of vectors, same training
   training tokens 8,446; validation: 20 days, each read from its first token; longest day 63 tokens, context 64
   no attention: 30,648 parameters
      step    0: validation loss 6.363
      step  500: validation loss 1.093
      step 1000: validation loss 1.093
      step 1500: validation loss 1.085
      step 2000: validation loss 1.078
   one head: 33,720 parameters
      step    0: validation loss 6.465
      step  500: validation loss 0.831
      step 1000: validation loss 0.790
      step 1500: validation loss 0.793
      step 2000: validation loss 0.794

2. "Priya will deploy the login service on ..." -> which day? (the day after the stand-up day)
   no attention: right 7 of 16 (44%); its guesses: Tuesday 16
       one head: right 16 of 16 (100%); its guesses: Tuesday 7, Wednesday 4, Thursday 3, Friday 2

3. What the trained head looks at (a validation day it never trained on)
   'Monday stand-up. Arjun reviewed the payment service. Anita will fix the search service on Tuesday. The search tests passed. The order tests failed. Karthik will review the search service on Tuesday. Anita asked Meera to review the login pull request.'
   row for '·on' (position 17): the 3 biggest weights: 'Monday' (position 0) 0.95, '·reviewed' (position 6) 0.03, '·on' (position 17) 0.01
   real next token '·Tuesday'; the model gives it p = 0.99
   saved outputs/attention_matrix.png
   saved outputs/attention_lm.pt

4. The same model trained WITHOUT the causal mask
   training loss at the end: 0.016 (looks wonderful)
   validation loss when it can still see the next token: 0.140
   validation loss when the next token is hidden, as in real generation: 3.938
   the masked model from section 1: 0.794
   average weight each token puts on the NEXT token (the answer): 0.72
   generated without the mask: 'Monday stand-up.. Priya deployed. Priya deployed. Priya deployed. Priya deployed. Priya. Priya deployed. Priya deployed. Priya. Priya Priya'

5. Generate with the masked one-head model
   'Monday stand-up. Priya will test the order service on' -> '·Tuesday' p = 0.99
   'Tuesday stand-up. Priya will test the order service on' -> '·Wednesday' p = 0.99
   'Wednesday stand-up. Priya will test the order service on' -> '·Thursday' p = 1.00
   'Thursday stand-up. Priya will test the order service on' -> '·Friday' p = 0.99
   'Friday stand-up. Priya will test the order service on' -> '·Monday' p = 1.00
   a new day (seed 2026): 'Wednesday stand-up. The payment service was slow, so Ravi added a cache. The search service was slow, so Ravi added a cache. The login service was slow, so Anita added a cache. Anita will fix the order service on Thursday.'

```

Files written to `outputs/`: `attention_demo_report.txt`, `train_attention_report.txt`, `attention_lm.pt` (about 135 KB), `attention_matrix.png`.

## Run 3: tests

```
pytest
```

```
.......                                                                  [100%]
7 passed
```
