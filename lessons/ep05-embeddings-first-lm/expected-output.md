# Ep 5: expected output

Real run on 18 Dec 2026 (Python 3.13, torch 2.16.0, Linux, CPU only). Both scripts use fixed seeds, so a second run on the same computer prints exactly the same output. On another computer or operating system the last decimal of a loss or similarity can differ, because CPUs can add up floating-point numbers in a different order.

## Run 1: our first language model

Command:

```
python first_lm.py
```

Output (exit code 0, about 5 seconds):

```
Ep 5: embeddings and next-token prediction

1. Text to token IDs (our BPE tokenizer from Ep 4)
   200 days of notes: 180 to train on, 20 to check on
   asked for 512 tokens, learned 181 merges, vocabulary size 440
   training tokens: 8,446, validation tokens: 914
   different tokens actually used: 66
   'Monday stand-up. Anita asked Meera to review the search pull request.'
   -> ['Monday', '·stand', '-', 'up', '.', '·Anita', '·asked', '·Meera', '·to', '·review', '·the', '·search', '·pull', '·request', '.']
   -> [405, 297, 45, 292, 46, 358, 378, 384, 377, 304, 268, 313, 379, 381, 46]

2. Token embeddings
   embedding table shape: (440, 16) (one row of 16 numbers per token)
   ['·Priya', '·fixed', '·the', '·invoice', '·service'] -> ids [364, 429, 268, 309, 267]
   ids shape (5,) -> vectors shape (5, 16)
   row for '·Priya' (first 4 of 16 numbers): [0.235, 1.018, 2.263, -1.297]
   lookup is the same as one-hot times the table: True
   parameters in the table: 7,040

3. Positional embeddings
   position table shape: (8, 16) (one row per position 0 to 7)
   ['·build', '·failed'] vs ['·failed', '·build']
   token vectors only: same two vectors, just swapped: True
   '·build' at position 0 vs '·build' at position 1, cosine similarity: token only 1.000, token + position 0.099
   batch (2, 2) -> token vectors (2, 2, 16) + position vectors (2, 16) -> (2, 2, 16)

4. Next-token prediction: one sentence, many examples
   input    '·Priya' -> target '·fixed'
   input    '·fixed' -> target '·the'
   input      '·the' -> target '·invoice'
   input  '·invoice' -> target '·service'
   input  '·service' -> target '.'
   training examples: 8,445, validation examples: 913

5. A count-based model
   '·the' was followed by 510 tokens in training. Most common next tokens:
       '·login'   93 times  p = 0.182
     '·invoice'   92 times  p = 0.180
     '·billing'   90 times  p = 0.176
      '·search'   82 times  p = 0.161
       '·order'   79 times  p = 0.155
     '·payment'   74 times  p = 0.145
   validation pairs never seen in training: 0
   validation loss, plain counts: 1.085
   a new sentence 'Ravi tested the payment cache.': pairs never counted: ["'·payment' -> '·cache'"]
   loss on it, plain counts: inf
   validation loss, add 1 to every count: 2.313
   loss on the new sentence, add 1: 3.599
   validation loss, add 0.01 to every count: 1.119
   loss on the new sentence, add 0.01: 3.112
   count table for a context of 1 token(s): 193,600 cells
   count table for a context of 2 token(s): 85,184,000 cells
   count table for a context of 3 token(s): 37,480,960,000 cells
   generated (counts, seed 2026): 'Monday stand-up. The payment service. The order pull request. Meera added a cache. Anita added a cache. The login tests for the search build failed. The billing'

6. A trained PyTorch model
   FirstLM: embedding 440 x 16 + linear 16 -> 440, 14,520 parameters
   loss if every token were equally likely: ln(440) = 6.087
   step    0: train loss 6.369, validation loss 6.352
   step  300: train loss 1.049, validation loss 1.120
   step  600: train loss 1.039, validation loss 1.125
   step  900: train loss 1.038, validation loss 1.127
   step 1200: train loss 1.033, validation loss 1.110
   step 1500: train loss 1.026, validation loss 1.102
   validation loss: plain counts 1.085, counts add 0.01 1.119, trained model 1.102
   loss on the new sentence 'Ravi tested the payment cache.': trained model 3.085
   perplexity (e to the loss): counts add 0.01 3.06, trained 3.01
   saved outputs/first_lm.pt

7. Meaning as distance: the 3 nearest tokens (cosine similarity)
      '·Priya' before training: '·passed' 0.64, 'Tuesday' 0.47, '·failed' 0.43
      '·Priya' after  training: '·Karthik' 0.86, '·Anita' 0.84, '·Meera' 0.81
    '·invoice' before training: '·Tuesday' 0.67, '·order' 0.46, '·Priya' 0.37
    '·invoice' after  training: '·billing' 0.85, '·order' 0.84, '·search' 0.77
    '·Tuesday' before training: '·invoice' 0.67, '·Meera' 0.52, '·request' 0.44
    '·Tuesday' after  training: '·request' 0.70, '·Thursday' 0.64, '·Wednesday' 0.60
      '·fixed' before training: '·service' 0.52, '·wrote' 0.49, 'Monday' 0.44
      '·fixed' after  training: '·reviewed' 0.80, '·restarted' 0.75, '·for' 0.67
     '·passed' before training: '·Priya' 0.64, '·failed' 0.61, 'Wednesday' 0.47
     '·passed' after  training: '·failed' 0.84, '·cache' 0.71, '·Wednesday' 0.69
   saved outputs/embedding_map.png

8. Autoregressive generation with the trained model
   last token      '.' -> picked '·Meera' (p = 0.07)
   last token '·Meera' -> picked '·wrote' (p = 0.20)
   last token '·wrote' -> picked '·four' (p = 0.27)
   last token  '·four' -> picked '·unit' (p = 1.00)
   generated (trained model, seed 2026): 'Monday stand-up. Meera wrote four unit tests for the order tests for the order service. Anita added a cache. Arjun added a cache. The payment service was slow, so Anita added a cache. Anita added a cache'

```

## Run 2: temperature, Top-K and Top-P

Command:

```
python sampling.py
```

Output (exit code 0, about 1 second):

```
Ep 5: temperature, Top-K and Top-P

1. Temperature: the next token after '·Priya'
   temperature 0.5: ·asked 0.39, ·will 0.25, ·wrote 0.16, ·to 0.11, ·added 0.08, ·tested 0.01, ·deployed 0.00, ·restarted 0.00
   temperature 1.0: ·asked 0.26, ·will 0.21, ·wrote 0.16, ·to 0.14, ·added 0.11, ·tested 0.03, ·deployed 0.03, ·restarted 0.02
   temperature 1.5: ·asked 0.19, ·will 0.16, ·wrote 0.14, ·to 0.12, ·added 0.11, ·tested 0.05, ·deployed 0.04, ·restarted 0.04

2. Top-K
   top_k=3: ·asked 0.41, ·will 0.33, ·wrote 0.26
   top_k=5: ·asked 0.29, ·will 0.23, ·wrote 0.19, ·to 0.16, ·added 0.13

3. Top-P
   top_p=0.5: keeps 3 tokens: ·asked 0.41, ·will 0.33, ·wrote 0.26
   top_p=0.9: keeps 6 tokens: ·asked 0.28, ·will 0.23, ·wrote 0.18, ·to 0.15, ·added 0.12, ·tested 0.04

4. Common mistake: temperature 0
   softmax(logits / 0) has 440 NaN values out of 440
   so choose_next_token treats 0 as greedy: picks '·asked'

5. Same prompt 'Tuesday stand-up.', 30 new tokens, seed 2026
   greedy (temperature 0):
      'Tuesday stand-up. The invoice service. The invoice service. The invoice service. The invoice service. The invoice service. The invoice service. The invoice service. The invoice'
   temperature 1.0:
      'Tuesday stand-up. Meera wrote four unit tests for the order tests for the order service. Anita added a cache. Arjun added a cache. The payment service was slow,'
   temperature 0.5:
      'Tuesday stand-up. The payment service. The order service.\nTuesday stand-up. Anita added a cache. The login service. Priya added a cache. The billing'
   temperature 1.5:
      'Tuesday stand-up. Meera wrote four unit tests for the order tests for the order service. Anita added a cache. review the invoice service. Anita tested search service on Tuesday'
   temperature 0.8, top_k=3:
      'Tuesday stand-up. The invoice service. The billing service.\nTuesday stand-up. Priya will restart the invoice tests for the invoice service. Priya will restart the billing'
   temperature 0.8, top_p=0.9:
      'Tuesday stand-up. The payment service. The order service.\nTuesday stand-up. Anita added a cache. Arjun added a cache. The payment service was slow,'

```

## Run 3: tests

```
pytest
8 passed in 3.69s
```
