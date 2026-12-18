# Ep 7: expected output

Real run on 18 Dec 2026 (Python 3.13, torch 2.16.0, Linux, CPU only). All three scripts use fixed seeds, so a second run on the same computer prints exactly the same output. On another computer or operating system the last decimal of a loss or weight can differ, because CPUs can add up floating-point numbers in a different order.

## Run 1: the architecture with real numbers

Command:

```
python transformer_demo.py
```

Output (exit code 0, about 4 seconds on a laptop CPU):

```
Ep 7: the Transformer and GPT architecture, worked through with real numbers

1. Multi-head attention: 4 heads of size 8 instead of 1 head of size 32
   sentence: 'Monday stand-up. Priya fixed the login service' -> 10 tokens: ['Monday', '·stand', '-', 'up', '.', '·Priya', '·fixed', '·the', '·login', '·service']
   input x: (1, 10, 32)  (batch, tokens, embed_dim)
   head 1: (1, 10, 8)
   head 2: (1, 10, 8)
   head 3: (1, 10, 8)
   head 4: (1, 10, 8)
   joined side by side: (1, 10, 32); after the mixing layer: (1, 10, 32)
   head 1, row '·service': looks most at '-' (0.17)
   head 2, row '·service': looks most at '·Priya' (0.16)
   head 3, row '·service': looks most at '·service' (0.12)
   head 4, row '·service': looks most at 'up' (0.15)
   (untrained: the heads look at different places only by chance; training gives each a job)
   parameters: 1 head of size 32 = 3,072; 4 heads of size 8 = 3,072 + mixing layer 1,056 = 4,128

2. The feed-forward layer: 32 -> 128 -> 32 for every token
   (1, 10, 32) -> widen (1, 10, 128) -> back (1, 10, 32)
   GELU on [-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0]
        -> [-0.00, -0.16, -0.15, 0.00, 0.35, 0.84, 3.00]
   change only token 5 ('·Priya') -> which tokens' outputs change?
      feed-forward    : no no no no no yes no no no no   (tokens 0 to 9)
      causal attention: no no no no no yes yes yes yes yes   (tokens 0 to 9)
   feed-forward works on each token alone; attention passes the change to the tokens after it
   parameters: 32 x 128 + 128 + 128 x 32 + 32 = 8,352

3. Residual connections: a stack of 24 feed-forward layers, one backward pass
   without residuals  x = layer(x)    : gradient on layer 1 1.69e-21, on layer 24 1.71e-03
   with residuals     x = x + layer(x): gradient on layer 1 6.75e-01, on layer 24 6.97e-01
   without the shortcut, almost no learning signal reaches the first layers

4. LayerNorm on one token's vector (8 numbers to keep it short)
   before: [3.10, 7.72, 2.65, 2.89, -1.05, 0.18, 2.52, 0.11]  mean 2.26, spread 2.53
   after:  [0.33, 2.16, 0.15, 0.25, -1.31, -0.83, 0.10, -0.85]  mean -0.00, spread 1.00
   nn.LayerNorm gives the same numbers: True
   it also learns a scale and a shift per number: 16 parameters for 8 numbers

5. One token's journey through MiniGPT (untrained), following '·service'
   config: GPTConfig(vocab_size=440, context_length=64, embed_dim=32, num_heads=4, num_layers=2, dropout=0.0)
   token IDs                              (1, 10)        '·service' = id 267
   token embedding                        (1, 10, 32)    '·service' starts [1.55, -0.30, 1.11]
   + position embedding                   (1, 10, 32)    '·service' starts [1.33, 0.26, -0.11]
   block 1: after attention + residual    (1, 10, 32)    '·service' starts [1.30, 0.17, -0.32]
   block 1: after feed-forward + residual (1, 10, 32)    '·service' starts [1.36, 0.21, -0.48]
   block 2: after attention + residual    (1, 10, 32)    '·service' starts [1.37, 0.16, -0.55]
   block 2: after feed-forward + residual (1, 10, 32)    '·service' starts [1.24, 0.09, -0.47]
   final LayerNorm                        (1, 10, 32)    '·service' starts [1.09, 0.18, -0.27]
   output layer: scores                   (1, 10, 440)   '·service' starts [0.18, 0.35, 0.41]
   same as calling model(ids): True
   untrained guesses after '·service': '·three' 0.0097, '·the' 0.0091, 'ill' 0.0089  (1 / 440 = 0.0023)

6. Counting the parameters of this MiniGPT
   token embedding                 14,080
   position embedding               2,048
   block 1: attention               4,128
   block 1: feed-forward            8,352
   block 1: 2 LayerNorms              128
   block 2: attention               4,128
   block 2: feed-forward            8,352
   block 2: 2 LayerNorms              128
   final LayerNorm                     64
   output layer                    14,520
   total                           55,928
   by formula: 55,928  (matches: True)
   the same code with bigger settings (counted without using any memory):
   our MiniGPT today      vocab    440, context    64,  2 layers,  4 heads, width  32:       55,928 parameters
   6 layers, 384 wide     vocab  8,192, context   256,  6 layers,  6 heads, width 384:   17,038,592 parameters
   GPT-2 small settings   vocab 50,257, context  1024, 12 layers, 12 heads, width 768:  163,059,793 parameters
   of those, the output layer alone is 38,647,633; sharing it with the token embedding (weight tying, Ep 8) leaves 124,412,160

7. Where BERT fits: the same block, causal=True (GPT, decoder) or causal=False (BERT, encoder)
   decoder (GPT): head 1 weights, row = token that looks, column = token it looks at
                  ·Priya   ·fixed     ·the   ·login ·service
         ·Priya     1.00     0.00     0.00     0.00     0.00
         ·fixed     0.42     0.58     0.00     0.00     0.00
           ·the     0.47     0.33     0.20     0.00     0.00
         ·login     0.23     0.21     0.24     0.31     0.00
       ·service     0.17     0.19     0.27     0.13     0.24
   encoder (BERT): head 1 weights, row = token that looks, column = token it looks at
                  ·Priya   ·fixed     ·the   ·login ·service
         ·Priya     0.28     0.22     0.14     0.23     0.13
         ·fixed     0.21     0.28     0.18     0.20     0.13
           ·the     0.28     0.20     0.12     0.24     0.15
         ·login     0.18     0.17     0.19     0.25     0.21
       ·service     0.17     0.19     0.27     0.13     0.24
```

## Run 2: MiniGPT trained on the team log

Command:

```
python train_gpt.py
```

Output (exit code 0, about 2 minutes on a laptop CPU):

```
Ep 7: MiniGPT trained on our team log, next to Ep 6's one-head model

1. Ep 6's one-head model next to MiniGPT (2 blocks, 4 heads each)
   training tokens 8,446; validation: 20 days; 2000 steps each
   Ep 6 one head: 33,720 parameters, learning rate 0.003
      step    0: validation loss 6.465
      step  250: validation loss 1.008
      step  500: validation loss 0.831
      step  750: validation loss 0.800
      step 1000: validation loss 0.790
      step 1250: validation loss 0.792
      step 1500: validation loss 0.793
      step 1750: validation loss 0.796
      step 2000: validation loss 0.794
      training loss at the end 0.717
   MiniGPT: 55,928 parameters, learning rate 0.001, dropout 0.1
      step    0: validation loss 6.234  (best so far)
      step  250: validation loss 1.100  (best so far)
      step  500: validation loss 0.831  (best so far)
      step  750: validation loss 0.800  (best so far)
      step 1000: validation loss 0.800
      step 1250: validation loss 0.794  (best so far)
      step 1500: validation loss 0.792  (best so far)
      step 1750: validation loss 0.777  (best so far)
      step 2000: validation loss 0.783
      kept the weights from step 1750 (validation loss 0.777)
      training loss at the end 0.736

2. A common mistake: the same MiniGPT with no dropout and Ep 6's learning rate 0.003
      step    0: validation loss 6.234
      step  250: validation loss 0.814
      step  500: validation loss 0.803
      step  750: validation loss 0.799
      step 1000: validation loss 0.852
      step 1250: validation loss 0.892
      step 1500: validation loss 0.950
      step 1750: validation loss 1.052
      step 2000: validation loss 1.163
      training loss at the end 0.467, validation loss at the end 1.163
   the training loss keeps falling while the validation loss climbs: it is memorising the 180 days

3. The day after 'on', on the 20 validation days (Ep 6's question)
   Ep 6 one head: right 16 of 16
         MiniGPT: right 15 of 16

4. What MiniGPT's 8 heads look at from '·on' (position 17) on a validation day
   'Monday stand-up. Arjun reviewed the payment service. Anita will fix the search service on Tuesday. The search tests passed. The order tests failed. Karthik will review the search service on Tuesday. Anita asked Meera to review the login pull request.'
   block 1 head 1: '·Anita' (pos 11) 0.16, 'Monday' (pos 0) 0.12
   block 1 head 2: 'Monday' (pos 0) 0.13, '·payment' (pos 8) 0.11
   block 1 head 3: 'Monday' (pos 0) 0.14, '·will' (pos 12) 0.09
   block 1 head 4: '·search' (pos 15) 0.28, '·the' (pos 7) 0.16
   block 2 head 1: 'Monday' (pos 0) 0.92, '·payment' (pos 8) 0.02
   block 2 head 2: 'up' (pos 3) 0.56, '·service' (pos 9) 0.11
   block 2 head 3: '·Anita' (pos 11) 0.11, '·the' (pos 14) 0.10
   block 2 head 4: '·fix' (pos 13) 0.41, 'up' (pos 3) 0.16
   saved outputs/minigpt_heads.png
   saved outputs/minigpt.pt

5. Generate with MiniGPT
   'Monday stand-up. Priya will test the order service on' -> '·Tuesday' p = 0.47
   'Tuesday stand-up. Priya will test the order service on' -> '·Wednesday' p = 0.64
   'Wednesday stand-up. Priya will test the order service on' -> '·Thursday' p = 0.66
   'Thursday stand-up. Priya will test the order service on' -> '·Thursday' p = 0.47
   'Friday stand-up. Priya will test the order service on' -> '·Monday' p = 0.34
   a new day (seed 2026): 'Thursday stand-up. The payment service was slow, so Ravi added a cache. Anita wrote two unit tests for the payment service. The login service was slow, so Ravi added a cache. The invoice service was slow, so Anita added a cache. Karthik wrote two unit'
   a new day (seed 2027): 'Thursday stand-up. Karthik deployed the billing service. The search build passed. The payment build passed. The invoice service was slow, so Karthik added a cache. The search build failed. The payment service was slow, so Meera added a cache.\nThursday stand-up'
```

## Run 3: BERT vs GPT

Command:

```
python bert_vs_gpt.py
```

Output (exit code 0, about 1.5 minutes on a laptop CPU):

```
Ep 7: BERT vs GPT, the same block with and without the causal mask

1. Masked language modelling: hide about 15% of the tokens, ask the model to fill them in
   original: Monday ·stand - up . ·Arjun ·reviewed ·the ·payment ·service . ·Anita ·will ·fix ·the ·search
   input:    Monday ·stand - [MASK] [MASK] ·Arjun ·reviewed [MASK] ·payment [MASK] . ·Anita ·will ·fix ·the ·search
   the loss is counted only on the 4 hidden tokens

2. The same model and the same training (2000 steps), trained twice
   decoder, causal=True   55,960 parameters, fill-in loss at the end 0.962
   encoder, causal=False  55,960 parameters, fill-in loss at the end 0.665

3. Hide the word right after a name (59 places in the 20 validation days)
   decoder, causal=True   right 15 of 59 (25%)
   encoder, causal=False  right 46 of 59 (78%)
   example: ·Anita [MASK] ·fix ·the ·search ·service ·on ·Tuesday .   (the answer is '·will')
      decoder, causal=True   guesses '·asked' p = 0.33
      encoder, causal=False  guesses '·will' p = 1.00
   the decoder sees only the words up to 'Anita'; the encoder also reads 'fix ... Tuesday', which only fits 'Anita will'

4. Next-token prediction is a different job: GPT is trained for it, BERT is not
   an encoder needs the words on BOTH sides of a gap; when we write, the right side does not exist yet
   so: BERT-style encoders for understanding (search, classification, finding names);
       GPT-style decoders for writing (chat, code, our MiniGPT)
```

## Run 4: the tests

```
pytest
```

```
..........                                                               [100%]
10 passed
```
