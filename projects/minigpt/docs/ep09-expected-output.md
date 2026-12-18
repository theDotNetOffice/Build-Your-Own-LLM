# Ep 9: expected output

Real output from the scripts, copied from `outputs/`. Your speeds (ms/step, tokens/s) will differ; with the same seed and the same packages, the losses and stories on a CPU should match.

Run 1 to Run 4: the sample preset on a 4-core Linux CPU, Python 3.13, torch 2.16.0, numpy 2.5.5, 18 Dec 2026. Run 5 is the TinyStories run on Google Colab.

## Run 1: `python train.py --preset sample`

```
Ep 9: training MiniGPT (preset: sample)

   model: 136,576 parameters   device: cpu   precision: fp32
   data: 71,494 training tokens, 7,177 validation tokens
   each step: 16 x 64 = 1,024 tokens; 600 steps = 614,400 tokens (8.59 passes over the training data)
   learning rate: warmup 40 steps to 0.003, cosine down to 0.0003; weight decay 0.1; clip at 1.0

   step     loss         lr  grad norm  ms/step   tokens/s
     50   4.7853   3.00e-03      1.308     17.5     58,513
        (at this speed all 600 steps take about 11 seconds, not counting evaluations)
    100   1.7573   2.93e-03      0.829     16.1     63,619
   eval at step 100: train loss 0.9739   val loss 0.9339   perplexity 2.54   (best so far, saved best.pt)
    150   0.8089   2.76e-03      0.660     16.5     61,935
    200   0.5114   2.50e-03      0.613     17.6     58,302
   eval at step 200: train loss 0.4393   val loss 0.3944   perplexity 1.48   (best so far, saved best.pt)
    250   0.4495   2.17e-03      0.500     15.2     67,223
    300   0.4192   1.81e-03      0.401     16.2     63,328
   eval at step 300: train loss 0.3842   val loss 0.3361   perplexity 1.40   (best so far, saved best.pt)
    350   0.3872   1.43e-03      0.390     17.0     60,303
    400   0.3730   1.07e-03      0.430     16.1     63,644
   eval at step 400: train loss 0.3586   val loss 0.3159   perplexity 1.37   (best so far, saved best.pt)
    450   0.3495   7.56e-04      0.344     15.5     65,935
    500   0.3617   5.11e-04      0.412     16.1     63,671
   eval at step 500: train loss 0.3439   val loss 0.3032   perplexity 1.35   (best so far, saved best.pt)
    550   0.3454   3.55e-04      0.378     16.4     62,445
    600   0.3318   3.00e-04      0.383     17.0     60,390
   eval at step 600: train loss 0.3359   val loss 0.2964   perplexity 1.34   (best so far, saved best.pt)

Training time this run: 0.2 minutes (600 steps)
   first eval (step 100): train 0.9739, val 0.9339
   last eval  (step 600): train 0.3359, val 0.2964, gap -0.0396
   best val loss 0.2964 at step 600 (perplexity 1.34)  -> sample/best.pt

Saved outputs/train_sample.txt, outputs/train_history_sample.csv and outputs/loss_curves_sample.png
```

The loss curves (`outputs/loss_curves_sample.png`): both losses fall fast in the first 200 steps and then flatten while the learning rate follows the cosine down. The validation loss sits slightly below the training loss here because the sample stories are built from the same few patterns, so new stories are no harder than the training ones. Real data does not behave like this; Run 5 shows real curves.

**Resume check:** `python train.py --preset sample --stop-after 300`, then `python train.py --preset sample --resume`, ends with exactly the same numbers as the unbroken run above (step 600: train loss 0.3359, val loss 0.2964). The test `test_resume_gives_the_same_model_as_one_unbroken_run` checks that every weight is identical.

## Run 2: `python generate.py --preset sample`

```
Ep 9: generating with MiniGPT (preset: sample)
   checkpoint: best.pt, saved at step 600, validation loss 0.2964   device: cpu

Sampling experiments: prompt 'Once upon a time, a little robot', seed 7 for every run, at most 80 new tokens

--- greedy (temperature 0) ---
Once upon a time, a little robot named Bolt. Tom felt happy and wanted to play with the red kite. But then the red kite fell into the pond. Tom was scared. "Don't worry," said Bolt. "We can fix this together." So they used a long stick to bring it back.

Tom learned that friends help each other
   [80 new tokens; stopped at the token limit; repeated word triples: 0%]

--- temperature 0.5 ---
Once upon a time, a little robot named Bolt. Leo felt happy and wanted to play with the blue ball. But then the blue ball broke into two pieces. Ben was scared. "Don't worry," said Bolt. "We can fix this together." So Ravi's mom helped them fix it with tape.

Mia learned that friends help each ot
   [80 new tokens; stopped at the token limit; repeated word triples: 0%]

--- temperature 1.0 ---
Once upon a time, a little robot named Bolt. Leo felt happy and wanted to play with the blue ball. But then the blue ball broke into two pieces. Ben was scared. "Don't worry," said Bolt. "We can fix this together." So Ravi's mom helped them fix it with tape.

Mia learned that friends help each ot
   [80 new tokens; stopped at the token limit; repeated word triples: 0%]

--- temperature 1.5 ---
Once upon a time, a little robot named Ben. Leo Zara sunny day time, Ben went to the school yard with a frog named Bolt. Ben Ben felt happy and wanted to play with toy train. But then the paper boat fell into the pond. Mia was upset. "Don't worry," said Bolt. "We can fix this together." Sok fou
   [80 new tokens; stopped at the token limit; repeated word triples: 0%]

--- temperature 1.0, top-k 10 ---
Once upon a time, a little robot named Bolt. Leo felt happy and wanted to play with the blue ball. But then the blue ball broke into two pieces. Ben was scared. "Don't worry," said Bolt. "We can fix this together." So Ravi's mom helped them fix it with tape.

Mia learned that friends help each ot
   [80 new tokens; stopped at the token limit; repeated word triples: 0%]

--- temperature 1.0, top-p 0.9 ---
Once upon a time, a little robot named Bolt. Leo felt happy and wanted to play with the blue ball. But then the blue ball broke into two pieces. Ben was scared. "Don't worry," said Bolt. "We can fix this together." So Ravi's mom helped them fix it with tape.

Mia learned that friends help each ot
   [80 new tokens; stopped at the token limit; repeated word triples: 0%]

--- our default: temperature 0.8, top-k 40, top-p 0.95 ---
Once upon a time, a little robot named Bolt. Leo felt happy and wanted to play with the blue ball. But then the blue ball broke into two pieces. Ben was scared. "Don't worry," said Bolt. "We can fix this together." So Ravi's mom helped them fix it with tape.

Mia learned that friends help each ot
   [80 new tokens; stopped at the token limit; repeated word triples: 0%]

```

Most settings write the same story: the same seed draws the same random numbers, and this small model is so sure of each next token on its patterned stories that temperature 0.5 to 1.0, top-k 10 and top-p 0.9 all land on the same choice. Only temperature 1.5 flattens the probabilities enough to change the story, and it starts to break ("Leo Zara sunny day time").

## Run 3: `python evaluate.py --preset sample`

```
Ep 9: evaluating MiniGPT (preset: sample)
   checkpoint: best.pt, saved at step 600   device: cpu

1. Loss and perplexity on the whole validation set
   MiniGPT:         loss 0.2997   perplexity     1.35   (7,168 predictions, 0.0 s)
   unigram model:   loss 4.8291   perplexity   125.10   (knows only how often each token appears)
   even guess:      loss 6.2383   perplexity      512   (every token equally likely)
   perplexity 1.35 means: at each step the model is about as unsure as if it had to pick evenly between 1.3 tokens.
   (each window starts with no context, so its first tokens are hard; the number is a little worse than the model's best)

2. Sample review: five fixed prompts

--- story 1 ---
Once upon a time, a little robot named Bolt. Ravi felt happy and wanted to play with the old map. But then the old map was lost. Tom was upset. "Don't worry," said Bolt. "We can fix this together." So they looked under every bench until they found it. Ravi smiled - the old map was safe again.


   [58 words; stopped at the token limit; repeated word triples: 4%]

--- story 2 ---
Mia found a small key under her bed.
   [8 words; ended by itself; repeated word triples: 0%]

--- story 3 ---
The dog and the cat wanted the same ball. But then the blue ball was lost. Anu was sad. "Don't worry," said Pixel. "We can fix this together." So they looked under every bench until they found it. Isha smiled - the blue ball was safe again. Ravi learned that it is god to ask for help.
   [57 words; stopped at the token limit; repeated word triples: 4%]

--- story 4 ---
It was raining, so Ben stayed inside and prop it. Ben learned that it is god to ask for help.
   [20 words; ended by itself; repeated word triples: 0%]

--- story 5 ---
Lily was sad because. Ben was scared. "Don't worry," said Hop. "We can fix this together." So they used a long stick to bring it back. Anu learned that it is good to ask for help.
   [36 words; ended by itself; repeated word triples: 0%]

   ended by itself: 3 of 5   average length: 36 words   average repeated triples: 1%
```

Read the stories, not just the numbers: perplexity 1.35 looks excellent, yet story 2 ends straight after the prompt, story 4 does not make sense, and "it is god to ask for help" is a spelling slip the model made itself (the sample stories always say "good").

## Run 4: `python common_bugs.py`

```
Ep 9: six common training bugs (sample preset, 150 steps per run, CPU)

The correct run: training loss 0.513   validation loss 0.445

Bug 1: targets not moved one token on (y = x)
   training loss 0.012  <- far too good: the model only copies the token it can already see
   real validation loss 10.988  (the correct run: 0.445)
   fix: y is x moved one position to the right. A training loss near zero is a warning, not a win.

Bug 2: forgetting optimizer.zero_grad()
   training loss 0.927   validation loss 0.850   (correct run: 0.445)
   PyTorch ADDS new gradients to the old ones, so every update also repeats all the earlier ones.
   fix: clear the gradients once per step, after optimizer.step().

Bug 3: learning rate 100 times too high, with no warmup and no clipping
   training loss after 150 steps: 4.920   (correct run: 0.513; an even guess is ln(512) = 6.238)
   one huge step throws the weights far away, and the run never recovers.
   fix: a sensible learning rate, warmup at the start, and gradient clipping.

Bug 4: measuring the loss in training mode (dropout still on)
   the same batch twice in train mode: 0.4916 and 0.4819   <- the number changes
   the same batch twice in eval mode:  0.4134 and 0.4134   <- the same number
   fix: model.eval() and torch.no_grad() to measure, model.train() before training again.

Bug 5: generating past the context length
   the prompt is 121 tokens; the model's context is 64
   sending all of it: ValueError: at most 64 tokens fit in the context
   generate() feeds only the last 64 tokens each step: 5 new tokens, no error
   fix: crop the input to the last context_length tokens before every forward pass.

Bug 6: decoding with a different tokenizer
   the right tokenizer:  'Once upon a time, there was a kid named Tom. Mia had a blue ball. One bright day, Ben went to'
   another tokenizer with the same size (512 tokens): 'utxt a want, S k aofteapendofte.ned|> ail kite. there s felght day, So kidnd'
   no error at all, because the IDs still fit; the text is simply wrong.
   fix: keep the tokenizer with the model. train.py saves a fingerprint of tokenizer.json in
   every checkpoint, and generate.py and evaluate.py refuse a tokenizer that does not match.
```

## Run 5: MiniGPT-S on TinyStories (Google Colab, `notebooks/ep09_train_minigpt.ipynb`)

[WAITING FOR COLAB LOG: GPU name, precision, speed, the eval lines, best validation loss and training time from train.py; the loss curves; the sampling experiments from generate.py; the perplexity numbers and five stories from evaluate.py]
