# Ep 10: expected output

Real output from the scripts, copied from `outputs/`. The run times will differ on your computer; with the same seeds and the same packages, the numbers on a CPU should match.

All runs: a 4-core Linux CPU, Python 3.13, torch 2.16.0, numpy 2.5.5, 18 Dec 2026, in a fresh folder (so `lora_from_scratch.py` first prepared the sample data and trained the Ep 9 sample model). The whole run took 5 minutes 50 seconds.

## Run 1: `python lora_from_scratch.py`

```
Ep 10: LoRA and QLoRA by hand on MiniGPT

1. How many parameters does LoRA train? MiniGPT-S (the TinyStories model), rank 16, alpha 32,
   on every Linear layer in each of the 6 blocks: query, key, value, attention.mix, feed_forward.net.0, feed_forward.net.2
   one 512 x 512 layer has 262,144 weights. LoRA with rank 16 trains 16 x (512 + 512) = 16,384 (6.25%)
   layer                                       weights  LoRA r=16    share
   attention mixing layer                      262,144     16,384     6.2%
   feed-forward up                           1,048,576     40,960     3.9%
   feed-forward down                         1,048,576     40,960     3.9%
   one head's query, key or value layer         32,768      9,216    28.1%

     rank    trainable   share of all
        1      119,808          0.57%
        2      239,616          1.13%
        4      479,232          2.27%
        8      958,464          4.54%
       16    1,916,928          9.07%
       64    7,667,712         36.28%
   full fine-tuning trains all 21,134,336 parameters (100%)

2. The base model: the sample story model from Ep 9
   the sample data is not prepared yet, so we run prepare_data.py for it first
   best.pt not found, so we train it first (the Ep 9 run, about a quarter of a minute)
   checkpoints/sample/best.pt: 136,576 parameters, trained for 600 steps on stories, validation loss 0.2964
   instruction data: 400 training and 60 validation examples, 16,711 + 2,543 tokens, 32 to 53 tokens each
   one example:  'User: Ben went to the garden. Where did Ben go?\nAssistant: Ben went to the garden.'
   7 of its tokens never appear in the stories, so their embedding rows were never trained: ['\n', ':', '?', 'in', 'ha', 'id', ' ha']

3. Before fine-tuning: the base model only continues text
   base model: chat validation loss 9.1432   story validation loss 0.2997   right answers 0/60
   three questions; the names Nina and Omar, a green hat and the zoo are not in the training data:
      User: Nina has a green hat. What does Nina have?
      Assistant:' From that day, Ben and Bolt were best friends.'   [stopped by itself]
      User: Omar went to the zoo with Pixel. Who went with Omar?
      Assistant:' From that day, Tom and Bolt were best friends.'   [stopped by itself]
      User: Kiwi found a shiny key in the kitchen. Where was it?
      Assistant:' From that day, Tom and Bolt were best friends.'   [stopped by itself]

4. LoRA: rank 16, alpha 32, on every Linear layer, 1500 steps of 16 x 64 tokens
   wrapped 30 layers, for example blocks.0.attention.heads.0.query and blocks.1.feed_forward.net.2
   at step 0, B = 0, so the LoRA model gives the same scores as the base model: largest difference 0.0e+00
   4a. LoRA only: 55,296 of 191,872 parameters trainable, learning rate 0.005
      step  375   loss 1.0398
      step  750   loss 1.0596
      step 1125   loss 0.9362
      step 1500   loss 0.9307
   LoRA only (31 s): chat validation loss 0.8522   story validation loss 5.6714   right answers 26/60
   the chat loss stays high: LoRA changes what the layers DO with a token's vector, but the
   vectors of the never-seen tokens are still random, and the output layer shares them, so the
   model still cannot predict ':', '?' or the new line.
   4b. LoRA + the 7 new token rows (448 numbers): 55,744 trainable, learning rate 0.005
      step  375   loss 0.4032
      step  750   loss 0.3783
      step 1125   loss 0.3393
      step 1500   loss 0.2974
   LoRA + new token rows (35 s): chat validation loss 0.2797   story validation loss 5.4736   right answers 35/60
   base weights changed: 0; the other 505 embedding rows unchanged: True
      User: Nina has a green hat. What does Nina have?
      Assistant:' Leo has a shiny key.'   [stopped by itself]
      User: Omar went to the zoo with Pixel. Who went with Omar?
      Assistant:' Pixel went with Tom.'   [stopped by itself]
      User: Kiwi found a shiny key in the kitchen. Where was it?
      Assistant:' It was in the kitchen.'   [stopped by itself]

5. Full fine-tuning: the same data and steps, all 136,576 parameters trainable, learning rate 0.002
      step  375   loss 0.3418
      step  750   loss 0.3277
      step 1125   loss 0.2851
      step 1500   loss 0.2617
   fully fine-tuned model (25 s): chat validation loss 0.2677   story validation loss 9.6849   right answers 37/60
      User: Nina has a green hat. What does Nina have?
      Assistant:' Leo has a paper boat.'   [stopped by itself]
      User: Omar went to the zoo with Pixel. Who went with Omar?
      Assistant:' Hop went with Tom.'   [stopped by itself]
      User: Kiwi found a shiny key in the kitchen. Where was it?
      Assistant:' It was in the kitchen.'   [stopped by itself]
   what you save and share: the LoRA adapter is 236.3 KB; the fully fine-tuned model is 551.0 KB (2.3 times bigger)
   saved the adapter as checkpoints/sample/lora_adapter.pt

6. Merge: fold scale x B @ A into W
   merged model: 136,576 parameters, 0 LoRA layers left; largest difference from the LoRA model 9.8e-06

7. QLoRA: the same LoRA, on a base whose Linear layers are stored in 4 bits (nf4-style)
   the 30 frozen weight matrices: 384.0 KB in fp32 -> 54.0 KB in 4 bits with their scales (7.1 times smaller)
   4-bit base, before training: chat validation loss 9.0333   story validation loss 0.2999   right answers 0/60
   training 55,744 parameters (the same LoRA + new token rows), learning rate 0.005
      step  375   loss 0.3995
      step  750   loss 0.3750
      step 1125   loss 0.3235
      step 1500   loss 0.2909
   QLoRA model (40 s): chat validation loss 0.2798   story validation loss 5.5088   right answers 35/60
      User: Nina has a green hat. What does Nina have?
      Assistant:' Tom has a shiny key.'   [stopped by itself]
      User: Omar went to the zoo with Pixel. Who went with Omar?
      Assistant:' Pixel went with Tom.'   [stopped by itself]
      User: Kiwi found a shiny key in the kitchen. Where was it?
      Assistant:' It was in the kitchen.'   [stopped by itself]

8. Is one run enough? The same three recipes again, from 2 other random starts
   (the seed sets the random A matrices and the order of the training batches)
   seed 11  LoRA + new token rows    chat loss 0.2811   right answers 35/60
   seed 11  full fine-tuning         chat loss 0.2725   right answers 34/60
   seed 11  QLoRA (4-bit base)       chat loss 0.2784   right answers 36/60
   seed 12  LoRA + new token rows    chat loss 0.2775   right answers 35/60
   seed 12  full fine-tuning         chat loss 0.2657   right answers 37/60
   seed 12  QLoRA (4-bit base)       chat loss 0.2752   right answers 35/60

Summary (the same 60 validation questions for every model; right answers for seeds 10, 11, 12)
   model                     trainable  chat loss  story loss   right answers  average
   base (no fine-tuning)             0     9.1432      0.2997   0                  0.0
   LoRA only                    55,296     0.8522      5.6714   26                26.0
   LoRA + new token rows        55,744     0.2794      5.4736   35, 35, 35        35.0
   full fine-tuning            136,576     0.2686      9.6849   37, 34, 37        36.0
   QLoRA (4-bit base)           55,744     0.2778      5.5088   35, 36, 35        35.3
   chat loss is the average over the runs; story loss is from the first run (seed 10)
```

## Run 2: `python memory_calc.py`

Section 2 measures the trained sample model because Run 1 made it. Before that, it measures one MiniGPT-S layer at its starting values instead, and says so.

```
Ep 10: memory maths, from number formats to a 4B model
GB = 1,000,000,000 bytes. Activations are not included (see Ep 13).

1. Number formats: what one weight costs, and what 0.1234567 becomes
   format                                bytes/weight   0.1234567 ->
   fp32                                        4.0000      0.1234567
   bf16                                        2.0000      0.1235352
   fp16                                        2.0000      0.1234741
   int8 (+ one fp32 scale per 64)              1.0625      0.1240157
   int4 (+ one fp32 scale per 64)              0.5625      0.1071429
   nf4-style (+ one fp32 scale per 64)         0.5625      0.1355523
   (for int8, int4 and nf4-style the 0.1234567 sits in a block whose largest weight is 0.25)
   int8 has 255 levels, int4 15, nf4-style 16.
   nf4-style levels: -1.00 -0.71 -0.54 -0.42 -0.31 -0.22 -0.13 -0.04 +0.04 +0.13 +0.22 +0.31 +0.42 +0.54 +0.71 +1.00

2. Measured error on the trained sample model (30 weight matrices, 98,304 weights)
   average error as a share of the average weight size:
   bf16          0.14%
   int8          0.62%
   int4         11.28%
   nf4-style     8.99%

3. Qwen3-4B, counted from its config.json
   query                    10,485,760  per layer
   key                       2,621,440  per layer
   value                     2,621,440  per layer
   attention output         10,485,760  per layer
   MLP gate                 24,903,680  per layer
   MLP up                   24,903,680  per layer
   MLP down                 24,903,680  per layer
   one layer (Linear)      100,925,440  x 36 layers = 3,633,315,840
   embedding table         388,956,160  (151,936 tokens x 2560, shared with the output layer)
   all the norms               196,096
   total                 4,022,468,096  (about 4.02 billion)

4. Memory just to hold the weights, if every weight is stored in that format
   fp32                                 16.09 GB
   bf16                                  8.04 GB
   fp16                                  8.04 GB
   int8 (+ one fp32 scale per 64)        4.27 GB
   4-bit (+ one fp32 scale per 64)       2.26 GB
   4-bit, scales also compressed         2.08 GB

5. Memory to train it (LoRA rank 16 on all 7 Linear layers of all 36 blocks)
   LoRA trains 33,030,144 parameters, 0.82% of the model; the saved adapter in bf16 is 66 MB
   full fine-tuning (bf16 + AdamW)    64.36 GB  (model weights 8.04 + gradients, fp32 copy, Adam 56.31)
   LoRA (frozen bf16 base)             8.57 GB  (model weights 8.04 + gradients, fp32 copy, Adam 0.53)
   QLoRA (frozen 4-bit base)           3.18 GB  (model weights 2.65 + gradients, fp32 copy, Adam 0.53)
   a free Colab T4 GPU has 16 GB. Full fine-tuning does not fit; LoRA and QLoRA leave room
   for activations, QLoRA the most.

6. Our MiniGPT-S for comparison: 21,134,336 parameters
   fp32 weights 84.5 MB; full fine-tuning with AdamW about 338 MB
   Qwen3-4B is 190 times bigger.
```

## Run 3: `python quantize.py`

```
int4 levels:       [-1.0, -0.857, -0.714, -0.571, -0.429, -0.286, -0.143, 0.0, 0.143, 0.286, 0.429, 0.571, 0.714, 0.857, 1.0]
nf4-style levels:  [-1.0, -0.708, -0.542, -0.417, -0.311, -0.216, -0.127, -0.042, 0.042, 0.127, 0.216, 0.311, 0.417, 0.542, 0.708, 1.0]
(run memory_calc.py for the full report)
```

## Run 4: `pytest`

```
..........                                                               [100%]
10 passed
```
