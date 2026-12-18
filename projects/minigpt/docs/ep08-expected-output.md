# Ep 8: expected output

Real runs on 18 Dec 2026 (Python 3.13, torch 2.16.0, numpy 2.5.5, Linux, CPU only). All scripts use fixed seeds, so a second run on the same computer prints the same output, apart from the times. On another computer the last decimal of a loss or weight can differ.

## Run 1: prepare the sample data

Command:

```
python prepare_data.py --preset sample
```

Output (exit code 0, under a second):

```
Ep 8: prepare the MiniGPT data (preset: sample)

1. Get the data
   source: made-up stories written for this course (MIT, like the code), in data/sample
   stories-train.txt: 253.8 KB
   stories-valid.txt: 27.0 KB

2. Clean and 3. remove duplicates
   train: read 642 stories
      dropped, empty                               2
      dropped, too short (< 20 words)              3
      dropped, odd characters                      3
      dropped, duplicate                          34
      kept                                       600
      kept stories changed by cleaning (quotes, dashes, spaces): 396
      words in the kept stories: 46,532
   validation: read 66 stories
      dropped, empty                               0
      dropped, too short (< 20 words)              0
      dropped, odd characters                      0
      dropped, duplicate                           2
      dropped, also in training                    4
      kept                                        60
      kept stories changed by cleaning (quotes, dashes, spaces): 43
      words in the kept stories: 4,735
   example, before: ... the toy train. Zara was sad. “Don’t worry,” said Bolt. “We can fix th...
            after:  ... the toy train. Zara was sad. "Don't worry," said Bolt. "We can fix th...
   time: 0.0 s

4. Train our BPE tokenizer (Ep 4) on the first 600 training stories
   vocabulary: 512 = 256 bytes + 253 merges + 3 special tokens ['<|pad|>', '<|start|>', '<|end|>']
   time: 0.1 s
   first 5 merges:
      merge   1: '·' + 't' -> '·t' (id 256, seen 8496 times)
      merge   2: '·' + 'w' -> '·w' (id 257, seen 4929 times)
      merge   3: '·t' + 'h' -> '·th' (id 258, seen 4877 times)
      merge   4: '·' + 'a' -> '·a' (id 259, seen 4371 times)
      merge   5: '·th' + 'e' -> '·the' (id 260, seen 3987 times)
   last 3 merges:
      merge 251: 'e' + 'ci' -> 'eci' (id 506, seen 126 times)
      merge 252: 'l' + 'im' -> 'lim' (id 507, seen 126 times)
      merge 253: 'p' + 'eci' -> 'peci' (id 508, seen 126 times)
   'Once upon a time, a little robot wanted to fly.' -> 14 tokens: ['Once', '·upon', '·a', '·time', ',', '·a', '·little', '·robot', '·wanted', '·to', '·f', 'l', 'y', '.']

5. Encode every story and save the token IDs
   train: 600 stories -> 71,494 tokens (119 per story, 3.18 characters per token), train.bin 143.0 KB
   val  : 60 stories -> 7,177 tokens (120 per story, 3.23 characters per token), val.bin 14.4 KB
   each token ID is stored in 2 bytes (uint16); largest ID 511 < vocabulary 512: True
   distinct chunks encoded once and then looked up: 263
   time: 0.0 s
   check: first story decoded from train.bin equals the cleaned text: True; it ends with <|end|>: True

Summary
   train: 71,494 tokens   validation: 7,177 tokens
   saved in data/processed/sample: meta.json, tokenizer.json, train.bin, train_clean.txt, val.bin, val_clean.txt
   total time: 0.1 s
```

## Run 2: one batch from the sample data

Command:

```
python data.py --preset sample
```

Output (exit code 0, about 2 seconds):

```
Ep 8: the data pipeline (preset: sample)

1. The token files
   train.bin: 71,494 tokens   val.bin: 7,177 tokens   (uint16, 2 bytes each)
   vocabulary: 512 tokens; <|end|> = 511 marks the end of each story

2. One batch: batch_size = 16, context_length = 64
   x: (16, 64) torch.int64   y: (16, 64) torch.int64
   y is x moved one token to the right: True
   row 0, the first 8 positions: input token -> the token the model must predict
                 y -> ·day
              ·day -> ,
                 , -> ·Tom
              ·Tom -> ·went
             ·went -> ·to
               ·to -> ·the
              ·the -> ·l
                ·l -> i
   one window has 64 positions, so one batch is 16 x 64 = 1,024 next-token predictions

3. Row 0 as text
   y day, Tom went to the library with a frog named Hop. Tom felt excited and wanted to play with the blue ball. But then a big dog ran away with the blue ball. Tom was upset. So they ran after the
   (a window can start in the middle of a story and run into the next one; <|end|> sits between)

4. Checks
   same seed gives the same first batch: True
   every ID is smaller than the vocabulary: True
   batches to see about every training token once: 69
   validation batches the same way: 7
```

## Run 3: the forward-pass test on the sample model

Command:

```
python model.py --preset sample
```

Output (exit code 0, about 2 seconds):

```
Ep 8: MiniGPT forward-pass test (preset: sample)

1. The model
   GPTConfig(vocab_size=512, context_length=64, embed_dim=64, num_heads=4, num_layers=2, dropout=0.1, tie_weights=True)
   token embedding                                       32,768
   position embedding                                     4,096
   2 blocks x 49,792                                     99,584
   final LayerNorm                                          128
   output layer (tied: shares the token embedding)            0
   total                                                136,576
   = 0.14 million parameters

2. Weight tying
   output layer and token embedding are the same tensor: True
   without tying the model would have 169,344 parameters; tying saves 32,768 (19.3%)

3. Our init (measured standard deviation of the weights)
   token embedding:                  0.0200   (asked for 0.02)
   block 1 query layer, head 1:      0.0197
   block 1 mixing layer (residual):  0.0101   (asked for 0.02 / sqrt(2 x 2) = 0.0100)

4. One real batch through the untrained model
   ids (16, 64) -> scores (16, 64, 512)  (batch, positions, vocabulary)
   loss: 6.251   a model that spreads its guess evenly over 512 tokens: ln(512) = 6.238
   largest probability for the last position: 0.00403   (1 / 512 = 0.00195)
   one forward pass took 0.03 s on the CPU (1,024 tokens)

5. Checks
   fast attention equals our Ep 6 attention: True   (largest difference 3.0e-07)
   changing the LAST token leaves every earlier position's scores the same: True
   after loss.backward(), every parameter has a gradient: True

6. What the untrained model writes
   'Once upon a time�� theyittle,"\x07\rc windy�haIsha� smiledZarake p wanted�ds'
   random tokens: the architecture works, it just has not learned anything yet. That is Ep 9.
```

The generated text is random bytes and pieces of words, because nothing is trained yet. Some of those bytes are not printable on their own, which is why the text is shown in quotes with escapes such as `\x07`.

## Run 4: MiniGPT-S (the TinyStories preset) before the data is prepared

Sections 1 to 3 need no data, so they are the same on every computer.

Command:

```
python model.py
```

Output (exit code 0, about 3 seconds):

```
Ep 8: MiniGPT forward-pass test (preset: tinystories)

1. The model
   GPTConfig(vocab_size=4096, context_length=256, embed_dim=512, num_heads=8, num_layers=6, dropout=0.0, tie_weights=True)
   token embedding                                    2,097,152
   position embedding                                   131,072
   6 blocks x 3,150,848                              18,905,088
   final LayerNorm                                        1,024
   output layer (tied: shares the token embedding)            0
   total                                             21,134,336
   = 21.13 million parameters

2. Weight tying
   output layer and token embedding are the same tensor: True
   without tying the model would have 23,231,488 parameters; tying saves 2,097,152 (9.0%)

3. Our init (measured standard deviation of the weights)
   token embedding:                  0.0200   (asked for 0.02)
   block 1 query layer, head 1:      0.0200
   block 1 mixing layer (residual):  0.0058   (asked for 0.02 / sqrt(2 x 6) = 0.0058)

4. One real batch through the untrained model
   no prepared data yet. Run first:  python prepare_data.py --preset tinystories
```

## Run 5: the full TinyStories pipeline

A real run of `notebooks/ep08_prepare_tinystories.ipynb` on Google Colab, 18 Dec 2026, CPU runtime (Colab's own PyTorch 2.14.1). These are the three reports from `ep08_outputs.zip` (steps 3 to 5 of the notebook), unchanged.

Command:

```
python prepare_data.py --preset tinystories
```

Output (outputs/prepare_data_tinystories.txt, about 16 minutes):

```
Ep 8: prepare the MiniGPT data (preset: tinystories)

1. Get the data
   downloading TinyStoriesV2-GPT4-train.txt from the Hugging Face dataset roneneldan/TinyStories ...
   downloading TinyStoriesV2-GPT4-valid.txt from the Hugging Face dataset roneneldan/TinyStories ...
   licence: CDLA-Sharing-1.0. The stories were generated by GPT-4 (version 2 of TinyStories).
   TinyStoriesV2-GPT4-train.txt: 2,227.8 MB
   TinyStoriesV2-GPT4-valid.txt: 22.5 MB

2. Clean and 3. remove duplicates
   train: read 2,717,700 stories
      dropped, empty                             205
      dropped, too short (< 20 words)             32
      dropped, odd characters                    267
      dropped, duplicate                           0
      kept                                 2,717,196
      kept stories changed by cleaning (quotes, dashes, spaces): 338,066
      words in the kept stories: 436,460,695
   validation: read 27,631 stories
      dropped, empty                               1
      dropped, too short (< 20 words)              0
      dropped, odd characters                      4
      dropped, duplicate                           0
      kept                                    27,626
      kept stories changed by cleaning (quotes, dashes, spaces): 3,475
      words in the kept stories: 4,408,135
   example, before: ... it he was amazed!  
He said, “Wow, that is a really amazing vase! Can...
            after:  ... it he was amazed!
He said, "Wow, that is a really amazing vase! Can I...
   time: 407.3 s

4. Train our BPE tokenizer (Ep 4) on the first 20,000 training stories
   vocabulary: 4,096 = 256 bytes + 3,837 merges + 3 special tokens ['<|pad|>', '<|start|>', '<|end|>']
   time: 174.4 s
   first 5 merges:
      merge   1: '·' + 't' -> '·t' (id 256, seen 469648 times)
      merge   2: 'h' + 'e' -> 'he' (id 257, seen 467026 times)
      merge   3: '·' + 'a' -> '·a' (id 258, seen 351547 times)
      merge   4: '·' + 's' -> '·s' (id 259, seen 239667 times)
      merge   5: '·' + 'w' -> '·w' (id 260, seen 232172 times)
   last 3 merges:
      merge 3835: '·law' + 'n' -> '·lawn' (id 4090, seen 85 times)
      merge 3836: '·dish' + 'was' -> '·dishwas' (id 4091, seen 85 times)
      merge 3837: '·dishwas' + 'her' -> '·dishwasher' (id 4092, seen 85 times)
   'Once upon a time, a little robot wanted to fly.' -> 12 tokens: ['Once', '·upon', '·a', '·time', ',', '·a', '·little', '·robot', '·wanted', '·to', '·fly', '.']

5. Encode every story and save the token IDs
   train: 2,717,196 stories -> 555,883,049 tokens (205 per story, 3.93 characters per token), train.bin 1,111.8 MB
   val  : 27,626 stories -> 5,611,953 tokens (203 per story, 3.93 characters per token), val.bin 11.2 MB
   each token ID is stored in 2 bytes (uint16); largest ID 4095 < vocabulary 4096: True
   distinct chunks encoded once and then looked up: 59,741
   time: 386.0 s
   check: first story decoded from train.bin equals the cleaned text: True; it ends with <|end|>: True

Summary
   train: 555,883,049 tokens   validation: 5,611,953 tokens
   saved in data/processed/tinystories: meta.json, tokenizer.json, train.bin, train_clean.txt, val.bin, val_clean.txt
   total time: 984.9 s
```

Command:

```
python data.py --preset tinystories
```

Output (outputs/data_tinystories.txt):

```
Ep 8: the data pipeline (preset: tinystories)

1. The token files
   train.bin: 555,883,049 tokens   val.bin: 5,611,953 tokens   (uint16, 2 bytes each)
   vocabulary: 4,096 tokens; <|end|> = 4095 marks the end of each story

2. One batch: batch_size = 32, context_length = 256
   x: (32, 256) torch.int64   y: (32, 256) torch.int64
   y is x moved one token to the right: True
   row 0, the first 8 positions: input token -> the token the model must predict
             ·toys -> ·with
             ·with -> ·others
           ·others -> .
                 . -> \n
                \n -> The
               The -> ·clown
            ·clown -> ·wanted
           ·wanted -> ·to
   one window has 256 positions, so one batch is 32 x 256 = 8,192 next-token predictions

3. Row 0 as text
    toys with others.\nThe clown wanted to play with Tim and his friends. He asked, "Do you want to see a fun trick?" Tim said, "Yes, show us!" The clown took a big colorful plate and started to spin it on a stick. The kids watched and laughed as the plate went round and round.\nTim wanted to try spinn...
   (a window can start in the middle of a story and run into the next one; <|end|> sits between)

4. Checks
   same seed gives the same first batch: True
   every ID is smaller than the vocabulary: True
   batches to see about every training token once: 67,856
   validation batches the same way: 685
```

Command:

```
python model.py --preset tinystories
```

Output (outputs/model_tinystories.txt):

```
Ep 8: MiniGPT forward-pass test (preset: tinystories)

1. The model
   GPTConfig(vocab_size=4096, context_length=256, embed_dim=512, num_heads=8, num_layers=6, dropout=0.0, tie_weights=True)
   token embedding                                    2,097,152
   position embedding                                   131,072
   6 blocks x 3,150,848                              18,905,088
   final LayerNorm                                        1,024
   output layer (tied: shares the token embedding)            0
   total                                             21,134,336
   = 21.13 million parameters

2. Weight tying
   output layer and token embedding are the same tensor: True
   without tying the model would have 23,231,488 parameters; tying saves 2,097,152 (9.0%)

3. Our init (measured standard deviation of the weights)
   token embedding:                  0.0200   (asked for 0.02)
   block 1 query layer, head 1:      0.0200
   block 1 mixing layer (residual):  0.0058   (asked for 0.02 / sqrt(2 x 6) = 0.0058)

4. One real batch through the untrained model
   ids (32, 256) -> scores (32, 256, 4096)  (batch, positions, vocabulary)
   loss: 8.412   a model that spreads its guess evenly over 4,096 tokens: ln(4,096) = 8.318
   largest probability for the last position: 0.00103   (1 / 4,096 = 0.00024)
   one forward pass took 6.81 s on the CPU (8,192 tokens)

5. Checks
   fast attention equals our Ep 6 attention: True   (largest difference 1.7e-06)
   changing the LAST token leaves every earlier position's scores the same: True
   after loss.backward(), every parameter has a gradient: True

6. What the untrained model writes
   'Once upon a timeS quaromes willry left behind She guilty thankssedNo guitarger autout cushoom hid\x1b'
   random tokens: the architecture works, it just has not learned anything yet. That is Ep 9.
```
