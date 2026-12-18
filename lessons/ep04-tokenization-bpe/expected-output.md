# Ep 4: expected output

Real run on 18 Dec 2026 (Python 3.13, tokenizers 0.23.3, Linux, CPU only). Training is deterministic: when two pairs are tied, the pair with the smaller IDs wins, so every run on any machine learns the same 253 merges and prints the same tokens and IDs. Only the timings in `compare_hf.py` change from machine to machine.

## Run 1: characters vs words vs subwords

Command:

```
python tokenize_basics.py
```

Output (exit code 0):

```
Ep 4: tokenization basics

Training text: data/office_notes.txt, 7,253 characters, 7,253 bytes, 1,436 words and marks

1. Character tokens
   sentence: The nightly build failed, so Priya reran the deployment.
   tokens  : ['T', 'h', 'e', ' ', 'n', 'i', 'g', 'h', 't', 'l', 'y', ' '] ...
   tokens in sentence: 56
   vocabulary size (all notes): 60

2. Word tokens
   tokens  : ['The', 'nightly', 'build', 'failed', ',', 'so', 'Priya', 'reran', 'the', 'deployment', '.']
   tokens in sentence: 11
   vocabulary size (all notes): 427
   words seen only once: 232 of 426
   'build', 'builds', 'built' are 3 separate IDs: [93, 94, 95]
   new sentence: Priya redeployed the Kubernetes cluster.
   word IDs    : [41, 0, 366, 0, 0, 3]   (0 = <unk>, the word is unknown)

3. Subword tokens (our BPE tokenizer, vocabulary of 512)
   tokens  : ['The', '·n', 'ight', 'ly', '·build', '·fail', 'ed', ',', '·so', '·', 'Priya', '·r', 'er', 'an', '·the', '·deploy', 'ment', '.']
   tokens in sentence: 18
   new sentence: ['Priya', '·re', 'd', 'ep', 'loy', 'ed', '·the', '·', 'K', 'u', 'b', 'er', 'n', 'et', 'es', '·c', 'l', 'ust', 'er', '.']
   unknown tokens: 0 (every word can be built from smaller pieces)

4. Vocabulary and token IDs
   a vocabulary is a dictionary: token -> ID
          'build' -> 93
     'deployment' -> 136
        'invoice' -> 200
   the sentence as word IDs: [51, 249, 93, 162, 1, 345, 41, 306, 366, 136, 3]
Saved outputs/tokenize_basics.txt
```

## Run 2: train, save and test our BPE tokenizer

Command:

```
python train_tokenizer.py
```

Output (exit code 0):

```
Ep 4: train our own BPE tokenizer

1. BPE by hand on a tiny text
   text: 'deploy deploys deployed redeploy deploying'
   chunks: ['deploy', ' deploys', ' deployed', ' redeploy', ' deploying']
   start: 42 tokens, one per byte
   merge   1: 'd' + 'e' -> 'de' (id 256, seen 5 times)
   merge   2: 'l' + 'o' -> 'lo' (id 257, seen 5 times)
   merge   3: 'p' + 'lo' -> 'plo' (id 258, seen 5 times)
   merge   4: 'de' + 'plo' -> 'deplo' (id 259, seen 5 times)
   merge   5: 'deplo' + 'y' -> 'deploy' (id 260, seen 5 times)
   merge   6: '·' + 'deploy' -> '·deploy' (id 261, seen 3 times)
        'deploy' -> ['deploy']
      ' deploys' -> ['·deploy', 's']
     ' deployed' -> ['·deploy', 'e', 'd']
     ' redeploy' -> ['·', 'r', 'e', 'deploy']
    ' deploying' -> ['·deploy', 'i', 'n', 'g']
   end: 14 tokens

2. Train on data/office_notes.txt
   7,253 bytes of text, vocabulary size 512
   learned 253 merges in 0.3 seconds
   first 10 merges:
   merge   1: '·' + 't' -> '·t' (id 256, seen 216 times)
   merge   2: 'h' + 'e' -> 'he' (id 257, seen 186 times)
   merge   3: '·t' + 'he' -> '·the' (id 258, seen 134 times)
   merge   4: '·' + 'a' -> '·a' (id 259, seen 126 times)
   merge   5: 'i' + 'n' -> 'in' (id 260, seen 103 times)
   merge   6: 'e' + 'r' -> 'er' (id 261, seen 97 times)
   merge   7: 'r' + 'e' -> 're' (id 262, seen 80 times)
   merge   8: 's' + 't' -> 'st' (id 263, seen 78 times)
   merge   9: 'n' + 'd' -> 'nd' (id 264, seen 68 times)
   merge  10: '·' + 'f' -> '·f' (id 265, seen 66 times)
   last 3 merges:
   merge 251: 'ac' + 'k' -> 'ack' (id 506, seen 5 times)
   merge 252: '·pass' + 'ed' -> '·passed' (id 507, seen 5 times)
   merge 253: '·pass' + 'word' -> '·password' (id 508, seen 5 times)
   longest tokens: ['·migration', '·endpoints', '·customer', '·endpoint', '·database', '·download', '·invoices', '·password']

3. Save and load
   saved outputs/office_bpe.json (6.0 KB)
   loaded copy gives the same IDs: True

4. Encode and decode
   text  : The nightly build failed, so Priya reran the deployment.
   pieces: ['The', '·n', 'ight', 'ly', '·build', '·fail', 'ed', ',', '·so', '·', 'Priya', '·r', 'er', 'an', '·the', '·deploy', 'ment', '.']
   IDs   : [290, 281, 466, 357, 314, 381, 266, 44, 423, 32, 409, 364, 261, 320, 258, 412, 300, 46]
   decode(encode(text)) == text: True
   training text      : 7,253 bytes -> 2,684 tokens (2.70 bytes per token)
   unseen office text : 136 bytes -> 46 tokens (2.96 bytes per token)
   unseen garden text : 121 bytes -> 68 tokens (1.78 bytes per token)
   whole notes round trip: True

5. Words it never saw, Hindi and emoji
   'Kubernetes': 7 tokens ['K', 'u', 'b', 'er', 'n', 'et', 'es']
      round trip: True
   'redeployed': 5 tokens ['re', 'd', 'ep', 'loy', 'ed']
      round trip: True
   'नमस्ते': 18 tokens ['<E0>', '<A4>', '<A8>', '<E0>', '<A4>', '<AE>', '<E0>', '<A4>', '<B8>', '<E0>', '<A5>', '<8D>', '<E0>', '<A4>', '<A4>', '<E0>', '<A5>', '<87>']
      round trip: True
   'Build passed 👍': 10 tokens ['B', 'u', 'il', 'd', '·passed', '·', '<F0>', '<9F>', '<91>', '<8D>']
      round trip: True
   first 2 tokens, strict decode -> UnicodeDecodeError: unexpected end of data
   our decode() with errors='replace' -> '�'

6. Special tokens and the context length
   special tokens: {'<|pad|>': 509, '<|start|>': 510, '<|end|>': 511}
   '<|start|>Release notes<|end|>' -> [510, 82, 101, 308, 334, 386, 298, 511]
   context length 16, short text (7 tokens), padded:
   [510, 66, 117, 270, 100, 507, 511, 509, 509, 509, 509, 509, 509, 509, 509, 509]
   long text (64 tokens) is cut to 16:
   'The nightly build failed, so Priya reran the deploy'
Saved outputs/training_report.txt, outputs/office_bpe.json and outputs/merges.txt
```

## Run 3: our tokenizer vs the Hugging Face tokenizers library

Command:

```
python compare_hf.py
```

Output (exit code 0). The millisecond timings depend on your computer; the token counts do not.

```
Ep 4: our BPE tokenizer vs the Hugging Face tokenizers library

Both trained on data/office_notes.txt with a vocabulary of 512
   ours: vocabulary 512, HF: vocabulary 512

1. Same sentences, both tokenizers (HF shows a space as 'Ġ')
   'The nightly build failed, so Priya reran the deployment.'
      ours: 18 tokens  ['The', '·n', 'ight', 'ly', '·build', '·fail', 'ed', ',', '·so', '·']
      HF  : 18 tokens  ['The', 'Ġn', 'ight', 'ly', 'Ġbuild', 'Ġfail', 'ed', ',', 'Ġso', 'Ġ']
   'Sprint planning for next month. The team will add search to the customer portal.'
      ours: 30 tokens  ['S', 'pr', 'int', '·p', 'l', 'an', 'n', 'ing', '·for', '·n']
      HF  : 30 tokens  ['S', 'pr', 'int', 'Ġp', 'l', 'an', 'n', 'ing', 'Ġfor', 'Ġn']
   'My grandmother grows tomatoes, chillies and mint on her balcony.'
      ours: 40 tokens  ['M', 'y', '·', 'g', 'r', 'a', 'nd', 'm', 'ot', 'he']
      HF  : 40 tokens  ['M', 'y', 'Ġ', 'g', 'r', 'a', 'nd', 'm', 'ot', 'he']
   'नमस्ते'
      ours: 18 tokens  ['<E0>', '<A4>', '<A8>', '<E0>', '<A4>', '<AE>', '<E0>', '<A4>', '<B8>', '<E0>']
      HF  : 18 tokens  ['à', '¤', '¨', 'à', '¤', '®', 'à', '¤', '¸', 'à']

2. Speed (milliseconds)
   training        : ours    378.7   HF     21.6
   encode the notes: ours     15.2   HF      3.1
   tokens for the notes: ours 2,684   HF 2,687

3. Round trip
   ours: decode(encode(notes)) == notes: True
   HF  : decode(encode(notes)) == notes: True

Same idea, same kind of result. The library is faster because it is written in Rust,
and it is what we use with open-weight models in Project 2.
Saved outputs/compare_hf.txt
```

## Run 4: the tests

Command:

```
pytest
```

Output:

```
..........                                                               [100%]
10 passed in 0.73s
```
