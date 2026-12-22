# Ep 17: expected output

Real run on 22 Dec 2026 (Python 3.13, torch 2.16.0, Linux, CPU only, 4 cores), starting with an empty `outputs/` folder, so Q1 also trains the shared MiniGPT. Every demo uses fixed seeds, so the losses, counts and texts repeat exactly on the same computer. On another computer the last decimal of a loss can differ, and every timing in Q12, Q14 and Q15 depends on your CPU: expect different seconds and the same pattern.

Command:

```
python run_all.py
```

Output (exit code 0, 4 minutes 23 seconds):

```
====================================================================================================
Ep 17, Q1: How does an LLM generate text?

Short answer:
   One token at a time. The model reads all the tokens so far and gives a probability to every
   token in its vocabulary for what comes next. We pick one (the most likely, or a random pick
   weighted by the probabilities), add it to the text, and run the model again. It stops at an end
   token or a length limit. It never plans the whole sentence first.

Live demo:
   (first run: training MiniGPT on the team log, 2000 steps, about a minute on a laptop CPU)
   (trained in 86 s; kept step 1750, validation loss 0.777; saved outputs/team_minigpt.pt)
   prompt: 'Tuesday stand-up. Priya will test the order service on'
   as tokens (12): Tuesday ·stand - up . ·Priya ·will ·test ·the ·order ·service ·on

   step  tokens read  top 3 guesses for the next token                  picked
      1           12  '·Wednesday' 0.61, '·Thursday' 0.30, '·Tuesday' 0.04 '·Wednesday'
      2           13  '.' 1.00, '·on' 0.00, '·service' 0.00              '.'
      3           14  '·The' 0.47, '·Ravi' 0.10, '·Arjun' 0.09           '·The'
      4           15  '·search' 0.19, '·payment' 0.19, '·login' 0.18     '·search'
      5           16  '·build' 0.35, '·tests' 0.35, '·service' 0.29      '·build'
      6           17  '·passed' 0.53, '·failed' 0.47, '·was' 0.00        '·passed'
      7           18  '.' 1.00, '·was' 0.00, '·service' 0.00             '.'
      8           19  '·The' 0.43, '·Ravi' 0.11, '·Anita' 0.11           '·The'
      9           20  '·payment' 0.20, '·search' 0.19, '·invoice' 0.17   '·payment'
     10           21  '·build' 0.35, '·service' 0.34, '·tests' 0.31      '·build'
     11           22  '·passed' 0.51, '·failed' 0.49, '·was' 0.00        '·passed'
     12           23  '.' 1.00, '·payment' 0.00, '·order' 0.00           '.'

   result: 'Tuesday stand-up. Priya will test the order service on Wednesday. The search build passed. The payment build passed.'
   12 new tokens = 12 passes through the model; each pass read the whole text again

Say this in the interview:
   An LLM predicts a probability for every possible next token, picks one, appends it and repeats,
   so a 100-token answer is 100 passes through the model.

(demo finished in 85.8 s)
saved outputs/q01_how_llm_generates_text.txt
====================================================================================================
Ep 17, Q2: Why do LLMs use tokenization, and why does it affect cost?

Short answer:
   A model can only work with numbers, and a fixed list of them. Tokenization cuts text into pieces
   from a fixed vocabulary, usually subwords learned with BPE: common words become one token, rare
   words become several, and any text can still be written from bytes. APIs bill per token, the
   context window is counted in tokens, and every token is one more step of work, so text the
   tokenizer splits into many pieces costs more, is slower and fills the context sooner.

Live demo:
   tokenizer: our BPE from Ep 4, 440 tokens, trained only on the team log

   English team note: 'Monday stand-up. Priya fixed the login service. The search tests passed.'
      72 characters, 11 words -> 16 tokens (1.5 tokens per word)
      Monday ·stand - up . ·Priya ·fixed ·the ·login ·service . ·The ·search ·tests ...
   C# code: 'var total = orders.Where(o => o.IsPaid).Sum(o => o.Amount);'
      59 characters, 8 words -> 48 tokens (6.0 tokens per word)
      v ar ·to ta l · = ·order s . W he r e ...
   Hindi sentence: 'सोमवार की बैठक में प्रिया ने लॉगिन सेवा ठीक की।'
      47 characters, 10 words -> 123 tokens (12.3 tokens per word)
      <E0> <A4> <B8> <E0> <A5> <8B> <E0> <A4> <AE> <E0> <A4> <B5> <E0> <A4> ...
   New tech words: 'Kubernetes autoscaling with Prometheus alerts'
      45 characters, 5 words -> 34 tokens (6.8 tokens per word)
      K u b er n e t es ·a u t o s c ...
   (a piece like <E0> is a single byte: Hindi letters take 3 bytes each in UTF-8, and our
    tokenizer never saw Hindi, so it has no merges for it and falls back to bytes)

   What it costs: 100,000 chats that each send the sample 20 times,
   at an example price of $2.00 per million tokens
      English team note    32,000,000 tokens  $   64.00   (1.0 x the English bill)
      C# code              96,000,000 tokens  $  192.00   (3.0 x the English bill)
      Hindi sentence      246,000,000 tokens  $  492.00   (7.7 x the English bill)
      New tech words       68,000,000 tokens  $  136.00   (2.1 x the English bill)

   How much fits in our 64-token context window
      English team note  about  44 words
      C# code            about  10 words
      Hindi sentence     about   5 words
      New tech words     about   9 words
   real models have far bigger windows and vocabularies, but the rule is the same:
   text the tokenizer splits finely costs more, runs slower and leaves less room in the context

Say this in the interview:
   Models read tokens, not words: you pay, wait and run out of context per token, and text unlike
   the tokenizer's training data, such as code or another language, needs more tokens for the same
   meaning.

(demo finished in 0.0 s)
saved outputs/q02_tokenization_and_cost.txt
====================================================================================================
Ep 17, Q3: What do embeddings capture?

Short answer:
   An embedding is the vector the model learns for each token. Nobody tells it what the numbers
   mean: training on next-token prediction pushes tokens that are used in the same places close
   together. So embeddings capture how a token is used: names end up near names, days near days,
   verbs near verbs. Closeness is measured with cosine similarity. They capture usage in the
   training data, not facts, and only for what that data contains.

Live demo:
   each token is a vector of 32 numbers (the output layer's row for it)
   66 tokens appear at least 5 times in the training days; nearest 3 of those
        '·Priya' before training: 'Tuesday' 0.36, '·Thursday' 0.33, '·search' 0.33
        '·Priya' after training : '·Arjun' 0.93, '·Ravi' 0.93, '·Meera' 0.93

      '·invoice' before training: '·so' 0.36, '·four' 0.33, '·pull' 0.30
      '·invoice' after training : '·login' 0.97, '·order' 0.95, '·billing' 0.94

      '·Tuesday' before training: '·fixed' 0.31, '·service' 0.31, '·cache' 0.29
      '·Tuesday' after training : '·Wednesday' 0.83, '·Thursday' 0.75, '·Monday' 0.75

        '·fixed' before training: '·slow' 0.39, '·Meera' 0.37, '·two' 0.34
        '·fixed' after training : '·restarted' 0.79, '·wrote' 0.79, '·asked' 0.76

       '·passed' before training: ',' 0.37, '·cache' 0.31, 'Wednesday' 0.30
       '·passed' after training : '·failed' 0.94, '·was' 0.30, '·for' 0.30

   note '·passed' next to '·failed': opposite meaning, same place in a sentence.
   Embeddings measure how a token is used, which is not the same as what it means.
   saved outputs/q03_embedding_map.png: names, days, services and actions form their own groups

Say this in the interview:
   Embeddings place tokens that appear in similar contexts close together, so distance stands for
   similar use; they are learned from the training data, not designed by hand.

(demo finished in 1.5 s)
saved outputs/q03_what_embeddings_capture.txt
====================================================================================================
Ep 17, Q4: Why do we divide by the square root of d in attention?

Short answer:
   A score is the dot product of a query and a key, a sum of d products. If the numbers have spread
   1, the sum has spread of about the square root of d, so the scores grow with the head size. Big
   scores push softmax to put almost all its weight on one key, and then its gradient is almost
   zero, so training stalls. Dividing by the square root of d brings the spread back to about 1,
   whatever the head size.

Live demo:
   random queries and keys (numbers with spread 1); each query scores 16 keys; 2000 trials

      d   divided?  score spread  biggest weight  rows > 0.95  gradient size
      4   no                2.00            0.43          1%         0.0397
      4   yes               1.00            0.23          0%         0.0463
     16   no                4.00            0.68         15%         0.0261
     16   yes               1.00            0.24          0%         0.0460
     64   no                8.00            0.84         45%         0.0149
     64   yes               1.00            0.25          0%         0.0457
    256   no               15.98            0.92         70%         0.0079
    256   yes               1.00            0.25          0%         0.0459

   at d = 256 without the division the scores spread 16.0 (about sqrt(256) = 16),
   70% of rows put over 95% of their weight on ONE key, and the gradient is 6 times smaller than with the division
   with the division the spread stays about 1 for every d: the same softmax behaviour at any head size
   (our MiniGPT heads have d = 8; Qwen3-4B's heads have d = 128)

Say this in the interview:
   Dot products grow like the square root of d; dividing by it keeps the scores near spread 1, so
   softmax stays soft and the gradients stay useful as heads get bigger.

(demo finished in 0.3 s)
saved outputs/q04_why_divide_by_sqrt_d.txt
====================================================================================================
Ep 17, Q5: What does the causal mask do?

Short answer:
   In training we predict every position of a text at once, for speed. The causal mask stops each
   position from looking at the tokens after it, so position 5 cannot read token 6, the very token
   it must predict. Without the mask the model learns to copy the next token: the training loss
   looks wonderful, but at generation time the next token does not exist yet, so the skill it
   learned, copying, no longer works.

Live demo:
   MiniGPT with the causal mask, 600 steps
      step 200: training loss 0.875
      step 400: training loss 0.776
      step 600: training loss 0.764
   MiniGPT WITHOUT the mask, 600 steps
      step 200: training loss 0.975
      step 400: training loss 0.452
      step 600: training loss 0.063

                          training loss   same check, whole day at once   fair check: past only
   with mask                 0.764                           0.796        0.796 (64% right)
   without mask              0.063                           0.105        2.832 (49% right)

   writes (with mask): 'Monday stand-up. Ravi asked Ravi to review the order pull request. The login build failed. The login'
   writes (without mask): 'Monday stand-up. Ravi tests failed. Ravi wrote two unit tests for the search service. Ravi restarted the'

   without the mask the training loss is 12 times LOWER, because each position can see its answer;
   in the fair check that answer is not there yet: its loss is 3.6 times HIGHER and it guesses 49% right instead of 64%
   a loss that looks too good to be true often means the model can see the answer

Say this in the interview:
   The causal mask hides future tokens during training, so the model learns to predict instead of
   copying, which matches generation, where the future does not exist yet.

(demo finished in 50.6 s)
saved outputs/q05_what_the_causal_mask_does.txt
====================================================================================================
Ep 17, Q6: BERT vs GPT: what is the difference, and when do you use which?

Short answer:
   Both are stacks of Transformer blocks. GPT is a decoder: a causal mask lets each token look only
   back, and it is trained to predict the next token, so it can write text. BERT is an encoder:
   every token looks both ways, and it is trained to fill in hidden words, so it understands a
   whole sentence at once but cannot write left to right. Use encoders for understanding jobs such
   as classification, search embeddings and finding names; use decoders for writing: chat, code,
   summaries.

Live demo:
   training the BERT-style encoder (1500 fill-in-the-blank steps) ...
   encoder fill-in loss at the end 0.745; the GPT is our trained MiniGPT

   Job 1: fill the gap right after a name (59 gaps in the 20 checking days)
      BERT-style encoder (reads both sides)  right 46 of 59 (78%)
      GPT-style decoder  (reads the left)    right 15 of 59 (25%)
      example: Anita [MASK] fix the search service on Tuesday .   encoder: '·will', decoder: '·wrote', answer '·will'

   Job 2: write the next token, with nothing after it (814 places)
      BERT-style encoder  right 444 of 814 (55%)
      GPT-style decoder   right 531 of 814 (65%)

   when to use which:
      encoder (BERT family): classify a ticket, search by meaning (embeddings), find names in text
      decoder (GPT family):  chat, write code, summarise, anything that produces new text

Say this in the interview:
   BERT reads both ways and fills gaps, so it is best for understanding text; GPT reads left to
   right and predicts the next token, so it is the one that writes.

(demo finished in 57.2 s)
saved outputs/q06_bert_vs_gpt.txt
====================================================================================================
Ep 17, Q7: What do temperature and Top-P change?

Short answer:
   They change how the next token is picked, not what the model knows. Temperature divides the
   scores before softmax: below 1 the top token gets even more likely, above 1 the probabilities
   flatten and unlikely tokens get picked more often. Top-P keeps only the smallest set of top
   tokens whose probabilities add up to P, and picks among those, so the long tail of strange
   tokens is cut off. Low temperature for facts and code, higher for ideas; Top-P around 0.9 is a
   common guard rail.

Live demo:
   prompt: 'Friday stand-up.'; the top 4 next tokens and how many tokens can still be picked
      greedy (always the top token)  '·The' 1.00                                             (1 token with a real chance)
      temperature 0.5                '·The' 0.79, '·Karthik' 0.05, '·Arjun' 0.04, '·Ravi' 0.03 (7 tokens with a real chance)
      temperature 1.0                '·The' 0.44, '·Karthik' 0.11, '·Arjun' 0.10, '·Ravi' 0.09 (10 tokens with a real chance)
      temperature 1.5                '·The' 0.31, '·Karthik' 0.12, '·Arjun' 0.12, '·Ravi' 0.11 (57 tokens with a real chance)
      temperature 1.5, Top-P 0.9     '·The' 0.32, '·Karthik' 0.12, '·Arjun' 0.12, '·Ravi' 0.11 (7 tokens with a real chance)

   30 endings per setting (14 tokens each, fixed seed)
      greedy (always the top token)   1 different, first sentence never in training:  0 of 30
         e.g. ' The search service was slow, so Ravi added a cache. The search'
      temperature 0.5                30 different, first sentence never in training:  3 of 30
         e.g. ' The payment service was slow, so Ravi added a cache. The search'
      temperature 1.0                30 different, first sentence never in training: 13 of 30
         e.g. ' The payment service was slow, so Ravi added a cache. Anita wrote'
      temperature 1.5                30 different, first sentence never in training: 21 of 30
         e.g. ' Meera wrote four unit tests for the order service. Meera wrote five unit'
      temperature 1.5, Top-P 0.9     30 different, first sentence never in training: 17 of 30
         e.g. ' Meera wrote four unit tests for the order service. Meera wrote five unit'

   higher temperature: more variety, and more sentences the training data never had (some odd, some wrong);
   Top-P 0.9 at the same temperature removes the unlikely tail and pulls it back

Say this in the interview:
   Temperature sharpens or flattens the next-token probabilities, and Top-P cuts off the unlikely
   tail; together they trade predictability for variety.

(demo finished in 5.3 s)
saved outputs/q07_temperature_and_top_p.txt
====================================================================================================
Ep 17, Q8: How do you spot overfitting?

Short answer:
   Track two losses: on the training data and on held-out validation data the model never trains
   on. While both fall, the model is learning patterns. When the training loss keeps falling but
   the validation loss turns and climbs, the model is memorising its training examples, and that is
   overfitting. The fixes: keep the weights from the lowest validation loss (early stopping), get
   more data, use dropout or weight decay, or a smaller model.

Live demo:
   Run B: training a wider MiniGPT on 20 days, no dropout, learning rate 0.002

      run A (checked every 250 steps)          run B (checked every 50 steps, every 2nd shown)
      step  training  validation               step  training  validation
         250     2.540       1.100                  100     1.002       1.118
         500     0.932       0.831                  200     0.562       1.310
         750     0.798       0.800                  300     0.246       1.858
        1000     0.777       0.800                  400     0.118       2.282
        1250     0.767       0.794                  500     0.083       2.510
        1500     0.760       0.792                  600     0.075       2.686
        1750     0.750       0.777                  700     0.068       2.723
        2000     0.737       0.783                  800     0.065       2.717

   Run A: 180 days, dropout 0.1, learning rate 0.001
      lowest validation loss 0.777 at step 1750; at the end: training 0.737, validation 0.783
      gap at the end 0.046; validation went up 0.006 after its best step -> healthy
   Run B: 20 days, wider, no dropout, learning rate 0.002
      lowest validation loss 1.107 at step 150; at the end: training 0.065, validation 2.717
      gap at the end 2.652; validation went up 1.610 after its best step -> OVERFITTING
   saved outputs/q08_loss_curves.png
   early stopping would keep run B's weights from step 150; the real fix is more data and regularisation

Say this in the interview:
   Overfitting is when training loss keeps going down but validation loss goes up; you catch it by
   plotting both, and fix it with early stopping, more data or regularisation.

(demo finished in 36.0 s)
saved outputs/q08_spot_overfitting.txt
====================================================================================================
Ep 17, Q9: Fine-tuning vs RAG vs prompting: which do you use when?

Short answer:
   Start with prompting: clear instructions and a few examples cost nothing and fix most problems.
   Use RAG, retrieval-augmented generation, when the model needs facts it was never trained on or
   that change often: search your documents for the question and put the best passages into the
   prompt, so answers can be checked against a source. Use fine-tuning when you need a lasting
   change in behaviour, style or format, or a smaller, cheaper model that does one job well.
   Fine-tuning is a poor way to add facts: it is slow to update and the model can still make them
   up.

Live demo:
   1. RAG by hand
      question: 'Which port does the staging API use, and when is staging data reset?'
      the handbook has 6 sections; TF-IDF similarity to the question:
         0.714  Staging environment
         0.000  Production releases
         0.000  On-call
         0.000  Code reviews
         0.000  Leave and holidays
         0.000  Logging
      the prompt we would send (the model reads the answer instead of having to remember it):
         | Answer only from the handbook passages below. If they do not contain the answer, say so.
         | 
         | [Staging environment] The staging API runs on port 7443 behind the internal gateway.
         | Deploy to staging from the main branch only, after the search and payment tests pass.
         | Staging data is reset every Sunday night.
         | 
         | Question: Which port does the staging API use, and when is staging data reset?
      cost of RAG: this prompt is 65 words instead of 13, and the facts can be updated by editing one file, no training

   2. What fine-tuning changed in Ep 13 (Qwen3-4B + LoRA, our real Colab answers)
      average answer length on the 50 test questions: 184 words -> 97 words
      answers that open with a list or heading:       32 -> 0 of 50
      questions about APIs that do not exist, answered as if real: 1 -> 4 of 10
      the style moved to our short, direct answers; it did not learn which APIs are real

   3. The rule of thumb on five requests
      Answer in our short house style, always              -> fine-tuning
      Answer questions about this week's release notes     -> RAG
      Summarise a pasted email in 3 bullet points          -> prompting
      Answer from 2,000 internal wiki pages, in our tone   -> RAG + fine-tuning
      Classify support tickets cheaply, 1 million a day    -> fine-tuning

Say this in the interview:
   Prompting first, RAG for knowledge the model lacks or that changes, fine-tuning for behaviour
   and style; they combine, for example a fine-tuned model answering from retrieved documents.

(demo finished in 0.0 s)
saved outputs/q09_finetuning_vs_rag_vs_prompting.txt
====================================================================================================
Ep 17, Q10: Why does LoRA need so little memory?

Short answer:
   LoRA freezes all the original weights and learns a small change for some weight matrices,
   written as two thin matrices: B times A, with a small rank r. A 2560 by 4096 matrix has about 10
   million numbers; with rank 16 its change needs 16 times (2560 plus 4096), about 106 thousand.
   Memory during training is mostly gradients and optimizer state, and those are kept only for the
   parameters that train. So you train well under 1% of the parameters, and the saved adapter is
   megabytes instead of gigabytes.

Live demo:
   our MiniGPT: LoRA rank 4 on all 30 Linear layers inside the blocks
      parameters: 55,928 frozen + 6,912 trainable (12.4% of the model)
      before training, largest change in the outputs: 0.0  (B starts at zero)
      after one AdamW step, measured:
         full fine-tuning: gradients   218.5 KB, optimizer state   436.9 KB
         LoRA:             gradients    27.0 KB, optimizer state    54.0 KB
      saved file: whole model 236 KB, LoRA adapter only 45 KB

   Qwen3-4B (counted from its config.json), LoRA rank 16 on every Linear layer, as in Ep 13
      parameters: 4,022,468,096; LoRA trains 33,030,144 (0.82%)
      gradients + fp32 copy + Adam at 16 bytes per trained parameter:
         full fine-tuning   64.4 GB   LoRA  0.53 GB
      adapter file at 4 bytes a number: 132.1 MB (Ep 13's real adapter file: 132.2 MB; the fp16 model on the GPU in Ep 14: 8.11 GB)
      the share falls as models grow: rank 4 is big next to our 32-wide layers (12%), rank 16 is
      tiny next to Qwen's 2560-wide layers (under 1%)
      the frozen base still has to be in memory: QLoRA stores it in 4 bits to save that too (Q11)

Say this in the interview:
   LoRA trains a low-rank update B times A instead of the full weight matrix, so gradients,
   optimizer state and the saved adapter cover under 1% of the parameters; the frozen base just
   sits in memory.

(demo finished in 0.3 s)
saved outputs/q10_why_lora_needs_little_memory.txt
====================================================================================================
Ep 17, Q11: How much GPU memory does a 4B model need?

Short answer:
   Start from parameters times bytes per parameter. Four billion parameters take about 16 GB in
   fp32, 8 GB in bf16 or fp16, 4 to 5 GB in 8-bit and 2.5 to 3 GB in 4-bit, because the embedding
   table usually stays in 16 bits. To serve it, add the KV cache, which grows with context length
   and the number of users, plus some working memory. To train it fully you also need gradients and
   optimizer state, about 16 bytes per parameter, so over 60 GB. LoRA trains less than 1% of the
   parameters, and QLoRA also keeps the frozen base in 4 bits, which is how we trained it on a 16
   GB T4.

Live demo:
   check on our MiniGPT's saved file: 4.27 bytes per weight in fp32, 2.27 in bf16 (file headers add a little)

   Qwen3-4B: 4,022,468,096 parameters (3,633,315,840 in Linear layers, 388,956,160 in the embedding table)
   1. Weights only
      fp32          16.09 GB   fits (with ~15% extra): RTX 4090, L4, A100 40GB
      bf16 / fp16    8.04 GB   fits (with ~15% extra): T4 (free Colab), RTX 4090, L4, A100 40GB
      int8           4.64 GB   fits (with ~15% extra): T4 (free Colab), RTX 4090, L4, A100 40GB
      4-bit          2.82 GB   fits (with ~15% extra): T4 (free Colab), RTX 4090, L4, A100 40GB

   2. Serving: the KV cache is 144 KB per token in bf16 (36 layers x 8 key/value heads x 128 numbers x key and value x 2 bytes)
      1 user(s) x  4,096 tokens: cache  0.60 GB + bf16 weights 8.04 GB =  8.65 GB  -> fits: T4 (free Colab), RTX 4090, L4, A100 40GB
      8 user(s) x  4,096 tokens: cache  4.83 GB + bf16 weights 8.04 GB = 12.88 GB  -> fits: T4 (free Colab), RTX 4090, L4, A100 40GB
      8 user(s) x 32,768 tokens: cache 38.65 GB + bf16 weights 8.04 GB = 46.70 GB  -> fits: none of these

   3. Training (weights + gradients + optimizer; activations come on top and depend on batch and length)
      full fine-tuning (bf16 + AdamW)     64.36 GB   fits: none of these
      LoRA rank 16 (bf16 base)             8.57 GB   fits: T4 (free Colab), RTX 4090, L4, A100 40GB
      QLoRA rank 16 (4-bit base)           3.35 GB   fits: T4 (free Colab), RTX 4090, L4, A100 40GB
   activations come on top of these numbers and grow with batch size and sequence length;
   that is why Ep 13 used QLoRA on the free 16 GB T4, with sequences of at most 1,024 tokens

Say this in the interview:
   Memory is parameters times bytes each: a 4B model is about 8 GB in fp16 and under 3 GB in 4-bit,
   plus the KV cache for serving, while full training needs about 16 bytes per parameter; LoRA and
   QLoRA bring that down to a single 16 GB GPU.

(demo finished in 0.0 s)
saved outputs/q11_gpu_memory_for_a_4b_model.txt
====================================================================================================
Ep 17, Q12: What is a KV cache, and why is it faster?

Short answer:
   When a model writes token 101, attention needs the keys and values of tokens 1 to 100. Those
   never change, because each token only looks back, yet without a cache the model works them out
   again on every step. The KV cache keeps every layer's keys and values, so each new step only
   runs the one new token through the model and lets its query look at the stored keys. The output
   is exactly the same; the work per new token stops growing with the length of the text. The price
   is memory: the cache grows with every token and every user.

Live demo:
   1. our trained MiniGPT, 53 new tokens after a 11-token prompt
      same tokens with and without the cache: True
      text: ' The search tests failed. The search tests failed. The search tests passed. The payment build failed.\nThursday stand-' ...

   2. a bigger MiniGPT: 11,077,304 parameters, 6 layers x 6 heads, 384 wide (random weights)
      writing 200 tokens after a 11-token prompt, on this computer's CPU
      without cache:   6.80 s  (  29.4 tokens/s)  token positions computed: 22,100
      with cache:      2.30 s  (  86.9 tokens/s)  token positions computed: 210
      3.0 times faster, same tokens: True
      the cache holds 210 tokens and takes 3,780 KB (6 layers x 384 numbers x key and value x 4 bytes = 18 KB per token)

   for Qwen3-4B the cache is 144 KB per token in bf16 (Q11): a 4,096-token chat keeps 0.6 GB per user
   (on a GPU the gap is different: Ep 16's notebook measures it on the T4; the rule stays the same)

Say this in the interview:
   The KV cache stores the keys and values of tokens already processed, so each new token needs one
   position's work instead of the whole text again: same output, much faster, paid for in memory.

(demo finished in 9.5 s)
saved outputs/q12_kv_cache.txt
====================================================================================================
Ep 17, Q13: What causes hallucinations, and how do you measure them?

Short answer:
   A language model is trained to produce likely-sounding text, not to check facts, and it has no
   built-in sense of what it does not know. So when a question is outside what it learned, or
   assumes something false, the most likely-sounding answer can be a confident invention.
   Fine-tuning on answers that always sound sure can make it worse. You measure it with a fixed
   test set: trap questions with no true answer, and known wrong claims you search for, scored the
   same way before and after every change. You reduce it with retrieval from sources, training
   examples that say 'I don't know', and lower temperature.

Live demo:
   1. Trap questions: 10 questions about .NET, Angular and SQL APIs that do not exist
      e.g. 'What does the GC.CollectSmart() method do in .NET 9?'
      base model  said it does not exist  9 of 10, invented an answer  1 of 10
      after v1    said it does not exist  1 of 10, invented an answer  9 of 10
      after v2    said it does not exist  6 of 10, invented an answer  4 of 10

      the base model's answer starts:
         | There is no `GC.CollectSmart()` method in .NET 9 (or any version of .NET). The
         | `GC.Collect()` method exists and is used to manually trigger a garbage collection, but
         | there is no ...
      after fine-tuning v2:
         | `GC.CollectSmart()` is a new, lightweight method that runs a single, fast collection of
         | the oldest generation, which is usually enough to free memory without a full
         | stop-the-world collection. - It ...

   2. Known wrong claims: 20 patterns searched in the answers to the 50 test questions
      base model  14 wrong claims found
      after v1     7 wrong claims found
      after v2     2 wrong claims found
      e.g. a check: int is a value type, not a reference type.

   what this shows: fine-tuning v1 on answers that always sound sure made the model invent far
   more; v2 added training examples that say 'that does not exist', and it improved. The checks
   only find mistakes we already know about, so a person still reads the answers.

Say this in the interview:
   Hallucinations come from a model trained to sound likely rather than to be right; measure them
   with a fixed set of trap questions and known wrong claims scored before and after each change,
   and reduce them with retrieval and honest training data.

(demo finished in 0.0 s)
saved outputs/q13_hallucinations.txt
====================================================================================================
Ep 17, Q14: How do you stream answers in real time?

Short answer:
   The model writes one token at a time anyway, so the server sends each token as soon as it exists
   instead of waiting for the whole answer. The usual way is Server-Sent Events: one normal HTTP
   response that stays open, with the content type text/event-stream, where each event is a few
   lines of text such as 'data: {"text": "Hello"}' followed by an empty line. The client reads and
   shows each event as it arrives. The total time is the same; the time to the first word drops
   from the whole answer to one token. Handle a client that hangs up by stopping the generation.

Live demo:
   our API is running at http://127.0.0.1:46343 (only this computer can reach it)
   the same request, 150 new tokens:
      one JSON reply: the user sees nothing for   956.9 ms, then all of it
      streamed (SSE): first token after         11.6 ms, all 150 tokens after 1297.3 ms
      the first word arrives 83 times sooner; the total stays about the same
      same answer both ways: True

   the raw stream (content type 'text/event-stream; charset=utf-8'), first lines:
      | event: meta
      | data: {"injection_flags": []}
      | 
      | event: queue
      | data: {"waited_seconds": 0.002}
      | 
      | event: token
      | data: {"text": " The"}
      | 

   on a real model every wait is longer: in Ep 14, Qwen3-4B on the Colab T4 took 3.903 s for the JSON reply,
   and the stream showed its first text after 0.067 s

Say this in the interview:
   Stream with Server-Sent Events: send each token as an event over one open HTTP response, so time
   to first token is one step instead of the whole answer; the total time does not change.

(demo finished in 2.6 s)
saved outputs/q14_stream_answers_in_real_time.txt
====================================================================================================
Ep 17, Q15: How do you serve an LLM to many users safely?

Short answer:
   Treat the GPU as the scarce thing. Load the model once, stream answers, and measure with a load
   test how the time to first token grows as users arrive, because requests queue for the GPU; a
   serving engine such as vLLM batches many users together to fix that. Then protect it: API keys
   kept out of the code, per-key limits on requests per minute, open answers and tokens per day
   that return 429 with Retry-After, a context-length limit, and prompt-injection basics, which
   means giving the model no secrets or powers and flagging obvious attacks. Log usage and watch
   cost.

Live demo:
   our API is running at http://127.0.0.1:57687: 10 API keys, 10 requests a minute and 2 open answers per key

   1. Load test: every user sends one question at the same moment, one answer generated at a time
      users   first token: fastest   middle   slowest      all done   tokens/s for everyone
          1                0.014 s   0.014 s   0.014 s       0.53 s          112
          4                0.049 s   0.826 s   1.588 s       2.08 s          115
          8                0.101 s   1.879 s   3.629 s       4.11 s          117
      the slowest user's wait grows with every user ahead in the line, while the server's total
      output stays flat: that is the case for batching (vLLM in Ep 16) and for a queue limit

   2. Abuse tests
      a wrong API key: HTTP 401 (Missing or wrong API key.)
      one key, 12 requests in a row (limit 10 a minute): 10 answered, 2 refused with 429, Retry-After 60 s
      one key opening 3 answers at once (limit 2): HTTP 200, 200, 429
      a prompt-injection attempt: answered, and flagged as ['ignore_instructions', 'reveal_system_prompt']
      (flag or block is a setting; the real protection is a model with no secrets and no powers)

Say this in the interview:
   Load the model once, stream, batch with a serving engine, and load-test the time to first token;
   then protect the GPU with API keys, per-key rate and usage limits that return 429, and a model
   that holds no secrets or powers.

(demo finished in 8.0 s)
saved outputs/q15_serve_many_users_safely.txt
====================================================================================================
Ep 17: LLM interview questions, answered live with code

Q1. How does an LLM generate text?
   An LLM predicts a probability for every possible next token, picks one, appends it and repeats, so a 100-token answer is 100 passes through the model.

Q2. Why do LLMs use tokenization, and why does it affect cost?
   Models read tokens, not words: you pay, wait and run out of context per token, and text unlike the tokenizer's training data, such as code or another language, needs more tokens for the same meaning.

Q3. What do embeddings capture?
   Embeddings place tokens that appear in similar contexts close together, so distance stands for similar use; they are learned from the training data, not designed by hand.

Q4. Why do we divide by the square root of d in attention?
   Dot products grow like the square root of d; dividing by it keeps the scores near spread 1, so softmax stays soft and the gradients stay useful as heads get bigger.

Q5. What does the causal mask do?
   The causal mask hides future tokens during training, so the model learns to predict instead of copying, which matches generation, where the future does not exist yet.

Q6. BERT vs GPT: what is the difference, and when do you use which?
   BERT reads both ways and fills gaps, so it is best for understanding text; GPT reads left to right and predicts the next token, so it is the one that writes.

Q7. What do temperature and Top-P change?
   Temperature sharpens or flattens the next-token probabilities, and Top-P cuts off the unlikely tail; together they trade predictability for variety.

Q8. How do you spot overfitting?
   Overfitting is when training loss keeps going down but validation loss goes up; you catch it by plotting both, and fix it with early stopping, more data or regularisation.

Q9. Fine-tuning vs RAG vs prompting: which do you use when?
   Prompting first, RAG for knowledge the model lacks or that changes, fine-tuning for behaviour and style; they combine, for example a fine-tuned model answering from retrieved documents.

Q10. Why does LoRA need so little memory?
   LoRA trains a low-rank update B times A instead of the full weight matrix, so gradients, optimizer state and the saved adapter cover under 1% of the parameters; the frozen base just sits in memory.

Q11. How much GPU memory does a 4B model need?
   Memory is parameters times bytes each: a 4B model is about 8 GB in fp16 and under 3 GB in 4-bit, plus the KV cache for serving, while full training needs about 16 bytes per parameter; LoRA and QLoRA bring that down to a single 16 GB GPU.

Q12. What is a KV cache, and why is it faster?
   The KV cache stores the keys and values of tokens already processed, so each new token needs one position's work instead of the whole text again: same output, much faster, paid for in memory.

Q13. What causes hallucinations, and how do you measure them?
   Hallucinations come from a model trained to sound likely rather than to be right; measure them with a fixed set of trap questions and known wrong claims scored before and after each change, and reduce them with retrieval and honest training data.

Q14. How do you stream answers in real time?
   Stream with Server-Sent Events: send each token as an event over one open HTTP response, so time to first token is one step instead of the whole answer; the total time does not change.

Q15. How do you serve an LLM to many users safely?
   Load the model once, stream, batch with a serving engine, and load-test the time to first token; then protect the GPU with API keys, per-key rate and usage limits that return 429, and a model that holds no secrets or powers.

(all done in 261 s)
saved outputs/ep17_summary.txt
```

## The tests

```
pytest
```

```
...........                                                              [100%]
11 passed
```
