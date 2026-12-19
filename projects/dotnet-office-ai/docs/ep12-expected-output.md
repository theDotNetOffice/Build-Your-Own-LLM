# Ep 12: expected output

Real runs. Your numbers for `build_dataset.py` match exactly, because the split has no randomness.

## python data/build_dataset.py

```text
Ep 12: build the DotNet Office instruction dataset
==================================================
Pairs read from data/source/   : 630
Passed every quality rule      : 627
Rejected (see rejected.jsonl)  : 3

Topic             train  valid
C#                   81      9
.NET                 80      9
ASP.NET Core         80      9
Angular              81      9
SQL                  81      9
System Design        80      9
AI basics            81      9
Total               564     63

Answer length in words: shortest 55, median 90, longest 129
Answers with a code example: 287 of 627 (46%)

Closest training questions to the 50 held-out test questions (rejected at 0.60 or more):
  0.50  q24 <-> angular-013: What does model() do in an Angular component?
  0.50  q30 <-> angular-082: How do I test a standalone component with TestBed?
  0.50  q08 <-> csharp-020: What does the with expression do on a record?
  0.40  q23 <-> aspnetcore-016: What are TypedResults in minimal APIs and why use them?
  0.40  q10 <-> dotnet-064: What is the difference between workstation and server garbage collection?

Train and validation share 0 pairs. Held-out test questions used: 0.
REJECTED aspnetcore-067: How do I queue work from an endpoint and process it in a background service?  ->  code block longer than 15 lines
REJECTED dotnet-031: What is the difference between IOptions, IOptionsSnapshot and IOptionsMonitor?  ->  duplicate of aspnetcore-034
REJECTED system-design-059: What is the difference between liveness and readiness health checks?  ->  duplicate of aspnetcore-057

Wrote data/processed/train.jsonl and data/processed/valid.jsonl (chat format: system, user, assistant).
```

## python prepare_sft.py

Real run on Google Colab (CPU runtime), 19 Dec 2026, with the Qwen3-4B-Instruct-2507 tokenizer. A warning about a missing `HF_TOKEN` comes first and is harmless.

```text
Loading the tokenizer of Qwen/Qwen3-4B-Instruct-2507 (only the tokenizer, a few MB) ...
Ep 12: prepare the dataset for supervised fine-tuning (Qwen3-4B-Instruct-2507)
============================================================
Tokenizer        : Qwen/Qwen3-4B-Instruct-2507 (vocabulary 151,669 tokens)
Chat template    : <|im_start|>system
Length limit     : 1024 tokens per example (longer examples are dropped, never cut)
Round trip       : every example decodes back to exactly its chat text

Train: 564 examples, 125,115 tokens
  tokens per example: shortest 158, median 220, 95% are at most 265, longest 291
  masked (label -100): 49,577 (39.6%)   trained on: 75,538 (60.4%)
Validation: 63 examples, 13,725 tokens
  tokens per example: shortest 166, median 218, 95% are at most 257, longest 268
  masked (label -100): 5,474 (39.9%)   trained on: 8,251 (60.1%)

Dropped by the length filter: 0
Train examples per topic: C# 81, .NET 80, ASP.NET Core 80, Angular 81, SQL 81, System Design 80, AI basics 81

One epoch trains on 75,538 answer tokens. Ep 13 runs this on a T4 GPU.
Time: 6.4 s

The text the model sees (its own chat template):
------------------------------------------------------------
<|im_start|>system
You are DotNet Office AI, a helpful assistant for developers who work with C#, .NET, ASP.NET Core, Angular, SQL, system design and AI. Answer in simple, correct English. Start with a direct answer, then give the key points. Add a short code example only when it helps.<|im_end|>
<|im_start|>user
What does the init accessor do on a C# property?<|im_end|>
<|im_start|>assistant
An `init` accessor lets a property be set only during object creation, in a constructor or object initializer, and makes it read-only afterwards.

- It gives you the nice object-initializer syntax and still keeps the object immutable.
- Trying to set it later is a compile-time error.
- Records use `init` for their positional properties.<|im_end|>

------------------------------------------------------------

The same text as tokens. [square brackets] = label -100, no loss (the prompt). {curly brackets} = trained (the answer the model is graded on):

[<|im_start|>][system][\n][You][ are][ Dot][Net][ Office][ AI][,][ a][ helpful][ assistant][ for][ developers][ who][ work][ with][ C][#,][ .][NET][,][ ASP][.NET][ Core][,][ Angular][,][ SQL][,][ system][ design][ and][ AI][.][ Answer][ in][ simple][,][ correct][ English][.][ Start][ with][ a][ direct][ answer][,][ then][ give][ the][ key][ points][.][ Add][ a][ short][ code][ example][ only][ when][ it][ helps][.][<|im_end|>][\n][<|im_start|>][user][\n][What][ does][ the][ init][ accessor][ do][ on][ a][ C][#][ property][?][<|im_end|>][\n][<|im_start|>][assistant][\n]{An}{ `}{init}{`}{ accessor}{ lets}{ a}{ property}{ be}{ set}{ only}{ during}{ object}{ creation}{,}{ in}{ a}{ constructor}{ or}{ object}{ initializer}{,}{ and}{ makes}{ it}{ read}{-only}{ afterwards}{.\n\n}{-}{ It}{ gives}{ you}{ the}{ nice}{ object}{-initial}{izer}{ syntax}{ and}{ still}{ keeps}{ the}{ object}{ immutable}{.\n}{-}{ Trying}{ to}{ set}{ it}{ later}{ is}{ a}{ compile}{-time}{ error}{.\n}{-}{ Records}{ use}{ `}{init}{`}{ for}{ their}{ positional}{ properties}{.}{<|im_end|>}{\n}

158 tokens: 87 masked (system prompt + question + template), 71 trained (answer + end marker)

Wrote data/processed/sft_train.jsonl and sft_valid.jsonl, outputs/prepare_sft.txt and outputs/prepare_sft_example.txt
```

The chat template that the notebook saved (`qwen3_chat_template.jinja`) adds no thinking tags for this model, so every example splits at the generation prompt `<|im_start|>assistant`.
