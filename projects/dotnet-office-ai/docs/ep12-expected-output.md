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

The real numbers with the Qwen3-4B-Instruct-2507 tokenizer are added here after the Colab run.
