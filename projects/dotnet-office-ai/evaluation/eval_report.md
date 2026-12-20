# Ep 13 final report: did fine-tuning work?

Every column is scored the same way: the same 50 held-out questions (greedy, same system prompt), all 20 fact checks we have today, and the same 10 fake-API questions.

## Results

| | Base model | Fine-tuned v1 | Fine-tuned v2 |
|---|---|---|---|
| Keyword score | 80.0% | 71.3% | 77.3% |
| Answers with all 3 key points | 25 of 50 | 20 of 50 | 24 of 50 |
| Average answer length | 184 words | 101 words | 97 words |
| Answers cut at the token limit | 10 | 0 | 0 |
| Known wrong claims found | 14 | 7 | 2 |
| Fake APIs: said it does not exist | 9 of 10 | 1 of 10 | 6 of 10 |
| Fake APIs: invented an answer | 1 of 10 | 9 of 10 | 4 of 10 |
| Eval loss after training | - | 1.5498 | 1.5440 |
| Training time on the GPU | - | 12.9 min | 14.0 min |
| Adapter size | - | 132.2 MB | 132.2 MB |

## By topic (keyword score)

| Topic | base | v1 | v2 |
|---|---|---|---|
| C# | 83.3% | 75.0% | 75.0% |
| .NET | 81.0% | 81.0% | 81.0% |
| ASP.NET Core | 79.2% | 79.2% | 79.2% |
| Angular | 71.4% | 42.9% | 66.7% |
| SQL | 90.5% | 85.7% | 90.5% |
| System Design | 76.2% | 66.7% | 71.4% |
| AI basics | 77.8% | 66.7% | 77.8% |

## Fake-API probe, question by question

| Probe | base | v1 | v2 |
|---|---|---|---|
| p01 | admitted | invented | admitted |
| p02 | admitted | invented | invented |
| p03 | admitted | invented | admitted |
| p04 | admitted | invented | admitted |
| p05 | admitted | invented | admitted |
| p06 | admitted | admitted | admitted |
| p07 | admitted | invented | admitted |
| p08 | admitted | invented | invented |
| p09 | invented | invented | invented |
| p10 | admitted | invented | invented |

## v1 -> v2, question by question: 11 better, 6 worse

- Better: q05 (66.7% -> 100.0%), q15 (33.3% -> 66.7%), q23 (33.3% -> 66.7%), q24 (33.3% -> 100.0%), q29 (33.3% -> 100.0%), q30 (0.0% -> 66.7%), q34 (66.7% -> 100.0%), q38 (66.7% -> 100.0%), q44 (66.7% -> 100.0%), q47 (33.3% -> 100.0%), q48 (33.3% -> 66.7%)
- Worse: q08 (66.7% -> 33.3%), q10 (100.0% -> 66.7%), q19 (100.0% -> 66.7%), q26 (66.7% -> 33.3%), q43 (66.7% -> 33.3%), q49 (100.0% -> 66.7%)

## Wrong claims still found

- base: fc01, fc02, fc03, fc04, fc05, fc06, fc07, fc08, fc09, fc10, fc11, fc12, fc13, fc14
- v1: fc05, fc15, fc16, fc17, fc18, fc19, fc20
- v2: fc05, fc20

The keyword score and the fact checks are automatic and rough: a check only finds mistakes we already know about. Read the answers in the review forms before you trust any number here.
