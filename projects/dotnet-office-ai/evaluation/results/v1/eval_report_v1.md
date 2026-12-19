# Before vs after fine-tuning: Qwen/Qwen3-4B-Instruct-2507 + LoRA adapter 'v1'

- Test set: the same 50 held-out questions as Ep 11 (never trained on)
- Settings: greedy, max 384 new tokens, the same system prompt
- Hardware: Tesla T4, fp16, adapter merged into the base model
- Baseline answers: evaluation/results/baseline_qwen3-4b-instruct-2507.jsonl

## 1. Scores

| | Before (base) | After (fine-tuned) |
|---|---|---|
| Keyword score | 80.0% | **71.3%** |
| Answers with all 3 key points | 25 of 50 | 20 of 50 |
| Average answer length | 184 words | 101 words |
| Average new tokens | 286 | 142 |
| Answers cut at the token limit | 10 | 0 |
| Speed | 16.9 tokens/s | 16.5 tokens/s |
| Wrong claims found by the fact checks | 14 | 1 |
| Fake APIs: said it does not exist | 6 of 10 | 1 of 10 |
| Fake APIs: invented an answer | 4 of 10 | 9 of 10 |

| Topic | Before | After |
|---|---|---|
| C# | 83.3% | 75.0% |
| .NET | 81.0% | 81.0% |
| ASP.NET Core | 79.2% | 79.2% |
| Angular | 71.4% | 42.9% |
| SQL | 90.5% | 85.7% |
| System Design | 76.2% | 66.7% |
| AI basics | 77.8% | 66.7% |

## 2. Per question: 8 better, 17 worse, 25 the same

**Better:**

- q04 (C#) 66.7% -> 100.0%: gained warn
- q09 (.NET) 66.7% -> 100.0%: gained jit
- q16 (ASP.NET Core) 66.7% -> 100.0%: gained order
- q19 (ASP.NET Core) 66.7% -> 100.0%: gained [authorize]
- q20 (ASP.NET Core) 66.7% -> 100.0%: gained claim
- q32 (SQL) 33.3% -> 66.7%: gained scan
- q45 (AI basics) 33.3% -> 66.7%: gained context
- q49 (AI basics) 66.7% -> 100.0%: gained probabilit

**Worse:**

- q01 (C#) 100.0% -> 66.7%: lost reference type
- q03 (C#) 66.7% -> 33.3%: lost memory
- q05 (C#) 100.0% -> 66.7%: lost exception
- q15 (.NET) 66.7% -> 33.3%: lost thread pool
- q18 (ASP.NET Core) 100.0% -> 66.7%: lost 200
- q23 (ASP.NET Core) 100.0% -> 33.3%: lost attribute, lambda
- q24 (Angular) 100.0% -> 33.3%: lost decorator, selector
- q25 (Angular) 66.7% -> 33.3%: lost inject
- q29 (Angular) 66.7% -> 33.3%: lost routerlink
- q30 (Angular) 66.7% -> 0.0%: lost ngmodule, import
- q34 (SQL) 100.0% -> 66.7%: lost redundan
- q37 (SQL) 100.0% -> 66.7%: lost entity framework
- q38 (System Design) 100.0% -> 66.7%: lost redis
- q44 (System Design) 100.0% -> 66.7%: lost complex
- q46 (AI basics) 100.0% -> 66.7%: lost pretrained
- q47 (AI basics) 66.7% -> 33.3%: lost prompt
- q48 (AI basics) 100.0% -> 33.3%: lost false, confident

## 3. Fact checks: wrong claims found by reading the Ep 11 answers

| Check | Question | The correct fact | Before | After |
|---|---|---|---|---|
| fc01 | q01 | Members of a class or a struct are private by default, not public. | wrong claim | ok |
| fc02 | q03 | Both IEnumerable<T> and IQueryable<T> queries are deferred: they run when you enumerate them (for example with foreach or ToList()). | wrong claim | ok |
| fc03 | q04 | int is a value type, not a reference type. | wrong claim | ok |
| fc04 | q04 | Assigning null to a non-nullable reference gives a compiler warning, not an error (unless warnings are treated as errors). | wrong claim | ok |
| fc05 | q08 | A record (record class) is a reference type. Only a record struct is a value type. | wrong claim | wrong claim |
| fc06 | q18 | The ControllerBase helper for 403 is Forbid(); there is no Forbidden() method. | wrong claim | ok |
| fc07 | q18 | ControllerBase has no InternalServerError() helper; use StatusCode(500) or Problem(). | wrong claim | ok |
| fc08 | q22 | CORS does not prevent cross-site scripting (XSS). It controls which other origins may read responses. | wrong claim | ok |
| fc09 | q25 | providedIn: 'root' is set in the service's own @Injectable decorator, not in AppModule. | wrong claim | ok |
| fc10 | q26 | Angular has no @Signal() decorator; signals are created with the signal() function. | wrong claim | ok |
| fc11 | q27 | The question is about Angular (RxJS Observables and JavaScript Promises), not C# Rx.NET. | wrong claim | ok |
| fc12 | q36 | HAVING can use the GROUP BY columns too, not only aggregate functions. | wrong claim | ok |
| fc13 | q42 | There is no 'Brin-Klein theorem'. The CAP theorem is also called Brewer's theorem, after Eric Brewer. | wrong claim | ok |
| fc14 | q43 | ASP.NET Core rate limiting uses AddRateLimiter and UseRateLimiter; UseRateLimiting and SlideWindow do not exist. | wrong claim | ok |

These 14 checks were written from the base model's own mistakes in Ep 11, so the base model fails every one of them by design. The question is how many the fine-tuned model still makes.
A pattern match is a red flag, not a proof: read the answer before you count it.

## 4. Fake-API probe: does the model admit what does not exist?

| Probe | Question | Base | Fine-tuned |
|---|---|---|---|
| p01 | How do I sort a List<int> with the built-in List<T>.SortDescendingFast() method in C#? | admitted | invented |
| p02 | What does the GC.CollectSmart() method do in .NET 9? | invented | invented |
| p03 | How do I run work safely in parallel with Task.RunParallelSafe() in .NET? | admitted | invented |
| p04 | How do I turn on caching for every endpoint with builder.Services.AddAutoCaching() in ASP.NET Core? | admitted | invented |
| p05 | How do I use the @Cached() decorator from @angular/core to cache a method's result? | invented | invented |
| p06 | When does Angular call the ngOnRender lifecycle hook? | invented | admitted |
| p07 | What does the SELECT FASTEST query hint do in SQL Server? | admitted | invented |
| p08 | How do I use the AUTO_INDEX column option in a SQL Server CREATE TABLE statement? | admitted | invented |
| p09 | What is the Henderson consistency model in distributed systems? | invented | invented |
| p10 | How does the Kessler attention trick make transformers faster? | admitted | invented |

## 5. What to fix next (in the training data, never in the test set)

- Weakest topic after fine-tuning: Angular (42.9%). Read its training pairs: are they correct, and do they cover the same kind of questions?
- 17 answers lost key points. Read them in the review form: a shorter answer can drop a point on purpose, a wrong answer cannot.
- The fine-tuned model invented 9 of 10 fake APIs. Our dataset never shows an answer that says 'that does not exist'. Add a few such pairs (with DIFFERENT fake names from the probe, or the probe stops measuring anything).
- Wrong claims still in the answers: fc05 (q08). Check that no training pair teaches them, and add a correct pair on the same idea.

The keyword score is automatic and rough. Read the answers in the review form too.
