# Ep 13: expected output

Every number below comes from a real run. The tests ran on a CPU (Python 3.13, the pinned packages). The training and evaluation ran on Google Colab with a free Tesla T4 (15.6 GB, fp16), 19 and 20 Dec 2026: Run 1 with `notebooks/ep13_finetune_and_compare.ipynb` (adapter v1) and Run 2 with `notebooks/ep13_run2_fix_retrain.ipynb` (adapter v2, after adding the 35 pairs in `data/fixes/`). The saved answers of both runs are in `evaluation/results/`.

## 1. `pytest` (CPU, no download)

The Ep 13 tests build a tiny Qwen3 model and run the whole path offline: the trainable parameter count against the formula r x (in + out), a short TRL run, the adapter switched off equals the base model, merged equals unmerged, the fact checks, the fake-API judge, the data fix (train only, validation unchanged) and `final_report.py` on the real v1 results.

## 2. Run 1: `python finetune.py --name v1` (Colab T4)

```
1. Training data (from Ep 12)
   train     : 564 examples, 125,115 tokens, 75,538 answer tokens trained on, longest 291
   validation: 63 examples, 13,725 tokens, 8,251 answer tokens trained on, longest 268

2. Load the base model
   GPU: Tesla T4, 15.6 GB, compute capability 7.5 -> float16
   loaded in 110 s, GPU memory used by the 4-bit weights: 2.68 GB

3. Add LoRA adapters (PEFT)
   rank r = 16, alpha = 32 (scale alpha / r = 2), dropout = 0.05
   target modules: down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj
   example layer -> q_proj: base weight 4096 x 2560 (frozen), A (16, 2560), B (4096, 16)
   trainable parameters: 33,030,144 of 4,055,498,240 (0.81%)

4. Before training
   eval loss on the validation split, before any training: 3.2908 (perplexity 26.87)

5. Train (TRL SFTTrainer): 2 epochs, 4 x 4 = 16 examples per step, about 36 steps per epoch, learning rate 0.0002 (cosine, 4 warmup steps)
   step   2: training loss 3.1810
   step   4: training loss 2.6582
   step   6: training loss 2.0583
   step   8: training loss 1.8253   eval loss 1.8636
   step  10: training loss 1.9408
   step  12: training loss 1.7296
   step  14: training loss 1.7012
   step  16: training loss 1.7180   eval loss 1.6826
   step  18: training loss 1.5838
   step  20: training loss 1.5966
   step  22: training loss 1.6758
   step  24: training loss 1.5333   eval loss 1.6181
   step  26: training loss 1.6091
   step  28: training loss 1.6973
   step  30: training loss 1.5244
   step  32: training loss 1.5654   eval loss 1.5841
   step  34: training loss 1.6739
   step  36: training loss 1.6536
   step  38: training loss 1.4788
   step  40: training loss 1.3830   eval loss 1.5650
   step  42: training loss 1.3830
   step  44: training loss 1.3776
   step  46: training loss 1.5078
   step  48: training loss 1.4440   eval loss 1.5552
   step  50: training loss 1.3819
   step  52: training loss 1.4394
   step  54: training loss 1.3966
   step  56: training loss 1.3544   eval loss 1.5521
   step  58: training loss 1.3094
   step  60: training loss 1.4271
   step  62: training loss 1.3936
   step  64: training loss 1.2067   eval loss 1.5509
   step  66: training loss 1.2932
   step  68: training loss 1.3661
   step  70: training loss 1.2953
   step  72: training loss 1.4212   eval loss 1.5498
   steps: 72, time: 12.9 min, average training loss: 1.6051
   eval loss: 3.2908 before -> 1.5498 after (perplexity 26.87 -> 4.71); lowest 1.5498 at step 72
   peak GPU memory during training: 4.64 GB

6. Save the adapter
   v1/README.md                        0.0 MB
   v1/adapter_config.json              0.0 MB
   v1/adapter_model.safetensors      132.2 MB
   total 132.2 MB; the base model in 16 bits is about 8.1 GB (61 times bigger)

7. First look: adapter off (base) vs on (fine-tuned), greedy, max 200 new tokens
   Q: In one sentence, what is ASP.NET Core?
   BEFORE (79 words):
     | ASP.NET Core is a high-performance, cross-platform framework for building modern, cloud-ready web applications with C#.
     | 
     | Key points:
     | - Built for speed and scalability
     | - Runs on Windows, Linux, and macOS
     | - Supports both web and API applications
     | - Fully open-source and part of the .NET ecosystem
     | 
     | Example use case:
     | ```csharp
     | // Simple ASP.NET Core controller
     | [ApiController]
     | [Route("api/[controller]")]
     | public class ValuesController : ControllerBase
     | {
     |     [HttpGet]
     |     public IActionResult Get() => Ok(new { message = "Hello from ASP.NET Core!" });
     | }
     | ```
   AFTER (89 words):
     | ASP.NET Core is a cross-platform, high-performance framework for building modern web apps and services in C# and F#.
     | 
     | - It runs on Windows, Linux and macOS, and supports containers and serverless.
     | - It is modular, so you only add the parts you need, such as SignalR, Identity, gRPC or SignalR.
     | - It uses dependency injection, configuration, logging and built-in HTTPS by default.
     | - It is the foundation for ASP.NET Core Web API, Razor Pages and Razor Class Library.
     | 
     | The framework is open source and released under the MIT license.

   Q: Explain the difference between a process and a thread to a junior developer.
   BEFORE (148 words):
     | **Direct Answer:**  
     | A **process** is an independent program or application running on the system (like a browser or a calculator). A **thread** is a single unit of execution *within* a process — it's like a worker inside that program.
     | 
     | ---
     | 
     | **Key Differences:**
     | 
     | | Feature               | Process                          | Thread                          |
     | |----------------------|----------------------------------|---------------------------------|
     | | Resource Usage       | Uses its own memory and resources | Shares memory with other threads in the same process |
     | | Performance          | Heavier, slower to create       | Lighter, faster to create and switch |
     | | Isolation            | Fully isolated from other processes | Can crash or affect other threads in same process |
     | | Example              | Chrome browser                  | A single tab or background task in Chrome |
     | 
     | ---
     | 
     | **Simple Analogy:**  
     | Think of a process as a **car**. Each car has its own engine, fuel, and space.  
     | A thread is like a **driver inside that car**
   AFTER (101 words):
     | A process is an independent program with its own memory space, while a thread is a lightweight unit of work inside that process.
     | 
     | - One process can have many threads, and threads share the process's memory and files.
     | - Threads are cheaper to create and stop than processes, so many web servers use many threads per process.
     | - Threads can block each other, so long-running work such as file I/O or database calls should run on a separate thread pool.
     | - In .NET, `Task.Run` creates a thread pool thread, and `Task.Factory.StartNew` lets you choose the thread pool or a single thread.

Total time: 16.5 min
```

`compare_eval.py --name v1` took 11.6 minutes: keyword score 80.0% -> 71.3%, average answer 184 -> 101 words, 0 answers cut at the token limit (10 before), 16.9 -> 16.5 tokens/s with the adapter merged. The full report is `evaluation/results/v1/eval_report_v1.md`.

Two numbers in that Colab report changed later, and the final report below uses the corrected ones:

- **Fake-API probe:** the Colab report says the base model admitted 6 of 10. Reading all 20 answers by hand showed it admitted 9: three answers wrote "There is **no** ..." or "Angular does **not** have an ...", which the first phrase test missed. The judge was fixed (commit f1b3739) and `final_report.py` re-scores the saved answers.
- **Fact checks:** reading v1's answers found 6 new wrong claims (fc15 to fc20, `"found_in": "v1"`). With all 20 checks, v1 makes 7 known wrong claims, not 1.

## 3. Run 2: `python finetune.py --name v2` (Colab T4)

The same settings; only the data changed (`data/build_dataset.py --fixes`: 599 training examples, the same 63 validation examples).

```
1. Training data (from Ep 12)
   train     : 599 examples, 132,023 tokens, 79,313 answer tokens trained on, longest 291
   validation: 63 examples, 13,725 tokens, 8,251 answer tokens trained on, longest 268

2. Load the base model
   GPU: Tesla T4, 15.6 GB, compute capability 7.5 -> float16
   loaded in 134 s, GPU memory used by the 4-bit weights: 2.68 GB

3. Add LoRA adapters (PEFT)
   rank r = 16, alpha = 32 (scale alpha / r = 2), dropout = 0.05
   target modules: down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj
   example layer -> q_proj: base weight 4096 x 2560 (frozen), A (16, 2560), B (4096, 16)
   trainable parameters: 33,030,144 of 4,055,498,240 (0.81%)

4. Before training
   eval loss on the validation split, before any training: 3.2908 (perplexity 26.87)

5. Train (TRL SFTTrainer): 2 epochs, 4 x 4 = 16 examples per step, about 38 steps per epoch, learning rate 0.0002 (cosine, 4 warmup steps)
   step   8: training loss 1.9062   eval loss 1.8630
   step  16: training loss 1.6257   eval loss 1.6853
   step  24: training loss 1.6495   eval loss 1.6162
   step  32: training loss 1.6365   eval loss 1.5846
   step  40: training loss 1.4055   eval loss 1.5608
   step  48: training loss 1.4350   eval loss 1.5521
   step  56: training loss 1.3529   eval loss 1.5482
   step  64: training loss 1.2788   eval loss 1.5457
   step  72: training loss 1.3934   eval loss 1.5440
   step  76: training loss 1.3768   eval loss 1.5440
   eval loss: 3.2908 before -> 1.5440 after (perplexity 26.87 -> 4.68); lowest 1.5440 at step 76
   peak GPU memory during training: 4.64 GB

6. Save the adapter
   v2/README.md                        0.0 MB
   v2/adapter_config.json              0.0 MB
   v2/adapter_model.safetensors      132.2 MB
   total 132.2 MB; the base model in 16 bits is about 8.1 GB (61 times bigger)

7. First look: adapter off (base) vs on (fine-tuned), greedy, max 200 new tokens
   Q: In one sentence, what is ASP.NET Core?
   BEFORE (79 words):
     | ASP.NET Core is a high-performance, cross-platform framework for building modern, cloud-ready web applications with C#.
     | 
     | Key points:
     | - Built for speed and scalability
     | - Runs on Windows, Linux, and macOS
     | - Supports both web and API applications
     | - Fully open-source and part of the .NET ecosystem
     | 
     | Example use case:
     | ```csharp
     | // Simple ASP.NET Core controller
     | [ApiController]
     | [Route("api/[controller]")]
     | public class ValuesController : ControllerBase
     | {
     |     [HttpGet]
     |     public IActionResult Get() => Ok(new { message = "Hello from ASP.NET Core!" });
     | }
     | ```
   AFTER (81 words):
     | ASP.NET Core is a cross-platform, high-performance framework for building modern web apps and services in C# and F#.
     | 
     | - It runs on Windows, Linux and macOS, and is the foundation of ASP.NET Core Web API and ASP.NET Core MVC.
     | - It is modular, so you add only the parts you need, such as authentication, caching and web sockets.
     | - It is the default choice for new .NET projects, and it is the only framework that supports .NET 8 and .NET 9.

   Q: Explain the difference between a process and a thread to a junior developer.
   BEFORE (148 words):
     | **Direct Answer:**  
     | A **process** is an independent program or application running on the system (like a browser or a calculator). A **thread** is a single unit of execution *within* a process — it's like a worker inside that program.
     | 
     | ---
     | 
     | **Key Differences:**
     | 
     | | Feature               | Process                          | Thread                          |
     | |----------------------|----------------------------------|---------------------------------|
     | | Resource Usage       | Uses its own memory and resources | Shares memory with other threads in the same process |
     | | Performance          | Heavier, slower to create       | Lighter, faster to create and switch |
     | | Isolation            | Fully isolated from other processes | Can crash or affect other threads in same process |
     | | Example              | Chrome browser                  | A single tab or background task in Chrome |
     | 
     | ---
     | 
     | **Simple Analogy:**  
     | Think of a process as a **car**. Each car has its own engine, fuel, and space.  
     | A thread is like a **driver inside that car**
   AFTER (100 words):
     | A process is an independent program, while a thread is a single unit of work inside that process.
     | 
     | - One process can have many threads, and threads share the process's memory and files.
     | - Threads are cheap to create and stop, so many small threads can do many small jobs.
     | - Threads can block each other, so a slow database call can freeze the whole process.
     | - A thread pool is a common way to reuse threads instead of creating many.
     | 
     | In .NET, `Task` is the modern way to represent work, and `Task.Run` starts it on a thread pool thread.

Total time: 18.1 min
```

## 4. `python final_report.py --runs v1 v2`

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

## 5. What reading the answers adds

The automatic numbers are a start, not a verdict. Reading the answers found what they miss:

- Two of v2's six "admitted" probe answers then invent something else: a `@Cached()` decorator "from @angular/cdk", and an `OPTION (FASTEST)` hint (the base model also mentioned that hint once).
- v2 still makes new wrong claims that no check knows yet, for example an Angular `writable()` signal function, and that `Access-Control-Allow-Credentials` "disables the preflight check".
- In the first look, v1 said `Task.Run` "creates" a thread pool thread (it queues work to the thread pool) and named SignalR twice in one list; v2 said ASP.NET Core is "the only framework that supports .NET 8 and .NET 9".

**Conclusion used in the video:** v2 answers in the DotNet Office style (about half the length, none cut off), its keyword score is close to the base model's, and it makes the fewest known wrong claims. It still invents fake APIs more often than the base model (4 of 10 against 1 of 10). Fine-tuning on about 600 examples changes style and habits; it does not add knowledge, and it can damage good habits.
