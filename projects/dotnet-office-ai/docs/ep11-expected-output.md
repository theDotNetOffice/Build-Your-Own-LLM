# Ep 11: expected output

Every number below comes from a real run. Sections 1 and 2 ran on a CPU (18 Dec 2026, Python 3.13, the pinned packages). Section 3 comes from the Google Colab run of `notebooks/ep11_hf_baseline.ipynb` on a Tesla T4 (19 Dec 2026).

## 1. `python pick_model.py` (offline, facts from the model cards)

```
Ep 11: pick an open-weight model by licence, size and GPU memory
GPU budget: 15 GB usable (free Colab T4)
Memory rule of thumb: weights x 1.2 + 1 GB.  Bytes per parameter: fp16/bf16 2, 8-bit 1, 4-bit 0.6

Facts from: model cards, checked 18 Dec 2026

Model                               Params Licence     Gated   16-bit  4-bit  Result
------------------------------------------------------------------------------------
Qwen/Qwen3-4B-Instruct-2507           4.0B apache-2.0  no       10.6G   3.9G  PASS
microsoft/Phi-4-mini-instruct         3.8B mit         no       10.1G   3.7G  PASS
HuggingFaceTB/SmolLM3-3B              3.0B apache-2.0  no        8.2G   3.2G  PASS
Qwen/Qwen3-8B                         8.2B apache-2.0  no       20.7G   6.9G  no: fits only in 8-bit
meta-llama/Llama-3.2-3B-Instruct      3.2B llama3.2    yes       8.7G   3.3G  no: licence 'llama3.2' has extra conditions; gated download
google/gemma-3-4b-it                  4.0B gemma       yes      10.6G   3.9G  no: licence 'gemma' has extra conditions; gated download

Notes from the model cards:
  Qwen/Qwen3-4B-Instruct-2507: instruct model, no thinking mode, 262,144-token context
  microsoft/Phi-4-mini-instruct: 128K-token context
  HuggingFaceTB/SmolLM3-3B: 64K-token context
  Qwen/Qwen3-8B: thinking mode is on by default
  meta-llama/Llama-3.2-3B-Instruct: community licence: 'Built with Llama', model names must start with Llama
  google/gemma-3-4b-it: Gemma terms; also reads images

3 of 6 models pass all three checks: Qwen/Qwen3-4B-Instruct-2507, microsoft/Phi-4-mini-instruct, HuggingFaceTB/SmolLM3-3B
Our choice: Qwen/Qwen3-4B-Instruct-2507. It is the largest model that passes, it still runs in
16 bits on a T4 (10.6 GB of 15 GB), it answers directly with no thinking mode,
and its licence lets us fine-tune it and share the result.
```

`--online` reads the same facts live from the Hub, so the parameter counts become exact (for example 4.02B instead of 4.0B). The results stay the same.

## 2. `pytest` (CPU, no download)

```
11 passed   (projects/dotnet-office-ai/tests/test_ep11_hf.py, a few seconds)
```

The tests build a tiny Qwen3 model (2 layers, random weights) and a word-level tokenizer with a ChatML chat template, then run the real code: load, chat template, greedy and sampled generation with timing, and `baseline_eval.py` on 3 questions. They also check that every reference answer in the test set covers its own three key points.

## 3. Google Colab run (Tesla T4, 19 Dec 2026)

The real run of `notebooks/ep11_hf_baseline.ipynb` on a free Colab T4 (fp16). Colab's own torch build was used (2.14.1+cu130); every other package was the pinned version.

### `python pick_model.py --online`

Same result as offline. The live Hub counts are exact, so Phi-4-mini needs 10.2 GB, SmolLM3 has 3.1B parameters and Gemma 3 4B has 4.3B (its count includes the image part).

### `python hf_inference.py`

The first load took 364.0 s because it downloaded about 8 GB; a second load from the cache took 36.2 s.

```
Ep 11: Hugging Face inference with Qwen/Qwen3-4B-Instruct-2507

1. Libraries
   torch            2.14.1+cu130
   transformers     5.27.1
   tokenizers       0.23.3
   huggingface-hub  2.8.0
   datasets         5.2.0
   accelerate       1.16.0
   peft             0.22.0
   bitsandbytes     0.51.0
   GPU: Tesla T4, 15.6 GB

2. Licence on the Hub
   licence: apache-2.0   gated: False

3 and 4. Load the tokenizer and the model

Fetching 3 files:  33%|███▎      | 1/3 [00:01<00:03,  1.58s/it]
Fetching 3 files:  67%|██████▋   | 2/3 [04:16<02:30, 150.58s/it]
Fetching 3 files: 100%|██████████| 3/3 [05:20<00:00, 111.08s/it]
Fetching 3 files: 100%|██████████| 3/3 [05:20<00:00, 106.85s/it]

Loading weights:   0%|          | 1/398 [00:03<24:44,  3.74s/it]
   device: cuda   precision: fp16   load time: 364.0 s
   parameters: 4,022,468,096   context length: 262,144
   GPU memory used by the weights: 8.10 GB
   tokenizer: Qwen2Tokenizer, vocabulary 151,669 tokens
   'DotNet Office explains ASP.NET Core dependency injection.' -> 10 tokens:
   Dot | Net |  Office |  explains |  ASP | .NET |  Core |  dependency |  injection | .
   first forward pass: all outputs finite

5. The chat template
   messages = [system: the DotNet Office system prompt, user: "In one sentence, what is ASP.NET Core?"]
   becomes this text (the model only ever sees text):
   | <|im_start|>system
   | You are DotNet Office AI, a helpful assistant for developers who work with C#, .NET, ASP.NET Core, Angular, SQL, system design and AI. Answer in simple, correct English. Start with a direct answer, then give the key points. Add a short code example only when it helps.<|im_end|>
   | <|im_start|>user
   | In one sentence, what is ASP.NET Core?<|im_end|>
   | <|im_start|>assistant

6. Greedy answers (max 256 new tokens)
   Q: In one sentence, what is ASP.NET Core?
   A: ASP.NET Core is a free, open-source, cross-platform framework for building modern, high-performance web applications and APIs using C#.
   A: 
   A: Key points:
   A: - Built for performance and scalability
   A: - Runs on Windows, macOS, and Linux
   A: - Supports both web apps and APIs
   A: - Uses C# and can integrate with Angular, React, or other front-end frameworks
   A: - Fully open-source and maintained by Microsoft
   A: 
   A: Example (simple web app setup):
   A: ```csharp
   A: var builder = WebApplication.CreateBuilder(args);
   A: builder.Services.AddControllers();
   A: var app = builder.Build();
   A: app.UseRouting();
   A: app.UseEndpoints(endpoints => endpoints.MapControllers());
   A: app.Run();
   A: ```
   [85 prompt tokens, 132 new tokens, first token after 0.16 s, 17.7 tokens/s, ended by itself]

   Q: Write a C# method that returns the largest number in a List<int>.
   A: **Direct answer:**  
   A: Here's a simple C# method that returns the largest number in a `List<int>`:
   A: 
   A: ```csharp
   A: public static int GetLargestNumber(List<int> numbers)
   A: {
   A:     if (numbers == null || numbers.Count == 0)
   A:         throw new ArgumentException("List cannot be null or empty.");
   A: 
   A:     return numbers.Max();
   A: }
   A: ```
   A: 
   A: **Key points:**
   A: - Uses `List<int>.Max()` for efficiency and clarity.
   A: - Includes null and empty list validation.
   A: - Throws an exception if the list is invalid to prevent runtime errors.
   A: 
   A: **Note:** This method assumes the list contains at least one integer. For a more robust version, you could return `int.MinValue` or `null` instead of throwing.
   [90 prompt tokens, 150 new tokens, first token after 0.06 s, 16.4 tokens/s, ended by itself]

   Q: Explain the difference between a process and a thread to a junior developer.
   A: **Direct Answer:**  
   A: A **process** is an instance of a running program (like a web browser or a calculator), while a **thread** is a single sequence of execution within that process. Think of a process as a room, and threads as different people working inside that room.
   A: 
   A: ---
   A: 
   A: **Key Points:**
   A: 
   A: - **Process**:  
   A:   - A process has its own memory space, resources, and identity.  
   A:   - It starts when you launch an app (e.g., opening Chrome).  
   A:   - One process can have many threads.  
   A:   - Processes are isolated from each other — if one crashes, others stay safe.
   A: 
   A: - **Thread**:  
   A:   - A thread is a path of execution within a process.  
   A:   - Threads share the same memory and resources as the process.  
   A:   - Multiple threads in one process can run at the same time (concurrently), making apps feel responsive.  
   A:   - Threads are lightweight compared to processes — creating and switching between them is faster.
   A: 
   A: **Example:**  
   A: When you open a web browser (process), it might have:  
   A: - One thread for loading the homepage  
   A: - Another thread for handling user input (like clicking buttons)  
   A: - Another for downloading images  
   A: 
   A: All these threads work together in the same browser
   [90 prompt tokens, 256 new tokens, first token after 0.07 s, 16.9 tokens/s, cut at the token limit]

7. Sampled answer (temperature 0.7, top-p 0.8, top-k 20, seed 1234)
   Q: In one sentence, what is ASP.NET Core?
   A: ASP.NET Core is a free, open-source, cross-platform framework for building modern, high-performance web applications and APIs using C#.
   A: 
   A: Key points:
   A: - Built for modern web development (web apps, APIs, microservices)
   A: - Cross-platform (runs on Windows, macOS, Linux)
   A: - High performance and low overhead
   A: - Uses C# and supports Razor Pages, MVC, and Blazor
   A: - Designed for scalability and cloud deployment
   A: 
   A: Example:
   A: ```csharp
   A: // Simple ASP.NET Core API controller
   A: [ApiController]
   A: [Route("api/[controller]")]
   A: public class ValuesController : ControllerBase
   A: {
   A:     [HttpGet]
   A:     public IActionResult Get() => Ok(new { message = "Hello from ASP.NET Core!" });
   A: }
   A: ```
   [145 new tokens, 16.0 tokens/s]

Average greedy speed: 17.0 tokens per second on Tesla T4 (fp16)
Peak GPU memory: 8.16 GB
```

### `python baseline_eval.py`

#### Baseline test: Qwen/Qwen3-4B-Instruct-2507

- Questions: 50 held-out questions (never used for training)
- Settings: greedy, max 384 new tokens, the DotNet Office system prompt
- Hardware: Tesla T4, fp16
- Total time: 14.1 minutes

#### Scores

- Keyword score: **80.0%** of key points covered
- Answers with all 3 key points: 25 of 50
- Average answer: 184 words, 286 tokens
- Answers cut at the token limit: 10
- Speed: 16.9 tokens/s on average, first token after 0.09 s

| Topic | Keyword score |
|---|---|
| C# | 83.3% |
| .NET | 81.0% |
| ASP.NET Core | 79.2% |
| Angular | 71.4% |
| SQL | 90.5% |
| System Design | 76.2% |
| AI basics | 77.8% |

#### Answers that missed key points

- q03 (C#): What is the difference between IEnumerable<T> and IQueryable<T>? Missed: expression
- q04 (C#): What are nullable reference types in C#? Missed: warn
- q06 (C#): What is LINQ in C#? Missed: deferred
- q08 (C#): What is a record in C#? Missed: with expression
- q09 (.NET): What is the CLR in .NET? Missed: jit
- q12 (.NET): What is dependency injection in .NET? Missed: constructor
- q14 (.NET): What is NuGet? Missed: dotnet add package
- q15 (.NET): What is the difference between a Task and a Thread in .NET? Missed: operating system
- q16 (ASP.NET Core): What is middleware in ASP.NET Core? Missed: order
- q19 (ASP.NET Core): What is the difference between authentication and authorization in ASP.NET Core? Missed: [authorize]
- q20 (ASP.NET Core): What is a JWT and how is it used in ASP.NET Core? Missed: claim
- q21 (ASP.NET Core): How does configuration work in ASP.NET Core? Missed: override, ioptions
- q25 (Angular): What does providedIn: 'root' mean for an Angular service? Missed: tree-shak
- q26 (Angular): What are signals in Angular? Missed: computed
- q27 (Angular): What is the difference between an Observable and a Promise? Missed: lazy
- q28 (Angular): How do you call an HTTP API from Angular? Missed: observable
- q29 (Angular): How does routing work in Angular? Missed: router-outlet
- q30 (Angular): What are standalone components in Angular? Missed: default
- q32 (SQL): What is an index in SQL, and what does it cost? Missed: b-tree, scan
- q39 (System Design): What is the difference between horizontal and vertical scaling? Missed: bigger, load balancer
- q40 (System Design): What does a load balancer do? Missed: round robin, health check
- q43 (System Design): What is rate limiting in an API? Missed: token bucket
- q45 (AI basics): What is a token in a large language model? Missed: tokenizer, context
- q47 (AI basics): What is RAG (retrieval-augmented generation)? Missed: embedding
- q49 (AI basics): What does temperature control when an LLM generates text? Missed: probabilit

The keyword score is automatic and rough. Read the answers in the review form too.


All 50 answers are in `outputs/baseline_qwen3-4b-instruct-2507.jsonl` after you run it; Ep 13 compares against `outputs/baseline_qwen3-4b-instruct-2507_summary.json`.
