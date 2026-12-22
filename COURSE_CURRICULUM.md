# Course curriculum

Working title: **Build Your Own LLM from Scratch: GPT, Fine-Tuning & Chat App in Python** (draft).

17 videos of 25 to 40 minutes each. On Udemy each video is split into 3 to 5 lectures at its chapter points.

Hardware tags: **CPU** = any laptop. **Colab** = free Google Colab T4 GPU (Kaggle as the backup). **GPU16** = a GPU with 16 GB or more.

## Part A: Foundations

| Ep | Title | Code folder | Hardware |
|---|---|---|---|
| 1 | Build Your Own LLM: What We Build and How LLMs Really Work | `lessons/ep01-what-we-build/` | CPU |
| 2 | The Maths Behind LLMs (Only What You Need) | `lessons/ep02-math-basics/` | CPU |
| 3 | PyTorch and Neural Networks: Train Your First Model | `lessons/ep03-pytorch-first-model/` | CPU |

## Part B: Modern NLP, the parts an LLM is made of

| Ep | Title | Code folder | Hardware |
|---|---|---|---|
| 4 | Tokenization: Build Your Own BPE Tokenizer | `lessons/ep04-tokenization-bpe/` | CPU |
| 5 | Embeddings and Next-Token Prediction: Our First Language Model | `lessons/ep05-embeddings-first-lm/` | CPU |
| 6 | Attention Explained and Coded: Query, Key, Value, Causal Mask | `lessons/ep06-attention/` | CPU |
| 7 | The Transformer and GPT Architecture (and Where BERT Fits) | `lessons/ep07-transformer-gpt/` | CPU |

## Part C: Project 1, MiniGPT from scratch

| Ep | Title | Code folder | Hardware |
|---|---|---|---|
| 8 | MiniGPT Part 1: Dataset, Data Pipeline and Model | `projects/minigpt/` | CPU |
| 9 | MiniGPT Part 2: Train, Generate, Evaluate | `projects/minigpt/` | Colab |

## Part D: Project 2, DotNet Office AI

| Ep | Title | Code folder | Hardware |
|---|---|---|---|
| 10 | From Base Model to Assistant: SFT, RLHF, LoRA and QLoRA | `projects/minigpt/` (LoRA and QLoRA by hand) | CPU |
| 11 | Hugging Face Ecosystem: Pick, Load and Run an Open-Weight Model | `projects/dotnet-office-ai/` | Colab |
| 12 | Build an Original Instruction Dataset | `projects/dotnet-office-ai/` | CPU |
| 13 | Fine-Tune with LoRA and QLoRA, Then Prove It Worked | `projects/dotnet-office-ai/` | Colab / GPU16 |

## Part E: Your own API, chat app and going live

| Ep | Title | Code folder | Hardware |
|---|---|---|---|
| 14 | Your Own LLM API with FastAPI: Real-Time Streaming | `chat-app/backend/` | Colab / GPU16 |
| 15 | Build the Chat App in Angular | `chat-app/frontend/` | CPU |
| 16 | Go Live: Fast Inference, Docker, Security and Real Users | `projects/minigpt/kv_cache.py`, `chat-app/` (`docker/`, `serve_vllm.sh`, `load_test.py`, `cost_calc.py`) | CPU + Colab (a paid GPU is optional) |

## Part F: Interview preparation

| Ep | Title | Code folder | Hardware |
|---|---|---|---|
| 17 | LLM Interview Questions, Answered Live with Code | `lessons/ep17-interview-questions/` | CPU (Q12, Q14, Q15: Colab) |

Each section ends with a 10-question quiz. There is a 40-question final exam and one assignment for each project part (C, D and E).
