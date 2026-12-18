# Build Your Own LLM

Source code for the DotNet Office course **Build Your Own LLM from Scratch: GPT, Fine-Tuning & Chat App in Python** (working title).

The course has 17 videos. Together they build two projects:

- **Project 1, MiniGPT**: a small GPT-style language model written from scratch in PyTorch and trained from random weights. No pretrained weights are used.
- **Project 2, DotNet Office AI**: an open-weight model fine-tuned with LoRA and QLoRA on an original .NET and software Q&A dataset, served through a FastAPI streaming API with an Angular chat app.

Neither model is a match for large commercial assistants. Every project video ends with what the model cannot do.

## Prerequisites

This course does not teach these, so please learn them first:

- Python basics: variables, loops, functions, classes, lists and dicts, pip, virtual environments
- Basic Git
- Basic TypeScript (only for the Angular chat app videos)

## Quick start

```bash
git clone https://github.com/theDotNetOffice/Build-Your-Own-LLM.git
cd Build-Your-Own-LLM
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python lessons/ep01-what-we-build/check_env.py
pytest
```

Python 3.12 or 3.13 is required. Package versions are pinned in `requirements.txt` and stay the same for the whole course. If you have an NVIDIA GPU on Windows, install the CUDA build of `torch==2.16.0` from the [PyTorch install selector](https://pytorch.org/get-started/locally/) before running `pip install -r requirements.txt`.

## Repository layout

| Folder | What is in it |
|---|---|
| `lessons/` | One folder per lesson video (Ep 1 to Ep 7, and Ep 17), each with code, tests, `README.md`, `expected-output.md`, `quiz.md` and `quiz-answers.md` |
| `projects/minigpt/` | Project 1 (Ep 8 and Ep 9), plus LoRA and QLoRA added by hand in Ep 10 |
| `projects/dotnet-office-ai/` | Project 2 (Ep 11 to Ep 13) |
| `chat-app/` | FastAPI backend, Angular frontend and Docker files (Ep 14 to Ep 16) |
| `quizzes/`, `assignments/` | Section quizzes, final exam and project assignments |
| `tests/` | Repository-wide checks |

See [COURSE_CURRICULUM.md](COURSE_CURRICULUM.md) for the video list and [HARDWARE_REQUIREMENTS.md](HARDWARE_REQUIREMENTS.md) for what each video needs.

## Data and licences

Code is under the MIT licence ([LICENSE](LICENSE)). Datasets and model weights are never committed to this repository; scripts download them. See [TRAINING_DATA_POLICY.md](TRAINING_DATA_POLICY.md) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
