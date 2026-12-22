# Hardware requirements

Every video shows its hardware tag at the start. Run `python lessons/ep01-what-we-build/check_env.py` to see which tags your machine is ready for.

| Tag | What you need | Videos |
|---|---|---|
| **CPU** | Any laptop or desktop with Python 3.12 or 3.13, 8 GB RAM, about 10 GB free disk | 1 to 8, 10, 12, 15, most of 17 |
| **Colab** | A free Google Colab T4 GPU (16 GB). Free GPU time is not guaranteed; Kaggle notebooks are the backup | 9, 11, 13, 14, parts of 17 |
| **GPU16** | An NVIDIA GPU with 16 GB or more, or a paid Colab or cloud GPU | 13 (optional larger runs), 14, 16 |

## Disk space

| What | Approximate size |
|---|---|
| Python packages from `requirements.txt` | 3 to 6 GB (the CUDA build of PyTorch is the largest part) |
| TinyStories dataset and tokenized files (Ep 8, Ep 9) | 3 to 5 GB |
| Qwen3-4B-Instruct base model (Ep 11 to Ep 14) | about 8 GB |
| LoRA adapter (Ep 13) | tens of MB |
| Angular chat app packages, `npm install` (Ep 15) | about 450 MB; needs Node.js 22.22.3 or newer |

## Training time (targets, confirmed in each video's README after a real run)

| Run | Hardware | Target time |
|---|---|---|
| MiniGPT-S (20 to 30M parameters) | Colab T4 | 1 to 2 hours |
| MiniGPT-M (about 85M parameters, optional) | GPU16 | several hours |
| QLoRA fine-tune of Qwen3-4B-Instruct | Colab T4 | confirmed in Ep 13 |

No video asks you to pay for a GPU. Ep 16 shows a paid rented GPU as an optional demo.
