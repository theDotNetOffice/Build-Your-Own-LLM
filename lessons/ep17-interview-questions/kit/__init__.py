"""Ep 17's small toolkit: the course code the 15 interview demos stand on.

  tokenizer/   our BPE tokenizer from Ep 4 (unchanged)
  model/       Ep 6's attention head and Ep 7's Transformer block (unchanged), and MiniGPT from Ep 7
               with two small additions: a causal on/off setting (Q5) and a KV cache (Q12)
  common.py    the team log data, training, the shared trained model and the report every demo writes
  server.py    a tiny chat API that streams real tokens from our MiniGPT (Q14 and Q15)
"""
