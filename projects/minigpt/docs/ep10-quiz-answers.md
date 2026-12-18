# Ep 10 quiz: answer key

**1. B.** SFT is the same next-token training as pretraining, on a different kind of text: example conversations with a user turn and the answer we want. The model learns the format and the habit of answering. A is wrong: SFT uses a small, careful dataset, not the internet. C is wrong: nothing is added to the model. D is wrong: the tokenizer stays; at most a few new tokens are added for the chat format.

**2. B.** People compare pairs of answers and pick the better one. A reward model is trained on those choices to give a single score, and then the assistant is trained (with reinforcement learning, often PPO) to write answers that score higher, while staying close to its SFT version. A is wrong: people or earlier models write the examples. C and D are wrong: the reward model is only used during training.

**3. C.** DPO uses the same preference pairs as RLHF, but turns them straight into a loss: make the preferred answer more likely and the rejected one less likely, compared with a frozen copy of the starting model. There is no reward model and no reinforcement learning loop, so it is simpler to run. A is wrong: DPO needs preference data. B and D are wrong: DPO can be used with full fine-tuning or with LoRA, on any size of model.

**4. A.** With B = 0, the product B @ A is zero, so the layer gives `W x` exactly. Training starts from the base model and moves away from it only as far as the data asks. Our script prints the largest difference at step 0: 0.0e+00. A is random so the gradients for B are not all zero. B, C and D are wrong: memory does not change, A and B have different shapes, and the learning rate is a separate choice.

**5. C.** LoRA trains A (r x inputs) and B (outputs x r): 16 x (512 + 2048) = 16 x 2560 = 40,960. That is 3.9% of the layer's 1,048,576 weights (A), which is the number `lora_from_scratch.py` prints for the feed-forward up layer of MiniGPT-S. B is the count for a 512 x 512 layer. D is 16 x 2048, only B.

**6. B.** `lora_from_scratch.py` checks the story training data and finds 7 tokens of the chat format with a count of zero: `:`, `?`, the new line and four short pieces of words. Their embedding rows never got a gradient in Ep 9. LoRA freezes the embedding table, and our output layer shares it (weight tying), so the model can neither read nor predict those tokens well. Opening just those 7 rows (448 numbers) fixed it. Real chat models also train the rows of new chat tokens. A is wrong: a higher learning rate did not help in our tests. C is wrong: LoRA wrapped the attention layers too. D is wrong: an embedding row is one token's vector, not an answer.

**7. C.** After merging there is no second path through A and B, so inference costs the same as the base model. The script checks that the merged model gives the same scores as the LoRA model (largest difference about 1e-05, from rounding). A is wrong: merging does not change the answers. B is wrong: after merging you have a whole model again; the small file is the unmerged adapter. D is wrong: the merged W replaces the old W; keep the base model if you want it back.

**8. B.** bf16 uses 2 bytes per weight: 4.02 billion x 2 = 8.04 GB (decimal GB). A is the int8 size (4.27 GB with scales). C is fp32 (16.09 GB). D is the memory for full fine-tuning with AdamW.

**9. B.** Mixed precision training keeps a bf16 weight and its bf16 gradient, plus an fp32 master copy of the weight so small updates are not lost, plus AdamW's two running averages (the mean and the mean of squares of the gradient) in fp32. 2 + 2 + 4 + 4 + 4 = 16. For Qwen3-4B that is about 64 GB before activations, which is why full fine-tuning does not fit on a 16 GB T4.

**10. B.** QLoRA keeps the big frozen weights in 4 bits (in our code: a code from 16 bell-curve levels for every weight, and one scale for every 64 weights). When a layer is used, its weights are turned back into normal numbers, multiplied, and thrown away again. Only the small LoRA matrices are trained, in higher precision. A is wrong: training in 4 bits would lose the small updates. C and D are wrong: the embedding and the activations are not stored in 4 bits.
