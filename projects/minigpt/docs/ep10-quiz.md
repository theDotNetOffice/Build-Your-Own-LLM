# Ep 10 quiz: From Base Model to Assistant, SFT, RLHF, LoRA and QLoRA

10 questions. Choose one answer for each. The answer key is in `ep10-quiz-answers.md`.

**1. What does supervised fine-tuning (SFT) change about a base model?**
- A. It teaches the model new facts from the whole internet again
- B. It trains the same model further on example conversations, so it learns to answer in an assistant's format instead of just continuing text
- C. It adds a search engine to the model
- D. It removes the model's tokenizer and adds a new one

**2. In RLHF, what does the reward model do?**
- A. It writes the training examples
- B. It scores an answer with one number that predicts how much people would prefer it, and the assistant is trained to get higher scores
- C. It checks the code for bugs
- D. It replaces the assistant at inference time

**3. How is DPO different from RLHF?**
- A. DPO needs no human preferences at all
- B. DPO trains on many more parameters
- C. DPO learns straight from pairs of a preferred and a rejected answer, with no separate reward model and no reinforcement learning loop
- D. DPO only works on models smaller than 1 billion parameters

**4. A LoRA layer computes `W x + (alpha / r) B A x`. Why does B start at zero?**
- A. So that at step 0 the LoRA model gives exactly the same output as the base model
- B. To save memory
- C. Because A and B must always be equal
- D. So that the learning rate can be higher

**5. A Linear layer has 512 inputs and 2048 outputs. How many parameters does LoRA with rank 16 train for it?**
- A. 1,048,576
- B. 16,384
- C. 40,960
- D. 32,768

**6. In our run, LoRA alone reached a chat loss of 0.85, while LoRA plus 7 embedding rows reached 0.28. Why?**
- A. The learning rate was too low for LoRA alone
- B. Seven tokens of the chat format never appeared in the stories, so their vectors were still random; LoRA changes the layers, not the token vectors, and the tied output layer could not predict those tokens either
- C. LoRA does not work on attention layers
- D. The embedding rows held the answers

**7. After training, we merge `scale x B @ A` into W. What do we gain?**
- A. A more accurate model
- B. A smaller adapter file
- C. One ordinary Linear layer again, so the fine-tuned model runs exactly as fast as the base model
- D. The base model's old weights come back

**8. Qwen3-4B has about 4.02 billion parameters. Roughly how much memory do its weights alone need in bf16?**
- A. About 4 GB
- B. About 8 GB
- C. About 16 GB
- D. About 64 GB

**9. Why does full fine-tuning with AdamW need about 16 bytes per parameter?**
- A. Each weight is stored 16 times for safety
- B. bf16 weight (2) + bf16 gradient (2) + an fp32 master copy (4) + Adam's two running averages in fp32 (4 + 4)
- C. Because the activations are always 16 bytes
- D. Because of the tokenizer

**10. What does QLoRA store in 4 bits, and what stays in higher precision?**
- A. Everything is stored in 4 bits, including the LoRA matrices and their gradients
- B. The frozen base weights are stored in 4 bits with a scale per block; the small LoRA matrices are trained in higher precision, and each 4-bit layer is turned back into normal numbers when it is used
- C. Only the embedding table is stored in 4 bits
- D. The activations are stored in 4 bits and the weights in fp32
