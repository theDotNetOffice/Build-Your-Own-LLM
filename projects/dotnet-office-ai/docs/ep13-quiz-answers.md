# Ep 13 quiz: answer key

**1. C) 2.** PEFT scales the update by alpha / r = 32 / 16 = 2. 16 (A) is the rank, 32 (B) is alpha. 0.5 (D) would be r / alpha. If you change the rank, change alpha with it, or the size of every update changes too.

**2. B) 106,496.** A is 16 x 2560 = 40,960 numbers and B is 4096 x 16 = 65,536 numbers. 10,485,760 (C) is the frozen weight itself, and 33,030,144 (D) is the LoRA total for all seven layer types in all 36 blocks. That is about 1% of this layer and 0.81% of the whole model.

**3. B) Compute capability.** bfloat16 maths needs an Ampere GPU or newer (compute capability 8.0+); the T4 is 7.5. The weights are stored in 4 bits either way (C); the compute dtype is what they are unpacked to for each matrix multiply. float16 is not more accurate (A): it has more precision but a much smaller range. TRL supports both (D).

**4. C) 16 examples.** The GPU sees 4 at a time, and the gradients of 4 such batches are added before one update, so each step learns from 16 while memory only holds 4. With 564 examples that is about 36 steps per epoch, 72 in total.

**5. B) It had not started to overfit.** The validation split is never trained on, so a falling eval loss means the model is getting better at answers it has not seen. Overfitting (A) shows as the eval loss rising while the training loss keeps falling. The split was guarded in Ep 12 (C). A drop from 3.29 to 1.55 is a big change (D).

**6. B) Only the LoRA matrices are saved.** 33,030,144 trainable numbers in 32 bits are about 132 MB. The base model is not saved at all (A, D): anyone who has it can add our adapter. The adapter is not in 4 bits (C): only the frozen base model was quantized.

**7. B) No extra work per token.** Merging adds the scaled B·A into each weight once, so the merged model is a normal model of the same size and speed: 16.5 tokens/s against the baseline's 16.9. The test questions are never trained on (A). disable_adapter switches the adapter off (C), which we use for the probe's "before" answers. Saving to Drive (D) is a separate step in Run 2.

**8. C) Read the answers.** The keyword score is a cheap alarm, not a verdict: shorter answers dropped details such as "decorator" and "selector", and some of those details matter. Deleting the adapter (A) throws away the real gains (shorter answers, no cut-offs, fewer known wrong claims). Changing the test (B) would make the comparison meaningless. More epochs (D) would push towards memorising.

**9. B) Every answer is confident.** Fine-tuning copies the habits in its data, so the model learned "always answer, always sound sure". The system prompt (A) is the same before and after. The validation split (C) and the schedule (D) do not decide what the model says.

**10. C) Change one thing only.** Then any difference between v1 and v2 comes from the data. Adding the test questions (A) or the probe's fake names (B) would make the test measure memory, not skill. Changing the learning rate as well (D) would make it impossible to say which change helped.
