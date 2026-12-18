# Ep 9 quiz: answer key

**1. B.** At step 0 the weights are random, and AdamW has not yet built up its running averages of the gradients, so its first updates can be large and badly aimed. Warmup keeps those first steps small, then lets the learning rate reach its full size. A is wrong: the learning rate does not change memory use. C is wrong: a cosine curve could start at the top; warmup is a separate choice. D is wrong: warmup helps in any precision.

**2. C.** Step 550 is halfway through the cosine part: (550 - 100) / (1000 - 100) = 0.5. At the halfway point the cosine term is 0.5 (1 + cos(pi x 0.5)) = 0.5, so the learning rate is min_lr + 0.5 x (1e-3 - 1e-4) = 5.5e-4. The test `test_learning_rate_schedule` checks this exact number. A is the top, at the end of warmup. B is the end, at step 1000. D forgets that the curve ends at min_lr, not at zero.

**3. B.** `clip_grad_norm_` measures the length of all gradients together. If it is above the limit, it multiplies every gradient by limit / length, here 1/4. The direction of the step stays the same; only its size is capped. A is wrong: the step still happens. C describes clipping each value on its own, which would change the direction. D is wrong: clipping looks at the gradients, not the loss.

**4. A.** fp16 has a small range: numbers below about 6e-8 become zero. Many gradients are that small. The scaler multiplies the loss by a large number before `backward()`, so the gradients are large enough to survive, then `unscale_` divides them back before clipping and the update. If the scaled gradients overflow to infinity, the scaler skips that step and uses a smaller scale. B and C are wrong: it changes neither the learning rate nor the speed. D is wrong: bf16 has the same range as fp32, so it needs no scaler.

**5. D.** The image is drawn from the history at the end; it is a picture of the run, not part of its state. The optimizer state (A) holds AdamW's running averages, the step number (B) puts the learning rate at the right place on the schedule, and the random states (C) make the next batches and dropout the same ones an unbroken run would have used. With all three, the resumed run ends with exactly the same weights.

**6. B.** A causal model can see the token at its own position. If the target is that same token, it only has to copy it, so the training loss falls to almost zero, but it learns nothing about the next token. `common_bugs.py` shows this: training loss 0.012, real validation loss 10.988. A low learning rate (A) makes the loss fall slowly, not to zero. C and D do not cause this.

**7. A.** The scores are divided by the temperature before softmax. Dividing by 0.5 doubles the gaps between scores, so the top token gets even more of the probability. The text becomes safer, and at very low temperatures it often repeats. B describes a temperature above 1. C describes top-p or top-k, not temperature. D is wrong: any value other than 1 changes the probabilities.

**8. B.** Top-p keeps the smallest group of top tokens whose probabilities add up to at least p. The first token alone is 0.64, under 0.8, so the second is needed: 0.64 + 0.23 = 0.87, which reaches 0.8. The third is not needed. Those two are then rescaled to add up to 1. A would be top-p 0.5. C and D keep more than needed.

**9. B.** Perplexity is e to the power of the loss: e^1.0 = 2.72. It means the model is about as unsure as if it had to choose evenly between 2.7 tokens at each step. A would need a loss of 0. C confuses perplexity with accuracy. D is the perplexity of an even guess over 4,096 tokens, a loss of ln(4096) = 8.32.

**10. B.** Perplexity measures next-token prediction on text like the training data. A model can score well and still forget a character's name, change the subject or never end the story. On the sample preset, perplexity is 1.35, yet one story stops right after its prompt and another does not make sense. Reading stories with a fixed form makes those problems visible and lets you compare two models fairly. A is wrong: the number is correct, just limited. C is wrong: the form plays no part in the number. D is not a reason.
