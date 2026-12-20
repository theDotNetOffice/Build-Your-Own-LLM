# Ep 13 quiz: fine-tune with LoRA and QLoRA, then prove it worked

10 questions. Choose one answer for each. The answer key is in `ep13-quiz-answers.md` (in the docs folder).

**1. Our LoRA config has r = 16 and alpha = 32. By how much is the LoRA correction B·A multiplied?**
A) 16
B) 32
C) 2
D) 0.5

**2. The q_proj weight in Qwen3-4B is 4096 x 2560. With rank 16, how many numbers do A and B add for that layer?**
A) 16
B) 106,496
C) 10,485,760
D) 33,030,144

**3. Why does `finetune.py` choose float16, not bfloat16, as the 4-bit compute dtype on a Colab T4?**
A) float16 is more accurate than bfloat16
B) The T4 has compute capability 7.5, and bfloat16 needs 8.0 or newer
C) bitsandbytes cannot store weights in bfloat16
D) TRL only supports float16

**4. With a batch size of 4 and gradient accumulation of 4, what does one optimizer step learn from?**
A) 4 examples
B) 8 examples
C) 16 examples
D) The whole epoch

**5. In the real run, the eval loss went from 3.29 before training to 1.55 after, and it was lowest at the last step. What does that tell you?**
A) The adapter overfitted and should be thrown away
B) It learned the style from the training data and had not started to overfit yet
C) The validation split must contain training examples
D) The learning rate was too low to change anything

**6. Why is the saved adapter about 132 MB when the base model is about 8.1 GB in 16 bits?**
A) save_pretrained compresses the whole model with ZIP
B) A PEFT model saves only the LoRA matrices and their config, not the frozen base weights
C) The adapter is saved in 4 bits
D) Half of the layers are left out

**7. Why does `compare_eval.py` call `merge_and_unload()` before asking the 50 questions?**
A) To make the test questions part of the training data
B) To fold alpha/r · B·A into each weight once, so there is no extra work per token and the speed is comparable with the baseline
C) To switch the adapter off
D) To save the adapter to Google Drive

**8. The fine-tuned model's keyword score fell from 80.0% to 71.3%, while its answers fell from 184 to 101 words. What is the right next step?**
A) Delete the adapter: the model got worse
B) Change the 50 test questions to match the new answers
C) Read the answers that lost key points in the review form, because a shorter answer has less room for key words and the score alone cannot say whether it is worse
D) Train for ten more epochs

**9. The base model said "that does not exist" for 9 of our 10 fake-API questions; v1 invented an answer for 9 of 10. What in our training data most likely taught that?**
A) The system prompt was too long
B) Every one of the 627 answers answers confidently; not one shows "that does not exist"
C) The validation split was too small
D) The learning rate schedule was cosine

**10. For version 2 we fix the weak data. Which change keeps the comparison with version 1 fair?**
A) Add the 50 held-out questions to the training data
B) Use the probe's fake names (such as SortDescendingFast) in the new training pairs
C) Change only the data, keep the LoRA and training settings, and keep the validation split byte for byte the same
D) Raise the learning rate at the same time, to save a run
