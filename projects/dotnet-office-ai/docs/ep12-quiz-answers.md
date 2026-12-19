# Ep 12 quiz: answer key

**1. B) It watches the loss during training, to spot overfitting.** The 63 validation pairs come from our own dataset and are never trained on. The final exam (A) is the separate set of 50 held-out questions from Ep 11. Rejected pairs (C) go to `rejected.jsonl`. A copy of the training data (D) would tell you nothing about overfitting.

**2. B) The model copies the habits in its data.** Fine-tuning learns style from examples, so 564 answers that start with the answer teach the model to do the same. The tokenizer (A) reads any length. JSON Lines (C) has no line-length limit. The loss (D) is counted on every answer token, not only the first sentence.

**3. B) One complete conversation.** Each line is a JSON object with an id, a topic and a `messages` list of system, user and assistant. One message per line (A) would split a conversation over three lines. Token IDs (C) come later, in `sft_train.jsonl`. Topic files (D) are the Markdown sources.

**4. B) The same split.** `stable_key()` fingerprints only the lower-cased question, and MD5 always gives the same result for the same text, so there is no randomness (A, C). Changing an answer does not move a pair (D). Changing the question itself can, because then it is a new question.

**5. B) Rejects it.** After removing small words (what, is, the, between, difference) and the plural s, the training question keeps "class", "different" and "struct", and the test question keeps "class" and "struct", so the Jaccard similarity is 0.67 (2 shared words out of 3), above our 0.6 limit for the same topic. The guard compares important words, not whole sentences (A). It never moves pairs to validation (C) and never touches the test file (D).

**6. C) -100.** Every prompt token (system prompt, question and template tokens up to `<|im_start|>assistant`) gets -100, so it adds nothing to the loss. Its own ID (A) is the label for answer tokens only. 0 (B) is a real token ID and would be trained. im_end (D) is trained only at the end of the answer.

**7. B) PyTorch's cross-entropy ignore index is -100 by default.** Positions with that label give no loss and no gradient. It is not a Qwen3 token (A), it does not make the loss negative (C), and other negative values (D) only work if you change `ignore_index`.

**8. A) So the model learns when to stop.** Without a trained end marker, the fine-tuned model tends to keep talking after its answer. JSON (B) has nothing to do with tokens. It is not masked (C): it belongs to the answer. Lengths differ anyway (D); padding handles that during training.

**9. C) Drops it and reports its ID.** We never cut, because a cut answer loses its ending and its im_end, and would teach the model to stop mid-sentence. Cutting the start (A) or the system prompt (B) would train on a format the model never sees in a chat. Splitting (D) would create half-conversations. In our real run nothing was dropped: the longest example is 291 tokens.

**10. B) The system prompt, the questions and the template tokens.** The same system prompt is in all 564 examples, which is why masking matters. Code (A) is part of the answers, so it is trained. Qwen3's byte-level tokenizer has no unknown tokens (C). Nothing was too long (D): 0 examples were dropped.
