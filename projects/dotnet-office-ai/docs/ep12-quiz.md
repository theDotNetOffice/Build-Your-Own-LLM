# Ep 12 quiz: build an original instruction dataset

10 questions. Choose one answer for each. The answer key is in `ep12-quiz-answers.md` (in the docs folder).

**1. In Project 2, what is the job of the validation split?**
A) It is the final exam that compares the model before and after fine-tuning
B) It watches the loss during training, to spot overfitting, and is never trained on
C) It holds the pairs that broke a quality rule
D) It is a second copy of the training data, used to train faster

**2. Why does our quality check insist that the first sentence of an answer is at most 35 words and is the answer itself?**
A) Because the tokenizer cannot read longer sentences
B) Because the model copies the habits in its data, and we want it to answer first
C) Because JSON Lines cannot store long lines
D) Because the loss is only counted on the first sentence

**3. What is one line of `train.jsonl`?**
A) One message: a role and its content
B) One complete conversation: a JSON object with a system, a user and an assistant message
C) One token ID
D) One topic file

**4. `split()` sorts each topic by the MD5 fingerprint of the question and puts the first 10% in validation. What do you get if you fix a typo in one answer and run it again?**
A) A completely new split
B) The same split: the fingerprint uses only the question
C) An error, because MD5 changes every run
D) All the changed pairs move to validation

**5. A training question is "How is a class different from a struct?" and a held-out test question is "What is the difference between a class and a struct in C#?". What does `guard()` do?**
A) Nothing, because the sentences are different
B) Rejects it, because the important words overlap so much that it is too close to a test question
C) Moves it to the validation split
D) Replaces the test question with it

**6. In `make_example()`, what label does a token of the system prompt get?**
A) Its own token ID
B) 0
C) -100
D) The ID of im_end

**7. Why is the label value -100?**
A) It is the ID of a special padding token in Qwen3
B) PyTorch's cross-entropy loss skips positions with label -100 by default (its ignore index)
C) It makes the loss negative, which speeds up training
D) Any negative number would give an error, except -100

**8. Why does the answer part include the im_end token at the end?**
A) So the model learns when to stop
B) Because JSON needs a closing token
C) It does not: im_end is always masked
D) To make every example the same length

**9. An example is 1,300 tokens and our limit is 1,024. What does `prepare()` do with it?**
A) Cuts it to the first 1,024 tokens
B) Cuts the system prompt to make it fit
C) Drops it and reports its ID
D) Splits it into two examples

**10. In the real Colab run, 39.6% of the training tokens were masked. What is most of that masked part?**
A) Code examples in the answers
B) The system prompt, repeated in every example, plus the questions and template tokens
C) Tokens the tokenizer did not know
D) Examples that were too long
