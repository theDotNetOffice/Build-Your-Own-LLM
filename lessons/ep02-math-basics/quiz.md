# Ep 2 quiz: The Maths Behind LLMs (Only What You Need)

10 questions. Choose one answer for each. The answer key is in `quiz-answers.md`.

**1. What is the dot product of `[1, 2, 3]` and `[4, 5, 6]`?**
- A. `[4, 10, 18]`
- B. 21
- C. 32
- D. 6

**2. In the lesson, `compile . build` gave a cosine of 0.96 and `compile . lunch` gave 0.02. What does that tell us?**
- A. "build" appears more often in text than "lunch"
- B. The vectors for "compile" and "build" point in almost the same direction, so the words are used in similar ways
- C. "lunch" is a wrong word and should be removed from the vocabulary
- D. Cosine similarity only works for words about code

**3. Matrix A has shape (2, 4) and matrix B has shape (4, 3). What is the shape of `A @ B`?**
- A. (4, 4)
- B. (2, 3)
- C. (3, 2)
- D. It raises an error

**4. You run `queries @ other` where both have shape (2, 4), and NumPy raises a "mismatch in its core dimension" error. What is the simplest fix if you want every query compared with every row of `other`?**
- A. Use `queries @ other.T`
- B. Use `queries * other`
- C. Reshape both to (8,)
- D. Convert both to Python lists first

**5. Which statement about softmax is true?**
- A. It sorts the scores from largest to smallest
- B. It turns any list of scores into positive numbers that add up to 1, keeping the same order
- C. It makes the largest score exactly 1 and every other score exactly 0
- D. It only works with positive scores

**6. Why does our `softmax()` subtract `scores.max()` before calling `np.exp`?**
- A. To make the largest probability bigger
- B. To make the code faster
- C. So that `exp` never overflows to infinity on large scores; the probabilities stay the same
- D. Because softmax needs all scores to be negative

**7. The model gives the correct next token a probability of 0.9 in one case and 0.01 in another. Which is true about the cross-entropy loss?**
- A. Both losses are equal, because only the ranking matters
- B. The loss is about 0.11 for 0.9 and about 4.6 for 0.01, so a confident wrong guess is punished hard
- C. The loss is 0.9 and 0.01
- D. The loss is negative for the good guess

**8. In the "by hand" example, w = 1, one report has 4 pages and took 12 minutes, the gradient is -64 and the learning rate is 0.01. What is the new w?**
- A. 0.36
- B. 1.64
- C. -63
- D. 1.0064

**9. You train the line fit with a learning rate of 0.1 instead of 0.05, and the loss goes 187, 902, 4353, 21006. What is happening?**
- A. The model is learning faster, so this is fine
- B. The data has a mistake in it
- C. Each step jumps past the bottom of the valley and lands higher, so training diverges; lower the learning rate
- D. The model needs more steps to settle down

**10. The tiny next-token model saw "test" 6 times, "connection" 3 times and "package" once after the same text. After training, it gives "test" a probability of about 0.6, not 1.0. Why?**
- A. Training stopped too early; with more steps it would reach 1.0
- B. Cross-entropy is lowest when the model's probabilities match how often each token really came next
- C. Softmax can never output more than 0.6
- D. The learning rate was too small
