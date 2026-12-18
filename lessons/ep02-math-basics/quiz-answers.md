# Ep 2 quiz: answer key

**1. C.** Multiply matching numbers and add them: 1x4 + 2x5 + 3x6 = 4 + 10 + 18 = 32. A is the element-wise product before adding. B and D are just sums of one vector's numbers.

**2. B.** A high cosine means the two vectors point in nearly the same direction, which is how meaning is stored as numbers. A is wrong: cosine knows nothing about how often a word appears. C and D are wrong: a low score only means the words are unrelated.

**3. B.** For `A @ B`, the inner sizes (4 and 4) must match, and the result takes the outer sizes: (2, 3). D would only happen if the inner sizes were different.

**4. A.** Transposing turns (2, 4) into (4, 2), so the inner sizes match and the result is a (2, 2) table of every query against every row. B multiplies number by number and gives a (2, 4) result, not similarity scores. C and D do not compare rows at all.

**5. B.** Softmax uses exp to make every score positive, then divides by the total so they add up to 1; a bigger score always gets a bigger probability. A is wrong: it does not sort. C is wrong: the others only become close to 0 when the scores are far apart. D is wrong: negative scores work fine (banana had -1.5).

**6. C.** Subtracting the same number from every score does not change softmax, but it keeps the largest exp at exactly 1, so it cannot overflow. In the lesson, the naive version returned `nan` on scores x 500. A is wrong: the probabilities are identical. B and D are wrong.

**7. B.** Loss is -log(probability): -log(0.9) is about 0.105 and -log(0.01) is about 4.6. A is wrong: the probability of the correct token is what matters. C confuses probability with loss. D is wrong: the loss is never negative, because probabilities are at most 1.

**8. B.** New w = old w - learning rate x gradient = 1 - 0.01 x (-64) = 1 + 0.64 = 1.64. A subtracts in the wrong direction. C forgets the learning rate. D adds 0.0064 instead of 0.64.

**9. C.** The steps are too big, so each update overshoots and the loss grows instead of shrinking. A is wrong: a rising loss means it is getting worse. B is wrong: the same data trains well at 0.05. D is wrong: more steps only make it grow further.

**10. B.** The training data itself says "test" came next 60% of the time, so the best honest answer is 0.6. Predicting 1.0 would make the 4 other cases very expensive. A, C and D are wrong: even with many more steps it settles near 0.6, 0.3 and 0.1.
