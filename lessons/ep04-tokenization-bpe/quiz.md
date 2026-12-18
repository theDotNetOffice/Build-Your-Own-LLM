# Ep 4 quiz: Tokenization: Build Your Own BPE Tokenizer

10 questions. Choose one answer for each. The answer key is in `quiz-answers.md`.

**1. A word-level tokenizer was built from our office notes. A user types "Priya redeployed the Kubernetes cluster." Why do three of the words become `<unk>`?**
- A. The words are too long for the context length
- B. They never appeared in the training text, so they have no ID in the vocabulary
- C. Word tokenizers cannot handle capital letters
- D. The sentence has too many tokens

**2. Compared with word tokens, what is the main cost of character tokens?**
- A. A much bigger vocabulary
- B. More unknown tokens
- C. Much longer sequences for the same text, so the model sees less text at once
- D. They cannot represent punctuation

**3. Our BPE tokenizer starts with 256 tokens before learning any merges. What are they?**
- A. The 256 most common English words
- B. The 256 possible byte values
- C. The letters a to z, A to Z and the digits, repeated
- D. 256 special tokens

**4. During training, the pair counts are: ('·', 't'): 216, ('h', 'e'): 186, ('i', 'n'): 103. What does the next training step do?**
- A. Merges ('i', 'n'), because it is the shortest
- B. Merges all three pairs at once
- C. Merges ('·', 't') into a new token, then counts the pairs again
- D. Removes ('·', 't') from the text

**5. We ask for a vocabulary of 512 with 3 special tokens. How many merges does training learn?**
- A. 512
- B. 509
- C. 256
- D. 253

**6. Why does our tokenizer cut the text into word-sized chunks with a regular expression before BPE runs?**
- A. So a merge never joins the end of one word to the start of the next
- B. To remove punctuation from the text
- C. To make every word one token
- D. Because BPE only works on English

**7. What does this print, using our trained tokenizer?**
```python
ids = tok.encode("Build passed 👍")
print(tok.decode(ids) == "Build passed 👍")
```
- A. False, because the emoji was never in the training text
- B. True, because every byte can be encoded, so nothing is lost
- C. It raises a KeyError for the emoji
- D. False, because the emoji becomes `<unk>`

**8. You take the first 2 tokens of the Hindi word "नमस्ते" and decode their bytes with `raw.decode("utf-8")`. What happens, and why?**
- A. It prints the first letter, because each token is one letter
- B. It prints nothing, because Hindi is not supported
- C. It raises UnicodeDecodeError, because the 2 tokens are only part of a 3-byte character
- D. It prints `<unk>`

**9. Our tokenizer gives 2.96 bytes per token on unseen office text, but 1.78 on a sentence about a garden. What does this tell you?**
- A. The garden sentence has a spelling mistake
- B. A tokenizer is most efficient on text like its training text; other text needs more tokens, which costs more compute and context
- C. Bytes per token is random
- D. The garden sentence uses special tokens

**10. The context length is 16 and a short message encodes to 7 tokens. What does `fit_to_context(ids, 16)` return?**
- A. The 7 IDs followed by nine `<|pad|>` IDs
- B. Only the first 7 of 16 positions, the rest left empty
- C. The 7 IDs repeated until there are 16
- D. An error, because the message is too short
