# Ep 1 quiz: What We Build and How LLMs Really Work

10 questions. Choose one answer for each. The answer key is in `quiz-answers.md`.

**1. A help desk program sends tickets to teams using rules a developer wrote by hand, such as "if the ticket contains 404, send it to the web team". Which term fits it best?**
- A. Artificial intelligence, but not machine learning
- B. Machine learning
- C. Deep learning
- D. A large language model

**2. What is the one task an LLM is trained on?**
- A. Answering questions correctly
- B. Predicting the next token of text
- C. Translating between languages
- D. Classifying text into categories

**3. Why do LLMs use tokens (pieces of words) instead of whole words?**
- A. Tokens make the model run without a GPU
- B. Tokens remove spelling mistakes from the text
- C. A fixed list of pieces can build any word, including new names and typos
- D. Whole words cannot be turned into numbers

**4. The model reads "The build failed because the" and outputs a probability for every token in its vocabulary. "test" is chosen. What happens next in autoregressive generation?**
- A. The answer is finished, because one token was produced
- B. "test" is added to the end of the input and the model runs again
- C. The model retrains itself on the word "test"
- D. The model picks the next most likely token from the same list

**5. Your team wants the model to answer questions using this month's price list, which changes every few weeks. Which approach fits best?**
- A. Train a new model from scratch
- B. Fine-tune the model every time the prices change
- C. RAG: find the relevant price list text and put it in the prompt
- D. Increase the temperature

**6. Which statement about fine-tuning is true?**
- A. It starts from random weights
- B. It changes the model's weights by training a pretrained model on a smaller, focused dataset
- C. It never changes the weights, only the prompt
- D. It needs months on thousands of GPUs

**7. In `check_env.py`, why is `import torch` inside `check_torch()` instead of at the top of the file?**
- A. Imports at the top are slower
- B. So the script still runs and reports "PyTorch is not installed" when PyTorch is missing
- C. Python does not allow importing torch at the top of a file
- D. So that the GPU is not used

**8. What does this return?**
```python
check_env.same_version("2.16.0+cu132", "2.16.0")
```
- A. `True`
- B. `False`
- C. It raises an error
- D. `"cu132"`

**9. You run `python check_env.py` in a new terminal without activating the virtual environment, and PyTorch is not installed in the system Python. What is the RESULT line and the exit code?**
- A. RESULT: READY, exit code 0
- B. RESULT: READY WITH WARNINGS, exit code 0
- C. RESULT: NOT READY, exit code 1
- D. The script crashes before printing anything

**10. A student has an NVIDIA GPU, but the report says "Device: CPU (no GPU found)". What is the most likely cause?**
- A. The GPU has less than 14 GB of memory
- B. A CPU-only build of PyTorch is installed
- C. requirements.txt was not found
- D. The disk has less than 10 GB free
