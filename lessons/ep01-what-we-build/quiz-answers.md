# Ep 1 quiz: answer key

**1. A.** The program behaves in a way we would call smart, so it is AI. It learned nothing from examples, so it is not machine learning. B, C and D all need learning from data; D also needs a large model trained on text.

**2. B.** An LLM is trained only to predict the next token. Answering questions (A), translating (C) and classifying (D) are things it can do because good next-token prediction needs those patterns, but none of them is the training task.

**3. C.** The vocabulary is a fixed list of pieces, and any word can be built from them. A is wrong: tokens have nothing to do with hardware. B is wrong: typos are still there, just split into pieces. D is wrong: whole words can be numbered too; the problem is that the list of words never ends.

**4. B.** The chosen token is appended and the whole model runs again; that loop is autoregressive generation. A is wrong because generation continues until a stop condition. C is wrong because nothing is trained while generating. D is wrong because each step uses a fresh prediction from the new input.

**5. C.** RAG adds fresh facts at question time without changing weights, which suits facts that change often and must be exact. A and B are slow and expensive and still bake old facts into the weights. D only changes how random the sampling is.

**6. B.** Fine-tuning continues training a model that already learned the language. A and D describe training from scratch. C describes prompting or RAG.

**7. B.** If the import were at the top, a missing PyTorch would crash the script on the first line instead of producing a report. A and C are false. D is wrong: where you import has nothing to do with which device is used.

**8. A.** `same_version` drops everything after the `+`, which only names the build (CUDA 13.2), so `2.16.0` matches `2.16.0`.

**9. C.** PyTorch is one of the checks that must pass, so the result is NOT READY and `main()` returns 1. B would be the result if only some package versions were different or missing while PyTorch worked. D is wrong because PyTorch is imported inside a try block.

**10. B.** A plain pip install of PyTorch on Windows is usually the CPU-only build; the CUDA build is installed from the PyTorch install selector. A would still show the GPU, just with a smaller memory number. C and D only cause warnings, not a different device.
