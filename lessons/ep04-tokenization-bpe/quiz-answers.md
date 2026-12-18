# Ep 4 quiz: answer key

**1. B.** A word-level vocabulary only has the words it saw. "redeployed", "Kubernetes" and "cluster" are not in our notes, so they all get the `<unk>` ID 0 and the model loses their meaning. A and D are about length, not about missing words. C is wrong: "Priya" and "the" got their IDs.

**2. C.** One sentence was 56 character tokens but only 11 word tokens. Longer sequences mean the model sees less text in the same context length and needs more work per sentence. A is the opposite: the character vocabulary was only 60. B is wrong: characters almost never give unknown tokens.

**3. B.** The tokenizer works on the UTF-8 bytes of the text, and a byte has 256 possible values. That is why it can encode any text. A, C and D describe vocabularies that could not encode every text.

**4. C.** BPE merges only the single most frequent pair, ('·', 't') seen 216 times, gives it a new ID (256), and counts again, because the counts change after every merge. A ignores the counts. B is wrong: merging several at once would use counts that are out of date. D is wrong: a merge joins the pair, it never deletes text.

**5. D.** 512 = 256 bytes + merges + 3 special tokens, so merges = 512 - 256 - 3 = 253. B forgets the 256 bytes. C is the number of byte tokens. A is the total vocabulary.

**6. A.** Without the chunks, a frequent pair like "d" + " t" (the end of "failed" and the start of " the") could become a token, and tokens would mix pieces of different words. B is wrong: punctuation is kept as its own chunk. C is wrong: rare words still split into several tokens. D is wrong: the pattern works for any language.

**7. B.** The emoji is 4 bytes, and every byte already has an ID, so the emoji becomes 4 tokens and decodes back exactly. That is the reason we start from bytes. A, C and D describe a tokenizer with unknown tokens, which ours does not have.

**8. C.** A Hindi letter takes 3 bytes in UTF-8, and our tokenizer saw no Hindi, so each byte is its own token. Two tokens are only 2 of the 3 bytes, and a strict decode stops with "unexpected end of data". Our `decode()` uses `errors="replace"` and shows the replacement sign instead of crashing. A and D are wrong, and B is wrong because the full word round-trips perfectly.

**9. B.** Our merges were learned from office notes, so office words like "customer" are one token, while garden words split into small pieces. More tokens for the same text means more compute, a fuller context window and, with paid APIs, a higher bill. A, C and D do not explain the difference.

**10. A.** `fit_to_context` fills short sequences with the `<|pad|>` ID (509) up to the context length, so every sequence in a batch has the same length. Long sequences are cut. B is wrong: there are no empty positions in a list of IDs. C would invent text. D is wrong: short is normal.
