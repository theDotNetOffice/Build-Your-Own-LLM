# Training data policy

These rules apply to every dataset used in this course.

1. **Only approved sources.** Project 1 uses the TinyStories dataset (licence CDLA-Sharing-1.0). The fallback is public-domain books from Project Gutenberg, with the Gutenberg header and footer removed and each title recorded. Project 2 uses an original DotNet Office instruction dataset written for this course.
2. **Never used:** scraped websites, books still under copyright, Stack Overflow dumps, Microsoft Learn text, paid course material or private repositories.
3. **Not committed to Git.** Datasets are downloaded by a script in the project folder. Model weights, checkpoints and large adapters are never committed. The one exception is Project 2's own Q&A source files (`projects/dotnet-office-ai/data/source/*.md`): they are original writing for this course and live in the repo so they can be reviewed and edited. The files built from them (`data/processed/`) are not committed.
4. **Credited.** Every dataset is listed in THIRD_PARTY_LICENSES.md with its licence.
5. **Disclosed.** TinyStories was generated with GPT-3.5 and GPT-4. This is stated in Ep 8.
6. **Reviewed by a person.** Every question and answer pair in the Project 2 dataset is reviewed and edited by the course author before training. If an AI tool helps draft pairs, its terms of use are checked before its output is used for training.
7. **Held-out test set.** The 50-question evaluation set for Project 2 is kept separate and is never used for training.
8. **No personal data.** No dataset in this course contains personal data, API keys or secrets.
