## Result

The winner chosen on the development videos was **fixed20 chunks + minilm** (Recall@5 1.00, MRR@10 1.00 on 6 questions). On the untouched test videos the same configuration reached Recall@5 1.00 (95% bootstrap interval 1.00 to 1.00) and MRR@10 0.58 on 4 questions.

**Chunking.** Averaged over the three models, fixed20 was best (mean Recall@5 1.00) and fixed40 was weakest (0.94).
Semantic chunking had mean Recall@5 1.00, which is equal to the best fixed window (fixed20, 1.00). Its chunks have mean length 36.4 s and vary more in size than fixed windows.

**Embedding model.** Averaged over the chunkings, bge had the highest Recall@5 (1.00); the fastest was minilm (6.8 s for the development chunks on CPU).
On the same chunks, BM25 reached Recall@5 1.00, so the dense winner is equal to the keyword baseline.

**Why the winner probably won (hypotheses to check).** all-MiniLM-L6-v2 is small and fast and was trained on a very large and varied set of sentence pairs, which suits short, conversational chunks; its 256-token input limit is enough for chunks of 20 to 60 seconds. 
A 20 s window is a good balance here: short enough to be about one point, long enough to contain a full explanation.

**How sure are we?** One development question is worth 0.17 of Recall, so differences of one or two questions are not reliable. The test result is the honest estimate; the development ranking only chose the candidate.
