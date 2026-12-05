# AI disclosure

I used Gemini and Claude to review code and to mentor me while doing the project.

Tools: Gemini (Google), Claude Code (Anthropic).

I wrote the code for all parts myself, and worked with Claude to review and refine my implementations. I ran and checked the code many times and discussed it with Claude and Gemini until I understood all fully.

- A. Tokenizer: code review. I wrote it myself; I used Gemini to understand the BPE algorithm and my code, and Claude reviewed and tested it.
- B. Model: code review and mentoring. I wrote `model.py` and fixed its bugs myself (for example the reshape fix in `b1cb0ac`); Claude mentored me on best practices, reviewed my code, and helped me verify it against the spec.
- C. Training pipeline: code review and mentoring. I wrote `train.py` and `bigram.py`; Claude reviewed them, suggested improvements, and mentored me while I refined and checked them.
- D. Inference: code review and debugging. I wrote the KV-cache generator with top-k and top-p in `generate.py`; Claude helped spot the top-p bug during review, and I fixed it, studied the behavior, and verified that cached and uncached greedy outputs match.
- E. Experiments: execution assistance. The configs and the choice of A4 (no dropout) and A5 (one head) are mine; Claude assisted with running the experiment scripts.
- F. Report: drafting and review. Claude helped draft the report based on my work; I chose the R1 bug, edited and read every section, and approved it.