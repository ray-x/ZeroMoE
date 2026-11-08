#!/usr/bin/env python3
"""Write a cold, unique filler prompt of about K x 1000 tokens, the way Speedy's bench/speedbench.py does
(synthetic Python helper functions, then a request for a long answer), so prefill rates are comparable.

  bench/make_speedy_prompt.py K SEED OUT_FILE [--tokens-per-line 29]

Token count is approximate (about 29 tokens per generated line); the engine's own prompt-token count in the
bench table is the number to quote.  SEED makes the prompt unique so nothing is served from a prompt cache.
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("k", type=float)
ap.add_argument("seed", type=int)
ap.add_argument("out")
ap.add_argument("--tokens-per-line", type=float, default=29.0)
a = ap.parse_args()
n = int(a.k * 1000 / a.tokens_per_line)
mul = lambda i: (i * 7 + a.seed * 13) % 97 + 2
lines = [f"def helper_{i}(x):\n    return x * {mul(i)} + {i + a.seed}  # step {i}" for i in range(n)]
text = "\n".join(lines) + "\n\nWrite a detailed, long explanation of what these helper functions do and how they could be refactored.\n"
open(a.out, "w").write(text)
