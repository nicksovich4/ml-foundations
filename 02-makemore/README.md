# 02 — makemore (bigram)

A character-level bigram language model on a dataset of names, written from memory after Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) and his Zero to Hero lecture on it [video is here](https://www.youtube.com/watch?v=PaCmpygFfXo).

## What's here
- `bigram.py`: counting model (bigram counts → probabilities → sampling, NLL loss)
- `nn_bigram.py` (in progress): the same model as a one-layer neural net trained by gradient descent. Done so far: dataset of (current, next) character indices, one-hot encoding, and the forward pass (logits = one-hot @ W, then softmax), tested against `F.softmax` and against uniform output when W = 0. Next: loss and training.
- `test_bigram.py`: tests
- `notes/`: derivations and what I got wrong

## Run
```bash
uv run pytest 02-makemore
uv run python 02-makemore/bigram.py
uv run python 02-makemore/nn_bigram.py
```

## Results
- Uniform baseline (every character 1/27): NLL = log 27 = 3.2958 (perplexity 27).
- Counting bigram model, measured on the training names: NLL = 2.4541 (perplexity e^2.4541 ≈ 11.6). Knowing the previous character cuts the effective choices from 27 to about 12.
- Held-out (random 90/10 split, add-1 smoothing): NLL = 2.4580, barely above the training NLL, so the model hardly overfits.
- Neural-net bigram: TODO (should match the counting model).
- Sample names: cexze, momasurailezitynn, konimittain, llayn, ka. Locally plausible, but one character of context can't track length or structure.

## What I got wrong (highlights; full list in `notes/`)
- Broadcasting: thought `P.sum(1)` was 1×27; it's shape (27,), which broadcasts as a row and silently divides by the wrong sums. `keepdim=True` keeps a (27, 1) column.
- Summed 228,146 float32 terms in a running total: accumulation error made the uniform model's NLL come out 0.0002 off log 27. Fixed with a vectorized mean.
- Held-out test hit infinite NLL: unseen bigrams have probability 0. Fixed with add-1 smoothing.
- Held-out split wasn't random: `names.txt` isn't shuffled, so the last 10% differed from the rest (distribution shift). Fixed with a seeded shuffle.
- Moving notebook code into functions: it silently relied on notebook globals (`sc`, `ec`) that didn't exist in the file.
