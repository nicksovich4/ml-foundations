# 02 — makemore (bigram)

A character-level bigram language model on a dataset of names, written from memory after Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) and his Zero to Hero lecture on it [video is here](https://www.youtube.com/watch?v=PaCmpygFfXo).

## What's here
- `bigram.py`: counting model (bigram counts → probabilities → sampling, NLL loss)
- `nn_bigram.py`: the same model as a one-layer neural net: one-hot input, a 27×27 weight matrix, softmax, average NLL loss, trained by gradient descent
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
- Neural-net bigram (random init, lr 50, 200 steps): loss 3.759 → 2.4624, approaching the counting model's 2.4541 from above. It starts worse than uniform (3.296) because random weights make confident wrong guesses. It can't beat 2.4541: on the training data, the counting model is the exact minimum of this loss, so the two approaches are the same model reached two ways.
- L2 regularization (loss = NLL + λ·mean(W²); final training NLL after 200 steps, lr 50):
  λ = 0 → 2.4624, λ = 0.01 → 2.4830, λ = 1 → 2.8920. Stronger regularization pulls W toward 0, i.e. toward uniform (log 27 = 3.2958), so the training NLL rises: it's the neural-net equivalent of a bigger smoothing count.
  λ = 100 with lr 50 diverged to NaN: each step multiplies W by (1 − lr·2λ/729) ≈ −12.7, so weights flip sign and grow until exp overflows. Stable only when lr·λ < 729; with lr = 1 it settles at uniform.
- Trained neural net vs. counting model, probability by probability: max gap 0.085, but concentrated in rare characters. The `q` row is off by up to 0.085, `x` by 0.034, while the `a` row matches to within 0.0001. Rare characters supply little gradient signal, so their rows of W barely move in 200 steps: models are least reliable on rare inputs.
- Sample names: cexze, momasurailezitynn, konimittain, llayn, ka. Locally plausible, but one character of context can't track length or structure.

## What I got wrong (highlights; full list in `notes/`)
- Broadcasting: thought `P.sum(1)` was 1×27; it's shape (27,), which broadcasts as a row and silently divides by the wrong sums. `keepdim=True` keeps a (27, 1) column.
- Summed 228,146 float32 terms in a running total: accumulation error made the uniform model's NLL come out 0.0002 off log 27. Fixed with a vectorized mean.
- Held-out test hit infinite NLL: unseen bigrams have probability 0. Fixed with add-1 smoothing.
- Held-out split wasn't random: `names.txt` isn't shuffled, so the last 10% differed from the rest (distribution shift). Fixed with a seeded shuffle.
- Moving notebook code into functions: it silently relied on notebook globals (`sc`, `ec`) that didn't exist in the file.
- Expected `xenc` to be a column vector; it's (228146, 27), one one-hot row per example.
- Compared a loss against 1/27 (a probability) instead of log 27 (the uniform model's loss).
- λ = 100 with lr = 50 diverged to NaN; worked out the stability limit lr·λ < 729 from the update rule.
- Predicted trained probabilities within 0.0001 of the counting model; true only for common characters (overall max gap 0.085).
