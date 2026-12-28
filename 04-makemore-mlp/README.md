# 04 — makemore (MLP)

A character-level MLP language model on the names dataset, following [Bengio et al., 2003](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf), written from memory after Andrej Karpathy's Zero to Hero lecture [Building makemore Part 2: MLP](https://www.youtube.com/watch?v=TCH_1BHY58I).

## What's here
- `mlp.py`: loading names, the vocabulary, the dataset (3-character context window), a deduplicated, seeded 80/10/10 train/dev/test split by name, and the model: `init_params` (sizes as arguments), `forward`, `evaluate` (no gradients) and `train` (seeded minibatches, returns the per-step losses). Sampling comes later in the lecture.
- `test_mlp.py`: dataset shapes, the first "emma" examples, split sizes, no name in two splits, a deterministic split, parameter counts (as a formula, for two model sizes), forward-pass shapes, training beats uniform guessing, and deterministic training.
- `makemore_mlp.ipynb`: building the model step by step: embeddings, hidden layer, loss, training loops and the learning-rate sweep.

## Run
```bash
uv run pytest 04-makemore-mlp
```

## Results so far
- **Duplicates:** `names.txt` has 32,033 lines but only 29,494 unique names; 2,539 names appear twice. Without deduplication, one copy can land in training and the other in dev or test, so dev and test loss look better than they should.
- **Saturation:** at initialization, 38% of hidden activations are saturated (|h| > 0.99). Revisit in Part 3.
- **Numerical stability:** the hand-written loss breaks when 100 is added to the logits; `F.cross_entropy` doesn't.
- **Minibatches:** a full-batch step takes 0.125 s and a 32-example minibatch step about 0.2 ms. About 2,000 minibatch steps reached a full-data loss of 2.56. That model trained on all the data, before the split, so it isn't a dev number.
- **Learning rate:** the sweep from 10⁻³ to 10⁰ puts the bottom of the loss valley at about 10⁻¹ to 10⁻⁰·⁷, so lr ≈ 0.1–0.2.
- **First split run:** emb 2, hidden 100, lr 0.1, 30,000 steps: train 2.3905, dev 2.3922. Train and dev are almost equal, so the model is underfitting and has room to grow. Not yet directly comparable to the bigram's 2.458, which used a different held-out set that still contained duplicates.

## Results
- Baseline to beat: bigram model held-out NLL 2.458 (from 02-makemore)
- MLP dev NLL: TODO
- MLP test NLL (evaluated once, at the end): TODO
- Sample names: TODO

## What I got wrong
- Split the names without deduplicating them. The no-overlap test caught 2,539 names that would have leaked across splits.
- Used float cut points for list slices; they need `int()`.
- Re-ran the import after editing `mlp.py`; the kernel kept the old module. Fix: restart, or `%autoreload 2`.
- Wrote `+=` instead of `-=` in the update (gradient ascent), and applied the update only to the last parameter.
- Forgot `requires_grad` after re-creating the parameters.
- Plotted `loss` instead of `lossi`, and recorded the learning rates instead of their exponents in the sweep.
- A typo (`llogits`) made my evaluation function silently pick up the notebook's leftover global `logits`. It failed only because the shapes happened not to match. Moving the code into `mlp.py` turns this kind of mistake into a `NameError`.
- My first `init_params` accepted size arguments but still hard-coded 2, 6 and 100.
- Put `return losses` inside the training loop, so `train` ran one step. A test that `len(losses) == steps` now catches this.
- Hand-computed the (10, 300) parameter count as 6,097 by plugging in the wrong hidden size; the right answer is 17,697. That's why tests use the formula, not hand-computed numbers.
