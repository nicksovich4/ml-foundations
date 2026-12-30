# 04 — makemore (MLP)

A character-level MLP language model on the names dataset, following [Bengio et al., 2003](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf), written from memory after Andrej Karpathy's Zero to Hero lecture [Building makemore Part 2: MLP](https://www.youtube.com/watch?v=TCH_1BHY58I).

## What's here
- `mlp.py`: loading names, the vocabulary, the dataset (3-character context window), a deduplicated, seeded 80/10/10 train/dev/test split by name, and the model: `init_params` (sizes as arguments), `forward`, `evaluate` (no gradients) and `train` (seeded minibatches, returns the per-step losses) and `sample` (seeded name generation).
- `test_mlp.py`: dataset shapes, the first "emma" examples, split sizes, no name in two splits, a deterministic split, parameter counts (as a formula, for two model sizes), forward-pass shapes, training beats uniform guessing, deterministic training, and sampling (only a–z, deterministic, non-empty names after training).
- `makemore_mlp.ipynb`: building the model step by step: embeddings, hidden layer, loss, training loops, the learning-rate sweep, the 10-seed experiments, the embedding plot and samples.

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
- **Seed noise:** my first split run (emb 2, hidden 100) gave dev 2.392, but over 10 seeds the same setup gives 2.435 ± 0.029. The first run was a lucky draw, and 3 of the 10 seeds were worse than the bigram. From here on, every result is a mean ± standard deviation over 10 seeds.
- **Embeddings:** with a 2-D embedding, the vowels cluster together, `y` sits next to them, `.` is alone in a corner, and `n` is off by itself (it ends 37% of names).

## Experiments (dev loss, 10 seeds, 30,000 steps)
| Embedding / hidden | Parameters | Training | Dev |
|---|---|---|---|
| 2 / 100 | 3,481 | lr 0.1 | 2.435 ± 0.029 |
| 2 / 300 | 10,281 | lr 0.1 | 2.625 ± 0.075 |
| 10 / 100 | 6,097 | lr 0.1 | 2.332 ± 0.017 |
| 10 / 200 | 11,897 | lr 0.1 | 2.463 ± 0.063 |
| 10 / 100 | 6,097 | 20k at lr 0.1, then 10k at 0.01 | **2.264 ± 0.011** |

- **The bottleneck was the embedding:** a 2-D embedding squeezes 3 characters into 6 numbers. Going to 10-D improved dev by 0.10.
- **Bigger hidden layers were worse at this step budget:** the loss at step 0 grows with the hidden size (19.5 for 100, 26.0 for 300), because each logit sums more random terms. With 100,000 steps, hidden 300 caught up with hidden 100 but didn't beat it.
- **Learning-rate decay** improved dev by 0.069 and reduced the seed-to-seed spread. Train and dev improved equally, so it's better optimization, not extra fitting to the training names.
- **A train–dev gap appeared** with the 10-D embedding: about 0.01, with dev above train in all 10 seeds.

## Results
- Baseline to beat: bigram model held-out NLL 2.458 (from 02-makemore)
- MLP dev NLL: 2.264 ± 0.011 over 10 seeds (emb 10, hidden 100, 20k steps at lr 0.1 then 10k at 0.01). The bigram's 2.458 came from a different held-out set, so the comparison isn't exact.
- MLP test NLL (evaluated once, at the end): 2.273 ± 0.010 over 10 seeds (dev in the same run: 2.262 ± 0.010). The ± is seed-to-seed variation only, since all seeds were scored on the same test names.
- Sample names (seed 0): dexze, loganuraila, kayda, malimi, tainellayk, katha, samiyah, jaler, gotai, moziellano, kerteda, kaley, mess, suen, aviyah, fobs, mhiniel, vtahlas, dash, del. 14 of 20 are new names; 4 are training names; aviyah (dev) and kayda (test) were never seen in training. Still wrong: odd openings (vtahlas) and names that run on (loganuraila), since 3 characters of context can't track length.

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
- Left an old notebook `evaluate` defined, and it shadowed the imported one.
- Predicted hidden 300 would improve dev by about 0.1; it got worse by 0.19, because the step-0 loss grows with the hidden size.
- My first decay run used lr 0.10 instead of 0.01 for the second phase, and reused the seed, so the second phase replayed the first phase's minibatches.
- Predicted decay would reach 2.1–2.2 (it reached 2.26) and would widen the train–dev gap (it didn't change).
