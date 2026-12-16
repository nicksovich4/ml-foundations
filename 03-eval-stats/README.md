# 03 — eval statistics

Error bars for eval results, written from scratch after Evan Miller's [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640): how sure can you be about a model's score, and about the difference between two models?

## What's here
- `eval_stats.py`: standard error, normal and Wilson confidence intervals, paired difference between two models, McNemar's test
- `test_eval_stats.py`: tests
- `notes/`: derivations and what I got wrong

## Run
```bash
uv run pytest 03-eval-stats
```

## Results
- 72% vs. 68% on the same 200 questions (130 both right, 14 only A, 6 only B, 50 neither): **not a significant difference.**
  - Unpaired (models treated as independent): SE of the difference 0.046, z = 0.87.
  - Paired (per-question differences): SE 0.022, half as large, so z = 1.80. Pairing removes the noise from question difficulty, which both models share.
  - Exact McNemar test on the 20 disagreements: p = 0.115. The paired test's normal approximation gives p ≈ 0.072; with only 20 disagreements the exact test is the one to trust.
- Moons, 100% on 50 held-out points: Wilson 95% interval (0.929, 1.0), so the true accuracy could plausibly be as low as ~93%. The normal interval collapses to (1.0, 1.0) at 50/50, and at 49/50 its upper bound is 1.019, above 100%; Wilson fixes both.

## What I got wrong
- Reused the 0/1 standard-error formula √(p(1−p)/n) for paired differences, which take values −1, 0, +1. It would have understated the SE by about a third (0.014 vs 0.022) and made the difference look significant.
- Unfinished tests written as `...` passed, because they asserted nothing. Switched to `pytest.fail("not written yet")` so they show red.
- In `mcnemar`: assigned to `sum`, which made Python treat the built-in `sum` as a local for the whole function (UnboundLocalError); divided by 2^k instead of 2^m; assigned the second count to the wrong name.
