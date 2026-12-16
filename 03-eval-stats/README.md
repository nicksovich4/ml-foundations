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
- 72% vs. 68% on the same 200 questions: is it a real difference? TODO
- Moons, 100% on 50 held-out points: honest 95% interval? TODO

## What I got wrong
- TODO
