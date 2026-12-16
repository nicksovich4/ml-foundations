# 04 — makemore (MLP)

A character-level MLP language model on the names dataset, following [Bengio et al., 2003](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf), written from memory after Andrej Karpathy's Zero to Hero lecture "Building makemore Part 2: MLP" (TODO: link the video).

## What's here
- `mlp.py`: dataset with a fixed context window, embedding table, tanh hidden layer, cross-entropy loss, minibatch training, sampling
- `test_mlp.py`: tests
- `notes/`: derivations and what I got wrong

## Run
```bash
uv run pytest 04-makemore-mlp
uv run python 04-makemore-mlp/mlp.py
```

## Results
- Baseline to beat: bigram model held-out NLL 2.458 (from 02-makemore)
- MLP dev NLL: TODO
- MLP test NLL (evaluated once, at the end): TODO
- Sample names: TODO

## What I got wrong
- TODO
