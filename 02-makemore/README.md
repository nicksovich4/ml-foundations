# 02 — makemore (bigram)

A character-level bigram language model on a dataset of names, written from memory after Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) and his Zero to Hero lecture on it (TODO: link the video).

## What's here
- `bigram.py`: counting model (bigram counts → probabilities → sampling, NLL loss)
- `nn_bigram.py`: the same model as a one-layer neural net trained by gradient descent
- `test_bigram.py`: tests
- `notes/`: derivations and what I got wrong

## Run
```bash
uv run pytest 02-makemore
uv run python 02-makemore/bigram.py
uv run python 02-makemore/nn_bigram.py
```

## Results
- Counting model: average NLL = TODO
- Neural-net model: average NLL = TODO (should match the counting model)
- Sample names: TODO

## What I got wrong
- TODO
