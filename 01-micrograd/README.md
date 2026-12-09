# 01 — micrograd

A scalar autograd engine and a small neural-net library, written from memory after Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) and his [Zero to Hero lecture on it](https://www.youtube.com/watch?v=VMj-3S1tku0).

## What's here
- `engine.py`: `Value`, scalar autograd (+, *, pow, exp, tanh, −, /) with `backward()` via topological sort
- `nn.py`: `Neuron`, `Layer`, `MLP`, `zero_grad()`
- `train.py`: training loop (MSE, gradient descent) and Karpathy's 4-example dataset
- `moons.py`: `MLP(2, [16, 16, 1])` on `make_moons`
- `notes/`: derivations by hand, and what I got wrong

## Run
```bash
uv run pytest 01-micrograd
uv run python 01-micrograd/train.py
uv run python 01-micrograd/moons.py   # ~80 s, pure Python
```

## Results
- Gradients match PyTorch (float64) to 1e-6 on a neuron and on a compound expression using every op.
- Tiny dataset: loss falls steadily; predictions end within ~0.15 of [1, −1, −1, 1].
- Moons (200 points, noise 0.1, 150/50 split, lr 0.1, 100 steps): 99.3% train, 100% test accuracy. With 50 test points and zero errors, the 95% upper bound on test error is ~6%.

## What I got wrong (highlights; full list in `notes/`)
- Backprop: used each node's own value instead of the other input's.
- Tests: expected values computed by hand, and wrong; three assertions compared a value to itself and could never fail.
- Broke the graph with `.data` and `math.tanh` mid-computation.
- Summed (not mean) loss over 150 points: huge first step, tanh saturated, stuck at 50% accuracy with loss exactly 300 = 75 × 4.
