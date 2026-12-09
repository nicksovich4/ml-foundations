# Neural net building blocks

## Tensors vs. Value
A tensor is an n-dimensional array: scalar (0-D), vector (1-D), matrix (2-D), and up (e.g. a batch of images, `(32, 3, 224, 224)`). My `Value` is a single scalar; a PyTorch `Tensor` holds many numbers plus a dtype, a device (CPU/GPU) and autograd tracking (`requires_grad`).

## Why `.double()` in the PyTorch comparison
Python floats are float64 (~16 significant digits); PyTorch defaults to float32 (~7). Without `.double()`, PyTorch and `Value` disagree around the 7th digit, and a 1e-6 comparison can fail on rounding alone.

## Neuron
- `nin` weights and a bias, each a `Value` initialized uniformly in [−1, 1].
- `__call__(x)`: tanh(w·x + b), with `sum((wi * xi for wi, xi in zip(self.w, x)), self.b)`.
- `x` can be plain floats or `Value`s; the plain-number handling in `__mul__`/`__add__` makes both work.
- `parameters()` returns weights + [bias] as one flat list (nin + 1 items) for training to loop over.

The board example's bias, 6.8813…, is 6 + ln(1 + √2): it makes n = ln(1 + √2), so o = tanh(n) = 1/√2 and 1 − o² = 0.5 exactly. That's why all the gradients were round numbers.

## Layer
- `nout` neurons, all reading the same `nin` inputs, so the weights form an `nout × nin` matrix (the shape that shows up with tensors).
- Output: one value per neuron (a single `Value` when `nout == 1`).
- Neurons in a list, not a set: order matters, because the next layer's weights pair with outputs by position.

## MLP
- `sizes = [nin] + nouts`; one `Layer` per consecutive pair, e.g. `MLP(3, [4, 4, 1])` → 3→4, 4→4, 4→1.
- Forward pass chains layers: each layer's output is the next layer's input (a loop, not a comprehension).
- Parameter count: (nin + 1) × nout per layer (+1 is each neuron's bias) → 4·4 + 5·4 + 5·1 = 41.

## Compared with Karpathy's version
- Weighted sum: he wrote `sum(...) + self.b` first, then tightened to `sum(..., self.b)`, same as mine.
- Layer returning a single `Value` for one neuron: he added it after the fact.
- Flattening parameters: he used a loop with `.extend()` first, then a comprehension.
- He named the sizes list `sz`.
- His first training loop skipped zeroing gradients (a bug he catches later). It still worked on 4 examples, which is what makes it dangerous.

## Training loop
1. Forward: predictions, then loss = sum of squared errors (0 when every prediction hits its target; squared so errors can't cancel and big misses cost more).
2. Zero gradients, otherwise `+=` piles each backward pass onto the last.
3. `loss.backward()`. Backward lives on the loss, the end of one graph that contains every parameter, not on the model.
4. Update: `p.data -= lr * p.grad`. Minus because the gradient points uphill.

`train()` in `train.py` takes the model, data, steps and lr, and returns the loss per step. Result with lr = 0.05: loss 7.73 → 0.056 in 20 steps; predictions within ~0.15 of [1, −1, −1, 1].

## Learning-rate experiments (20 steps)
| lr | Result |
|----|--------|
| 0.005 | Too slow: loss 7.73 → 4.03; 4th prediction still the wrong sign |
| 0.05 | Smooth, steady decrease |
| 0.5 | Overshot (loss rose 3.41 → 7.13 at step 2), then got lucky and hit 0.0001 |

A loss of 0.0001 on 4 examples is memorization; with no held-out data there's no evidence of generalization.

## Gradient check against PyTorch
`test_vs_torch.py` builds the same graph in micrograd and in PyTorch (float64, `requires_grad=True` on the inputs only) and asserts that values and gradients match to 1e-6: the neuron, plus a compound expression using +, *, pow, -, exp, / and tanh with a reused input. Hand-computed tests check against my own arithmetic; this checks against an independent, trusted implementation.

## Moons
- `make_moons(200, noise=0.1)`, labels mapped to ±1, first 150 train / last 50 test (make_moons shuffles).
- Loss switched to mean squared error: a summed loss scales with dataset size, and so do the gradients. Default lr raised 0.05 → 0.2 so the tiny dataset trains identically.
- lr 0.2, 20 steps: 94.7% train, 100% test, but the loss bounced (overshoot).
- lr 0.1, 100 steps: smooth decrease to 0.043; 99.3% train, 100% test; ~0.8 s/step in pure Python.
- 100% on 50 test points isn't proof of perfection: one error moves it 2 points, and zero errors in 50 gives a 95% upper bound of ~6% error (rule of three).

## What I got wrong
- Created weights and bias as plain floats: they can't hold gradients, so nothing would learn.
- Used `math.tanh`, which returns a float and breaks the graph. Anything that needs a gradient must stay a `Value` end to end (same failure as `.item()` or converting to NumPy mid-computation in PyTorch).
- Wrote `self.w.zip(x)`: `zip` is a built-in function, not a list method.
- Layer: zipped neurons with inputs, giving each neuron one input. Every neuron sees the whole input vector.
- Layer: stored neurons in a set (unordered), which would scramble outputs.
- MLP: applied every layer to the original `x` instead of chaining them.
- Parameter count: added the bias +1 to nout as well as nin (got 36 instead of 41).
- Syntax from other languages: `cond ? a : b`, `0 until n`, `.head`. Python: `a if cond else b`, `range(n)`, `[0]`.
- `zero_grad`: forgot `self` and called `self.parameters` without `()`.
- Training: took `.data` of predictions, so the loss was a float with no graph. Same lesson as `math.tanh`: only pull out floats for logging.
- Loss: `sum(y - pred)` without squaring lets errors cancel.
- Predicted the loss would drop "by less than the step size" without reasoning; the estimate is ΔL ≈ −lr · Σ grad².
- Read lr = 0.5 as "goes quickly to near zero" and missed that the loss went up at step 2.
- PyTorch test: three assertions compared a value to itself (`w1.grad == approx(w1.grad)`), so they could never fail. Check that a test fails when the code is broken.
- Passed tensors to `pytest.approx` without `.item()` (TypeError: iteration over a 0-d tensor).
- Compared the output's `.grad` (always 1.0) with torch's output value, instead of `.data`.
- Moons with a summed loss: lr 0.2 took a ~37x-too-big step, tanh saturated (derivative ≈ 0), and the network got stuck predicting one class. Diagnosed from the numbers: loss exactly 300 = 75 × 4, accuracy exactly 50%.
- `accuracy()`: wrote `def f(a, b) = ...` (not Python) and compared a `Value` with `>` (needs `.data`).
