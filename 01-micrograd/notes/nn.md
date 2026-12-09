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

## What I got wrong
- Created weights and bias as plain floats: they can't hold gradients, so nothing would learn.
- Used `math.tanh`, which returns a float and breaks the graph. Anything that needs a gradient must stay a `Value` end to end (same failure as `.item()` or converting to NumPy mid-computation in PyTorch).
- Wrote `self.w.zip(x)`: `zip` is a built-in function, not a list method.
- Layer: zipped neurons with inputs, giving each neuron one input. Every neuron sees the whole input vector.
- Layer: stored neurons in a set (unordered), which would scramble outputs.
- MLP: applied every layer to the original `x` instead of chaining them.
- Parameter count: added the bias +1 to nout as well as nin (got 36 instead of 41).
- Syntax from other languages: `cond ? a : b`, `0 until n`, `.head`. Python: `a if cond else b`, `range(n)`, `[0]`.
