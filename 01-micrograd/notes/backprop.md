# Backprop by hand

## Chain rule
![Chain rule](img/chain-rule.jpg)

For d = ab + c with dL/dd = −2: dL/da = b · dL/dd = 6, dL/db = a · dL/dd = −4, dL/dc = 1 · dL/dd = −2.

## Full graph: L = (ab + c) · f
![Backprop by hand](img/backprop-by-hand.jpg)

a = 2, b = −3, c = 10, f = −2 → e = −6, d = 4, L = −8.

| node | grad |
|------|------|
| L | 1 |
| d | −2 |
| f | 4 |
| e | −2 |
| c | −2 |
| a | 6 |
| b | −4 |

Rules:
- `*`: input grad = other input's value × output's grad
- `+`: input grad = output's grad

## Neuron with tanh

![Neuron backprop](img/neuron-backprop.jpg)

x1 = 2, x2 = 0, w1 = −3, w2 = 1, b ≈ 6.8814
n = x1·w1 + x2·w2 + b ≈ 0.8814, o = tanh(n) ≈ 0.7071

Through tanh: do/dn = 1 − tanh²(n) = 1 − o² = 1 − 0.7071² ≈ 0.5.
Only the output o is needed, which the forward pass already computed.

| node | grad |
|------|------|
| o | 1 |
| n, b, x1w1 + x2w2, x1w1, x2w2 | 0.5 |
| x1 | w1 · 0.5 = −1.5 |
| w1 | x1 · 0.5 = 1 |
| x2 | w2 · 0.5 = 0.5 |
| w2 | x2 · 0.5 = 0 |

Why w2's gradient is 0: w2 feeds a multiplication with x2, so do/dw2 = do/d(x2w2) · x2 = 0.5 · 0 = 0. Because x2 = 0, changing w2 has no effect on o, so w2 gets no learning signal from this input. Gradient descent won't update it until it sees an example where x2 ≠ 0.

## Automating backprop

Each operation attaches a closure, `out._backward`, that pushes `out.grad` to its inputs using the local rule:
- `+`: `self.grad += out.grad`, `other.grad += out.grad`
- `*`: `self.grad += other.data * out.grad`, `other.grad += self.data * out.grad`
- `tanh`: `self.grad += (1 - out.data**2) * out.grad`

`backward()` builds a topological order with a depth-first search (visit inputs first, then append the node; a `visited` set prevents duplicates), sets `self.grad = 1`, then calls `_backward` on each node in reverse order. Reverse order guarantees a node's gradient is complete before it's passed on.

Gradients use `+=` because a value used in several places gets the sum of the gradients from each path (the multivariable chain rule): d(a + a)/da = 2. That's also why `grad` starts at 0.

## More operations

- Plain numbers: wrap `other` in a `Value` if it isn't one, so `a + 1` and `a * 2` work.
- `__radd__` / `__rmul__`: for `2 * a`, Python tries `int.__mul__` first, then falls back to `a.__rmul__(2)`. Safe to swap order because + and * are commutative.
- `exp`: local derivative is eˣ itself, so backward reuses `out.data`.
- `__pow__` (plain-number k): local derivative k · xᵏ⁻¹.
- `-a = a * -1`, `a - b = a + (-b)`, `a / b = a * b**-1`: no new backward logic.
- Check: tanh built as (e²ˣ − 1)/(e²ˣ + 1) gives the same value and gradient as the direct `tanh`. Two different graphs agreeing is strong evidence every op's backward is right.

## What I got wrong
- First attempt: used each node's own value as its local derivative, and multiplied by the next node's value instead of its gradient. ([first attempt](img/backprop-first-attempt-incorrect.jpg))
- `*` backward: gave `other` its own value instead of `self.data` (the same "other input" mix-up, now in code).
- `tanh` backward: added only 1 − t², forgetting × `out.grad`. Invisible when tanh is the last node (out.grad = 1); caught by putting tanh mid-graph.
- Topological sort: `visited.add` and `append` were outside the `if`, so shared nodes were added twice and their gradients came out too large. The result depended on set iteration order, so the bug was nondeterministic.
- Test expectations: asserted d(a + a)/da = 1 (it's 2), and left out the ×3 from two paths for the shared node. Lesson: write expected values as formulas, not hand-computed numbers.
- `__rsub__` / `__rtruediv__` returned `other - self` / `other / self`, which call the same reversed method again: infinite recursion. Rewrote them with ops `Value` handles directly (`-self + other`, `self**-1 * other`).
- Again computed test expectations by hand and got four wrong (signs, 1/a vs 1/b). Write expected values as formulas.
