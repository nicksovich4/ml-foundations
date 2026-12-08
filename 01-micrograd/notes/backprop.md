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

## What I got wrong
- First attempt: used each node's own value as its local derivative, and multiplied by the next node's value instead of its gradient. ([first attempt](img/backprop-first-attempt-incorrect.jpg))
