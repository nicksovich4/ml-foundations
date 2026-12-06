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

## What I got wrong
- First attempt: used each node's own value as its local derivative, and multiplied by the next node's value instead of its gradient. ([first attempt](img/backprop-first-attempt-incorrect.jpg))
