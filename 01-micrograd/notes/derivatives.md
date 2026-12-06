# Derivatives by hand

![Whiteboard derivation](img/derivatives.jpg)

$$f(x) = 3x^2 - 4x + 5 \quad\Rightarrow\quad f'(x) = 6x - 4$$

| x | f'(x) |
|---|-------|
| -3 | -22 |
| 0 | -4 |
| 2/3 | 0 |
| 3 | 14 |

At x = 2/3 the slope is zero: the bottom of the parabola (a minimum, since the x² coefficient is positive).

i## Forward difference (h = 1e-4)

| x | exact | numerical | error |
|---|-------|-----------|-------|
| -3 | -22 | -21.9997 | 3e-4 |
| 0 | -4 | -3.9997 | 3e-4 |
| 2/3 | 0 | 0.0003 | 3e-4 |
| 3 | 14 | 14.0003 | 3e-4 |

Every point is off by exactly 3h, because

$$\frac{f(x+h)-f(x)}{h} = 6x - 4 + 3h$$

The 3h is truncation error, and it doesn't depend on x.

## h sweep at x = 3

| h | forward error | central error |
|---|---------------|---------------|
| 1e-1 | 3.0e-1 | 2.1e-14 |
| 1e-4 | 3.0e-4 | 3.8e-11 |
| 1e-8 | 9.3e-8 | 9.3e-8 |
| 1e-12 | 1.2e-3 | 1.2e-3 |
| 1e-15 | 3.3 | 3.3 |

Forward error shrinks until h ≈ 1e-8, then grows:
- Truncation (3h) shrinks as h shrinks.
- Rounding: f(x+h) and f(x) are both ≈ 20, so subtracting them cancels most of float64's ~16 digits, and dividing by a tiny h magnifies what's left (≈ 1e-16 · 20 / h).
- The two balance near h ≈ √1e-16 ≈ 1e-8.

With exact `Fraction`s the error is exactly 3h at every h, which confirms the turnaround is rounding.

## Central difference

![Central difference derivation](img/central-difference.jpg)

$$\frac{f(x+h)-f(x-h)}{2h} = 6x - 4$$

For a quadratic this is exact: the h² terms cancel. With no truncation left, only rounding remains, so the error grows as h shrinks and the largest h is best. For general functions the truncation error shrinks like h², so the best h is around 1e-5.

## Partial derivatives: d = ab + c

![Partials by hand](img/abc-partials.jpg)

At a = 2, b = −3, c = 10: d = 4, ∂d/∂a = b = −3, ∂d/∂b = a = 2, ∂d/∂c = 1. Confirmed with central differences (h = 1e-5).
- Multiplication: the gradient with respect to one factor is the other factor.
- Addition: the gradient passes through unchanged.

## What I got wrong
- At first I incorrectly calculated by hand that ∂d/∂c = 0. I confused it with "the derivative of a constant is 0."
- Predicted the central-difference float error would only shrink, forgetting that rounding still grows as h shrinks.
