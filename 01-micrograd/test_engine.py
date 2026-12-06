from engine import Value


def test_add():
    a = Value(2.0)
    b = Value(-3.0)
    sum = a + b
    assert sum.data == -1.0
    assert sum._prev == set((a, b))
    assert sum._op == '+'


def test_mul():
    a = Value(2.0)
    b = Value(-3.0)
    product = a * b
    assert product.data == -6.0
    assert product._prev == set((a, b))
    assert product._op == '*'
