from engine import Value


def test_add():
    a = Value(2.0)
    b = Value(-3.0)
    s = a + b
    assert s.data == -1.0
    assert s._prev == {a, b}
    assert s._op == '+'


def test_mul():
    a = Value(2.0)
    b = Value(-3.0)
    product = a * b
    assert product.data == -6.0
    assert product._prev == {a, b}
    assert product._op == '*'

def test_grad():
    a = Value(2.0)
    assert a.grad == 0
