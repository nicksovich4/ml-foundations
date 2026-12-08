import pytest
from engine import Value


def test_add():
    a = Value(2.0)
    b = Value(-3.0)
    s = a + b
    assert s.data == -1.0
    assert s._prev == {a, b}
    assert s._op == "+"


def test_mul():
    a = Value(2.0)
    b = Value(-3.0)
    product = a * b
    assert product.data == -6.0
    assert product._prev == {a, b}
    assert product._op == "*"


def test_grad():
    a = Value(2.0)
    assert a.grad == 0


def test_tanh():
    a = Value(2.0)
    t = a.tanh()
    assert t.data == pytest.approx(0.96402758007)
    assert t._prev == {a}
    assert t._op == "tanh"


def test_add_backward():
    a = Value(2.0)
    b = Value(-3.0)
    c = a + b
    c.grad = 1
    c._backward()
    assert a.grad == 1
    assert b.grad == 1


def test_mul_backward():
    a = Value(2.0)
    b = Value(-3.0)
    c = a * b
    c.grad = 1
    c._backward()
    assert a.grad == -3.0
    assert b.grad == 2.0


def test_tanh_backward():
    x = Value(1.0)
    t = x.tanh()
    y = t * Value(2.0)
    y.grad = 1
    y._backward()
    t._backward()
    assert x.grad == 2 * (1 - t.data**2)
