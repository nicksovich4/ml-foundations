import math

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
    assert t.data == pytest.approx(math.tanh(2))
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


def test_backward_neuron():
    x1, x2 = Value(2.0), Value(0.0)
    w1, w2 = Value(-3.0), Value(1.0)
    b = Value(6.8813735870195432)
    n = x1 * w1 + x2 * w2 + b
    o = n.tanh()
    o.backward()
    assert x1.grad == pytest.approx(-1.5)
    assert w1.grad == pytest.approx(1)
    assert x2.grad == pytest.approx(0.5)
    assert w2.grad == pytest.approx(0)
    assert b.grad == pytest.approx(0.5)


def test_backward_add_same_node_twice():
    a = Value(3.0)
    b = a + a
    b.backward()
    assert a.grad == 2


def test_backward_shared_node():
    x = Value(0.5)
    h = x.tanh()
    y = h + h * Value(2.0)
    y.backward()
    assert x.grad == pytest.approx(3 * (1 - h.data**2))


def test_add_constant():
    a = Value(3.0)
    b = a + 1
    b.backward()
    assert b.data == 4.0
    assert a.grad == 1.0


def test_radd_constant():
    a = Value(3.0)
    b = 1 + a
    b.backward()
    assert b.data == 4.0
    assert a.grad == 1.0


def test_mul_constant():
    a = Value(3.0)
    b = a * 2
    b.backward()
    assert b.data == 6.0
    assert a.grad == 2.0


def test_rmul_constant():
    a = Value(3.0)
    b = 2 * a
    b.backward()
    assert b.data == 6.0
    assert a.grad == 2.0


def test_exp():
    x = Value(1.0)
    y = x.exp()
    y.backward()
    assert y.data == pytest.approx(math.e)
    assert x.grad == pytest.approx(math.e)


def test_pow():
    x = Value(3.0)
    y = x**2
    y.backward()
    assert y.data == 9.0
    assert x.grad == 6.0


def test_pow_negative():
    x = Value(2.0)
    y = x**-1
    y.backward()
    assert y.data == 0.5
    assert x.grad == -0.25


def test_sub():
    a, b = Value(5.0), Value(3.0)
    c = a - b
    c.backward()
    assert c.data == 2.0
    assert a.grad == 1
    assert b.grad == -1


def test_rsub():
    a = Value(3.0)
    c = 10 - a
    c.backward()
    assert c.data == 7.0
    assert a.grad == -1


def test_truediv():
    a, b = Value(6.0), Value(3.0)
    c = a / b
    c.backward()
    assert c.data == 2.0
    assert a.grad == pytest.approx(1.0 / 3.0)
    assert b.grad == pytest.approx(-2.0 / 3.0)


def test_rtruediv():
    a = Value(4.0)
    c = 1 / a
    c.backward()
    assert c.data == 0.25
    assert a.grad == -0.0625


def test_tanh_from_pieces_matches_tanh():
    x1 = Value(0.5)
    e = (2 * x1).exp()
    t1 = (e - 1) / (e + 1)
    t1.backward()

    x2 = Value(0.5)
    t2 = x2.tanh()
    t2.backward()
    assert t1.data == pytest.approx(t2.data)
    assert x1.grad == pytest.approx(x2.grad)
