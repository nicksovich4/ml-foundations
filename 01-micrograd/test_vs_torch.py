import pytest
import torch
from engine import Value


def test_neuron_matches_torch():
    # micrograd
    x1, x2 = Value(2.0), Value(0.0)
    w1, w2 = Value(-3.0), Value(1.0)
    b = Value(6.8813735870195432)
    o = (x1 * w1 + x2 * w2 + b).tanh()
    o.backward()

    # torch: same graph, float64
    tx1 = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    tx2 = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    tw1 = torch.tensor(-3.0, dtype=torch.float64, requires_grad=True)
    tw2 = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(6.8813735870195432, dtype=torch.float64, requires_grad=True)
    to = (tx1 * tw1 + tx2 * tw2 + tb).tanh()
    to.backward()

    assert o.data == pytest.approx(to.item(), abs=1e-6)
    assert x1.grad == pytest.approx(tx1.grad.item(), abs=1e-6)
    assert x2.grad == pytest.approx(tx2.grad.item(), abs=1e-6)
    assert w1.grad == pytest.approx(tw1.grad.item(), abs=1e-6)
    assert w2.grad == pytest.approx(tw2.grad.item(), abs=1e-6)
    assert b.grad == pytest.approx(tb.grad.item(), abs=1e-6)


def test_compound_expression_matches_torch():
    # micrograd
    a, b = Value(-4.0), Value(2.0)
    c = a + b
    d = a * b + b**3
    e = (c - d).exp()
    f = e / (d + 1)
    g = f.tanh()
    g.backward()

    # torch: rebuild the exact same expression with tensors
    ta = torch.tensor(-4.0, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    tc = ta + tb
    td = ta * tb + tb**3
    te = (tc - td).exp()
    tf = te / (td + 1)
    tg = tf.tanh()
    tg.backward()

    # assert g matches, and a.grad, b.grad match
    assert g.data == pytest.approx(tg.item(), abs=1e-6)
    assert a.grad == pytest.approx(ta.grad.item(), abs=1e-6)
    assert b.grad == pytest.approx(tb.grad.item(), abs=1e-6)
