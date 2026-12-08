import pytest
from engine import Value
from nn import Neuron


def test_neuron_output_range():
    n = Neuron(3)
    out = n([1.0, -2.0, 0.5])
    assert -1.0 <= out.data <= 1.0


def test_neuron_parameters():
    n = Neuron(3)
    assert len(n.parameters()) == 4


def test_neuron_matches_board():
    n = Neuron(2)
    n.w = [Value(-3.0), Value(1.0)]
    n.b = Value(6.8813735870195432)
    out = n([2.0, 0.0])
    out.backward()
    assert out.data == pytest.approx(0.7071067811865476)
    assert n.b.grad == pytest.approx(0.5)
    assert n.w[0].grad == pytest.approx(1.0)
    assert n.w[1].grad == pytest.approx(0.0)
