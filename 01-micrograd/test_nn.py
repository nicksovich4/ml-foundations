import math
import random

import pytest
from engine import Value
from nn import MLP, Layer, Neuron
from train import train, xs, ys


def test_neuron_output_range():
    random.seed(0)
    n = Neuron(3)
    out = n([1.0, -2.0, 0.5])
    assert -1.0 <= out.data <= 1.0


def test_neuron_parameters():
    random.seed(0)
    n = Neuron(3)
    assert len(n.parameters()) == 4


def test_neuron_matches_board():
    random.seed(0)
    n = Neuron(2)
    n.w = [Value(-3.0), Value(1.0)]
    n.b = Value(6 + math.log(1 + math.sqrt(2)))
    out = n([2.0, 0.0])
    out.backward()
    assert out.data == pytest.approx(1 / math.sqrt(2))
    assert n.b.grad == pytest.approx(0.5)
    assert n.w[0].grad == pytest.approx(1.0)
    assert n.w[1].grad == pytest.approx(0.0)


def test_layer_output_count():
    random.seed(0)
    layer = Layer(3, 4)
    out = layer([1.0, -2.0, 0.5])
    assert len(out) == 4


def test_mlp_parameter_count():
    random.seed(0)
    mlp = MLP(3, [4, 4, 1])
    # (nin + 1) * nout for each layer.
    # this should be nin, nouts = (3,4), (4,4) and (4,1)
    # and nin+1, nouts = (4,4), (5, 4) and (5, 1).
    # so 4*4 + 5*4 + 5*1 = 16 + 20 + 5 = 41
    assert len(mlp.parameters()) == 41


def test_mlp_output_and_grads():
    random.seed(0)
    mlp = MLP(3, [4, 4, 1])
    out = mlp([1.0, -2.0, 0.5])
    out.backward()
    assert -1 <= out.data <= 1
    for p in mlp.parameters():
        assert p.grad != 0.0


def test_zero_grad():
    random.seed(0)
    mlp = MLP(3, [4, 4, 1])
    mlp([1.0, -2.0, 0.5]).backward()
    mlp.zero_grad()
    for p in mlp.parameters():
        assert p.grad == 0.0


def test_training_reduces_loss():
    random.seed(0)
    mlp = MLP(3, [4, 4, 1])
    losses = train(mlp, xs, ys, steps=20)
    final_loss = losses[len(losses) - 1]
    first_loss = losses[0]
    assert final_loss < 0.5 * first_loss
