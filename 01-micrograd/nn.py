import random

from engine import Value


class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1.0, 1.0)) for _ in range(nin)]
        self.b = Value(random.uniform(-1.0, 1.0))

    def __repr__(self):
        return f"Neuron({len(self.w)})"

    def __call__(self, x):
        wxb = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return wxb.tanh()

    def parameters(self):
        return self.w + [self.b]
