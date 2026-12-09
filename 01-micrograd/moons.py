import random

from nn import MLP
from sklearn.datasets import make_moons
from train import train


def accuracy(model, xs, ys):
    # fraction of examples where the prediction's sign matches the label
    predictions = [model(xi) for xi in xs]

    def same_sign(a, b):
        return (a > 0) == (b > 0) and (a != 0 and b != 0)

    num_sign_matches = 0

    for predi, yi in zip(predictions, ys):
        if same_sign(predi.data, yi):
            num_sign_matches += 1

    return num_sign_matches / len(ys)


if __name__ == "__main__":
    random.seed(0)
    X, y = make_moons(n_samples=200, noise=0.1, random_state=0)
    xs = [[float(a), float(b)] for a, b in X]
    ys = [1.0 if label == 1 else -1.0 for label in y]

    xs_train, ys_train = xs[:150], ys[:150]
    xs_test, ys_test = xs[150:], ys[150:]

    model = MLP(2, [16, 16, 1])
    print(model)
    print(f"parameters: {len(model.parameters())}")

    losses = train(model, xs_train, ys_train, steps=100, lr=0.1)
    for step, loss in enumerate(losses):
        print(f"step {step:3d}  loss {loss:.4f}")

    print(f"train accuracy: {accuracy(model, xs_train, ys_train):.2%}")
    print(f"test accuracy:  {accuracy(model, xs_test, ys_test):.2%}")
