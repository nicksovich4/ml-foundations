import random

from nn import MLP

# Karpathy's tiny dataset (from the video)
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0]


# model is the neural network to train, e.g. our MLP
# xs are the inputs
# ys are the target outputs
# steps is how many times to run the 4-step loop
# lr is learning rate
def train(model, xs, ys, steps=20, lr=0.2):
    losses = []
    for step in range(steps):
        # forward: predictions, then loss = sum of squared errors
        predictions = [model(x) for x in xs]
        loss = sum((yi - predi) ** 2 for yi, predi in zip(ys, predictions)) / len(ys)

        # zero_grad
        model.zero_grad()

        # backward
        loss.backward()

        # update every parameter
        for p in model.parameters():
            p.data -= lr * p.grad

        losses.append(loss.data)
    return losses


if __name__ == "__main__":
    random.seed(0)
    model = MLP(3, [4, 4, 1])
    losses = train(model, xs, ys)
    for step, loss in enumerate(losses):
        print(f"step {step:2d}  loss {loss:.4f}")
    print("predictions:", [model(x).data for x in xs])
