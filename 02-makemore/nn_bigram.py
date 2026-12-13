import itertools

import torch
import torch.nn.functional as F
from bigram import build_vocab, load_words, to_probs


def build_dataset(words, stoi):
    xs, ys = [], []
    for w in words:
        chs = "." + w + "."
        for c1, c2 in itertools.pairwise(chs):
            xs.append(stoi[c1])
            ys.append(stoi[c2])
    return torch.tensor(xs), torch.tensor(ys)


def forward(W, xs):
    # one-hot -> logits -> softmax probs
    xenc = F.one_hot(xs, num_classes=27).float()
    logits = xenc @ W  # mutliply xenc by W
    counts = logits.exp()
    probs = to_probs(counts, smoothing=0)
    return probs


def loss_fn(probs, ys):
    # average NLL of the correct next character
    correct_probs = probs[torch.arange(len(ys)), ys]
    neg_log = -correct_probs.log()
    mean = neg_log.mean()
    return mean


def train(W, xs, ys, steps, lr):
    losses = []
    for _ in range(steps):
        # forward, W.grad = None, backward, update; return losses
        probs = forward(W, xs)
        loss = loss_fn(probs, ys)
        W.grad = None
        loss.backward()
        W.data -= lr * W.grad
        losses.append(loss.item())
    return losses


if __name__ == "__main__":
    words = load_words()
    stoi, itos = build_vocab(words)
    xs, ys = build_dataset(words, stoi)
    print(f"examples: {xs.shape[0]}")  # expect 228,146

    xenc = F.one_hot(xs, num_classes=27).float()
    print(f"xenc shape: {xenc.shape}")  # predict first
    print(f"each row sums to 1: {bool((xenc.sum(1) == 1).all())}")
