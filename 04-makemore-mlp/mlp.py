# import random
from pathlib import Path

import torch

# import torch.nn.functional as F

DATA = Path(__file__).parent / "names.txt"
BLOCK_SIZE = 3  # characters of context


def load_words(path=DATA):
    with open(path) as f:
        return [w for w in f.read().splitlines() if w]


def build_vocab(words):
    chars = sorted(set("".join(words)))
    stoi = {ch: i + 1 for i, ch in enumerate(chars)}
    stoi["."] = 0
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def build_dataset(words, stoi, block_size=BLOCK_SIZE):
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + ".":
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]

    return torch.tensor(X), torch.tensor(Y)


# Later, as the lecture goes on:
# def init_params(...)  -> C, W1, b1, W2, b2
# def forward(params, X) -> logits
# def train(params, X, Y, steps, lr, batch_size) -> losses
# def sample(params, itos, n) -> names


if __name__ == "__main__":
    words = load_words()
    stoi, itos = build_vocab(words)
    X, Y = build_dataset(words, stoi)
    print(X.shape, Y.shape)  # predict first
