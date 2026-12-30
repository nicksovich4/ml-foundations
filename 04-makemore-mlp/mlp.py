import random
from pathlib import Path

import torch
import torch.nn.functional as F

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


def split_words(words, seed=42, train_frac=0.8, dev_frac=0.1):
    """Shuffle a copy of the names with a fixed seed and split into train/dev/test."""
    unique = sorted(set(words))
    random.Random(seed).shuffle(unique)
    # compute the two cut points, return (train, dev, test)
    num_words = len(set(words))
    begin_dev = int(train_frac * num_words)
    begin_test = int((train_frac + dev_frac) * num_words)
    train = unique[0:begin_dev]
    dev = unique[begin_dev:begin_test]
    test = unique[begin_test:]
    return (train, dev, test)


def init_params(emb_dim=2, hidden=100, block_size=3, seed=2147483647, vocab_size=27):
    # C, W1, b1, W2, b2
    g = torch.Generator().manual_seed(seed)
    C = torch.randn((vocab_size, emb_dim), generator=g)
    W1 = torch.randn((block_size * emb_dim, hidden), generator=g)
    b1 = torch.randn((hidden,), generator=g)
    W2 = torch.randn((hidden, vocab_size), generator=g)
    b2 = torch.randn((vocab_size,), generator=g)
    params = [C, W1, b1, W2, b2]
    for p in params:
        p.requires_grad = True
    return params


def forward(params, X):
    # logits
    C, W1, b1, W2, b2 = params
    emb = C[X]
    flat = emb.view(X.shape[0], -1)
    h = (flat @ W1 + b1).tanh()
    logits = h @ W2 + b2
    return logits


def evaluate(params, X, Y):
    """Full-data loss with the current parameters. No gradients, no update."""
    with torch.no_grad():
        logits = forward(params, X)
        loss = F.cross_entropy(logits, Y)  # cross-entropy against Y
    return loss.item()


def train(params, X, Y, steps, lr, batch_size=32, seed=2147483647):
    losses = []
    g = torch.Generator().manual_seed(seed)
    for step in range(steps):
        ix = torch.randint(0, X.shape[0], (batch_size,), generator=g)
        logits = forward(params, X[ix])
        loss = F.cross_entropy(logits, Y[ix])

        for p in params:
            p.grad = None

        loss.backward()

        for p in params:
            p.data -= lr * p.grad

        losses.append(loss.item())

    return losses


def sample(params, itos, n, block_size=3, seed=2147483647):
    g = torch.Generator().manual_seed(seed)

    names = []

    with torch.no_grad():
        for i in range(n):
            name_is_finished = False
            context = [0] * block_size
            name = ""
            while not name_is_finished:
                logits = forward(params, torch.tensor([context]))
                probs = F.softmax(logits, dim=1)
                next_char_index = torch.multinomial(
                    probs, num_samples=1, generator=g
                ).item()
                context = context[1:] + [next_char_index]

                if next_char_index != 0:
                    name = name + itos[next_char_index]

                name_is_finished = next_char_index == 0
            names.append(name)

    return names


if __name__ == "__main__":
    words = load_words()
    stoi, itos = build_vocab(words)
    X, Y = build_dataset(words, stoi)
    print(X.shape, Y.shape)  # predict first
