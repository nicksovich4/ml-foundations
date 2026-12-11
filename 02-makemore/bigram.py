import itertools
import math
from pathlib import Path

import torch

DATA = Path(__file__).parent / "names.txt"


def load_words(path=DATA):
    with open(path) as f:
        words = f.read().splitlines()
    return words


def build_vocab(words):
    chars = sorted(set("".join(words)))
    stoi = {ch: i + 1 for i, ch in enumerate(chars)}
    stoi["."] = 0
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def count_bigrams(words, stoi):
    counts_tensor = torch.zeros((27, 27), dtype=torch.int32)

    for w in words:
        chs = "." + w + "."
        for c1, c2 in itertools.pairwise(chs):
            counts_tensor[stoi[c1], stoi[c2]] += 1

    return counts_tensor


def to_probs(N, smoothing=0):
    P = (N + smoothing).float()
    P = P / P.sum(1, keepdim=True)
    return P


def nll(P, words, stoi):
    # average of -log P[i1, i2] over every bigram in words (with "." padding)
    # It loops over the words and pairs exactly like count_bigrams, but for each pair:
    # adds -torch.log(P[stoi[c1], stoi[c2]]) to a running total
    # adds 1 to a count
    # negative log likelihood

    running_total = 0.0
    count = 0

    for w in words:
        chs = "." + w + "."
        for c1, c2 in itertools.pairwise(chs):
            running_total -= torch.log(P[stoi[c1], stoi[c2]]).item()
            count += 1

    return running_total / count


def sample(P, itos, n, seed=2147483647):
    g = torch.Generator().manual_seed(seed)
    names = []

    for _ in range(n):
        c = ""
        ix = 0
        name = ""

        while c != ".":
            name += c
            samples = torch.multinomial(
                P[ix], num_samples=1, replacement=True, generator=g
            )
            ix = samples.item()
            c = itos[ix]

        names.append(name)

    return names


if __name__ == "__main__":
    words = load_words()
    stoi, itos = build_vocab(words)
    N = count_bigrams(words, stoi)
    P = to_probs(N)
    print(f"uniform NLL: {math.log(27):.4f}")
    print(f"bigram NLL:  {nll(P, words, stoi):.4f}")
    print(sample(P, itos, 5))
