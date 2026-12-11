import math
import random

import pytest
import torch
from bigram import build_vocab, count_bigrams, load_words, nll, to_probs


@pytest.fixture(scope="module")
def words():
    return load_words()


@pytest.fixture(scope="module")
def stoi(words):
    return build_vocab(words)[0]


@pytest.fixture(scope="module")
def counts(words, stoi):
    return count_bigrams(words, stoi)


@pytest.fixture(scope="module")
def probs(counts):
    return to_probs(counts)


def test_counts_total(words, counts):
    assert counts.sum() == sum(len(w) + 1 for w in words)


def test_start_end_cell_is_zero(counts):
    assert counts[0, 0] == 0


def test_rows_sum_to_one(probs):
    assert torch.allclose(probs.sum(1), torch.ones(27))


def test_uniform_nll(words, stoi):
    p_uniform = torch.full((27, 27), 1 / 27)
    assert nll(p_uniform, words, stoi) == pytest.approx(math.log(27))


def test_bigram_beats_uniform(words, stoi, probs):
    assert nll(probs, words, stoi) < math.log(27)


def test_sampling_matches_probs(probs):
    g = torch.Generator().manual_seed(0)
    samples = torch.multinomial(
        probs[0], num_samples=100_000, replacement=True, generator=g
    )
    empirical = torch.bincount(samples, minlength=27) / 100_000
    assert (empirical - probs[0]).abs().max() < 0.005


def test_bigram_generalizes(words, stoi):
    shuffled = words[:]
    random.Random(42).shuffle(shuffled)
    split = int(0.9 * len(shuffled))
    train, test = shuffled[:split], shuffled[split:]
    p_train = to_probs(count_bigrams(train, stoi), smoothing=1)
    assert nll(p_train, test, stoi) < math.log(27)
