import math

import pytest
import torch
import torch.nn.functional as F
from bigram import build_vocab, count_bigrams, load_words, nll, to_probs
from nn_bigram import build_dataset, forward, loss_fn, train


@pytest.fixture(scope="module")
def words():
    return load_words()


@pytest.fixture(scope="module")
def stoi(words):
    return build_vocab(words)[0]


@pytest.fixture(scope="module")
def dataset(words, stoi):
    return build_dataset(words, stoi)


@pytest.fixture(scope="module")
def W():
    g = torch.Generator().manual_seed(2147483647)
    return torch.randn((27, 27), generator=g)


def test_dataset_size(words, dataset):
    xs, ys = dataset
    assert len(xs) == len(ys) == sum(len(w) + 1 for w in words)


def test_first_examples_are_emma(dataset):
    xs, ys = dataset
    assert xs[:5].tolist() == [0, 5, 13, 13, 1]
    assert ys[:5].tolist() == [5, 13, 13, 1, 0]


def test_one_hot_shape_and_rows(dataset):
    xs, _ = dataset
    xenc = F.one_hot(xs, num_classes=27).float()
    assert xenc.shape == (len(xs), 27)
    # assert every row sums to exactly 1
    for row in xenc:
        assert row.sum() == 1.0


def test_forward_shape_and_rows_sum_to_one(dataset, W):
    xs, _ = dataset
    probs = forward(W, xs)
    assert probs.shape == (len(xs), 27)
    assert torch.allclose(probs.sum(1), torch.ones(len(xs)))


def test_forward_matches_softmax(dataset, W):
    xs, _ = dataset
    xenc = F.one_hot(xs, num_classes=27).float()
    expected = F.softmax(xenc @ W, dim=1)
    assert torch.allclose(forward(W, xs), expected)


def test_zero_weights_give_uniform(dataset):
    xs, _ = dataset
    probs = forward(torch.zeros(27, 27), xs)
    assert torch.allclose(probs, torch.full_like(probs, 1 / 27))


def test_loss_zero_weights_is_log27(dataset):
    xs, ys = dataset
    probs = forward(torch.zeros(27, 27), xs)
    assert loss_fn(probs, ys) == pytest.approx(math.log(27))


def test_training_matches_counting(words, stoi, dataset):
    xs, ys = dataset
    count_nll = nll(to_probs(count_bigrams(words, stoi)), words, stoi)

    g = torch.Generator().manual_seed(2147483647)
    W = torch.randn((27, 27), generator=g, requires_grad=True)
    losses = train(W, xs, ys, steps=200, lr=50)

    assert losses[-1] < losses[0]
    assert abs(losses[-1] - count_nll) < 0.05
    assert losses[-1] >= count_nll - 1e-3


def fresh_W():
    g = torch.Generator().manual_seed(2147483647)
    return torch.randn((27, 27), generator=g, requires_grad=True)


def test_reg_raises_nll_above_counting(words, stoi, dataset):
    xs, ys = dataset
    count_nll = nll(to_probs(count_bigrams(words, stoi)), words, stoi)
    losses = train(fresh_W(), xs, ys, steps=200, lr=50, reg=0.01)
    assert losses[-1] > count_nll


def test_stronger_reg_means_higher_nll(dataset):
    xs, ys = dataset
    weak = train(fresh_W(), xs, ys, steps=200, lr=50, reg=0.01)
    strong = train(fresh_W(), xs, ys, steps=200, lr=50, reg=1.0)
    assert strong[-1] > weak[-1]


def test_huge_reg_approaches_uniform(dataset):
    xs, ys = dataset
    losses = train(fresh_W(), xs, ys, steps=200, lr=1, reg=100.0)
    assert abs(losses[-1] - math.log(27)) < 0.05


def test_trained_probs_match_counting(words, stoi, dataset):
    xs, ys = dataset
    counts = count_bigrams(words, stoi)
    P_count = to_probs(counts)

    W = fresh_W()
    train(W, xs, ys, steps=200, lr=50)
    with torch.no_grad():
        P_nn = forward(W, torch.arange(27))

    diff = (P_nn - P_count).abs()
    common_rows = (
        counts.sum(1).topk(5).indices
    )  # the 5 most frequent current characters

    assert diff.max() < 0.1
    assert diff[common_rows].max() < 0.01
