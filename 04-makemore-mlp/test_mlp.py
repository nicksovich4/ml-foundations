import math
import string

import pytest
from mlp import (
    build_dataset,
    build_vocab,
    evaluate,
    forward,
    init_params,
    load_words,
    sample,
    split_words,
    train,
)


@pytest.fixture(scope="module")
def words():
    return load_words()


@pytest.fixture(scope="module")
def stoi(words):
    return build_vocab(words)[0]


@pytest.fixture(scope="module")
def dataset(words, stoi):
    return build_dataset(words, stoi)


def test_dataset_shapes(words, dataset):
    X, Y = dataset
    n = sum(len(w) + 1 for w in words)
    assert X.shape == (n, 3)
    assert Y.shape == (n,)


def test_first_examples_are_emma(dataset):
    X, Y = dataset
    assert X[:5].tolist() == [
        [0, 0, 0],
        [0, 0, 5],
        [0, 5, 13],
        [5, 13, 13],
        [13, 13, 1],
    ]
    assert Y[:5].tolist() == [5, 13, 13, 1, 0]


def test_split_sizes_and_no_overlap(words):
    train, dev, test = split_words(words)
    n = len(set(words))
    assert len(train) + len(dev) + len(test) == n
    assert len(dev) == pytest.approx(0.1 * n, abs=1)
    train_set = set(train)
    dev_set = set(dev)
    test_set = set(test)
    assert train_set.isdisjoint(dev_set)
    assert dev_set.isdisjoint(test_set)
    assert train_set.isdisjoint(test_set)


def test_split_is_deterministic(words):
    # same seed gives the same split; a different seed gives a different one
    train_42, dev_42, test_42 = split_words(words)
    train_42_again, dev_42_again, test_42_again = split_words(words)
    train_43, dev_43, test_43 = split_words(words, seed=43)

    assert train_42 == train_42_again
    assert dev_42 == dev_42_again
    assert test_42 == test_42_again

    assert train_42 != train_43
    assert dev_42 != dev_43
    assert test_42 != test_43


@pytest.mark.parametrize("emb_dim, hidden", [(2, 100), (10, 300)])
def test_param_count(emb_dim, hidden):
    block_size = 3
    vocab_size = 27

    params = init_params(
        emb_dim=emb_dim, hidden=hidden, block_size=block_size, vocab_size=vocab_size
    )
    expected_num_params = (
        vocab_size * emb_dim
        + block_size * emb_dim * hidden
        + hidden
        + hidden * vocab_size
        + vocab_size
    )
    actual_num_params = sum(p.nelement() for p in params)

    assert expected_num_params == actual_num_params
    for p in params:
        assert p.requires_grad


@pytest.mark.parametrize("emb_dim, hidden", [(2, 100), (10, 300)])
def test_forward_shape(dataset, emb_dim, hidden):
    # forward on the first 50 rows of X -> shape (50, 27)
    X, _ = dataset
    params = init_params(emb_dim=emb_dim, hidden=hidden)
    logits = forward(params, X[:50])
    assert logits.shape == (50, 27)


def test_train_lowers_loss(dataset):
    # use a slice (e.g. the first 2,000 rows) to keep it fast
    # evaluate before, train ~500 steps at lr 0.1, evaluate after: after < before
    X, Y = dataset
    params = init_params()
    steps = 1000

    loss_before = evaluate(params, X[:2000], Y[:2000])

    losses = train(params, X[:2000], Y[:2000], steps=steps, lr=0.1)

    loss_after = evaluate(params, X[:2000], Y[:2000])

    assert len(losses) == steps
    assert loss_after < loss_before
    assert loss_after < math.log(27)


def test_train_is_deterministic(dataset):
    # two fresh init_params + train runs with the same seeds -> identical final loss
    X, Y = dataset
    params = init_params()
    params2 = init_params()
    steps = 1000

    losses = train(params, X[:2000], Y[:2000], steps=steps, lr=0.1, seed=123)
    losses2 = train(params2, X[:2000], Y[:2000], steps=steps, lr=0.1, seed=123)

    assert losses == losses2


def test_sample_only_lowercase_letters(words):
    # untrained params are fine here; keep n small
    _, itos = build_vocab(words)
    params = init_params()
    names = sample(params, itos, n=5)
    # assert every name's characters are a subset of a-z (no "." inside)
    for name in names:
        assert set(name) <= set(string.ascii_lowercase)


def test_sample_is_deterministic(words):
    # same params + same seed -> identical lists; a different seed -> different list
    _, itos = build_vocab(words)
    params = init_params()

    names_0 = sample(params, itos, n=5, seed=0)
    names_0_again = sample(params, itos, n=5, seed=0)
    names_1 = sample(params, itos, n=5, seed=1)

    assert names_0 == names_0_again
    assert names_0 != names_1


def test_trained_sample_names_are_nonempty(words, dataset):
    # train ~2,000 steps on X[:2000], Y[:2000], then sample ~10 names
    X, Y = dataset
    _, itos = build_vocab(words)
    params = init_params()
    steps = 2000
    seed = 123
    _ = train(params, X[:2000], Y[:2000], steps=steps, lr=0.1, seed=seed)
    names = sample(params, itos, n=10, seed=seed)

    # assert every name has length >= 1
    for name in names:
        assert len(name) > 0
