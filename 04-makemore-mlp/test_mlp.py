import pytest
from mlp import build_dataset, build_vocab, load_words, split_words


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
