import pytest
from mlp import build_dataset, build_vocab, load_words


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
