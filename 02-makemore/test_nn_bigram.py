import pytest
import torch.nn.functional as F
from bigram import build_vocab, load_words
from nn_bigram import build_dataset


@pytest.fixture(scope="module")
def words():
    return load_words()


@pytest.fixture(scope="module")
def stoi(words):
    return build_vocab(words)[0]


@pytest.fixture(scope="module")
def dataset(words, stoi):
    return build_dataset(words, stoi)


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


# Later, once forward() and loss_fn() exist:
# - test_probs_rows_sum_to_one: forward(W, xs) rows each sum to 1
# - test_zero_weights_give_uniform: with W = torch.zeros(27, 27), the loss
#   should equal math.log(27). Predict why before Karpathy gets there.
# - test_training_matches_counting: after training, loss is close to 2.454
