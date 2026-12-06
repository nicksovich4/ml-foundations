from engine import Value


def test_add():
    a = Value(2.0)
    b = Value(-3.0)
    assert (a + b).data == -1.0


def test_mul():
    a = Value(2.0)
    b = Value(-3.0)
    assert (a * b).data == -6.0
