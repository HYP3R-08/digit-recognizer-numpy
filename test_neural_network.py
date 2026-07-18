"""Tests for the from-scratch neural network.

Run with pytest:
    pytest

or directly:
    python test_neural_network.py

The gradient check numerically verifies back-propagation (including the
per-neuron bias gradients); the synthetic-data test confirms the full training
loop actually learns.
"""

import numpy as np

import neural_network as nn

EPS = 1e-7


def cross_entropy(A2, Y):
    """Mean cross-entropy loss over the batch."""
    one_hot_Y = nn.one_hot(Y)
    return -np.sum(one_hot_Y * np.log(A2 + EPS)) / Y.size


def test_softmax_is_a_distribution():
    Z = np.random.default_rng(0).standard_normal((nn.NUM_CLASSES, 6))
    A = nn.softmax(Z)
    assert np.allclose(A.sum(axis=0), 1.0)
    assert np.all(A >= 0)


def test_one_hot_shape_and_values():
    Y = np.array([0, 3, 9])
    oh = nn.one_hot(Y)
    assert oh.shape == (nn.NUM_CLASSES, 3)
    assert np.array_equal(oh.argmax(axis=0), Y)
    assert np.array_equal(oh.sum(axis=0), np.ones(3))


def test_backprop_matches_numerical_gradient():
    """Finite-difference gradient check for every parameter tensor."""
    rng = np.random.default_rng(42)
    d, h, m = 8, 5, 4  # small dims keep the finite differences cheap

    W1 = rng.standard_normal((h, d))
    b1 = rng.standard_normal((h, 1))
    W2 = rng.standard_normal((nn.NUM_CLASSES, h))
    b2 = rng.standard_normal((nn.NUM_CLASSES, 1))
    X = rng.standard_normal((d, m))
    Y = rng.integers(0, nn.NUM_CLASSES, size=m)

    Z1, A1, Z2, A2 = nn.forward_prop(W1, b1, W2, b2, X)
    grads = dict(zip(("W1", "b1", "W2", "b2"),
                     nn.back_prop(Z1, A1, Z2, A2, W2, X, Y)))
    params = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}

    step = 1e-5
    for name, param in params.items():
        numerical = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            original = param[idx]

            param[idx] = original + step
            _, _, _, A2_plus = nn.forward_prop(W1, b1, W2, b2, X)
            loss_plus = cross_entropy(A2_plus, Y)

            param[idx] = original - step
            _, _, _, A2_minus = nn.forward_prop(W1, b1, W2, b2, X)
            loss_minus = cross_entropy(A2_minus, Y)

            param[idx] = original
            numerical[idx] = (loss_plus - loss_minus) / (2 * step)
            it.iternext()

        analytic = grads[name]
        rel_error = (np.linalg.norm(analytic - numerical) /
                     (np.linalg.norm(analytic) + np.linalg.norm(numerical) + EPS))
        assert rel_error < 1e-5, f"{name} gradient off (rel error {rel_error:.2e})"


def test_training_learns_synthetic_digits():
    """The network should learn a linearly separable 10-class problem."""
    rng = np.random.default_rng(7)
    per_class = 60
    prototypes = rng.standard_normal((nn.NUM_CLASSES, nn.INPUT_SIZE))

    X_cols, labels = [], []
    for c in range(nn.NUM_CLASSES):
        signal = prototypes[c][:, None] + 0.3 * rng.standard_normal(
            (nn.INPUT_SIZE, per_class))
        X_cols.append(signal)
        labels.extend([c] * per_class)

    X = np.hstack(X_cols)
    Y = np.array(labels)
    # normalise into [0, 1] like the real pixel pipeline
    X = (X - X.min()) / (X.max() - X.min())

    W1, b1, W2, b2 = nn.gradient_descent(
        X, Y, iterations=300, alpha=0.1, hidden_size=32, rng=rng, verbose=False)
    accuracy = nn.get_accuracy(nn.make_predictions(X, W1, b1, W2, b2), Y)
    assert accuracy > 0.8, f"accuracy too low: {accuracy:.3f}"


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL  {name}: {exc}")
    raise SystemExit(failures)
