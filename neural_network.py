"""A two-layer neural network implemented from scratch in NumPy.

Architecture: 784 (28x28 pixels) -> hidden (ReLU) -> 10 (softmax).
Trained with mini-batch-free gradient descent on the Kaggle "Digit Recognizer"
(MNIST) training set.

Run:
    python neural_network.py --data path/to/train.csv --iterations 500 --alpha 0.1

See README.md for how to obtain train.csv.
"""

import argparse

import numpy as np
import pandas as pd

INPUT_SIZE = 784          # 28 x 28 pixels
NUM_CLASSES = 10          # digits 0-9
DEFAULT_HIDDEN = 10
DEFAULT_ITERATIONS = 500
DEFAULT_ALPHA = 0.1
DEFAULT_DEV_SIZE = 1000   # examples held out for validation
PIXEL_MAX = 255.0


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data(path, dev_size=DEFAULT_DEV_SIZE, rng=None):
    """Load the CSV, shuffle, and split into train / validation sets.

    Returns X_train, Y_train, X_dev, Y_dev where each X has shape
    (INPUT_SIZE, n_examples) and pixel values are scaled to [0, 1].
    """
    rng = np.random.default_rng() if rng is None else rng

    data = np.array(pd.read_csv(path))
    rng.shuffle(data)
    m, _ = data.shape
    if dev_size >= m:
        raise ValueError(f"dev_size ({dev_size}) must be smaller than the "
                         f"number of examples ({m}).")

    dev = data[:dev_size].T
    Y_dev = dev[0]
    X_dev = dev[1:] / PIXEL_MAX

    train = data[dev_size:].T
    Y_train = train[0]
    X_train = train[1:] / PIXEL_MAX

    return X_train, Y_train, X_dev, Y_dev


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def init_params(hidden_size=DEFAULT_HIDDEN, rng=None):
    """He initialisation for the weights, zeros for the biases."""
    rng = np.random.default_rng() if rng is None else rng
    W1 = rng.standard_normal((hidden_size, INPUT_SIZE)) * np.sqrt(2.0 / INPUT_SIZE)
    b1 = np.zeros((hidden_size, 1))
    W2 = rng.standard_normal((NUM_CLASSES, hidden_size)) * np.sqrt(2.0 / hidden_size)
    b2 = np.zeros((NUM_CLASSES, 1))
    return W1, b1, W2, b2


def relu(Z):
    return np.maximum(0, Z)


def relu_deriv(Z):
    return Z > 0


def softmax(Z):
    Z = Z - np.max(Z, axis=0, keepdims=True)  # numerical stability
    exp = np.exp(Z)
    return exp / np.sum(exp, axis=0, keepdims=True)


def forward_prop(W1, b1, W2, b2, X):
    Z1 = W1.dot(X) + b1
    A1 = relu(Z1)
    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2


def one_hot(Y, num_classes=NUM_CLASSES):
    one_hot_Y = np.zeros((Y.size, num_classes))
    one_hot_Y[np.arange(Y.size), Y] = 1
    return one_hot_Y.T


def back_prop(Z1, A1, Z2, A2, W2, X, Y):
    m = Y.size
    one_hot_Y = one_hot(Y)
    dZ2 = A2 - one_hot_Y
    dW2 = dZ2.dot(A1.T) / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m
    dZ1 = W2.T.dot(dZ2) * relu_deriv(Z1)
    dW1 = dZ1.dot(X.T) / m
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m
    return dW1, db1, dW2, db2


def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    W1 = W1 - alpha * dW1
    b1 = b1 - alpha * db1
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2
    return W1, b1, W2, b2


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
def get_predictions(A2):
    return np.argmax(A2, axis=0)


def get_accuracy(predictions, Y):
    return np.sum(predictions == Y) / Y.size


def gradient_descent(X, Y, iterations=DEFAULT_ITERATIONS, alpha=DEFAULT_ALPHA,
                     hidden_size=DEFAULT_HIDDEN, rng=None, verbose=True):
    W1, b1, W2, b2 = init_params(hidden_size, rng)
    for i in range(iterations):
        Z1, A1, Z2, A2 = forward_prop(W1, b1, W2, b2, X)
        dW1, db1, dW2, db2 = back_prop(Z1, A1, Z2, A2, W2, X, Y)
        W1, b1, W2, b2 = update_params(W1, b1, W2, b2,
                                       dW1, db1, dW2, db2, alpha)
        if verbose and (i % 50 == 0 or i == iterations - 1):
            accuracy = get_accuracy(get_predictions(A2), Y)
            print(f"Iteration {i:4d} | train accuracy: {accuracy:.3f}")
    return W1, b1, W2, b2


def make_predictions(X, W1, b1, W2, b2):
    _, _, _, A2 = forward_prop(W1, b1, W2, b2, X)
    return get_predictions(A2)


def show_prediction(index, X, Y, W1, b1, W2, b2):
    """Predict a single example and display it (requires matplotlib)."""
    from matplotlib import pyplot as plt

    image = X[:, index, None]
    prediction = make_predictions(image, W1, b1, W2, b2)[0]
    label = Y[index]
    print(f"Prediction: {prediction} | Label: {label}")

    plt.gray()
    plt.imshow((image.reshape(28, 28) * PIXEL_MAX), interpolation="nearest")
    plt.title(f"Prediction: {prediction} (label {label})")
    plt.show()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a from-scratch NumPy neural network on MNIST.")
    parser.add_argument("--data", required=True,
                        help="Path to the Kaggle digit-recognizer train.csv.")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                        help="Learning rate.")
    parser.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN,
                        help="Number of hidden units.")
    parser.add_argument("--dev-size", type=int, default=DEFAULT_DEV_SIZE,
                        help="Examples held out for validation.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility.")
    parser.add_argument("--show", type=int, default=None, metavar="INDEX",
                        help="Show the prediction for a validation example.")
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    X_train, Y_train, X_dev, Y_dev = load_data(args.data, args.dev_size, rng)

    W1, b1, W2, b2 = gradient_descent(
        X_train, Y_train, args.iterations, args.alpha, args.hidden, rng)

    dev_accuracy = get_accuracy(make_predictions(X_dev, W1, b1, W2, b2), Y_dev)
    print(f"\nValidation accuracy: {dev_accuracy:.3f}")

    if args.show is not None:
        show_prediction(args.show, X_dev, Y_dev, W1, b1, W2, b2)


if __name__ == "__main__":
    main()
