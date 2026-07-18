# Digit Recognizer — Neural Network from Scratch in NumPy

A two-layer neural network built **from scratch with NumPy** (no deep-learning
framework) that classifies handwritten digits from the MNIST dataset. Forward
propagation, back-propagation and gradient descent are implemented by hand to
show the mechanics behind a neural network.

## Architecture

```
input (784)  ──►  Dense ──►  ReLU  ──►  Dense ──►  softmax  ──►  output (10)
  28×28 px         (hidden units)                 (10 classes)     digit 0-9
```

- **Weights** use He initialisation (`randn * sqrt(2 / fan_in)`), biases start at zero.
- **Hidden activation:** ReLU.
- **Output:** softmax over the 10 digit classes.
- **Loss:** cross-entropy, minimised with full-batch gradient descent.

## The math

Forward pass:

```
Z1 = W1·X + b1      A1 = ReLU(Z1)
Z2 = W2·A1 + b2     A2 = softmax(Z2)
```

Back-propagation (averaged over the `m` examples):

```
dZ2 = A2 − one_hot(Y)
dW2 = (1/m) dZ2·A1ᵀ        db2 = (1/m) Σ dZ2   (per neuron)
dZ1 = W2ᵀ·dZ2 ⊙ ReLU'(Z1)
dW1 = (1/m) dZ1·Xᵀ         db1 = (1/m) Σ dZ1   (per neuron)
```

## Getting the data

The network trains on the Kaggle **Digit Recognizer** `train.csv`
(the MNIST training set as CSV):

1. Download `train.csv` from
   <https://www.kaggle.com/competitions/digit-recognizer/data>.
2. Each row is `label, pixel0, pixel1, …, pixel783` with pixel values 0–255.

The data file is not committed to the repository.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python neural_network.py --data train.csv --iterations 500 --alpha 0.1 --hidden 10
```

| Flag | Default | Description |
|------|---------|-------------|
| `--data` | *(required)* | Path to `train.csv`. |
| `--iterations` | 500 | Gradient-descent steps. |
| `--alpha` | 0.1 | Learning rate. |
| `--hidden` | 10 | Hidden-layer units. |
| `--dev-size` | 1000 | Examples held out for validation. |
| `--seed` | none | Seed for reproducible runs. |
| `--show INDEX` | none | Plot a validation example with its prediction. |

With the default 10 hidden units this reaches roughly **85%** validation
accuracy on MNIST; increasing `--hidden` (e.g. 64–128) trades speed for higher
accuracy. Note that a large learning rate combined with ReLU can cause the
"dying ReLU" problem — if training stalls near chance (10%), lower `--alpha`.

## Tests

```bash
pytest            # or: python test_neural_network.py
```

The suite includes a **numerical gradient check** that verifies
back-propagation against finite differences (down to a relative error below
1e-5), plus a synthetic-data test confirming the training loop actually learns.

## License

Released under the [MIT License](LICENSE).

## Author

Cristian Francesco Pennino — [GitHub](https://github.com/HYP3R-08)
