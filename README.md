# CIFAR-10 Image Classifier

A portfolio-ready image-classification project that trains a convolutional neural
network from scratch with PyTorch. It uses CIFAR-10, applies training-time image
augmentation, monitors validation loss, stops early after a configurable minimum
number of epochs, and evaluates the best checkpoint on the held-out test set.

## Setup

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Train and evaluate

```bash
python train.py
```

The first run downloads CIFAR-10 into `data/`. The default run allows up to 30
epochs and uses early stopping with a minimum of 10 epochs. The best validation
checkpoint is restored before test evaluation.

Training augments images with random padded crops, horizontal flips, and small
rotations. The CNN contains three convolution, batch-normalization, ReLU, and
max-pooling blocks, followed by dropout and a fully connected output layer.

Outputs are written to `outputs/`:

- `best_model.pt` — best validation-loss checkpoint
- `metrics.json` — per-class precision, recall, F1-score, support, aggregate
  scores, and the test confusion matrix

Useful options:

```bash
python train.py --epochs 40 --min-epochs 10 --patience 7 --batch-size 128
python train.py --data-dir ./data --output-dir ./outputs --num-workers 0
```

The script uses CUDA when available and otherwise runs on CPU.
