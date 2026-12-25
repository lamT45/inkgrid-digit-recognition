# InkGrid — Handwritten digit recognition

An interactive digit laboratory powered by a compact convolutional neural network. Draw on an 8 × 8 grid or load a held-out handwriting sample to inspect the prediction scores. The standalone demo runs entirely in the browser.

## Run

Open `demo.html` directly. No server or API key is needed.

## Reproduce

```bash
python -m venv .venv
# Activate the environment using your platform's standard command.
python -m pip install -r requirements.txt
python train.py
python build.py
python -m unittest -v
```

The network uses eight 3 × 3 convolution filters, ReLU, a flattened dense layer and softmax. Training uses mini-batch gradient descent with a fixed seed. The exported weights are embedded into the HTML demo by `build.py`.

## Results

The saved model achieved **93.54% accuracy** on the official 1,797-example test split after training on 3,823 examples. See `evaluation.json` for the confusion matrix. Test writers differ from training writers in the UCI split.

The demo's freehand grid differs from the preprocessed dataset. Scores on drawings may be overconfident and the model is not validated for arbitrary handwriting.

## Data attribution

Optical Recognition of Handwritten Digits, E. Alpaydin and F. Alimoglu, UCI Machine Learning Repository. [Dataset and citation](https://doi.org/10.24432/C50P49). UCI lists the dataset under CC BY 4.0. The original `optdigits.tra` and `optdigits.tes` files are included unchanged.

## Files

- `train.py` trains and evaluates the CNN with NumPy.
- `model.json` contains the learned weights.
- `template.html` and `build.py` produce the standalone `demo.html`.
- `examples.json` contains ten labeled test samples for demonstration.
