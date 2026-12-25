# InkGrid — Handwritten digit recognition

An interactive character laboratory powered by compact convolutional neural networks. Draw smoothly with a mouse or touch, select digits or uppercase letters, or load a held-out digit sample. The standalone demo runs entirely in the browser.

## Run

Open `demo.html` directly. No server or API key is needed.

## Reproduce

```bash
python -m venv .venv
# Activate the environment using your platform's standard command.
python -m pip install -r requirements.txt
python train.py
python train_letters.py
python build.py
python -m unittest -v
```

The network uses eight 3 × 3 convolution filters, ReLU, a flattened dense layer and softmax. Training uses mini-batch gradient descent with a fixed seed. The exported weights are embedded into the HTML demo by `build.py`.

## Results

The saved model achieved **93.54% accuracy** on the official 1,797-example test split after training on 3,823 examples. See `evaluation.json` for the confusion matrix. Test writers differ from training writers in the UCI split.

The demo's freehand grid differs from the preprocessed dataset. Scores on drawings may be overconfident and the model is not validated for arbitrary handwriting.

The letter model achieved **89.90%** on 1,040 synthetic glyphs from held-out font families. It has not been validated on real handwritten letters. Digits and letters are selected manually because some shapes, such as 0 and O, are visually ambiguous. Freehand input is cropped, centered and downsampled to 8 × 8 before inference.

The included `letter_data.npz` makes letter training reproducible. `generate_letters.py` can regenerate it on Windows with the font families listed in the script.

## Data attribution

Optical Recognition of Handwritten Digits, E. Alpaydin and F. Alimoglu, UCI Machine Learning Repository. [Dataset and citation](https://doi.org/10.24432/C50P49). UCI lists the dataset under CC BY 4.0. The original `optdigits.tra` and `optdigits.tes` files are included unchanged.

## Files

- `train.py` trains and evaluates the CNN with NumPy.
- `model.json` contains the learned weights.
- `template.html` and `build.py` produce the standalone `demo.html`.
- `examples.json` contains ten labeled test samples for demonstration.
