"""Generate synthetic glyphs. Requires the listed Windows font families."""
from pathlib import Path
import os
import string
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
TRAIN = ["arial.ttf", "arialbd.ttf", "ariali.ttf", "calibri.ttf", "calibrib.ttf",
         "times.ttf", "timesbd.ttf", "verdana.ttf", "verdanab.ttf", "tahoma.ttf",
         "georgia.ttf", "georgiab.ttf", "trebuc.ttf", "trebucbd.ttf", "comic.ttf"]
TEST = ["consola.ttf", "consolab.ttf", "cambria.ttc", "seguibl.ttf", "seguisb.ttf"]


def generate(fonts, repeats, rng):
    images, labels = [], []
    for name in fonts:
        font = ImageFont.truetype(str(FONTS / name), 64)
        for label, letter in enumerate(string.ascii_uppercase):
            for _ in range(repeats):
                im = Image.new("L", (100, 100))
                ImageDraw.Draw(im).text((10, 5), letter, font=font, fill=255)
                im = im.crop(im.getbbox())
                im = im.rotate(float(rng.uniform(-15, 15)), resample=Image.Resampling.BICUBIC, expand=True)
                im = im.crop(im.getbbox())
                scale = min(48 / im.width, 56 / im.height) * float(rng.uniform(.84, 1))
                im = im.resize((max(1, round(im.width*scale)), max(1, round(im.height*scale))), Image.Resampling.LANCZOS)
                canvas = Image.new("L", (64, 64))
                canvas.paste(im, ((64-im.width)//2 + int(rng.integers(-3, 4)),
                                  (64-im.height)//2 + int(rng.integers(-3, 4))))
                images.append(np.asarray(canvas.resize((8, 8), Image.Resampling.BOX), dtype="float32") / 255)
                labels.append(label)
    return np.array(images), np.array(labels)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    x, y = generate(TRAIN, 12, rng)
    xt, yt = generate(TEST, 8, rng)
    np.savez_compressed(ROOT / "letter_data.npz", x=x, y=y, xt=xt, yt=yt)
