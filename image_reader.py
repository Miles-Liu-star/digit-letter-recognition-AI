from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image, ImageFilter, ImageOps


def preprocess(image):
    # Estimate the local paper brightness before shrinking thin pencil strokes.
    gray = ImageOps.exif_transpose(image).convert("L").resize((112, 112))
    paper = np.asarray(gray.filter(ImageFilter.GaussianBlur(5)), dtype=float)
    ink = paper - np.asarray(gray)
    peak = np.percentile(ink, 99.7)
    if peak < 2:
        return np.zeros((28, 28), dtype=np.uint8)
    ink = np.clip((ink / peak - 0.15) * 1.8, 0, 1)
    rows, cols = np.where(ink > 0.5)
    left, top = cols.min(), rows.min()
    crop = ink[top:rows.max()+1, left:cols.max()+1]
    scale = 22 / max(crop.shape)
    size = tuple(max(1, round(d * scale)) for d in crop.shape[::-1])
    glyph = Image.fromarray((crop * 255).astype(np.uint8)).resize(size)
    canvas = Image.new("L", (28, 28))
    canvas.paste(glyph, ((28-size[0])//2, (28-size[1])//2))
    return np.asarray(canvas)


def read_image(image_path):
    with Image.open(image_path) as image:
        return preprocess(image)


@lru_cache(maxsize=256)
def _cached_image(path, modified):
    return read_image(path)


def image_reader(index, file_name):
    path = Path(__file__).resolve().parent / "images" / str(index) / file_name
    return _cached_image(path, path.stat().st_mtime_ns)
