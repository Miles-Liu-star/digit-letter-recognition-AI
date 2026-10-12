from pathlib import Path
import sys

import numpy as np
from PIL import Image


def image_reader(file_name):
	image_path = Path(__file__).resolve().parent / "test-images" / file_name  # 此处在选取不同图片用于测试时需更改路径
	with Image.open(image_path) as image:
		# Convert to grayscale; each value is a pixel's brightness (0-255).
		brightness_array = np.asarray(image.convert("L"))
	return brightness_array


if __name__ == "__main__":
	file_name = "2.png"
	image_reader(file_name)
