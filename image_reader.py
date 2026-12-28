from pathlib import Path

import numpy as np
from PIL import Image

def image_reader(index, file_name):
	image_path = Path(__file__).resolve().parent / "images" / (str)(index) / file_name  # 此处在选取不同图片用于测试时需更改路径
	return read_image(image_path)


def read_image(image_path):
	with Image.open(image_path) as image:
		# 转为灰度图, 每个值代表一个像素的亮度（取值范围 0–255）
		brightness_img = image.convert("L")
		brightness_img = brightness_img.resize((28,28))
	brightness_array = np.asarray(brightness_img)
	return brightness_array

if __name__ == "__main__":
	file_name = "4.png"
	read_image(Path(__file__).resolve().parent / "test-images" / file_name)