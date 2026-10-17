import numpy as np
import sys
from image_reader import image_reader
from forward_propagation import forward_propagation

if __name__ == "__main__":
    # 读入图片
    image = image_reader("2.png") # 测试图片文件名 (必须位于test-images文件夹下)
    w, h = image.shape
    if w != h:
        print("This image is not a square.")
        sys.exit(1)
    MAX_W = w # 测试图片的长
    
    # 前向传播
    n_feature = MAX_W * MAX_W # 特征值数量
    n_hidden = 16 # 每个隐藏层的神经元数量
    n_output = 10 # 输出类别数

    # 初始化权重和偏置
    np.random.seed(0)
    W1 = np.random.randn(n_hidden, n_feature) * 0.1 # 第一层权重 隐藏层1
    b1 = np.zeros((n_hidden, 1)) # 第一层偏置
    W2 = np.random.randn(n_hidden, n_hidden) * 0.1 # 第二层权重 输出层2
    b2 = np.zeros((n_hidden, 1)) # 第二层偏置
    W3 = np.random.randn(n_output, n_hidden) * 0.1 # 第三层权重 输出层
    b3 = np.zeros((n_output, 1)) # 第三层偏置

    X = image.reshape(n_feature, 1)
    Y_pred = forward_propagation(X, W1, b1, W2, b2, W3, b3)
    print("This number is : ", np.argmax(Y_pred))