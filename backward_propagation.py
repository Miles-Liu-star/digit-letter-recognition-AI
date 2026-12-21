import numpy as np
import random
import time
from pathlib import Path

from forward_propagation import sigmoid, softmax
from image_reader import image_reader

# 初始学习率
LEARNING_RATE = 0.01

# 读取模型权重文件
def load_model_weights(file_name):
    model_path = Path(__file__).resolve().parent / "model" / file_name
    return np.loadtxt(model_path, ndmin = 2)

# 保存模型权重文件
def save_model_weights(file_name, weights):
    model_path = Path(__file__).resolve().parent / "model" / file_name
    np.savetxt(model_path, weights)

# 打印参数更新信息
def print_parameter_update(name, parameter, gradient):
    update = -LEARNING_RATE * gradient
    print(name, "形状：", parameter.shape)
    print(name, "修改元素数量：", np.count_nonzero(update))
    print(name, "最大变化：", np.max(np.abs(update)))
    print(name, "平均变化：", np.mean(np.abs(update)))

# 单次反向传播函数
def backward_propagation(X, Y, W1, b1, W2, b2, W3, b3):
    # 第一层：线性计算 + sigmoid
    Z1 = np.dot(W1, X) + b1
    A1 = sigmoid(Z1)

    # 第二层：线性计算 + sigmoid
    Z2 = np.dot(W2, A1) + b2
    A2 = sigmoid(Z2)

    # 第三层：线性计算 + softmax
    Z3 = np.dot(W3, A2) + b3
    A3 = softmax(Z3)

    # 输出层误差：softmax 与交叉熵损失的组合导数
    dZ3 = A3 - Y
    dW3 = np.dot(dZ3, A2.T)
    db3 = np.sum(dZ3, axis = 1, keepdims = True)

    # 第二层误差：反向传播到隐藏层2
    dA2 = np.dot(W3.T, dZ3)
    dZ2 = dA2 * A2 * (1 - A2)
    dW2 = np.dot(dZ2, A1.T)
    db2 = np.sum(dZ2, axis = 1, keepdims = True)

    # 第一层误差：反向传播到隐藏层1
    dA1 = np.dot(W2.T, dZ2)
    dZ1 = dA1 * A1 * (1 - A1)
    dW1 = np.dot(dZ1, X.T)
    db1 = np.sum(dZ1, axis = 1, keepdims = True)

    return dW1, db1, dW2, db2, dW3, db3

def backward_task():
    # 从模型权重文件中读取三层权重
    W1 = load_model_weights("w1.txt")
    n_feature = W1.shape[1] # 特征值数量
    n_hidden = W1.shape[0] # 每个隐藏层的神经元数量
    n_output = 10 # 输出类别数
    W2 = load_model_weights("w2.txt")
    W3 = load_model_weights("w3.txt")

    # 从模型权重文件中读取三层偏置
    b1 = load_model_weights("b1.txt")
    b2 = load_model_weights("b2.txt")
    b3 = load_model_weights("b3.txt")
    
    IMAGE_INDEX = random.randint(0, 9)
    IMAGE_COUNT = [11,11,15,29,37,20,10,25,17,14]
    IMAGE_FILE_NAME = (str)(random.randint(0, IMAGE_COUNT[IMAGE_INDEX])) + ".jpg"

    # 读取图片
    if IMAGE_FILE_NAME:
        image = image_reader(IMAGE_INDEX, IMAGE_FILE_NAME)
    else:
        image = np.random.randint(0, 256, size = (n_feature, 1), dtype = np.uint8) # 一张随机生成的明度图片

    if image.size != n_feature:
        raise ValueError(f"图片像素数量必须为 {n_feature}，当前为 {image.size}")
    X = image.reshape(n_feature, 1) / 255.0 # 拉伸为单样本列向量并归一化

    # 单热编码标签（4.png 对应数字 4）
    Y = np.zeros((n_output, 1))
    Y[IMAGE_INDEX, 0] = 1

    # 运行一次反向传播
    dW1, db1, dW2, db2, dW3, db3 = backward_propagation(X, Y, W1, b1, W2, b2, W3, b3)

    # 根据学习率更新权重和偏置
    W1 = W1 - LEARNING_RATE * dW1
    b1 = b1 - LEARNING_RATE * db1
    W2 = W2 - LEARNING_RATE * dW2
    b2 = b2 - LEARNING_RATE * db2
    W3 = W3 - LEARNING_RATE * dW3
    b3 = b3 - LEARNING_RATE * db3

    # 保存更新后的模型权重
    save_model_weights("w1.txt", W1)
    save_model_weights("w2.txt", W2)
    save_model_weights("w3.txt", W3)
    save_model_weights("b1.txt", b1)
    save_model_weights("b2.txt", b2)
    save_model_weights("b3.txt", b3)


    print("本次训练修改了以下参数：")
    print_parameter_update("W1", W1, dW1)
    print_parameter_update("b1", b1, db1)
    print_parameter_update("W2", W2, dW2)
    print_parameter_update("b2", b2, db2)
    print_parameter_update("W3", W3, dW3)
    print_parameter_update("b3", b3, db3)
    print('\n')

if __name__ == "__main__":
    i = 1
    start_time = time.time()
    run_seconds = 1000
    try:
        while time.time() - start_time <= run_seconds:
            print("这是第"+(str)(i)+"次训练："+'\n',flush= True)
            backward_task()
            time.sleep(1)
            i += 1
    except KeyboardInterrupt:
        print("当前已运行"+(str)(i)+"次, "+"已停止训练")