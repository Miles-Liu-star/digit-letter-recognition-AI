import numpy as np

# 激活函数
def sigmoid(x):
    x = np.asarray(x)
    result = np.empty_like(x, dtype = float)
    positive = x >= 0
    negative = ~positive
    result[positive] = 1 / (1 + np.exp(-x[positive]))
    exp_x = np.exp(x[negative])
    result[negative] = exp_x / (1 + exp_x)
    return result

def softmax(z):
    z = np.asarray(z)
    exp_z = np.exp(z - np.max(z, axis = 0, keepdims = True)) # 按样本（每列）减去最大值防止指数溢出
    return exp_z / np.sum(exp_z, axis = 0, keepdims = True) # 按样本（每列）归一化

# 前向传播函数
def forward_propagation(X, W1, b1, W2, b2, W3, b3):
    # 第一层：线性计算 + sigmoid
    Z1 = np.dot(W1, X) + b1
    A1 = sigmoid(Z1)
    
    # 第二层：线性计算 + sigmoid
    Z2 = np.dot(W2, A1) + b2
    A2 = sigmoid(Z2)

    # 第三层：线性计算 + softmax
    Z3 = np.dot(W3, A2) + b3
    A3 = softmax(Z3)

    return A3

MAX_N = 10
if __name__ == "__main__":
    n_feature = MAX_N * MAX_N # 特征值数量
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

    # 随机的测试样本
    image = np.random.randint(0, 256, size = (MAX_N, MAX_N), dtype = np.uint8) # 一张随机生成的明度图片
    X_sample = image.reshape(n_feature, 1) / 255.0 # 拉伸 + 归一化


    # 运行前向传播
    Y_pred = forward_propagation(X_sample, W1, b1, W2, b2, W3, b3)
    print("各类别预测概率：\n", Y_pred)
    print("预测的数：", np.argmax(Y_pred))
