from mynn.op import Linear, ReLU, conv2D, MaxPool2D, Dropout
import numpy as np

# 1. MLP基准模型（原代码正确，微调增加了Dropout支持）
class Model_MLP:
    def __init__(self, dropout_p=0.0):
        self.fc1 = Linear(784, 256)
        self.fc2 = Linear(256, 10)
        self.dropout_p = dropout_p
        self.mask1 = None

    def forward(self, x, is_train=True):
        x = x.reshape(-1, 784)
        x = self.fc1.forward(x)
        x = np.maximum(x, 0)  # ReLU激活
        
        # 训练时启用Dropout
        if is_train and self.dropout_p > 0:
            x, self.mask1 = dropout_forward(x, self.dropout_p)
        
        x = self.fc2.forward(x)
        return x

    def backward(self, dout):
        dout = self.fc2.backward(dout)
        
        # Dropout反向
        if self.dropout_p > 0 and self.mask1 is not None:
            dout = dropout_backward(dout, self.mask1, self.dropout_p)
        
        dout[dout < 0] = 0  # ReLU反向
        dout = self.fc1.backward(dout)
        return dout

# 2. CNN模型（补全了完整的反向传播）
class Model_CNN:
    def __init__(self, dropout_p=0.0):
        # conv1: 1输入通道→8输出通道，3×3卷积核
        self.W1 = np.random.randn(8, 1, 3, 3) * 0.01
        self.b1 = np.zeros(8)
        # conv2: 8→16，3×3
        self.W2 = np.random.randn(16, 8, 3, 3) * 0.01
        self.b2 = np.zeros(16)
        # 全连接层：16×6×6→10
        self.fc = Linear(16*6*6, 10)
        
        # 缓存中间变量用于反向传播
        self.x1 = None
        self.mask1 = None
        self.x2 = None
        self.mask2 = None
        self.dropout_p = dropout_p
        self.mask_fc = None

    def forward(self, x, is_train=True):
        # x: [N, 1, 28, 28]
        self.x1 = x
        x = conv2d(x, self.W1, self.b1, padding=1)
        x = np.maximum(x, 0)
        x, self.mask1 = max_pool_forward(x, stride=2)
        
        self.x2 = x
        x = conv2d(x, self.W2, self.b2, padding=1)
        x = np.maximum(x, 0)
        x, self.mask2 = max_pool_forward(x, stride=2)
        
        x = x.reshape(x.shape[0], -1)
        
        # Dropout
        if is_train and self.dropout_p > 0:
            x, self.mask_fc = dropout_forward(x, self.dropout_p)
        
        x = self.fc.forward(x)
        return x

    def backward(self, dout):
        dout = self.fc.backward(dout)
        
        # Dropout反向
        if self.dropout_p > 0 and self.mask_fc is not None:
            dout = dropout_backward(dout, self.mask_fc, self.dropout_p)
        
        dout = dout.reshape(-1, 16, 6, 6)
        dout = max_pool_backward(dout, self.mask2, stride=2)
        dout[dout < 0] = 0  # ReLU反向
        
        # 第二层卷积反向
        dout, self.dW2, self.db2 = conv2d_backward(dout, self.x2, self.W2, padding=1)
        dout = max_pool_backward(dout, self.mask1, stride=2)
        dout[dout < 0] = 0  # ReLU反向
        
        # 第一层卷积反向
        dout, self.dW1, self.db1 = conv2d_backward(dout, self.x1, self.W1, padding=1)
        return dout