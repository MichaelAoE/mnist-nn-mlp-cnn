from abc import abstractmethod
import numpy as np

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    @abstractmethod
    def forward():
        pass
    @abstractmethod
    def backward():
        pass
    
    def __call__(self, *args, **kwargs) -> np.ndarray:
        return self.forward(*args, **kwargs)
    
    def clear_grad(self):
        pass

# 1. 线性层（适配老师接口，你的核心逻辑保留）
class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.W = initialize_method(size=(in_dim, out_dim)) * 0.01  # 修正初始化方差
        self.b = np.zeros((1, out_dim))
        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.
        self.params = {'W' : self.W, 'b' : self.b}
        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay
            
    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        self.input = X  # 必须保存输入，反向传播要用
        return np.dot(X, self.W) + self.b  # 矩阵乘法顺序绝对不能反！

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        # 计算权重和偏置的梯度
        self.grads['W'] = np.dot(self.input.T, grad)
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True)
        
        # 加上L2权重衰减（原代码自带的功能）
        if self.weight_decay:
            self.grads['W'] += self.weight_decay_lambda * self.W
        
        # 计算传给上一层的梯度
        grad_input = np.dot(grad, self.W.T)
        return grad_input
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

# 2. ReLU激活层（老师原代码正确，保留）
class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None
        self.optimizable = False
    def forward(self, X):
        self.input = X
        output = np.where(X<0, 0, X)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input < 0, 0, grads)
        return output

# 3. 交叉熵损失（适配老师类接口，你的核心逻辑保留）
class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes
        self.grads = None
        self.preds = None
        self.labels = None
        self.has_softmax = True

    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """
        self.preds = predicts
        self.labels = labels
        batch_size = predicts.shape[0]

        # 数值稳定的Softmax（防止溢出）
        if self.has_softmax:
            exp_pred = np.exp(predicts - np.max(predicts, axis=1, keepdims=True))
            self.probs = exp_pred / np.sum(exp_pred, axis=1, keepdims=True)
        else:
            self.probs = predicts

        # 计算交叉熵损失（加1e-8防止log(0)）
        log_likelihood = -np.log(self.probs[range(batch_size), labels] + 1e-8)
        loss = np.sum(log_likelihood) / batch_size
        return loss

    def backward(self):
        # 计算梯度（Softmax+交叉熵的梯度就是probs - one_hot）
        batch_size = self.preds.shape[0]
        self.grads = self.probs.copy()
        self.grads[range(batch_size), self.labels] -= 1
        self.grads /= batch_size

        # 传给模型反向传播（原代码自带的功能）
        if self.model is not None:
            self.model.backward(self.grads)
        return self.grads
    
    def cancel_soft_max(self):
        self.has_softmax = False
        return self

# 4. 2D卷积层（适配老师类接口，你的核心逻辑保留）
class conv2D(Layer):
    """
    The 2D convolutional layer. Try to implement it on your own.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # 初始化权重和偏置
        self.W = initialize_method(size=(out_channels, in_channels, kernel_size, kernel_size)) * 0.01
        self.b = np.zeros(out_channels)
        self.grads = {'W' : None, 'b' : None}
        self.params = {'W' : self.W, 'b' : self.b}
        self.input = None
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda
    
    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        W : [out, in, k, k]
        """
        self.input = X
        N, C, H, W = X.shape
        F, C, HH, WW = self.W.shape

        x_pad = np.pad(X, ((0,0),(0,0),(self.padding,self.padding),(self.padding,self.padding)), mode='constant')
        H_out = (H + 2*self.padding - HH) // self.stride + 1
        W_out = (W + 2*self.padding - WW) // self.stride + 1

        out = np.zeros((N, F, H_out, W_out))

        for n in range(N):
            for f in range(F):
                for h in range(H_out):
                    for w in range(W_out):
                        h_start = h * self.stride
                        w_start = w * self.stride
                        window = x_pad[n, :, h_start:h_start+HH, w_start:w_start+WW]
                        out[n, f, h, w] = np.sum(window * self.W[f]) + self.b[f]
        return out

    def backward(self, grads):
        """
        grads : [batch_size, out_channel, new_H, new_W]
        """
        N, C, H, W = self.input.shape
        F, C, HH, WW = self.W.shape
        _, _, H_out, W_out = grads.shape

        x_pad = np.pad(self.input, ((0,0),(0,0),(self.padding,self.padding),(self.padding,self.padding)), mode='constant')
        dx_pad = np.zeros_like(x_pad)
        dW = np.zeros_like(self.W)
        db = np.sum(grads, axis=(0,2,3))

        for n in range(N):
            for f in range(F):
                for h in range(H_out):
                    for w in range(W_out):
                        h_start = h * self.stride
                        w_start = w * self.stride
                        window = x_pad[n, :, h_start:h_start+HH, w_start:w_start+WW]
                        dW[f] += window * grads[n, f, h, w]
                        dx_pad[n, :, h_start:h_start+HH, w_start:w_start+WW] += self.W[f] * grads[n, f, h, w]

        dx = dx_pad[:, :, self.padding:H+self.padding, self.padding:W+self.padding]
        
        # 加上L2权重衰减
        if self.weight_decay:
            dW += self.weight_decay_lambda * self.W
        
        self.grads['W'] = dW
        self.grads['b'] = db
        return dx
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

# 5. 最大池化层（新增，适配Layer接口）
class MaxPool2D(Layer):
    def __init__(self, stride=2):
        super().__init__()
        self.stride = stride
        self.mask = None
        self.optimizable = False
    
    def forward(self, x):
        N, C, H, W = x.shape
        H_out = H // self.stride
        W_out = W // self.stride
        out = np.zeros((N, C, H_out, W_out))
        self.mask = np.zeros_like(x)

        for n in range(N):
            for c in range(C):
                for h in range(H_out):
                    for w in range(W_out):
                        h_start = h * self.stride
                        w_start = w * self.stride
                        window = x[n, c, h_start:h_start+self.stride, w_start:w_start+self.stride]
                        max_val = np.max(window)
                        out[n, c, h, w] = max_val
                        # 记录最大值位置用于反向
                        self.mask[n, c, h_start:h_start+self.stride, w_start:w_start+self.stride] = (window == max_val)
        return out
    
    def backward(self, dout):
        N, C, H, W = self.mask.shape
        H_out = H // self.stride
        W_out = W // self.stride
        dx = np.zeros_like(self.mask)

        for n in range(N):
            for c in range(C):
                for h in range(H_out):
                    for w in range(W_out):
                        h_start = h * self.stride
                        w_start = w * self.stride
                        dx[n, c, h_start:h_start+self.stride, w_start:w_start+self.stride] = dout[n, c, h, w] * self.mask[n, c, h_start:h_start+self.stride, w_start:w_start+self.stride]
        return dx

# 6. Dropout层（新增，适配Layer接口）
class Dropout(Layer):
    def __init__(self, p=0.2):
        super().__init__()
        self.p = p
        self.mask = None
        self.optimizable = False
        self.is_train = True
    
    def forward(self, x):
        if not self.is_train:
            return x
        self.mask = np.random.rand(*x.shape) > self.p
        return x * self.mask / (1 - self.p)
    
    def backward(self, dout):
        if not self.is_train:
            return dout
        return dout * self.mask / (1 - self.p)

# 辅助函数（老师原代码保留）
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition

# L2正则化（老师原代码保留，可选实现）
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass