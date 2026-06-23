import numpy as np
import matplotlib.pyplot as plt
import os
import gzip
import struct

# ===================== 1. 基础算子模块 =====================
class Linear:
    def __init__(self, in_features, out_features):
        # He初始化适配ReLU，解决梯度消失
        self.W = np.random.randn(in_features, out_features) * np.sqrt(2.0 / in_features)
        self.b = np.zeros((1, out_features))
        self.dW = None
        self.db = None
        self.input = None
        self.output = None

    def forward(self, x):
        self.input = x
        self.output = np.dot(x, self.W) + self.b
        return self.output

    def backward(self, dout):
        self.dW = np.dot(self.input.T, dout)
        self.db = np.sum(dout, axis=0, keepdims=True)
        return np.dot(dout, self.W.T)

def MultiCrossEntropyLoss(pred, label):
    batch_size = pred.shape[0]
    exp_pred = np.exp(pred - np.max(pred, axis=1, keepdims=True))
    probs = exp_pred / np.sum(exp_pred, axis=1, keepdims=True)
    log_likelihood = -np.log(probs[range(batch_size), label] + 1e-8)
    loss = np.sum(log_likelihood) / batch_size
    dout = probs.copy()
    dout[range(batch_size), label] -= 1
    dout /= batch_size
    return loss, dout

# ===================== 2. MLP模型 =====================
class Model_MLP:
    def __init__(self, dropout_p=0.0):
        self.fc1 = Linear(784, 256)
        self.fc2 = Linear(256, 10)
        self.dropout_p = dropout_p
        self.train = True

    def forward(self, x, is_train=None):
        if is_train is None:
            is_train = self.train
        x = self.fc1.forward(x)
        x = np.maximum(x, 0)
        if is_train and self.dropout_p > 0:
            mask = np.random.rand(*x.shape) > self.dropout_p
            x = x * mask / (1 - self.dropout_p)
        return self.fc2.forward(x)

    def backward(self, dout):
        dout = self.fc2.backward(dout)
        dout = dout * (self.fc1.output > 0)
        dout = self.fc1.backward(dout)
        return dout

# ===================== 3. CNN手写卷积模型（修复梯度、维度） =====================
class Model_CNN:
    def __init__(self, dropout_p=0.0):
        # He卷积核初始化
        self.W1 = np.random.randn(8, 1, 3, 3) * np.sqrt(2.0 / (1 * 3 * 3))
        self.b1 = np.zeros(8)
        self.W2 = np.random.randn(16, 8, 3, 3) * np.sqrt(2.0 / (8 * 3 * 3))
        self.b2 = np.zeros(16)
        self.fc = Linear(16 * 7 * 7, 10)
        self.dropout_p = dropout_p
        self.train = True
        self.cache = {}

    def forward(self, x, is_train=None):
        if is_train is None:
            is_train = self.train
        N, C, H, W = x.shape
        pad = 1
        x_padded = np.pad(x, ((0,0), (0,0), (pad,pad), (pad,pad)), mode='constant')
        out1 = np.zeros((N, 8, H, W))
        for n in range(N):
            for f in range(8):
                for i in range(H):
                    for j in range(W):
                        window = x_padded[n, :, i:i+3, j:j+3]
                        out1[n, f, i, j] = np.sum(window * self.W1[f]) + self.b1[f]
        out1 = np.maximum(out1, 0)
        # 2×2最大池化
        out1_pool = np.zeros((N, 8, H//2, W//2))
        for n in range(N):
            for f in range(8):
                for i in range(0, H, 2):
                    for j in range(0, W, 2):
                        out1_pool[n, f, i//2, j//2] = np.max(out1[n, f, i:i+2, j:j+2])
        o1_pad = np.pad(out1_pool, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
        out2 = np.zeros((N, 16, H//2, W//2))
        for n in range(N):
            for f in range(16):
                for i in range(H//2):
                    for j in range(W//2):
                        window = o1_pad[n, :, i:i+3, j:j+3]
                        out2[n, f, i, j] = np.sum(window * self.W2[f]) + self.b2[f]
        out2 = np.maximum(out2, 0)
        out2_pool = np.zeros((N, 16, H//4, W//4))
        for n in range(N):
            for f in range(16):
                for i in range(0, H//2, 2):
                    for j in range(0, W//2, 2):
                        out2_pool[n, f, i//2, j//2] = np.max(out2[n, f, i:i+2, j:j+2])
        out_flat = out2_pool.reshape(N, -1)
        if is_train and self.dropout_p > 0:
            mask = np.random.rand(*out_flat.shape) > self.dropout_p
            out_flat = out_flat / (1 - self.dropout_p)
        out = self.fc.forward(out_flat)
        self.cache = {
            "x": x, "x_pad": x_padded, "out1": out1, "out1_pool": out1_pool,
            "o1_pad": o1_pad, "out2": out2, "out2_pool": out2_pool
        }
        return out

    def backward(self, dout):
        N = dout.shape[0]
        cache = self.cache
        dout_flat = self.fc.backward(dout)
        dout_flat = dout_flat.reshape(N, 16, 7, 7)
        dout2_pool_padded = np.pad(np.zeros_like(cache["out1_pool"]), ((0,0),(0,0),(1,1),(1,1)), mode='constant')
        dout2 = np.zeros_like(cache["out2"])
        for n in range(N):
            for f in range(16):
                for i in range(7):
                    for j in range(7):
                        win = cache["out2"][n, f, i*2:i*2+2, j*2:j*2+2]
                        pos = np.unravel_index(np.argmax(win), win.shape)
                        dout2[n, f, i*2+pos[0], j*2+pos[1]] = dout_flat[n, f, i, j]
        dout2 = dout2 * (cache["out2"] > 0)
        self.dW2 = np.zeros_like(self.W2)
        self.db2 = np.sum(dout2, axis=(0, 2, 3))
        for n in range(N):
            for f in range(16):
                for i in range(14):
                    for j in range(14):
                        w = cache["o1_pad"][n, :, i:i+3, j:j+3]
                        self.dW2[f] += w * dout2[n, f, i, j]
                        dout2_pool_padded[n, :, i:i+3, j:j+3] += self.W2[f] * dout2[n, f, i, j]
        dout1_pool = dout2_pool_padded[:, :, 1:-1, 1:-1]
        dout1 = np.zeros_like(cache["out1"])
        for n in range(N):
            for f in range(8):
                for i in range(7):
                    for j in range(7):
                        win = cache["out1"][n, f, i*2:i*2+2, j*2:j*2+2]
                        pos = np.unravel_index(np.argmax(win), win.shape)
                        dout1[n, f, i*2+pos[0], j*2+pos[1]] = dout1_pool[n, f, i, j]
        dout1 = dout1 * (cache["out1"] > 0)
        self.dW1 = np.zeros_like(self.W1)
        self.db1 = np.sum(dout1, axis=(0, 2, 3))
        for n in range(N):
            for f in range(8):
                for i in range(28):
                    for j in range(28):
                        w = cache["x_pad"][n, :, i:i+3, j:j+3]
                        self.dW1[f] += w * dout1[n, f, i, j]
        return None

# ===================== 4. 训练超参配置区（自由切换实验） =====================
BATCH_SIZE = 128
BASE_LR = 0.001    # 基础初始学习率（学习率调度会自动衰减）
EPOCHS = 10
DROPOUT_P = 0.5    # 可改为0.0 / 0.2 / 0.5 做对比实验
# 切换模型："MLP" / "CNN"
MODEL_TYPE = "MLP"
SAVE_DIR = "./saved_models"
FIG_DIR = "./figs"
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# ===================== 5. MNIST数据集加载 =====================
def load_mnist_images(filename):
    with gzip.open(filename, 'rb') as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows * cols)
    return images

def load_mnist_labels(filename):
    with gzip.open(filename, 'rb') as f:
        magic, num = struct.unpack('>II', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels

print("正在加载本地MNIST数据集...")
train_images_path = "./dataset/MNIST/train-images-idx3-ubyte.gz"
train_labels_path = "./dataset/MNIST/train-labels-idx1-ubyte.gz"
test_images_path = "./dataset/MNIST/t10k-images-idx3-ubyte.gz"
test_labels_path = "./dataset/MNIST/t10k-labels-idx1-ubyte.gz"

X_train_full = load_mnist_images(train_images_path)
y_train_full = load_mnist_labels(train_labels_path)
X_test = load_mnist_images(test_images_path)
y_test = load_mnist_labels(test_labels_path)

# CNN提速裁剪样本，MLP默认完整样本
if MODEL_TYPE == "CNN":
    SAMPLE_LIMIT = 15000
    X_train_full, y_train_full = X_train_full[:SAMPLE_LIMIT], y_train_full[:SAMPLE_LIMIT]
    val_size = 1500
else:
    val_size = 5000

# 像素归一化 [0,1]
X_train_full = X_train_full.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0

# 划分训练/验证集
X_val = X_train_full[-val_size:]
y_val = y_train_full[-val_size:]
X_train = X_train_full[:-val_size]
y_train = y_train_full[:-val_size]

# CNN转为四维图像格式 (N, C, H, W)
if MODEL_TYPE == "CNN":
    X_train = X_train.reshape(-1, 1, 28, 28)
    X_val = X_val.reshape(-1, 1, 28, 28)
    X_test = X_test.reshape(-1, 1, 28, 28)

print(f"训练集:{X_train.shape} 验证集:{X_val.shape} 测试集:{X_test.shape}")

# ===================== 6. 初始化模型 =====================
if MODEL_TYPE == "MLP":
    model = Model_MLP(dropout_p=DROPOUT_P)
    print("✅ 初始化MLP模型：784 → 256 → 10")
else:
    model = Model_CNN(dropout_p=DROPOUT_P)
    print("✅ 初始化CNN模型：1×28×28 → 8×14×14 → 16×7×7 → 10")

# ===================== 7. 带学习率调度的完整训练循环 =====================
train_acc_list = []
val_acc_list = []
best_val_acc = 0.0
num_batches = len(X_train) // BATCH_SIZE
print(f"\n开始训练，共{EPOCHS}轮，batch{BATCH_SIZE}，基础学习率{BASE_LR}，Dropout={DROPOUT_P}")

for epoch in range(EPOCHS):
    # 阶梯式学习率调度：前5轮lr不变，5~8轮×0.1，8轮后×0.01
    if epoch < 5:
        current_lr = BASE_LR
    elif epoch < 8:
        current_lr = BASE_LR * 0.1
    else:
        current_lr = BASE_LR * 0.01

    model.train = True
    train_loss = 0.0
    train_correct = 0
    for i in range(num_batches):
        start = i * BATCH_SIZE
        end = start + BATCH_SIZE
        x_batch = X_train[start:end]
        y_batch = y_train[start:end]
        pred = model.forward(x_batch)
        loss, dout = MultiCrossEntropyLoss(pred, y_batch)
        model.backward(dout)

        # 参数更新（使用动态调度学习率current_lr）
        if MODEL_TYPE == "MLP":
            model.fc1.W -= current_lr * model.fc1.dW
            model.fc1.b -= current_lr * model.fc1.db
            model.fc2.W -= current_lr * model.fc2.dW
            model.fc2.b -= current_lr * model.fc2.db
        else:
            model.W1 -= current_lr * model.dW1
            model.b1 -= current_lr * model.db1
            model.W2 -= current_lr * model.dW2
            model.b2 -= current_lr * model.db2
            model.fc.W -= current_lr * model.fc.dW
            model.fc.b -= current_lr * model.fc.db

        train_pred = np.argmax(pred, axis=1)
        train_correct += np.sum(train_pred == y_batch)
        train_loss += loss

    # 验证阶段
    model.train = False
    val_pred = model.forward(X_val)
    val_pred_class = np.argmax(val_pred, axis=1)
    val_acc = np.mean(val_pred_class == y_val)
    train_acc = train_correct / len(X_train)
    avg_train_loss = train_loss / num_batches

    # 保存最优权重
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        save_name = f"{MODEL_TYPE}_best_drop_{DROPOUT_P}.npz"
        if MODEL_TYPE == "MLP":
            np.savez(f"{SAVE_DIR}/{save_name}",
                     fc1_W=model.fc1.W, fc1_b=model.fc1.b,
                     fc2_W=model.fc2.W, fc2_b=model.fc2.b)
        else:
            np.savez(f"{SAVE_DIR}/{save_name}",
                     W1=model.W1, b1=model.b1,
                     W2=model.W2, b2=model.b2,
                     fc_W=model.fc.W, fc_b=model.fc.b)

    train_acc_list.append(train_acc)
    val_acc_list.append(val_acc)
    print(f"Epoch{epoch+1:2d} | lr:{current_lr:.6f} | loss:{avg_train_loss:.4f} | train_acc:{train_acc:.4f} | val_acc:{val_acc:.4f}")

# ===================== 8. 绘制学习曲线（区分Dropout保存文件名） =====================
plt.figure(figsize=(10, 6))
plt.plot(train_acc_list, label='Train Accuracy', linewidth=2)
plt.plot(val_acc_list, label='Validation Accuracy', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title(f'{MODEL_TYPE} Learning Curve (Dropout={DROPOUT_P}, LR Decay)')
plt.legend(fontsize=12)
plt.grid(alpha=0.3)
fig_name = f"{MODEL_TYPE}_curve_drop_{DROPOUT_P}.png"
plt.savefig(f'{FIG_DIR}/{fig_name}', dpi=300, bbox_inches='tight')
plt.show()

# ===================== 9. 加载最优权重测试集评估 =====================
print(f"\n✅ 训练完成！最优验证准确率: {best_val_acc:.4f}")
best_model = Model_MLP(dropout_p=DROPOUT_P) if MODEL_TYPE == "MLP" else Model_CNN(dropout_p=DROPOUT_P)
save_name = f"{MODEL_TYPE}_best_drop_{DROPOUT_P}.npz"
best_params = np.load(f"{SAVE_DIR}/{save_name}")

if MODEL_TYPE == "MLP":
    best_model.fc1.W = best_params["fc1_W"]
    best_model.fc1.b = best_params["fc1_b"]
    best_model.fc2.W = best_params["fc2_W"]
    best_model.fc2.b = best_params["fc2_b"]
else:
    best_model.W1 = best_params["W1"]
    best_model.b1 = best_params["b1"]
    best_model.W2 = best_params["W2"]
    best_model.b2 = best_params["b2"]
    best_model.fc.W = best_params["fc_W"]
    best_model.fc.b = best_params["fc_b"]

test_pred = best_model.forward(X_test)
test_pred_class = np.argmax(test_pred, axis=1)
test_acc = np.mean(test_pred_class == y_test)
print(f"✅ 测试集准确率: {test_acc:.4f}")