from mynn.models import Model_MLP, Model_CNN
from mynn.op import MultiCrossEntropyLoss
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import os

# -------------------------- 配置超参数（MLP和CNN完全相同，保证公平对比） --------------------------
BATCH_SIZE = 32
LEARNING_RATE = 0.01
EPOCHS = 15
DROPOUT_P = 0.2  # 拓展实验时修改，基线设为0
MODEL_TYPE = "CNN"  # 切换为"MLP"训练基准模型
SAVE_DIR = "./saved_models"
os.makedirs(SAVE_DIR, exist_ok=True)

# -------------------------- 1. 加载并预处理MNIST数据集 --------------------------
print("加载MNIST数据集...")
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
X = X.astype(np.float32) / 255.0  # 归一化到0~1，防止梯度爆炸
y = y.astype(np.int32)

# 划分训练集(55000)、验证集(5000)、测试集(10000)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=10000, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=5000, random_state=42)

# 转换为CNN需要的4维格式 [N, C, H, W]
if MODEL_TYPE == "CNN":
    X_train = X_train.reshape(-1, 1, 28, 28)
    X_val = X_val.reshape(-1, 1, 28, 28)
    X_test = X_test.reshape(-1, 1, 28, 28)

print(f"训练集: {X_train.shape}, 验证集: {X_val.shape}, 测试集: {X_test.shape}")

# -------------------------- 2. 初始化模型 --------------------------
if MODEL_TYPE == "MLP":
    model = Model_MLP(dropout_p=DROPOUT_P)
else:
    model = Model_CNN(dropout_p=DROPOUT_P)

# -------------------------- 3. 训练循环 --------------------------
train_acc_list = []
val_acc_list = []
best_val_acc = 0.0

for epoch in range(EPOCHS):
    # 训练阶段
    model.train = True
    train_loss = 0.0
    train_correct = 0
    num_batches = len(X_train) // BATCH_SIZE

    for i in range(num_batches):
        # 取一个批次的数据
        start = i * BATCH_SIZE
        end = start + BATCH_SIZE
        x_batch = X_train[start:end]
        y_batch = y_train[start:end]

        # 前向传播
        pred = model.forward(x_batch)
        loss, dout = MultiCrossEntropyLoss(pred, y_batch)

        # 反向传播
        model.backward(dout)

        # 参数更新（SGD）
        if MODEL_TYPE == "MLP":
            model.fc1.W -= LEARNING_RATE * model.fc1.dW
            model.fc1.b -= LEARNING_RATE * model.fc1.db
            model.fc2.W -= LEARNING_RATE * model.fc2.dW
            model.fc2.b -= LEARNING_RATE * model.fc2.db
        else:
            # CNN需要更新所有卷积层和全连接层参数
            model.W1 -= LEARNING_RATE * model.dW1
            model.b1 -= LEARNING_RATE * model.db1
            model.W2 -= LEARNING_RATE * model.dW2
            model.b2 -= LEARNING_RATE * model.db2
            model.fc.W -= LEARNING_RATE * model.fc.dW
            model.fc.b -= LEARNING_RATE * model.fc.db

        # 统计准确率
        train_pred = np.argmax(pred, axis=1)
        train_correct += np.sum(train_pred == y_batch)
        train_loss += loss

    # 验证阶段
    model.train = False
    val_pred = model.forward(X_val, is_train=False)
    val_pred_class = np.argmax(val_pred, axis=1)
    val_acc = np.mean(val_pred_class == y_val)
    train_acc = train_correct / len(X_train)
    avg_train_loss = train_loss / num_batches

    # 保存最优模型
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        np.savez(f"{SAVE_DIR}/{MODEL_TYPE}_best.npz", 
                 W1=getattr(model, 'W1', None), b1=getattr(model, 'b1', None),
                 W2=getattr(model, 'W2', None), b2=getattr(model, 'b2', None),
                 fc1_W=getattr(model.fc1, 'W', None), fc1_b=getattr(model.fc1, 'b', None),
                 fc_W=model.fc.W, fc_b=model.fc.b)

    # 记录并打印结果
    train_acc_list.append(train_acc)
    val_acc_list.append(val_acc)
    print(f"Epoch {epoch+1}/{EPOCHS} | 训练损失: {avg_train_loss:.4f} | 训练准确率: {train_acc:.4f} | 验证准确率: {val_acc:.4f}")

# -------------------------- 4. 绘制学习曲线 --------------------------
plt.figure(figsize=(10, 6))
plt.plot(train_acc_list, label='Train Accuracy')
plt.plot(val_acc_list, label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title(f'{MODEL_TYPE} Learning Curve')
plt.legend()
plt.savefig(f'./figs/{MODEL_TYPE}_curve.png')
plt.show()

print(f"\n训练完成！最优验证准确率: {best_val_acc:.4f}")
print(f"模型已保存到 {SAVE_DIR}/{MODEL_TYPE}_best.npz")