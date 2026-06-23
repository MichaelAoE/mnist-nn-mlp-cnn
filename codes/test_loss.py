import numpy as np
from mynn.op import MultiCrossEntropyLoss, softmax

# 固定随机种子
np.random.seed(42)

# -------------------------- 测试用例1：简单2样本3分类 --------------------------
print("=== 测试用例1：简单2样本3分类 ===")
# 模型输出的logits（未经过Softmax）
preds = np.array([[1, 2, 3], [4, 5, 6]])
# 真实标签：第一个样本是类别2，第二个是类别1
labels = np.array([2, 1])

# 初始化损失函数
loss_fn = MultiCrossEntropyLoss(max_classes=3)

# 1. 测试损失计算
loss = loss_fn(preds, labels)
print("交叉熵损失：", loss)

# 手动计算预期损失
sm = softmax(preds)
expected_loss = -np.mean([np.log(sm[0, 2]), np.log(sm[1, 1])])
assert np.isclose(loss, expected_loss), f"❌ 损失计算错误，预期{expected_loss:.4f}，实际{loss:.4f}"

# 2. 测试梯度计算
grads = loss_fn.backward()
print("\n损失梯度：\n", grads)

# 手动计算预期梯度：(softmax输出 - one-hot标签) / batch_size
one_hot = np.zeros_like(preds)
one_hot[0, 2] = 1
one_hot[1, 1] = 1
expected_grad = (sm - one_hot) / 2
assert np.allclose(grads, expected_grad), "❌ 损失梯度错误"

# -------------------------- 测试用例2：MNIST维度验证 --------------------------
print("\n=== 测试用例2：MNIST维度验证 ===")
preds_mnist = np.random.randn(32, 10)  # batch=32，10个数字
labels_mnist = np.random.randint(0, 10, 32)
loss_fn_mnist = MultiCrossEntropyLoss(max_classes=10)

loss_mnist = loss_fn_mnist(preds_mnist, labels_mnist)
grads_mnist = loss_fn_mnist.backward()

assert loss_mnist.shape == (), "❌ 损失应该是标量"
assert grads_mnist.shape == (32, 10), f"❌ 梯度维度错误，预期(32,10)，实际{grads_mnist.shape}"

print("\n✅ 交叉熵损失100%测试通过！")