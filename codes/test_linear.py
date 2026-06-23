import numpy as np
from mynn.op import Linear

# 固定随机种子，保证每次运行结果完全一样，方便调试
np.random.seed(42)

# -------------------------- 测试用例1：全1权重，方便手动计算 --------------------------
print("=== 测试用例1：全1权重 ===")
# 初始化Linear层：输入5维，输出3维，权重和偏置都初始化为1
linear = Linear(
    in_dim=5, 
    out_dim=3, 
    initialize_method=lambda size: np.ones(size)
)
# 输入：2个样本，每个样本5维，值全为1
x = np.ones((2, 5))

# -------------------------- 测试用例1：全1权重，方便手动计算 --------------------------
print("=== 测试用例1：全1权重 ===")
# 初始化Linear层：输入5维，输出3维，权重和偏置都初始化为1
linear = Linear(
    in_dim=5, 
    out_dim=3, 
    initialize_method=lambda size: np.ones(size)
)
# 输入：2个样本，每个样本5维，值全为1
x = np.ones((2, 5))

# 1. 测试前向传播
out = linear(x)
print("前向输出：\n", out)
# 预期结果：每个样本的输出都是 1*0.01*5 + 0 = 0.05（权重有0.01缩放）
assert out.shape == (2, 3), f"❌ 前向维度错误，预期(2,3)，实际{out.shape}"
assert np.allclose(out, 0.05), "❌ 前向计算错误（预期全0.05）"

# 2. 测试反向传播
# 假设下游传过来的梯度全是1
grad_out = np.ones((2, 3))
grad_in = linear.backward(grad_out)
print("\nW梯度：\n", linear.grads['W'])
print("b梯度：\n", linear.grads['b'])
print("输入梯度：\n", grad_in)
# 预期结果：
# dW = X.T @ grad_out = 2 * 0.01 = 0.02
# db = sum(grad_out) = 2
# dX = grad_out @ W.T = 3（和权重缩放无关）
assert np.allclose(linear.grads['W'], 2), "❌ W梯度错误（预期全2）"
assert np.allclose(linear.grads['b'], 2), "❌ b梯度错误（预期全2）"
assert np.allclose(grad_in, 0.03), "❌ 输入梯度错误（预期全0.03）"