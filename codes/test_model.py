from mynn.models import Model_MLP, Model_CNN
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

MODEL_TYPE = "CNN"
MODEL_PATH = "./saved_models/CNN_best.npz"

# 加载测试集
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
X = X.astype(np.float32) / 255.0
y = y.astype(np.int32)
_, X_test, _, y_test = train_test_split(X, y, test_size=10000, random_state=42)

if MODEL_TYPE == "CNN":
    X_test = X_test.reshape(-1, 1, 28, 28)

# 加载模型
model = Model_CNN() if MODEL_TYPE == "CNN" else Model_MLP()
params = np.load(MODEL_PATH)

if MODEL_TYPE == "CNN":
    model.W1 = params['W1']
    model.b1 = params['b1']
    model.W2 = params['W2']
    model.b2 = params['b2']
model.fc.W = params['fc_W']
model.fc.b = params['fc_b']
if MODEL_TYPE == "MLP":
    model.fc1.W = params['fc1_W']
    model.fc1.b = params['fc1_b']

# 测试集评估
pred = model.forward(X_test, is_train=False)
pred_class = np.argmax(pred, axis=1)
test_acc = np.mean(pred_class == y_test)
print(f"{MODEL_TYPE} 测试集准确率: {test_acc:.4f}")