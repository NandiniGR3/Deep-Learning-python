# ==========================================================
# BACKPROPAGATION FROM SCRATCH (NUMPY)
# Dataset: Iris
# ==========================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split

# -------------------------------
# Load Dataset
# -------------------------------
iris = load_iris()
X = iris.data
y = iris.target.reshape(-1, 1)

# One-hot Encoding
encoder = OneHotEncoder(sparse=False)
y = encoder.fit_transform(y)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Initialize Parameters
# -------------------------------
np.random.seed(1)
input_size = X_train.shape[1]
hidden_size = 8
output_size = y_train.shape[1]

W1 = np.random.randn(input_size, hidden_size) * 0.01
b1 = np.zeros((1, hidden_size))
W2 = np.random.randn(hidden_size, output_size) * 0.01
b2 = np.zeros((1, output_size))

learning_rate = 0.01
epochs = 1000
losses = []

# -------------------------------
# Activation Functions
# -------------------------------
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def softmax(x):
    exp = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp / np.sum(exp, axis=1, keepdims=True)

# -------------------------------
# Training Loop (Backpropagation)
# -------------------------------
for epoch in range(epochs):

    # Forward Propagation
    z1 = np.dot(X_train, W1) + b1
    a1 = relu(z1)
    z2 = np.dot(a1, W2) + b2
    y_pred = softmax(z2)

    # Cross-Entropy Loss
    loss = -np.mean(np.sum(y_train * np.log(y_pred + 1e-8), axis=1))
    losses.append(loss)

    # Backward Propagation
    dz2 = y_pred - y_train
    dW2 = np.dot(a1.T, dz2)
    db2 = np.sum(dz2, axis=0, keepdims=True)

    da1 = np.dot(dz2, W2.T)
    dz1 = da1 * relu_derivative(z1)
    dW1 = np.dot(X_train.T, dz1)
    db1 = np.sum(dz1, axis=0, keepdims=True)

    # Weight Update
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

# -------------------------------
# Plot Loss Curve
# -------------------------------
plt.plot(losses)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Backpropagation Training Loss")
plt.grid(True)
plt.show()

# -------------------------------
# User Input Prediction
# -------------------------------
index = int(input(f"Enter test sample index (0 to {len(X_test)-1}): "))
sample = X_test[index].reshape(1, -1)

z1 = np.dot(sample, W1) + b1
a1 = relu(z1)
z2 = np.dot(a1, W2) + b2
prediction = np.argmax(softmax(z2))

print("Predicted Class:", iris.target_names[prediction])
print("Actual Class:", iris.target_names[np.argmax(y_test[index])])
