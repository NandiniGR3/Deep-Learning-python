# ==========================================================
# GRADIENT DESCENT – VANISHING & EXPLODING GRADIENT DEMO
# Dataset: MNIST
# ==========================================================

import tensorflow as tf
import matplotlib.pyplot as plt

# -------------------------------
# Load & Preprocess Dataset
# -------------------------------
(X_train, y_train), _ = tf.keras.datasets.mnist.load_data()
X_train = X_train.reshape(-1, 784).astype("float32") / 255.0

# -------------------------------
# User Controlled Learning Rate
# -------------------------------
lr = float(input("Enter learning rate (e.g., 0.001 for vanishing, 10 for exploding): "))

# -------------------------------
# Deep Neural Network
# -------------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Dense(512, activation='sigmoid', input_shape=(784,)),
    tf.keras.layers.Dense(512, activation='sigmoid'),
    tf.keras.layers.Dense(512, activation='sigmoid'),
    tf.keras.layers.Dense(10, activation='softmax')
])

# Compile with Gradient Descent (SGD)
model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=lr),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------------
# Train Model
# -------------------------------
history = model.fit(
    X_train,
    y_train,
    epochs=5,
    verbose=1
)

# -------------------------------
# Plot Training Loss
# -------------------------------
plt.plot(history.history['loss'], marker='o')
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Gradient Descent: Vanishing & Exploding Gradients")
plt.grid(True)
plt.show()
