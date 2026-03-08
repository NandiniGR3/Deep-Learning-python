# ==========================================================
# MULTI LAYER PERCEPTRON USING TENSORFLOW
# Dataset: MNIST
# ==========================================================

import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

# -------------------------------
# Load Dataset
# -------------------------------
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# -------------------------------
# Preprocessing
# -------------------------------
X_train = X_train.reshape(-1, 784).astype("float32") / 255.0
X_test = X_test.reshape(-1, 784).astype("float32") / 255.0

# -------------------------------
# Build MLP Model
# -------------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Dense(256, activation='relu', input_shape=(784,)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

# Compile Model
model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------------
# Train Model
# -------------------------------
history = model.fit(
    X_train,
    y_train,
    epochs=10,
    validation_data=(X_test, y_test),
    verbose=1
)

# -------------------------------
# Plot Loss & Accuracy
# -------------------------------
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Loss Curve")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Accuracy Curve")
plt.legend()

plt.show()

# -------------------------------
# User Input Prediction
# -------------------------------
idx = int(input("Enter test image index (0 to 9999): "))

plt.imshow(X_test[idx].reshape(28, 28), cmap='gray')
plt.title("Test Image")
plt.axis('off')
plt.show()

prediction = model.predict(X_test[idx].reshape(1, 784))
print("Predicted Digit:", np.argmax(prediction))
print("Actual Digit:", y_test[idx])
