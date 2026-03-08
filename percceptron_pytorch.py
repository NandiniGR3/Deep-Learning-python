# ==========================================================
# SINGLE LAYER PERCEPTRON USING TENSORFLOW
# Dataset: Breast Cancer Wisconsin (Built-in)
# ==========================================================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -------------------------------
# Load Dataset
# -------------------------------
data = load_breast_cancer()
X = data.data          # Features
y = data.target        # Labels (0 = Malignant, 1 = Benign)

# -------------------------------
# Preprocessing (Feature Scaling)
# -------------------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Build Single Layer Perceptron Model
# -------------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Dense(
        units=1,
        activation='sigmoid',
        input_shape=(X_train.shape[1],)
    )
])

# Compile Model
model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -------------------------------
# Train Model
# -------------------------------
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    validation_data=(X_test, y_test),
    verbose=1
)

# -------------------------------
# Plot Accuracy Curve
# -------------------------------
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Single Layer Perceptron Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# -------------------------------
# User Input Prediction
# -------------------------------
index = int(input(f"Enter sample index (0 to {len(X_test)-1}): "))

sample = X_test[index].reshape(1, -1)
prediction = model.predict(sample)

predicted_class = 1 if prediction[0][0] > 0.5 else 0

print("\nPrediction Probability:", prediction[0][0])
print("Predicted Class:", predicted_class)
print("Actual Class:", y_test[index])
