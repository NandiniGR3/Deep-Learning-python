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
X_train = X_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
X_test = X_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0
# -------------------------------
# Build CNN Model
# -------------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')])
# Compile Model
model.compile( optimizer='adam',loss='sparse_categorical_crossentropy',
      metrics=['accuracy'])
# -------------------------------
# Train Model
# -------------------------------
history = model.fit(X_train,y_train,epochs=5,validation_data=(X_test, y_test))
# -------------------------------
# Plot Accuracy
# -------------------------------
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("CNN Accuracy")
plt.legend()
plt.show()
# -------------------------------
# User Input Prediction
# -------------------------------
idx = int(input("Enter test image index (0 to 9999): "))
plt.imshow(X_test[idx].reshape(28,28), cmap='gray')
plt.axis('off')
plt.show()
prediction = model.predict(X_test[idx].reshape(1,28,28,1))
print("Predicted Digit:", np.argmax(prediction))
print("Actual Digit:", y_test[idx])
