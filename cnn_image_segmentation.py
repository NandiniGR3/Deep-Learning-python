import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
# -------------------------------
# Load Dataset
# -------------------------------
(X_train, _), (X_test, _) = tf.keras.datasets.mnist.load_data()
# -------------------------------
# Preprocessing
# -------------------------------
# Normalize and reshape
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)
# Create segmentation masks
# Foreground (digit pixels) = 1, Background = 0
y_train = (X_train > 0.1).astype("float32")
y_test = (X_test > 0.1).astype("float32")
# -------------------------------
# Build CNN Segmentation Model
# -------------------------------
model = tf.keras.Sequential([tf.keras.layers.Conv2D(32, (3,3), activation='relu', padding='same',input_shape=(28,28,1)), tf.keras.layers.MaxPooling2D((2,2)), tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'), tf.keras.layers.UpSampling2D((2,2)),tf.keras.layers.Conv2D(1, (3,3), activation='sigmoid', padding='same')])

# Compile Modelmodel.compile( optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
# -------------------------------
# Train Model
# -------------------------------
model.fit(X_train, y_train,epochs=3,validation_data=(X_test, y_test))
# -------------------------------
# Visualize Segmentation Result
# -------------------------------
idx = int(input("Enter test image index (0–9999): "))
original = X_test[idx]
mask = model.predict(original.reshape(1,28,28,1))
plt.figure(figsize=(8,3))
plt.subplot(1,3,1)
plt.imshow(original.reshape(28,28), cmap='gray')
plt.title("Original Image")
plt.axis('off')
plt.subplot(1,3,2)
plt.imshow(mask.reshape(28,28), cmap='gray')
plt.title("Predicted Mask")
plt.axis('off')
plt.subplot(1,3,3)
plt.imshow((mask > 0.5).reshape(28,28), cmap='gray')
plt.title("Segmented Output")
plt.axis('off')
plt.show()
