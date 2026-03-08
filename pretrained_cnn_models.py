import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.applications import (VGG16, ResNet50, InceptionV3, EfficientNetB0)
# -------------------------------
# Load CIFAR-10 Dataset
# -------------------------------
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
num_classes = 10
# -------------------------------
# VGG16 Model
# -------------------------------
vgg_base = VGG16(weights='imagenet', include_top=False, input_shape=(32,32,3))
vgg_base.trainable = False
model_vgg = tf.keras.Sequential([vgg_base,tf.keras.layers.Flatten(),
 tf.keras.layers.Dense(256, activation='relu'),tf.keras.layers.Dense(num_classes, activation='softmax')])
model_vgg.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
      metrics=['accuracy'])
history_vgg = model_vgg.fit( X_train, y_train, epochs=3,validation_data=(X_test, y_test))
# -------------------------------
# ResNet50 Model
# -------------------------------
resnet_base = ResNet50(weights='imagenet', include_top=False, input_shape=(32,32,3))
resnet_base.trainable = False
model_resnet = tf.keras.Sequential([resnet_base, tf.keras.layers.GlobalAveragePooling2D(), tf.keras.layers.Dense(num_classes, activation='softmax')])
model_resnet.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
metrics=['accuracy'])
history_resnet = model_resnet.fit( X_train, y_train, epochs=3, validation_data=(X_test, y_test))
# -------------------------------
# InceptionV3 Model (Needs Resizing)
# -------------------------------
inception_base = InceptionV3( weights='imagenet', include_top=False, input_shape=(75,75,3))
inception_base.trainable = False
model_inception = tf.keras.Sequential([tf.keras.layers.Resizing(75, 75), inception_base,tf.keras.layers.GlobalAveragePooling2D(),tf.keras.layers.Dense(num_classes, activation='softmax')])
model_inception.compile(optimizer='adam',loss='sparse_categorical_crossentropy',
metrics=['accuracy'])
history_inception = model_inception.fit(X_train, y_train, epochs=3,validation_data=(X_test, y_test))
# -------------------------------
# EfficientNetB0 Model
# -------------------------------
eff_base = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(32,32,3))
eff_base.trainable = False
model_eff = tf.keras.Sequential([eff_base, tf.keras.layers.GlobalAveragePooling2D(),tf.keras.layers.Dense(num_classes, activation='softmax')])
model_eff.compile(optimizer='adam',loss='sparse_categorical_crossentropy',
metrics=['accuracy'])
history_eff = model_eff.fit( X_train, y_train, epochs=3,validation_data=(X_test, y_test))
# -------------------------------
# Plot Validation Accuracy Comparison
# -------------------------------
plt.figure(figsize=(8,5))
plt.plot(history_vgg.history['val_accuracy'], label='VGG16')
plt.plot(history_resnet.history['val_accuracy'], label='ResNet50')
plt.plot(history_inception.history['val_accuracy'], label='InceptionV3')
plt.plot(history_eff.history['val_accuracy'], label='EfficientNetB0')
plt.xlabel("Epochs")
plt.ylabel("Validation Accuracy")
plt.title("Pretrained CNN Model Comparison")
plt.legend()
plt.show()
# -------------------------------
# Test Image Prediction (ResNet50)
# -------------------------------
idx = int(input("Enter test image index (0–9999): "))
plt.imshow(X_test[idx])
plt.axis('off')
plt.show()
pred = model_resnet.predict(X_test[idx].reshape(1,32,32,3))
print("Predicted Class:", np.argmax(pred))
print("Actual Class:", y_test[idx][0])

