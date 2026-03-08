import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
# -------------------------------
# Load & Preprocess Dataset
# -------------------------------
(X_train, _), _ = tf.keras.datasets.mnist.load_data()
X_train = (X_train.astype('float32') - 127.5) / 127.5  # Scale to [-1,1]
X_train = X_train.reshape(-1, 28, 28, 1)
BUFFER_SIZE = 60000
BATCH_SIZE = 256
dataset =tf.data.Dataset.from_tensor_slices(X_train).shuffle( BUFFER_SIZE).batch(BATCH_SIZE)
# -------------------------------
# Generator Model
# -------------------------------
generator = tf.keras.Sequential([
    tf.keras.layers.Dense(256, activation='relu', input_shape=(100,)),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dense(1024, activation='relu'),
    tf.keras.layers.Dense(28*28*1, activation='tanh'), tf.keras.layers.Reshape((28,28,1))])
# -------------------------------
# Discriminator Model
# -------------------------------
discriminator = tf.keras.Sequential([tf.keras.layers.Flatten(input_shape=(28,28,1)),
 tf.keras.layers.Dense(512, activation='relu'),tf.keras.layers.Dense(256, activation='relu'),tf.keras.layers.Dense(1, activation='sigmoid')])
discriminator.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
# -------------------------------
# GAN Model (Generator + Discriminator)
# -------------------------------
discriminator.trainable = False  # Freeze discriminator when training GAN
gan = tf.keras.Sequential([generator, discriminator])
gan.compile(optimizer='adam', loss='binary_crossentropy')
# -------------------------------
# Train GAN
# -------------------------------
EPOCHS = 1000
for epoch in range(EPOCHS):
    # Train discriminator
    noise = np.random.normal(0, 1, (BATCH_SIZE, 100))
    fake_images = generator.predict(noise, verbose=0)
    real_images = X_train[np.random.randint(0, X_train.shape[0], BATCH_SIZE)]
    X = np.concatenate([real_images, fake_images])
    y = np.concatenate([np.ones((BATCH_SIZE,1)), np.zeros((BATCH_SIZE,1))])
    discriminator.trainable = True
    discriminator.train_on_batch(X, y)
    # Train generator via GAN
    noise = np.random.normal(0, 1, (BATCH_SIZE, 100))
    y_gen = np.ones((BATCH_SIZE,1))
    discriminator.trainable = False
    gan.train_on_batch(noise, y_gen)
    if epoch % 200 == 0:
        print(f"Epoch {epoch} completed")
# -------------------------------
# Generate & Visualize Image
# -------------------------------
noise = np.random.normal(0,1,(1,100))
generated_image = generator.predict(noise)
plt.imshow(generated_image[0,:,:,0], cmap='gray')
plt.axis('off')
plt.show()
