import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
# -------------------------------
# CNN Encoder (Pretrained InceptionV3)
# -------------------------------
cnn_base = InceptionV3(weights='imagenet')
cnn_encoder = tf.keras.Model(inputs=cnn_base.input, outputs=cnn_base.layers[-2].output)
cnn_encoder.trainable = False
# -------------------------------
# Small Dummy Vocabulary (Demo Purpose)
# -------------------------------
vocab = ["<start>", "<end>", "dog", "cat", "child", "bike", "grass", "sofa", "football", "running", "playing", "riding"]
word_to_index = {w:i for i,w in enumerate(vocab)}
index_to_word = {i:w for w,i in word_to_index.items()}
vocab_size = len(vocab)
max_length = 10
# -------------------------------
# RNN Decoder Model
# -------------------------------
embedding_dim = 64
lstm_units = 128
# Image feature input
image_input = tf.keras.Input(shape=(2048,))
image_dense = tf.keras.layers.Dense(embedding_dim, activation='relu')(image_input)
# Text input
seq_input = tf.keras.Input(shape=(max_length,))
embedding = tf.keras.layers.Embedding(vocab_size, embedding_dim)(seq_input)
lstm_out = tf.keras.layers.LSTM(lstm_units)(embedding)
# Merge image and text features
merged = tf.keras.layers.add([image_dense, lstm_out])
output = tf.keras.layers.Dense(vocab_size, activation='softmax')(merged)
model = tf.keras.Model(inputs=[image_input, seq_input], outputs=output)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
# -------------------------------
# Dummy Training (Optional)
# -------------------------------
dummy_features = np.random.rand(5, 2048)
dummy_sequences = np.random.randint(0, vocab_size, (5, max_length))
dummy_targets = np.random.randint(0, vocab_size, (5,))
model.fit([dummy_features, dummy_sequences], dummy_targets, epochs=1, verbose=0)
# -------------------------------
# Caption Generation Function
# -------------------------------
def generate_caption(img_path):
    # Extract CNN features
    img = image.load_img(img_path, target_size=(299,299))
    img_arr = image.img_to_array(img)
    img_arr = preprocess_input(img_arr)
    img_arr = np.expand_dims(img_arr, axis=0)
    features = cnn_encoder.predict(img_arr)
    caption = ["<start>"]
    for _ in range(max_length):
        seq = np.array([[word_to_index.get(w, 0) for w in caption]])
        pred = model.predict([features, seq], verbose=0)
        word_id = np.argmax(pred)
        word = index_to_word.get(word_id, "<end>")
        if word == "<end>":
            break
        caption.append(word)
    return " ".join(caption[1:])  # remove <start>
# -------------------------------
# User Image Input
# -------------------------------
img_path = input("Enter image path (.jpg/.png): ")
plt.imshow(image.load_img(img_path))
plt.axis('off')
plt.show()
print("Generated Caption:")
print(generate_caption(img_path))
