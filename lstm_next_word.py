import tensorflow as tf
import numpy as np
# -------------------------------
# Load Dataset
# -------------------------------
(X_train, _), _ = tf.keras.datasets.reuters.load_data(num_words=5000)
word_index = tf.keras.datasets.reuters.get_word_index()
index_word = {v+3: k for k, v in word_index.items()}
index_word[0] = "<PAD>"
index_word[1] = "<START>"
index_word[2] = "<UNK>"
X_train = tf.keras.preprocessing.sequence.pad_sequences(X_train, maxlen=20)
y_train = np.roll(X_train, -1, axis=1)
# -------------------------------
# Build LSTM Model
# -------------------------------
model = tf.keras.Sequential([tf.keras.layers.Embedding(5000, 64, input_length=20),
 tf.keras.layers.LSTM(128, return_sequences=True),tf.keras.layers.Dense(5000, activation='softmax')])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
model.fit(X_train, y_train, epochs=2, batch_size=128)
# -------------------------------
# User Input Prediction
# -------------------------------
input_text = input("Enter a sentence: ").lower().split()
encoded = [word_index.get(word, 2) for word in input_text]
encoded = tf.keras.preprocessing.sequence.pad_sequences([encoded], maxlen=20)
prediction = model.predict(encoded)
next_word_id = np.argmax(prediction[0, -1])
next_word = index_word.get(next_word_id, "<UNK>")
print("Predicted Next Word:", next_word)

