import tensorflow as tf
import numpy as np
# -------------------------------
# Load Dataset
# -------------------------------
vocab_size = 5000
max_len = 20
(X_train, _), _ = tf.keras.datasets.imdb.load_data(num_words=vocab_size)
# Load word index
word_index = tf.keras.datasets.imdb.get_word_index()
word_index = {k: (v + 3) for k, v in word_index.items()}
word_index["<PAD>"] = 0
word_index["<START>"] = 1
word_index["<UNK>"] = 2
index_word = {v: k for k, v in word_index.items()}
# -------------------------------
# Prepare Input & Target Sequences
# -------------------------------
X_train = tf.keras.preprocessing.sequence.pad_sequences( X_train, maxlen=max_len)
# Target is next word (shifted by one)
y_train = np.zeros_like(X_train)
y_train[:, :-1] = X_train[:, 1:]
# -------------------------------
# Build RNN Model
# -------------------------------
model = tf.keras.Sequential([ tf.keras.layers.Embedding(vocab_size, 64, input_length=max_len), tf.keras.layers.SimpleRNN(128, return_sequences=True),
tf.keras.layers.Dense(vocab_size, activation='softmax')])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
# -------------------------------
# Train Model
# -------------------------------
model.fit(X_train, y_train,epochs=3,batch_size=128)
# -------------------------------
# Next Word Prediction
# -------------------------------
input_text = input("Enter a sentence: ").lower().split()
encoded = [ word_index.get(word, word_index["<UNK>"]) for word in input_text]
encoded = tf.keras.preprocessing.sequence.pad_sequences([encoded], maxlen=max_len)
prediction = model.predict(encoded)
next_word_id = np.argmax(prediction[0, len(input_text)-1])
next_word = index_word.get(next_word_id, "<UNK>")
print("Predicted Next Word:", next_word)
