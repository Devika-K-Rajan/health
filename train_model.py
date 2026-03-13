# train_model.py

import pandas as pd
import numpy as np
import pickle

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("dataset.csv")

texts = data["text"]
labels = data["label"]

# Encode labels
encoder = LabelEncoder()
labels_encoded = encoder.fit_transform(labels) #converts text labels into numbers
 
 #save the trained labelencoder to a file,used later in streamlit chatbot
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)

# Tokenization
tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
padded = pad_sequences(sequences, maxlen=25)

#save this tokenizer to file for later use in chatbot
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    padded, labels_encoded, test_size=0.2, random_state=42
)

# Build Model
model = Sequential()
model.add(Embedding(5000, 128, input_length=25)) #5000-input dimension,128-output vector size
model.add(LSTM(128, return_sequences=True))#1st lstm layer with 128 neurons
model.add(Dropout(0.3)) #randomly disables 30% neurons for preventing overfiting
model.add(LSTM(64))#2nd lstm layer with 64 neurons returns final output
model.add(Dropout(0.3))
model.add(Dense(64, activation="relu"))
model.add(Dense(4, activation="softmax"))

model.compile(
    loss="sparse_categorical_crossentropy", #multiclass classification
    optimizer="adam",#optimizer
    metrics=["accuracy"]#evaluvation metrics
)

model.fit(X_train, y_train, epochs=25, validation_data=(X_test, y_test)) #trains model 25 epochs,t, use test data for validation

model.save("model.h5")

print("✅ Model Training Completed Successfully!")