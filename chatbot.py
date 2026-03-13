# chatbot.py

import pickle
import json
import numpy as np
import random #selects random responses
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load Model,this model predicts emotions
model = load_model("model.h5")

# Load Tokenizer(used during training)
with open("tokenizer.pkl", "rb") as f: #read bibary mode ->rb
    tokenizer = pickle.load(f)

# Load Label Encoder
with open("label_encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

# Load intents(predifined chatbot responses,stored as python dictionary)
with open("intents.json") as f:
    intents = json.load(f)

def predict_emotion(text):
    sequence = tokenizer.texts_to_sequences([text]) #converts sentence into no.
    
    padded = pad_sequences(sequence, maxlen=25)
    prediction = model.predict(padded)
    label_index = np.argmax(prediction)
    confidence = float(np.max(prediction))
    label = encoder.inverse_transform([label_index])[0]
    return label, confidence


def get_supportive_response(tag):
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])


def generate_motivation(tag):

    motivational_messages = {
        "depression": [
            "I know things feel really heavy right now, but this feeling won’t last forever. You are stronger than this moment. Try not to isolate yourself — even a small conversation with someone you trust can help. Take one small step today. That’s enough. You matter more than you realize. 💙",

            "It’s okay to feel low sometimes. Be gentle with yourself. You don’t have to fix everything at once. Try doing one small activity you used to enjoy. Little steps slowly bring light back. You are not alone in this. 🌤️",

            "Even if it doesn’t feel like it now, better days are ahead. Rest if you need to, but don’t give up on yourself. You have value and strength inside you. Keep going — one day at a time. 💛"
        ],

        "anxiety": [
            "Take a slow, deep breath. You are safe right now. Anxiety can make everything feel overwhelming, but it will pass. Focus on this moment. One calm step at a time. 🌿",

            "Your mind may be racing, but you are in control. Try grounding yourself — notice five things around you. Breathe slowly. You are stronger than your anxious thoughts. 💙",

            "It’s okay to feel anxious sometimes. Give yourself patience and kindness. You’ve handled difficult moments before — you can handle this too. 🌸"
        ],

        "stress": [
            "You’ve been carrying a lot lately, and it’s understandable to feel stressed. Try breaking things into smaller tasks. Take short breaks. Progress, not perfection, is what matters. 💪",

            "It’s okay to pause and breathe. You don’t have to do everything at once. Prioritize what truly matters today and let the rest wait. 🌼",

            "Stress doesn’t mean you’re failing — it means you care. Be kind to yourself. Small progress is still progress. ✨"
        ],

        "normal": [
            "That’s wonderful to hear! Keep nurturing this positive mindset and maintain balance in your life. 🌞",

            "I’m really glad you’re feeling okay. Keep doing what works for you and continue spreading positivity. 😊",

            "That’s great! Remember to take care of your mental and emotional well-being every day. ✨"
        ]
    }

    return random.choice(motivational_messages[tag])