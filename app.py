# app.py

import streamlit as st
from chatbot import predict_emotion, get_supportive_response, generate_motivation
import datetime
import pandas as pd
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="AI Mental Health Companion",
    page_icon="🧠",
    layout="wide"
)

# ---------------- CUSTOM CSS ---------------- #
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(to right, #e3f2fd, #fce4ec);
}

/* Title */
.main-title {
    font-size: 40px;
    font-weight: bold;
    color: #2c3e50;
}

/* Subtitle */
.subtitle {
    font-size: 18px;
    color: #555;
}

/* Card Design */
.card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
    margin-bottom: 15px;
}

/* Chat Bubble User */
.user-bubble {
    background-color: #d1ecf1;
    padding: 10px 15px;
    border-radius: 15px;
    margin: 5px 0;
}

/* Chat Bubble Assistant */
.bot-bubble {
    background-color: #f8d7da;
    padding: 10px 15px;
    border-radius: 15px;
    margin: 5px 0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #ffffff;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ---------------- #
st.markdown('<div class="main-title">🧠 AI Mental Health Companion</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Your Personal AI Emotional Support System 💙</div>', unsafe_allow_html=True)
st.markdown("---")

# ---------------- SESSION STATE ---------------- #
if "messages" not in st.session_state:
    st.session_state.messages = []

if "mood_history" not in st.session_state:
    st.session_state.mood_history = []

# ---------------- CHAT DISPLAY ---------------- #
st.markdown("### 💬 Chat with your AI Companion")

chat_container = st.container()

with chat_container:
    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f'<div class="user-bubble"><b>You:</b> {message["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="bot-bubble"><b>AI:</b> {message["content"]}</div>', unsafe_allow_html=True)

# ---------------- USER INPUT ---------------- #
user_input = st.chat_input("How are you feeling today?") #creates modern chat input box

if user_input: #this runs when user types something
#add user msg to chat history
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    # Predict emotion
    mood, confidence = predict_emotion(user_input) #call use LSTM model

    supportive = get_supportive_response(mood)
    motivation = generate_motivation(mood)

    full_response = f"""
**Detected Mood:** {mood.upper()}  
**Confidence:** {round(confidence*100,2)}%

{supportive}

💡 **Motivation:**  
{motivation}
"""
#adds ai msg to chat history
    st.session_state.messages.append(
        {"role": "assistant", "content": full_response}
    )

    st.session_state.mood_history.append(
        {"date": datetime.datetime.now(), "mood": mood}
    )

    st.rerun() # to rerun the app

# ---------------- SIDEBAR ---------------- #
#st.sidebar.markdown("## 📊 Mood Analytics")

#if st.session_state.mood_history:

    #df = pd.DataFrame(st.session_state.mood_history)

    #mood_map = {
        #"depression": 1,
        #"anxiety": 2,
        #"stress": 3,
        #"normal": 4
    #}

   # df["mood_value"] = df["mood"].map(mood_map)

    #st.sidebar.markdown("### Mood Trend")

   # fig = plt.figure()
    #plt.plot(df["mood_value"])
    #plt.ylabel("Mood Level")
    #plt.title("Mood Progression")
    #st.sidebar.pyplot(fig)

    #st.sidebar.markdown("### Recent Records")

    #for entry in st.session_state.mood_history[-5:]:
        #st.sidebar.write(
           # f"{entry['date'].strftime('%d-%m %H:%M')} → {entry['mood']}"
        #)

#else:
    #st.sidebar.info("No mood data recorded yet.") 

# ---------------- FOOTER ---------------- #
st.markdown("---")
st.markdown("⚠️ *This AI Companion is a supportive tool and not a replacement for professional medical advice.*")