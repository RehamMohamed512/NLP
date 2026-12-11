import re, json, pickle
import numpy as np
import streamlit as st
import torch
import nltk, emoji, contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(page_title="COVID-19 Tweet Sentiment", page_icon="🦠")

# ---------------- NLTK resources ----------------
@st.cache_resource
def setup_nltk():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

setup_nltk()
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never"}

# ---------------- Preprocessing (same as notebook) ----------------
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = emoji.demojize(text, delimiters=(" ", " ")).replace("_", " ")
    text = contractions.fix(text)
    text = text.replace("#", "")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return " ".join(tokens)

def light_clean(text):
    text = re.sub(r"http\S+|www\.\S+", "", str(text))
    text = re.sub(r"@\w+", "", text)
    return re.sub(r"\s+", " ", text).strip()

# ---------------- Load artifacts (cached) ----------------
SAVED = "saved_models"

@st.cache_resource
def load_common():
    with open(f"{SAVED}/label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    with open(f"{SAVED}/keras_tokenizer.pkl", "rb") as f:
        tok = pickle.load(f)
    with open(f"{SAVED}/sequence_config.json") as f:
        cfg = json.load(f)
    return le, tok, cfg

@st.cache_resource
def load_keras(name):
    return load_model(f"{SAVED}/{name}.keras")

@st.cache_resource
def load_bert():
    tok = AutoTokenizer.from_pretrained(f"{SAVED}/bert_sentiment_model")
    model = AutoModelForSequenceClassification.from_pretrained(f"{SAVED}/bert_sentiment_model")
    model.eval()
    return tok, model

le, keras_tok, cfg = load_common()
class_names = list(le.classes_)

# ---------------- Prediction functions ----------------
def predict_keras(text, model_file):
    model = load_keras(model_file)
    clean = preprocess_text(text)
    seq = keras_tok.texts_to_sequences([clean])
    padded = pad_sequences(seq, maxlen=cfg["max_len"], padding="post", truncating="post")
    return model.predict(padded, verbose=0)[0]

def predict_bert(text):
    tok, model = load_bert()
    inputs = tok(light_clean(text), return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits
    return torch.softmax(logits, dim=1)[0].numpy()

# ---------------- UI ----------------
st.title("🦠 COVID-19 Tweet Sentiment Analysis")
st.write("Enter a tweet, choose a model, and click **Predict**.")

text = st.text_area("Tweet / Text", height=150, placeholder="Type or paste a tweet here...")
model_choice = st.selectbox("Choose a model", ["BiLSTM", "Simple RNN", "DistilBERT"])

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Predicting..."):
            if model_choice == "BiLSTM":
                probs = predict_keras(text, "lstm_model")
            elif model_choice == "Simple RNN":
                probs = predict_keras(text, "rnn_model")
            else:
                probs = predict_bert(text)

        idx = int(np.argmax(probs))
        label = class_names[idx]
        emoji_map = {"Negative": "😠", "Neutral": "😐", "Positive": "😊"}

        st.subheader(f"Predicted Sentiment: {label} {emoji_map.get(label, '')}")
        st.metric("Confidence", f"{probs[idx] * 100:.2f}%")

        st.write("### Class Probabilities")
        for name, p in zip(class_names, probs):
            st.write(f"**{name}**: {p * 100:.2f}%")
            st.progress(float(p))
