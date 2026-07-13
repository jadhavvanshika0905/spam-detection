"""
app.py
------
The Streamlit web app. This is what the user actually sees and clicks.
It LOADS the already-trained model (from train_model.py) instead of
training it live, so predictions are instant.

Run with: streamlit run app.py
"""

import streamlit as st
import pickle
import numpy as np
from utils import clean_text

# ---------------- Page setup ----------------
st.set_page_config(page_title="Spam Message Detector", page_icon="🛡️", layout="centered")

# ---------------- Load the trained model, vectorizer, and metrics (once) ----------------
@st.cache_resource
def load_artifacts():
    model = pickle.load(open("model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
    metrics = pickle.load(open("metrics.pkl", "rb"))
    return model, vectorizer, metrics

model, vectorizer, metrics = load_artifacts()

# ---------------- Custom CSS for a cleaner look ----------------
st.markdown("""
<style>
.big-title { font-size: 2.1rem; font-weight: 700; margin-bottom: 0px; }
.subtitle { color: #6b7280; margin-top: 0px; margin-bottom: 1.5rem; }
.result-spam {
    background-color: #fee2e2; border: 1px solid #ef4444; color: #991b1b;
    padding: 1.2rem; border-radius: 12px; font-size: 1.3rem; font-weight: 700; text-align: center;
}
.result-ham {
    background-color: #dcfce7; border: 1px solid #22c55e; color: #166534;
    padding: 1.2rem; border-radius: 12px; font-size: 1.3rem; font-weight: 700; text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ---------------- Header ----------------
st.markdown('<p class="big-title">🛡️ Spam Message Detector</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Paste any SMS or email text below and check if it\'s Spam or Safe (Ham).</p>', unsafe_allow_html=True)

# ---------------- Sidebar: model performance ----------------
with st.sidebar:
    st.header("📊 Model Info")
    st.write("**Algorithm:** Multinomial Naive Bayes")
    st.write("**Features:** TF-IDF (top 3000 words)")
    st.write(f"**Trained on:** {metrics['train_size']} messages")
    st.write(f"**Tested on:** {metrics['test_size']} messages")

    st.divider()
    st.subheader("Performance on Test Set")
    col1, col2 = st.columns(2)
    col1.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
    col2.metric("Precision", f"{metrics['precision']*100:.1f}%")
    col3, col4 = st.columns(2)
    col3.metric("Recall", f"{metrics['recall']*100:.1f}%")
    col4.metric("F1 Score", f"{metrics['f1']*100:.1f}%")

    st.divider()
    st.subheader("Confusion Matrix")
    cm = np.array(metrics["confusion_matrix"])
    st.write(f"""
    |  | Predicted Ham | Predicted Spam |
    |---|---|---|
    | **Actual Ham** | {cm[0][0]} | {cm[0][1]} |
    | **Actual Spam** | {cm[1][0]} | {cm[1][1]} |
    """)
    st.caption("Dataset: SMS Spam Collection (5,574 real messages)")

# ---------------- Example messages (quick test buttons) ----------------
st.write("**Try an example:**")
examples = {
    "🎁 Spam example": "Congratulations! You have WON a $1000 Walmart gift card. Click here to claim now, offer expires today!",
    "💬 Normal example": "Hey, are we still meeting for lunch tomorrow at 1pm?",
}
ex_col1, ex_col2 = st.columns(2)
if "message_input" not in st.session_state:
    st.session_state.message_input = ""

if ex_col1.button(list(examples.keys())[0]):
    st.session_state.message_input = examples["🎁 Spam example"]
if ex_col2.button(list(examples.keys())[1]):
    st.session_state.message_input = examples["💬 Normal example"]

# ---------------- Input box ----------------
message = st.text_area(
    "Enter a message:",
    value=st.session_state.message_input,
    height=120,
    placeholder="Type or paste a message here..."
)

# ---------------- Prediction ----------------
if st.button("🔍 Check Message", type="primary", use_container_width=True):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        # 1. Clean the text the SAME way it was cleaned during training
        cleaned = clean_text(message)

        # 2. Convert cleaned text into the same TF-IDF vector format the model was trained on
        vector = vectorizer.transform([cleaned])

        # 3. Predict the label and get confidence (probability) for each class
        prediction = model.predict(vector)[0]
        probabilities = model.predict_proba(vector)[0]
        classes = model.classes_  # e.g. ['ham', 'spam']
        confidence = max(probabilities) * 100

        st.write("")  # spacing

        if prediction == "spam":
            st.markdown(f'<div class="result-spam">🚨 SPAM DETECTED — {confidence:.1f}% confidence</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-ham">✅ SAFE MESSAGE (HAM) — {confidence:.1f}% confidence</div>', unsafe_allow_html=True)

        # 4. Show probability breakdown as a small bar chart
        st.write("")
        st.write("**Prediction probability breakdown:**")
        prob_dict = {classes[i]: float(probabilities[i]) for i in range(len(classes))}
        st.bar_chart(prob_dict)

        # 5. Show what the model actually "saw" after cleaning (great for explaining in interviews)
        with st.expander("🔬 See what the model actually processed"):
            st.write("**Original message:**")
            st.code(message)
            st.write("**After cleaning (lowercased, stopwords removed, stemmed):**")
            st.code(cleaned if cleaned else "(empty after cleaning)")

st.divider()
st.caption("Built with scikit-learn (TF-IDF + Naive Bayes), NLTK, Pandas & Streamlit.")
