import streamlit as st
import joblib

# -------------------------
# Load model + vectorizer
# -------------------------
model = joblib.load("emotion_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

num_to_emotion = {
    0: "sadness",
    1: "anger",
    2: "love",
    3: "surprise",
    4: "fear",
    5: "joy"
}

emotion_emoji = {
    "sadness": "😢",
    "anger": "😡",
    "love": "❤️",
    "surprise": "😲",
    "fear": "😨",
    "joy": "😊"
}

# -------------------------
# Page Config
# -------------------------
st.set_page_config(
    page_title="Emotion Predictor",
    page_icon="🧠",
    layout="centered"
)

# -------------------------
# Header
# -------------------------
st.markdown(
    "<h1 style='text-align:center;'>🧠 Emotion Predictor</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;color:gray;'>Type a sentence and detect the emotion</p>",
    unsafe_allow_html=True
)

st.divider()

# -------------------------
# Input
# -------------------------
text = st.text_area("✍️ Enter your text:", height=150)

col1, col2 = st.columns([1,1])

predict_btn = col1.button("🔍 Predict Emotion")

# -------------------------
# Prediction
# -------------------------
if predict_btn:

    if text.strip() == "":
        st.warning("⚠️ Please enter some text first.")
    else:
        vec = vectorizer.transform([text])

        pred_num = model.predict(vec)[0]
        emotion = num_to_emotion[pred_num]
        emoji = emotion_emoji[emotion]

        st.success(f"### {emoji} Predicted Emotion: **{emotion.upper()}**")

        # confidence (if model supports it)
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(vec).max()
            st.progress(float(prob))
            st.caption(f"Confidence: {prob:.2%}")

st.divider()

st.caption("Built by Ayan Sinha")
