import streamlit as st
import cv2
import numpy as np
import tempfile
import tensorflow as tf
import pandas as pd
import os
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from config import *

# --- PAGE CONFIG ---
st.set_page_config(page_title="Combat Sports AI Analyst", layout="wide")

st.markdown("""
<style>
    .main {background-color: #0e1117;}
    h1 {color: #ff4b4b;}
</style>
""", unsafe_allow_html=True)

st.title("🥊 Combat Sports AI Analyst")
st.markdown(f"**Detecting:** {', '.join(CLASSES_LIST)}")

# --- LOAD MODELS ---
@st.cache_resource
def load_models():
    # Force CPU to avoid memory leaks in Streamlit
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    tf.config.set_visible_devices([], 'GPU')
    
    cnn = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3))
    lstm = tf.keras.models.load_model(MODEL_PATH)
    return cnn, lstm

with st.spinner("Loading Neural Networks..."):
    cnn_model, lstm_model = load_models()

# --- SIDEBAR ---
st.sidebar.header("Upload Video")
uploaded_file = st.sidebar.file_uploader("Choose a video...", type=["mp4", "avi", "mov"])

# --- MAIN LOGIC ---
if uploaded_file is not None:
    # Save uploaded file to temp file so OpenCV can read it
    tfile = tempfile.NamedTemporaryFile(delete=False) 
    tfile.write(uploaded_file.read())
    
    col1, col2 = st.columns([0.6, 0.4])
    
    with col1:
        st.subheader("Video Analysis")
        st_frame = st.empty()
        
    with col2:
        st.subheader("Real-time Prediction")
        chart_placeholder = st.empty()
        text_placeholder = st.empty()

    # Process Video
    cap = cv2.VideoCapture(tfile.name)
    frames_queue = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # 1. Preprocess
        resized = cv2.resize(frame, (IMAGE_HEIGHT, IMAGE_WIDTH))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        input_frame = preprocess_input(np.expand_dims(rgb, axis=0))
        
        # 2. Extract Features
        feature = cnn_model.predict(input_frame, verbose=0)
        frames_queue.append(feature.flatten())
        
        # Keep queue at sequence length
        if len(frames_queue) > SEQUENCE_LENGTH:
            frames_queue.pop(0)

        # 3. Predict
        label = "Analyzing..."
        probs = np.zeros(len(CLASSES_LIST))
        
        if len(frames_queue) == SEQUENCE_LENGTH:
            seq = np.expand_dims(frames_queue, axis=0)
            probs = lstm_model.predict(seq, verbose=0)[0]
            
            idx = np.argmax(probs)
            confidence = np.max(probs)
            label = CLASSES_LIST[idx]
            
            # Highlight high confidence
            if confidence > 0.7:
                text_placeholder.markdown(f"## 🎯 **{label}** ({confidence:.2f})")
            else:
                text_placeholder.markdown(f"## ❓ Uncertain ({label})")

        # 4. Display
        # Show Bar Chart
        df = pd.DataFrame(probs, index=CLASSES_LIST, columns=["Probability"])
        chart_placeholder.bar_chart(df)
        
        # Show Frame
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        st_frame.image(frame, channels="RGB", use_column_width=True)

    cap.release()

else:
    st.info("👈 Please upload a video file from the 'data/raw' folder to begin.")
    