import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import pandas as pd
import time
from collections import deque
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from config import *

# --- PAGE CONFIG ---
st.set_page_config(page_title="AI Sentinel", layout="wide")

# --- CSS TO HIDE STREAMLIT HEADER ---
st.markdown("""
    <style>
        .stApp header {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

st.title("⚡️ Reactive AI Security")

# --- SIDEBAR ---
st.sidebar.title("Settings")
# Lower default threshold to 0.5 to catch everything
confidence_threshold = st.sidebar.slider("Sensitivity", 0.0, 1.0, 0.5, 0.05)
use_webcam = st.sidebar.checkbox("Activate Camera", value=True)

# --- LOAD MODELS ---
@st.cache_resource
def load_models():
    cnn = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3))
    lstm = tf.keras.models.load_model(MODEL_PATH)
    return cnn, lstm

cnn_model, lstm_model = load_models()

# --- LAYOUT ---
col1, col2 = st.columns([0.7, 0.3])

with col1:
    stframe = st.empty()

with col2:
    st.markdown("### 📊 Probability")
    chart_placeholder = st.empty()
    st.markdown("### 🚨 Threat Level")
    status_placeholder = st.empty()

# --- APP LOGIC ---
if use_webcam:
    cap = cv2.VideoCapture(0)
    
    # Check if camera opened
    if not cap.isOpened():
        st.error("Camera not detected.")
    
    frames_queue = deque(maxlen=SEQUENCE_LENGTH)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # 1. Processing
        resized = cv2.resize(frame, (IMAGE_HEIGHT, IMAGE_WIDTH))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        input_frame = preprocess_input(np.expand_dims(rgb, axis=0))
        
        feature = cnn_model.predict(input_frame, verbose=0)
        frames_queue.append(feature.flatten())

        # 2. Prediction
        if len(frames_queue) == SEQUENCE_LENGTH:
            seq = np.expand_dims(list(frames_queue), axis=0)
            
            # --- RAW PREDICTION (No Smoothing) ---
            preds = lstm_model.predict(seq, verbose=0)[0]
            
            # Get the highest probability
            idx = np.argmax(preds)
            confidence = np.max(preds)
            label = CLASSES_LIST[idx]
            
            # Force "Punch" priority:
            # If "Punch" probability is even > 0.3, show it!
            punch_idx = CLASSES_LIST.index("Punch")
            if preds[punch_idx] > 0.3: 
                label = "Punch"
                confidence = preds[punch_idx]

            # 3. Visualization
            # Bar Chart
            df = pd.DataFrame(preds, index=CLASSES_LIST, columns=["Prob"])
            chart_placeholder.bar_chart(df)
            
            # Status Indicator
            if label == "Punch":
                status_placeholder.error(f"⚔️ VIOLENCE DETECTED! ({confidence:.2f})")
                
                # Draw RED box
                cv2.rectangle(frame, (0,0), (640, 480), (0,0,255), 10)
                cv2.putText(frame, "THREAT DETECTED", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
            else:
                status_placeholder.success(f"✅ Secure ({label})")

        # Show Frame
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stframe.image(frame_rgb, channels="RGB", use_column_width=True)

    cap.release()