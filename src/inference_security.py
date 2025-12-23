import cv2
import numpy as np
import os
import tensorflow as tf
from collections import deque
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from config import *

# --- FORCE CPU ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.config.set_visible_devices([], 'GPU')

def predict_and_monitor():
    print("--- RGB SECURITY MODE ---")
    
    cnn_model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3))
    lstm_model = tf.keras.models.load_model(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    
    features_queue = deque(maxlen=SEQUENCE_LENGTH)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # Resize & Convert (Standard RGB)
        resized = cv2.resize(frame, (IMAGE_HEIGHT, IMAGE_WIDTH))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Extract Features
        input_frame = preprocess_input(np.expand_dims(rgb, axis=0))
        feature = cnn_model.predict(input_frame, verbose=0)
        features_queue.append(feature.flatten())

        # Predict
        label = "Initializing..."
        color = (255, 255, 255)
        confidence = 0.0
        
        if len(features_queue) == SEQUENCE_LENGTH:
            seq = np.expand_dims(list(features_queue), axis=0)
            preds = lstm_model.predict(seq, verbose=0)[0]
            
            idx = np.argmax(preds)
            confidence = np.max(preds)
            label = CLASSES_LIST[idx]

            # Colors
            if label == "Punch":
                color = (0, 0, 255) # RED
            elif label == "Wave":
                color = (0, 255, 0) # GREEN
            else:
                color = (255, 255, 0) # YELLOW (Background)

            # Display
            cv2.putText(frame, f"Action: {label}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(frame, f"Conf: {confidence:.2f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

        cv2.imshow('Security Feed', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    predict_and_monitor()