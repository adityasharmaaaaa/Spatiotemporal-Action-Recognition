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

def predict_realtime():
    print("--- LOADING MODELS ---")
    
    # 1. Load Models
    cnn_model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3))
    try:
        lstm_model = tf.keras.models.load_model(MODEL_PATH)
    except Exception as e:
        print(f"Error: {e}")
        return

    cap = cv2.VideoCapture(0)
    
    # Queue 1: Holds video frames for the LSTM
    frames_queue = deque(maxlen=SEQUENCE_LENGTH)
    
    # Queue 2: Holds model PREDICTIONS for smoothing (The Stabilizer)
    # We will average the last 5 predictions to stop flickering
    predictions_queue = deque(maxlen=5) 

    predicted_class_name = "analyzing..."
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # A. Preprocess
        resized_frame = cv2.resize(frame, (IMAGE_HEIGHT, IMAGE_WIDTH))
        rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
        input_frame = preprocess_input(np.expand_dims(rgb_frame, axis=0))
        
        # B. Extract Features
        feature_vector = cnn_model.predict(input_frame, verbose=0)
        frames_queue.append(feature_vector.flatten())

        # C. Predict
        if len(frames_queue) == SEQUENCE_LENGTH:
            sequence_input = np.expand_dims(list(frames_queue), axis=0)
            
            # Get the probabilities (e.g., [0.1, 0.8, 0.05, 0.05])
            prediction_probs = lstm_model.predict(sequence_input, verbose=0)[0]
            
            # Add to smoothing queue
            predictions_queue.append(prediction_probs)
            
            # --- SMOOTHING LOGIC ---
            # Take the average of the last 5 predictions
            smoothed_probs = np.mean(predictions_queue, axis=0)
            
            class_index = np.argmax(smoothed_probs)
            confidence = np.max(smoothed_probs)
            
            # Only change label if confident
            if confidence > 0.6:
                predicted_class_name = CLASSES_LIST[class_index]
            else:
                predicted_class_name = "Uncertain"

        # D. Visualization
        # Green box if Background, Red if Action
        color = (0, 255, 0) if predicted_class_name == "Background" else (0, 0, 255)
        
        cv2.rectangle(frame, (0, 0), (350, 60), (0, 0, 0), -1)
        cv2.putText(frame, f"{predicted_class_name}", (10, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # Show Confidence Score
        if len(frames_queue) == SEQUENCE_LENGTH:
            cv2.putText(frame, f"Conf: {confidence:.2f}", (200, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow('Action AI', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    predict_realtime()