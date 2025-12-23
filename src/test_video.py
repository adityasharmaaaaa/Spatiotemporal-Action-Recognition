import cv2
import numpy as np
import os
import random
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from config import *

# --- FORCE CPU ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.config.set_visible_devices([], 'GPU')

def test_specific_class(target_class):
    print(f"\n--- TESTING CLASS: {target_class.upper()} ---")
    
    # Load Models
    cnn_model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3))
    lstm_model = tf.keras.models.load_model(MODEL_PATH)
    
    # Find a video for this class
    class_dir = os.path.join(DATASET_DIR, target_class)
    if not os.path.exists(class_dir):
        print(f"Error: Folder not found for {target_class}")
        return

    # Pick a random video from this folder
    files = [f for f in os.listdir(class_dir) if not f.startswith(".")]
    if not files:
        print(f"Error: No videos found in {target_class}")
        return
        
    video_file = random.choice(files)
    video_path = os.path.join(class_dir, video_file)
    print(f"Loading video: {video_file}")

    # Read Video
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret: break
        resized = cv2.resize(frame, (IMAGE_HEIGHT, IMAGE_WIDTH))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        frames.append(rgb)
    cap.release()

    # Create a batch of Sequence Length (Middle of video)
    if len(frames) >= SEQUENCE_LENGTH:
        start = len(frames) // 2 - SEQUENCE_LENGTH // 2
        sequence = frames[start : start + SEQUENCE_LENGTH]
        
        # Predict
        input_frames = preprocess_input(np.array(sequence).astype(np.float32))
        features = cnn_model.predict(input_frames, verbose=0)
        
        seq_features = np.expand_dims(features, axis=0)
        preds = lstm_model.predict(seq_features, verbose=0)[0]
        
        # Result
        pred_idx = np.argmax(preds)
        pred_label = CLASSES_LIST[pred_idx]
        confidence = np.max(preds)
        
        print(f"AI Guess:   {pred_label}")
        print(f"Confidence: {confidence:.4f}")
        
        if pred_label == target_class:
            print("RESULT:     ✅ CORRECT")
        else:
            print("RESULT:     ❌ INCORRECT")
    else:
        print("Video too short.")

if __name__ == "__main__":
    test_specific_class("Fencing")
    
    test_specific_class("Nunchucks")

    test_specific_class("BoxingPunchingBag")