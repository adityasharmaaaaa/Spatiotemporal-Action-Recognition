import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# --- FORCE CPU (Fixes Mac GPU Hangs) ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
try:
    # Disable all GPUS
    tf.config.set_visible_devices([], 'GPU')
    visible_devices = tf.config.get_visible_devices()
    print(f"Running on: {visible_devices}")
except:
    print("Could not force CPU, continuing...")

def run_test():
    print("--- STARTING SANITY CHECK ---")
    
    # 1. Generate FAKE Data (100 samples, 10 frames, 1280 features)
    print("Generating dummy data...")
    X_fake = np.random.rand(100, 10, 1280).astype(np.float32)
    y_fake = np.random.randint(0, 4, size=(100,))
    y_fake = tf.keras.utils.to_categorical(y_fake, num_classes=4)
    
    # 2. Build Simple LSTM
    print("Building model...")
    model = Sequential([
        LSTM(32, input_shape=(10, 1280)),
        Dense(4, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy')
    
    # 3. Train
    print("Attempting to train for 3 epochs...")
    model.fit(X_fake, y_fake, epochs=3, batch_size=2)
    print("--- SUCCESS: TRAINING WORKS ---")

if __name__ == "__main__":
    run_test()