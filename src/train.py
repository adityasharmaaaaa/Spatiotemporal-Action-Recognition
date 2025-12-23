import numpy as np
import os
import tensorflow as tf
from sklearn.model_selection import train_test_split
from config import *
from model import create_lrcn_model

# --- FORCE CPU (CRITICAL) ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.config.set_visible_devices([], 'GPU')

def train_model():
    print("--- LOADING DATA ---")
    features = np.load(os.path.join(PROCESSED_DIR, "features.npy"))
    labels = np.load(os.path.join(PROCESSED_DIR, "labels.npy"))

    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, shuffle=True, random_state=SEED)
    
    print(f"Training on {len(X_train)} samples.")

    # Create Model
    model = create_lrcn_model()

    # Train (No callbacks, no validation split for this test)
    print("--- STARTING TRAINING ---")
    model.fit(x=X_train, y=y_train, 
              epochs=EPOCHS, 
              batch_size=BATCH_SIZE, 
              verbose=1)

    # Save
    if not os.path.exists("models"):
        os.makedirs("models")
    model.save(MODEL_PATH)
    print(f"--- MODEL SAVED TO {MODEL_PATH} ---")

if __name__ == "__main__":
    train_model()