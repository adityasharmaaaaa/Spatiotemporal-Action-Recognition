import numpy as np
import tensorflow as tf
import seaborn as sns
import matplotlib.pyplot as plt
import os
from sklearn.metrics import confusion_matrix, classification_report
from config import *

# --- FORCE CPU ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.config.set_visible_devices([], 'GPU')

def evaluate_model():
    print("--- LOADING TEST DATA ---")
    try:
        features = np.load(os.path.join(PROCESSED_DIR, "features.npy"))
        labels = np.load(os.path.join(PROCESSED_DIR, "labels.npy"))
    except:
        print("Error: Data not found.")
        return

    print("--- LOADING MODEL ---")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("--- PREDICTING ---")
    y_pred = model.predict(features, verbose=1)
    
    # Convert One-Hot to Index
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = np.argmax(labels, axis=1)

    # --- GENERATE METRICS ---
    print("\nCLASSIFICATION REPORT:\n")
    
    # FIX: We explicitly pass the label indices we expect [0, 1, 2, 3, 4]
    # This prevents the crash if "Judo" (Class 4) has 0 samples.
    expected_labels = list(range(len(CLASSES_LIST)))
    
    print(classification_report(y_true, y_pred_classes, 
                                labels=expected_labels, 
                                target_names=CLASSES_LIST))

    # --- PLOT CONFUSION MATRIX ---
    cm = confusion_matrix(y_true, y_pred_classes, labels=expected_labels)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES_LIST, yticklabels=CLASSES_LIST)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Combat AI Confusion Matrix')
    
    save_path = "confusion_matrix.png"
    plt.savefig(save_path)
    print(f"\n✅ Confusion Matrix saved to {save_path}")

if __name__ == "__main__":
    evaluate_model()