import numpy as np
import os
import cv2
from config import *

# --- CONFIGURATION ---
AUGMENTATION_FACTOR = 4  # Generate 4 new versions for every 1 original video

def augment_sequence(sequence):
    """
    Input: (Sequence_Length, Height, Width, 3)
    Output: List of augmented sequences
    """
    augmented_batch = []
    
    # 1. HORIZONTAL FLIP
    # Flipping a "Punch" left-to-right is still a "Punch"
    flip_seq = np.array([cv2.flip(frame, 1) for frame in sequence])
    augmented_batch.append(flip_seq)
    
    # 2. BRIGHTNESS ADJUSTMENT (Simulate different lighting)
    # Factor > 1 is brighter, < 1 is darker
    brightness_factor = np.random.uniform(0.7, 1.3)
    bright_seq = sequence * brightness_factor
    bright_seq = np.clip(bright_seq, 0, 1) # Keep pixel values valid
    augmented_batch.append(bright_seq)
    
    # 3. NOISE INJECTION (Simulate bad camera quality)
    noise = np.random.normal(0, 0.02, sequence.shape)
    noisy_seq = sequence + noise
    noisy_seq = np.clip(noisy_seq, 0, 1)
    augmented_batch.append(noisy_seq)

    # 4. RANDOM CROP & RESIZE (Simulate distance/zoom)
    # We zoom in slightly (10%) and crop back to 64x64
    zoom_seq = []
    for frame in sequence:
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2
        radius_x, radius_y = int(w * 0.45), int(h * 0.45) # 90% crop
        cropped = frame[center_y-radius_y:center_y+radius_y, center_x-radius_x:center_x+radius_x]
        resized = cv2.resize(cropped, (IMAGE_WIDTH, IMAGE_HEIGHT))
        zoom_seq.append(resized)
    augmented_batch.append(np.array(zoom_seq))

    return augmented_batch

def generate_augmented_data():
    print("--- STARTING DATA AUGMENTATION ---")
    
    # Load original MobileNet features? NO.
    # We must augment the RAW PIXELS first, then run feature extraction.
    # This means we rely on the loader to do this on the fly or we save pixels.
    # Since we optimized for speed earlier by saving Features, we need to step back.
    
    print("Optimization: We will augment on-the-fly during Feature Extraction.")
    print("Please run the UPDATED 'dataset_loader.py' provided in the next step.")

if __name__ == "__main__":
    generate_augmented_data()