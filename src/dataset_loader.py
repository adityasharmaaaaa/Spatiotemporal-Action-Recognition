import cv2
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from config import *

# --- FORCE CPU ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.config.set_visible_devices([], 'GPU')

def augment_frame_batch(frames):
    """
    Creates variations of the video to force the AI to ignore the background.
    """
    frames = np.array(frames)
    augmented_versions = []
    
    # 1. Original
    augmented_versions.append(frames)
    
    # 2. Horizontal Flip (Left hand vs Right hand punch)
    augmented_versions.append(np.array([cv2.flip(f, 1) for f in frames]))
    
    # 3. Center Crop & Zoom (CRITICAL for removing background)
    # This zooms in by 20%, cutting off the room corners
    zoom_batch = []
    for f in frames:
        h, w = f.shape[:2]
        crop_h, crop_w = int(h*0.80), int(w*0.80)
        start_h = (h - crop_h) // 2
        start_w = (w - crop_w) // 2
        crop = f[start_h:start_h+crop_h, start_w:start_w+crop_w]
        zoom_batch.append(cv2.resize(crop, (IMAGE_WIDTH, IMAGE_HEIGHT)))
    augmented_versions.append(np.array(zoom_batch))
    
    return augmented_versions

def extract_features_and_save():
    print("--- INITIALIZING RGB EXTRACTOR (Pro Mode) ---")
    # We use RGB input now (include_top=False, pooling='avg')
    feature_extractor = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3))
    
    features_list = []
    labels_list = []
    
    if not os.path.exists(PROCESSED_DIR):
        os.makedirs(PROCESSED_DIR)

    total_samples = 0

    for class_index, class_name in enumerate(CLASSES_LIST):
        print(f"\n--- Processing Class: {class_name} ---")
        class_folder = os.path.join(DATASET_DIR, class_name)
        if not os.path.exists(class_folder): continue

        file_names = os.listdir(class_folder)
        videos_processed = 0
        MAX_VIDEOS = 40 

        for file_name in file_names:
            if videos_processed >= MAX_VIDEOS: break
            if file_name.startswith("."): continue

            video_path = os.path.join(class_folder, file_name)
            cap = cv2.VideoCapture(video_path)
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames < SEQUENCE_LENGTH: 
                cap.release()
                continue
            
            skip_window = max(int(total_frames / SEQUENCE_LENGTH), 1)
            frames_batch = []
            
            for i in range(SEQUENCE_LENGTH):
                cap.set(cv2.CAP_PROP_POS_FRAMES, i * skip_window)
                ret, frame = cap.read()
                if not ret: break
                resized = cv2.resize(frame, (IMAGE_HEIGHT, IMAGE_WIDTH))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                frames_batch.append(rgb)
            cap.release()

            if len(frames_batch) == SEQUENCE_LENGTH:
                # Augment: Get Original + Flipped + Zoomed
                aug_batches = augment_frame_batch(frames_batch)
                
                for batch in aug_batches:
                    inp = preprocess_input(batch.astype(np.float32))
                    feats = feature_extractor.predict(inp, verbose=0)
                    
                    features_list.append(feats)
                    
                    label = [0] * len(CLASSES_LIST)
                    label[class_index] = 1
                    labels_list.append(label)
                    total_samples += 1
                
                print(f"Processed {file_name} -> Created {len(aug_batches)} samples.", end="\r")
                videos_processed += 1

    print(f"\n\nSUCCESS: Generated {total_samples} RGB samples.")
    np.save(os.path.join(PROCESSED_DIR, "features.npy"), np.array(features_list))
    np.save(os.path.join(PROCESSED_DIR, "labels.npy"), np.array(labels_list))

if __name__ == "__main__":
    extract_features_and_save()