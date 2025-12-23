import cv2
import os
import time

# Class Name
CLASS_NAME = "Wave" # Ensure the path matches your structure exactly
SAVE_DIR = os.path.join("data", "raw", "UCF101", "ucf101-action-recognition", "train", CLASS_NAME)

# 1. Clean up old/corrupt files first
if os.path.exists(SAVE_DIR):
    for file in os.listdir(SAVE_DIR):
        file_path = os.path.join(SAVE_DIR, file)
        if os.path.isfile(file_path):
            os.remove(file_path)
else:
    os.makedirs(SAVE_DIR)

cap = cv2.VideoCapture(0)

# --- KEY FIX: GET ACTUAL CAMERA DIMENSIONS ---
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
print(f"Camera Resolution detected: {frame_width}x{frame_height}")

print(f"--- RECORDING {CLASS_NAME} ---")
print("Sit normally, type, or look around. Don't do specific actions.")
print("Starting in 3 seconds...")
time.sleep(3)

for i in range(30):
    print(f"Recording clip {i+1}/30...", end="\r")
    
    # Setup video writer with ACTUAL dimensions
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(f"{SAVE_DIR}/bg_{i}.mp4", fourcc, 30.0, (frame_width, frame_height))
    
    start_time = time.time()
    # Record for 2 seconds
    while(int(time.time() - start_time) < 2):
        ret, frame = cap.read()
        if ret:
            out.write(frame)
            cv2.imshow('Recording Background', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
    out.release()
    time.sleep(0.5) # Short pause between clips

cap.release()
cv2.destroyAllWindows()
print("\nDone! Saved 30 background clips.")