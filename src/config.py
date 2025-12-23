import os

# --- PATHS ---
DATASET_DIR = os.path.join("data", "raw", "UCF101", "ucf101-action-recognition", "train")
PROCESSED_DIR = os.path.join("data", "processed")
MODEL_PATH = os.path.join("models", "combat_pro_model.h5")

# --- DATA CONSTANTS ---
# The "Combat Suite"
CLASSES_LIST = [
    "Fencing",              # Weapons (Thin)
    "BoxingPunchingBag",    # Fast Hands / Equipment
    "Nunchucks",            # Weapons (Complex Motion)
    "SumoWrestling",        # distinct Bodies / Ring
    "Judo"                  # Grappling / White Uniforms
]

SEQUENCE_LENGTH = 15      # Increased to catch longer grappling moves
IMAGE_HEIGHT = 64         # DOUBLED RESOLUTION (Critical for accuracy)
IMAGE_WIDTH = 64
CHANNELS = 3

# --- TRAINING CONSTANTS ---
BATCH_SIZE = 4
EPOCHS = 40               # More epochs needed for higher resolution
SEED = 42