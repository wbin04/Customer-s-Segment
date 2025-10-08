from pathlib import Path
import numpy as np
from typing import Tuple

CONFIG = {
    # Model settings
    "imgsz": 960,
    "face_imgsz": 512,
    
    # Confidence thresholds
    "conf_person": 0.5,
    "conf_face": 0.6,
    "conf_head": 0.7,
    
    # NMS settings
    "iou_threshold": 0.7,
    "max_det": 500,
    
    # Model size
    "model_size": "n",
    
    # Tracking settings
    "tracker": "trackers/bytetrack.yaml",
    "persist": True,
    
    # Detection targets
    "detect_person": True,
    "detect_face": True,
    "detect_head": True,
    
    # Optimization
    "device": None,
    "half": False,
    "head_ratio": 0.55,
    
    # Classification settings
    "classify_gender": True,
    "classify_age": True,
    "face_expand_ratio": 0.2,
    "face_iou_threshold": 0.045,
    
    # OpenVINO models
    "gender_age_model": "models/age-gender-recognition-retail-0013.xml",
    "reid_model": "models/person-reidentification-retail-0287.xml",
    
    # Model configuration
    "debug_predictions": False,
    
    # Temporal smoothing
    "ema_alpha": 0.7,
    "age_window": 20,
    
    # Classification throttling
    "classify_interval": 5,
    
    # Re-ID settings
    "reid_enabled": True,
    "reid_similarity_threshold": 0.6,  # Cosine similarity threshold
    "reid_max_lost_frames": 300,  # ~5s at 30fps
    "reid_gallery_size": 50,  # Max stored embeddings per track
    "reid_extract_interval": 10,  # Extract embedding every N frames
    
    # Camera/Area info
    "camera_id": "cam_01",
    "area_id": "counter_A",
    
    # Output
    "save_csv": True,
    "save_events": True,
    "fps_override": None,
}

# Age ranges
AGE_RANGES = ["0-12", "13-17", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"]

# Model URLs
ULTRA_ASSETS = "https://github.com/ultralytics/assets/releases/download/v0.0.0"

def get_person_weights_name():
    size = CONFIG.get("model_size", "n")
    return f"yolov8{size}.pt"

FACE_URLS = [f"https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8{CONFIG.get('model_size', 'n')}-face-lindevs.pt"]
HEAD_URLS = ["https://github.com/Abcfsa/YOLOv8_head_detector/raw/main/nano.pt"]

# Directories
MODEL_DIR = Path("models")
INPUT_DIR = Path("inputs")
OUTPUT_DIR = Path("outputs")
TRACKER_DIR = Path("trackers")

for d in [MODEL_DIR, INPUT_DIR, OUTPUT_DIR, TRACKER_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Colors
COLORS = {
    "person": (0, 255, 0),
    "face": (0, 215, 255),
    "head": (255, 0, 255),
    "male": (100, 150, 255),
    "female": (255, 150, 200),
    "unknown": (150, 150, 150),
    "reidentified": (0, 255, 255)  # Yellow for re-identified tracks
}

def generate_color(track_id: int) -> Tuple[int, int, int]:
    np.random.seed(track_id)
    return tuple(np.random.randint(0, 255, 3).tolist())