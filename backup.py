# demo_openvino_retail_reid.py - YOLOv8 + ByteTrack + Re-ID + OpenVINO
import argparse
import sys
import time
import csv
import json
import urllib.request
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any
from collections import defaultdict, deque
import cv2
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm

# OpenVINO runtime for IR (.xml/.bin)
try:
    from openvino.runtime import Core
    OV_AVAILABLE = True
except Exception:
    OV_AVAILABLE = False
    print("ERROR: openvino.runtime not available. Install with: pip install openvino")
    sys.exit(1)


# ---------- CONFIG ----------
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


# ---------- BBOX UTILITIES ----------

def calculate_iou(box1: List[int], box2: List[int]) -> float:
    """Calculate IoU between two boxes [x1, y1, x2, y2]"""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i < x1_i or y2_i < y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def match_face_to_person(face_box: List[int], person_boxes_with_ids: List[Tuple[int, List[int]]]) -> Optional[int]:
    """Match a face bbox to the best matching person track_id"""
    best_iou = CONFIG["face_iou_threshold"]
    best_track_id = None
    
    for track_id, person_box in person_boxes_with_ids:
        iou = calculate_iou(face_box, person_box)
        if iou > best_iou:
            best_iou = iou
            best_track_id = track_id
    
    return best_track_id


def expand_bbox(bbox: List[int], ratio: float, W: int, H: int) -> List[int]:
    """Expand bbox by ratio, clipped to frame boundaries"""
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    
    expand_w = int(w * ratio)
    expand_h = int(h * ratio)
    
    x1_exp = max(0, x1 - expand_w)
    y1_exp = max(0, y1 - expand_h)
    x2_exp = min(W - 1, x2 + expand_w)
    y2_exp = min(H - 1, y2 + expand_h)
    
    return [x1_exp, y1_exp, x2_exp, y2_exp]


def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Calculate cosine similarity between two embeddings"""
    dot_product = np.dot(emb1, emb2)
    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


# ---------- OPENVINO RE-ID EXTRACTOR ----------

class OpenVinoReIDExtractor:
    """Person Re-Identification using OpenVINO IR model"""
    def __init__(self, model_path: str, device: str = "CPU"):
        if not OV_AVAILABLE:
            raise RuntimeError("openvino.runtime not available")

        self.model_path = Path(model_path)
        
        if not self.model_path.exists():
            print(f"WARNING: Re-ID model not found at {self.model_path}")
            print("Re-ID functionality will be disabled.")
            print("Download from: https://storage.openvinotoolkit.org/repositories/open_model_zoo/2022.1/models_bin/3/person-reidentification-retail-0287/FP32/")
            self.enabled = False
            return

        print(f"Loading OpenVINO Re-ID model: {self.model_path}")
        self.ie = Core()
        self.model = self.ie.read_model(str(self.model_path))
        self.compiled = self.ie.compile_model(self.model, device)
        
        # Get input/output info
        self.input_layer = self.compiled.inputs[0]
        self.output_layer = self.compiled.outputs[0]
        
        # Input shape: typically [1, 3, 256, 128] for person-reidentification-retail
        in_shape = self.input_layer.shape
        if len(in_shape) >= 4:
            self.input_h = int(in_shape[-2]) if in_shape[-2] is not None else 256
            self.input_w = int(in_shape[-1]) if in_shape[-1] is not None else 128
        else:
            self.input_h = 256
            self.input_w = 128
        
        print(f"  Re-ID input size: {self.input_h}x{self.input_w}")
        print(f"  Re-ID output shape: {self.output_layer.shape}")
        self.enabled = True
    
    def _preprocess(self, person_roi: np.ndarray) -> np.ndarray:
        """Preprocess person image for Re-ID model"""
        # Resize to model input size
        x = cv2.resize(person_roi, (self.input_w, self.input_h))
        # Convert to RGB and normalize to [0, 1]
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # Normalize with ImageNet stats
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        x = (x - mean) / std
        # NCHW format
        x = x.transpose(2, 0, 1)[None]
        return x
    
    def extract(self, person_roi: np.ndarray) -> Optional[np.ndarray]:
        """Extract Re-ID embedding from person ROI"""
        if not self.enabled or person_roi.size == 0:
            return None
        
        try:
            x = self._preprocess(person_roi)
            res = self.compiled([x])
            embedding = np.array(res[self.output_layer]).flatten()
            
            # L2 normalize
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            return embedding
        
        except Exception as e:
            if not hasattr(self, '_error_printed'):
                print(f"[ERROR] Re-ID extraction failed: {e}")
                self._error_printed = True
            return None


# ---------- OPENVINO RETAIL CLASSIFIER ----------

class OpenVinoRetailClassifier:
    """Gender/Age classifier using OpenVINO IR for age-gender-retail-0013"""
    def __init__(self, model_path: str, device: str = "CPU"):
        if not OV_AVAILABLE:
            raise RuntimeError("openvino.runtime not available")

        self.model_path = Path(model_path)

        if not self.model_path.exists():
            print(f"OpenVINO IR model not found at {self.model_path}")
            raise FileNotFoundError(self.model_path)

        print(f"Loading OpenVINO gender/age model: {self.model_path}")
        self.ie = Core()
        self.model = self.ie.read_model(str(self.model_path))
        self.compiled = self.ie.compile_model(self.model, device)

        # Determine outputs by shape
        outs = list(self.compiled.outputs)
        self.out_age = None
        self.out_prob = None
        for o in outs:
            try:
                dims = [d for d in o.shape if isinstance(d, int) and d is not None]
                prod = int(np.prod(dims)) if dims else 0
            except Exception:
                prod = 0

            if prod == 1 and self.out_age is None:
                self.out_age = o
            elif prod == 2 and self.out_prob is None:
                self.out_prob = o

        # Input shape
        inp = self.compiled.inputs[0]
        in_shape = inp.shape
        if len(in_shape) >= 4:
            self.input_h = int(in_shape[-2]) if in_shape[-2] is not None else 62
            self.input_w = int(in_shape[-1]) if in_shape[-1] is not None else 62
        else:
            self.input_h = 62
            self.input_w = 62

        print(f"  Gender/Age input size: {self.input_h}x{self.input_w}")

    def _preprocess(self, face_bgr: np.ndarray) -> np.ndarray:
        x = cv2.resize(face_bgr, (self.input_w, self.input_h))
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        return x

    def predict(self, roi: np.ndarray) -> Tuple[str, float, str, float]:
        """Return (gender, gender_conf, age_range, age_conf)"""
        if roi.size == 0:
            return "unknown", 0.0, "unknown", 0.0

        try:
            x = self._preprocess(roi)
            res = self.compiled([x])

            age_hat = None
            prob = None
            if self.out_age is not None and self.out_age in res:
                age_hat = np.array(res[self.out_age]).reshape(-1)[0]
            else:
                for k, v in res.items():
                    arr = np.array(v).flatten()
                    if arr.size == 1:
                        age_hat = float(arr[0]); break

            if self.out_prob is not None and self.out_prob in res:
                prob = np.array(res[self.out_prob]).reshape(-1)
            else:
                for k, v in res.items():
                    arr = np.array(v).flatten()
                    if arr.size == 2:
                        prob = arr; break

            gender = "unknown"
            gender_conf = 0.0
            age_range = "unknown"
            age_conf = 0.0

            if prob is not None:
                female, male = float(prob[0]), float(prob[1])
                gender = "male" if male >= female else "female"
                gender_conf = max(male, female)

            if age_hat is not None:
                age_years = float(age_hat) * 100.0
                age_years = max(0, min(100, age_years))
                age_range = self._map_age_to_range(age_years)
                age_conf = 0.85

            return gender, gender_conf, age_range, age_conf

        except Exception as e:
            if not hasattr(self, '_error_printed'):
                print(f"\n[ERROR] Classification failed: {e}")
                self._error_printed = True
            return "unknown", 0.0, "unknown", 0.0

    def _map_age_to_range(self, age: float) -> str:
        age = int(round(age))
        if age <= 12:
            return "0-12"
        elif age <= 17:
            return "13-17"
        elif age <= 24:
            return "18-24"
        elif age <= 34:
            return "25-34"
        elif age <= 44:
            return "35-44"
        elif age <= 54:
            return "45-54"
        elif age <= 64:
            return "55-64"
        else:
            return "65+"


# ---------- TRACK STATE WITH RE-ID ----------

class TrackState:
    """Track state with Re-ID embeddings"""
    def __init__(self, track_id: int, fps: float):
        self.track_id = track_id
        self.fps = fps
        
        # Gender/Age
        self.gender_probs = {"male": 0.5, "female": 0.5}
        self.gender = "unknown"
        self.gender_conf = 0.0
        self.age_history = deque(maxlen=CONFIG["age_window"])
        self.age_range = "unknown"
        self.age_conf = 0.0
        
        # Timing
        self.first_seen = None
        self.last_seen = None
        self.last_event_time = None
        self.last_classify_frame = -999
        self.last_reid_frame = -999
        
        # Stats
        self.total_classifications = 0
        self.successful_classifications = 0
        
        # Re-ID embeddings gallery
        self.embeddings: List[np.ndarray] = []
        self.embedding_frames: List[int] = []
        
        # Re-identification flag
        self.was_reidentified = False
        self.reidentified_from_id = None
        
    def should_classify(self, frame_idx: int, interval: int) -> bool:
        return (frame_idx - self.last_classify_frame) >= interval
    
    def should_extract_reid(self, frame_idx: int, interval: int) -> bool:
        return (frame_idx - self.last_reid_frame) >= interval
    
    def add_embedding(self, embedding: np.ndarray, frame_idx: int):
        """Add Re-ID embedding to gallery"""
        if embedding is None:
            return
        
        self.embeddings.append(embedding)
        self.embedding_frames.append(frame_idx)
        
        # Keep only recent embeddings
        max_size = CONFIG["reid_gallery_size"]
        if len(self.embeddings) > max_size:
            self.embeddings = self.embeddings[-max_size:]
            self.embedding_frames = self.embedding_frames[-max_size:]
    
    def get_average_embedding(self) -> Optional[np.ndarray]:
        """Get average of all embeddings in gallery"""
        if not self.embeddings:
            return None
        
        avg = np.mean(self.embeddings, axis=0)
        norm = np.linalg.norm(avg)
        if norm > 0:
            avg = avg / norm
        return avg
    
    def match_embedding(self, query_embedding: np.ndarray) -> float:
        """Match query embedding against gallery, return max similarity"""
        if not self.embeddings or query_embedding is None:
            return 0.0
        
        similarities = [cosine_similarity(query_embedding, emb) for emb in self.embeddings]
        return max(similarities)
    
    def update_gender(self, gender: str, conf: float, alpha: float = None):
        if alpha is None:
            alpha = CONFIG["ema_alpha"]
        
        if gender in ["male", "female"]:
            for g in ["male", "female"]:
                raw_prob = 1.0 if g == gender else 0.0
                self.gender_probs[g] = alpha * raw_prob + (1 - alpha) * self.gender_probs[g]
            
            if self.gender_probs["male"] > self.gender_probs["female"]:
                self.gender = "male"
                self.gender_conf = self.gender_probs["male"]
            else:
                self.gender = "female"
                self.gender_conf = self.gender_probs["female"]
    
    def update_age(self, age_range: str, conf: float):
        if age_range in AGE_RANGES:
            self.age_history.append((age_range, conf))
            
            if len(self.age_history) >= 3:
                votes = [ar for ar, _ in self.age_history]
                most_common = max(set(votes), key=votes.count)
                
                confs = [c for ar, c in self.age_history if ar == most_common]
                self.age_range = most_common
                self.age_conf = float(np.mean(confs))
    
    def merge_from(self, other_track: 'TrackState'):
        """Merge data from another track (for re-identification)"""
        # Merge embeddings
        self.embeddings.extend(other_track.embeddings)
        self.embedding_frames.extend(other_track.embedding_frames)
        
        # Keep only recent ones
        max_size = CONFIG["reid_gallery_size"]
        if len(self.embeddings) > max_size:
            self.embeddings = self.embeddings[-max_size:]
            self.embedding_frames = self.embedding_frames[-max_size:]
        
        # Merge gender/age if more confident
        if other_track.gender_conf > self.gender_conf:
            self.gender = other_track.gender
            self.gender_conf = other_track.gender_conf
            self.gender_probs = other_track.gender_probs.copy()
        
        if other_track.age_conf > self.age_conf:
            self.age_range = other_track.age_range
            self.age_conf = other_track.age_conf
            self.age_history = other_track.age_history.copy()
        
        # Update timing
        if other_track.first_seen and (not self.first_seen or other_track.first_seen < self.first_seen):
            self.first_seen = other_track.first_seen
        
        # Merge stats
        self.total_classifications += other_track.total_classifications
        self.successful_classifications += other_track.successful_classifications
    
    def should_emit_event(self, current_time: float, interval: float = 2.0) -> bool:
        if self.last_event_time is None:
            return True
        return (current_time - self.last_event_time) >= interval
    
    def get_dwell_time(self) -> float:
        if self.first_seen is None or self.last_seen is None:
            return 0.0
        return self.last_seen - self.first_seen
    
    def to_event(self, timestamp: float) -> Dict[str, Any]:
        event = {
            "ts": timestamp,
            "camera_id": CONFIG["camera_id"],
            "area_id": CONFIG["area_id"],
            "track_id": self.track_id,
            "gender": self.gender,
            "gender_conf": round(self.gender_conf, 3),
            "age_range": self.age_range,
            "age_conf": round(self.age_conf, 3),
            "dwell": round(self.get_dwell_time(), 2),
            "classifications": self.total_classifications,
            "success_rate": round(self.successful_classifications / max(self.total_classifications, 1), 2)
        }
        
        if self.was_reidentified:
            event["reidentified"] = True
            event["original_id"] = self.reidentified_from_id
        
        return event


# ---------- RE-ID MANAGER ----------

class ReIDManager:
    """Manages Re-ID gallery and matching"""
    def __init__(self, reid_extractor: OpenVinoReIDExtractor):
        self.extractor = reid_extractor
        self.lost_tracks: Dict[int, TrackState] = {}  # Tracks that disappeared
        self.id_mapping: Dict[int, int] = {}  # ByteTrack ID -> Original ID mapping
        self.stats = {
            "reidentifications": 0,
            "false_positives_avoided": 0,
            "embeddings_extracted": 0
        }
    
    def get_mapped_id(self, bytetrack_id: int) -> int:
        """Get the original ID for a ByteTrack ID, or the ID itself if not mapped"""
        return self.id_mapping.get(bytetrack_id, bytetrack_id)
    
    def add_lost_track(self, track_state: TrackState, frame_idx: int):
        """Add a lost track to the gallery"""
        if not self.extractor.enabled:
            return
        
        if track_state.embeddings:  # Only store if we have embeddings
            track_state.last_seen_frame = frame_idx
            self.lost_tracks[track_state.track_id] = track_state
            
            # Clean up old lost tracks
            max_lost = CONFIG["reid_max_lost_frames"]
            to_remove = []
            for tid, ts in self.lost_tracks.items():
                if hasattr(ts, 'last_seen_frame') and frame_idx - ts.last_seen_frame > max_lost:
                    to_remove.append(tid)
            
            for tid in to_remove:
                del self.lost_tracks[tid]
    
    def match_new_track(self, person_roi: np.ndarray, frame_idx: int, bytetrack_id: int) -> Optional[Tuple[TrackState, int]]:
        """Try to match a new track against lost tracks. Returns (matched_track, original_id) or None"""
        if not self.extractor.enabled or not self.lost_tracks:
            return None
        
        # Extract embedding for new detection
        new_embedding = self.extractor.extract(person_roi)
        if new_embedding is None:
            return None
        
        self.stats["embeddings_extracted"] += 1
        
        # Match against lost tracks
        threshold = CONFIG["reid_similarity_threshold"]
        best_match = None
        best_original_id = None
        best_similarity = threshold
        
        for track_id, lost_track in self.lost_tracks.items():
            similarity = lost_track.match_embedding(new_embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = lost_track
                best_original_id = track_id
        
        if best_match and best_original_id:
            self.stats["reidentifications"] += 1
            # Create ID mapping: ByteTrack's new ID -> Original ID
            self.id_mapping[bytetrack_id] = best_original_id
            # Remove from lost tracks
            del self.lost_tracks[best_original_id]
            return (best_match, best_original_id)
        
        return None
    
    def extract_and_store(self, track_state: TrackState, person_roi: np.ndarray, frame_idx: int):
        """Extract and store embedding for an active track"""
        if not self.extractor.enabled:
            return
        
        embedding = self.extractor.extract(person_roi)
        if embedding is not None:
            track_state.add_embedding(embedding, frame_idx)
            track_state.last_reid_frame = frame_idx
            self.stats["embeddings_extracted"] += 1


# ---------- UTILS ----------
def smart_download(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    print(f"Downloading: {url} -> {dst}")
    urllib.request.urlretrieve(url, dst.as_posix())
    if not dst.exists() or dst.stat().st_size == 0:
        raise RuntimeError(f"Download failed: {url}")
    return dst

def ensure_any(urls: List[str], dst: Path) -> Path:
    for url in urls:
        try:
            return smart_download(url, dst)
        except Exception as e:
            print(f"Trying next URL (error: {e})")
    raise RuntimeError(f"Could not download from any URL: {urls}")

def ensure_weights(tag: str) -> Path:
    if tag == "person":
        weights_name = get_person_weights_name()
        dst = MODEL_DIR / weights_name
        if dst.exists() and dst.stat().st_size > 0:
            return dst
        return smart_download(f"{ULTRA_ASSETS}/{weights_name}", dst)
    if tag == "face":
        return ensure_any(FACE_URLS, MODEL_DIR / f"yolov8{CONFIG.get('model_size', 'n')}-face.pt")
    if tag == "head":
        return ensure_any(HEAD_URLS, MODEL_DIR / "yolov8n-head.pt")
    raise FileNotFoundError(f"Unsupported tag: {tag}")

def ensure_tracker_config():
    tracker_path = Path(CONFIG["tracker"])
    if tracker_path.exists():
        return tracker_path
    
    print(f"Creating default ByteTrack config: {tracker_path}")
    tracker_path.parent.mkdir(parents=True, exist_ok=True)
    
    default_config = """# ByteTrack Configuration
tracker_type: bytetrack
track_high_thresh: 0.5
track_low_thresh: 0.1
new_track_thresh: 0.6
track_buffer: 30
match_thresh: 0.8
fuse_score: True
min_box_area: 10
mot20: False
"""
    tracker_path.write_text(default_config, encoding="utf-8")
    return tracker_path

def build_video_io(src: str, fps_override: Optional[float] = None):
    if src == "0":
        cap = cv2.VideoCapture(0)
    else:
        video_path = Path(src)
        if video_path.exists():
            cap = cv2.VideoCapture(str(video_path))
        elif not video_path.is_absolute():
            alt_path = INPUT_DIR / video_path
            if alt_path.exists():
                video_path = alt_path
                cap = cv2.VideoCapture(str(video_path))
            else:
                raise FileNotFoundError(f"Video not found: {src}")
        else:
            raise FileNotFoundError(f"Video not found: {video_path}")
    
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {src}")
    
    fps = fps_override or cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = OUTPUT_DIR / f"tracked_{timestamp}.mp4"
    
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h)
    )
    
    return cap, writer, out_path, fps, (w, h)

def draw_tracked_box(img, xyxy, track_id: int, color, label: str, conf: float, 
                     gender: str = None, age: str = None, gender_conf: float = None, 
                     age_conf: float = None, is_reidentified: bool = False):
    x1, y1, x2, y2 = map(int, xyxy)
    
    # Use special color for re-identified tracks
    if is_reidentified:
        track_color = COLORS["reidentified"]
        thickness = 3
    else:
        track_color = generate_color(track_id)
        thickness = 2
    
    cv2.rectangle(img, (x1, y1), (x2, y2), track_color, thickness)
    
    text = f"#{track_id}"
    if is_reidentified:
        text += " [ReID]"
    
    if gender and gender != "unknown":
        if gender_conf is not None:
            text += f" {gender[0].upper()}({gender_conf:.2f})"
        else:
            text += f" {gender[0].upper()}"
    if age and age != "unknown":
        if age_conf is not None:
            text += f" {age}({age_conf:.2f})"
        else:
            text += f" {age}"
    text += f" {conf:.2f}"
    
    if gender in COLORS:
        indicator_color = COLORS[gender]
    else:
        indicator_color = track_color
    
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), indicator_color, -1)
    cv2.putText(img, text, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, (255, 255, 255), 1, cv2.LINE_AA)
    
def draw_box(img, xyxy, color, label: str, conf: float):
    """Draw simple detection box"""
    x1, y1, x2, y2 = map(int, xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    text = f"{label} {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
    cv2.putText(img, text, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 
                0.45, (0, 0, 0), 1, cv2.LINE_AA)

def find_person_class_id(names: Dict[int, str]) -> Optional[int]:
    for cid, cname in names.items():
        if str(cname).lower() == "person":
            return cid
    return None

def clip_box(w, h, x1, y1, x2, y2):
    return [max(0, int(x1)), max(0, int(y1)), min(w - 1, int(x2)), min(h - 1, int(y2))]


# ---------- MAIN ----------
def main():
    parser = argparse.ArgumentParser(description="YOLOv8 + ByteTrack + Re-ID + OpenVINO")
    parser.add_argument("--video", type=str, default="sample.mp4", help="Video file or 0 for webcam")
    parser.add_argument("--show", action="store_true", help="Display tracking results")
    parser.add_argument("--no-reid", action="store_true", help="Disable Re-ID")
    args = parser.parse_args()

    if args.no_reid:
        CONFIG["reid_enabled"] = False

    print("YOLOv8 + ByteTrack + Re-ID + OpenVINO Retail Classification")
    print("=" * 60)
    print("\nConfiguration:")
    for key, val in CONFIG.items():
        print(f"   {key}: {val}")
    print()

    # Ensure tracker config
    tracker_config = ensure_tracker_config()
    print(f"Tracker config: {tracker_config}\n")

    # Load detection models
    models = {}
    if CONFIG["detect_person"]:
        models["person"] = YOLO(str(ensure_weights("person")))
    if CONFIG["detect_face"]:
        models["face"] = YOLO(str(ensure_weights("face")))
    if CONFIG["detect_head"]:
        models["head"] = YOLO(str(ensure_weights("head")))

    if not models:
        print("No detection models loaded")
        sys.exit(1)

    # Load OpenVINO classifier
    print(f"\nInitializing OpenVINO classifiers...")
    classifier = OpenVinoRetailClassifier(model_path=CONFIG["gender_age_model"])
    
    # Load Re-ID extractor
    reid_extractor = None
    reid_manager = None
    if CONFIG["reid_enabled"]:
        reid_extractor = OpenVinoReIDExtractor(model_path=CONFIG["reid_model"])
        if reid_extractor.enabled:
            reid_manager = ReIDManager(reid_extractor)
            print("Re-ID system: ENABLED")
        else:
            print("Re-ID system: DISABLED (model not found)")
    else:
        print("Re-ID system: DISABLED (by config)")

    # Get person class ID
    person_cls_id = None
    if "person" in models:
        names = getattr(models["person"], "names", {}) or {}
        person_cls_id = find_person_class_id(names)
        print(f"\nPerson class ID: {person_cls_id}")

    # Setup video I/O
    cap, writer, out_path, fps_out, (W, H) = build_video_io(args.video, CONFIG["fps_override"])
    print(f"Video: {args.video} | {W}x{H} @ {fps_out:.2f} FPS")
    print(f"Output: {out_path}\n")

    # CSV setup
    csv_writer = None
    csv_file = None
    if CONFIG["save_csv"]:
        csv_path = OUTPUT_DIR / f"tracks_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        csv_file = open(csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame", "stream", "track_id", "cls_id", "cls_name", "conf", 
                            "x1", "y1", "x2", "y2", "gender", "gender_conf", "age_range", 
                            "age_conf", "reidentified"])
        print(f"CSV: {csv_path}")

    # Event log setup
    event_file = None
    if CONFIG["save_events"]:
        event_path = OUTPUT_DIR / f"events_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        event_file = open(event_path, "w", encoding="utf-8")
        print(f"Events: {event_path}")

    # Track management
    track_states: Dict[int, TrackState] = {}
    prev_track_ids = set()
    next_new_id = 100000  # IDs for re-identified tracks
    
    frame_idx = 0
    t0 = time.time()
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    pbar = tqdm(total=total_frames, desc="Processing", unit="frame")

    # Statistics
    stats = {
        "total_tracks": 0,
        "classifications": 0,
        "successful_classifications": 0,
        "events_emitted": 0,
        "faces_detected": 0,
        "faces_matched": 0,
        "reidentifications": 0
    }

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            current_time = time.time()
            current_track_ids = set()

            # --- PERSON TRACKING ---
            person_boxes_with_ids = []
            person_tracks = []
            new_detections = []  # Store new detections for Re-ID matching
            
            if "person" in models:
                results = models["person"].track(
                    source=frame,
                    imgsz=CONFIG["imgsz"],
                    conf=CONFIG["conf_person"],
                    device=CONFIG["device"],
                    half=CONFIG["half"],
                    iou=CONFIG["iou_threshold"],
                    max_det=CONFIG["max_det"],
                    agnostic_nms=False,
                    persist=CONFIG["persist"],
                    tracker=str(tracker_config),
                    verbose=False
                )[0]

                if results and results.boxes is not None and results.boxes.id is not None:
                    for i, b in enumerate(results.boxes):
                        cls_id = int(b.cls[0].item())
                        if person_cls_id is None or cls_id == person_cls_id:
                            xyxy = b.xyxy[0].tolist()
                            conf = float(b.conf[0].item())
                            track_id = int(b.id[0].item())
                            
                            person_box = clip_box(W, H, *xyxy)
                            
                            # Check if ByteTrack ID is already mapped to an original ID
                            if reid_manager:
                                original_id = reid_manager.get_mapped_id(track_id)
                                if original_id != track_id:
                                    # This ByteTrack ID is mapped to a previously re-identified track
                                    if original_id in track_states:
                                        # Update the existing track with this ID
                                        track_states[original_id].last_seen = current_time
                                        person_boxes_with_ids.append((original_id, person_box))
                                        current_track_ids.add(original_id)
                                        person_tracks.append((original_id, person_box, conf))
                                        
                                        # Extract Re-ID embedding periodically
                                        if track_states[original_id].should_extract_reid(
                                            frame_idx, CONFIG["reid_extract_interval"]):
                                            x1, y1, x2, y2 = person_box
                                            person_roi = frame[y1:y2, x1:x2]
                                            reid_manager.extract_and_store(track_states[original_id], person_roi, frame_idx)
                                        continue
                            
                            # Check if this is a new track
                            is_new_track = track_id not in track_states
                            display_id = track_id  # Default to ByteTrack ID
                            
                            if is_new_track:
                                # Try Re-ID matching for new tracks
                                match_result = None
                                if reid_manager:
                                    x1, y1, x2, y2 = person_box
                                    person_roi = frame[y1:y2, x1:x2]
                                    match_result = reid_manager.match_new_track(person_roi, frame_idx, track_id)
                                
                                if match_result:
                                    # Re-identification successful! Use original track ID
                                    matched_track, original_id = match_result
                                    display_id = original_id
                                    matched_track.was_reidentified = True
                                    matched_track.reidentified_from_id = original_id
                                    matched_track.last_seen = current_time
                                    matched_track.first_seen = matched_track.first_seen or current_time
                                    # Store with original ID
                                    track_states[original_id] = matched_track
                                    stats["reidentifications"] += 1
                                    print(f"\n[Re-ID] Track #{original_id} re-identified (ByteTrack gave #{track_id}, mapped to #{original_id})")
                                    
                                    # Update person_boxes_with_ids to use original ID
                                    person_boxes_with_ids.append((original_id, person_box))
                                    current_track_ids.add(original_id)
                                    person_tracks.append((original_id, person_box, conf))
                                else:
                                    # Truly new track
                                    track_states[track_id] = TrackState(track_id, fps_out)
                                    track_states[track_id].first_seen = current_time
                                    track_states[track_id].last_seen = current_time
                                    stats["total_tracks"] += 1
                                    new_detections.append((track_id, person_box))
                                    person_boxes_with_ids.append((track_id, person_box))
                                    current_track_ids.add(track_id)
                                    person_tracks.append((track_id, person_box, conf))
                            else:
                                # Existing track
                                track_states[track_id].last_seen = current_time
                                person_boxes_with_ids.append((track_id, person_box))
                                current_track_ids.add(track_id)
                                person_tracks.append((track_id, person_box, conf))
                            
                            # Extract Re-ID embedding periodically for existing tracks
                            if not is_new_track and reid_manager and track_id in track_states:
                                if track_states[track_id].should_extract_reid(
                                    frame_idx, CONFIG["reid_extract_interval"]):
                                    x1, y1, x2, y2 = person_box
                                    person_roi = frame[y1:y2, x1:x2]
                                    reid_manager.extract_and_store(track_states[track_id], person_roi, frame_idx)

            # --- DETECT LOST TRACKS ---
            if reid_manager:
                lost_track_ids = prev_track_ids - current_track_ids
                for lost_id in lost_track_ids:
                    if lost_id in track_states:
                        track_state = track_states[lost_id]
                        reid_manager.add_lost_track(track_state, frame_idx)
                        print(f"[Lost] Track #{lost_id} added to Re-ID gallery "
                              f"(embeddings: {len(track_state.embeddings)})")

            prev_track_ids = current_track_ids.copy()

            # --- FACE DETECTION ---
            face_detections = []
            head_detections = []
            
            if "face" in models:
                face_results = models["face"].predict(
                    source=frame,
                    imgsz=CONFIG["face_imgsz"],
                    conf=CONFIG["conf_face"],
                    device=CONFIG["device"],
                    half=CONFIG["half"],
                    iou=0.5,
                    max_det=100,
                    verbose=False
                )[0]
                
                if face_results and face_results.boxes is not None:
                    for b in face_results.boxes:
                        fx1, fy1, fx2, fy2 = b.xyxy[0].tolist()
                        face_conf = float(b.conf[0].item())
                        face_cls = int(b.cls[0].item())
                        face_bbox = clip_box(W, H, int(fx1), int(fy1), int(fx2), int(fy2))
                        face_detections.append((face_bbox, face_conf, face_cls))
                    stats["faces_detected"] += len(face_detections)
            
            if "head" in models:
                head_results = models["head"].predict(
                    source=frame,
                    imgsz=CONFIG["face_imgsz"],
                    conf=CONFIG["conf_head"],
                    device=CONFIG["device"],
                    half=CONFIG["half"],
                    iou=0.5,
                    max_det=100,
                    verbose=False
                )[0]

                if head_results and head_results.boxes is not None:
                    for b in head_results.boxes:
                        hx1, hy1, hx2, hy2 = b.xyxy[0].tolist()
                        head_conf = float(b.conf[0].item())
                        head_cls = int(b.cls[0].item())
                        head_bbox = clip_box(W, H, int(hx1), int(hy1), int(hx2), int(hy2))
                        head_detections.append((head_bbox, head_conf, head_cls))

                for (xyxy, conf, _) in head_detections:
                    draw_box(frame, xyxy, COLORS["head"], "head", conf)

            # --- MATCH FACES TO PERSON TRACKS & CLASSIFY ---
            for face_idx, (face_bbox, face_conf, _) in enumerate(face_detections):
                matched_track_id = match_face_to_person(face_bbox, person_boxes_with_ids)
                
                if matched_track_id is not None:
                    stats["faces_matched"] += 1
                    track_state = track_states[matched_track_id]
                    
                    should_classify = track_state.should_classify(frame_idx, CONFIG["classify_interval"])
                    
                    if should_classify:
                        expanded_bbox = expand_bbox(face_bbox, CONFIG["face_expand_ratio"], W, H)
                        x1, y1, x2, y2 = expanded_bbox
                        face_roi = frame[y1:y2, x1:x2]
                        
                        if face_roi.size > 0:
                            track_state.total_classifications += 1
                            stats["classifications"] += 1
                            
                            gender, gender_conf, age_range, age_conf = classifier.predict(face_roi)
                            
                            if gender != "unknown":
                                track_state.update_gender(gender, gender_conf)
                                track_state.successful_classifications += 1
                                stats["successful_classifications"] += 1
                            
                            if age_range != "unknown":
                                track_state.update_age(age_range, age_conf)
                            
                            track_state.last_classify_frame = frame_idx
                
                draw_box(frame, face_bbox, COLORS["face"], "face", face_conf)

            # --- DRAW PERSON TRACKS ---
            for track_id, person_box, person_conf in person_tracks:
                track_state = track_states[track_id]
                
                draw_tracked_box(frame, person_box, track_id, COLORS["person"], "person", 
                               person_conf, track_state.gender, track_state.age_range,
                               track_state.gender_conf, track_state.age_conf,
                               is_reidentified=track_state.was_reidentified)
                
                if csv_writer:
                    x1, y1, x2, y2 = person_box
                    csv_writer.writerow([
                        frame_idx, "person", track_id, person_cls_id, "person", 
                        f"{person_conf:.4f}", x1, y1, x2, y2,
                        track_state.gender, f"{track_state.gender_conf:.4f}",
                        track_state.age_range, f"{track_state.age_conf:.4f}",
                        track_state.was_reidentified
                    ])
                
                if event_file and track_state.should_emit_event(current_time, interval=2.0):
                    if track_state.gender != "unknown" or track_state.age_range != "unknown":
                        event = track_state.to_event(current_time)
                        event_file.write(json.dumps(event) + "\n")
                        track_state.last_event_time = current_time
                        stats["events_emitted"] += 1

            # --- OVERLAY INFO ---
            active_tracks = len([t for t in track_states.values() 
                               if t.last_seen and current_time - t.last_seen < 1.0])
            reidentified_count = len([t for t in track_states.values() if t.was_reidentified])
            
            info_text = f"Frame: {frame_idx} | Active: {active_tracks} | Total: {stats['total_tracks']} | ReID: {reidentified_count}"
            cv2.putText(frame, info_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, info_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (0, 0, 0), 1, cv2.LINE_AA)
            
            stats_text = f"Faces: {len(face_detections)} | Matched: {stats['faces_matched']} | Classifications: {stats['classifications']}"
            cv2.putText(frame, stats_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, stats_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (0, 0, 0), 1, cv2.LINE_AA)
            
            if reid_manager:
                reid_text = f"Lost Gallery: {len(reid_manager.lost_tracks)} | Embeddings: {reid_manager.stats['embeddings_extracted']}"
                cv2.putText(frame, reid_text, (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.5, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, reid_text, (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.5, (0, 255, 255), 1, cv2.LINE_AA)

            writer.write(frame)
            
            if args.show:
                # Calculate display size with padding to fit within typical screen
                padding = 100  # pixels padding on each side
                max_display_width = 1800  # Leave room for padding
                max_display_height = 900   # Leave room for padding
                
                # Calculate scaling factor to fit within display area
                scale_w = max_display_width / W
                scale_h = max_display_height / H
                scale = min(scale_w, scale_h, 1.0)  # Don't upscale
                
                if scale < 1.0:
                    new_width = int(W * scale)
                    new_height = int(H * scale)
                    display_frame = cv2.resize(frame, (new_width, new_height))
                else:
                    display_frame = frame
                
                # Create window with specific size
                window_name = "YOLOv8 + ByteTrack + Re-ID + OpenVINO"
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window_name, display_frame.shape[1], display_frame.shape[0])
                
                cv2.imshow(window_name, display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                elif key == ord('p'):
                    cv2.waitKey(0)

            frame_idx += 1
            pbar.update(1)

    finally:
        cap.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()
        if csv_file:
            csv_file.close()
        if event_file:
            event_file.close()
        pbar.close()

    # --- SUMMARY ---
    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Processing Complete!")
    print(f"{'='*60}")
    print(f"Output video: {out_path}")
    print(f"Time: {elapsed:.2f}s")
    print(f"Frames: {frame_idx}")
    print(f"Throughput: {frame_idx/max(elapsed,1):.2f} FPS")
    
    print(f"\nStatistics:")
    print(f"  Total unique tracks: {stats['total_tracks']}")
    print(f"  Re-identifications: {stats['reidentifications']}")
    print(f"  Faces detected: {stats['faces_detected']}")
    print(f"  Faces matched to tracks: {stats['faces_matched']}")
    print(f"  Match rate: {100*stats['faces_matched']/max(stats['faces_detected'],1):.1f}%")
    print(f"  Classification attempts: {stats['classifications']}")
    print(f"  Successful classifications: {stats['successful_classifications']}")
    print(f"  Success rate: {100*stats['successful_classifications']/max(stats['classifications'],1):.1f}%")
    print(f"  Events emitted: {stats['events_emitted']}")
    
    if reid_manager:
        print(f"\nRe-ID Statistics:")
        print(f"  Total re-identifications: {reid_manager.stats['reidentifications']}")
        print(f"  Embeddings extracted: {reid_manager.stats['embeddings_extracted']}")
        print(f"  Remaining lost tracks: {len(reid_manager.lost_tracks)}")
    
    print(f"\nTrack Summary:")
    male_count = sum(1 for t in track_states.values() if t.gender == "male")
    female_count = sum(1 for t in track_states.values() if t.gender == "female")
    unknown_count = sum(1 for t in track_states.values() if t.gender == "unknown")
    reidentified_count = sum(1 for t in track_states.values() if t.was_reidentified)
    print(f"  Male: {male_count}")
    print(f"  Female: {female_count}")
    print(f"  Unknown: {unknown_count}")
    print(f"  Re-identified: {reidentified_count}")
    
    age_dist = defaultdict(int)
    for t in track_states.values():
        age_dist[t.age_range] += 1
    print(f"\nAge Distribution:")
    for age_range in AGE_RANGES + ["unknown"]:
        count = age_dist.get(age_range, 0)
        if count > 0:
            print(f"  {age_range}: {count}")
    
    print(f"\nTop 5 Tracks by Dwell Time:")
    sorted_tracks = sorted(track_states.values(), 
                          key=lambda t: t.get_dwell_time(), 
                          reverse=True)[:5]
    for i, t in enumerate(sorted_tracks, 1):
        reid_marker = " [ReID]" if t.was_reidentified else ""
        print(f"  #{t.track_id}{reid_marker}: {t.gender} {t.age_range} "
              f"(dwell: {t.get_dwell_time():.1f}s)")
    
    if CONFIG["save_csv"]:
        print(f"\nCSV: {csv_path}")
    if CONFIG["save_events"]:
        print(f"Events: {event_path}")

if __name__ == "__main__":
    main()