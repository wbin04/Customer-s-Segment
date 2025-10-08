from tracking import TrackState
from config import CONFIG
from typing import Dict, Optional, Tuple
from pathlib import Path
import numpy as np
import cv2
import sys

class OpenVinoReIDExtractor:
    """Person Re-Identification using OpenVINO IR model"""
    def __init__(self, model_path: str, device: str = "CPU"):
        try:
            from openvino.runtime import Core
            OV_AVAILABLE = True
        except Exception:
            OV_AVAILABLE = False
            print("ERROR: openvino.runtime not available. Install with: pip install openvino")
            sys.exit(1)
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