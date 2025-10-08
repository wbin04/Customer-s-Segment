from config import CONFIG, AGE_RANGES
from bbox_utilities import cosine_similarity
from typing import List, Optional, Dict, Any
import numpy as np
from collections import deque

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