from typing import List, Tuple, Optional
import numpy as np
from config import CONFIG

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