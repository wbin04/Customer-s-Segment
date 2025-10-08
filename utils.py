from config import CONFIG, COLORS, MODEL_DIR, FACE_URLS, HEAD_URLS, ULTRA_ASSETS, INPUT_DIR, OUTPUT_DIR, generate_color, get_person_weights_name
from pathlib import Path
from typing import List, Optional, Dict
import cv2
import time
import urllib.request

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