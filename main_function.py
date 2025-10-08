import argparse
import time
import csv
from ultralytics import YOLO
import cv2

import config
import utils
from tracking import TrackState
from reid import ReIDManager, OpenVinoReIDExtractor
from classifier import OpenVinoRetailClassifier

def load_args():
    parser = argparse.ArgumentParser(description="YOLOv8 + ByteTrack + Re-ID + OpenVINO")
    parser.add_argument("--video", type=str, default="sample.mp4", help="Video file or 0 for webcam")
    parser.add_argument("--show", action="store_true", help="Display tracking results")
    parser.add_argument("--no-reid", action="store_true", help="Disable Re-ID")
    args = parser.parse_args()

    return args

def load_models():
    models = {}
    if config.CONFIG["detect_person"]:
        models["person"] = YOLO(str(utils.ensure_weights("person")))
    if config.CONFIG["detect_face"]:
        models["face"] = YOLO(str(utils.ensure_weights("face")))
    if config.CONFIG["detect_head"]:
        models["head"] = YOLO(str(utils.ensure_weights("head")))
    return models

def load_classifier():
    classifier = OpenVinoRetailClassifier(model_path=config.CONFIG["gender_age_model"])
    return classifier

def load_reid_extractor():
    reid_extractor = None
    reid_manager = None
    if config.CONFIG["reid_enabled"]:
        reid_extractor = OpenVinoReIDExtractor(model_path=config.CONFIG["reid_model"])
        if reid_extractor.enabled:
            reid_manager = ReIDManager(reid_extractor)
            print("Re-ID system: ENABLED")
        else:
            print("Re-ID system: DISABLED (model not found)")
    else:
        print("Re-ID system: DISABLED (by config)")
    return reid_extractor, reid_manager

def csv_setup():
    csv_writer = None
    csv_file = None
    if config.CONFIG["save_csv"]:
        csv_path = config.OUTPUT_DIR / f"tracks_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        csv_file = open(csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame", "stream", "track_id", "cls_id", "cls_name", "conf", 
                            "x1", "y1", "x2", "y2", "gender", "gender_conf", "age_range", 
                            "age_conf", "reidentified"])
        print(f"CSV: {csv_path}")
        return csv_writer, csv_file, csv_path
    
def person_tracking(models, frame, 
                    tracker_config, 
                    person_cls_id, 
                    W, H, 
                    reid_manager, track_states, 
                    current_time, current_track_ids, 
                    frame_idx, stats, fps_out):
    person_boxes_with_ids = []
    person_tracks = []
    new_detections = []  # Store new detections for Re-ID matching
    
    if "person" in models:
        results = models["person"].track(
            source=frame,
            imgsz=config.CONFIG["imgsz"],
            conf=config.CONFIG["conf_person"],
            device=config.CONFIG["device"],
            half=config.CONFIG["half"],
            iou=config.CONFIG["iou_threshold"],
            max_det=config.CONFIG["max_det"],
            agnostic_nms=False,
            persist=config.CONFIG["persist"],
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
                    
                    person_box = utils.clip_box(W, H, *xyxy)
                    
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
                                    frame_idx, config.CONFIG["reid_extract_interval"]):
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
                            frame_idx, config.CONFIG["reid_extract_interval"]):
                            x1, y1, x2, y2 = person_box
                            person_roi = frame[y1:y2, x1:x2]
                            reid_manager.extract_and_store(track_states[track_id], person_roi, frame_idx)
    return person_boxes_with_ids, person_tracks, new_detections

def detect_lost_tracks(reid_manager, prev_track_ids, current_track_ids, track_states, frame_idx):
    if reid_manager:
        lost_track_ids = prev_track_ids - current_track_ids
        for lost_id in lost_track_ids:
            if lost_id in track_states:
                track_state = track_states[lost_id]
                reid_manager.add_lost_track(track_state, frame_idx)
                print(f"[Lost] Track #{lost_id} added to Re-ID gallery "
                        f"(embeddings: {len(track_state.embeddings)})")
    return reid_manager, track_states

def face_head_detection(models, frame, stats, W, H):
    face_detections = []
    head_detections = []

    if "face" in models:
        face_results = models["face"].predict(
            source=frame,
            imgsz=config.CONFIG["face_imgsz"],
            conf=config.CONFIG["conf_face"],
            device=config.CONFIG["device"],
            half=config.CONFIG["half"],
            iou=0.5,
            max_det=100,
            verbose=False
        )[0]
        
        if face_results and face_results.boxes is not None:
            for b in face_results.boxes:
                fx1, fy1, fx2, fy2 = b.xyxy[0].tolist()
                face_conf = float(b.conf[0].item())
                face_cls = int(b.cls[0].item())
                face_bbox = utils.clip_box(W, H, int(fx1), int(fy1), int(fx2), int(fy2))
                face_detections.append((face_bbox, face_conf, face_cls))
            stats["faces_detected"] += len(face_detections)

    if "head" in models:
        head_results = models["head"].predict(
            source=frame,
            imgsz=config.CONFIG["face_imgsz"],
            conf=config.CONFIG["conf_head"],
            device=config.CONFIG["device"],
            half=config.CONFIG["half"],
            iou=0.5,
            max_det=100,
            verbose=False
        )[0]

        if head_results and head_results.boxes is not None:
            for b in head_results.boxes:
                hx1, hy1, hx2, hy2 = b.xyxy[0].tolist()
                head_conf = float(b.conf[0].item())
                head_cls = int(b.cls[0].item())
                head_bbox = utils.clip_box(W, H, int(hx1), int(hy1), int(hx2), int(hy2))
                head_detections.append((head_bbox, head_conf, head_cls))

        for (xyxy, conf, _) in head_detections:
            utils.draw_box(frame, xyxy, config.COLORS["head"], "head", conf)

    return face_detections, head_detections

def show_window(frame, W, H):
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

def overlay_info(track_states, current_time, frame_idx, stats, frame, face_detections, reid_manager):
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