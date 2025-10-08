import sys
import time
from typing import Dict
import cv2
import json
from tqdm import tqdm
from collections import defaultdict

import config
import bbox_utilities
import utils
from tracking import TrackState
import main_function

def main():
    # Load arguments
    args = main_function.load_args()
    if args.no_reid:
        config.CONFIG["reid_enabled"] = False

    # Load config
    print("YOLOv8 + ByteTrack + Re-ID + OpenVINO Retail Classification")
    print("=" * 60)
    print("\nConfiguration:")
    for key, val in config.CONFIG.items():
        print(f"   {key}: {val}")
    print()

    # Ensure tracker config
    tracker_config = utils.ensure_tracker_config()
    print(f"Tracker config: {tracker_config}\n")

    # Load detection models
    models = main_function.load_models()
    if not models:
        print("No detection models loaded")
        sys.exit(1)

    # Load classifier model
    print(f"\nInitializing classifiers...")
    classifier = main_function.load_classifier()

    # Load ReID extractor
    reid_extractor, reid_manager = main_function.load_reid_extractor()

    # Get person class ID
    person_cls_id = None
    if "person" in models:
        names = getattr(models["person"], "names", {}) or {}
        person_cls_id = utils.find_person_class_id(names)
        print(f"\nPerson class ID: {person_cls_id}")

    # Setup video I/O
    cap, writer, out_path, fps_out, (W, H) = utils.build_video_io(args.video, config.CONFIG["fps_override"])
    print(f"Video: {args.video} | {W}x{H} @ {fps_out:.2f} FPS")
    print(f"Output: {out_path}\n")

    # CSV setup
    csv_writer, csv_file, csv_path = main_function.csv_setup()

    # Event log setup
    event_file = None
    if config.CONFIG["save_events"]:
        event_path = config.OUTPUT_DIR / f"events_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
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

    # Loop
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            current_time = time.time()
            current_track_ids = set()

            # person tracking
            person_boxes_with_ids, person_tracks, new_detections = main_function.person_tracking(models, frame, tracker_config, person_cls_id, W, H, 
                                                                                                reid_manager, track_states, 
                                                                                                current_time, current_track_ids, 
                                                                                                frame_idx, stats, fps_out)

            # detect lost track
            reid_manager, track_states = main_function.detect_lost_tracks(reid_manager, prev_track_ids, current_track_ids, track_states, frame_idx)
            prev_track_ids = current_track_ids.copy()

            # face head detection
            face_detections, head_detection = main_function.face_head_detection(models, frame, stats, W, H)

            # --- MATCH FACES TO PERSON TRACKS & CLASSIFY ---
            for face_idx, (face_bbox, face_conf, _) in enumerate(face_detections):
                matched_track_id = bbox_utilities.match_face_to_person(face_bbox, person_boxes_with_ids)
                
                if matched_track_id is not None:
                    stats["faces_matched"] += 1
                    track_state = track_states[matched_track_id]
                    
                    should_classify = track_state.should_classify(frame_idx, config.CONFIG["classify_interval"])
                    
                    if should_classify:
                        expanded_bbox = bbox_utilities.expand_bbox(face_bbox, config.CONFIG["face_expand_ratio"], W, H)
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
                
                utils.draw_box(frame, face_bbox, config.COLORS["face"], "face", face_conf)

            # --- DRAW PERSON TRACKS ---
            for track_id, person_box, person_conf in person_tracks:
                track_state = track_states[track_id]
                
                utils.draw_tracked_box(frame, person_box, track_id, config.COLORS["person"], "person", 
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
            main_function.overlay_info(track_states, current_time, frame_idx, stats, frame, face_detections, reid_manager)

            writer.write(frame)

            if args.show:
                main_function.show_window(frame, W, H)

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
    for age_range in config.AGE_RANGES + ["unknown"]:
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
    
    if config.CONFIG["save_csv"]:
        print(f"\nCSV: {csv_path}")
    if config.CONFIG["save_events"]:
        print(f"Events: {event_path}")

if __name__ == '__main__':
    main()