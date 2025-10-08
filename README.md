# YOLOv8 + ByteTrack + Re-ID + OpenVINO Retail Classification

## Mô tả
Ứng dụng kết hợp các thành phần:
- YOLOv8 để phát hiện người, khuôn mặt và đầu
- ByteTrack để theo dõi (tracking)
- OpenVINO để phân loại tuổi và giới tính (Retail Classification)
- Re-Identification (gắn lại ID cho tracks mất kết nối)

## Cấu trúc thư mục
```
├── models/           # Mô hình (.pt, .xml, .bin)
├── inputs/           # Video hoặc ảnh đầu vào
├── outputs/          # Video kết quả, JSONL sự kiện
├── trackers/         # Cấu hình ByteTrack (yaml)
├── docs/             # Tài liệu, hướng dẫn
├── main.py           # Entry point chính
├── main_function.py  # Các hàm xử lý chính (load args, person_tracking, ...)
├── config.py         # Thiết lập cấu hình chung
├── bbox_utilities.py # Hàm tính IoU, match và mở rộng bbox
├── utils.py          # Hàm hỗ trợ (I/O, draw, ensure_weights)
├── classifier.py     # Lớp OpenVinoRetailClassifier phân loại tuổi/giới tính
├── reid.py           # ReIDExtractor & ReIDManager cho gắn lại ID
├── tracking.py       # Class TrackState lưu trạng thái và xuất event
└── README.md         # Hướng dẫn sử dụng
```

Input videos: [GGDrive](https://drive.google.com/drive/folders/1DPQ5RrUjjXEVUm3iFgKnBXL8lmUjP0Iu?usp=sharing)

## Run cmd
    ```powershell
    pip install -r requirements.txt
    python main.py --video inputs/test7.mp4 --show
    ```

## Pipeline cơ bản
Luồng xử lý chính của chương trình:
1. Đọc và phân tích tham số dòng lệnh (`--video`, `--show`, `--no-reid`).
2. Khởi tạo mô hình YOLOv8 (`person`, `face`, `head`) thông qua `ultralytics.YOLO`.
3. Thiết lập classifier OpenVINO (`OpenVinoRetailClassifier`) và Re-ID (`OpenVinoReIDExtractor` + `ReIDManager`) nếu được bật.
4. Mở video đầu vào và khởi tạo `VideoWriter` để ghi video kết quả.
5. Tạo cấu trúc quản lý track (`TrackState`), các bộ đếm thống kê và thanh tiến trình (`tqdm`).
6. Vòng lặp xử lý từng frame:
   a. Theo dõi người với ByteTrack, kết hợp Re-ID để tái sử dụng ID mất kết nối (`person_tracking`).
   b. Phát hiện khuôn mặt và đầu (`face_head_detection`).
   c. Ghép mặt với track người, phân loại tuổi/giới tính nếu thỏa điều kiện (`match_face_to_person` + `classifier.predict`).
   d. Cập nhật trạng thái track, lưu kết quả vào CSV/JSON và vẽ bounding box lên khung hình.
   e. Hiển thị khung hình nếu sử dụng flag `--show`.
7. Sau khi hết frame, đóng các luồng I/O, cửa sổ hiển thị và in báo cáo thống kê tổng kết.

## Danh sách hàm và chức năng

### main.py
- `main()`: Hàm entry point, khởi tạo và điều phối toàn bộ pipeline (load args, mô hình, đọc-ghi video, tracking, classify, xuất CSV/JSONL).

### main_function.py
- `load_args()`: Phân tích tham số dòng lệnh (`--video`, `--show`, `--no-reid`).
- `load_models()`: Tạo và nạp các mô hình YOLOv8 (person, face, head).
- `load_classifier()`: Khởi tạo `OpenVinoRetailClassifier` cho phân loại tuổi/giới tính.
- `load_reid_extractor()`: Khởi tạo `OpenVinoReIDExtractor` và `ReIDManager` nếu bật Re-ID.
- `csv_setup()`: Chuẩn bị mở file CSV và writer (nếu `save_csv=True`).
- `person_tracking(models, frame, tracker_config, person_cls_id, W, H, reid_manager, track_states, current_time, current_track_ids, frame_idx, stats, fps_out)`: Thực thi ByteTrack, quản lý track mới/cũ, extract embedding, trả về `person_boxes_with_ids`, `person_tracks`, `new_detections`.
- `detect_lost_tracks(reid_manager, prev_track_ids, current_track_ids, track_states, frame_idx)`: Phát hiện track mất, thêm vào gallery Re-ID.
- `face_head_detection(models, frame, stats, W, H)`: Dò face và head, trả về danh sách bbox và confidence.
- `show_window(frame, W, H)`: Hiển thị khung hình đã scale trên cửa sổ OpenCV.
- `overlay_info(track_states, current_time, frame_idx, stats, frame, face_detections, reid_manager)`: Vẽ thông tin thống kê (frame, active tracks, faces…) lên khung.

### utils.py
- `smart_download(url, dst)`: Tải xuống file nếu chưa có.
- `ensure_any(urls, dst)`: Thử lần lượt nhiều URL để tải.
- `ensure_weights(tag)`: Đảm bảo weights YOLO (person/face/head) đã có.
- `ensure_tracker_config()`: Tạo file cấu hình ByteTrack mặc định nếu không tồn tại.
- `build_video_io(src, fps_override)`: Tạo `cv2.VideoCapture` và `cv2.VideoWriter`, trả về handle, path và fps.
- `draw_tracked_box(img, xyxy, track_id, color, label, conf, gender, age, gender_conf, age_conf, is_reidentified)`: Vẽ hộp người có ID, giới tính, tuổi.
- `draw_box(img, xyxy, color, label, conf)`: Vẽ bounding box đơn giản.
- `find_person_class_id(names)`: Tìm class ID cho nhãn "person".
- `clip_box(w, h, x1, y1, x2, y2)`: Clip tọa độ vào khung hình.

### bbox_utilities.py
- `calculate_iou(box1, box2)`: Tính Intersection over Union.
- `match_face_to_person(face_box, person_boxes_with_ids)`: Ghép bbox mặt với track người dựa trên IoU threshold.
- `expand_bbox(bbox, ratio, W, H)`: Mở rộng bbox theo tỷ lệ và clip.
- `cosine_similarity(emb1, emb2)`: Tính cosine similarity cho embeddings.

### classifier.py
- `OpenVinoRetailClassifier.__init__(model_path, device)`: Load mô hình IR, compile với OpenVINO.
- `OpenVinoRetailClassifier._preprocess(face_bgr)`: Resize, transpose ảnh cho đầu vào.
- `OpenVinoRetailClassifier.predict(roi)`: Trả về `(gender, gender_conf, age_range, age_conf)`.
- `OpenVinoRetailClassifier._map_age_to_range(age)`: Chuyển năm tuổi sang nhóm tuổi.

### tracking.py
- `TrackState.__init__(track_id, fps)`: Khởi tạo trạng thái track, embedding, stats.
- `should_classify(frame_idx, interval)`: Kiểm tra throttle classify.
- `should_extract_reid(frame_idx, interval)`: Kiểm tra throttle extract embedding.
- `add_embedding(embedding, frame_idx)`: Thêm embedding vào gallery.
- `get_average_embedding()`: Tính embedding trung bình.
- `match_embedding(query_embedding)`: So sánh query với gallery.
- `update_gender(gender, conf, alpha)`: EMA update xác suất giới tính.
- `update_age(age_range, conf)`: Cập nhật lịch sử và majority vote tuổi.
- `merge_from(other_track)`: Gộp thông tin từ track khác (khi Re-ID).
- `should_emit_event(current_time, interval)`: Kiểm tra throttle sự kiện.
- `get_dwell_time()`: Tính thời gian hiện diện.
- `to_event(timestamp)`: Xuất dict sự kiện JSON.

### reid.py
- `OpenVinoReIDExtractor.__init__(model_path, device)`: Load và compile mô hình Re-ID IR.
- `OpenVinoReIDExtractor._preprocess(person_roi)`: Resize, normalize ảnh cho Re-ID.
- `OpenVinoReIDExtractor.extract(person_roi)`: Trích embedding, L2 normalize.
- `ReIDManager.__init__(reid_extractor)`: Khởi tạo gallery lost_tracks, mapping.
- `get_mapped_id(bytetrack_id)`: Lấy original ID nếu đã map.
- `add_lost_track(track_state, frame_idx)`: Thêm track biến mất vào gallery.
- `match_new_track(person_roi, frame_idx, bytetrack_id)`: So khớp track mới với gallery, trả (TrackState, id) nếu khớp.
- `extract_and_store(track_state, person_roi, frame_idx)`: Extract embedding cho active track.
