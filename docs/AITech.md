# Detection

## Person detection

- **Cách hoạt động** (đa số YOLO family): \
Một backbone trích đặc trưng đa tỉ lệ → head dự đoán (bbox, objectness, class) trên nhiều feature map.
    - **Anchor-based** (nhiều bản YOLO cổ điển): mỗi cell học các “anchor” tỉ lệ/hình dạng khác nhau.
    - **Anchor-free** (YOLOv8/PP-YOLOE/NanoDet…): dự đoán trực tiếp tâm + kích thước → đỡ rườm anchor, cải thiện small object recall và tốc độ.

- **Ưu điểm**
    - Rất nhanh, FPS cao trên edge (Nano/Tiny/n) → phù hợp real-time.
    - Khỏe với toàn thân dù mặt bị khuất.
    - Dễ kết hợp multi-scale → bền hơn khi người nhỏ do camera góc cao.

- **Nhược điểm**
    - Ở top-view (góc trần) người rất nhỏ → độ chính xác giảm nếu input thấp (≤480p).
    - Mất người khi occlusion dày (xếp hàng, quay lưng sát nhau) nếu NMS quá gắt.
    - Bbox toàn thân không đủ tốt để suy ra tuổi/giới nếu không crop mặt/đầu.

- **Khi dùng**
    - Luồng chính để nuôi tracker (BYTETrack/OC-SORT/StrongSORT).
    - Dùng bản n/s (YOLOv8n/s) hoặc Tiny/Nano để đảm bảo FPS; với người rất nhỏ → cân nhắc anchor-free lightweight (PP-YOLOE-S, NanoDet, YOLO-NAS/Tiny).

## Head detection

- **Cách hoạt động**: 
    - Detector đơn lớp “head” (đầu/đỉnh đầu + tóc/mũ) với bbox nhỏ. Không cần landmark. Một số repo dùng kiến trúc YOLO/Anchor-free tinh chỉnh cho small objects (tăng feature map độ phân giải, focal loss).

- **Ưu điểm**
    - **Top view**: khi mặt khuất, đầu vẫn thấy → tăng recall cho pipeline demographics (vẫn crop được vùng đầu/đỉnh để suy ra gender hoặc route sang “unknown” cho age).
    - Bền với **mask/mũ** (ít phụ thuộc chi tiết mặt).

- **Nhược điểm**
    - Không cho landmark → không căn chỉnh mặt, age sẽ kém tin cậy (thường chỉ dùng cho gender hoặc “unknown age”).
    - Dễ dính **false positive** vào poster/biển quảng cáo nếu bối cảnh nhiễu → cần conf thấp + xác nhận bằng tracking.

- **Khi dùng**
    - Bật khi camera trần, góc nhìn dốc, mặt thường che khuất.
    - Dùng như nhánh dự phòng: nếu không thấy face trong 𝑁 khung sau khi track ổn định → thử head-crop để ước lượng gender, còn age có thể gán “unknown/low-confidence”.

## Face detection

- **Cách hoạt động** (RetinaFace/BlazeFace):
    - **RetinaFace**: anchor-based + context modules + dự đoán 5 landmark và face mask score (tùy bản). Landmark giúp căn chỉnh (alignment) trước khi đưa sang age/gender.
    - **BlazeFace**: siêu nhẹ (depthwise separable conv), tối ưu mobile; không phải lúc nào cũng có landmark, nhưng rất nhanh.

- **Ưu điểm**
    - Cho crop mặt chuẩn + landmark (RetinaFace) → age/gender chính xác hơn đáng kể so với head crop.
    - Ổn khi góc camera thuận (ngang/chéo nhẹ), ánh sáng tạm ổn.

- **Nhược điểm**
    - Top-view/occlusion → recall thấp (không thấy mặt).
    - Ánh sáng ngược, khẩu trang/mũ và motion blur làm miss nhiều; dễ rơi FPS nếu cố nâng input size.

- **Khi dùng**
    - Camera ngang/chéo, quầy thu ngân, lối ra vào có frontal/near-frontal face.

## Hướng triển khai

- Nhánh **Person** chạy mọi khung để nuôi **tracker** → có `track_id` ổn định.

- Chỉ khi **track ổn định** (ví dụ xuất hiện ≥10–15 frames hoặc độ tin cậy/IOU mượt), ta mới **kích hoạt nhánh Face/Head** để **crop** (giảm compute + tránh crop nhầm).

- Threshold:
    - `person_thresh` **cao** (giảm false → tracker đỡ trượt).
    - `face_thresh` / `head_thresh` **thấp hơn** (ưu tiên recall để đủ mẫu cho age/gender; sau đó lọc ở bước classifier bằng confidence gating).

# Tracking

## Cơ chế MOT - Multi-Object Tracking online

### 1. Predict (State Prediction / Motion Model)

- **Cách hoạt động**: với mỗi track đang theo dõi, dùng Kalman Filter (Constant-Velocity model) để dự đoán **bbox** khung kế tiếp từ quỹ đạo trước đó. Với camera rung/pan có thể bật Global Motion Compensation (GMC) để bù chuyển động nền.

- **Mục đích**: tạo “short memory” để chịu được **miss detection** ngắn và thu hẹp **search region** cho bước ghép.

### 2. Associate (Data Association)

- **Cách hoạt động**: ghép detections mới với predicted tracks bằng cost matrix. Nền tảng là IoU matching; nếu cần, bổ sung appearance features từ Re-Identification (ReID) để phân biệt người giống nhau.

- **Kỹ thuật chính**:
    - **IoU cost + IoU gating** (lọc cặp quá xa).
    - **Mahalanobis gating** (elliptical gating) để loại cặp “phi lý” theo sai số dự đoán.
    - **Hungarian / Kuhn–Munkres** cho one-to-one assignment.
    - **Cascade matching** (ưu tiên track “già” trước) trong StrongSORT/DeepSORT.

- **Mục đích**: duy trì ID ổn định, giảm ID switch (IDSW), đặc biệt khi đông/che khuất.

### 3. Update / Spawn / Lost (Track Management)

- **Cách hoạt động**:
    - **Update** (Measurement Update): track đã ghép nhận bbox mới → ổn định quỹ đạo.
    - **Spawn** (Track Initiation): detection “đáng tin” tạo Tentative track; sau n_init / min_hits khung liên tiếp mới chuyển Confirmed (tránh “bọt”).
    - **Lost** (Missing State): track không ghép được sẽ vào Lost; nếu quá max_age / track_buffer thì Terminate/Delete.

- **Mục đích**: quản lý vòng đời track để vừa bền (không rơi ID khi miss ngắn) vừa sạch (không giữ ID sai quá lâu).

### 4. Prune (Termination / Cleanup)

- Cách hoạt động: xóa track già/yếu vượt ngưỡng max_age, không đủ n_init, hoặc min_box_area quá nhỏ.

- Mục đích: giữ FPS ổn định, giảm “nhiễu” cho association và đếm chính xác.

## Thuật toán

### BYTETrack (khuyến nghị mặc định)

- **Cách hoạt động**: 
    - **Two-stage association**: tách detection thành **high-conf** (match trước) và **low-conf** (chỉ dùng để refine/update track đang sống; không spawn). Chỉ dựa **IoU + Kalman**, không cần ReID.

- **Ưu**: Rất nhanh, edge-friendly, robust với miss ngắn.

- **Nhược**: Occlusion dài/đi sát nhau dễ IDSW (thiếu appearance).

- **Tham số thường gặp** (Ultralytics style):
track_high_thresh, track_low_thresh, new_track_thresh, match_thresh (IoU), max_age/track_buffer, n_init (min_hits), min_box_area.

### StrongSORT (DeepSORT++ với ReID + GMC)

- **Cách hoạt động**: **Cascade matching** dùng **IoU + ReID embedding** (OSNet/FastReID); có **GMC** để bù camera motion; **EMA feature update** làm mượt embedding theo thời gian.

- **Ưu**: Giảm IDSW rõ rệt khi đông/occlusion; recovery tốt sau che khuất.

- **Nhược**: Tốn compute (trích embedding), cần tuning ngưỡng.

- **Tham số thường gặp**:
max_cosine_distance (ReID), lambda_app (app–IoU fusion weight), max_iou_distance, nn_budget (gallery size), gmc on/off, ema_alpha (feature EMA).

