# Phân tích yêu cầu

## 1. Mục tiêu & chỉ số đầu ra

- **Theo thời gian & khu vực:** lượt người vào/ra, unique visitor (khử trùng lặp giữa nhiều camera), dwell time (thời gian dừng), age-range × gender phân bố.

- **Bảng/biểu:**
    - Heatmap theo giờ/ngày/tuần.
    - Bar chart phân bố age-range (0–12, 13–17, 18–24, 25–34, 35–44, 45–54, 55–64, 65+) × gender (male/female/unknown).
    - Top khu vực đông nhất, giờ cao điểm.
    - Tỷ lệ “quay lại” (repeat visitors) theo ngày/tuần.

## 2. Kiến trúc tổng quát

```
[RTSP Cameras]
       │ (video)
       ▼
[Edge Inference]
(Person detect + Track + Age/Gender)
       │ (JSON events: enter/leave, track_id, age_range, gender, dwell)
       ▼
[FastAPI Service]
(ingest + dedup + simple rules)
       │ (SQL upsert)
       ▼
[PostgreSQL/TimescaleDB]
(events + aggregates/views)
       │ (REST/Query)
       ▼
[Streamlit/Gradio Dashboard]
(KPI + biểu đồ age×gender theo khu vực/thời gian)
```

- **Edge Inference:** đọc RTSP, chạy detect+track, ước lượng age/gender → gửi events JSON (không gửi video).

- **FastAPI:** nhận batch events, gộp theo khu vực/track, tính dwell đơn giản, lưu DB.

- **Database (Timescale/Postgres):** bảng events, demographics, view agg_area_15m.

- **Dashboard (Streamlit/Gradio):** gọi API/SQL → hiển thị KPI, bar chart age×gender, heatmap giờ/ngày.

## 3. AI Pipeline

```
[Camera frames]
      │
      ▼
[Person/Head Detection]
      │ (bbox người/đầu)
      ▼
[Tracking per camera]
(BYTETrack/StrongSORT → track_id)
      │
      ├─► [Face Crop] ─► [Age/Gender Classifier]
      │                     (ResNet/MobileNet → age_range, gender)
      │
      ▼
[Re-Identification (ReID)]
(OSNet/FastReID → embedding → match cross-camera)
      │
      ▼
[Event Builder]
- Assign global_id
- De-dup trong window (unique visitor)
- Tính dwell_time (first_seen → last_seen)
      │
      ▼
[Output Events JSON]
{track_uid, global_id, area_id, ts, age_range, gender, dwell}
```

- **Detection:** YOLOv8/YOLO-Nano Head để phát hiện người/đầu trong khung hình.

- **Tracking:** gán track_id ổn định trong từng camera.

- **Age/Gender:** crop mặt hoặc upper-body → phân loại theo range + gender.

- **ReID:** so khớp embedding để hợp nhất giữa nhiều camera → global_id.

- **De-dup + Dwell time:** khử trùng lặp, đo thời gian dừng lại.

- **Output:** xuất sự kiện dạng JSON để gửi sang FastAPI → DB.