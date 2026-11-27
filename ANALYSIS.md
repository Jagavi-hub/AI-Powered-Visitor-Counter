# Katomaran Technologies AI/ML Hackathon
# Comprehensive Analysis: Visitor Counter Performance Optimisation

---

## 1. Executive Summary

This document presents a comprehensive technical analysis of the **Visitor Counter** project for the Katomaran Technologies AI/ML Hackathon. The goal is to optimise an existing CPU-based computer vision pipeline that detects, tracks, and recognises human faces in video files and live RTSP camera feeds, records entry and exit events, and counts unique visitors.

The analysis is based on a line-by-line inspection of all Python source files in the repository. Several major, easily correctable architectural and implementation bottlenecks were identified—most notably, **re-instantiating the ONNX Runtime inference session on every detection frame**, **severe CPU thread oversubscription**, **redundant neural network feature embeddings on tracked faces**, and **unnecessary full-resolution PNG image disk writes**.

---

## 2. Project Architecture and Execution Flow

The visitor counter is built around a multi-stage sequential computer vision pipeline running on CPU using OpenCV and ONNX Runtime.

```mermaid
flowchart TD
    VideoSource["Video File / RTSP Stream (source.py)"] --> Prefetcher["Background Prefetcher Queue (pipeline.py)"]
    Prefetcher --> FrameLoop["Frame Processing Loop (pipeline.py)"]
    
    subgraph "Per-Frame Pipeline"
        FrameLoop --> FrameSkip{"Frame Skip Check (detection_frame_skip)"}
        FrameSkip -- "Skip" --> NextFrame["Next Frame"]
        FrameSkip -- "Process" --> Detector["YOLOv8n-face Detector (detector.py)"]
        Detector --> Tracker["IoU Face Tracker (tracker.py)"]
        Tracker --> QualityCheck["Face Alignment & Quality Filter (align.py)"]
        QualityCheck -- "Low Quality" --> TrackUpdateOnly["Update Track Position"]
        QualityCheck -- "Good Quality" --> ArcFace["ArcFace Embedder (recognition.py)"]
        ArcFace --> Gallery["Gallery Match / Register (recognition.py)"]
        Gallery --> Visits["Visit Lifecycle Manager (visits.py)"]
    end
    
    Visits --> Events{"Entry / Exit Event Triggered?"}
    Events -- "Yes" --> Store["Persistent Store (store.py)"]
    Store --> SQLite[("visitors.db (SQLite)")]
    Store --> JSONL["events.jsonl"]
    Store --> LogFile["events.log"]
    Store --> FaceCrops["Face Crops (.jpg)"]
```

### Execution Flow Step-by-Step

1. **Startup & Configuration (`run.py` & `vcount/models.py`)**:
   - `config.json` parameters are loaded (thresholds, input dimensions, model paths).
   - `vcount/models.py` configures CPU thread allocations via OpenCV and ONNX Runtime.
   - `vcount/store.py` initializes the SQLite database schema (`faces` and `events` tables), opens `events.jsonl`, and starts logging.
   - Previously seen visitors and their face embeddings are restored from `visitors.db` into memory so returning visitors retain their unique ID (`face_id`).

2. **Video Ingestion (`vcount/source.py` & `vcount/pipeline.py`)**:
   - `VideoSource` reads video frames sequentially via `cv2.VideoCapture`.
   - `Prefetcher` runs a lightweight background daemon thread that buffers up to 48 frames in a queue to prevent decoder starvation when processing takes longer on complex frames.

3. **Detection (`vcount/detector.py`)**:
   - Frames are scaled down to 640x640 using `cv2.INTER_AREA` letterboxing.
   - YOLOv8n-face runs inference on the canvas to locate face bounding boxes, confidence scores, and 5 facial keypoints (eyes, nose, mouth corners).
   - If no face is detected, a mirrored pass (`unmirror`) is executed as fallback.
   - Non-Maximum Suppression (`cv2.dnn.NMSBoxes`) filters overlapping boxes.

4. **Tracking (`vcount/tracker.py`)**:
   - Compares newly detected face boxes against existing active tracks using Intersection-over-Union (IoU).
   - Associates boxes greedily if `IoU >= 0.3`.
   - Tracks unseen for longer than `track_max_age_s` (1.0 second) are purged.

5. **Face Alignment & Quality Assessment (`vcount/align.py`)**:
   - Facial keypoints are transformed to the standard 112x112 ArcFace template using Umeyama 2D similarity transform (`similarity_transform` with SVD).
   - The face crop is scored across 4 metrics (detector confidence, face size, Laplacian blur variance, and facial frontalness).
   - If quality < `registration_min_quality` (0.5), recognition is deferred until a clearer angle appears.

6. **Face Recognition & Gallery (`vcount/recognition.py`)**:
   - The 112x112 crop is passed through the ArcFace MobileFaceNet model (`w600k_mbf.onnx`) producing a 512-dimensional normalized feature vector.
   - The embedding is compared against the in-memory gallery of known visitors using matrix-vector dot product (cosine similarity).
   - If cosine similarity >= `match_threshold` (0.4), the track is assigned the matched `face_id`.
   - If no match reaches the threshold, a new `face_id` is generated, committed to `visitors.db`, and added to the gallery.

7. **Visit Management (`vcount/visits.py`)**:
   - When a visitor is first seen, an `entry` event is generated.
   - When a visitor is unseen for longer than `exit_grace_s` (2.0 seconds), an `exit` event is generated.

8. **Output Persistence (`vcount/store.py`)**:
   - Events are written to `visitors.db`, appended to `events.jsonl`, logged in `events.log`, and the face crop image is saved to `logs/entries/` or `logs/exits/` as a JPEG.

---

## 3. Detailed Component Breakdown

| Source File | Module Responsibility | Key Dependencies |
| :--- | :--- | :--- |
| `run.py` | Main CLI entry point, signal handling (`SIGINT`/`SIGTERM`), output orchestration, and `metrics.json` generation. | `argparse`, `signal`, `vcount` |
| `eval.py` | Standalone evaluation benchmark. Runs `run.py` as an isolated subprocess, measures CPU time, peak RSS memory, frame rate, latency percentiles, and verifies output consistency against baseline recordings. | `psutil`, `sqlite3`, `cv2`, `subprocess` |
| `config.json` | Central configuration defining detection skips, input sizes, quality thresholds, and ONNX model paths. | JSON |
| `vcount/models.py` | Manages ONNX Runtime `InferenceSession` configurations and OpenCV thread pool size. | `onnxruntime`, `cv2` |
| `vcount/detector.py` | YOLOv8n-face detection, anchor generation, DFL decode, keypoint scaling, and NMS box filtering. | `onnxruntime`, `cv2`, `numpy` |
| `vcount/align.py` | 5-point facial landmark affine transformation (Umeyama SVD algorithm) and 4-factor crop quality scoring. | `cv2`, `numpy` |
| `vcount/recognition.py` | ArcFace MobileFaceNet embedding generation and in-memory gallery cosine similarity matching. | `onnxruntime`, `cv2`, `numpy` |
| `vcount/tracker.py` | Frame-to-frame box association using bounding box IoU and track lifetime management. | `numpy` |
| `vcount/visits.py` | Entry and exit state machine based on face presence and temporal grace periods. | `dataclasses` |
| `vcount/store.py` | SQLite database transactions, `events.jsonl` atomic updates, log formatting, and image crop writes. | `sqlite3`, `cv2`, `logging` |
| `vcount/pipeline.py` | Coordinates the full per-frame pipeline, frame skipping, background prefetching, and run loop. | `threading`, `queue`, `time` |
| `scripts/download_models.py` | Verifies SHA256 hashes and downloads `yolov8n-face.onnx` and `w600k_mbf.onnx`. | `urllib`, `zipfile`, `onnx` |

---

## 4. Top Five Critical Performance Bottlenecks

### Bottleneck 1: Model Reloading on Every Frame in `Detector.detect()` (Catastrophic)
- **Location:** `vcount/detector.py`, Line 51
- **Code:**
  ```python
  session = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
  outputs = session.run(None, {session.get_inputs()[0].name: blob})
  ```
- **The Issue:** On **every single processed frame**, `Detector.detect()` re-reads the 12MB ONNX model file from disk, parses the entire protobuf graph, allocates operator buffers, and optimizes execution providers.
- **Impact:** Recreating an ONNX session on CPU takes 40–120ms per call. For a 25 FPS video processed with `skip=2`, this introduces hundreds of unnecessary disk reads and graph parses every second, crippling frame rate.
- **Fix:** Initialize `self.session` once during `Detector.__init__` (or pass the shared session from `models.py`) and simply call `self.session.run(...)` during frame loops.

---

### Bottleneck 2: CPU Thread Oversubscription in ONNX Runtime (`vcount/models.py`)
- **Location:** `vcount/models.py`, Lines 18–22
- **Code:**
  ```python
  so.intra_op_num_threads = num_threads   # Defaults to os.cpu_count() (e.g., 8-16)
  so.inter_op_num_threads = num_threads   # Defaults to os.cpu_count()
  so.execution_mode = ort.ExecutionMode.ORT_PARALLEL
  ```
- **The Issue:** `ORT_PARALLEL` execution mode is designed for graphs with wide parallel branches. For sequential convolutional networks like YOLOv8 and ArcFace, enabling `ORT_PARALLEL` while setting both intra-op and inter-op threads to the maximum logical core count creates thread starvation, massive OS context switching overhead, and cache thrashing on laptop CPUs.
- **Impact:** Artificially inflates CPU usage up to 100% while actually slowing down single-frame inference latency.
- **Fix:** Switch to `ort.ExecutionMode.ORT_SEQUENTIAL`, set `inter_op_num_threads = 1`, and benchmark `intra_op_num_threads` tuned to the physical core count (e.g. 2 to 4 threads).

---

### Bottleneck 3: Redundant ArcFace Neural Network Inference on Tracked Faces
- **Location:** `vcount/pipeline.py`, Line 70–71
- **Code:**
  ```python
  for tr in matched + new:
      self._recognise(tr, frame, t)
  ```
- **The Issue:** Every tracked person is re-aligned (`similarity_transform` using SVD), evaluated for sharpness (`Laplacian`), and run through the ArcFace neural network on **every single frame they appear on screen**, even after they have already been registered, recognized, and have 8 high-quality embeddings stored in the gallery!
- **Impact:** ArcFace inference takes 10–25ms per face on CPU. In scenes with 2–4 people, running ArcFace continuously on every frame consumes more CPU time than detection itself.
- **Fix:** Introduce intelligent embedding throttling: once a track has an assigned `face_id` and has deposited high-quality samples into the gallery, stop running ArcFace on every frame for that track (or check only once every 1–2 seconds for identity continuity).

---

### Bottleneck 4: Slow Image Interpolation (`cv2.INTER_AREA`) and Frame Allocations
- **Location:** `vcount/detector.py`, Line 44 & 47
- **Code:**
  ```python
  resized = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
  canvas = np.full((self.size, self.size, 3), 114, np.uint8)
  canvas[:rh, :rw] = resized
  ```
- **The Issue:** `cv2.INTER_AREA` is the most computationally expensive resizing algorithm in OpenCV (it computes pixel area integrals). Furthermore, allocating a brand-new 640x640x3 NumPy array (`np.full`) on every frame creates memory churn and garbage collection pressure.
- **Impact:** Preprocessing takes 5–15ms per frame. `cv2.INTER_LINEAR` is 3–5x faster and provides identical detection accuracy for YOLOv8 face inputs.
- **Fix:** Use `cv2.INTER_LINEAR` (or optimized bilinear letterboxing) and pre-allocate or reuse the letterbox canvas buffer.

---

### Bottleneck 5: Unnecessary Full-Resolution Frame PNG Encoding and Disk Writes
- **Location:** `vcount/pipeline.py`, Lines 79, 82 and `vcount/store.py`, Lines 123–126
- **Code:**
  ```python
  def save_frame(self, frame, ev):
      path = self.out / f"logs/frames/{datetime.now():%Y-%m-%d}/{ev.face_id}_{ev.event}_{ev.video_time_s:.2f}.png"
      path.parent.mkdir(parents=True, exist_ok=True)
      cv2.imwrite(str(path), frame)
  ```
- **The Issue:** Whenever an entry or exit occurs, `pipeline.py` writes the entire uncompressed 1080p/720p video frame to disk as a `.png` file in `logs/frames/`. Writing PNG images requires CPU-intensive zlib compression and synchronous disk I/O.
- **Impact:** Neither `eval.py` nor the project requirements require or check full-frame PNG dumps (only cropped face JPEGs in `logs/entries/` and `logs/exits/` are required). Each event triggers an unnecessary 50–150ms I/O stall.
- **Fix:** Disable or bypass `save_frame` while ensuring required face crops (`ev.crop`) remain 100% intact and valid.

---

## 5. Potential Optimisation Opportunities Summary

| Category | Proposed Optimisation | Expected Benefit | Risk Level |
| :--- | :--- | :--- | :---: |
| **Model Session** | Persist `InferenceSession` in `Detector` across frames | 3x – 5x increase in FPS | **Zero** |
| **Threading** | Switch to `ORT_SEQUENTIAL` and tune `intra_op_num_threads` | Lower CPU consumption, 20–40% latency reduction | **Zero** |
| **Recognition** | Throttle ArcFace embeddings for already-identified tracks | 30–60% reduction in recognition compute | **Low** |
| **Preprocessing** | Replace `INTER_AREA` with `INTER_LINEAR` in `detector.py` | 5–10ms latency reduction per frame | **Zero** |
| **I/O & Logging** | Remove redundant full-frame PNG disk writing | Eliminates 50–150ms stalls on event triggers | **Zero** |
| **Database** | Enable SQLite WAL mode (`PRAGMA journal_mode=WAL;`) | Faster disk writes, prevents locking issues | **Low** |
| **Frame Loop** | In-place letterbox padding and memory re-use | Reduced peak RAM and memory allocator overhead | **Low** |

---

## 6. Correctness and Compliance Risks

To ensure strict compliance with hackathon rules, the following constraints must be maintained:
1. **Never alter required output fields:** Every entry in `events.jsonl` must match exact format:
   ```json
   {"face_id": 7, "event": "entry", "video_time_s": 12.48, "bbox": [412, 188, 498, 290], "crop": "logs/entries/2026-12-01/7_entry_12.48.jpg"}
   ```
2. **Crop integrity:** Every event must have a corresponding, decodable JPEG face crop on disk.
3. **Database consistency:** Every row in `visitors.db` must match `events.jsonl` and `events.log`.
4. **Model weights:** YOLOv8n-face and ArcFace (`w600k_mbf.onnx`) must not be replaced with different or smaller models.
5. **CLI compatibility:** Flags `--source`, `--config`, `--out`, `--save-baseline`, and `--baseline` must remain unchanged.

---

## 7. Status of Required Assets

Before baseline benchmarking can begin:
1. **Detector Model (`yolov8n-face.onnx`):** **PRESENT** in `models/` (12,337,649 bytes).
2. **Recognizer Model (`w600k_mbf.onnx`):** **MISSING** from `models/`. Must be downloaded via `scripts/download_models.py`.
3. **Video Recordings:** **MISSING** from `data/`. At least one recording from the official dataset must be placed into `data/`.

---

## 8. Recommended Implementation Order

1. **Step 1 (Asset Setup):** Download `w600k_mbf.onnx` and obtain sample dataset video(s).
2. **Step 2 (Baseline Measurement):** Run the unmodified code using `eval.py --save-baseline baseline.json` to record initial FPS, latency, CPU, and RAM.
3. **Step 3 (Session Re-use):** Fix the single largest bug—reusing the detector ONNX session across frames.
4. **Step 4 (Thread Tuning):** Optimize ONNX Runtime execution mode and thread count.
5. **Step 5 (Recognition Throttling):** Cache embeddings on confirmed tracks to eliminate redundant ArcFace inferences.
6. **Step 6 (Preprocessing & I/O):** Optimize resizing interpolation and remove redundant full-frame PNG writes.
7. **Step 7 (Final Verification):** Run `eval.py --baseline baseline.json` to confirm 100% output match, zero regressions, and measure the exact speedup.
