# Smart Trash Bin AI — BMO Computational Vision

A Raspberry Pi 5 system that reads a student's badge, detects discarded
objects with a 36-prompt BMO YOLO-World checkpoint, asks Groq Vision for the waste name and organic/inorganic
classification, and proves that the object remains inside the selected bin
before scoring. Detailed evidence stays local on the 64 GB card; only accepted
business events use the existing Supabase schema.

```
Pi Camera ─▶ COCO YOLO (person) ─▶ Groq badge pre-scan ─▶ student session
          ├▶ current waste model ─▶ candidate/crop only
          ├▶ auto bin polygons ─▶ perspective rectification (256×128)
          │                      └▶ camera-motion compensation + signed flux
          │                          └▶ RETAINED / REJECTED / UNCERTAIN
          └▶ touchscreen coded light ─▶ opportunistic material descriptor
                                      └▶ Groq classification + Evidence Engine
                                          └▶ SQLite/evidence ─▶ Supabase
```

---

## 1. Hardware

- Raspberry Pi 5 (Pi 4 becomes the badge-camera node in a later phase)
- Raspberry Pi Camera Module v2/v3 (or any libcamera-compatible camera)
- Internet connection (only required for Supabase uploads and PaddleOCR model
  download on first run)
- microSD card with Raspberry Pi OS (64-bit, Bookworm+)

Pi OS prerequisites:

```bash
sudo apt update
sudo apt install -y python3-venv python3-opencv python3-picamera2 \
  python3-torch python3-torchvision python3-scipy python3-matplotlib \
  python3-pandas python3-seaborn python3-pil python3-yaml python3-tqdm \
  python3-psutil python3-cpuinfo python3-httpx python3-dotenv
sudo raspi-config    # enable the camera, then reboot
```

---

## 2. Quick start

```bash
git clone <this-repo> smart_trash_bin
cd smart_trash_bin
./setup.sh                                  # creates .venv + installs deps
cp .env.example .env                        # already present if you cloned
# edit .env and fill the vision key + BMO web settings
# drop a YOLO .pt file at models/best.pt
source .venv/bin/activate
python app.py
```

The verified reward flow additionally requires:

```dotenv
BMO_WEB_API_URL=https://your-bmo-web.example
BMO_ROBOT_SHARED_SECRET=the-same-long-random-secret-as-the-web-server
BMO_ROBOT_API_TIMEOUT_SECONDS=8
CORRECT_SCORE_DELTA=10
WRONG_SCORE_DELTA=0
```

The shared secret must be a long random value and must never be committed.
When these settings are missing the app fails closed: it cannot bind identity
or award points. A final event and its network outbox row share one SQLite
transaction, so rebooting or losing an HTTP response cannot duplicate a reward.

Pi 4 runs the badge reader; the configured cloud vision provider identifies
the held waste item. PaddleOCR remains an optional local fallback
(`INSTALL_LOCAL_OCR=1 ./setup.sh` with Python 3.11).

The rule is defined from the student's perspective:

- Correct bin: `+10` points after a server receipt.
- Wrong, withdrawn or uncertain disposal: `0` points.
- The image-left/image-right mapping is stored in the bin calibration instead
  of being inferred from the screen position at runtime.

For a front-facing camera, student-left is image-right. Set
`STUDENT_LEFT_IS_IMAGE_RIGHT=False` if the camera is mounted behind the student.
The HDMI kiosk is designed for the Pi's 800×480 touchscreen. Bin tracking is
temporarily disabled by default (`BIN_TRACKING_ENABLED=False`) while waste
recognition is optimized; the kiosk detects objects without requiring either
bin to be visible. The local bin
locator finds both mouths automatically; optical flow carries their polygons
between fresh geometric detections. Scoring pauses automatically whenever the
pair is not stably tracked—there is no required touch calibration.
The legacy held-object tracker remains available as a rollout baseline. In
`FLUX_MODE=enforce`, an event is accepted only after signed visual motion enters
a tracked mouth, hand-return flow is subtracted, and a calibrated positive
residual plus downstream motion proves retention. Camera motion is estimated
from background Shi–Tomasi/LK tracks and removed with affine RANSAC. A fake
drop, an object pulled back out, weak tracking, or conflicting high-quality
material evidence does not score.

Each event is written first to `data/events.db`, keyed as
`UTC_time:student_name:class_name`. The object must leave the frame before the
same bin can trigger another event.

---

## 3. Environment variables

| Variable | Default | Notes |
| --- | --- | --- |
| `SUPABASE_URL` | placeholder | Project URL from Supabase settings. Placeholder = console-only mode. |
| `SUPABASE_KEY` | placeholder | Service-role or anon key. |
| `SUPABASE_TABLE` | `waste_events` | Table name created by `supabase/schema.sql`. |
| `SUPABASE_BUCKET` | `waste_images` | Storage bucket for event photos. |
| `DEVICE_ID` | `raspberry-pi-01` | Identifies which Pi logged the event. |
| `CAMERA_WIDTH` / `CAMERA_HEIGHT` / `CAMERA_FPS` | 640 / 480 / 30 | Picamera2 configuration. |
| `BADGE_REGION_X1/Y1/X2/Y2` | 20/20/300/200 | Rectangle (pixels) where the badge sits in the frame. |
| `MODEL_PATH` | `models/bmo-waste-world.pt` | YOLO-World v2 with 36 embedded school-waste prompts. |
| `WASTE_MODEL_PATH` | same | Reusing the same path keeps detection to one inference pass. |
| `GENERAL_DETECTOR_EVERY` | `3` | Run person/general model every N waste-model cycles. |
| `YOLO_CONFIDENCE` / `YOLO_IOU` / `YOLO_IMG_SIZE` | 0.5 / 0.45 / 320 | Inference thresholds; 320 is optimized for Raspberry Pi 4. |
| `OCR_LANG` | `vi` | Primary OCR language. |
| `OCR_USE_ANGLE_CLS` | `True` | Run PaddleOCR's angle classifier. |
| `GROQ_API_KEY` | empty | Required for Groq badge OCR and waste classification. |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq vision model. |
| `EVENT_STABLE_FRAMES` / `EVENT_CLEAR_FRAMES` | 3 / 5 | Event debounce / re-arm delay. |
| `BIN_ZONES_PATH` | `data/bin_zones.json` | Persistent touchscreen bin-mouth calibration. |
| `IDENTITY_SCAN_INTERVAL_SECONDS` | `12` | Minimum delay between badge pre-scan attempts. |
| `STUDENT_LEFT_IS_IMAGE_RIGHT` | `True` | Camera orientation mapping. |
| `BIN_TRACKING_ENABLED` | `False` | Temporary recognition-only mode; no bin locating or scoring gate. |
| `CORRECT_SCORE_DELTA` / `WRONG_SCORE_DELTA` | +1 / -1 | Scoring rule. |
| `LOCAL_DB_PATH` | `data/events.db` | Durable local event database. |
| `FLUX_MODE` | `shadow` | `enforce` is allowed only with a verified checksummed calibration. |
| `VISION_CALIBRATION_PATH` | `data/vision_calibration.json` | Data-derived Flux thresholds and scanner quality gates. |
| `EVIDENCE_ROOT` / `EVIDENCE_MAX_GB` | `data/evidence` / `20` | 8–12 crops, flux trace, graph and manifest; oldest unprotected sessions are pruned. |
| `REFLECTANCE_ENABLED` | `True` | Opportunistic nine-pattern display-light scan. |
| `REFLECTANCE_WHITE_CALIBRATION_PATH` | `data/reflectance_white.json` | One-time A4 white reference. |
| `MAINTENANCE_DEBUG` | `False` | Public kiosk has no detection boxes; hands are hidden in every mode. |
| `SHOW_WINDOW` / `SHOW_FULLSCREEN` | `True` / `True` | Display annotated camera on the Pi's HDMI monitor. Press `f` to toggle fullscreen and `q` to quit. |
| `LOOP_SLEEP_SECONDS` | 0.01 | Display-loop sleep; YOLO runs independently in the background. |
| `UPLOAD_ON_CONSOLE_ONLY` | `False` | Skip Supabase and only print. |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`. |

---

## 4. Supabase setup

1. Create a Supabase project.
2. Open **SQL Editor → New query**, paste the contents of
   [`supabase/schema.sql`](supabase/schema.sql), and run it.
3. In **Storage → New bucket**, create a private bucket called
   `waste_images`.
4. Copy your project URL and **service-role** key into `.env`.
5. Restart `python app.py`.

The SQL is idempotent and also upgrades an existing MVP v1 table. Until it is
run, uploads automatically fall back to the old columns; complete scoring data
still remains in local SQLite.

### HDMI display

`run_display.sh` launches the touch-friendly kiosk interface on the Pi's local display and
uses a process lock to prevent two camera instances. On Raspberry Pi OS with
labwc, place `labwc-autostart` at `~/.config/labwc/autostart` to launch it after
desktop login. Press `f` to toggle fullscreen and `q` to stop the application.
For the one-time optical reference, hold white A4 in the central camera scan
region and press `c`; a valid nine-frame burst writes the checksummed reference.
Until then, reflectance stays shadow-only.

### Flux calibration and playback

Record labelled positive/negative clips first. Run an individual clip without
network or scoring:

```bash
python playback_flux.py clips/drop_true.mp4 --zones data/bin_zones.json \
  --output traces/drop_true.jsonl
```

Build a labelled JSONL summary with at least ten positive and ten negative
sessions, then generate the only file that authorizes enforce mode:

```bash
python calibrate_vision.py traces/labelled_flux.jsonl \
  --output data/vision_calibration.json
```

Start in `FLUX_MODE=shadow`. Change to `enforce` only after playback reaches
false-positive ≤2%, recall ≥90%, and correct-bin ≥98%. A missing, edited, old,
or checksum-invalid file automatically falls back to shadow.

On the Pi 5, test the exact dual-stream camera configuration before changing
the live FPS:

```bash
python benchmark_camera.py --fps 30 60 120 --seconds 8
```

Use the fastest mode that sustains preview ≥20 FPS with
`get_throttled=0x0`. At 60 FPS the nine displayed patterns target roughly
150–250 ms; at 30 FPS the scan gracefully takes about 300 ms.

### Raspberry Pi 4 performance

The display/camera loop is independent from inference, so HDMI remains near
30 FPS while the detector updates asynchronously. The deployed `best.onnx`
backend measured about 106 ms/inference (9.4 AI FPS) over 60 consecutive runs
at 320 px on this Pi, versus about 604 ms/inference (1.66 AI FPS) for the
original PyTorch model. The source `best.pt` is retained for future exports.

---

## 5. YOLO weights

The repo expects a YOLO11n weights file at `models/best.pt`. The default
classes are:

```
0: cardboard   1: glass     2: metal
3: organic     4: paper     5: plastic
```

A pre-trained file matching this layout is bundled in this repo
(`models/best.pt`). To use a different model, replace it and adjust the
mapping in [`waste_label_vi.py`](waste_label_vi.py).

If your model also has a `badge` class, the badge reader will use those
detections. Otherwise it falls back to the fixed `BADGE_REGION_*` rectangle.

---

## 6. Project layout

```
smart_trash_bin/
├── app.py                      # main loop / orchestrator
├── camera.py                   # Picamera2 wrapper -> get_frame()
├── detector.py                 # YOLO wrapper -> detect(frame)
├── badge_reader.py             # optional local PaddleOCR fallback
├── bin_zones.py                # automatically tracked normalized bin mouths
├── flux_gate.py                # compensated signed flux + retention state machine
├── reflectance_scanner.py      # 9-pattern active material measurement
├── evidence_engine.py          # ACCEPTED / REJECTED / UNCERTAIN fusion
├── evidence_archive.py         # bounded local crops/traces/manifest storage
├── vision_calibration.py       # versioned thresholds + SHA-256 checksum
├── playback_flux.py            # offline reproducible clip runner
├── calibrate_vision.py         # derive enforce thresholds from labelled data
├── kiosk_ui.py                 # 800x480 touchscreen interface
├── supabase_service.py         # upload_event(...)
├── config.py                   # dataclass config from .env
├── utils.py                    # logging, dataclasses, format helpers, image utils
├── waste_label_vi.py           # YOLO class -> Vietnamese phrase
├── requirements.txt
├── setup.sh
├── .env.example
├── .gitignore
├── README.md
├── supabase/
│   └── schema.sql              # table + indexes + (commented) bucket policy
├── models/
│   ├── .gitkeep
│   └── best.pt                 # the bundled YOLO weights
└── logs/                       # created at runtime
```

---

## 7. Module data flow

```
Picamera2 (RGB numpy) ──► Camera.get_frame() ──► BGR numpy
                                                    │
                                                    ▼
                                           WasteDetector.detect()
                                                    │
                       ┌────────────────────────────┴─────────────────────────────┐
                       ▼                                                          ▼
              list[Detection] (no badge class)                          list[Detection] (with badge)
                       │                                                          │
                       ▼                                                          │
              BadgeReader.read() ── fixed region crop ──► PaddleOCR ──► parse ─► BadgeInfo
                       │
                       ▼
              pick_best_waste() ──► WastePick (highest confidence, non-badge)
                       │
                       ▼
              format_event_block() + format_event_sentence() ──► console
                       │
                       ▼
              SupabaseService.upload_event() ──► waste_events row + waste_images/* JPEG
```

---

## 8. Smoke test without a camera

```bash
source .venv/bin/activate
python -c "
import cv2
from camera import Camera
from detector import WasteDetector

cam = Camera(); cam.open()
det = WasteDetector()
frame = cam.get_frame()
print('frame shape:', frame.shape, 'detections:', len(det.detect(frame)))
"
```

If `picamera2` isn't installed, `Camera` falls back to a synthetic source
that produces a coloured pattern — useful for verifying the rest of the
pipeline on a dev box.

---

## 9. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Camera init failed` on Pi | Enable the camera with `sudo raspi-config` and reboot. Make sure no other process is using `/dev/video0`. |
| `YOLO model weights not found` | Drop a `best.pt` into `models/` (or set `MODEL_PATH`). |
| Garbled Vietnamese OCR | Lower `OCR_LANG` to `vi`, raise `OCR_USE_ANGLE_CLS=True`, and crop tighter via `BADGE_REGION_*`. |
| `paddleocr` install fails on Pi | `setup.sh` tries the pinned wheel first. If it fails, the script logs the error — install whatever version `pip install paddleocr` resolves to and re-run. |
| Low FPS | Increase `LOOP_SLEEP_SECONDS`, drop `YOLO_IMG_SIZE` to 320, or use `yolo11n` (we already do). |
| Supabase 401/403 | Regenerate the service-role key and re-paste into `.env`. The placeholder values trigger console-only mode on purpose. |
| Detections always empty | Lower `YOLO_CONFIDENCE` to 0.25 first, then point the camera at a brighter scene. |

---

## 10. v2 hooks (out of scope here, but easy extensions)

- **Bin classification**: in `app.py`, after picking the waste, look up
  `waste_class → bin_name` and trigger a GPIO relay.
- **Scoring / leaderboard**: add a `points` column in `waste_events`, update
  on insert via a Postgres trigger in `supabase/schema.sql`.
- **Multi-frame tracking**: in `detector.py`, accumulate detections across
  frames and only emit when N of the last M agree on a class.
- **Web dashboard**: enable RLS in `supabase/schema.sql`, build a small
  React app on top of the `recent_events` view.

---

## 11. License

Source code: MIT.
Bundled model weights: MIT (from `Tikusu/yolo11n-recycle-waste-detection`).
PaddleOCR models: Apache 2.0.
