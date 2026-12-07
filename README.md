# FohlenAlarm-FoalAlarm

Live RTSP foal-detection and alarm GUI for the NVIDIA Jetson Orin Nano using Ultralytics YOLO, local audio alerts, and MQTT notifications.

## Features
- **Real-time RTSP Inference:** Detects `standing`, `lying`, and `foal` classes on live camera streams.
- **Configurable Alarm Logic:** Adjustable confidence threshold, cooldown timer, and detection depth.
- **Local & Smart-Home Alerts:** Local WAV audio playback (with fallback tone and volume control) plus MQTT publishing (`iot/Eselstall/...`) and a test mode that suppresses external MQTT alerts.
- **System Telemetry:** Live CPU, RAM, GPU, and temperature monitoring inside the Tkinter GUI.

## Hardware & Environment
- **Target Hardware:** NVIDIA Jetson Orin Nano (tested with Python 3.12.3, PyTorch 2.15.0+cu132, Ultralytics 8.4.216)
- **Model:** Fine-tuned YOLO11n (`esel_stall_foal_ft2_20261204.pt`, weights not included in repository)

## Setup
1. **Clone the repository:** `git clone https://github.com/theocool123123-cmd/FohlenAlarm-FoalAlarm.git && cd FohlenAlarm-FoalAlarm`
2. **Install dependencies:** `pip install -r requirements.txt` *(On NVIDIA Jetson, install the JetPack-compatible PyTorch/Torchvision wheels first.)*
3. **Configure environment variables:** Copy `start_fohlen_gui.example.sh` to `start_fohlen_gui.sh` (ignored by Git) and set your `RTSP_URL`, `MQTT_HOST`, `MQTT_PORT`, MQTT topics, and local `.pt` model path.
4. **Run the application:** `chmod +x start_fohlen_gui.sh && ./start_fohlen_gui.sh`

## Validation & Performance (`esel_stall_foal_ft2_20261204.pt`)
Evaluated on 75 validation images (141 instances) on NVIDIA Jetson Orin Nano (`imgsz=640`):
- **Overall:** Precision `0.943`, Recall `0.970`, mAP50 `0.961`, mAP50-95 `0.729`
- **Class `standing` (107 instances):** Precision `0.961`, Recall `0.963`, mAP50 `0.977`, mAP50-95 `0.775`
- **Class `lying` (15 instances):** Precision `0.925`, Recall `1.000`, mAP50 `0.958`, mAP50-95 `0.739`
- **Class `foal` (19 instances):** Precision `0.943`, Recall `0.947`, mAP50 `0.949`, mAP50-95 `0.674`
- **Inference Speed:** ~10.2 ms per image (1.2 ms preprocess, 3.2 ms postprocess)

![Normalized Confusion Matrix](assets/confusion_matrix_normalized.png)

## License
Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See `LICENSE` for details.
