# Real-time Object Detection (Webcam)

Webcam object detection demo using **Facebook DETR** (ResNet-50) via Hugging Face Transformers, OpenCV, and PyTorch.

Draws bounding boxes and class labels on each live frame. Press `q` to quit.

> Repo name spelling: `Object_Dection` (historical). Functionally this is **object detection**.

---

## Highlights

| Area | Details |
|------|---------|
| **Model** | `facebook/detr-resnet-50` (DETR) |
| **Input** | Default webcam (`cv2.VideoCapture(0)`) |
| **Output** | Live OpenCV window with boxes + labels |
| **Device** | Auto CUDA if available, otherwise CPU |

---

## Demo flow

```
Webcam frame
    → OpenCV (BGR → RGB) → PIL Image
    → DETR processor + model
    → Post-process (threshold 0.7)
    → Draw boxes / labels → display
```

---

## Requirements

- Python 3.9+
- Webcam
- GPU optional (CUDA speeds up inference a lot)

---

## Setup

```bash
git clone https://github.com/JerryHung1103/Object_Dection.git
cd Object_Dection

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

If your PyTorch / CUDA build differs from the pinned wheels in `requirements.txt`, install a matching build from [pytorch.org](https://pytorch.org/get-started/locally/) first, then install the rest:

```bash
pip install transformers opencv-python pillow
```

---

## Run

```bash
python objectdetection.py
```

- Focus the video window and press **`q`** to exit.
- Confidence threshold is `0.7` (edit in `objectdetection.py` if needed).

Check your device:

```bash
python test.py
```

---

## Project layout

```
Object_Dection/
├── objectdetection.py   # Main webcam loop
├── test.py              # Device / CUDA smoke check
└── requirements.txt
```

---

## Possible next steps

- Switch to a lighter model (e.g. YOLO) for higher FPS on CPU
- Add CLI flags for camera index, threshold, and device
- Save annotated frames or stream to a web UI

---

## License

Personal learning project built on open Hugging Face / Facebook DETR weights.
