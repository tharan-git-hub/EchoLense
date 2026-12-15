---
title: EchoLens
emoji: 👁️
colorFrom: red
colorTo: pink
sdk: gradio
sdk_version: 6.22.0
app_file: src/app/app.py
pinned: false
---

# EchoLens 👁️➡️🔊

**Real-time camera scene captioning with spoken narration.**  
Point a camera at any scene — EchoLens captures live video frames, generates natural-language descriptions in real time, and reads them aloud with smart deduplication and cooldown control.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)
![Gradio](https://img.shields.io/badge/Gradio-6.22%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Table of Contents
- [Features](#features)
- [Architecture & Data Flow](#architecture--data-flow)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Quick Start (Gradio Web App)](#quick-start-gradio-web-app)
- [Desktop Real-Time Mode (OpenCV)](#desktop-real-time-mode-opencv)
- [Custom Model Pipeline (Flickr8k Training & Evaluation)](#custom-model-pipeline-flickr8k-training--evaluation)
- [Configuration](#configuration)
- [Deploying to Hugging Face Spaces](#deploying-to-hugging-face-spaces)
- [Troubleshooting & Known Issues](#troubleshooting--known-issues)
- [License](#license)

---

## Features

- **Dual Runtime Modes**:
  - **Web UI (`src.app.app`)**: Two-page Gradio interface (Landing + Live Transcriber) with browser webcam streaming and autoplay audio output.
  - **Desktop CLI (`main_realtime.py`)**: Standalone OpenCV webcam window with overlaid captions and local/online audio narration.
- **Two Captioning Backends**:
  - **Pretrained BLIP (Default)**: Uses Hugging Face `Salesforce/blip-image-captioning-base` out of the box with zero training required.
  - **Custom CNN–LSTM / Attention Model**: ResNet50 (or InceptionV3) encoder paired with an `LSTMDecoder` or Bahdanau `AttentionDecoder` trained on Flickr8k.
- **Smart Frame Gating**: Processes a frame only when the mean absolute pixel difference exceeds `frame_diff_threshold` (`30.0`) or `frame_capture_interval_seconds` (`1.0s`) has elapsed.
- **Resilient TTS with Cooldown**: Uses `edge-tts` (`en-US-AriaNeural`) for natural neural speech and automatically falls back to offline `pyttsx3` if `edge-tts` is unavailable, while suppressing repeated captions within `tts_cooldown_seconds` (`5.0s`).
- **Clean UI Theme**: Crisp Slate, White & Rich Burgundy (`#7C1D35`) full-width Gradio theme (`echolens_theme`).

---

## Architecture & Data Flow

```mermaid
flowchart LR
    Cam["Webcam Frame\n(Browser or OpenCV)"] --> Gate{"Frame Diff >= 30.0\nor Interval >= 1.0s?"}
    Gate -- No --> Skip["Skip Frame"]
    Gate -- Yes --> Worker["CaptionWorker"]
    Worker -- "use_pretrained_model=True" --> BLIP["BLIP\n(Salesforce/blip-image-captioning-base)"]
    Worker -- "use_pretrained_model=False" --> Custom["CNNEncoder +\nLSTM / AttentionDecoder"]
    BLIP --> Dedup{"New Caption or\nCooldown >= 5.0s?"}
    Custom --> Dedup
    Dedup -- No --> Display["Update Caption Text"]
    Dedup -- Yes --> TTS["EdgeTTSSpeaker\n(fallback: Pyttsx3Speaker)"]
    TTS --> Audio["Spoken Narration + Caption Display"]
```

---

## Project Structure

```text
EchoLense/
├── main_realtime.py                    # Desktop OpenCV real-time captioning + TTS CLI
├── requirements.txt                    # Python dependencies
├── README.md                           # Documentation & Hugging Face Spaces metadata
├── src/
│   ├── config.py                       # Central Config dataclass
│   ├── vocabulary.py                   # Word-level Vocabulary builder & tokenizer
│   ├── dataset.py                      # Flickr8k preprocessing, feature extraction & Dataset
│   ├── train.py                        # Training loop with TensorBoard & checkpointing
│   ├── evaluate.py                     # Corpus BLEU-1..4 evaluation & attention heatmaps
│   ├── infer_image.py                  # Single-image captioning CLI
│   ├── app/                            # Gradio web UI
│   │   ├── app.py                      # Main Blocks app & navigation
│   │   ├── landing.py                  # Landing page ("Try It Out" CTA)
│   │   ├── transcriber.py              # Live webcam stream -> caption -> TTS page
│   │   └── theme.py                    # Shared Slate & Burgundy theme (echolens_theme)
│   ├── model/                          # Custom PyTorch architecture
│   │   ├── encoder.py                  # CNNEncoder (ResNet50 / InceptionV3 + projection)
│   │   ├── decoder.py                  # LSTMDecoder & Bahdanau AttentionDecoder
│   │   └── captioning_model.py         # ImageCaptioningModel wrapper
│   └── realtime/                       # Shared real-time pipeline
│       ├── webcam_capture.py           # OpenCV capture + frame-difference gating
│       ├── caption_worker.py           # Unified BLIP / custom model inference worker
│       ├── pretrained_caption_model.py # Hugging Face BLIP wrapper
│       └── tts_speaker.py              # EdgeTTSSpeaker, Pyttsx3Speaker & factory
└── tests/                              # Manual integration checks
    ├── manual_tts_check.py             # Standalone TTS synthesis check
    └── manual_gradio_audio_check.py    # Minimal Gradio autoplay audio check
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Deep Learning | PyTorch, torchvision |
| Vision-Language Model | Hugging Face `transformers` (`Salesforce/blip-image-captioning-base`), `accelerate` |
| Computer Vision | OpenCV (`opencv-python-headless` / `opencv-python`), Pillow |
| Text-to-Speech | `edge-tts` (online neural voices), `pyttsx3` (offline fallback) |
| Web Interface | Gradio 6 |
| Evaluation & Logging | NLTK (BLEU), scikit-learn, TensorBoard, Matplotlib |

---

## Quick Start (Gradio Web App)

### 1. Clone the repository
```bash
git clone https://github.com/tharan-git-hub/EchoLense.git
cd EchoLense
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Launch the web app
```bash
python -m src.app.app
```
Open **`http://localhost:7860`** in your browser:
1. Click **Try It Out** on the landing page.
2. Click **Enable Audio** to unlock browser autoplay.
3. Grant webcam permission and start streaming.

> **Environment variables (optional):**
> - `GRADIO_SERVER_NAME` (default: `0.0.0.0`)
> - `GRADIO_SERVER_PORT` (default: `7860`)
> - `GRADIO_SHARE=true` to generate a temporary public Gradio URL.

---

## Desktop Real-Time Mode (OpenCV)

`requirements.txt` installs `opencv-python-headless` for server/Spaces compatibility. To use the desktop preview window (`cv2.imshow`), install GUI-enabled OpenCV in your local environment first:

```bash
pip install --force-reinstall opencv-python
```

Then run with pretrained BLIP (default) or a custom trained checkpoint:

```bash
# Pretrained BLIP + TTS
python main_realtime.py --use-pretrained

# Custom trained model checkpoint
python main_realtime.py --no-pretrained --checkpoint checkpoints/best_model.pth
```

### CLI Options
| Flag | Default | Description |
|---|---|---|
| `--use-pretrained` / `--no-pretrained` | `Config.use_pretrained_model` (`True`) | Toggle between Hugging Face BLIP and custom model |
| `--checkpoint` | `None` | Path to `.pth` checkpoint (required with `--no-pretrained`) |
| `--camera-index` | `0` | Webcam device index |
| `--interval` | `1.0` | Minimum seconds between processed frames |
| `--diff-threshold` | `30.0` | Mean absolute pixel difference threshold (`0–255`) |

Press **`q`** in the preview window (or `Ctrl+C`) to exit cleanly.

---

## Custom Model Pipeline (Flickr8k Training & Evaluation)

If you want to train and evaluate the custom CNN–LSTM or Bahdanau Attention model instead of using BLIP:

### 1. Prepare Dataset
Place the Flickr8k dataset under `data/raw/`:
```text
data/raw/
├── captions.txt
└── Images/
    └── *.jpg
```

### 2. Preprocess & Extract Features
```bash
# Standard pooled 2048-d ResNet50 features (for LSTMDecoder)
python -m src.dataset --preprocess --min-freq 5 --train-ratio 0.9 --batch-size 32

# Or extract (2048, 7, 7) spatial feature maps (required when Config.use_attention = True)
python -m src.dataset --preprocess --spatial
```
Outputs are saved to `data/processed/` (`vocab.pkl`, `train_val_split.json`, `image_features.pkl`).

### 3. Train
```bash
python -m src.train --epochs 10 --batch-size 32 --lr 3e-4 --checkpoint-interval 5
```
- Saves `checkpoints/best_model.pth` (lowest validation loss) and periodic `checkpoints/epoch_<N>.pth`.
- Logs scalar losses to `runs/<timestamp>/` (view with `tensorboard --logdir runs`).
- Resume training anytime with `--resume-from checkpoints/epoch_10.pth`.

### 4. Evaluate (BLEU-1..4 & Attention Heatmaps)
```bash
python -m src.evaluate --checkpoint checkpoints/best_model.pth --max-len 20

# If trained with Config.use_attention = True, also export attention overlays to attention_vis/:
python -m src.evaluate --checkpoint checkpoints/best_model.pth --visualize-attention
```

### 5. Single-Image Inference
```bash
python -m src.infer_image --image path/to/image.jpg --checkpoint checkpoints/best_model.pth --show
```

---

## Configuration

All central settings live in [`src/config.py`](src/config.py):

| Parameter | Default | Description |
|---|---|---|
| `embedding_dim` | `512` | Word & projected image embedding size |
| `hidden_dim` | `512` | LSTM hidden state size |
| `attention_dim` | `512` | Bahdanau attention hidden size |
| `use_attention` | `False` | Use `AttentionDecoder` (`True`) or `LSTMDecoder` (`False`) |
| `batch_size` | `32` | Training batch size |
| `learning_rate` | `3e-4` | Adam learning rate |
| `num_epochs` | `10` | Default training epochs |
| `processed_dir` | `"data/processed"` | Preprocessed artifacts directory |
| `frame_diff_threshold` | `30.0` | Mean absolute pixel diff trigger |
| `frame_capture_interval_seconds` | `1.0` | Maximum interval between frame inferences |
| `tts_cooldown_seconds` | `5.0` | Cooldown before repeating an identical caption |
| `tts_voice` | `"en-US-AriaNeural"` | Microsoft `edge-tts` voice ID |
| `use_pretrained_model` | `True` | Use BLIP (`True`) or custom checkpoint (`False`) |

---

## Deploying to Hugging Face Spaces

1. Create a new Space on Hugging Face and choose the **Gradio** SDK.
2. Push this repository (`src/`, `requirements.txt`, `README.md`) to the Space's Git remote.
3. Hugging Face Spaces reads the YAML front-matter at the top of `README.md`, installs `requirements.txt`, downloads `Salesforce/blip-image-captioning-base`, and launches `src/app/app.py` over HTTPS.

---

## Troubleshooting & Known Issues

### Webcam permission blocked locally
Browsers only grant `getUserMedia()` camera access on **secure contexts**:
- ✅ Works: `https://...`, `http://localhost:7860`, `http://127.0.0.1:7860`
- ❌ Blocked: `http://0.0.0.0:7860`, `http://192.168.x.x:7860`
- **WSL2 users**: Open `http://localhost:7860` in a browser running on the **Windows host**, not inside WSL.

### `edge-tts` 403 / WebSocket handshake failures
`edge-tts` communicates with Microsoft's speech WebSocket endpoint, which can intermittently reject requests with `403`. EchoLens automatically catches `edge-tts` errors and falls back to offline `pyttsx3` (for Linux desktop playback via `edge-tts`, ensure an MP3-capable CLI player such as `ffplay` or `mpg123` is installed, or `pyttsx3` will take over).

---

## License

This project is licensed under the **MIT License**.
