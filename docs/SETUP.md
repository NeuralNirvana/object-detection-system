# Setup

## Requirements

- Python 3.11 or 3.12. Python 3.13 does not work, because the last PyTorch for Intel Macs does not support it.
- About 450 MB of disk space for detection, or 1 GB with training on a Mac. On Linux, PyTorch adds several GB of unused GPU libraries.
- macOS 13 or newer on an Intel Mac. No graphics card is needed.

## Install

Run these from the project folder.

```bash
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # exact versions
pip install --no-deps -e .           # adds the `objdet` command
objdet --version
```

If `python3.11` is not found and you have [uv](https://docs.astral.sh/uv/), replace the first line with `uv venv --python 3.11 --seed .venv`.

| File | Use it for |
|---|---|
| `requirements.txt` | Detection and evaluation |
| `requirements-dev.txt` | The above, plus the test tools |
| `requirements-train.txt` | Everything, including PyTorch for fine-tuning |

## Pretrained models

A model is downloaded the first time you use it, from the official YOLOX release on GitHub, into `weights/`. Its SHA-256 hash is checked on every run, and a file that does not match is refused.

```bash
objdet download yolox-tiny
```

To work offline, download the file by hand from the [YOLOX 0.1.1rc0 release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) into `weights/`. Set `OBJDET_WEIGHTS_DIR` to share one weights folder between projects.

## Webcam on macOS

macOS asks for camera permission for the terminal app, not for Python. If the camera does not open, go to **System Settings > Privacy & Security > Camera**, allow your terminal, and restart it.

## Problems

| Message | What to do |
|---|---|
| `No matching distribution found for torch==2.2.2` | You are on Python 3.13 or newer. Use 3.11 or 3.12 |
| `exists but does not match the official file` | The download was cut off. Delete the file in `weights/` and run again |
| `no display is available` | You are on a server or over SSH. Add `--no-window` |
| `ImportError: libGL.so.1` on Linux | `sudo apt install libgl1` |
