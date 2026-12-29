# Object Detection System

[![CI](https://github.com/NeuralNirvana/object-detection-system/actions/workflows/ci.yml/badge.svg)](https://github.com/NeuralNirvana/object-detection-system/actions/workflows/ci.yml)

Finds and labels objects in images, video and live camera feeds on an ordinary CPU, and can be fine-tuned on your own classes. It covers the whole path: detection, evaluation with standard COCO metrics, and training.

![A coffee cup, two spoon boxes and a table, detected with scores](examples/output/coffee.jpg)

*Real output from `yolox-s`. It finds one spoon twice, a typical mistake for a detector of this size.*

**Measured result:** a 0.9-million-parameter model, fine-tuned here on 205 blood-cell photos, reaches **AP50 0.911 and AP 0.620** on 72 test images it never saw. Training took 14 minutes on two CPU cores. [How it was measured](docs/TRAINING.md)

![Red cells, a white cell and a platelet, detected with scores](examples/output/blood-cells.jpg)

*The fine-tuned model on one of those test images.*

## Features

- Images, folders of images, video files and webcams
- Annotated pictures and MP4 video, plus JSON and CSV results
- Three pretrained models covering 80 everyday classes
- Fine-tuning on any COCO-format dataset, with export to ONNX
- Settings by YAML file or command line, checked before anything runs
- Model downloads verified by SHA-256

## Quick start

You need Python 3.11 or 3.12. On an Intel Mac you need macOS 13 or newer.

```bash
git clone https://github.com/NeuralNirvana/object-detection-system.git
cd object-detection-system

python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install --no-deps -e .

objdet image examples/images/coffee.jpg
```

The first run downloads a 20 MB model. Then it prints something like:

```
1 image(s), 3 detection(s), 60 ms per image analysed. Results are in outputs/images
```

Open `outputs/images/annotated/coffee.jpg` to see the result. More help is in [docs/SETUP.md](docs/SETUP.md).

## Usage

```bash
objdet image photos/ --out results                    # a whole folder
objdet image photo.jpg --model yolox-s --score 0.3    # more accurate, more permissive
objdet image photo.jpg --classes cat dog              # only these classes
objdet video clip.mp4 --every 3                       # analyse every third frame
objdet webcam                                         # live preview; press q to stop
objdet webcam --save-video --no-window --max-frames 300
objdet image photo.jpg --config configs/detect.yaml
```

`detections.json` holds one entry per image or analysed frame. `detections.csv` holds one row per object:

```
source,frame,label,class_id,score,x1,y1,x2,y2
coffee.jpg,,cup,41,0.7906,160.0,6.7,426.3,274.8
```

Boxes are in pixels of the original image, measured from the top left.

| Exit code | Meaning |
|---|---|
| 0 | Success |
| 1 | Some files in a folder could not be read; the rest were processed |
| 2 | Wrong input or settings |
| 3 | The camera could not be opened |

## Models

| Name | Input | COCO AP (published) | Time per image (measured) | File |
|---|---|---|---|---|
| `yolox-nano` | 416 | 0.258 | 17 ms | 4 MB |
| `yolox-tiny` (default) | 416 | 0.328 | 59 ms | 20 MB |
| `yolox-s` | 640 | 0.405 | 213 ms | 36 MB |

The accuracy column comes from the [YOLOX authors](https://github.com/Megvii-BaseDetection/YOLOX); I have not re-measured it. Times are medians on a two-core cloud CPU (Intel Xeon, 2.3 GHz). Your computer will differ.

## Train on your own classes

```bash
pip install -r requirements-train.txt
python scripts/prepare_bccd.py
objdet train --config configs/train_bccd.yaml
```

[docs/TRAINING.md](docs/TRAINING.md) explains the result and how to use your own images.

## Tests

```bash
pip install -r requirements-train.txt    # or requirements-dev.txt to skip the training tests
pytest
```

The tests cover the box arithmetic, bad input, tampered downloads, video, privacy of the output, the metrics, and a complete training run on generated shapes. Detection was also compared with the YOLOX authors' own code on nine model and image pairs, and every box matched.

## Limitations

- The pretrained models know 80 classes. Anything else needs fine-tuning.
- Small, crowded or partly hidden objects are often missed.
- There is no tracking: an object in two video frames is counted twice.
- Video output has no sound.
- PyTorch 2.2.2 and ONNX Runtime 1.23.2 are old versions, kept because they are the last with packages for Intel Macs. They no longer receive fixes, so do not put this behind a public upload form as it is.
- Tested on Linux. The packages are available for Intel Macs, but a run on macOS and a physical webcam are still to be confirmed.

## Licences

| Part | Licence |
|---|---|
| This project's own code | Not chosen yet, so all rights are reserved |
| YOLOX model code in `src/objdet/_yolox/` | Apache-2.0 |
| Sample photos | CC0 |
| Blood-cell example picture | MIT, from BCCD |
| YOLOX weights (downloaded) | Published with the Apache-2.0 YOLOX project |
| BCCD dataset (downloaded) | MIT |

Apache-2.0 allows commercial use. Two points to check before a commercial release: the weights were trained on COCO, whose photos come from Flickr under their owners' terms, and the OpenCV package bundles FFmpeg and Qt under the LGPL. Details are in [NOTICE](NOTICE).

## Author

Harjas Singh Khanuja, B.Tech Computer Science student at UPES, Dehradun. Built with AI assistance (Claude).

## More

[Architecture](docs/ARCHITECTURE.md) · [Setup](docs/SETUP.md) · [Training](docs/TRAINING.md)
