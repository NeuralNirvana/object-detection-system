# Architecture

## Flow

```
image, video or camera
        |
   media.py          read and validate, apply the photo's rotation
        |
   preprocess.py     resize without distortion, pad to a square
        |
   detector.py       ONNX Runtime, CPU only
        |
   postprocess.py    decode the grid, drop weak boxes, merge duplicates
        |
   Detection list    boxes in pixels of the original image
        |
        +-- annotate.py    boxes, labels and scores on the picture
        +-- results.py     JSON and CSV
        +-- evaluation.py  COCO metrics
```

`pipeline.py` connects these steps for each kind of input, and `cli.py` is a thin layer above it.

Video and webcam add `tracking.py` between detection and drawing. It matches boxes by position only, since the label is the unreliable part, and averages the scores of every class over time. `live.py` runs the webcam in three threads that share only the newest frame.

Training is a separate path that ends in the same place:

```
COCO-format data -> training/dataset.py -> training/trainer.py -> training/export.py -> model.onnx -> detector.py
```

## Modules

| Module | Job |
|---|---|
| `config.py` | Typed settings from defaults, YAML and the command line. Unknown keys are errors |
| `models.py` | Pretrained model list, download and hash check |
| `types.py`, `labels.py`, `errors.py` | The detection type, COCO class names, and errors with safe messages |
| `training/network.py` | Builds the network, loads and saves weights |
| `_yolox/` | The YOLOX model definition (Apache-2.0), cut down to what training needs |

## Decisions

**ONNX Runtime for detection, PyTorch only for training.** Detection needs a much smaller install, and the format of the model file does not depend on PyTorch.

**YOLOX instead of a newer detector.** It is accurate for its size, and its code and weights are published under Apache-2.0. The popular Ultralytics YOLO packages are AGPL-3.0, which can require you to publish the source of a product built on them unless you buy a licence.

**Old versions, on purpose.** PyTorch 2.2.2 and ONNX Runtime 1.23.2 are the last releases with prebuilt packages for Intel Macs. On other machines the upper limits in `pyproject.toml` could be raised, after running the tests.

**PyTorch files are checked before they are opened.** A PyTorch checkpoint can run code when it is loaded, and the safe-loading option in 2.2.2 has a known hole (CVE-2025-32434). Only official files with a known hash are opened this way. The project saves its own weights as safetensors, which cannot contain code.

**Validation runs on the exported file.** During training, each score comes from the ONNX model through the same code that `objdet evaluate` uses. An export error therefore shows up as a bad score instead of a surprise later.

**The model file names its own classes.** Export stores the class names inside the ONNX file, so a custom model cannot be paired with the wrong labels.

## Three details that are easy to get wrong

1. YOLOX expects blue-green-red pixel order and values from 0 to 255. Other input gives no error, only worse results.
2. Padding goes on the bottom and right, not evenly around the image. Boxes map back by dividing by one number.
3. Duplicates are merged within a class only. A cup on a table must not remove the table.

## Privacy

Results contain file names relative to the input folder, never full paths. Log and error messages use file names only. A camera run does not record video unless you ask for it.
