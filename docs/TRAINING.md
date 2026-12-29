# Training and evaluation

Fine-tuning needs `pip install -r requirements-train.txt`.

## Reproduce the blood-cell result

```bash
python scripts/prepare_bccd.py                 # downloads 364 images, converts them to COCO format
objdet train --config configs/train_bccd.yaml  # about 14 minutes on 2 CPU cores
objdet evaluate --model runs/bccd/model.onnx \
    --images data/bccd/test --annotations data/bccd/test.json
```

The model was chosen by its score on the 87 validation images (best of 30 epochs: epoch 26). The 72 test images were scored once, afterwards.

| Metric | Validation | Test |
|---|---|---|
| AP (average over overlap 0.50 to 0.95) | 0.630 | **0.620** |
| AP50 (overlap of at least 0.50) | 0.910 | **0.911** |
| AP75 | 0.697 | 0.700 |
| AP50, red cells | 0.874 | 0.865 |
| AP50, white cells | 0.992 | 0.951 |
| AP50, platelets | 0.863 | 0.916 |

How far to trust this:

- The dataset is small, comes from one source, and has labelling mistakes. Seventy-two test images leave room for luck.
- It is a demonstration of the pipeline. It is **not a medical tool** and says nothing about diagnosis.
- Repeating a one-epoch run gave the same score each time on one machine. Another CPU or thread count can change the last digits.

## Use your own data

1. Label your images with any tool that exports **COCO JSON** boxes. Keep the training and validation images separate. Near-identical frames from one video in both sets will make the score look better than it is.
2. Copy `configs/train_bccd.yaml` and change the four data paths and `output_dir`.
3. Run `objdet train --config your.yaml`.
4. Use the result: `objdet image photo.jpg --model runs/your-run/model.onnx`. The class names are stored inside the file.

A run writes three files: `model.onnx` for detection, `best.safetensors` with the weights, and `summary.json` with the settings, history and validation scores. A finished run is never overwritten.

## Settings that matter

| Setting | Advice |
|---|---|
| `learning_rate` | Use 0.01 x batch size / 64. If the loss jumps, halve it |
| `epochs` | 30 is a fair start. Stop adding when validation AP stops rising |
| `base_model` | `yolox-tiny` is more accurate and slower than `yolox-nano` |
| `input_size` | A multiple of 32. Larger finds smaller objects and costs time quickly |
| `ema_decay` | Lower it to about 0.99 for very short runs |

Scores near zero in the first few epochs are normal: the class layers start from scratch.

## Method

The network starts from COCO weights, except the final layers that depend on the number of classes. Training uses SGD with momentum, one warm-up epoch, cosine decay and an exponential average of the weights. Images are flipped, scaled, shifted and recoloured. YOLOX's mosaic augmentation is not implemented.

## Evaluate a pretrained model on COCO

This project has **not** measured the pretrained models on COCO; the figures in the README are the YOLOX authors'. To measure them, download the 2017 validation images and annotations from [cocodataset.org](https://cocodataset.org/#download), about 1 GB, and run:

```bash
objdet evaluate --model yolox-tiny \
    --images val2017 --annotations annotations/instances_val2017.json --limit 500
```
