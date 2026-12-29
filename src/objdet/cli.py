"""Command line. Exit codes: 0 success, 1 some files failed, 2 bad input or config, 3 no camera."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import __version__, config, models
from .errors import CameraError, ConfigError, ObjdetError

log = logging.getLogger("objdet")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="objdet", description="Object detection on the CPU.")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--quiet", action="store_true", help="show warnings and errors only")
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", type=Path, help="YAML settings file")
    shared.add_argument("--model", help=f"{', '.join(models.ONNX_MODELS)} or a path to an .onnx file")
    shared.add_argument("--threads", type=int, help="CPU threads (0 = automatic)")
    detection = argparse.ArgumentParser(add_help=False, parents=[shared])
    detection.add_argument("--score", type=float, dest="score_threshold", help="minimum score, 0 to 1")
    detection.add_argument("--iou", type=float, dest="iou_threshold", help="overlap at which boxes merge")
    detection.add_argument("--classes", nargs="+", metavar="NAME", help="keep only these classes")
    detection.add_argument("--ignore", nargs="+", metavar="NAME", help="never report these classes")
    frames = argparse.ArgumentParser(add_help=False)
    frames.add_argument("--max-frames", type=int, metavar="N", help="stop after N frames")

    p = commands.add_parser("image", parents=[detection], help="one image, or every image in a folder")
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, default=Path("outputs/images"))

    p = commands.add_parser("video", parents=[detection, frames], help="a video file")
    p.add_argument("source", type=Path)
    p.add_argument("--every", type=int, default=1, metavar="N", help="detect on every Nth frame")
    p.add_argument("--out", type=Path, default=Path("outputs/video"))

    p = commands.add_parser("webcam", parents=[detection, frames], help="a live camera")
    p.add_argument("--camera", type=int, default=0, help="camera number")
    p.add_argument("--out", type=Path, default=Path("outputs/webcam"))
    p.add_argument("--save-video", action="store_true", help="also record the annotated video")
    p.add_argument("--no-window", action="store_true", help="do not open a preview window")

    p = commands.add_parser("download", help="download and verify a pretrained model")
    p.add_argument("model", choices=models.ONNX_MODELS)

    p = commands.add_parser("evaluate", parents=[shared], help="COCO metrics on a labelled dataset")
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--annotations", type=Path, required=True, help="COCO-format JSON")
    p.add_argument("--limit", type=int, help="use only the first N images")
    p.add_argument("--report", type=Path, help="also save the metrics as JSON")

    p = commands.add_parser("train", help="fine-tune on your own data (needs the training install)")
    p.add_argument("--config", type=Path, required=True)
    for flag, kind in (("--epochs", int), ("--batch-size", int), ("--output-dir", str), ("--threads", int)):
        p.add_argument(flag, type=kind)
    return parser


def _detect_config(args: argparse.Namespace) -> config.DetectConfig:
    keys = ("model", "score_threshold", "iou_threshold", "threads", "classes", "ignore")
    return config.load(config.DetectConfig, args.config, {k: getattr(args, k, None) for k in keys})


def _run(args: argparse.Namespace) -> int:
    if args.command == "download":
        path = models.fetch(models.ONNX_MODELS[args.model])
        print(f"{path.name} is ready ({path.stat().st_size / 1e6:.1f} MB, hash verified)")
        return 0
    if args.command == "train":
        return _train(args)
    if args.command == "evaluate":
        return _evaluate(args)

    from . import pipeline

    if args.command == "webcam" and args.model is None and args.config is None:
        args.model = "yolox-s"
    settings = _detect_config(args)
    if args.command == "webcam":
        summary, fps = pipeline.run_webcam(
            args.camera,
            args.out,
            settings,
            save_video=args.save_video,
            max_frames=args.max_frames,
            show=not args.no_window,
        )
        print(
            f"{fps:.0f} frames per second shown, {summary.ms_per_image:.0f} ms per detection. "
            f"Results are in {args.out}"
        )
        return 0
    if args.command == "video":
        summary = pipeline.run_video(
            args.source, args.out, settings, every=args.every, max_frames=args.max_frames
        )
        unit = "frame"
    else:
        summary = pipeline.run_images(args.source, args.out, settings)
        unit = "image"
    print(
        f"{summary.processed} {unit}(s), {summary.detections} detection(s), "
        f"{summary.ms_per_image:.0f} ms per {unit} analysed. Results are in {args.out}"
    )
    if summary.failed:
        print(f"{summary.failed} file(s) could not be read; see detections.json", file=sys.stderr)
        return 1
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from . import evaluation, results
    from .detector import Detector

    if args.limit is not None and args.limit < 1:
        raise ConfigError("--limit must be at least 1")
    settings = _detect_config(args)
    detector = Detector(
        models.resolve(settings.model),
        score_threshold=evaluation.EVAL_SCORE_THRESHOLD,
        iou_threshold=evaluation.EVAL_IOU_THRESHOLD,
        threads=settings.threads,
    )
    report = {"model": Path(settings.model).name} | evaluation.evaluate(
        detector.detect, detector.class_names, args.annotations, args.images, args.limit
    )
    print(json.dumps(report, indent=2))
    if args.report:
        results.write_json(args.report, report)
    return 0


def _train(args: argparse.Namespace) -> int:
    try:
        from .training.trainer import train
    except ModuleNotFoundError as error:
        raise ConfigError(
            f"training needs '{error.name}'. Install it with: pip install -r requirements-train.txt"
        ) from error
    keys = ("epochs", "batch_size", "output_dir", "threads")
    settings = config.load(config.TrainConfig, args.config, {k: getattr(args, k) for k in keys})
    summary = train(settings)
    print(json.dumps({k: summary[k] for k in ("best_epoch", "validation", "minutes")}, indent=2))
    print(f"The trained model is {settings.output_dir}/model.onnx")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO, format="%(levelname)s %(message)s"
    )
    try:
        return _run(args)
    except CameraError as error:
        print(f"error: {error}", file=sys.stderr)
        return 3
    except ObjdetError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
