from __future__ import annotations

import argparse
from pathlib import Path

from paper_code.runtime import default_repo_root, prepare_runtime, resolve_path


def parse_args():
    parser = argparse.ArgumentParser(description="Export YO11-AO-MSF weights.")
    parser.add_argument("--weights", required=True, help="Path to checkpoint.")
    parser.add_argument("--repo", default=None, help="Path to ultralytics-yolo11.")
    parser.add_argument("--format", default="onnx", help="Export format, e.g. onnx, torchscript.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--half", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    repo_root = Path(args.repo).resolve() if args.repo else default_repo_root(__file__)
    prepare_runtime(repo_root)
    from ultralytics import YOLO

    weights = resolve_path(args.weights, Path.cwd())
    model = YOLO(weights)
    model.export(format=args.format, imgsz=args.imgsz, device=args.device, half=args.half)


if __name__ == "__main__":
    main()
