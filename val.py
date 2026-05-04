from __future__ import annotations

import argparse
from pathlib import Path

from paper_code.runtime import default_repo_root, prepare_runtime, resolve_path


def parse_args():
    parser = argparse.ArgumentParser(description="Validate YO11-AO-MSF weights.")
    parser.add_argument("--weights", required=True, help="Path to checkpoint.")
    parser.add_argument("--data", required=True, help="Dataset yaml.")
    parser.add_argument("--repo", default=None, help="Path to ultralytics-yolo11.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--split", default="val")
    parser.add_argument("--project", default="runs/val")
    parser.add_argument("--name", default="yolo11_ao_msf")
    return parser.parse_args()


def main():
    args = parse_args()
    repo_root = Path(args.repo).resolve() if args.repo else default_repo_root(__file__)
    prepare_runtime(repo_root)
    from ultralytics import YOLO

    base_dir = Path.cwd()
    weights = resolve_path(args.weights, base_dir)
    data = resolve_path(args.data, base_dir)
    project = resolve_path(args.project, Path(__file__).resolve().parent)

    model = YOLO(weights)
    model.val(
        data=data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split=args.split,
        project=project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
