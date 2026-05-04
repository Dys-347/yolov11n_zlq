from __future__ import annotations

import argparse
from pathlib import Path

from paper_code.runtime import (
    default_repo_root,
    load_yaml,
    merge_non_none,
    prepare_runtime,
    resolve_existing_or_name,
    resolve_path,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train YO11-AO-MSF with a minimal paper wrapper.")
    parser.add_argument("--config", default="configs/exp/train_ao_msf.yaml", help="Experiment yaml.")
    parser.add_argument("--repo", default=None, help="Path to ultralytics-yolo11.")
    parser.add_argument("--resume", default=None, help="Resume training from a checkpoint path.")
    parser.add_argument("--data", default=None, help="Dataset yaml override.")
    parser.add_argument("--weights", default=None, help="Pretrained weights override.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument("--optimizer", default=None)
    parser.add_argument("--mscr-cls", dest="mscr_cls", type=float, default=None)
    parser.add_argument("--mscr-box", dest="mscr_box", type=float, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    config_dir = config_path.parent
    exp = load_yaml(config_path)

    repo_root = Path(args.repo).resolve() if args.repo else default_repo_root(__file__)
    prepare_runtime(repo_root)
    from ultralytics import YOLO

    exp = merge_non_none(
        exp,
        resume=args.resume,
        data=args.data,
        weights=args.weights,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        name=args.name,
        project=args.project,
        optimizer=args.optimizer,
        mscr_cls=args.mscr_cls,
        mscr_box=args.mscr_box,
    )

    resume_path = resolve_existing_or_name(exp.get("resume"), config_dir)
    model_path = resolve_path(exp["model"], config_dir)
    data_path = resolve_path(exp["data"], config_dir)
    project_path = resolve_path(exp.get("project"), Path(__file__).resolve().parent)
    weights_path = resolve_existing_or_name(exp.get("weights"), config_dir)

    if resume_path:
        model = YOLO(resume_path)
    else:
        model = YOLO(model_path)
        if weights_path:
            model.load(weights_path)

    train_args = dict(exp)
    train_args["data"] = data_path
    train_args["project"] = project_path
    train_args.pop("model", None)
    train_args.pop("weights", None)
    if resume_path:
        train_args["resume"] = True

    model.train(**train_args)


if __name__ == "__main__":
    main()
