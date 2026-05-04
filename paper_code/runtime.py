from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


def default_repo_root(script_file: str | Path) -> Path:
    return Path(script_file).resolve().parent.parent / "ultralytics-yolo11"


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected a dict yaml at {path}, but got {type(data).__name__}")
    return data


def resolve_path(path_str: str | None, base_dir: Path) -> str | None:
    if not path_str:
        return None
    path = Path(path_str)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return str(path)


def resolve_existing_or_name(path_str: str | None, base_dir: Path) -> str | None:
    if not path_str:
        return None
    path = Path(path_str)
    if path.is_absolute():
        return str(path)
    candidate = (base_dir / path).resolve()
    if candidate.exists():
        return str(candidate)
    return path_str


def merge_non_none(base: dict, **updates) -> dict:
    merged = dict(base)
    for key, value in updates.items():
        if value is not None:
            merged[key] = value
    return merged


class SpatialOcclusionRouter(nn.Module):
    """Predict a spatially varying occlusion gate from local context and edge cues."""

    def __init__(self, c: int):
        super().__init__()
        hidden = max(c // 4, 16)
        self.reduce = nn.Sequential(
            nn.Conv2d(c, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
        )
        self.project = nn.Sequential(
            nn.Conv2d(hidden + 1, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1),
            nn.Sigmoid(),
        )
        self.register_buffer(
            "sobel_x",
            torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3),
        )
        self.register_buffer(
            "sobel_y",
            torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        context = self.reduce(x)
        gray = x.mean(dim=1, keepdim=True)
        edge_x = F.conv2d(gray, self.sobel_x, padding=1)
        edge_y = F.conv2d(gray, self.sobel_y, padding=1)
        edge = torch.sqrt(edge_x.square() + edge_y.square() + 1e-6)
        edge = edge / edge.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        return self.project(torch.cat([context, edge], dim=1))


def prepare_runtime(repo_root: str | Path):
    repo_root = Path(repo_root).expanduser().resolve()
    if not repo_root.exists():
        raise FileNotFoundError(f"ultralytics repo not found: {repo_root}")
    if not (repo_root / "ultralytics").exists():
        raise FileNotFoundError(f"Expected {repo_root}/ultralytics to exist")
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    # This fork imports some extra modules that call .cuda() during import.
    # Make local CPU-side inspection less fragile without affecting real CUDA training.
    if not torch.cuda.is_available():
        torch.Tensor.cuda = lambda self, *args, **kwargs: self

    import ultralytics
    import ultralytics.cfg as cfg_mod
    import ultralytics.nn.tasks as tasks_mod
    import ultralytics.utils as utils_mod
    from ultralytics.nn.extra_modules.block import OcclusionFusion, OcclusionRouter, SEAMNeck

    tasks_mod.SEAMNeck = SEAMNeck
    tasks_mod.OcclusionRouter = OcclusionRouter
    tasks_mod.SpatialOcclusionRouter = SpatialOcclusionRouter
    tasks_mod.OcclusionFusion = OcclusionFusion

    _register_extra_key(utils_mod, cfg_mod, "mscr_cls", 0.0)
    _register_extra_key(utils_mod, cfg_mod, "mscr_box", 0.0)
    _register_extra_key(utils_mod, cfg_mod, "tiny_assign", 0.0)
    _register_extra_key(utils_mod, cfg_mod, "tiny_area_thr", 0.003)
    _register_extra_key(utils_mod, cfg_mod, "tiny_topk", 6)
    _register_extra_key(utils_mod, cfg_mod, "tiny_extra_topk", 0)
    _register_extra_key(utils_mod, cfg_mod, "tiny_center_radius", 0.0)
    _register_extra_key(utils_mod, cfg_mod, "tiny_box_gain", 0.0)
    _register_extra_key(utils_mod, cfg_mod, "tiny_box_area_thr", 0.003)
    _register_extra_key(utils_mod, cfg_mod, "tiny_box_cls", -1)
    _register_extra_key(utils_mod, cfg_mod, "tiny_box_loss", "nwd")
    _patch_fasternet_builders(repo_root, tasks_mod)

    return ultralytics


def _register_extra_key(utils_mod, cfg_mod, key: str, default):
    utils_mod.DEFAULT_CFG_DICT.setdefault(key, default)
    cfg_mod.DEFAULT_CFG_DICT.setdefault(key, default)
    setattr(utils_mod.DEFAULT_CFG, key, default)
    setattr(cfg_mod.DEFAULT_CFG, key, default)


def _patch_fasternet_builders(repo_root: Path, tasks_mod):
    try:
        from ultralytics.nn.backbone import fasternet as fasternet_mod
    except Exception:
        return

    builder_names = [
        "fasternet_t0",
        "fasternet_t1",
        "fasternet_t2",
        "fasternet_s",
        "fasternet_m",
        "fasternet_l",
    ]

    def make_builder(name: str):
        original = getattr(fasternet_mod, name)
        default_cfg = repo_root / "ultralytics" / "nn" / "backbone" / "faster_cfg" / f"{name}.yaml"

        def builder(weights=None, cfg=None):
            cfg_path = Path(cfg) if cfg else default_cfg
            if not cfg_path.is_absolute():
                cfg_path = (repo_root / cfg_path).resolve()
            return original(weights=weights, cfg=str(cfg_path))

        return builder

    for name in builder_names:
        if hasattr(fasternet_mod, name):
            builder = make_builder(name)
            setattr(fasternet_mod, name, builder)
            setattr(tasks_mod, name, builder)
