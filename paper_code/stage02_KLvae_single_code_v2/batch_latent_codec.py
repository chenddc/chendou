#!/usr/bin/env python3
r"""Batch encode raw NPY -> latent NPY, and decode latent NPY -> reconstruction NPY.

Defaults are aligned with stage02 config and the user's target folders:
  - Latent output: D:\\多尺度岩心数据集\\LDM_Data\\Latent_NPY\\w192_s64
  - Decode output: D:\\多尺度岩心数据集\\LDM_Data\\KLVAE_NPY\\w192_s64

Decode output is probability volume in [0,1] by default (sigmoid(logits)).
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from models.vae import KLVAE3D  # noqa: E402


DEFAULT_CONFIG = SCRIPT_DIR / "config" / "train_config copy.yaml"
DEFAULT_LATENT_DIR = Path(r"D:\多尺度岩心数据集\LDM_Data\Latent_NPY\w192_s64")
DEFAULT_RECON_DIR = Path(r"D:\多尺度岩心数据集\LDM_Data\KLVAE_NPY\w192_s64")


def _safe_torch_load(path: str, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)
    except Exception:
        return torch.load(path, map_location=map_location)


def load_config(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_experiment_dir(cfg: Dict) -> Path:
    save_dir = Path(cfg["experiment"]["save_dir"])
    if not save_dir.is_absolute():
        save_dir = (SCRIPT_DIR / save_dir).resolve()
    return save_dir / cfg["experiment"]["exp_name"]


def _epoch_from_name(path: Path) -> int:
    m = re.search(r"ckpt_epoch_(\d+)\.pt$", path.name)
    return int(m.group(1)) if m else -1


def resolve_checkpoint(cfg: Dict, checkpoint_arg: Optional[str]) -> Path:
    if checkpoint_arg:
        ckpt = Path(checkpoint_arg)
        if ckpt.exists():
            return ckpt
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    exp_dir = _resolve_experiment_dir(cfg)
    candidates = [Path(p) for p in glob.glob(str(exp_dir / "ckpt_epoch_*.pt"))]
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoint found under {exp_dir}. "
            "Use --checkpoint to pass an explicit path."
        )
    candidates.sort(key=_epoch_from_name)
    return candidates[-1]


def normalize_volume(data: np.ndarray) -> np.ndarray:
    """Normalize raw volume to [-1,1] using robust range checks."""
    x = data.astype(np.float32)
    mn, mx = float(x.min()), float(x.max())

    if mn >= -1.01 and mx <= 1.01:
        if mn >= 0.0:
            return x * 2.0 - 1.0
        return x
    if mx <= 1.5:
        return x * 2.0 - 1.0
    if mx <= 255.5:
        return (x / 255.0) * 2.0 - 1.0
    return (x / 65535.0) * 2.0 - 1.0


def _ensure_raw_3d(arr: np.ndarray, name: str) -> np.ndarray:
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"{name}: expected raw shape [D,H,W] or [1,D,H,W], got {arr.shape}")
    return arr


def _ensure_latent_4d(arr: np.ndarray, name: str) -> np.ndarray:
    if arr.ndim == 5 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 4:
        raise ValueError(f"{name}: expected latent shape [C,D,H,W] or [1,C,D,H,W], got {arr.shape}")
    return arr


def downsample_factor(cfg: Dict) -> int:
    ch_mult = cfg["model"]["ch_mult"]
    return 2 ** max(0, len(ch_mult) - 1)


def _iter_raw_files(raw_dir: Path, ext: str, limit: int) -> List[Path]:
    files = sorted(raw_dir.glob(f"*{ext}"))
    if limit > 0:
        files = files[:limit]
    return files


def _iter_latent_files(latent_dir: Path, ext: str, limit: int) -> List[Path]:
    files = sorted(latent_dir.glob(f"*{ext}"))
    if limit > 0:
        files = files[:limit]
    return files


def _decode_state_dict(ckpt_obj) -> Dict:
    if isinstance(ckpt_obj, dict):
        state = ckpt_obj.get("vae_state_dict", ckpt_obj.get("model_state_dict", ckpt_obj))
    else:
        state = ckpt_obj
    return {k.replace("_orig_mod.", ""): v for k, v in state.items()}


def _encode_mean_latent(vae: KLVAE3D, vol_3d: np.ndarray, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(vol_3d).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = vae.encode(x).mean
        else:
            z = vae.encode(x).mean
    return z[0].detach().cpu().float().numpy()


def _decode_to_prob(
    vae: KLVAE3D,
    latent_4d: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    z = torch.from_numpy(latent_4d.astype(np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = vae.decode(z)
        else:
            logits = vae.decode(z)
    prob = torch.sigmoid(logits)[0, 0].detach().cpu().float().numpy()
    return prob


def _decode_to_binary(
    vae: KLVAE3D,
    latent_4d: np.ndarray,
    device: torch.device,
    threshold: float,
) -> np.ndarray:
    prob = _decode_to_prob(vae, latent_4d, device)
    return (prob >= float(threshold)).astype(np.uint8)


def run_encode(
    vae: KLVAE3D,
    cfg: Dict,
    raw_dir: Path,
    latent_dir: Path,
    ext: str,
    skip_existing: bool,
    limit: int,
    device: torch.device,
) -> Tuple[int, int]:
    latent_dir.mkdir(parents=True, exist_ok=True)
    files = _iter_raw_files(raw_dir, ext=ext, limit=limit)
    if not files:
        raise FileNotFoundError(f"No raw files found in {raw_dir} with extension {ext}")

    dws = downsample_factor(cfg)
    encoded = 0
    skipped = 0
    for fp in tqdm(files, desc="Encode"):
        out_path = latent_dir / fp.name
        if skip_existing and out_path.exists():
            skipped += 1
            continue

        raw = np.load(fp, mmap_mode="r")
        raw = _ensure_raw_3d(raw, fp.name)
        if any((s % dws) != 0 for s in raw.shape):
            raise ValueError(
                f"{fp.name}: shape={raw.shape} is not divisible by downsample factor {dws}"
            )
        raw_norm = normalize_volume(raw)
        z = _encode_mean_latent(vae, raw_norm, device=device)
        np.save(out_path, z.astype(np.float32))
        encoded += 1

    return encoded, skipped


def run_decode(
    vae: KLVAE3D,
    raw_dir: Path,
    latent_dir: Path,
    recon_dir: Path,
    ext: str,
    skip_existing: bool,
    limit: int,
    device: torch.device,
    binary_threshold: Optional[float],
    strict_shape_check: bool,
) -> Tuple[int, int]:
    recon_dir.mkdir(parents=True, exist_ok=True)
    latent_files = _iter_latent_files(latent_dir, ext=ext, limit=limit)
    if not latent_files:
        raise FileNotFoundError(f"No latent files found in {latent_dir} with extension {ext}")

    decoded = 0
    skipped = 0
    for lfp in tqdm(latent_files, desc="Decode"):
        out_path = recon_dir / lfp.name
        if skip_existing and out_path.exists():
            skipped += 1
            continue

        latent = np.load(lfp, mmap_mode="r")
        latent = _ensure_latent_4d(latent, lfp.name)

        if binary_threshold is None:
            recon = _decode_to_prob(vae, latent, device=device).astype(np.float32)
        else:
            recon = _decode_to_binary(
                vae,
                latent,
                device=device,
                threshold=float(binary_threshold),
            )

        raw_path = raw_dir / lfp.name
        if strict_shape_check:
            if not raw_path.exists():
                raise FileNotFoundError(f"Missing raw file for shape check: {raw_path}")
            raw_ref = np.load(raw_path, mmap_mode="r")
            raw_ref = _ensure_raw_3d(raw_ref, raw_path.name)
            if tuple(recon.shape) != tuple(raw_ref.shape):
                raise ValueError(
                    f"{lfp.name}: decoded shape {recon.shape} != raw shape {raw_ref.shape}"
                )

        np.save(out_path, recon)
        decoded += 1

    return decoded, skipped


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch encode/decode KLVAE npy volumes with filename/shape consistency checks."
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--raw-dir", default="")
    parser.add_argument("--latent-dir", default=str(DEFAULT_LATENT_DIR))
    parser.add_argument("--recon-dir", default=str(DEFAULT_RECON_DIR))
    parser.add_argument("--mode", choices=["encode", "decode", "both"], default="both")
    parser.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--limit", type=int, default=0, help="0 means all files")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--decode-binary-threshold",
        type=float,
        default=None,
        help="If set, decode output is binary with this threshold; default saves 0-1 probabilities.",
    )
    parser.add_argument(
        "--no-shape-check",
        action="store_true",
        help="Disable strict decoded-shape == raw-shape check.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(Path(args.config))

    raw_dir = Path(args.raw_dir) if args.raw_dir else Path(cfg["data"]["data_root"])
    latent_dir = Path(args.latent_dir)
    recon_dir = Path(args.recon_dir)
    ext = cfg["data"].get("file_extension", ".npy")
    device = torch.device(args.device)

    ckpt_path = resolve_checkpoint(cfg, args.checkpoint or None)
    print(f"[Info] Config: {Path(args.config)}")
    print(f"[Info] Checkpoint: {ckpt_path}")
    print(f"[Info] Device: {device}")
    print(f"[Info] Mode: {args.mode}")
    print(f"[Info] Raw dir: {raw_dir}")
    print(f"[Info] Latent dir: {latent_dir}")
    print(f"[Info] Recon dir: {recon_dir}")
    if args.decode_binary_threshold is None:
        print("[Info] Decode output: probability volume in [0,1] (float32)")
    else:
        print(f"[Info] Decode output: binary with threshold={args.decode_binary_threshold}")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    vae = KLVAE3D(cfg).to(device).eval()
    ckpt = _safe_torch_load(str(ckpt_path), map_location=device)
    vae.load_state_dict(_decode_state_dict(ckpt))

    encoded = skipped_encode = decoded = skipped_decode = 0
    if args.mode in ("encode", "both"):
        encoded, skipped_encode = run_encode(
            vae=vae,
            cfg=cfg,
            raw_dir=raw_dir,
            latent_dir=latent_dir,
            ext=ext,
            skip_existing=bool(args.skip_existing),
            limit=int(args.limit),
            device=device,
        )

    if args.mode in ("decode", "both"):
        decoded, skipped_decode = run_decode(
            vae=vae,
            raw_dir=raw_dir,
            latent_dir=latent_dir,
            recon_dir=recon_dir,
            ext=ext,
            skip_existing=bool(args.skip_existing),
            limit=int(args.limit),
            device=device,
            binary_threshold=args.decode_binary_threshold,
            strict_shape_check=not bool(args.no_shape_check),
        )

    print("\n[Done]")
    print(f"encoded: {encoded}, encode_skipped: {skipped_encode}")
    print(f"decoded: {decoded}, decode_skipped: {skipped_decode}")


if __name__ == "__main__":
    main()
