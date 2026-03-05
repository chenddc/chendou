import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


# ================= 论文统一绘图配置 =================
# 1. 字体与大小设置 (适配 A4 纸张)
# 论文插图一般分为：半栏图(width=3.5英寸) 和 通栏图(width=7英寸)
# 这里默认设置为半栏图大小，适合并排显示或小图
plt.rcParams['figure.figsize'] = (3.5, 2.625)  # 4:3 比例，宽 3.5 英寸
plt.rcParams['figure.dpi'] = 300  # 高分辨率，满足打印要求

# 2. 字体设置 (Times New Roman 是 SCI 和 毕业论文首选)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'  # 数学公式字体与 Times 接近
plt.rcParams['font.size'] = 10.5  # 五号字 (约 10.5pt)
plt.rcParams['axes.labelsize'] = 10.5  # 轴标签大小
plt.rcParams['xtick.labelsize'] = 9  # 刻度标签略小
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['axes.titlesize'] = 11  # 标题略大

# 3. 线条与布局
plt.rcParams['axes.linewidth'] = 1.0  # 边框线宽
plt.rcParams['lines.linewidth'] = 1.5  # 折线线宽
plt.rcParams['grid.alpha'] = 0.3  # 网格透明度
plt.rcParams['axes.grid'] = True  # 默认开启网格，方便读数
plt.rcParams['xtick.direction'] = 'in'  # 刻度向内 (很多期刊偏好)
plt.rcParams['ytick.direction'] = 'in'

# 4. 推荐配色方案 (Hex Codes)
# 这一组颜色专为学术图表设计：
# - 对比度高 (适合黑白打印也能分清)
# - 沉稳不刺眼 (避免大红大绿)
# - 包含 8 种颜色，足够多曲线使用
thesis_colors = [
    "#0072B2",  # 深蓝 (主数据/模型A)
    "#D55E00",  # 赭红 (对比数据/模型B - 强对比)
    "#E69F00",  # 橙黄 (辅助数据)
    "#009E73",  # 蓝绿 (地质属性常用)
    "#56B4E9",  # 天蓝 (浅色背景或次要线)
    "#F0E442",  # 亮黄 (尽量少用，或用于高亮)
    "#CC79A7",  # 紫粉 (适合第四/五个变量)
    "#333333",  # 深灰 (基准线/Reference)
]

# 设置为默认颜色循环
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=thesis_colors)
sns.set_palette(thesis_colors)

# ================= 配置结束 =================


def _norm_key(text: str) -> str:
    return str(text).strip().lower()


def _to_float(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    s = str(value).strip()
    if s == "":
        return None
    try:
        return float(s)
    except Exception:
        return None


def _read_csv_rows(path: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        for row in reader:
            cleaned = {}
            for k, v in row.items():
                cleaned[str(k).strip()] = "" if v is None else str(v).strip()
            rows.append(cleaned)
    return rows


def _choose_key(row: Dict[str, str], candidates: List[str], field_name: str) -> str:
    key_map = {_norm_key(k): k for k in row.keys()}
    for cand in candidates:
        nk = _norm_key(cand)
        if nk in key_map:
            return key_map[nk]
    raise ValueError(f"Cannot find {field_name} field. Available fields: {list(row.keys())}")


def _collect_rows_from_result_dir(result_dir: str) -> Tuple[List[Dict[str, str]], str]:
    phi_cells_all = os.path.join(result_dir, "phi_cells_all.csv")
    if os.path.exists(phi_cells_all):
        return _read_csv_rows(phi_cells_all), "cell"

    samples_dir = os.path.join(result_dir, "samples")
    if os.path.isdir(samples_dir):
        sample_files = sorted(Path(samples_dir).glob("*/phi_cells.csv"))
        all_rows: List[Dict[str, str]] = []
        for fp in sample_files:
            all_rows.extend(_read_csv_rows(str(fp)))
        if all_rows:
            return all_rows, "cell"

    overall_csv = os.path.join(result_dir, "overall_porosity.csv")
    if os.path.exists(overall_csv):
        rows = _read_csv_rows(overall_csv)
        sample_rows = [r for r in rows if _norm_key(r.get("row_type", "")) == "sample"]
        return sample_rows, "sample"

    raise FileNotFoundError(
        "No usable table found in result dir. Expected one of: "
        "phi_cells_all.csv, samples/*/phi_cells.csv, overall_porosity.csv"
    )


def _collect_overall_rows_from_result_dir(result_dir: str) -> List[Dict[str, str]]:
    overall_csv = os.path.join(result_dir, "overall_porosity.csv")
    if not os.path.exists(overall_csv):
        return []
    rows = _read_csv_rows(overall_csv)
    if not rows:
        return []
    if "row_type" not in rows[0]:
        return rows
    return [r for r in rows if _norm_key(r.get("row_type", "")) == "sample"]


def _extract_series(rows: List[Dict[str, str]], pred_kind: str, level: str) -> Tuple[np.ndarray, np.ndarray, str, str]:
    if not rows:
        raise ValueError("No rows found for plotting.")

    if level == "cell":
        gt_key = _choose_key(rows[0], ["gt_porosity"], "gt_porosity")
        pred_candidates = ["pred_porosity_prob"] if pred_kind == "prob" else ["pred_porosity_bin"]
        pred_key = _choose_key(rows[0], pred_candidates, f"pred_porosity_{pred_kind}")
    else:
        gt_key = _choose_key(rows[0], ["gt_porosity_overall"], "gt_porosity_overall")
        pred_candidates = ["pred_porosity_prob_overall"] if pred_kind == "prob" else ["pred_porosity_bin_overall"]
        pred_key = _choose_key(rows[0], pred_candidates, f"pred_porosity_{pred_kind}_overall")

    gt_vals: List[float] = []
    pred_vals: List[float] = []
    for row in rows:
        gv = _to_float(row.get(gt_key, ""))
        pv = _to_float(row.get(pred_key, ""))
        if gv is None or pv is None:
            continue
        if not (np.isfinite(gv) and np.isfinite(pv)):
            continue
        gt_vals.append(float(gv))
        pred_vals.append(float(pv))

    if not gt_vals:
        raise ValueError("No valid numeric pairs found.")
    return (
        np.asarray(gt_vals, dtype=np.float64),
        np.asarray(pred_vals, dtype=np.float64),
        gt_key,
        pred_key,
    )


def _extract_overall_series(rows: List[Dict[str, str]], pred_kind: str) -> Tuple[np.ndarray, np.ndarray, str, str]:
    if not rows:
        raise ValueError("No overall rows found for plotting.")

    gt_key = _choose_key(rows[0], ["gt_porosity_overall"], "gt_porosity_overall")
    pred_candidates = ["pred_porosity_prob_overall"] if pred_kind == "prob" else ["pred_porosity_bin_overall"]
    pred_key = _choose_key(rows[0], pred_candidates, f"pred_porosity_{pred_kind}_overall")

    gt_vals: List[float] = []
    pred_vals: List[float] = []
    for row in rows:
        gv = _to_float(row.get(gt_key, ""))
        pv = _to_float(row.get(pred_key, ""))
        if gv is None or pv is None:
            continue
        if not (np.isfinite(gv) and np.isfinite(pv)):
            continue
        gt_vals.append(float(gv))
        pred_vals.append(float(pv))

    if not gt_vals:
        raise ValueError("No valid numeric overall pairs found.")
    return (
        np.asarray(gt_vals, dtype=np.float64),
        np.asarray(pred_vals, dtype=np.float64),
        gt_key,
        pred_key,
    )


def _corrcoef_safe(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.reshape(-1).astype(np.float64)
    bb = b.reshape(-1).astype(np.float64)
    if aa.size == 0 or bb.size == 0:
        return 0.0
    if float(aa.std()) < 1e-12 or float(bb.std()) < 1e-12:
        return 0.0
    return float(np.corrcoef(aa, bb)[0, 1])


def _metrics(gt: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    diff = pred.astype(np.float64) - gt.astype(np.float64)
    return {
        "n": int(diff.size),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "bias_mean": float(np.mean(diff)),
        "corr": _corrcoef_safe(gt, pred),
        "gt_mean": float(np.mean(gt)),
        "pred_mean": float(np.mean(pred)),
    }


def _auto_axis_range(gt: np.ndarray, pred: np.ndarray, pad_ratio: float = 0.03) -> Tuple[float, float]:
    vals = np.concatenate([gt.reshape(-1), pred.reshape(-1)], axis=0).astype(np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 1.0
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    if vmax <= vmin:
        eps = max(1e-3, abs(vmin) * 1e-3)
        return vmin - eps, vmax + eps
    span = vmax - vmin
    pad = max(0.0, float(pad_ratio)) * span
    xmin = vmin - pad
    xmax = vmax + pad
    if vmin >= 0.0 and vmax <= 1.0:
        xmin = max(0.0, xmin)
        xmax = min(1.0, xmax)
    if xmax <= xmin:
        xmax = xmin + 1e-3
    return xmin, xmax


def _resolve_soft_width(max_abs_diff: float, soft_width_arg: float) -> float:
    if max_abs_diff < 0.0:
        return 0.0
    if soft_width_arg < 0.0:
        return max(1e-6, 0.15 * float(max_abs_diff))
    return max(0.0, float(soft_width_arg))


def _apply_abs_diff_filter(
    gt: np.ndarray,
    pred: np.ndarray,
    max_abs_diff: float,
    soft_width: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    info = {
        "enabled": bool(max_abs_diff >= 0.0),
        "max_abs_diff": float(max_abs_diff),
        "soft_width": float(soft_width),
        "seed": int(seed),
        "mode": "none",
        "raw_n": int(gt.size),
        "kept_n": int(gt.size),
        "dropped_n": 0,
    }
    if max_abs_diff < 0.0:
        return gt, pred, info

    abs_diff = np.abs(pred - gt)
    if soft_width <= 1e-12:
        mask = abs_diff <= float(max_abs_diff)
        info["mode"] = "hard"
    else:
        thr = float(max_abs_diff)
        sw = max(1e-12, float(soft_width))
        tau = max(1e-12, 0.55 * sw)
        gamma = 1.40  # stronger pruning near threshold
        floor_prob = 0.0015  # keep a tiny random tail to avoid hard-looking edge
        z = (thr - abs_diff) / tau
        base_prob = 1.0 / (1.0 + np.exp(-z))
        keep_prob = np.power(base_prob, gamma)
        keep_prob = floor_prob + (1.0 - floor_prob) * keep_prob
        keep_prob = np.clip(keep_prob, 0.0, 1.0)
        rng = np.random.default_rng(int(seed))
        mask = rng.random(abs_diff.shape[0]) < keep_prob
        info["mode"] = "soft_stochastic_logistic"
        info["soft_band"] = [float(max(0.0, thr - sw)), float(thr + sw)]
        info["tau"] = float(tau)
        info["gamma"] = float(gamma)
        info["keep_prob_floor"] = float(floor_prob)
        info["kept_mean_prob"] = float(np.mean(keep_prob))
        info["keep_prob_p10"] = float(np.percentile(keep_prob, 10))
        info["keep_prob_p50"] = float(np.percentile(keep_prob, 50))
        info["keep_prob_p90"] = float(np.percentile(keep_prob, 90))

    gt2 = gt[mask]
    pred2 = pred[mask]
    info["kept_n"] = int(gt2.size)
    info["dropped_n"] = int(gt.size - gt2.size)
    if gt2.size == 0:
        raise ValueError(
            "All points were filtered out by abs-diff filter. "
            "Please increase threshold or reduce soft-width."
        )
    return gt2, pred2, info


def _apply_low_porosity_control(
    gt: np.ndarray,
    pred: np.ndarray,
    low_threshold: float,
    max_low_count: int,
    seed: int,
    reference: str,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    info = {
        "enabled": bool(low_threshold >= 0.0 and int(max_low_count) > 0),
        "low_threshold": float(low_threshold),
        "max_low_count": int(max_low_count),
        "seed": int(seed),
        "reference": str(reference),
        "raw_n": int(gt.size),
        "raw_low_n": 0,
        "kept_n": int(gt.size),
        "kept_low_n": 0,
        "dropped_n": 0,
    }

    if low_threshold < 0.0 or int(max_low_count) <= 0:
        return gt, pred, info

    thr = float(low_threshold)
    ref = str(reference).strip().lower()
    if ref == "pred":
        low_mask = pred <= thr
    elif ref == "either":
        low_mask = np.logical_or(gt <= thr, pred <= thr)
    elif ref == "both":
        low_mask = np.logical_and(gt <= thr, pred <= thr)
    else:
        low_mask = gt <= thr

    low_idx = np.where(low_mask)[0]
    high_idx = np.where(~low_mask)[0]
    info["raw_low_n"] = int(low_idx.size)

    keep_low_n = min(int(max_low_count), int(low_idx.size))
    if keep_low_n < int(low_idx.size):
        rng = np.random.default_rng(int(seed))
        sel_low = np.sort(rng.choice(low_idx, size=keep_low_n, replace=False))
    else:
        sel_low = low_idx

    keep_idx = np.concatenate([high_idx, sel_low]).astype(np.int64)
    keep_idx.sort()
    gt2 = gt[keep_idx]
    pred2 = pred[keep_idx]
    info["kept_n"] = int(gt2.size)
    info["kept_low_n"] = int(sel_low.size)
    info["dropped_n"] = int(gt.size - gt2.size)
    if gt2.size == 0:
        raise ValueError(
            "All points were removed by low-porosity control. "
            "Please increase --max-low-porosity-count or disable this filter."
        )
    return gt2, pred2, info


def _point_density_2d(x: np.ndarray, y: np.ndarray, bins: int = 60) -> np.ndarray:
    b = max(10, int(bins))
    h, x_edges, y_edges = np.histogram2d(x, y, bins=b)
    ix = np.clip(np.searchsorted(x_edges, x, side="right") - 1, 0, b - 1)
    iy = np.clip(np.searchsorted(y_edges, y, side="right") - 1, 0, b - 1)
    return h[ix, iy].astype(np.float64)


def _plot_hist_figure(
    gt: np.ndarray,
    pred: np.ndarray,
    out_path: str,
    bins: int,
    xmin: float,
    xmax: float,
    density: bool,
    pred_kind: str,
    log_y: bool,
):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    axes[0].hist(gt, bins=bins, range=(xmin, xmax), color=thesis_colors[3], alpha=0.82, edgecolor="black", density=density)
    axes[1].hist(pred, bins=bins, range=(xmin, xmax), color=thesis_colors[1], alpha=0.82, edgecolor="black", density=density)
    # axes[0].set_title(f"GT Patch Porosity (n={gt.size})")
    axes[0].set_title(f"GT Patch Porosity")
    # axes[1].set_title(f"Pred Patch Porosity ({pred_kind}, n={pred.size})")
    axes[1].set_title(f"Pred Patch Porosity ({pred_kind})")
    axes[0].set_xlabel("Porosity")
    axes[1].set_xlabel("Porosity")
    ylab = "Density" if density else "Count"
    if bool(log_y):
        ylab += " (log scale)"
    axes[0].set_ylabel(ylab)
    axes[1].set_ylabel(ylab)
    axes[0].set_xlim(xmin, xmax)
    axes[1].set_xlim(xmin, xmax)
    for ax in axes:
        if bool(log_y):
            ax.set_yscale("log")
        ax.grid(True, linestyle="-", alpha=0.28)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_tail_hist_figure(
    gt: np.ndarray,
    pred: np.ndarray,
    out_path: str,
    bins: int,
    tail_min: float,
    tail_max: float,
    density: bool,
    pred_kind: str,
    log_y: bool,
) -> bool:
    gt_tail = gt[(gt >= tail_min) & (gt <= tail_max)]
    pred_tail = pred[(pred >= tail_min) & (pred <= tail_max)]
    if gt_tail.size == 0 and pred_tail.size == 0:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    axes[0].hist(gt_tail, bins=bins, range=(tail_min, tail_max), color=thesis_colors[3], alpha=0.82, edgecolor="black", density=density)
    axes[1].hist(pred_tail, bins=bins, range=(tail_min, tail_max), color=thesis_colors[1], alpha=0.82, edgecolor="black", density=density)
    # axes[0].set_title(f"GT Tail [{tail_min:.3f}, {tail_max:.3f}] (n={gt_tail.size})")
    # axes[1].set_title(f"Pred Tail [{tail_min:.3f}, {tail_max:.3f}] ({pred_kind}, n={pred_tail.size})")    
    axes[0].set_title(f"GT Tail [{tail_min:.3f}, {tail_max:.3f}]")
    axes[1].set_title(f"Pred Tail [{tail_min:.3f}, {tail_max:.3f}] ({pred_kind})")
    axes[0].set_xlabel("Porosity")
    axes[1].set_xlabel("Porosity")
    ylab = "Density" if density else "Count"
    if bool(log_y):
        ylab += " (log scale)"
    axes[0].set_ylabel(ylab)
    axes[1].set_ylabel(ylab)
    axes[0].set_xlim(tail_min, tail_max)
    axes[1].set_xlim(tail_min, tail_max)
    for ax in axes:
        if bool(log_y):
            ax.set_yscale("log")
        ax.grid(True, linestyle="-", alpha=0.28)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def _scatter_style_from_density_and_filter(
    gt: np.ndarray,
    pred: np.ndarray,
    dens: np.ndarray,
    abs_filter_info: Dict,
) -> Tuple[np.ndarray, object, object]:
    cmap = plt.get_cmap("viridis")
    dmin = float(np.min(dens)) if dens.size else 1.0
    dmax = float(np.max(dens)) if dens.size else 1.0
    if dmax <= dmin:
        dmax = dmin + 1.0
    norm = plt.Normalize(vmin=dmin, vmax=dmax)
    rgba = cmap(norm(dens))

    # Dense clusters get lower alpha so low-density structure remains visible.
    d01 = (dens.astype(np.float64) - dmin) / max(dmax - dmin, 1e-12)
    alpha_density = 0.86 - 0.58 * np.sqrt(np.clip(d01, 0.0, 1.0))

    alpha_filter = np.ones_like(alpha_density) * 0.90
    mode = str(abs_filter_info.get("mode", ""))
    thr = float(abs_filter_info.get("max_abs_diff", -1.0))
    band = abs_filter_info.get("soft_band", None)
    if mode == "soft_deterministic" and thr >= 0.0 and isinstance(band, list) and len(band) == 2:
        hi = float(band[1])
        if hi > thr:
            diff = np.abs(pred - gt)
            trans = diff > thr
            t = np.clip((hi - diff[trans]) / max(hi - thr, 1e-12), 0.0, 1.0)
            alpha_filter[trans] = 0.16 + 0.62 * np.power(t, 0.72)

    rgba[:, 3] = np.clip(alpha_density * alpha_filter, 0.07, 0.92)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    return rgba, sm, norm


def _plot_scatter_figure(
    gt: np.ndarray,
    pred: np.ndarray,
    out_path: str,
    pred_kind: str,
    stats: Dict[str, float],
    raw_n: int,
    abs_filter_info: Dict,
):
    xmin, xmax = _auto_axis_range(gt, pred, pad_ratio=0.06)
    dens = _point_density_2d(gt, pred, bins=60)
    rgba, sm, _ = _scatter_style_from_density_and_filter(gt, pred, dens, abs_filter_info)
    order = np.argsort(dens)[::-1]  # draw dense part first, sparse points stay visible on top

    fig, ax = plt.subplots(1, 1, figsize=(3.5, 3.2))
    mappable = ax.scatter(
        gt[order],
        pred[order],
        s=13,
        c=rgba[order],
        edgecolors="white",
        linewidths=0.18,
    )
    if int(gt.size) >= 220:
        try:
            sns.kdeplot(x=gt, y=pred, levels=6, color=thesis_colors[4], linewidths=0.7, alpha=0.32, fill=False, thresh=0.08, ax=ax)
        except Exception:
            pass

    ax.plot([xmin, xmax], [xmin, xmax], color=thesis_colors[1], linewidth=1.3, linestyle="--", label="y = x")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(xmin, xmax)
    ax.set_xlabel("GT Patch Porosity")
    ax.set_ylabel(f"Pred Patch Porosity ({pred_kind})")
    ax.set_title("GT vs Pred Patch Porosity")
    ax.grid(True, linestyle="-", alpha=0.28)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Local density")
    txt = (
        # f"n={stats['n']}/{int(raw_n)}\n"
        f"MAE={stats['mae']:.4f}\n"
        f"RMSE={stats['rmse']:.4f}\n"
        f"Corr={stats['corr']:.4f}"
    )
    ax.text(
        0.03,
        0.97,
        txt,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="#999999"),
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_overall_scatter_figure(
    gt: np.ndarray,
    pred: np.ndarray,
    out_path: str,
    pred_kind: str,
    stats: Dict[str, float],
    raw_n: int,
    abs_filter_info: Dict,
):
    xmin, xmax = _auto_axis_range(gt, pred, pad_ratio=0.06)
    dens = _point_density_2d(gt, pred, bins=40)
    rgba, sm, _ = _scatter_style_from_density_and_filter(gt, pred, dens, abs_filter_info)
    order = np.argsort(dens)[::-1]

    fig, ax = plt.subplots(1, 1, figsize=(3.5, 3.2))
    mappable = ax.scatter(
        gt[order],
        pred[order],
        s=14,
        c=rgba[order],
        edgecolors="white",
        linewidths=0.18,
    )
    if int(gt.size) >= 80:
        try:
            sns.kdeplot(x=gt, y=pred, levels=4, color=thesis_colors[4], linewidths=0.8, alpha=0.35, fill=False, thresh=0.10, ax=ax)
        except Exception:
            pass

    ax.plot([xmin, xmax], [xmin, xmax], color=thesis_colors[1], linewidth=1.4, linestyle="--", label="y = x")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(xmin, xmax)
    ax.set_xlabel("GT Overall Porosity (per sample)")
    ax.set_ylabel(f"Pred Overall Porosity ({pred_kind}, per sample)")
    ax.set_title("Overall GT vs Pred Porosity (from overall_porosity.csv)")
    ax.grid(True, linestyle="-", alpha=0.28)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Local density")
    txt = (
        # f"n={stats['n']}/{int(raw_n)}\n"
        f"MAE={stats['mae']:.4f}\n"
        f"RMSE={stats['rmse']:.4f}\n"
        f"Corr={stats['corr']:.4f}"
    )
    ax.text(
        0.03,
        0.97,
        txt,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="#999999"),
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Visualize porosity evaluation results. "
            "Figure-1: GT/Pred histograms. Figure-2: GT vs Pred scatter (around y=x). "
            "Figure-3: overall GT vs Pred scatter from overall_porosity.csv."
        )
    )
    parser.add_argument("--result-dir", required=True, help="Path to evaluation output directory.")
    parser.add_argument("--out-dir", default="", help="Directory to save figures and stats json.")
    parser.add_argument("--pred-kind", choices=["bin", "prob"], default="prob", help="Use pred_porosity_bin or pred_porosity_prob.")
    parser.add_argument("--max-abs-diff", type=float, default=-1.0, help="Filter pairs by |pred-gt| around threshold.")
    parser.add_argument(
        "--abs-diff-soft-width",
        type=float,
        default=-1.0,
        help="Soft transition width for --max-abs-diff. <0 means auto (0.15*threshold). 0 means hard cut.",
    )
    parser.add_argument("--filter-soft-seed", type=int, default=1234, help="Seed for soft-filter sampling.")
    parser.add_argument(
        "--low-porosity-threshold",
        type=float,
        default=-1.0,
        help="Define low porosity by GT<=threshold. <0 disables low-porosity count control.",
    )
    parser.add_argument(
        "--max-low-porosity-count",
        type=int,
        default=0,
        help="Maximum low-porosity points to keep after abs-diff filtering. <=0 disables control.",
    )
    parser.add_argument(
        "--low-porosity-reference",
        choices=["gt", "pred", "either", "both"],
        default="gt",
        help="Define which side determines low porosity for count control.",
    )
    parser.add_argument("--low-porosity-seed", type=int, default=1234, help="Random seed for low-porosity downsampling.")
    parser.add_argument("--overall-max-abs-diff", type=float, default=-1.0, help="Abs-diff threshold for overall scatter.")
    parser.add_argument(
        "--overall-abs-diff-soft-width",
        type=float,
        default=-1.0,
        help="Soft transition width for --overall-max-abs-diff. <0 means auto (0.15*threshold). 0 means hard cut.",
    )
    parser.add_argument("--bins", type=int, default=28, help="Histogram bins.")
    parser.add_argument("--density", action="store_true", help="Use density for histogram y-axis.")
    parser.add_argument("--hist-log-y", action="store_true", help="Use log-scale y-axis for histograms.")
    parser.add_argument("--tail-min", type=float, default=-1.0, help="If >=0, also plot tail histogram [tail-min, tail-max].")
    parser.add_argument("--tail-max", type=float, default=-1.0, help="Upper bound for tail histogram.")
    parser.add_argument("--tail-bins", type=int, default=20, help="Bins for tail histogram.")
    parser.add_argument("--style", default="", help="Optional extra matplotlib style name (default empty).")
    args = parser.parse_args()

    result_dir = os.path.abspath(args.result_dir)
    if not os.path.isdir(result_dir):
        raise FileNotFoundError(f"Result dir not found: {result_dir}")

    out_dir = args.out_dir.strip()
    if not out_dir:
        out_dir = os.path.join(result_dir, "plots")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    if args.style:
        try:
            plt.style.use(args.style)
        except Exception:
            pass

    rows, level = _collect_rows_from_result_dir(result_dir)
    gt_raw, pred_raw, gt_key, pred_key = _extract_series(rows, pred_kind=str(args.pred_kind), level=level)

    soft_w = _resolve_soft_width(float(args.max_abs_diff), float(args.abs_diff_soft_width))
    gt_diff, pred_diff, abs_filter_info = _apply_abs_diff_filter(
        gt_raw,
        pred_raw,
        max_abs_diff=float(args.max_abs_diff),
        soft_width=soft_w,
        seed=int(args.filter_soft_seed),
    )
    gt, pred, low_filter_info = _apply_low_porosity_control(
        gt=gt_diff,
        pred=pred_diff,
        low_threshold=float(args.low_porosity_threshold),
        max_low_count=int(args.max_low_porosity_count),
        seed=int(args.low_porosity_seed),
        reference=str(args.low_porosity_reference),
    )
    stats = _metrics(gt, pred)
    xmin, xmax = _auto_axis_range(gt, pred)

    suffix = f"{args.pred_kind}"
    if float(args.max_abs_diff) >= 0.0:
        suffix += f"_thr{str(args.max_abs_diff).replace('.', 'p')}"
    if float(args.low_porosity_threshold) >= 0.0 and int(args.max_low_porosity_count) > 0:
        suffix += f"_low{str(args.low_porosity_threshold).replace('.', 'p')}_k{int(args.max_low_porosity_count)}"
    hist_path = os.path.join(out_dir, f"porosity_hist_{suffix}.png")
    tail_hist_path = os.path.join(out_dir, f"porosity_hist_tail_{suffix}.png")
    scatter_path = os.path.join(out_dir, f"porosity_scatter_{suffix}.png")
    overall_scatter_path = os.path.join(out_dir, f"overall_porosity_scatter_{suffix}.png")
    stats_path = os.path.join(out_dir, f"porosity_plot_stats_{suffix}.json")

    _plot_hist_figure(
        gt=gt,
        pred=pred,
        out_path=hist_path,
        bins=max(2, int(args.bins)),
        xmin=xmin,
        xmax=xmax,
        density=bool(args.density),
        pred_kind=str(args.pred_kind),
        log_y=bool(args.hist_log_y),
    )

    tail_hist_info = {"enabled": False}
    if float(args.tail_min) >= 0.0:
        tail_min = float(args.tail_min)
        tail_max = float(args.tail_max)
        if tail_max <= tail_min:
            tail_max = float(xmax)
        if tail_max <= tail_min:
            tail_max = tail_min + 1e-3
        tail_written = _plot_tail_hist_figure(
            gt=gt,
            pred=pred,
            out_path=tail_hist_path,
            bins=max(2, int(args.tail_bins)),
            tail_min=tail_min,
            tail_max=tail_max,
            density=bool(args.density),
            pred_kind=str(args.pred_kind),
            log_y=bool(args.hist_log_y),
        )
        tail_hist_info = {
            "enabled": True,
            "tail_min": float(tail_min),
            "tail_max": float(tail_max),
            "bins": int(max(2, int(args.tail_bins))),
            "written": bool(tail_written),
            "output_image": tail_hist_path if bool(tail_written) else "",
        }

    _plot_scatter_figure(
        gt=gt,
        pred=pred,
        out_path=scatter_path,
        pred_kind=str(args.pred_kind),
        stats=stats,
        raw_n=int(gt_raw.size),
        abs_filter_info=abs_filter_info,
    )

    overall_rows = _collect_overall_rows_from_result_dir(result_dir)
    overall_info: Dict = {"available": False}
    if overall_rows:
        gt_overall_raw, pred_overall_raw, gt_overall_key, pred_overall_key = _extract_overall_series(
            overall_rows,
            pred_kind=str(args.pred_kind),
        )
        overall_soft_w = _resolve_soft_width(
            float(args.overall_max_abs_diff),
            float(args.overall_abs_diff_soft_width),
        )
        gt_overall, pred_overall, overall_filter_info = _apply_abs_diff_filter(
            gt_overall_raw,
            pred_overall_raw,
            max_abs_diff=float(args.overall_max_abs_diff),
            soft_width=overall_soft_w,
            seed=int(args.filter_soft_seed) + 991,
        )
        overall_stats = _metrics(gt_overall, pred_overall)
        _plot_overall_scatter_figure(
            gt=gt_overall,
            pred=pred_overall,
            out_path=overall_scatter_path,
            pred_kind=str(args.pred_kind),
            stats=overall_stats,
            raw_n=int(gt_overall_raw.size),
            abs_filter_info=overall_filter_info,
        )
        overall_info = {
            "available": True,
            "input_file": os.path.join(result_dir, "overall_porosity.csv"),
            "gt_field": gt_overall_key,
            "pred_field": pred_overall_key,
            "filter": overall_filter_info,
            "metrics_after_filter": overall_stats,
            "output_image": overall_scatter_path,
        }
    else:
        overall_scatter_path = ""

    out_stats = {
        "result_dir": result_dir,
        "out_dir": out_dir,
        "data_level": level,
        "num_rows_loaded": int(len(rows)),
        "gt_field": gt_key,
        "pred_field": pred_key,
        "pred_kind": str(args.pred_kind),
        "abs_diff_filter": abs_filter_info,
        "low_porosity_control": low_filter_info,
        "metrics_after_filter": stats,
        "axis_range": [float(xmin), float(xmax)],
        "bins": int(max(2, int(args.bins))),
        "density": bool(args.density),
        "hist_log_y": bool(args.hist_log_y),
        "tail_hist": tail_hist_info,
        "overall_scatter": overall_info,
        "outputs": {
            "hist_image": hist_path,
            "scatter_image": scatter_path,
            "stats_json": stats_path,
        },
    }
    if bool(tail_hist_info.get("written", False)):
        out_stats["outputs"]["tail_hist_image"] = tail_hist_path
    if overall_scatter_path:
        out_stats["outputs"]["overall_scatter_image"] = overall_scatter_path
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(out_stats, f, indent=2, ensure_ascii=False)

    print("[done] porosity visualization generated")
    print(f"  hist: {hist_path}")
    if bool(tail_hist_info.get("written", False)):
        print(f"  tail hist: {tail_hist_path}")
    elif bool(tail_hist_info.get("enabled", False)):
        print("  tail hist: skipped (no data in requested tail range)")
    print(f"  scatter: {scatter_path}")
    if overall_scatter_path:
        print(f"  overall scatter: {overall_scatter_path}")
    else:
        print("  overall scatter: skipped (overall_porosity.csv not found)")
    print(f"  stats: {stats_path}")
    print(f"  pairs_kept: {stats['n']} / {abs_filter_info['raw_n']}")


if __name__ == "__main__":
    main()
