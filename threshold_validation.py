"""
Trajectory Stitching — 阈值搜索验证脚本
=========================================
Pipeline:
  1. 生成多条完整 synthetic 长轨迹
  2. Trajectory Shredder: 制造 Gap → 正样本对; 跨车混搭 → 负样本对
  3. 提取断点特征: Δt, Δs, Δv, Δlane
  4. ROC / Youden Index → 各特征最优硬阈值
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc

# ─────────────────────────────────────────────────────────────────────────────
# 1. Synthetic trajectory generator
# ─────────────────────────────────────────────────────────────────────────────

def _velocity_profile(t: np.ndarray, base_speed: float) -> np.ndarray:
    """Smooth speed profile with gentle variation (±8 km/h) and occasional
    deceleration/acceleration events."""
    v = base_speed + 3.0 * np.sin(2 * np.pi * t / 80.0)
    v += np.random.randn(len(t)) * 0.5
    # clip
    v = np.clip(v, 5.0, 150.0)
    return v


def _lane_profile(t: np.ndarray, change_rate: float = 0.02) -> np.ndarray:
    """Lane profile with occasional lane changes."""
    lane = np.ones(len(t), dtype=int)
    for i in range(1, len(t)):
        lane[i] = lane[i - 1]
        if np.random.rand() < change_rate:
            lane[i] = max(1, min(4, lane[i] + np.random.choice([-1, 1])))
    return lane


def generate_trajectory(
    vehicle_id: str,
    n_points: int,
    base_speed: float,
    dt_mean: float = 1.5,
    dt_std: float = 0.3,
    lane_change_rate: float = 0.02,
    start_mileage: float = 0.0,
) -> pd.DataFrame:
    """Generate a synthetic full-trajectory DataFrame.

    Columns
    -------
    timestamp : float (seconds, 0-based)
    mileage   : float (meters, cumulative)
    speed     : float (km/h)
    lane      : int
    traj_id   : str
    """
    ts = np.cumsum(np.abs(np.random.randn(n_points) * dt_std + dt_mean))
    ts -= ts[0]  # start at 0

    speeds = _velocity_profile(ts, base_speed)
    lanes = _lane_profile(ts, lane_change_rate)

    # mileage = integrated speed (convert km/h → m/s)
    ms = np.zeros_like(ts)
    for i in range(1, n_points):
        dt = ts[i] - ts[i - 1]
        v_avg = 0.5 * (speeds[i - 1] + speeds[i]) / 3.6  # km/h → m/s
        ms[i] = ms[i - 1] + v_avg * dt
    ms += start_mileage

    df = pd.DataFrame({
        "timestamp": ts,
        "mileage": ms,
        "speed": speeds,
        "lane": lanes,
        "traj_id": vehicle_id,
    })
    return df


def generate_full_trajectories(
    n_vehicles: int = 8,
    points_range: Tuple[int, int] = (80, 200),
    speed_range: Tuple[float, float] = (30.0, 90.0),
    lane_change_rate_range: Tuple[float, float] = (0.005, 0.05),
    seed: int = 42,
) -> List[pd.DataFrame]:
    """Generate a collection of independent full trajectories."""
    rng_state = random.getstate()
    random.seed(seed)
    np.random.seed(seed)

    trajs: List[pd.DataFrame] = []
    for i in range(n_vehicles):
        vid = f"V{i:03d}"
        n = random.randint(*points_range)
        bs = random.uniform(*speed_range)
        lcr = random.uniform(*lane_change_rate_range)
        df = generate_trajectory(vid, n, bs, lane_change_rate=lcr, start_mileage=i * 5000.0)
        trajs.append(df)

    random.setstate(rng_state)
    return trajs


# ─────────────────────────────────────────────────────────────────────────────
# 2. Trajectory Shredder
# ─────────────────────────────────────────────────────────────────────────────

ShredResult = Tuple[pd.DataFrame, pd.DataFrame, dict]


def shred_trajectory(
    df: pd.DataFrame,
    gap_range: Tuple[float, float] = (10.0, 30.0),
    margin: float = 10.0,
    n_cuts_range: Tuple[int, int] = (1, 2),
    seed: int | None = None,
) -> List[ShredResult]:
    """Cut *df* at 1–2 random locations, removing a gap of 10–30 s.

    Returns list of (fragment_A, fragment_B, gap_info) where *A* is the
    portion before the gap and *B* the portion after.  A single trajectory
    with 2 cuts produces 2 positive pairs.
    """
    if seed is not None:
        np.random.seed(seed)

    total_t = df["timestamp"].iloc[-1]
    n_cuts = np.random.randint(n_cuts_range[0], n_cuts_range[1] + 1)

    # Pick cut positions with spacing so gaps don't overlap
    cut_centers: List[float] = []
    for _ in range(n_cuts):
        low = margin
        high = total_t - margin
        for _ in range(20):  # retry to avoid overlap
            c = np.random.uniform(low, high)
            if all(abs(c - cc) > 35 for cc in cut_centers):  # min 35 s apart
                cut_centers.append(c)
                break

    results: List[ShredResult] = []
    for cc in cut_centers:
        gap_dur = np.random.uniform(*gap_range)
        t_start = cc - gap_dur / 2
        t_end = cc + gap_dur / 2

        # clamp
        t_start = max(df["timestamp"].iloc[0] + 2.0, t_start)
        t_end = min(df["timestamp"].iloc[-1] - 2.0, t_end)
        if t_end <= t_start:
            continue

        mask = (df["timestamp"] < t_start) | (df["timestamp"] > t_end)
        before = df[df["timestamp"] < t_start].copy().reset_index(drop=True)
        after = df[df["timestamp"] > t_end].copy().reset_index(drop=True)

        if len(before) < 5 or len(after) < 5:
            continue

        # Re-index timestamps so A and B are contiguous
        gap_info = {
            "traj_id": df["traj_id"].iloc[0],
            "gap_start": t_start,
            "gap_end": t_end,
            "gap_duration": t_end - t_start,
            "end_of_A": {
                "t": before["timestamp"].iloc[-1],
                "m": before["mileage"].iloc[-1],
                "v": before["speed"].iloc[-1],
                "lane": int(before["lane"].iloc[-1]),
            },
            "start_of_B": {
                "t": after["timestamp"].iloc[0],
                "m": after["mileage"].iloc[0],
                "v": after["speed"].iloc[0],
                "lane": int(after["lane"].iloc[0]),
            },
        }
        results.append((before, after, gap_info))

    return results


def build_pair_dataset(
    trajectories: List[pd.DataFrame],
    positive_per_traj: int = 4,
    negative_ratio: float = 2.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a balanced DataFrame of positive/negative gap pairs.

    正样本对: 同车被剪断的 A→B
    负样本对: 不同车的 A→B 随机搭配
    """
    np.random.seed(seed)
    random.seed(seed)

    rows: List[dict] = []

    # ── Positive pairs ──────────────────────────────────────────────
    pos_count = 0
    for df in trajectories:
        for _ in range(positive_per_traj):
            results = shred_trajectory(df, seed=np.random.randint(0, 9999))
            if not results:
                continue
            _, _, info = results[0]
            rows.append({
                "traj_id_a": info["traj_id"],
                "traj_id_b": info["traj_id"],
                "dt": info["start_of_B"]["t"] - info["end_of_A"]["t"],
                "ds": info["start_of_B"]["m"] - info["end_of_A"]["m"],
                "dv": abs(info["start_of_B"]["v"] - info["end_of_A"]["v"]),
                "dlane": abs(info["start_of_B"]["lane"] - info["end_of_A"]["lane"]),
                "gap_speed": (info["start_of_B"]["m"] - info["end_of_A"]["m"])
                            / max(info["start_of_B"]["t"] - info["end_of_A"]["t"], 1e-6)
                            * 3.6,  # m/s → km/h
                "label": 1,
                "end_v_A": info["end_of_A"]["v"],
                "start_v_B": info["start_of_B"]["v"],
                "end_lane_A": info["end_of_A"]["lane"],
                "start_lane_B": info["start_of_B"]["lane"],
            })
            pos_count += 1

    # ── Negative pairs ──────────────────────────────────────────────
    n_neg = int(pos_count * negative_ratio)
    # Pre-extract all fragments (first 50% of each trajectory as A, last 50% as B)
    a_pool: List[pd.DataFrame] = []
    b_pool: List[pd.DataFrame] = []
    for df in trajectories:
        mid = len(df) // 2
        a_pool.append(df.iloc[:mid].reset_index(drop=True))
        b_pool.append(df.iloc[mid:].reset_index(drop=True))

    neg_attempts = 0
    while len(rows) - pos_count < n_neg and neg_attempts < n_neg * 10:
        neg_attempts += 1
        i, j = random.sample(range(len(trajectories)), 2)
        df_a = a_pool[i]
        df_b = b_pool[j]

        if len(df_a) < 5 or len(df_b) < 5:
            continue

        end_a = df_a.iloc[-1]
        start_b = df_b.iloc[0]

        rows.append({
            "traj_id_a": df_a["traj_id"].iloc[0],
            "traj_id_b": df_b["traj_id"].iloc[0],
            "dt": start_b["timestamp"] - end_a["timestamp"],
            "ds": start_b["mileage"] - end_a["mileage"],
            "dv": abs(start_b["speed"] - end_a["speed"]),
            "dlane": abs(int(start_b["lane"]) - int(end_a["lane"])),
            "gap_speed": (start_b["mileage"] - end_a["mileage"])
                        / max(start_b["timestamp"] - end_a["timestamp"], 1e-6)
                        * 3.6,
            "label": 0,
            "end_v_A": end_a["speed"],
            "start_v_B": start_b["speed"],
            "end_lane_A": int(end_a["lane"]),
            "start_lane_B": int(start_b["lane"]),
        })

    df_pairs = pd.DataFrame(rows)
    return df_pairs


# ─────────────────────────────────────────────────────────────────────────────
# 3. Threshold Optimizer (ROC / Youden Index)
# ─────────────────────────────────────────────────────────────────────────────

def find_optimal_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    direction: str = "less",
) -> dict:
    """Find the best binary threshold for a single feature using the Youden
    Index.

    Mathematical logic
    ------------------
    For each possible threshold τ on *y_score*, we compute:

        P(τ) = y_score ≤ τ   when direction='less'
        P(τ) = y_score ≥ τ   when direction='greater'

    Then:
        TPR = sensitivity = TP / (TP + FN)
        FPR = 1 - specificity = FP / (FP + TN)

    Youden Index:
        J(τ) = sensitivity(τ) + specificity(τ) - 1
             = TPR(τ) - FPR(τ)

    The optimal τ* = argmax_τ J(τ), which maximises correctly identifying
    positive samples while minimising false positives.

    Parameters
    ----------
    y_true  : ground truth (0 / 1)
    y_score : feature values
    direction : 'less'  → positive class has *lower* feature values
                'greater' → positive class has *higher* feature values

    Returns
    -------
    dict with keys: threshold, tpr, fpr, youden, auc
    """
    # For roc_curve we need y_score where higher = more positive
    if direction == "less":
        y_score_roc = -y_score
    else:
        y_score_roc = y_score

    fpr, tpr, thresholds = roc_curve(y_true, y_score_roc)
    roc_auc = auc(fpr, tpr)

    # Handle the case where thresholds contains the full roc_curve output
    # The thresholds from roc_curve correspond to y_score_roc
    # We need to map back to the original feature space
    youden = tpr - fpr
    best_idx = np.argmax(youden)

    # Convert threshold back to original feature space
    if direction == "less":
        opt_threshold = -thresholds[best_idx]
    else:
        opt_threshold = thresholds[best_idx]

    return {
        "threshold": opt_threshold,
        "tpr": tpr[best_idx],
        "fpr": fpr[best_idx],
        "youden": youden[best_idx],
        "auc": roc_auc,
    }


def analyze_thresholds(
    pairs: pd.DataFrame,
    pos_label: int = 1,
) -> pd.DataFrame:
    """Run threshold optimisation on all gap features.

    For each feature, we derive the expected direction:
      - Δt (dt)     : positive (same vehicle) → small    ⇒ direction='less'
      - Δs (ds)     : positive → small                   ⇒ direction='less'
      - |Δv| (dv)   : positive → small speed jump        ⇒ direction='less'
      - |Δlane|     : positive → same lane (diff=0)      ⇒ direction='less'
      - gap_speed   : bounded (km/h)                     ⇒ direction='less'
    """
    y = pairs["label"].values

    feature_configs = [
        ("dt", "less", "Δt (s) — 时间差"),
        ("ds", "less", "Δs (m) — 里程差"),
        ("dv", "less", "|Δv| (km/h) — 速度跳变"),
        ("dlane", "less", "|Δlane| — 车道差"),
        ("gap_speed", "less", "Gap Speed (km/h) — 断点平均速度"),
    ]

    results = []
    for col, direction, display_name in feature_configs:
        xs = pairs[col].values.astype(float)
        valid = ~np.isnan(xs) & ~np.isinf(xs)
        if valid.sum() < 10:
            continue
        info = find_optimal_threshold(y[valid], xs[valid], direction=direction)
        info["feature"] = col
        info["display_name"] = display_name
        info["direction"] = direction
        results.append(info)

    df_results = pd.DataFrame(results)
    return df_results


# ─────────────────────────────────────────────────────────────────────────────
# 4. Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 65)
    print("  [1] 生成 synthetic 完整轨迹...")
    print("=" * 65)
    trajs = generate_full_trajectories(n_vehicles=8)
    print(f"      生成 {len(trajs)} 条完整轨迹")
    for df in trajs:
        dur = df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]
        print(f"      {df['traj_id'].iloc[0]}: {len(df)} pts, {dur:.0f}s")

    print()
    print("=" * 65)
    print("  [2] 构建正 / 负样本对...")
    print("=" * 65)
    pairs = build_pair_dataset(trajs, positive_per_traj=4, negative_ratio=2.0)
    pos = pairs[pairs["label"] == 1]
    neg = pairs[pairs["label"] == 0]
    print(f"      正样本: {len(pos)} 对")
    print(f"      负样本: {len(neg)} 对")

    print()
    print(f"  ── 正样本统计 ──")
    print(pos[["dt", "ds", "dv", "dlane", "gap_speed"]].describe().round(2).to_string())
    print()
    print(f"  ── 负样本统计 ──")
    print(neg[["dt", "ds", "dv", "dlane", "gap_speed"]].describe().round(2).to_string())

    print()
    print("=" * 65)
    print("  [3] 最优阈值搜索 (ROC / Youden Index)...")
    print("=" * 65)
    results = analyze_thresholds(pairs)

    print()
    print(f"  {'Feature':<20} {'Threshold':>10} {'TPR':>8} {'FPR':>8} {'Youden':>8} {'AUC':>8}")
    print(f"  {'─'*20} {'─'*10} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")
    for _, r in results.iterrows():
        print(
            f"  {r['display_name']:<20} {r['threshold']:>10.3f} {r['tpr']:>8.4f} "
            f"{r['fpr']:>8.4f} {r['youden']:>8.4f} {r['auc']:>8.4f}"
        )

    print()
    print("=" * 65)
    print("  [4] 建议的硬阈值规则")
    print("=" * 65)
    print()
    print("  ┌──────────────────────────────┬───────────┬──────────┐")
    print("  │ 规则                         │ 阈值       │ AUC      │")
    print("  ├──────────────────────────────┼───────────┼──────────┤")
    for _, r in results.iterrows():
        print(
            f"  │ {r['display_name']:<28} │ {r['threshold']:>9.3f} │ {r['auc']:>7.4f} │"
        )
    print("  └──────────────────────────────┴───────────┴──────────┘")

    # Composite filter: if ALL features pass their thresholds
    best = {r["feature"]: r["threshold"] for _, r in results.iterrows()}
    mask = (
        (pairs["dt"] <= best["dt"])
        & (pairs["ds"] <= best["ds"])
        & (pairs["dv"] <= best["dv"])
        & (pairs["dlane"] <= best["dlane"])
        & (pairs["gap_speed"] <= best["gap_speed"])
    )
    filtered = pairs[mask]
    tp = len(filtered[filtered["label"] == 1])
    fp = len(filtered[filtered["label"] == 0])
    fn = len(pos) - tp
    tn = len(neg) - fp

    print()
    print(f"  ── Composite filter (ALL thresholds)  ──")
    print(f"         TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    if (tp + fn) > 0:
        print(f"         TPR (recall) = {tp/(tp+fn):.4f}")
    if (tp + fp) > 0:
        print(f"         Precision   = {tp/(tp+fp):.4f}")
    print()
    print("  Done.")


if __name__ == "__main__":
    main()
