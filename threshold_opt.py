"""
基于真实数据的阈值搜索验证
==========================
从 DB 读取长轨迹 → 人工剪断生成正样本 → 跨车混搭生成负样本
→ ROC / Youden Index → 各特征最优硬阈值
"""

from __future__ import annotations

import math
import random
import sqlite3
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc


def load_long_tracks(
    conn: sqlite3.Connection,
    dataset_id: str,
    direction: int = 1,
    min_points: int = 100,
    max_tracks: int = 200,
) -> Dict[str, pd.DataFrame]:
    """从真实 DB 读取长轨迹（按点数降序取前 *max_tracks* 条）。"""
    cur = conn.execute(
        """SELECT track_id, point_count FROM tracks
           WHERE dataset_id = ? AND direction = ? AND point_count >= ?
           ORDER BY point_count DESC LIMIT ?""",
        (dataset_id, direction, min_points, max_tracks),
    )
    track_ids = [r[0] for r in cur.fetchall()]

    result = {}
    for tid in track_ids:
        rows = conn.execute(
            """SELECT time_ms, mileage, speed, lane FROM fiber_points
               WHERE track_id = ? AND dataset_id = ?
               ORDER BY time_ms ASC""",
            (tid, dataset_id),
        ).fetchall()
        if len(rows) < min_points:
            continue
        df = pd.DataFrame(rows, columns=["time_ms", "mileage", "speed", "lane"])
        df["track_id"] = tid
        result[tid] = df
    return result


def _shred_track(
    df: pd.DataFrame,
    gap_range: Tuple[float, float] = (10.0, 30.0),
) -> List[Tuple[pd.DataFrame, pd.DataFrame, dict]]:
    """切分一条完整轨迹，返回正样本对列表。"""
    total_t = df["time_ms"].iloc[-1]
    total_t_s = total_t - df["time_ms"].iloc[0]
    if total_t_s < 40000:
        return []  # 太短不切

    results = []
    n_cuts = np.random.randint(1, 3)
    cut_centers = []
    for _ in range(n_cuts):
        for __ in range(30):
            c = np.random.uniform(total_t * 0.2, total_t * 0.8)
            if all(abs(c - cc) > 35000 for cc in cut_centers):
                cut_centers.append(c)
                break
    cut_centers.sort()

    prev_end_idx = 0
    for cc in cut_centers:
        gap_dur_ms = np.random.uniform(*gap_range) * 1000.0
        gap_start = cc - gap_dur_ms / 2
        gap_end = cc + gap_dur_ms / 2
        mask = (df["time_ms"] >= df["time_ms"].iloc[prev_end_idx]) & (df["time_ms"] < gap_start)
        idx = np.where(mask)[0]
        if len(idx) < 10:
            continue
        before = df.iloc[idx].copy().reset_index(drop=True)
        prev_end_idx = int(np.searchsorted(df["time_ms"], gap_end, side="left"))

    # 最后一段
    idx = np.where(df["time_ms"] >= df["time_ms"].iloc[prev_end_idx])[0]
    if len(idx) >= 10:
        after = df.iloc[idx].copy().reset_index(drop=True)
        if len(before) >= 10 and len(after) >= 10:
            info = {
                "track_id": df["track_id"].iloc[0],
                "end_of_A": {
                    "t": before["time_ms"].iloc[-1],
                    "m": before["mileage"].iloc[-1],
                    "v": before["speed"].iloc[-1],
                    "lane": int(before["lane"].iloc[-1]),
                },
                "start_of_B": {
                    "t": after["time_ms"].iloc[0],
                    "m": after["mileage"].iloc[0],
                    "v": after["speed"].iloc[0],
                    "lane": int(after["lane"].iloc[0]),
                },
            }
            results.append((before, after, info))
    return results


def build_pair_dataset(
    track_dfs: Dict[str, pd.DataFrame],
    positive_per_track: int = 2,
    negative_ratio: float = 2.0,
    seed: int = 42,
) -> pd.DataFrame:
    """构建正负样本对的 DataFrame。"""
    np.random.seed(seed)
    random.seed(seed)

    rows = []
    track_ids = list(track_dfs.keys())

    # ── 正样本 ──
    for tid in track_ids:
        for _ in range(positive_per_track):
            shredded = _shred_track(track_dfs[tid])
            if not shredded:
                continue
            _, _, info = shredded[0]
            rows.append({
                "tid_a": info["track_id"],
                "tid_b": info["track_id"],
                "dt": (info["start_of_B"]["t"] - info["end_of_A"]["t"]) / 1000.0,
                "ds": info["start_of_B"]["m"] - info["end_of_A"]["m"],
                "dv": abs(info["start_of_B"]["v"] - info["end_of_A"]["v"]),
                "dlane": abs(info["start_of_B"]["lane"] - info["end_of_A"]["lane"]),
                "label": 1,
            })

    # ── 负样本 ──
    n_pos = len(rows)
    n_neg = int(n_pos * negative_ratio)
    neg_attempts = 0
    while len(rows) - n_pos < n_neg and neg_attempts < n_neg * 20:
        neg_attempts += 1
        i, j = random.sample(range(len(track_ids)), 2)
        df_a, df_b = track_dfs[track_ids[i]], track_dfs[track_ids[j]]
        if len(df_a) < 10 or len(df_b) < 10:
            continue
        end_a = df_a.iloc[-1]
        start_b = df_b.iloc[0]
        rows.append({
            "tid_a": df_a["track_id"].iloc[0],
            "tid_b": df_b["track_id"].iloc[0],
            "dt": (start_b["time_ms"] - end_a["time_ms"]) / 1000.0,
            "ds": start_b["mileage"] - end_a["mileage"],
            "dv": abs(start_b["speed"] - end_a["speed"]),
            "dlane": abs(int(start_b["lane"]) - int(end_a["lane"])),
            "label": 0,
        })

    return pd.DataFrame(rows)


def find_optimal_threshold(
    y_true: np.ndarray, y_score: np.ndarray, direction: str = "less",
) -> dict:
    """Youden Index 最优阈值搜索。"""
    if direction == "less":
        y_score_roc = -y_score
    else:
        y_score_roc = y_score
    fpr, tpr, thresholds = roc_curve(y_true, y_score_roc)
    roc_auc = auc(fpr, tpr)
    youden = tpr - fpr
    best_idx = np.argmax(youden)
    opt_th = -thresholds[best_idx] if direction == "less" else thresholds[best_idx]
    return {
        "threshold": opt_th,
        "tpr": tpr[best_idx],
        "fpr": fpr[best_idx],
        "youden": youden[best_idx],
        "auc": roc_auc,
    }


def run_threshold_analysis(
    conn: sqlite3.Connection,
    dataset_id: str,
    direction: int = 1,
) -> pd.DataFrame:
    """从真实 DB 读取数据 → 构建正负样本 → 搜索最优阈值。"""
    print("  [threshold] 加载长轨迹...")
    tracks = load_long_tracks(conn, dataset_id, direction, min_points=100, max_tracks=100)
    print(f"  [threshold] 加载 {len(tracks)} 条轨迹")

    print("  [threshold] 构建正负样本对...")
    pairs = build_pair_dataset(tracks, positive_per_track=2, negative_ratio=2.0)
    pos = pairs[pairs["label"] == 1]
    neg = pairs[pairs["label"] == 0]
    print(f"  [threshold] 正样本={len(pos)}, 负样本={len(neg)}")

    configs = [
        ("dt", "less", "Δt (s) — 时间差"),
        ("ds", "less", "Δs (m) — 里程差"),
        ("dv", "less", "|Δv| (km/h) — 速度跳变"),
        ("dlane", "less", "|Δlane| — 车道差"),
    ]

    results = []
    for col, direction_name, display in configs:
        xs = pairs[col].values.astype(float)
        valid = ~np.isnan(xs) & ~np.isinf(xs)
        if valid.sum() < 10:
            continue
        info = find_optimal_threshold(pairs["label"].values[valid], xs[valid], direction=direction_name)
        info["feature"] = col
        info["display_name"] = display
        results.append(info)

    return pd.DataFrame(results)
