"""
端到端拼接流水线
=================
读取轨迹片段 → 执行拼接 → 计算特征吻合度 → 输出评测 JSON → 前端可视化 + 人工校对
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# ── 复用 stitching 模块 ─────────────────────────────────────────────
from trajectory_stitching import (
    TrajectoryPoint,
    TrajectorySegment,
    spatiotemporal_filter,
    fusion_score,
    extract_kinematic_features,
    extract_deep_features,
    stitch_trajectories,
)

# ── 特征评分归一化阈值（来自 threshold_validation.py 的 Youden Index 结果）──
THRESHOLD_DT = 30.0      # 秒
THRESHOLD_DS = 650.0     # 米
THRESHOLD_DV = 6.0       # km/h
THRESHOLD_DLANE = 0.5    # 车道差（硬阈值选 0，这里用 sigmoid 软化）

FRONTEND_DATA_DIR = Path(__file__).resolve().parent / "frontend" / "data"


def _score_component(value: float, threshold: float, scale: float = 1.0) -> float:
    """将原始差值映射到 [0,1] 评分，值越小评分越高。
    使用 exp(-value/threshold) 将硬阈值软化，输出连续分。
    """
    if threshold <= 0:
        return 1.0 if value == 0 else 0.0
    return float(np.exp(-value / (threshold * scale)))


def compute_pair_scores(
    seg_a: TrajectorySegment, seg_b: TrajectorySegment
) -> Dict[str, float]:
    """计算 A→B 拼接对的 5 维特征吻合度（用于雷达图）"""
    ka = extract_kinematic_features(seg_a)
    kb = extract_kinematic_features(seg_b)
    ea = extract_deep_features(seg_a)
    eb = extract_deep_features(seg_b)

    dt = seg_b.start_time - seg_a.end_time
    ds = seg_b.start_mileage - seg_a.end_mileage
    dv = abs(ka.end_speed - kb.avg_speed)
    dlane = abs(seg_a.end_lane - seg_b.start_lane)

    # 余弦相似度
    deep_sim = float(
        np.dot(ea, eb) / (np.linalg.norm(ea) * np.linalg.norm(eb) + 1e-12)
    )

    scores = {
        "dt": round(min(1.0, _score_component(dt, THRESHOLD_DT, 0.8)), 4),
        "ds": round(min(1.0, _score_component(ds, THRESHOLD_DS)), 4),
        "dv": round(min(1.0, _score_component(dv, THRESHOLD_DV)), 4),
        "dlane": round(min(1.0, _score_component(dlane, THRESHOLD_DLANE)), 4),
        "deepSim": round(min(1.0, max(0.0, deep_sim)), 4),
    }
    raw = {
        "dt_raw": round(float(dt), 3),
        "ds_raw": round(float(ds), 3),
        "dv_raw": round(float(dv), 3),
        "dlane_raw": int(dlane),
        "deepSim_raw": round(float(deep_sim), 4),
    }
    return {**scores, **raw}


def _segment_to_dict(seg: TrajectorySegment, idx: int) -> dict:
    return {
        "segIndex": int(idx),
        "points": [
            {"t": float(p.timestamp), "m": float(p.mileage),
             "v": float(p.speed), "lane": int(p.lane)}
            for p in seg.points
        ],
        "summary": {
            "startTime": float(seg.start_time),
            "endTime": float(seg.end_time),
            "startMileage": float(seg.start_mileage),
            "endMileage": float(seg.end_mileage),
            "avgSpeed": round(float(seg.avg_speed), 2),
            "laneChangeRate": round(float(seg.lane_change_rate), 4),
        },
    }


def build_review_data(
    segments: List[TrajectorySegment],
    chains: List[List[int]],
) -> dict:
    """将拼接结果序列化为前端评测 JSON。"""
    groups: List[dict] = []
    unanchored_indices = set(range(len(segments)))
    used: set = set()

    for chain in chains:
        group_segments: List[dict] = []
        gaps: List[dict] = []
        for i, seg_idx in enumerate(chain):
            group_segments.append(_segment_to_dict(segments[seg_idx], seg_idx))
            used.add(seg_idx)

            if i > 0:
                prev_idx = chain[i - 1]
                a, b = segments[prev_idx], segments[seg_idx]
                pair_scores = compute_pair_scores(a, b)
                gaps.append({
                    "fromSeg": prev_idx,
                    "toSeg": seg_idx,
                    **pair_scores,
                })

        groups.append({
            "groupId": f"auto_group_{len(groups) + 1}",
            "segments": group_segments,
            "gaps": gaps,
            "stitched": len(gaps) > 0,
            "manual": False,
        })

    # 未拼接的孤立段也列出
    for idx in sorted(unanchored_indices - used):
        seg = segments[idx]
        groups.append({
            "groupId": f"auto_group_{len(groups) + 1}",
            "segments": [_segment_to_dict(seg, idx)],
            "gaps": [],
            "stitched": False,
            "manual": False,
        })

    # ── 潜在可拼接候选（未在同一组但可通过时空粗筛的对）──
    candidates: List[dict] = []
    n = len(segments)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if not spatiotemporal_filter(segments[i], segments[j]):
                continue
            # 跳过已拼在同一组的
            already_stitched = any(
                i in chain and j in chain for chain in chains
            )
            if already_stitched:
                continue
            pair_scores = compute_pair_scores(segments[i], segments[j])
            candidates.append({
                "fromSeg": int(i),
                "toSeg": int(j),
                **pair_scores,
            })

    # 候选按总评分排序
    for c in candidates:
        c["totalScore"] = round(
            c["dt"] * 0.15
            + c["ds"] * 0.15
            + c["dv"] * 0.25
            + c["dlane"] * 0.20
            + c["deepSim"] * 0.25,
            4,
        )
    candidates.sort(key=lambda c: -c["totalScore"])

    return {
        "groups": groups,
        "candidates": candidates[:50],  # 最多保留前 50 个候选
        "meta": {
            "nSegments": n,
            "nGroups": len(groups),
            "nCandidates": len(candidates),
        },
    }


# ═══════════════════════════════════════════════════════════════════
#  数据源适配器（支持 JSON / JSONL / 合成数据）
# ═══════════════════════════════════════════════════════════════════

def _read_jsonl(path: Path) -> List[TrajectorySegment]:
    """从 Tr_fiber.jsonl 格式读取所有 fragments 并转为 TrajectorySegment。"""
    from collections import defaultdict
    raw: dict[str, list] = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            t_frame = float(obj["TIME"])
            for p in obj.get("TDATA", []):
                tid = str(p["ID"])
                raw[tid].append((t_frame, p))

    segments: List[TrajectorySegment] = []
    for tid, recs in raw.items():
        recs.sort(key=lambda r: r[0])
        points: List[TrajectoryPoint] = []
        for t_frame, p in recs:
            points.append(TrajectoryPoint(
                timestamp=t_frame / 1000.0,      # ms → s
                mileage=float(p.get("Tpointno", 0)),
                speed=float(p.get("Speed", 0)),
                lane=int(p.get("Wayno", 1)),
            ))
        if len(points) > 3:
            segments.append(TrajectorySegment(points=points))
    return segments


def _read_json(path: Path) -> List[TrajectorySegment]:
    """从 JSON 文件读取（兼容 preprocess.py 的输出格式）。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    segments: List[TrajectorySegment] = []
    if isinstance(data, dict):
        for traj_id, points_list in data.items():
            pts = []
            for p in points_list:
                pts.append(TrajectoryPoint(
                    timestamp=float(p.get("TIME", 0)),
                    mileage=float(p.get("Tpointno", 0)),
                    speed=float(p.get("Speed", 0)),
                    lane=int(p.get("Wayno", 1)),
                ))
            if len(pts) > 3:
                segments.append(TrajectorySegment(points=pts))
    return segments


def load_segments(source: str | Path | None = None) -> List[TrajectorySegment]:
    """自动检测数据源并加载 trajectory segments。"""
    if source is None:
        # 尝试几个已知路径
        candidates = [
            Path("Tr_fiber.jsonl"),
            Path("做特征向量") / "fiber_subset_5trajectories.json",
        ]
        for c in candidates:
            if c.exists():
                source = c
                break
    if source:
        p = Path(source)
        if p.suffix == ".jsonl":
            return _read_jsonl(p)
        elif p.suffix == ".json":
            return _read_json(p)

    # 无数据源 → 生成合成数据用于演示
    print("  [pipeline] 未找到真实数据文件，生成 6 条合成轨迹用于演示...")
    return _generate_synthetic_segments(6)


def _generate_one_track(n_points: int, base_speed: float,
                        dt_mean: float = 1.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """生成一条完整轨迹的 ts / ms / speeds / lanes 数组。"""
    ts = np.cumsum(np.abs(np.random.randn(n_points) * 0.3 + dt_mean))
    ts -= ts[0]
    speeds = base_speed + 5 * np.sin(2 * np.pi * ts / 50) + np.random.randn(n_points) * 0.5
    speeds = np.clip(speeds, 5, 120)
    lanes = np.ones(n_points, dtype=int)
    for k in range(1, n_points):
        lanes[k] = lanes[k - 1]
        if np.random.rand() < 0.02:
            lanes[k] = max(1, min(4, lanes[k] + np.random.choice([-1, 1])))
    ms = np.zeros_like(ts)
    for k in range(1, n_points):
        dt = ts[k] - ts[k - 1]
        v_avg = 0.5 * (speeds[k - 1] + speeds[k]) / 3.6
        ms[k] = ms[k - 1] + v_avg * dt
    return ts, ms, speeds, lanes


def _generate_synthetic_segments(n_vehicles: int = 6) -> List[TrajectorySegment]:
    """生成混合数据：部分同车剪断片段 + 部分干扰车。

    场景：
      - 车辆 A: 长轨迹剪成 3 段（A1, A2, A3），gaps ~15-25s → 应被拼接
      - 车辆 B: 长轨迹剪成 2 段（B1, B2），gaps ~15-25s → 应被拼接
      - 车辆 C, D, E, F: 每辆一条完整短轨迹 → 干扰项（孤立）
    """
    random.seed(42)
    np.random.seed(42)

    segs: List[TrajectorySegment] = []

    def _shred_and_append(ts, ms, speeds, lanes, gap_range=(15, 25)):
        """在一条完整轨迹上随机剪 1-2 个 gap，生成多个 fragment。"""
        total_t = ts[-1]
        cut_centers = []
        n_cuts = random.randint(1, 2)
        for _ in range(n_cuts):
            for __ in range(30):
                c = random.uniform(total_t * 0.2, total_t * 0.8)
                if all(abs(c - cc) > 40 for cc in cut_centers):
                    cut_centers.append(c)
                    break
        cut_centers.sort()

        prev_end = 0
        for cc in cut_centers:
            gap_dur = random.uniform(*gap_range)
            gap_start = cc - gap_dur / 2
            gap_end = cc + gap_dur / 2
            mask = (ts >= ts[prev_end]) & (ts < gap_start)
            idx = np.where(mask)[0]
            if len(idx) < 5:
                continue
            pts = [TrajectoryPoint(timestamp=float(ts[k]), mileage=float(ms[k]),
                                   speed=float(speeds[k]), lane=int(lanes[k]))
                   for k in idx]
            segs.append(TrajectorySegment(points=pts))
            prev_end = int(np.searchsorted(ts, gap_end, side="left"))
        # 最后一段
        idx = np.where(ts >= ts[prev_end])[0]
        if len(idx) >= 5:
            pts = [TrajectoryPoint(timestamp=float(ts[k]), mileage=float(ms[k]),
                                   speed=float(speeds[k]), lane=int(lanes[k]))
                   for k in idx]
            segs.append(TrajectorySegment(points=pts))

    # ── 车辆 A: 1 条长轨迹 → 剪成 3 段 ──
    ts, ms, speeds, lanes = _generate_one_track(120, 50.0)
    _shred_and_append(ts, ms, speeds, lanes, gap_range=(15, 25))
    # ── 车辆 B: 1 条长轨迹 → 剪成 2 段 ──
    ts, ms, speeds, lanes = _generate_one_track(80, 65.0)
    _shred_and_append(ts, ms, speeds, lanes, gap_range=(18, 22))
    # ── 干扰车辆 C~F: 完整短轨迹 ──
    for bs in [35.0, 80.0, 45.0, 55.0]:
        ts, ms, speeds, lanes = _generate_one_track(random.randint(20, 35), bs)
        pts = [TrajectoryPoint(timestamp=float(t), mileage=float(m),
                               speed=float(v), lane=int(l))
               for t, m, v, l in zip(ts, ms, speeds, lanes)]
        segs.append(TrajectorySegment(points=pts))

    # shuffle so segments aren't ordered by vehicle
    random.shuffle(segs)
    return segs


# ═══════════════════════════════════════════════════════════════════
#  保存 & 主入口
# ═══════════════════════════════════════════════════════════════════

def _convert(obj: Any) -> Any:
    """递归将 numpy 类型转为 Python 原生类型，确保 JSON 序列化。"""
    if isinstance(obj, dict):
        return {k: _convert(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert(v) for v in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return _convert(obj.tolist())
    return obj


def save_review_data(review: dict) -> Path:
    """写入 frontend/data/stitch_review_data.json"""
    FRONTEND_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = FRONTEND_DATA_DIR / "stitch_review_data.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(_convert(review), f, ensure_ascii=False, indent=2)
    return out


def run_pipeline(source: str | Path | None = None) -> dict:
    """全自动拼接 + 评分 + 评测 JSON 输出。"""
    print("=" * 55)
    print("  轨迹拼接评测流水线")
    print("=" * 55)

    print("\n  [1] 加载轨迹片段...")
    segments = load_segments(source)
    print(f"      加载 {len(segments)} 个片段")

    print("\n  [2] 执行自动拼接...")
    chains = stitch_trajectories(segments)
    for idx, chain in enumerate(chains):
        names = " → ".join(f"Seg{s}" for s in chain)
        print(f"      Chain {idx}: [{names}]")

    print("\n  [3] 计算特征吻合度 & 构建评测 JSON...")
    review = build_review_data(segments, chains)

    out_path = save_review_data(review)
    print(f"      已保存 → {out_path}")

    meta = review["meta"]
    print(f"\n  ── 汇总 ──")
    print(f"      总片段数  : {meta['nSegments']}")
    print(f"      拼接组数  : {meta['nGroups']}")
    print(f"      可拼接候选: {meta['nCandidates']}")
    stitched = sum(1 for g in review["groups"] if g["stitched"])
    print(f"      已拼接组  : {stitched}")
    print(f"      孤立段组  : {meta['nGroups'] - stitched}")

    # 打印每个组的特征吻合度
    print(f"\n  ── 各组特征吻合度 (雷达图 5 维) ──")
    for g in review["groups"]:
        if not g["gaps"]:
            continue
        seg_names = "→".join(str(s["segIndex"]) for s in g["segments"])
        print(f"\n      {g['groupId']}  [{seg_names}]")
        for gap in g["gaps"]:
            print(
                f"        Seg{gap['fromSeg']}→Seg{gap['toSeg']}:  "
                f"Δt={gap['dt']:.3f}  Δs={gap['ds']:.3f}  "
                f"|Δv|={gap['dv']:.3f}  |Δlane|={gap['dlane']:.3f}  "
                f"Deep={gap['deepSim']:.3f}"
            )

    print("\n  Done.")
    return review


if __name__ == "__main__":
    run_pipeline()
