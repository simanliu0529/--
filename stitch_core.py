from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# ── 硬约束阈值 ──
MAX_DT_S = 300.0
MAX_DV_KMH = 30.0
MIN_GAP_S = 1.0
MAX_GAP_SPEED = 130.0

# ── 软评分阈值 ──
THRESHOLD_DT = 15.0
THRESHOLD_DS = 400.0
THRESHOLD_DV = 5.0
THRESHOLD_DLANE = 0.5

_SCORE_THRESHOLD = 0.40


# ═══════════════════════════════════════════════════════════════════════
#  1. TrajectoryStitcher — 高质量拼接（裁切 + 插值 + 合并）
# ═══════════════════════════════════════════════════════════════════════

class TrajectoryStitcher:
    """将两段时空有序的轨迹拼接为一条连续、密集、运动学合理的轨迹。

    Parameters
    ----------
    max_time_gap_s : float
        允许的最大时间空缺（秒）。超出此值则拒绝拼接。
    max_mileage_gap_m : float
        允许的最大里程空缺（米）。超出此值则拒绝拼接。
    max_overlap_s : float
        允许的最大时间重叠（秒）。超出此值则拒绝拼接。
    interpolate_step_ms : int
        插值点的时间步长（毫秒）。
    """

    def __init__(
        self,
        max_time_gap_s: float = 30.0,
        max_mileage_gap_m: float = 800.0,
        max_overlap_s: float = 5.0,
        interpolate_step_ms: int = 1000,
    ):
        self._max_dt = max_time_gap_s
        self._max_dm = max_mileage_gap_m
        self._max_overlap = max_overlap_s
        self._step = interpolate_step_ms

    # ── 3-stage pipeline ──────────────────────────────────────────────

    def stitch(
        self,
        df_a: pd.DataFrame,
        df_b: pd.DataFrame,
    ) -> Optional[pd.DataFrame]:
        """执行三段式拼接，失败返回 None。"""
        t_end_a = df_a["time_ms"].iloc[-1]
        t_start_b = df_b["time_ms"].iloc[0]
        dt_s = (t_start_b - t_end_a) / 1000.0

        # Stage 1: 重叠处理
        if dt_s < 0:
            df_a, df_b = self._trim_overlap(df_a, df_b)
            if df_a is None or df_b is None:
                return None
            t_end_a = df_a["time_ms"].iloc[-1]
            t_start_b = df_b["time_ms"].iloc[0]
            dt_s = (t_start_b - t_end_a) / 1000.0

        # Stage 2: 硬约束检查
        ok, reason = self._check_hard_limits(df_a, df_b, dt_s)
        if not ok:
            return None

        # Stage 3: 空隙插值 + 合并
        merged = self._merge_with_interpolation(df_a, df_b, dt_s)
        return merged

    # ── Stage 1: 重叠裁切 ────────────────────────────────────────────

    def _trim_overlap(
        self,
        df_a: pd.DataFrame,
        df_b: pd.DataFrame,
    ) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        t_end_a = df_a["time_ms"].iloc[-1]
        t_start_b = df_b["time_ms"].iloc[0]
        overlap_ms = t_end_a - t_start_b
        overlap_s = overlap_ms / 1000.0

        if overlap_s > self._max_overlap:
            return None, None

        # 裁切策略：切除 A 尾部中时间 ≥ t_start_b 的点；
        # 若全部切除则切除 B 头部中时间 ≤ t_end_a 的点
        mask_a = df_a["time_ms"] < t_start_b
        if mask_a.any():
            df_a = df_a[mask_a].copy()
        else:
            mask_b = df_b["time_ms"] > t_end_a
            if mask_b.any():
                df_b = df_b[mask_b].copy()
            else:
                return None, None

        # 裁切后任一段为空 → 失败
        if len(df_a) < 2 or len(df_b) < 2:
            return None, None

        return df_a, df_b

    # ── Stage 2: 硬约束 ──────────────────────────────────────────────

    def _check_hard_limits(
        self,
        df_a: pd.DataFrame,
        df_b: pd.DataFrame,
        dt_s: float,
    ) -> Tuple[bool, str]:
        if dt_s < MIN_GAP_S:
            return False, "dt too small"
        if dt_s > self._max_dt:
            return False, "dt exceeds max_time_gap"

        m_end_a = df_a["mileage"].iloc[-1]
        m_start_b = df_b["mileage"].iloc[0]
        dm = m_start_b - m_end_a
        if dm <= -10.0:
            return False, "negative mileage gap"
        if dm > self._max_dm:
            return False, "dm exceeds max_mileage_gap"

        v_end_a = df_a["speed"].iloc[-1]
        v_start_b = df_b["speed"].iloc[0]
        if abs(v_start_b - v_end_a) > MAX_DV_KMH:
            return False, "speed jump too large"

        gap_speed = abs(dm) / max(dt_s, 1e-6) / 1000.0 * 3600.0
        if gap_speed > MAX_GAP_SPEED:
            return False, "gap speed exceeds limit"

        return True, "ok"

    # ── Stage 3: 插值 + 合并 ─────────────────────────────────────────

    def _interpolate(self, p_last: dict, p_first: dict) -> pd.DataFrame:
        """在 A 末点与 B 始点之间按匀速率插值。"""
        dt_ms = p_first["t_ms"] - p_last["t_ms"]
        if dt_ms <= 0:
            return pd.DataFrame(columns=["time_ms", "mileage", "speed", "lane", "is_interpolated"])

        dm = p_first["mileage"] - p_last["mileage"]
        steps = int(dt_ms // self._step)
        if steps < 1:
            return pd.DataFrame(columns=["time_ms", "mileage", "speed", "lane", "is_interpolated"])

        v_avg = dm / (dt_ms / 1000.0) / 1000.0 * 3600.0  # km/h

        rows = []
        for i in range(1, steps + 1):
            ratio = (i * self._step) / dt_ms
            rows.append({
                "time_ms": int(p_last["t_ms"] + i * self._step),
                "mileage": p_last["mileage"] + dm * ratio,
                "speed": round(v_avg, 2),
                "lane": int(round((p_last["lane"] + p_first["lane"]) / 2.0)),
                "is_interpolated": True,
            })
        return pd.DataFrame(rows)

    def _merge_with_interpolation(
        self,
        df_a: pd.DataFrame,
        df_b: pd.DataFrame,
        dt_s: float,
    ) -> pd.DataFrame:
        parts_a = df_a[["time_ms", "mileage", "speed", "lane"]].copy()
        parts_a["is_interpolated"] = False
        parts_b = df_b[["time_ms", "mileage", "speed", "lane"]].copy()
        parts_b["is_interpolated"] = False

        if dt_s <= 0:
            merged = pd.concat([parts_a, parts_b], ignore_index=True)
        else:
            last_a = {
                "t_ms": int(parts_a["time_ms"].iloc[-1]),
                "mileage": parts_a["mileage"].iloc[-1],
                "lane": parts_a["lane"].iloc[-1],
            }
            first_b = {
                "t_ms": int(parts_b["time_ms"].iloc[0]),
                "mileage": parts_b["mileage"].iloc[0],
                "lane": parts_b["lane"].iloc[0],
            }
            interp = self._interpolate(last_a, first_b)
            merged = pd.concat([parts_a, interp, parts_b], ignore_index=True)

        merged.sort_values("time_ms", inplace=True)
        merged.reset_index(drop=True, inplace=True)
        return merged


# ═══════════════════════════════════════════════════════════════════════
#  2. 粗筛（原有，保持兼容）
# ═══════════════════════════════════════════════════════════════════════

def spatiotemporal_filter(
    t_end_a: float, m_end_a: float, v_end_a: float,
    t_start_b: float, m_start_b: float, v_start_b: float,
) -> bool:
    dt_s = (t_start_b - t_end_a) / 1000.0
    if dt_s < MIN_GAP_S or dt_s > MAX_DT_S:
        return False
    dm = m_start_b - m_end_a
    if dm <= -10.0:
        return False
    dv = abs(v_start_b - v_end_a)
    if dv > MAX_DV_KMH:
        return False
    gap_speed = abs(dm) / max(abs(dt_s), 1e-6) / 1000.0 * 3600.0
    return gap_speed <= MAX_GAP_SPEED


# ═══════════════════════════════════════════════════════════════════════
#  3. 特征提取
# ═══════════════════════════════════════════════════════════════════════

def extract_endpoints(df: pd.DataFrame) -> dict:
    first = df.iloc[0]
    last = df.iloc[-1]
    return {
        "track_id": df["track_id"].iloc[0],
        "t_start_ms": first["time_ms"],
        "t_end_ms": last["time_ms"],
        "m_start": first["mileage"],
        "m_end": last["mileage"],
        "v_start": first["speed"],
        "v_end": last["speed"],
        "lane_start": int(first["lane"]),
        "lane_end": int(last["lane"]),
        "avg_speed": df["speed"].mean(),
        "speed_std": float(df["speed"].std()),
        "lane_change_rate": _lane_change_rate(df),
        "point_count": len(df),
    }


def _lane_change_rate(df: pd.DataFrame) -> float:
    lanes = df["lane"].values
    if len(lanes) < 2:
        return 0.0
    changes = np.sum(lanes[1:] != lanes[:-1])
    dt = (df["time_ms"].iloc[-1] - df["time_ms"].iloc[0]) / 1000.0
    return changes / dt if dt > 0 else 0.0


# ======================== Mock Deep Feature ============================
def extract_deep_features(df: pd.DataFrame) -> np.ndarray:
    seed = int(df["speed"].mean() * 100 + df["speed"].std() * 10) % (2 ** 16)
    rng = np.random.RandomState(seed)
    base = rng.randn(128).astype(np.float64)
    speed_bias = np.full(128, df["speed"].mean() / 100.0)
    vec = base + speed_bias
    return vec / (np.linalg.norm(vec) + 1e-12)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
# ========================================================================


# ═══════════════════════════════════════════════════════════════════════
#  4. 融合打分
# ═══════════════════════════════════════════════════════════════════════

def compute_fusion_score(ep_a: dict, ep_b: dict) -> Dict[str, Any]:
    dt = (ep_b["t_start_ms"] - ep_a["t_end_ms"]) / 1000.0
    ds = ep_b["m_start"] - ep_a["m_end"]
    dv = abs(ep_b["v_start"] - ep_a["v_end"])
    dlane = abs(ep_b["lane_start"] - ep_a["lane_end"])
    lcr_diff = abs(ep_b["lane_change_rate"] - ep_a["lane_change_rate"])

    def _norm(v, t):
        return float(np.exp(-v / max(t, 1e-6)))

    mileage_raw = _norm(abs(ds), THRESHOLD_DS) if ds >= -5.0 else 0.0

    gap_speed_kmh = abs(ds) / max(dt, 1e-6) / 1000.0 * 3600.0
    avg_v = (ep_a["v_end"] + ep_b["v_start"]) / 2.0
    speed_dev = abs(gap_speed_kmh - avg_v) / max(avg_v, 1.0)

    scores = {
        "timeScore": round(min(1.0, _norm(dt, THRESHOLD_DT)), 4),
        "mileageScore": round(min(1.0, mileage_raw), 4),
        "speedScore": round(min(1.0, _norm(dv, THRESHOLD_DV)), 4),
        "laneScore": round(min(1.0, _norm(float(dlane), THRESHOLD_DLANE)), 4),
        "deepSim": round(cosine_similarity(ep_a.get("_embed"), ep_b.get("_embed")), 4),
    }

    speed_cont = math.exp(-dv / 15.0)
    lcr_score = math.exp(-lcr_diff / 0.3)
    gap_speed_score = math.exp(-speed_dev / 0.5)
    kinematic = 0.4 * speed_cont + 0.3 * lcr_score + 0.3 * gap_speed_score
    fusion = 0.35 * kinematic + 0.65 * scores["deepSim"]

    return {
        **scores,
        "dt_s": round(dt, 3),
        "ds_m": round(ds, 3),
        "dv": round(dv, 3),
        "dlane": dlane,
        "gapSpeed": round(gap_speed_kmh, 2),
        "fusionScore": round(fusion, 4),
    }


# ═══════════════════════════════════════════════════════════════════════
#  5. 链构建 (Hungarian)
# ═══════════════════════════════════════════════════════════════════════

def build_chains(
    track_ids: List[str],
    endpoints: List[dict],
    score_matrix: np.ndarray,
) -> List[List[int]]:
    N = len(track_ids)
    LARGE = 1e9
    M = 2 * N
    cost = np.full((M, M), LARGE, dtype=np.float64)

    for i in range(N):
        for j in range(N):
            if i != j and not np.isnan(score_matrix[i, j]):
                s = score_matrix[i, j]
                if s > _SCORE_THRESHOLD:
                    cost[i, j] = -(s - _SCORE_THRESHOLD)
    for i in range(N):
        cost[i, N + i] = 0.0
    for j in range(N):
        cost[N + j, j] = 0.0
    for i in range(N, M):
        for j in range(N, M):
            cost[i, j] = 0.0

    row_ind, col_ind = linear_sum_assignment(cost)
    succ = {}
    for r, c in zip(row_ind, col_ind):
        if r < N and c < N and r != c:
            succ[r] = c

    indegree = {i: 0 for i in range(N)}
    for p, s in succ.items():
        indegree[s] = indegree.get(s, 0) + 1
    starts = [i for i in range(N) if indegree[i] == 0]

    chains, visited = [], set()
    for s in starts:
        chain = []
        cur = s
        while cur is not None and cur not in visited:
            visited.add(cur)
            chain.append(cur)
            cur = succ.get(cur, None)
        if chain:
            chains.append(chain)
    for i in range(N):
        if i not in visited:
            chains.append([i])
    return chains


# ═══════════════════════════════════════════════════════════════════════
#  6. 主入口
# ═══════════════════════════════════════════════════════════════════════

def run_stitching(
    track_dataframes: Dict[str, pd.DataFrame],
    min_points: int = 50,
    produce_merged: bool = False,
    stitcher: Optional[TrajectoryStitcher] = None,
) -> Tuple[List[dict], List[dict], dict]:
    dfs = {tid: df for tid, df in track_dataframes.items() if len(df) >= min_points}
    if not dfs:
        return [], [], {"nTracks": 0, "nGroups": 0, "nCandidates": 0}

    sorted_ids = sorted(dfs.keys(), key=lambda tid: len(dfs[tid]), reverse=True)
    ordered_ids = sorted_ids

    eps = {tid: extract_endpoints(dfs[tid]) for tid in ordered_ids}
    for tid in ordered_ids:
        eps[tid]["_embed"] = extract_deep_features(dfs[tid])

    ids = ordered_ids
    N = len(ids)
    score_mat = np.full((N, N), np.nan, dtype=np.float64)
    pair_data = np.full((N, N), None, dtype=object)

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            a, b = eps[ids[i]], eps[ids[j]]
            if not spatiotemporal_filter(
                a["t_end_ms"], a["m_end"], a["v_end"],
                b["t_start_ms"], b["m_start"], b["v_start"],
            ):
                continue
            scores = compute_fusion_score(a, b)
            score_mat[i, j] = scores["fusionScore"]
            pair_data[i, j] = scores

    chains_idx = build_chains(ids, [eps[tid] for tid in ids], score_mat)

    _stitcher = stitcher or TrajectoryStitcher()
    groups = []
    all_pairs = []
    used = set()

    for chain in chains_idx:
        if len(chain) == 1:
            tid = ids[chain[0]]
            groups.append({
                "groupId": f"auto_group_{len(groups) + 1}",
                "trackIds": [tid],
                "gaps": [],
                "stitched": False,
                "mergedTrack": None,
            })
            used.add(tid)
            continue

        track_ids_in_chain = [ids[idx] for idx in chain]
        gaps = []
        merged_df = None

        for k in range(len(chain) - 1):
            i, j = chain[k], chain[k + 1]
            pd_info = pair_data[i, j]
            if pd_info is not None:
                gaps.append({
                    "fromTrack": ids[i],
                    "toTrack": ids[j],
                    **pd_info,
                })

        # 用 TrajectoryStitcher 生成连续拼接轨迹
        if produce_merged:
            for k in range(len(chain) - 1):
                tid_a, tid_b = ids[chain[k]], ids[chain[k + 1]]
                df_a = dfs[tid_a]
                df_b = dfs[tid_b]
                seg = _stitcher.stitch(df_a, df_b)
                if seg is not None and len(seg) > 1:
                    merged_df = seg

        groups.append({
            "groupId": f"auto_group_{len(groups) + 1}",
            "trackIds": track_ids_in_chain,
            "gaps": gaps,
            "stitched": len(gaps) > 0,
            "mergedTrack": merged_df.to_dict(orient="records") if merged_df is not None else None,
        })
        for tid in track_ids_in_chain:
            used.add(tid)

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            if pair_data[i, j] is not None:
                already = any(
                    ids[i] in g["trackIds"] and ids[j] in g["trackIds"]
                    for g in groups
                )
                if not already:
                    all_pairs.append({
                        "fromTrack": ids[i],
                        "toTrack": ids[j],
                        **pair_data[i, j],
                    })

    all_pairs.sort(key=lambda x: -x.get("fusionScore", 0))

    meta = {
        "nTracks": len(ids),
        "nGroups": len(groups),
        "nCandidates": len(all_pairs),
        "maxDt": MAX_DT_S,
        "maxDv": MAX_DV_KMH,
        "scoreThreshold": _SCORE_THRESHOLD,
    }
    return groups, all_pairs, meta


# ═══════════════════════════════════════════════════════════════════════
#  7. 测试用例
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("TrajectoryStitcher UnitTest")
    print("=" * 60)

    t0 = 1000000  # 基准时间 ms

    # ── 用例 1: 带空缺（A 与 B 之间缺 15 秒） ──────────────────────────
    print("\n[用例 1] 空缺 15 s ─────────────────")
    a1 = pd.DataFrame({
        "time_ms": [t0, t0 + 2000, t0 + 4000, t0 + 6000],
        "mileage": [1000.0, 1050.0, 1098.0, 1145.0],
        "speed":    [80.0, 82.0, 85.0, 83.0],
        "lane":     [2, 2, 3, 3],
        "track_id": "track_A",
    })
    b1 = pd.DataFrame({
        "time_ms": [t0 + 21000, t0 + 23000, t0 + 25000],
        "mileage": [1500.0, 1548.0, 1595.0],
        "speed":    [81.0, 84.0, 82.0],
        "lane":     [3, 3, 2],
        "track_id": "track_B",
    })

    stitcher = TrajectoryStitcher(max_time_gap_s=30.0, max_mileage_gap_m=800.0)
    merged = stitcher.stitch(a1, b1)
    if merged is not None:
        n_interp = merged["is_interpolated"].sum()
        print(f"  拼接成功: {len(merged)} 点 (含 {n_interp} 个插值点)")
        print(f"  时间范围: {merged['time_ms'].iloc[0]} → {merged['time_ms'].iloc[-1]}")
        print(f"  里程范围: {merged['mileage'].iloc[0]:.1f} → {merged['mileage'].iloc[-1]:.1f}")
        interp_rows = merged[merged["is_interpolated"]]
        if len(interp_rows) > 0:
            print(f"  插值示例 (前 3 行):")
            print(interp_rows[["time_ms", "mileage", "speed"]].head(3).to_string(index=False))
    else:
        print("  拼接失败 (不应失败)")

    # ── 用例 2: 带重叠（B 比 A 早开始 3 秒） ──────────────────────────
    print("\n[用例 2] 重叠 3 s ─────────────────")
    a2 = pd.DataFrame({
        "time_ms": [t0, t0 + 2000, t0 + 4000, t0 + 6000, t0 + 8000],
        "mileage": [1000.0, 1050.0, 1098.0, 1145.0, 1190.0],
        "speed":    [80.0, 82.0, 85.0, 83.0, 81.0],
        "lane":     [2, 2, 3, 3, 3],
        "track_id": "track_A",
    })
    b2 = pd.DataFrame({
        "time_ms": [t0 + 5000, t0 + 7000, t0 + 9000, t0 + 11000],
        "mileage": [1132.0, 1178.0, 1225.0, 1270.0],
        "speed":    [82.0, 80.0, 83.0, 85.0],
        "lane":     [3, 2, 2, 2],
        "track_id": "track_B",
    })

    merged2 = stitcher.stitch(a2, b2)
    if merged2 is not None:
        n_interp = merged2["is_interpolated"].sum()
        print(f"  拼接成功: {len(merged2)} 点 (含 {n_interp} 个插值点)")
        times = merged2["time_ms"].values
        deltas = np.diff(times)
        print(f"  最小时间差: {deltas.min()} ms (全部 >= 0: {bool((deltas >= 0).all())})")
        mileage = merged2["mileage"].values
        m_deltas = np.diff(mileage)
        print(f"  里程单调递增: {bool((m_deltas >= 0).all())}")
    else:
        print("  拼接失败 (不应失败)")

    # ── 用例 3: 超限空缺（dt > 30s）→ 应拒绝 ──────────────────────────
    print("\n[用例 3] 超限空缺 (50 s) → 应拒绝 ──────")
    a3 = pd.DataFrame({
        "time_ms": [t0, t0 + 2000],
        "mileage": [1000.0, 1050.0],
        "speed":    [80.0, 82.0],
        "lane":     [2, 2],
        "track_id": "track_A",
    })
    b3 = pd.DataFrame({
        "time_ms": [t0 + 52000, t0 + 54000],
        "mileage": [2000.0, 2050.0],
        "speed":    [80.0, 82.0],
        "lane":     [2, 2],
        "track_id": "track_B",
    })
    merged3 = stitcher.stitch(a3, b3)
    print(f"  {'已拒绝 (OK)' if merged3 is None else '错误接受 (FAIL)'}")

    # ── 用例 4: 超限重叠（dt < -5s）→ 应拒绝 ──────────────────────────
    print("\n[用例 4] 超限重叠 (10 s) → 应拒绝 ──────")
    a4 = pd.DataFrame({
        "time_ms": [t0, t0 + 2000, t0 + 4000, t0 + 6000, t0 + 8000,
                     t0 + 10000, t0 + 12000, t0 + 14000, t0 + 16000],
        "mileage": [1000.0, 1050.0, 1098.0, 1145.0, 1190.0,
                    1235.0, 1280.0, 1325.0, 1370.0],
        "speed":    [80.0] * 9,
        "lane":     [2] * 9,
        "track_id": "track_A",
    })
    b4 = pd.DataFrame({
        "time_ms": [t0 + 6000, t0 + 8000, t0 + 10000],
        "mileage": [1145.0, 1190.0, 1235.0],
        "speed":    [81.0, 83.0, 82.0],
        "lane":     [2, 2, 3],
        "track_id": "track_B",
    })
    merged4 = stitcher.stitch(a4, b4)
    print(f"  {'已拒绝 (OK)' if merged4 is None else '错误接受 (FAIL)'}")

    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)
