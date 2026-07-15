"""
Broken Trajectory Stitching Algorithm
=====================================
Two-level pipeline:
  1. Spatiotemporal heuristic filter (speed/time constraints)
  2. Fusion matcher: kinematic features + deep embedding similarity
     with Hungarian (linear_sum_assignment) for optimal chain building.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TrajectoryPoint:
    timestamp: float       # seconds (epoch or relative)
    mileage: float         # meters (cumulative odometer)
    speed: float           # km/h
    lane: int              # lane number (1-based)


@dataclass
class TrajectorySegment:
    points: List[TrajectoryPoint] = field(default_factory=list)

    # ── cached properties ──────────────────────────────────────────────
    @property
    def start_time(self) -> float:
        return self.points[0].timestamp

    @property
    def end_time(self) -> float:
        return self.points[-1].timestamp

    @property
    def start_mileage(self) -> float:
        return self.points[0].mileage

    @property
    def end_mileage(self) -> float:
        return self.points[-1].mileage

    @property
    def start_speed(self) -> float:
        return self.points[0].speed

    @property
    def end_speed(self) -> float:
        return self.points[-1].speed

    @property
    def start_lane(self) -> int:
        return self.points[0].lane

    @property
    def end_lane(self) -> int:
        return self.points[-1].lane

    @property
    def avg_speed(self) -> float:
        return np.mean([p.speed for p in self.points]).item()

    @property
    def lane_change_rate(self) -> float:
        """Number of lane changes per second within the segment."""
        if len(self.points) < 2:
            return 0.0
        changes = sum(
            1 for i in range(1, len(self.points))
            if self.points[i].lane != self.points[i - 1].lane
        )
        duration = self.end_time - self.start_time
        return changes / duration if duration > 0 else 0.0

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    def __len__(self) -> int:
        return len(self.points)


# ---------------------------------------------------------------------------
# 1. Spatiotemporal heuristic filter
# ---------------------------------------------------------------------------

def spatiotemporal_filter(
    seg_a: TrajectorySegment,
    seg_b: TrajectorySegment,
    max_overlap: float = 1.0,         # seconds of tolerated overlap
    speed_min: float = 0.0,           # km/h
    speed_max: float = 150.0,         # km/h
) -> bool:
    """Check whether *seg_a* can be immediately followed by *seg_b*.

    Conditions (both must hold):
      ① seg_b 的起点时间 ≥ seg_a 的终点时间 − overlap_tolerance
      ② 端点间平均速度 ∈ [speed_min, speed_max] km/h
    """
    dt = seg_b.start_time - seg_a.end_time
    if dt < -max_overlap:
        return False

    dm = seg_b.start_mileage - seg_a.end_mileage
    if dt <= 0:                     # treat near-zero dt as instantaneous
        gap_speed = abs(dm) / 1e-6  # large → will be caught by limit
    else:
        gap_speed = dm / dt * 3.6   # m/s → km/h

    return speed_min <= gap_speed <= speed_max


# ---------------------------------------------------------------------------
# 2. Feature extraction & fusion scoring
# ---------------------------------------------------------------------------

@dataclass
class KinematicFeatures:
    avg_speed: float
    end_speed: float
    lane_change_rate: float
    end_lane: int


def extract_kinematic_features(seg: TrajectorySegment) -> KinematicFeatures:
    return KinematicFeatures(
        avg_speed=seg.avg_speed,
        end_speed=seg.end_speed,
        lane_change_rate=seg.lane_change_rate,
        end_lane=seg.end_lane,
    )


# ======================== Mock Deep-Feature Interface ========================
# Replace the body below with your actual PyTorch model inference.
# The function should return a normalised 128-D vector per segment.
def extract_deep_features(seg: TrajectorySegment) -> np.ndarray:
    """Return a 128-D unit-normalised embedding for *seg*.

    Mock implementation: segments with similar average speed receive similar
    embeddings.  Replace this with your PyTorch model's forward pass.
    """
    rng = np.random.RandomState(int(seg.avg_speed * 100) % (2 ** 16))
    base = rng.randn(128).astype(np.float64)
    speed_bias = np.full(128, seg.avg_speed / 100.0)
    vec = base + speed_bias
    return vec / (np.linalg.norm(vec) + 1e-12)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
# =============================================================================


def kinematic_score(kin_a: KinematicFeatures, kin_b: KinematicFeatures) -> float:
    """Compute a similarity score ∈ [0, 1] from kinematics.

    Factors:
      - 速度连续性: how well *a*'s end speed matches *b*'s start (avg) speed
      - 车道变化率一致性: absolute difference in lane‑change rates
    """
    # speed continuity (use end_speed of A vs average speed of B)
    speed_diff = abs(kin_a.end_speed - kin_b.avg_speed)
    speed_score = math.exp(-speed_diff / 20.0)          # σ = 20 km/h

    # lane change rate consistency
    lcr_diff = abs(kin_a.lane_change_rate - kin_b.lane_change_rate)
    lcr_score = math.exp(-lcr_diff / 0.5)               # σ = 0.5 Hz

    return 0.6 * speed_score + 0.4 * lcr_score


def fusion_score(
    seg_a: TrajectorySegment,
    seg_b: TrajectorySegment,
    kin_a: Optional[KinematicFeatures] = None,
    kin_b: Optional[KinematicFeatures] = None,
    embed_a: Optional[np.ndarray] = None,
    embed_b: Optional[np.ndarray] = None,
    w_kin: float = 0.5,
    w_deep: float = 0.5,
) -> float:
    """Weighted fusion of kinematics and deep embedding similarity.

    Returns a score in [0, 1] (higher = better match).
    """
    if kin_a is None:
        kin_a = extract_kinematic_features(seg_a)
    if kin_b is None:
        kin_b = extract_kinematic_features(seg_b)
    if embed_a is None:
        embed_a = extract_deep_features(seg_a)
    if embed_b is None:
        embed_b = extract_deep_features(seg_b)

    k_score = kinematic_score(kin_a, kin_b)
    d_sim = max(0.0, cosine_similarity(embed_a, embed_b))   # clamp to [0,1]

    return w_kin * k_score + w_deep * d_sim


# ---------------------------------------------------------------------------
# 3. Chain builder (Hungarian / padded linear_sum_assignment)
# ---------------------------------------------------------------------------

_SCORE_THRESHOLD = 0.30   # minimum fusion score to consider a real edge


def build_trajectory_chains(
    segments: List[TrajectorySegment],
    score_matrix: np.ndarray,         # N×N, score(i→j) ∈ [0,1]; NaN = invalid
) -> List[List[int]]:
    """Build optimal predecessor–successor chains via padded Hungarian.

    Cost design (minimised):
      • real i→j edge  :  -(score − threshold), which is < 0 when
                           score > threshold  → preferred over "no connection".
      • no connection   :   0 (cost of dummy padding).

    Parameters
    ----------
    segments : list of segments (used only for N)
    score_matrix : N×N matrix; entry (i,j) = fusion_score if the
                   spatiotemporal filter passed, else NaN.

    Returns
    -------
    chains : list of lists of segment indices, each in temporal order.
    """
    N = len(segments)
    LARGE = 1e9
    M = 2 * N

    cost = np.full((M, M), LARGE, dtype=np.float64)

    # ── top-left N×N : real predecessor → real successor ──
    for i in range(N):
        for j in range(N):
            if i != j and not np.isnan(score_matrix[i, j]):
                s = score_matrix[i, j]
                if s > _SCORE_THRESHOLD:
                    cost[i, j] = -(s - _SCORE_THRESHOLD)

    # ── top-right N×N : real predecessor → dummy (no successor) ──
    for i in range(N):
        cost[i, N + i] = 0.0

    # ── bottom-left N×N : dummy → real successor (no predecessor) ──
    for j in range(N):
        cost[N + j, j] = 0.0

    # ── bottom-right N×N : dummy → dummy (free filler) ──
    for i in range(N, M):
        for j in range(N, M):
            cost[i, j] = 0.0

    row_ind, col_ind = linear_sum_assignment(cost)

    # ── extract real predecessor → real successor edges ──
    succ: dict[int, int] = {}          # predecessor → successor
    for r, c in zip(row_ind, col_ind):
        if r < N and c < N and r != c:
            succ[r] = c

    # ── trace chains ──
    indegree = {i: 0 for i in range(N)}
    for p, s in succ.items():
        indegree[s] = indegree.get(s, 0) + 1

    starts = [i for i in range(N) if indegree[i] == 0]

    chains: List[List[int]] = []
    visited: set[int] = set()
    for s in starts:
        chain: List[int] = []
        cur = s
        while cur is not None and cur not in visited:
            visited.add(cur)
            chain.append(cur)
            cur = succ.get(cur, None)
        if len(chain) > 0:
            chains.append(chain)

    # ── any remaining isolated segments ──
    for i in range(N):
        if i not in visited:
            chains.append([i])

    return chains


# ---------------------------------------------------------------------------
# 4. Main stitching pipeline
# ---------------------------------------------------------------------------

def stitch_trajectories(
    segments: List[TrajectorySegment],
    spatiotemporal_filter_fn: Callable[
        [TrajectorySegment, TrajectorySegment], bool
    ] = spatiotemporal_filter,
    fusion_score_fn: Callable[
        [TrajectorySegment, TrajectorySegment], float
    ] = fusion_score,
) -> List[List[int]]:
    """Full pipeline: coarse filter → fusion scoring → optimal chain building.

    Parameters
    ----------
    segments : all trajectory pieces to be stitched.
    spatiotemporal_filter_fn : binary gate (pass / fail).
    fusion_score_fn : continuous score ∈ [0,1] (higher = better match).

    Returns
    -------
    chains : list of chains, each chain is an ordered list of segment indices.
    """
    N = len(segments)
    score_mat = np.full((N, N), np.nan, dtype=np.float64)

    # Pre-extract features once
    kinematics = [extract_kinematic_features(s) for s in segments]
    embeddings = [extract_deep_features(s) for s in segments]

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            if not spatiotemporal_filter_fn(segments[i], segments[j]):
                continue
            score_mat[i, j] = fusion_score_fn(
                segments[i], segments[j],
                kin_a=kinematics[i], kin_b=kinematics[j],
                embed_a=embeddings[i], embed_b=embeddings[j],
            )

    chains = build_trajectory_chains(segments, score_mat)
    return chains


# ---------------------------------------------------------------------------
# 5. Test case
# ---------------------------------------------------------------------------

def _build_test_data() -> List[TrajectorySegment]:
    """Create 5 segments: 3 from one vehicle + 2 interference."""
    # ---- Vehicle A (target) ----
    # Seg 0 : speed ~50 km/h, lane 1
    seg0 = TrajectorySegment([
        TrajectoryPoint(0.0, 0.0, 50.0, 1),
        TrajectoryPoint(2.0, 27.8, 50.0, 1),
        TrajectoryPoint(4.0, 55.6, 50.0, 1),
        TrajectoryPoint(6.0, 83.3, 50.0, 1),
        TrajectoryPoint(8.0, 111.1, 50.0, 1),
        TrajectoryPoint(10.0, 138.9, 50.0, 1),
    ])

    # Seg 1 : speed ~52 km/h, lane 1
    # Gap: seg0 ends (t=10, m=138.9) → seg1 starts (t=15, m=208.3)
    #     Δt=5s, Δm=69.4m → gap speed ≈ 50 km/h ✓
    seg1 = TrajectorySegment([
        TrajectoryPoint(15.0, 208.3, 52.0, 1),
        TrajectoryPoint(17.0, 237.2, 52.0, 1),
        TrajectoryPoint(19.0, 266.1, 52.0, 1),
        TrajectoryPoint(21.0, 295.0, 52.0, 1),
        TrajectoryPoint(23.0, 323.9, 52.0, 1),
        TrajectoryPoint(25.0, 352.8, 52.0, 1),
    ])

    # Seg 2 : speed ~48 km/h, lane 2 (lane change inserted)
    # Gap: seg1 ends (t=25, m=352.8) → seg2 starts (t=30, m=422.1)
    #     Δt=5s, Δm=69.3m → gap speed ≈ 49.9 km/h ✓
    seg2 = TrajectorySegment([
        TrajectoryPoint(30.0, 422.1, 48.0, 2),
        TrajectoryPoint(32.0, 448.8, 48.0, 2),
        TrajectoryPoint(34.0, 475.5, 48.0, 2),
        TrajectoryPoint(36.0, 502.1, 48.0, 2),
        TrajectoryPoint(38.0, 528.8, 48.0, 2),
        TrajectoryPoint(40.0, 555.5, 48.0, 2),
    ])

    # ---- Vehicle B (interference) ----
    # Seg 3 : speed ~30 km/h, lane 2 (different speed profile)
    # Gap from seg0: seg0 ends (t=10, m=138.9) → starts (t=12, m=147.2)
    #     Δt=2s, Δm=8.3m → gap speed ≈ 15.0 km/h (passes spatiotemporal filter)
    seg3 = TrajectorySegment([
        TrajectoryPoint(12.0, 147.2, 30.0, 2),
        TrajectoryPoint(14.0, 163.9, 30.0, 2),
        TrajectoryPoint(16.0, 180.6, 30.0, 2),
        TrajectoryPoint(18.0, 197.2, 30.0, 2),
    ])

    # Seg 4 : speed ~80 km/h, lane 1 (very different speed)
    # Gap from seg1: seg1 ends (t=25, m=352.8) → starts (t=28, m=380.0)
    #     Δt=3s, Δm=27.2m → gap speed ≈ 32.6 km/h (passes filter)
    seg4 = TrajectorySegment([
        TrajectoryPoint(28.0, 380.0, 80.0, 1),
        TrajectoryPoint(30.0, 424.4, 80.0, 1),
        TrajectoryPoint(32.0, 468.9, 80.0, 1),
    ])

    return [seg0, seg1, seg2, seg3, seg4]


def _validate_chains(
    chains: List[List[int]],
    expected_chains: List[List[int]],
    segments: List[TrajectorySegment],
) -> None:
    """Pretty‑print stitching results."""
    print("=" * 60)
    print("  Stitching Result")
    print("=" * 60)
    for idx, chain in enumerate(chains):
        info = " → ".join(
            f"Seg{sid} (t={segments[sid].start_time:.0f}–{segments[sid].end_time:.0f}s)"
            for sid in chain
        )
        print(f"  Chain {idx}: {info}")

    print()
    ok = sorted(sorted(c) for c in chains) == sorted(sorted(c) for c in expected_chains)
    if ok:
        print("  [OK] Chains match expected result.")
    else:
        print(f"  [FAIL] Expected: {expected_chains}")
        print(f"          Got:      {[list(c) for c in chains]}")
    print("=" * 60)


if __name__ == "__main__":
    segments = _build_test_data()
    chains = stitch_trajectories(segments)
    # ── expected: Segments 0-1-2 form one chain, 3 and 4 are isolated ──
    expected = [[0, 1, 2], [3], [4]]
    _validate_chains(chains, expected, segments)
