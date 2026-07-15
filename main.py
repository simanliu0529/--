"""
FastAPI 后端服务 — 轨迹拼接校验系统
=====================================
连接真实数据库 (I:\匹配真值0711\...) 提供完整 API。

启动: uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import math
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from stitch_core import run_stitching, compute_fusion_score, extract_endpoints, extract_deep_features
from threshold_opt import run_threshold_analysis

# ─── 数据库路径 ────────────────────────────────────────────────────────
REAL_DB = r"I:\匹配真值0711\20260710_130500_900s-港澳向\20260710_130500_900s-港澳向.db"
DATASET_ID = "20260710_130500_900s-港澳向"

# ─── 应用状态（内存缓存，每次拼接后更新） ──────────────────────────────
_app_state: dict = {
    "groups": [],
    "candidates": [],
    "meta": {},
    "thresholds": None,
}


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(REAL_DB)
    conn.row_factory = sqlite3.Row
    return conn


# ─── 生命周期 ──────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    if not Path(REAL_DB).exists():
        print(f"  [FATAL] 数据库不存在: {REAL_DB}")
    else:
        print(f"  [init] 连接至: {REAL_DB}")
        # 启动时自动跑一遍拼接（限 200 条，避免启动过慢）
        conn = get_conn()
        try:
            _run_stitch_pipeline(conn, max_tracks=300)
        finally:
            conn.close()
    yield


app = FastAPI(title="轨迹拼接校验 API", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════════════
#  拼接流水线
# ═══════════════════════════════════════════════════════════════════════

def _run_stitch_pipeline(conn: sqlite3.Connection, direction: int = 1, min_points: int = 50, max_tracks: int = 300):
    """从 DB 读数据 → 执行拼接 → 更新内存状态。"""
    print(f"  [pipeline] 读取 tracks (max={max_tracks})...")
    # 随机采样以覆盖各长度段的轨迹（避免只取到满时长的大轨迹）
    cur = conn.execute(
        """SELECT track_id, point_count FROM tracks
           WHERE dataset_id = ? AND direction = ? AND point_count >= ?
           ORDER BY RANDOM() LIMIT ?""",
        (DATASET_ID, direction, min_points, max_tracks),
    )
    track_ids = [r[0] for r in cur.fetchall()]
    print(f"  [pipeline] 读取 {len(track_ids)} 条轨迹（>= {min_points} 点）")

    # 批量加载所有轨迹的点数据（一条 SQL 减少往返）
    placeholders = ",".join("?" for _ in track_ids)
    all_rows = conn.execute(
        f"""SELECT track_id, time_ms, mileage, speed, lane FROM fiber_points
            WHERE dataset_id = ? AND track_id IN ({placeholders})
            ORDER BY track_id, time_ms ASC""",
        (DATASET_ID, *track_ids),
    ).fetchall()
    print(f"  [pipeline] 加载 {len(all_rows)} 个点")

    # 分组到 DataFrame
    dfs = {}
    for tid in track_ids:
        pts = [(r[1], r[2], r[3], r[4]) for r in all_rows if r[0] == tid]
        if len(pts) < min_points:
            continue
        df = pd.DataFrame(pts, columns=["time_ms", "mileage", "speed", "lane"])
        df["track_id"] = tid
        dfs[tid] = df

    print(f"  [pipeline] 加载完成，共 {len(dfs)} 条轨迹")
    print("  [pipeline] 执行拼接（优先长轨迹）...")
    groups, candidates, meta = run_stitching(dfs, min_points=min_points)

    _app_state["groups"] = groups
    _app_state["candidates"] = candidates
    _app_state["meta"] = meta
    print(f"  [pipeline] 完成: {meta['nGroups']} 组, {meta['nCandidates']} 候选")


def _load_track_points(conn: sqlite3.Connection, track_id: str) -> List[dict]:
    rows = conn.execute(
        """SELECT time_ms, mileage, speed, lane FROM fiber_points
           WHERE track_id = ? AND dataset_id = ?
           ORDER BY time_ms ASC""",
        (track_id, DATASET_ID),
    ).fetchall()
    return [
        {"time_ms": r["time_ms"], "mileage": r["mileage"],
         "speed": r["speed"], "lane": r["lane"]}
        for r in rows
    ]


# ═══════════════════════════════════════════════════════════════════════
#  API 1: tracks — 获取轨迹列表
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/tracks")
def get_tracks(
    min_points: int = Query(50, description="最少点数"),
    direction: int = Query(1, description="方向 1/2"),
    limit: int = Query(500, description="返回条数上限"),
):
    conn = get_conn()
    try:
        # 从每个 group 中提取 track 信息
        groups = _app_state.get("groups", [])
        flat = []
        for g in groups:
            for tid in g.get("trackIds", []):
                row = conn.execute(
                    "SELECT point_count, t_start_ms, t_end_ms, mileage_min, mileage_max, avg_speed FROM tracks WHERE track_id = ?",
                    (tid,),
                ).fetchone()
                if row:
                    flat.append({
                        "track_id": tid,
                        "group_id": g["groupId"],
                        "stitched": g["stitched"],
                        "point_count": row["point_count"],
                        "t_start_ms": row["t_start_ms"],
                        "t_end_ms": row["t_end_ms"],
                        "mileage_min": row["mileage_min"],
                        "mileage_max": row["mileage_max"],
                        "avg_speed": row["avg_speed"],
                    })
        return {"tracks": flat[:limit], "total": len(flat)}
    finally:
        conn.close()


# ═══════════════════════════════════════════════════════════════════════
#  API 2: stitch/run — 执行拼接
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/stitch/run")
def run_stitch(
    mode: str = Query("auto", description="auto | validate"),
    direction: int = Query(1),
    min_points: int = Query(50),
    max_tracks: int = Query(300, description="拼接模式加载轨迹上限"),
):
    conn = get_conn()
    try:
        if mode == "validate":
            print("  [API] 运行阈值验证模式...")
            df_th = run_threshold_analysis(conn, DATASET_ID, direction)
            _app_state["thresholds"] = df_th.to_dict(orient="records")
            return {
                "mode": "validate",
                "thresholds": _app_state["thresholds"],
                "meta": {},
            }
        else:
            print("  [API] 运行自动拼接模式...")
            _run_stitch_pipeline(conn, direction, min_points, max_tracks)
            return {
                "mode": "auto",
                "meta": _app_state["meta"],
                "thresholds": _app_state.get("thresholds"),
            }
    finally:
        conn.close()


# ═══════════════════════════════════════════════════════════════════════
#  API 3: stitch/groups — 获取所有拼接组
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/stitch/groups")
def get_groups():
    return {"groups": _app_state.get("groups", [])}


# ═══════════════════════════════════════════════════════════════════════
#  API 4: stitch/group/{group_id} — 单组详情（含完整点位）
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/stitch/group/{group_id}")
def get_group_detail(group_id: str):
    groups = _app_state.get("groups", [])
    g = next((x for x in groups if x["groupId"] == group_id), None)
    if not g:
        raise HTTPException(404, f"Group {group_id} not found")

    conn = get_conn()
    try:
        tracks_full = []
        for tid in g.get("trackIds", []):
            pts = _load_track_points(conn, tid)
            tracks_full.append({"trackId": tid, "points": pts})
        return {
            "groupId": g["groupId"],
            "tracks": tracks_full,
            "gaps": g.get("gaps", []),
            "stitched": g.get("stitched", False),
        }
    finally:
        conn.close()


# ═══════════════════════════════════════════════════════════════════════
#  API 5: gantries — 获取门架元数据
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/gantries")
def get_gantries(direction: int = Query(1)):
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT gantry_key, gantry_mileage, cross_lo, cross_hi FROM gantry_meta WHERE direction = ? ORDER BY gantry_mileage",
            (direction,),
        ).fetchall()
        return {
            "gantries": [
                {"key": r["gantry_key"], "mileage": r["gantry_mileage"],
                 "crossLo": r["cross_lo"], "crossHi": r["cross_hi"]}
                for r in rows
            ]
        }
    finally:
        conn.close()


# ═══════════════════════════════════════════════════════════════════════
#  API 6: stitch/gap-features — 两段轨迹间的拼接缝特征
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/stitch/gap-features")
def get_gap_features(track_a: str = Query(...), track_b: str = Query(...)):
    conn = get_conn()
    try:
        pts_a = _load_track_points(conn, track_a)
        pts_b = _load_track_points(conn, track_b)
        if not pts_a or not pts_b:
            raise HTTPException(404, "track not found")

        df_a = pd.DataFrame(pts_a)
        df_b = pd.DataFrame(pts_b)
        df_a["track_id"] = track_a
        df_b["track_id"] = track_b

        ep_a = extract_endpoints(df_a)
        ep_b = extract_endpoints(df_b)
        ep_a["_embed"] = extract_deep_features(df_a)
        ep_b["_embed"] = extract_deep_features(df_b)

        scores = compute_fusion_score(ep_a, ep_b)

        normalized = {
            "timeScore": scores["timeScore"],
            "mileageScore": scores["mileageScore"],
            "speedScore": scores["speedScore"],
            "laneScore": scores["laneScore"],
            "deepSim": scores["deepSim"],
        }
        raw = {
            "dt_s": scores["dt_s"],
            "ds_m": scores["ds_m"],
            "dv": scores["dv"],
            "dlane": scores["dlane"],
            "fusionScore": scores["fusionScore"],
        }
        return {"trackA": track_a, "trackB": track_b, "normalized": normalized, "raw": raw}
    finally:
        conn.close()


# ═══════════════════════════════════════════════════════════════════════
#  API 6: stitch/modify — 人工纠偏提交
# ═══════════════════════════════════════════════════════════════════════

class ModifyRequest(BaseModel):
    action: str  # "split" | "merge"
    track_a: str
    track_b: str
    group_id: Optional[str] = None


@app.post("/api/stitch/modify")
def modify_stitch(req: ModifyRequest):
    """写入 labels 表作为人工纠偏记录。"""
    if req.action not in ("split", "merge"):
        raise HTTPException(400, f"Unknown action: {req.action}")

    conn = get_conn()
    try:
        status = "manual_override"
        note = f"{req.action}: {req.track_a} <-> {req.track_b}"
        conn.execute(
            """INSERT INTO labels (dataset_id, track_id, plate_number, gantry_key,
               upload_time_ms, status, note, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))""",
            (DATASET_ID, req.track_a, "MANUAL", req.action,
             0, status, note),
        )
        if req.action == "merge" and req.track_b:
            conn.execute(
                """INSERT INTO labels (dataset_id, track_id, plate_number, gantry_key,
                   upload_time_ms, status, note, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))""",
                (DATASET_ID, req.track_b, "MANUAL", req.action,
                 0, status, f"merge_pair: {req.track_a}"),
            )
        conn.commit()
        msg = f"{req.action} recorded: {req.track_a} <-> {req.track_b}"
        print(f"  [modify] {msg}")
        return {"status": "ok", "message": msg}
    finally:
        conn.close()


# ═══════════════════════════════════════════════════════════════════════
#  健康检查
# ═══════════════════════════════════════════════════════════════════════

@app.get("/")
def root():
    meta = _app_state.get("meta", {})
    return {
        "service": "轨迹拼接校验 API v2",
        "db": REAL_DB,
        "groups": meta.get("nGroups", 0),
        "candidates": meta.get("nCandidates", 0),
        "status": "running",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
