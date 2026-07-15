import React, { useMemo, useState, useEffect, useCallback } from 'react';
import ReactECharts from 'echarts-for-react';
import RadarChart from './RadarChart';
import { trajectoryItems, groupSummary, GROUP_COLORS } from './mockData';

/* ── 颜色分配 ────────────────────────────────────────────────────────── */
function useGroupColorMap(groups) {
  return useMemo(() => {
    const ids = groups.map((g) => g.groupId).sort();
    return Object.fromEntries(ids.map((id, idx) => [id, GROUP_COLORS[idx % GROUP_COLORS.length]]));
  }, [groups]);
}

/* ── 数据加载 ─────────────────────────────────────────────────────────── */
function useReviewData() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    (async () => {
      try {
        const resp = await fetch('/data/stitch_review_data.json');
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        const json = await resp.json();
        setData(json);
      } catch {
        // fallback: use mockData converted to review format
        const items = trajectoryItems;
        const map = {};
        for (const item of items) {
          if (!map[item.groupId]) map[item.groupId] = [];
          map[item.groupId].push(item);
        }
        const groups = Object.entries(map).map(([gid, segs]) => ({
          groupId: gid,
          segments: segs.map((s, i) => ({
            segIndex: i,
            points: s.points.map((p) => ({ t: p.t, m: p.m, v: p.v, lane: p.lane })),
            summary: {
              startTime: s.points[0].t,
              endTime: s.points[s.points.length - 1].t,
              startMileage: s.points[0].m,
              endMileage: s.points[s.points.length - 1].m,
            },
          })),
          gaps: segs.filter((s) => s.isGap).map((s) => ({
            fromSeg: s.id,
            toSeg: s.id,
            dt: 1, ds: 1, dv: 1, dlane: 1, deepSim: 0.5,
          })),
          stitched: segs.some((s) => s.isGap),
          manual: false,
        }));
        setData({ groups, candidates: [], meta: { nSegments: items.length, nGroups: groups.length, nCandidates: 0 } });
      }
      setLoading(false);
    })();
  }, []);

  return { data, loading };
}

/* ── 左侧：T-S 时空图 ─────────────────────────────────────────────────── */
function TimeSpaceChart({ segments, gaps, groupColor, groupId }) {
  const series = useMemo(() => {
    const result = [];
    const color = groupColor[groupId] || '#666';

    // 实测段
    for (const seg of segments) {
      result.push({
        type: 'line',
        name: `Seg${seg.segIndex}`,
        data: seg.points.map((p) => [p.t, p.m]),
        lineStyle: { color, width: 2, type: 'solid' },
        itemStyle: { color },
        symbol: 'circle',
        symbolSize: 5,
        animation: false,
      });
    }

    // 推断拼接缝
    for (const gap of gaps) {
      const aSeg = segments.find((s) => s.segIndex === gap.fromSeg);
      const bSeg = segments.find((s) => s.segIndex === gap.toSeg);
      if (!aSeg || !bSeg) continue;
      const endPt = aSeg.points[aSeg.points.length - 1];
      const startPt = bSeg.points[0];
      result.push({
        type: 'line',
        name: `gap ${gap.fromSeg}→${gap.toSeg}`,
        data: [[endPt.t, endPt.m], [startPt.t, startPt.m]],
        lineStyle: { color, width: 2, type: 'dashed' },
        itemStyle: { color },
        symbol: 'diamond',
        symbolSize: 7,
        animation: false,
      });
    }
    return result;
  }, [segments, gaps, groupColor, groupId]);

  const tooltip = {
    trigger: 'item',
    formatter: (params) => {
      const lines = [`<b>${params.seriesName}</b>`];
      if (params.value) {
        lines.push(`时间: ${params.value[0].toFixed(1)}s`);
        lines.push(`里程: ${params.value[1].toFixed(1)}m`);
      }
      return lines.join('<br/>');
    },
  };

  const option = {
    tooltip,
    legend: { show: false },
    grid: { left: 55, right: 20, top: 25, bottom: 40 },
    xAxis: { type: 'value', name: '时间 (s)', nameLocation: 'center', nameGap: 25, axisLabel: { fontSize: 11 } },
    yAxis: { type: 'value', name: '里程 (m)', nameLocation: 'center', nameGap: 40, axisLabel: { fontSize: 11 } },
    series,
  };

  return (
    <div style={{ width: '100%', height: '100%' }}>
      <ReactECharts option={option} style={{ height: '100%', width: '100%' }} />
    </div>
  );
}

/* ── 特征详情表格 ──────────────────────────────────────────────────────── */
function FeatureTable({ gap }) {
  if (!gap) {
    return <div style={{ color: '#999', fontSize: 13, padding: 8 }}>选择拼接组查看特征详情</div>;
  }
  const rows = [
    { label: 'Δt (时间差)', score: gap.dt, raw: gap.dt_raw, unit: 's' },
    { label: 'Δs (里程差)', score: gap.ds, raw: gap.ds_raw, unit: 'm' },
    { label: '|Δv| (速度跳变)', score: gap.dv, raw: gap.dv_raw, unit: 'km/h' },
    { label: 'Δlane (车道差)', score: gap.dlane, raw: gap.dlane_raw, unit: '' },
    { label: 'Deep Sim', score: gap.deepSim, raw: gap.deepSim_raw, unit: '' },
  ];

  return (
    <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
      <thead>
        <tr style={{ borderBottom: '1px solid #ddd' }}>
          <th style={{ textAlign: 'left', padding: '4px 6px' }}>特征</th>
          <th style={{ textAlign: 'center', padding: '4px 6px' }}>吻合度</th>
          <th style={{ textAlign: 'right', padding: '4px 6px' }}>原始值</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.label} style={{ borderBottom: '1px solid #f0f0f0' }}>
            <td style={{ padding: '3px 6px' }}>{r.label}</td>
            <td style={{ textAlign: 'center', padding: '3px 6px' }}>
              <span style={{
                display: 'inline-block',
                width: 48,
                textAlign: 'center',
                borderRadius: 3,
                padding: '1px 4px',
                background: r.score > 0.7 ? '#e6f7e6' : r.score > 0.4 ? '#fff8e1' : '#ffebee',
                color: r.score > 0.7 ? '#2e7d32' : r.score > 0.4 ? '#f57f17' : '#c62828',
                fontWeight: 600,
              }}>
                {(r.score ?? 0).toFixed(3)}
              </span>
            </td>
            <td style={{ textAlign: 'right', padding: '3px 6px', color: '#666' }}>
              {r.raw != null ? `${r.raw}${r.unit ? ' ' + r.unit : ''}` : '-'}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/* ── 候选列表 ──────────────────────────────────────────────────────────── */
function CandidateList({ candidates, onMerge }) {
  if (!candidates || candidates.length === 0) {
    return <div style={{ color: '#999', fontSize: 13, padding: 8 }}>暂无候选拼接对</div>;
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 4, maxHeight: 200, overflowY: 'auto' }}>
      <div style={{ fontSize: 13, fontWeight: 600, color: '#555', marginBottom: 4 }}>
        候选拼接 ({candidates.length})
      </div>
      {candidates.map((c, i) => (
        <div
          key={i}
          style={{
            display: 'flex', alignItems: 'center', gap: 6,
            padding: '5px 8px', borderRadius: 4,
            background: '#fafafa', border: '1px solid #eee',
            fontSize: 12,
          }}
        >
          <span style={{ fontWeight: 500 }}>
            Seg{c.fromSeg} → Seg{c.toSeg}
          </span>
          <span style={{ color: '#888', marginLeft: 'auto' }}>
            总分: {c.totalScore?.toFixed(3) ?? '-'}
          </span>
          <button
            onClick={() => onMerge(c.fromSeg, c.toSeg)}
            style={{
              border: 'none', borderRadius: 3, padding: '2px 8px',
              background: '#4e79a7', color: '#fff', cursor: 'pointer',
              fontSize: 11, whiteSpace: 'nowrap',
            }}
          >
            Merge
          </button>
        </div>
      ))}
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════════════════
   主页面
   ═══════════════════════════════════════════════════════════════════════ */
export default function TrajectoryViewer() {
  const { data, loading } = useReviewData();
  const [selectedGroupId, setSelectedGroupId] = useState(null);
  const [overrides, setOverrides] = useState([]); // { type:'split'|'merge', ... }
  const [editMode, setEditMode] = useState(false);

  const groups = data?.groups ?? [];
  const candidates = data?.candidates ?? [];
  const groupColor = useGroupColorMap(groups);

  const selectedGroup = groups.find((g) => g.groupId === selectedGroupId) ?? null;

  // 选中默认第一个拼接组
  useEffect(() => {
    if (groups.length > 0 && !selectedGroupId) {
      const stitched = groups.find((g) => g.stitched);
      setSelectedGroupId(stitched?.groupId ?? groups[0].groupId);
    }
  }, [groups, selectedGroupId]);

  /* ── Merge / Split ───────────────────────────────────────────────── */
  const handleMerge = useCallback((fromSeg, toSeg) => {
    setOverrides((prev) => [...prev, { type: 'merge', fromSeg, toSeg, timestamp: new Date().toISOString() }]);
    console.log('[Merge Override]', { fromSeg, toSeg });
    alert(`Merge: Seg${fromSeg} → Seg${toSeg}（待保存）`);
  }, []);

  const handleSplit = useCallback((groupId, segIdx) => {
    setOverrides((prev) => [...prev, { type: 'split', groupId, segIdx, timestamp: new Date().toISOString() }]);
    console.log('[Split Override]', { groupId, segIdx });
    alert(`Split: ${groupId} 在 Seg${segIdx} 处断开（待保存）`);
  }, []);

  const handleSave = useCallback(() => {
    const blob = new Blob([JSON.stringify({ overrides, exportedAt: new Date().toISOString() }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'manual_overrides.json';
    a.click();
    URL.revokeObjectURL(url);
    console.log('[Save Overrides]', overrides);
  }, [overrides]);

  if (loading) {
    return <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100vh', color: '#888' }}>加载中...</div>;
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100vh', fontFamily: 'system-ui, sans-serif' }}>
      {/* ── 标题栏 ── */}
      <header style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '8px 16px', borderBottom: '1px solid #ddd', background: '#fafafa' }}>
        <h1 style={{ margin: 0, fontSize: 18, fontWeight: 600 }}>轨迹拼接校验平台</h1>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, fontSize: 13, color: '#666' }}>
          <span>{data?.meta?.nGroups ?? 0} 组 / {data?.meta?.nSegments ?? 0} 段</span>
          <span style={{ color: overrides.length > 0 ? '#e15759' : '#888' }}>
            未保存修改: {overrides.length}
          </span>
          {overrides.length > 0 && (
            <button onClick={handleSave} style={{ border: '1px solid #4e79a7', borderRadius: 4, padding: '3px 10px', background: '#4e79a7', color: '#fff', cursor: 'pointer', fontSize: 12 }}>
              保存修改
            </button>
          )}
          <label style={{ display: 'flex', alignItems: 'center', gap: 4, cursor: 'pointer', fontSize: 12 }}>
            <input type="checkbox" checked={editMode} onChange={(e) => setEditMode(e.target.checked)} />
            编辑模式
          </label>
        </div>
      </header>

      <div style={{ display: 'flex', flex: 1, minHeight: 0 }}>
        {/* ── 左侧：T-S 图 + 雷达图 ─────────────────────────────── */}
        <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', padding: 8 }}>
          <div style={{ flex: '0 0 58%', minHeight: 0, border: '1px solid #e8e8e8', borderRadius: 6, overflow: 'hidden' }}>
            <div style={{ padding: '4px 10px', fontSize: 13, fontWeight: 500, background: '#f5f5f5', borderBottom: '1px solid #e8e8e8' }}>
              T‑S 时空图 — {selectedGroupId ?? '-'}
              {selectedGroup?.stitched ? '  [已拼接]' : '  [孤立]'}
            </div>
            <TimeSpaceChart
              segments={selectedGroup?.segments ?? []}
              gaps={selectedGroup?.gaps ?? []}
              groupColor={groupColor}
              groupId={selectedGroupId}
            />
          </div>
          <div style={{ flex: '0 0 42%', minHeight: 0, marginTop: 6, border: '1px solid #e8e8e8', borderRadius: 6, overflow: 'hidden', display: 'flex' }}>
            <div style={{ flex: '0 0 280px', borderRight: '1px solid #e8e8e8' }}>
              <div style={{ padding: '4px 10px', fontSize: 13, fontWeight: 500, background: '#f5f5f5', borderBottom: '1px solid #e8e8e8' }}>
                特征吻合度雷达图
              </div>
              <RadarChart gap={selectedGroup?.gaps?.[0] ?? null} width={280} height={220} />
            </div>
            <div style={{ flex: 1, overflow: 'auto' }}>
              <div style={{ padding: '4px 10px', fontSize: 13, fontWeight: 500, background: '#f5f5f5', borderBottom: '1px solid #e8e8e8' }}>
                特征详情
              </div>
              <FeatureTable gap={selectedGroup?.gaps?.[0] ?? null} />
            </div>
          </div>
        </div>

        {/* ── 右侧：面板 ─────────────────────────────────────────── */}
        <div style={{ width: 320, borderLeft: '1px solid #ddd', display: 'flex', flexDirection: 'column' }}>
          {/* 组列表 */}
          <div style={{ flex: 1, overflowY: 'auto', padding: 8 }}>
            <h3 style={{ margin: '0 0 6px 0', fontSize: 14, fontWeight: 600 }}>轨迹组列表</h3>
            {groups.map((g) => {
              const color = groupColor[g.groupId] || '#999';
              const selected = g.groupId === selectedGroupId;
              return (
                <div
                  key={g.groupId}
                  onClick={() => setSelectedGroupId(g.groupId)}
                  style={{
                    display: 'flex', alignItems: 'center', gap: 8,
                    padding: '6px 10px', borderRadius: 5, cursor: 'pointer',
                    marginBottom: 3,
                    background: selected ? '#f0f5ff' : '#fff',
                    border: selected ? '1.5px solid #4e79a7' : '1.5px solid #eee',
                    transition: 'all 0.12s',
                  }}
                >
                  <span style={{ width: 10, height: 10, borderRadius: '50%', background: color, flexShrink: 0 }} />
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ fontWeight: 500, fontSize: 13 }}>{g.groupId}</div>
                    <div style={{ fontSize: 11, color: '#888' }}>
                      {g.segments.length} 段{g.stitched ? ' · 已拼接' : ' · 孤立'}
                    </div>
                  </div>
                  {g.stitched && <span style={{ fontSize: 10, color: '#4e79a7', background: '#e8f0fe', borderRadius: 3, padding: '1px 5px' }}>拼接</span>}
                </div>
              );
            })}
          </div>

          {/* 操作区 */}
          <div style={{ borderTop: '1px solid #ddd', padding: 8, overflowY: 'auto', maxHeight: 300 }}>
            {/* 编辑模式下的 Split 按钮 */}
            {editMode && selectedGroup && selectedGroup.segments.length > 1 && (
              <div style={{ marginBottom: 8 }}>
                <div style={{ fontSize: 12, fontWeight: 600, color: '#555', marginBottom: 4 }}>拆分</div>
                <select
                  id="split-select"
                  style={{ width: '100%', padding: '4px 6px', fontSize: 12, marginBottom: 4, border: '1px solid #ccc', borderRadius: 4 }}
                  defaultValue=""
                >
                  <option value="" disabled>选择断点...</option>
                  {selectedGroup.segments.slice(1).map((seg) => (
                    <option key={seg.segIndex} value={seg.segIndex}>
                      在 Seg{seg.segIndex} 前断开
                    </option>
                  ))}
                </select>
                <button
                  onClick={() => {
                    const sel = document.getElementById('split-select').value;
                    if (sel) handleSplit(selectedGroup.groupId, parseInt(sel));
                  }}
                  style={{ width: '100%', padding: '5px 0', border: '1.5px solid #e15759', borderRadius: 4, background: '#fff', color: '#e15759', cursor: 'pointer', fontSize: 12, fontWeight: 500 }}
                >
                  − Split 断开
                </button>
              </div>
            )}

            {/* 候选拼接 */}
            {selectedGroup && !editMode && (
              <CandidateList
                candidates={candidates.filter(
                  (c) => c.fromSeg !== c.toSeg
                )}
                onMerge={handleMerge}
              />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
