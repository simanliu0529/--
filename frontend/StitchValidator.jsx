import React, { useMemo, useState, useCallback, useEffect, useRef } from 'react';
import ReactECharts from 'echarts-for-react';

const API_BASE = 'http://localhost:8000';

/* ─── 色彩方案 ──────────────────────────────────────────────────────── */
const COLORS = ['#4fc3f7','#29b6f6','#03a9f4','#039be5','#0288d1','#0277bd','#01579b','#0d47a1'];
const ACCENT = '#00bcd4';
const BG_DARK = '#0d1b2a';
const BG_CARD = '#1b2d44';
const BG_PANEL = '#112240';
const TXT_PRI = '#e0e6ed';
const TXT_SEC = '#8892b0';
const BORDER = '#233554';

/* ─── useReviewData hook — 从后端 API 拉数据 ──────────────────────────── */
function useReviewData() {
  const [groups, setGroups] = useState([]);
  const [thresholds, setThresholds] = useState(null);
  const [loading, setLoading] = useState(true);
  const [mode, setMode] = useState('auto');

  useEffect(() => {
    (async () => {
      try {
        const r = await fetch(`${API_BASE}/api/stitch/run?mode=auto&min_points=50&direction=1&max_tracks=300`);
        await r.json();
        const g = await fetch(`${API_BASE}/api/stitch/groups`);
        const gd = await g.json();
        setGroups(gd.groups || []);
      } catch (e) {
        console.warn('后端未启动，使用 Mock 数据', e);
        setGroups(MOCK_GROUPS);
      }
      setLoading(false);
    })();
  }, []);

  const [gantries, setGantries] = useState([]);
  useEffect(() => {
    (async () => {
      try {
        const r = await fetch(`${API_BASE}/api/gantries?direction=1`);
        const d = await r.json();
        setGantries(d.gantries || []);
      } catch { /* ignore */ }
    })();
  }, []);

  const runValidate = useCallback(async () => {
    setLoading(true);
    try {
      const r = await fetch(`${API_BASE}/api/stitch/run?mode=validate`);
      const d = await r.json();
      setThresholds(d.thresholds || []);
    } catch (e) {
      console.warn('验证模式失败', e);
    }
    setLoading(false);
  }, []);

  const refreshGroups = useCallback(async () => {
    try {
      const r = await fetch(`${API_BASE}/api/stitch/groups`);
      const d = await r.json();
      setGroups(d.groups || []);
    } catch { /* ignore */ }
  }, []);

  return { groups, thresholds, loading, mode, setMode, runValidate, refreshGroups, gantries };
}

/* ─── 从后端获取单组详情 ──────────────────────────────────────────────── */
async function fetchGroupDetail(groupId) {
  try {
    const r = await fetch(`${API_BASE}/api/stitch/group/${groupId}`);
    return await r.json();
  } catch {
    return MOCK_GROUPS.find(g => g.groupId === groupId) || null;
  }
}

/* ─── Mock 数据（后端不可用时的备用） ─────────────────────────────────── */
const MOCK_GROUPS = [
  {
    groupId: 'mock_group_1',
    trackIds: ['730633537289248768','730636324945453056'],
    gaps: [{ fromTrack:'730633537289248768', toTrack:'730636324945453056',
             timeScore:0.89, mileageScore:0.88, speedScore:0.50, laneScore:1.0, deepSim:0.81,
             dt_s:3.6, ds_m:84.0, dv:4.2, dlane:0, fusionScore:0.77 }],
    stitched: true,
  },
  { groupId: 'mock_group_2', trackIds:['730640898657222656'], gaps:[], stitched: false },
];

/* ═══════════════════════════════════════════════════════════════════════
   主组件
   ═══════════════════════════════════════════════════════════════════════ */
export default function StitchValidator() {
  const { groups, thresholds, loading, mode, setMode, runValidate, refreshGroups, gantries } = useReviewData();
  const [selectedGroupId, setSelectedGroupId] = useState(null);
  const [groupDetail, setGroupDetail] = useState(null);
  const [selectedTrackId, setSelectedTrackId] = useState(null);
  const [pendingChanges, setPendingChanges] = useState(0);

  const selectedGroup = groups.find(g => g.groupId === selectedGroupId) || null;
  const tracks = groupDetail?.tracks || [];
  const gaps = groupDetail?.gaps || [];
  const gap = gaps[0] || null;

  // 选中组时加载详情
  useEffect(() => {
    if (selectedGroupId) {
      setSelectedTrackId(null);
      fetchGroupDetail(selectedGroupId).then(d => setGroupDetail(d));
    } else {
      setGroupDetail(null);
    }
  }, [selectedGroupId]);

  // 默认选中第一个拼接组
  useEffect(() => {
    if (groups.length > 0 && !selectedGroupId) {
      const stitched = groups.find(g => g.stitched) || groups[0];
      setSelectedGroupId(stitched.groupId);
    }
  }, [groups, selectedGroupId]);

  // ── Echarts 点击选中 ──
  const handleChartClick = useCallback((params) => {
    const tid = params?.seriesName;
    if (tid && tracks.some(t => t.trackId === tid)) {
      setSelectedTrackId(prev => prev === tid ? null : tid);
    }
  }, [tracks]);

  // ── 操作按钮 ──
  const handleConfirm = async () => {
    if (!selectedTrackId) return;
    console.log('[Confirm]', { trackId: selectedTrackId });
    setPendingChanges(p => p + 1);
  };

  const handleSplit = async () => {
    if (!selectedTrackId || !selectedGroupId) return;
    const body = { action:'split', track_a: selectedTrackId, track_b: '', group_id: selectedGroupId };
    try {
      await fetch(`${API_BASE}/api/stitch/modify`, { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
    } catch { /* mock ok */ }
    setPendingChanges(p => p + 1);
    alert(`Split: ${selectedTrackId}`);
  };

  const handleMerge = async () => {
    if (!selectedTrackId || !tracks.length) return;
    const idx = tracks.findIndex(t => t.trackId === selectedTrackId);
    if (idx <= 0) { alert('已是首条轨迹'); return; }
    const prevId = tracks[idx - 1].trackId;
    const body = { action:'merge', track_a: prevId, track_b: selectedTrackId };
    try {
      await fetch(`${API_BASE}/api/stitch/modify`, { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
    } catch { /* mock ok */ }
    setPendingChanges(p => p + 1);
    alert(`Merge: ${prevId} ↔ ${selectedTrackId}`);
  };

  const selectedTrack = tracks.find(t => t.trackId === selectedTrackId);

  if (loading) return <div style={{ height:'100vh', display:'flex', alignItems:'center', justifyContent:'center', background:BG_DARK, color:TXT_SEC }}>加载中…</div>;

  return (
    <div style={{ height:'100vh', background:BG_DARK, color:TXT_PRI, fontFamily:"'Inter',system-ui,sans-serif", display:'flex', flexDirection:'column' }}>
      {/* ─── Header ──────────────────────────────────────────────── */}
      <header style={{ padding:'10px 20px', borderBottom:`1px solid ${BORDER}`, background:BG_PANEL, display:'flex', alignItems:'center', justifyContent:'space-between' }}>
        <div style={{ display:'flex', alignItems:'center', gap:14 }}>
          <span style={{ fontSize:18, fontWeight:700, color:ACCENT }}>StitchValidator</span>
          <span style={{ width:1, height:20, background:BORDER }} />
          <span style={{ fontSize:13, color:TXT_SEC }}>{groups.length} 组</span>
          {thresholds && <span style={{ fontSize:12, color:'#4caf50' }}>阈值已更新</span>}
          {pendingChanges > 0 && <span style={{ fontSize:12, color:'#ffa726' }}>修改 {pendingChanges}</span>}
        </div>
        <div style={{ display:'flex', gap:8 }}>
          <ModeBtn active={mode==='auto'} onClick={() => setMode('auto')} label="拼接模式" />
          <ModeBtn active={mode==='validate'} onClick={async () => { setMode('validate'); await runValidate(); }} label="验证模式" />
        </div>
      </header>

      <div style={{ flex:1, display:'flex', minHeight:0 }}>
        {/* ═══ 左侧: S-T 图 + 操作区 ═══ */}
        <div style={{ flex:7, display:'flex', flexDirection:'column', minWidth:0 }}>
          <div style={{ flex:1, padding:'8px 8px 2px 8px', minHeight:0 }}>
            <STChart tracks={tracks} gaps={gaps} gantries={gantries} selectedTrackId={selectedTrackId} onChartClick={handleChartClick} />
          </div>
          {/* 底部 */}
          <div style={{ padding:'6px 12px', borderTop:`1px solid ${BORDER}`, background:BG_PANEL, display:'flex', alignItems:'center', justifyContent:'space-between', flexWrap:'wrap', gap:4 }}>
            <div style={{ fontSize:12, color:TXT_SEC, display:'flex', alignItems:'center', gap:8 }}>
              {selectedTrack ? (
                <><span style={{ color:ACCENT, fontWeight:600 }}>当前选中</span>
                  <span style={{ background:BG_CARD, padding:'1px 8px', borderRadius:3, fontSize:11, fontFamily:'monospace' }}>{selectedTrack.trackId}</span>
                  <span style={{ fontSize:11, color:'#5a7a9a' }}>{selectedTrack.points?.length || 0} 点</span>
                </>
              ) : <span style={{ color:'#5a7a9a' }}>点击轨迹线选中</span>}
            </div>
            <div style={{ display:'flex', gap:6 }}>
              <ActBtn label="确认" color="#4caf50" onClick={handleConfirm} disabled={!selectedTrack} />
              <ActBtn label="Split" color="#ff7043" onClick={handleSplit} disabled={!selectedTrack} />
              <ActBtn label="Merge" color="#29b6f6" onClick={handleMerge} disabled={!selectedTrack} />
            </div>
          </div>
        </div>

        {/* ═══ 右侧: 组列表 + 雷达图 + 特征 ═══ */}
        <div style={{ flex:3, borderLeft:`1px solid ${BORDER}`, background:BG_PANEL, display:'flex', flexDirection:'column', minWidth:0 }}>
          {/* ── 组列表 ── */}
          <div style={{ flex:'0 0 auto', maxHeight:'35%', overflowY:'auto', padding:'8px', borderBottom:`1px solid ${BORDER}` }}>
            <div style={{ fontSize:12, fontWeight:600, color:TXT_SEC, marginBottom:4 }}>轨迹组</div>
            {groups.map(g => (
              <div key={g.groupId} onClick={() => setSelectedGroupId(g.groupId)}
                style={{ display:'flex', alignItems:'center', gap:6, padding:'4px 8px', borderRadius:4, cursor:'pointer', marginBottom:2,
                         background:g.groupId===selectedGroupId ? BG_CARD : 'transparent', border:`1px solid ${g.groupId===selectedGroupId ? ACCENT : 'transparent'}` }}>
                <span style={{ width:8, height:8, borderRadius:'50%', background:g.stitched ? ACCENT : '#5a7a9a', flexShrink:0 }} />
                <span style={{ fontSize:12, flex:1 }}>{g.groupId}</span>
                <span style={{ fontSize:10, color:TXT_SEC }}>{g.trackIds?.length || 1}段</span>
                {g.stitched && <span style={{ fontSize:9, color:ACCENT, background:`${ACCENT}22`, borderRadius:3, padding:'0 5px' }}>拼接</span>}
              </div>
            ))}
          </div>

          {/* ── 雷达图 ── */}
          <div style={{ flex:'0 0 auto', padding:'8px 8px 0 8px' }}>
            <div style={{ fontSize:12, fontWeight:600, color:TXT_SEC, marginBottom:2 }}>拼接缝特征雷达图</div>
            <RadarChart gap={gap} />
            {gap && (
              <div style={{ margin:'2px 0 4px 0', padding:'4px 8px', background:BG_CARD, borderRadius:4, border:`1px solid ${BORDER}`, fontSize:10, fontFamily:'monospace' }}>
                <span style={{ color:COLORS[0] }}>●</span> {gap.fromTrack?.slice(-6)} <span style={{ color:TXT_SEC }}>→</span> <span style={{ color:COLORS[1] }}>●</span> {gap.toTrack?.slice(-6)}
              </div>
            )}
          </div>

          {/* ── 特征详情 + 候选列表 ── */}
          <div style={{ flex:1, padding:'4px 8px 8px 8px', overflowY:'auto' }}>
            {mode === 'validate' && thresholds ? (
              <ThresholdTable thresholds={thresholds} />
            ) : (
              <>
                <div style={{ fontSize:12, fontWeight:600, color:TXT_SEC, marginBottom:4 }}>特征详情</div>
                <FeatureTable gap={gap} />
                <div style={{ fontSize:12, fontWeight:600, color:TXT_SEC, margin:'8px 0 4px 0' }}>候选拼接</div>
                <CandidateList candidates={selectedGroup ? (selectedGroup.trackIds?.length > 1 ? [] : []) : []}
                              groupDetail={groupDetail} onRefresh={refreshGroups} />
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════════════════
   子组件
   ═══════════════════════════════════════════════════════════════════════ */

function STChart({ tracks, gaps, gantries, selectedTrackId, onChartClick }) {
  const { series, minM, maxM } = useMemo(() => {
    const result = [];
    // 收集所有里程值以确定 y 轴范围
    let minM_i = Infinity, maxM_i = -Infinity;
    tracks.forEach(t => (t.points||[]).forEach(p => {
      if (p.mileage < minM_i) minM_i = p.mileage;
      if (p.mileage > maxM_i) maxM_i = p.mileage;
    }));

    tracks.forEach((track, idx) => {
      const color = COLORS[idx % COLORS.length];
      const sel = track.trackId === selectedTrackId;
      const s = {
        type:'line', name:track.trackId,
        data: (track.points || []).map(p => [p.time_ms || p.timeMs, p.mileage]),
        lineStyle:{ color, width: sel ? 4 : 2.5 },
        itemStyle:{ color },
        symbol: sel ? 'circle' : 'none', symbolSize: sel ? 7 : 0,
        emphasis:{ lineStyle:{ width:4 } }, animation: false,
      };
      // 门架标记线（画在第一条轨迹上）
      if (idx === 0 && gantries?.length) {
        s.markLine = {
          silent: true,
          symbol: 'none',
          lineStyle: { color: '#ffa726', width: 1.5, type: 'dashed' },
          label: { color: '#ffa726', fontSize: 10, formatter: '{b}', position: 'insideEndTop' },
          data: gantries.map(g => ({
            yAxis: g.mileage,
            name: g.key,
          })),
        };
      }
      result.push(s);
    });
    if (gaps?.length) {
      gaps.forEach((g, gi) => {
        const a = tracks.find(t => t.trackId === g.fromTrack);
        const b = tracks.find(t => t.trackId === g.toTrack);
        if (!a || !b || !a.points?.length || !b.points?.length) return;
        const ae = a.points[a.points.length-1];
        const bs = b.points[0];
        const ds = g.ds_m || (bs.mileage - ae.mileage);
        const gapColor = ds < -10 ? '#ef5350' : ds > 0 ? '#66bb6a' : '#ffa726';
        result.push({
          type:'line', name:`gap_${gi}`, silent:true,
          data:[[ae.time_ms||ae.timeMs, ae.mileage], [bs.time_ms||bs.timeMs, bs.mileage]],
          lineStyle:{ color:gapColor, width:2.5, type:'dashed' },
          symbol:'diamond', symbolSize:8,
          label:{ show:gi===0, formatter:`Δs=${(ds).toFixed(0)}m\nΔt=${(g.dt_s||0).toFixed(1)}s`, color:TXT_PRI, fontSize:9, backgroundColor:'rgba(17,34,64,0.85)', borderRadius:3, padding:[2,6] },
          animation:false,
        });
      });
    }
    return { series: result, minM: minM_i, maxM: maxM_i };
  }, [tracks, gaps, selectedTrackId]);

  const tooltip = {
    trigger:'item',
    formatter: (p) => {
      if (p.seriesName?.startsWith('gap_')) {
        const gi = parseInt(p.seriesName.split('_')[1]);
        const g = gaps?.[gi];
        if (!g) return '';
        const dir = g.ds_m >= 0 ? '前进' : '后退';
        return `<b>拼接缝 #${gi+1}</b><br/>
          时间差 ${(g.dt_s||0).toFixed(1)}s &nbsp;|&nbsp; 里程差 ${(g.ds_m||0).toFixed(0)}m (${dir})<br/>
          融合分 ${(g.fusionScore||0).toFixed(3)} &nbsp;|&nbsp; DeepSim ${(g.deepSim||0).toFixed(3)}`;
      }
      const tr = tracks.find(t => t.trackId === p.seriesName);
      if (!tr || !tr.points) return '';
      const pt = tr.points[p.dataIndex];
      if (!pt) return '';
      const d = new Date(pt.time_ms||pt.timeMs).toISOString().slice(11,19);
      return `<b>${p.seriesName}</b><br/>时间 ${d}<br/>里程 ${(pt.mileage).toFixed(0)}m<br/>速度 ${(pt.speed).toFixed(1)}km/h<br/>车道 ${pt.lane}`;
    },
  };

  const pad = Math.max((maxM - minM) * 0.1, 500);
  const yMin = Math.floor((minM - pad) / 100) * 100;
  const yMax = Math.ceil((maxM + pad) / 100) * 100;

  return (
    <ReactECharts option={{
      tooltip, animation:false,
      grid:{ left:75, right:30, top:15, bottom:35 },
      xAxis:{ type:'time', name:'绝对时间', nameLocation:'center', nameGap:25, axisLabel:{ color:TXT_SEC, fontSize:10 }, splitLine:{ lineStyle:{ color:BORDER, type:'dotted' } } },
      yAxis:{ type:'value', name:'里程 (m)', min:yMin, max:yMax, nameLocation:'center', nameGap:55, axisLabel:{ color:TXT_SEC, fontSize:10 }, splitLine:{ lineStyle:{ color:BORDER, type:'dotted' } } },
      series,
    }} style={{ height:'100%', width:'100%' }} onEvents={{ click:onChartClick }} theme="dark" />
  );
}

function RadarChart({ gap }) {
  const indicators = useMemo(() => [
    { name:'时间连续性', max:1 }, { name:'里程连续性', max:1 },
    { name:'速度一致性', max:1 }, { name:'车道一致性', max:1 }, { name:'Deep Sim', max:1 },
  ], []);
  const option = useMemo(() => {
    if (!gap) return {};
    const v = [gap.timeScore??0, gap.mileageScore??0, gap.speedScore??0, gap.laneScore??0, gap.deepSim??0];
    return {
      radar:{ indicator:indicators, center:['50%','50%'], radius:'65%', axisName:{ color:TXT_SEC, fontSize:10 },
              splitArea:{ areaStyle:{ color:['rgba(79,195,247,0.02)','rgba(79,195,247,0.05)','rgba(79,195,247,0.09)'] } },
              splitLine:{ lineStyle:{ color:BORDER } }, axisLine:{ lineStyle:{ color:BORDER } } },
      series:[
        { type:'radar', symbol:'none', lineStyle:{ color:ACCENT, width:2 }, areaStyle:{ color:'rgba(0,188,212,0.25)' }, data:[{ value:v }] },
        { type:'radar', symbol:'none', lineStyle:{ color:BORDER, width:1, type:'dashed' }, areaStyle:{ color:'transparent' }, data:[{ value:[1,1,1,1,1] }] },
      ],
    };
  }, [gap, indicators]);
  if (!gap) return <div style={{ height:210, display:'flex', alignItems:'center', justifyContent:'center', color:'#5a7a9a', fontSize:12 }}>选择拼接组后显示</div>;
  return <div style={{ height:210 }}><ReactECharts option={option} style={{ height:'100%', width:'100%' }} theme="dark" /></div>;
}

function FeatureTable({ gap }) {
  if (!gap) return <div style={{ color:'#5a7a9a', fontSize:11, padding:4 }}>无数据</div>;
  const ds = gap.ds_m || 0;
  const dsDir = ds < -10 ? ' (后退)' : ds > 0 ? ' (前进)' : '';
  const rawMileage = `${ds.toFixed(1)}m${dsDir}`;
  const rows = [
    { label:'时间间隔', score:gap.timeScore, raw:`${gap.dt_s?.toFixed(1)||'-'}s` },
    { label:'里程间隔', score:gap.mileageScore, raw:rawMileage, warn: ds < -10 },
    { label:'速度跳变', score:gap.speedScore, raw:`${gap.dv?.toFixed(2)||'-'}km/h` },
    { label:'车道差',   score:gap.laneScore, raw:`${gap.dlane??'-'}` },
    { label:'Deep Sim', score:gap.deepSim, raw:gap.deepSim?.toFixed(4) },
    { label:'缝速 (km/h)', score:null, raw:`${gap.gapSpeed?.toFixed(1)||'-'}` },
  ];
  return <div style={{ display:'flex', flexDirection:'column', gap:3 }}>
    {rows.map(r => (
      <div key={r.label} style={{ display:'flex', alignItems:'center', justifyContent:'space-between', padding:'3px 8px', background:r.warn?'rgba(239,83,80,0.08)':BG_CARD, borderRadius:4, fontSize:11, border:`1px solid ${r.warn?'#ef5350':BORDER}` }}>
        <span style={{ color:r.warn?'#ef5350':TXT_SEC }}>{r.label}</span>
        <div style={{ display:'flex', alignItems:'center', gap:6 }}>
          {r.score !== null && <span style={{ color:r.score>0.7?'#4caf50':r.score>0.4?'#ffa726':'#ef5350', fontWeight:600 }}>{(r.score??0).toFixed(3)}</span>}
          <span style={{ color:r.warn?'#ef5350':'#5a7a9a', fontSize:10, fontFamily:'monospace' }}>{r.raw}</span>
        </div>
      </div>
    ))}
  </div>;
}

function ThresholdTable({ thresholds }) {
  if (!thresholds?.length) return <div style={{ color:'#5a7a9a', fontSize:12 }}>暂无阈值数据</div>;
  return <div>
    <div style={{ fontSize:12, fontWeight:600, color:TXT_SEC, marginBottom:4 }}>最优阈值 (Youden Index)</div>
    <table style={{ width:'100%', fontSize:10, borderCollapse:'collapse' }}>
      <thead><tr style={{ borderBottom:`1px solid ${BORDER}`, color:TXT_SEC }}>
        <th style={{ textAlign:'left', padding:'2px 4px' }}>特征</th><th style={{ textAlign:'center', padding:'2px 4px' }}>阈值</th><th style={{ textAlign:'center', padding:'2px 4px' }}>AUC</th><th style={{ textAlign:'center', padding:'2px 4px' }}>Youden</th>
      </tr></thead>
      <tbody>
        {thresholds.map((t,i) => (
          <tr key={i} style={{ borderBottom:`1px solid ${BORDER}` }}>
            <td style={{ padding:'2px 4px' }}>{t.display_name||t.feature}</td>
            <td style={{ textAlign:'center', padding:'2px 4px', fontFamily:'monospace' }}>{t.threshold?.toFixed(3)}</td>
            <td style={{ textAlign:'center', padding:'2px 4px' }}>{t.auc?.toFixed(4)}</td>
            <td style={{ textAlign:'center', padding:'2px 4px' }}>{t.youden?.toFixed(4)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  </div>;
}

function CandidateList({ groupDetail, onRefresh }) {
  const candidates = groupDetail?.gaps || [];
  if (!candidates.length) return <div style={{ color:'#5a7a9a', fontSize:11 }}>当前组无可选候选</div>;
  return <div style={{ display:'flex', flexDirection:'column', gap:3, maxHeight:120, overflowY:'auto' }}>
    {candidates.map((c, i) => (
      <div key={i} style={{ display:'flex', alignItems:'center', gap:4, padding:'3px 6px', background:BG_CARD, borderRadius:4, fontSize:10, border:`1px solid ${BORDER}` }}>
        <span style={{ fontFamily:'monospace', flex:1 }}>{c.fromTrack?.slice(-6)} → {c.toTrack?.slice(-6)}</span>
        <span style={{ color:'#5a7a9a' }}>{(c.fusionScore??0).toFixed(3)}</span>
      </div>
    ))}
  </div>;
}

function ActBtn({ label, color, onClick, disabled }) {
  return <button onClick={onClick} disabled={disabled}
    style={{ padding:'4px 12px', borderRadius:4, border:`1.5px solid ${disabled?BORDER:color}`, background:disabled?'transparent':`${color}15`, color:disabled?'#5a7a9a':color, fontWeight:600, fontSize:11, cursor:disabled?'not-allowed':'pointer', opacity:disabled?0.4:1, whiteSpace:'nowrap' }}
    onMouseEnter={e=>{if(!disabled)e.target.style.background=`${color}25`}} onMouseLeave={e=>{if(!disabled)e.target.style.background=`${color}15`}}>
    {label}</button>;
}

function ModeBtn({ active, onClick, label }) {
  return <button onClick={onClick}
    style={{ padding:'3px 12px', borderRadius:4, border:`1px solid ${active?ACCENT:BORDER}`, background:active?`${ACCENT}20`:'transparent', color:active?ACCENT:TXT_SEC, fontSize:11, fontWeight:500, cursor:'pointer' }}>
    {label}</button>;
}
