import React, { useMemo } from 'react';
import ReactECharts from 'echarts-for-react';

const INDICATORS = [
  { name: 'Δt (时间)', max: 1 },
  { name: 'Δs (里程)', max: 1 },
  { name: '|Δv| (速度)', max: 1 },
  { name: 'Δlane (车道)', max: 1 },
  { name: 'DeepSim', max: 1 },
];

function RadarChart({ gap, width = 260, height = 260 }) {
  const option = useMemo(() => {
    if (!gap) return {};

    const value = [
      gap.dt ?? 0,
      gap.ds ?? 0,
      gap.dv ?? 0,
      gap.dlane ?? 0,
      gap.deepSim ?? 0,
    ];

    return {
      tooltip: {
        trigger: 'item',
        formatter: () => {
          const lines = [
            `<b>特征吻合度</b>`,
            `Δt (时间差):     ${gap.dt?.toFixed(3) ?? '-'}  (原始: ${gap.dt_raw ?? '-'}s)`,
            `Δs (里程差):     ${gap.ds?.toFixed(3) ?? '-'}  (原始: ${gap.ds_raw ?? '-'}m)`,
            `|Δv| (速度跳变): ${gap.dv?.toFixed(3) ?? '-'}  (原始: ${gap.dv_raw ?? '-'}km/h)`,
            `Δlane (车道差):  ${gap.dlane?.toFixed(3) ?? '-'}  (原始: ${gap.dlane_raw ?? '-'})`,
            `DeepSim:         ${gap.deepSim?.toFixed(3) ?? '-'}  (原始: ${gap.deepSim_raw ?? '-'})`,
          ];
          return lines.join('<br/>');
        },
      },
      radar: {
        indicator: INDICATORS,
        center: ['50%', '50%'],
        radius: '65%',
        axisName: { color: '#333', fontSize: 11 },
        splitArea: { areaStyle: { color: ['rgba(78,121,167,0.02)', 'rgba(78,121,167,0.06)'] } },
      },
      series: [
        {
          type: 'radar',
          data: [
            {
              value,
              name: '吻合度',
              areaStyle: { color: 'rgba(78, 121, 167, 0.25)' },
              lineStyle: { color: '#4e79a7', width: 2 },
              itemStyle: { color: '#4e79a7' },
            },
            {
              value: [1, 1, 1, 1, 1],
              name: '参考线(满分)',
              lineStyle: { color: '#ccc', width: 1, type: 'dashed' },
              itemStyle: { color: '#ccc' },
              areaStyle: { color: 'transparent' },
              symbol: 'none',
            },
          ],
        },
      ],
    };
  }, [gap]);

  if (!gap) {
    return (
      <div style={{ width, height, display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#aaa', fontSize: 13 }}>
        选择拼接组后显示特征雷达图
      </div>
    );
  }

  return (
    <div style={{ width, height }}>
      <ReactECharts option={option} style={{ height: '100%', width: '100%' }} />
    </div>
  );
}

export default RadarChart;
