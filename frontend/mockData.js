/**
 * 轨迹拼接结果的数据结构与 Mock 数据
 *
 * 对应后端 trajectory_stitching.py 的输出：
 *   chains = [[0,1,2], [3], [4]]
 *   其中 0,1,2 属于同一 Group（拼接成功），3,4 各自为孤立组
 *
 * ── 字段说明 ──────────────────────────────────────────
 * @typedef {Object} TrajectoryPoint
 * @property {number}   t      - 时间 (秒)
 * @property {number}   m      - 里程 (米)
 * @property {number}   v      - 速度 (km/h)
 * @property {number}   lane   - 车道编号
 *
 * @typedef {Object} TrajectoryItem
 * @property {string}   id       - 片段或推断缝的唯一 ID
 * @property {string}   groupId  - 所属拼接组 ID
 * @property {boolean}  isGap    - true = 推断拼接缝, false = 实测轨迹段
 * @property {TrajectoryPoint[]} points - 数据点
 * @property {number}   [colorIndex] - 组内颜色索引（按组自动分配）
 */

/** 将所有轨迹段按拼接组组织成平面列表 */
const trajectoryItems = [
  // ────────── Group 1: 拼接成功的车辆 A (三段 + 两段推断缝) ──────────
  // 实测段 1
  {
    id: 'seg_a1',
    groupId: 'group_1',
    isGap: false,
    points: [
      { t: 0, m: 0.0, v: 50, lane: 1 },
      { t: 2, m: 27.8, v: 50, lane: 1 },
      { t: 4, m: 55.6, v: 50, lane: 1 },
      { t: 6, m: 83.3, v: 50, lane: 1 },
      { t: 8, m: 111.1, v: 50, lane: 1 },
      { t: 10, m: 138.9, v: 50, lane: 1 },
    ],
  },
  // 推断拼接缝 (seg_a1 → seg_a2)
  {
    id: 'gap_a1_a2',
    groupId: 'group_1',
    isGap: true,
    points: [
      { t: 10, m: 138.9, v: null, lane: null },   // 起点 = a1 终点
      { t: 15, m: 208.3, v: null, lane: null },    // 终点 = a2 起点
    ],
  },
  // 实测段 2
  {
    id: 'seg_a2',
    groupId: 'group_1',
    isGap: false,
    points: [
      { t: 15, m: 208.3, v: 52, lane: 1 },
      { t: 17, m: 237.2, v: 52, lane: 1 },
      { t: 19, m: 266.1, v: 52, lane: 1 },
      { t: 21, m: 295.0, v: 52, lane: 1 },
      { t: 23, m: 323.9, v: 52, lane: 1 },
      { t: 25, m: 352.8, v: 52, lane: 1 },
    ],
  },
  // 推断拼接缝 (seg_a2 → seg_a3)
  {
    id: 'gap_a2_a3',
    groupId: 'group_1',
    isGap: true,
    points: [
      { t: 25, m: 352.8, v: null, lane: null },
      { t: 30, m: 422.1, v: null, lane: null },
    ],
  },
  // 实测段 3
  {
    id: 'seg_a3',
    groupId: 'group_1',
    isGap: false,
    points: [
      { t: 30, m: 422.1, v: 48, lane: 2 },
      { t: 32, m: 448.8, v: 48, lane: 2 },
      { t: 34, m: 475.5, v: 48, lane: 2 },
      { t: 36, m: 502.1, v: 48, lane: 2 },
      { t: 38, m: 528.8, v: 48, lane: 2 },
      { t: 40, m: 555.5, v: 48, lane: 2 },
    ],
  },

  // ────────── Group 2: 干扰车辆 B (孤立段) ──────────
  {
    id: 'seg_b',
    groupId: 'group_2',
    isGap: false,
    points: [
      { t: 12, m: 147.2, v: 30, lane: 2 },
      { t: 14, m: 163.9, v: 30, lane: 2 },
      { t: 16, m: 180.6, v: 30, lane: 2 },
      { t: 18, m: 197.2, v: 30, lane: 2 },
    ],
  },

  // ────────── Group 3: 干扰车辆 C (孤立段) ──────────
  {
    id: 'seg_c',
    groupId: 'group_3',
    isGap: false,
    points: [
      { t: 28, m: 380.0, v: 80, lane: 1 },
      { t: 30, m: 424.4, v: 80, lane: 1 },
      { t: 32, m: 468.9, v: 80, lane: 1 },
    ],
  },
];

/** 按 groupId 聚合统计 */
function groupSummary(items) {
  const groups = {};
  for (const item of items) {
    if (!groups[item.groupId]) {
      groups[item.groupId] = { groupId: item.groupId, itemIds: [], segmentCount: 0, gapCount: 0 };
    }
    groups[item.groupId].itemIds.push(item.id);
    if (item.isGap) groups[item.groupId].gapCount++;
    else groups[item.groupId].segmentCount++;
  }
  return Object.values(groups).sort((a, b) => a.groupId.localeCompare(b.groupId));
}

/** 预定义色板 */
const GROUP_COLORS = [
  '#4e79a7', // 蓝
  '#f28e2b', // 橙
  '#e15759', // 红
  '#76b7b2', // 青
  '#59a14f', // 绿
  '#edc948', // 黄
];

export { trajectoryItems, groupSummary, GROUP_COLORS };
