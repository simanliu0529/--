# 轨迹特征分析

保留特征提取、同驾驶员候选匹配与可视化相关代码与结果。原始数据集已移除。

## 环境

```bash
pip install -r requirements.txt
```

## 主要结果

- 同驾驶员 / 高相似轨迹候选：`artifacts/same_driver/`
- 配对可视化：`artifacts/same_driver/similar_pairs_viz.html`
- 单对图片：`artifacts/same_driver/pair_plots/`
- 向量与模型（若已训练）：`artifacts/embeddings/`、`artifacts/checkpoints/`

## 常用脚本

```bash
# 同驾驶员候选（需自行准备 Tr_fiber.jsonl 等数据）
python find_same_driver.py

# 高相似配对可视化
python viz_similar_pairs.py

# Streamlit 交互页（依赖已有 embeddings）
streamlit run app.py
```
