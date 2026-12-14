# 自我迭代机制详解

## 概述

自我迭代是本系统的核心特色：通过持续追踪预测准确率，动态调整 12 个模型的权重，
使整体预测能力随时间推移逐步优化。

## 迭代流程

```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  记录预测    │ ──> │ 获取开奖结果  │ ──> │  评估准确率   │ ──> │  调整权重    │
│  (predictions) │     │  (history)    │     │  (evaluate)  │     │  (iterate)   │
└─────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
                                                │                      │
                                                v                      v
                                         ┌──────────────┐     ┌──────────────┐
                                         │  评分计算     │     │  保存新权重   │
                                         │  (scoring)   │     │  (weights)   │
                                         └──────────────┘     └──────────────┘
```

## 评分体系

### 单次预测评分

```python
red_hits = len(预测红球 ∩ 实际红球)   # 0-6
blue_hit = 1 if 预测蓝球 == 实际蓝球 else 0  # 0 or 1

score = red_hits × 10 + blue_hit × 30
```

### 评分示例

| 预测红球 | 实际红球 | red_hits | 预测蓝球 | 实际蓝球 | blue_hit | score |
|----------|----------|----------|----------|----------|----------|-------|
| 1,5,12,18,25,30 | 1,5,12,20,28,33 | 3 | 8 | 8 | 1 | 60 |
| 3,7,15,22,29,31 | 1,5,12,20,28,33 | 0 | 8 | 8 | 1 | 30 |
| 1,5,12,18,25,30 | 1,5,12,20,28,33 | 3 | 8 | 12 | 0 | 30 |

### 理论最大分
- 全中: 6×10 + 1×30 = **90 分**
- 纯随机期望: ~1.8×10 + 0.0625×30 ≈ **20 分**

## 权重调整算法

### v2.3 首选：逐模型对账

每次预测时，12 个模型各自的 top-6 红球与首选蓝球会写入预测记录（`model_picks`）。
迭代时为每个模型单独计算命中与得分：

```python
# 每个模型的分数
model_score = len(model_reds ∩ actual_reds) * 10 + (model_blue == actual_blue) * 30

overall = mean(all_model_scores)
rel = model_score_avg / overall          # 1.0 表示与模型平均持平
factor = 1 + learning_rate * 2 * (rel - 1)
factor = clamp(factor, 1 - learning_rate, 1 + learning_rate)  # 单次 ±5%
new_weight = old_weight * factor
```

最后归一化。这样"这期谁猜得准"直接由各模型自己的号码回答，
而不是拿整体得分当作所有模型的代理。

```python
learning_rate = 0.05
```

### 回退路径：整体得分（v2.2 行为）

旧预测记录没有 `model_picks`（或模型集合对不上）时，退化为整体得分调整：

```python
if avg_score >= 30:  # 表现好
    # 增强高权重模型，削弱低权重模型
    for top_3_models:
        weight *= (1 + learning_rate)
    for other_models:
        weight *= (1 - learning_rate * 0.5)
else:  # 表现一般
    # 向均匀分布靠拢
    uniform = 1.0 / num_models
    for each_model:
        weight = weight * (1 - learning_rate) + uniform * learning_rate
```

迭代结果里的 `mode` 字段说明走了哪条路径：`per_model` 或 `ensemble`。

### 限幅与归一化

每次调整都先限幅再归一化，避免单期波动让某个模型权重失控：

```python
total = sum(all_weights)
for each_model:
    weight /= total
```

## 数据存储

### predictions.json

```json
[
  {
    "timestamp": "2026-11-06T21:00:00",
    "target_issue": "2026128",
    "reds": [1, 5, 12, 18, 25, 30],
    "blue": 8,
    "confidence": 12.5,
    "model_weights": {"frequency": 0.12, "...": 0.0},
    "model_picks": {
      "frequency": {"reds": [2, 6, 9, 10, 24, 30], "blue": 5},
      "gap": {"reds": [3, 7, 10, 19, 28, 32], "blue": 14}
    }
  }
]
```

`model_picks` 为 v2.3 新增；旧记录没有该字段时，迭代会自动走回退路径。

### model_weights.json

```json
{
  "frequency": 0.13,
  "hot_cold": 0.09,
  "gap": 0.14,
  ...
}
```

### iteration_log.json

```json
[
  {
    "timestamp": "2026-11-08T22:00:00",
    "evaluations_count": 5,
    "avg_score": 35.0,
    "avg_red_hits": 2.2,
    "blue_hit_rate": 0.2,
    "mode": "per_model",
    "model_stats": {
      "gap": {"evaluations": 5, "avg_score": 42.0, "avg_red_hits": 2.4, "blue_hit_rate": 0.4}
    },
    "old_weights": {"...": 0.0},
    "new_weights": {"...": 0.0},
    "weight_changes": {"frequency": 0.006, "gap": -0.003}
  }
]
```

## 迭代条件

| 条件 | 行为 |
|------|------|
| 预测记录 < 3 条 | 不迭代，提示数据不足 |
| 有结果的预测 < 3 条 | 不迭代，提示等待开奖 |
| 有结果的预测 ≥ 3 条 | 执行迭代 |

## 收敛性分析

### 理论预期
- 初期权重波动较大
- 10-20 次迭代后趋于稳定
- 权重变化幅度逐渐减小

### 实际限制
- 双色球本质随机，无模型能持续"准确"
- 权重调整更多反映"近期哪种模型碰巧更准"
- 不应期望迭代后准确率显著提升

## 评估指标

运行 `python ssq_predictor.py evaluate` 查看：

| 指标 | 说明 |
|------|------|
| total_predictions | 总预测次数 |
| evaluated | 可评估数（已有开奖结果的） |
| avg_red_hits | 平均红球命中数 |
| blue_hit_rate | 蓝球命中率 |
| red_hit_distribution | 红球命中数分布 |
| best_prediction | 最佳一次预测 |

## 最佳实践

1. **定期迭代**: 每次开奖后运行 `iterate`
2. **足够数据**: 至少积累 5-10 次预测后再迭代
3. **观察趋势**: 关注权重变化趋势而非单次结果
4. **理性看待**: 迭代优化的是模型权重，不改变随机本质
