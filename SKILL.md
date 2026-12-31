---
name: ssq-predictor
display_name: 双色球预测
display_name_en: SSQ Predictor
description_zh: "双色球历史数据统计实验与号码组合生成 Skill：提供 12 种模型的逐项说明、加权集成、历史回测与权重迭代。输出仅用于数学研究与娱乐；历史数据不能预测或保证未来中奖。"
description_en: "A statistical and entertainment skill for China’s Double Color Ball lottery: explains a 12-model ensemble, historical backtests and iterative model weighting. Outputs are experimental combinations only; past draws do not predict or guarantee future results."
description: "双色球历史数据统计实验 Skill。基于多数据源历史开奖记录执行 12 种模型加权分析，逐模型解释、回测与权重迭代，并可生成娱乐性号码组合。历史结果不代表未来概率，不承诺提高中奖率或中奖；仅供数学研究与娱乐。触发场景：预测双色球、分析开奖历史、模型回测、遗漏与区间走势等。"
  双色球预测 Skill。基于 12 种数学模型集成与自我迭代机制，
  从多数据源获取历史开奖记录，通过加权融合推演下一期最有概率中奖的三组号码。
  支持自动获取最新开奖结果、下期开奖时间推算、逐模型分解、自我迭代优化权重、
  回测验证、遗漏排行、区间走势分析、JSON 输出。
  触发词：「预测双色球」「双色球下一期号码」「分析双色球走势」「双色球预测」
  「获取最新双色球开奖结果」「双色球下期开奖时间」「双色球走势分析」「ssq prediction」
  「lottery forecast」「福彩双色球预测」「双色球遗漏」「双色球号码推荐」等。
version: 2.3.0
author: "Skill of Me"
license: MIT
allowed-tools: Bash, Read, Write, Edit, Glob, Grep, WebFetch
---

# 双色球预测 Skill (SSQ Predictor) v2.3

## ⚠️ 重要声明

双色球开奖为**独立随机事件**，任何数学模型都无法真正预测开奖结果。
本工具仅供**数学研究、统计分析学习与娱乐参考**，**不构成任何投注建议**。
请理性对待彩票，量力而行。

---

## ⚡ 执行模式

| 模式 | 条件 | 行为 |
|------|------|------|
| **Agent 自执行模式** | 无 Python 环境 | 按本文档方法论推理分析走势、输出版面描述 |
| **Python 加速模式** | Python + 依赖可用 | 运行 `python scripts/ssq_predictor.py <cmd>` |

---

## 双色球规则

- **红球**: 从 1-33 中选 6 个（不重复）
- **蓝球**: 从 1-16 中选 1 个
- **开奖**: 每周二、四、日 21:15

---

# 第一部分：Python 加速模式

## 环境检测

```bash
python --version && python -c "import requests, numpy; print('OK')" 2>/dev/null || echo "需要: pip install requests numpy beautifulsoup4 lxml scipy"
```

## 命令列表

| 命令 | 用途 |
|------|------|
| `python scripts/ssq_predictor.py predict` | 预测下期 3 组号码 |
| `python scripts/ssq_predictor.py predict --top-n 5 --save` | 预测 5 组并保存 |
| `python scripts/ssq_predictor.py predict --count 300` | 使用 300 期历史 |
| `python scripts/ssq_predictor.py next` | 下期期号、开奖时间与倒计时 |
| `python scripts/ssq_predictor.py explain` | 各模型权重与各自 top-6 红球/首选蓝球 |
| `python scripts/ssq_predictor.py fetch --count 200` | 刷新历史数据 |
| `python scripts/ssq_predictor.py iterate` | 自我迭代优化权重（优先逐模型对账） |
| `python scripts/ssq_predictor.py backtest` | 回测 20 期 |
| `python scripts/ssq_predictor.py backtest --test-count 50 --save` | 回测 50 期并保存 |
| `python scripts/ssq_predictor.py stats` | 综合统计（遗漏排行/区间分布/重号/数据健康） |
| `python scripts/ssq_predictor.py self-test` | 自检测试（不写入预测记录） |
| `python scripts/ssq_predictor.py analyze --reds 1 5 12 18 25 30 --blue 8` | 深度分析单组号码合理性 |
| `python scripts/ssq_predictor.py compare "01 05 12 18 25 30 08" "02 06 13 19 26 31 09"` | 对比多组号码并排名 |
| `python scripts/ssq_predictor.py latest` | 获取最新开奖 + 本期预测自动对账 |
| `python scripts/ssq_predictor.py evaluate` | 评估历史预测准确率（含奖级统计） |

### 公共参数（所有命令可用）

| 参数 | 作用 |
|------|------|
| `--json` | 输出机器可读 JSON，stdout 只有一份 JSON（运行日志走 stderr） |
| `--seed N` | 固定随机种子，预测结果可复现 |
| `--offline` | 离线模式，只读本地缓存，不访问网络 |

示例：`python scripts/ssq_predictor.py predict --top-n 5 --seed 42 --json`

## v2.3 新特性

- **开奖时程**: `next` 给出下期期号、开奖时刻与倒计时；跨年自动回到 `YYYY001`，不再出现 `2025152` 这类不存在的期号。
- **逐模型对账**: 每次预测把 12 个模型各自的 top-6 红球/首选蓝球一并落盘；`iterate` 优先按模型分别评分调权（`mode=per_model`），旧记录没有该字段时自动回退整体得分（`mode=ensemble`）。`explain` 可直接查看各模型当期选择。
- **可复现与可集成**: 新增 `--json` / `--seed` / `--offline`；JSON 结果含下期信息、数据新鲜度、逐模型号码，便于脚本与看板消费。
- **统一分析口径**: `analyze` 与 `compare` 共用同一套 9 维评分；`compare` 输出排名。补上红球重复、数量、范围与蓝球范围的输入校验。
- **自检不污染**: `self-test` 改为 `record=False`，不再写入 `predictions.json`；新增期号解析、下期推算、逐模型号码与输入校验检查项。

---

# 第二部分：Agent 自执行模式

当 Python 环境不可用时，agent 按以下方法论自行推理分析。

## 2.1 获取数据

告知用户手动提供以下任一格式的数据：
1. 粘贴最近 50-200 期开奖记录（每行: 期号 日期 红1 红2...红6 蓝球）
2. 提供最新一期开奖号码
3. 使用已缓存的数据文件 `data/history.json`

## 2.2 分析维度

### 频率分析
统计每个号码在全部历史中的出现次数。出现频率高的号码在概率上有"惯性"。

方法：对红球 1-33 和蓝球 1-16 分别计数，近 50 期给予 1.5× 权重。

### 遗漏值分析
计算每个号码距离上次出现的期数（遗漏值）。遗漏值超过历史平均遗漏值的号码回补概率升高。

平均遗漏值 ≈ 历史期数 × 6 / 33（红球），历史期数 / 16（蓝球）。

### 冷热号
- **热号（近 10 期出现）**: 短期趋势，可能延续
- **温号（近 10-20 期出现）**: 正常水平
- **冷号（近 30 期未出现）**: 有回归需求

### 和值约束
6 个红球和值历史均值约 100-105，常见范围 80-125。推荐预测的和值应在此范围内。

### 奇偶比
常见奇偶比: 3:3（最频繁，约 33%）、2:4、4:2。

### 大小比
大号(17-33) vs 小号(1-16)。常见比例: 3:3、2:4、4:2。

### 连号
约 65% 的期数包含至少一对连号（如 05-06）。推荐至少保留一组含连号的预测。

### 区间分布
将 1-33 分为三个区间：
- 一区(1-11): 约 2 个
- 二区(12-22): 约 2 个
- 三区(23-33): 约 2 个
避免某一区间号码过多或过少。

### 重号
与上期重复的号码。平均每期有 1-2 个重号。

### 跨度（极距）
最大红球 - 最小红球。常见范围 18-30，均值约 25。

### AC 值
两两差值不同值个数 - 5。常见范围 6-10，均值约 8。

### 蓝球独立分析
蓝球 16 选 1，每一期都是独立事件。观察近期走势（冷热交替、区域偏好）。

## 2.3 推荐预测策略

基于以上分析，生成 3 组预测号码：

1. **第 1 组（均衡型）**: 综合所有维度，按概率分布加权采样
   - 和值 90-115、奇偶比 3:3 或 2:4、大小比 3:3
   - 含 1-2 个热号 + 1-2 个冷号 + 1 对连号
   - 蓝球选近期遗漏较短的热号

2. **第 2 组（冷号回补型）**: 重点追遗漏值高的冷号
   - 含 2-3 个遗漏 15 期以上的冷号
   - 和值稍低 85-105
   - 蓝球选遗漏超过平均的冷号

3. **第 3 组（热号追踪型）**: 重点追近 5 期热号
   - 含 3-4 个近 5 期内出现过的热号
   - 和值 95-115
   - 蓝球选近 10 期最热的号码

## 2.4 输出格式

每次分析输出需包含：
1. 最新开奖信息（期号/日期/号码）
2. 关键统计数据（遗漏排行 Top10、冷热号、区间分布）
3. 三组预测号码 + 详细理由
4. 免责声明

---

# 第三部分：数学模型参考

| 模型 | 默认权重 | 原理 |
|------|----------|------|
| 频率分析 | 12% | 带时间衰减的历史出现频率 |
| 遗漏值分析 | 13% | 遗漏越大回归概率越高 |
| 贝叶斯推断 | 12% | Dirichlet 先验 + 观测更新 |
| 冷热号分析 | 10% | 热号追踪 + 冷号回补 |
| 马尔可夫链 | 10% | 基于上期状态转移 |
| 和值约束 | 8% | 高斯分布约束 |
| 奇偶比 | 7% | 常见比例 3:3/2:4/4:2 |
| 大小比 | 7% | 大(17-33)/小(1-16) |
| 连号分析 | 6% | 连号对频率 |
| 尾数分布 | 5% | 个位数分布 |
| AC 值 | 5% | 差值集合大小 |
| 跨度分析 | 5% | 最大-最小跨度 |

> 权重通过自我迭代动态调整。详见 `references/math-models.md`

---

## 数据来源

| 优先级 | 来源 | URL |
|--------|------|-----|
| 1 | 中国福彩官方 API | cwl.gov.cn |
| 2 | 500.com | datachart.500.com |
| 3 | 中彩网 zhcw.com | zhcw.com |
| 4 | 本地缓存 | data/history.json |

---

## 自我迭代机制

1. 记录每次预测号码、对应期号，以及 12 个模型各自的 top-6 红球/首选蓝球
2. 开奖后逐条对比预测与实际的命中数
3. 单条评分: 红球命中数 × 10 + 蓝球命中 × 30
4. **逐模型调权（v2.3 首选）**: 每个模型用自己的号码单独评分，优于模型平均则加权、弱于平均则减权，单次幅度 ≤ 5%，再归一化
5. **整体回退（旧记录）**: 预测记录没有 `model_picks` 字段时，退回按整体得分调整（表现好增强前 3 名权重，表现一般向均匀分布靠拢）
6. 权重保存在 `data/model_weights.json`，迭代明细写入 `data/iteration_log.json`

---

## 局限性声明

1. 双色球为独立随机事件，**无法真正预测**
2. 所有模型均为统计学启发式方法，不保证准确率
3. 回测结果不代表未来表现
4. 本工具仅供数学研究与娱乐参考，**不构成任何投注建议**

---

*本 Skill 由 ssq-predictor v2.3 提供 — 仅供数学研究与娱乐参考*

## 变更日志 (v2.3)

1. **期号与时程**: 新增 `parse_issue` / `next_draw_datetime` / `next_issue_for` / `next_draw_info`；修复 12 月底仍 `seq+1` 导致跨年期号错误；新增 `next` 命令。
2. **逐模型自我迭代**: `EnsemblePredictor.model_picks()` 输出 12 个模型各自的 top-6 红球与首选蓝球；预测记录新增 `model_picks`；`iterate` 优先按模型对账（`_per_model_stats` + `_update_weights_per_model`），无该字段时回退 `_update_weights_by_score`。新增 `explain` 命令。
3. **CLI 能力**: 所有命令支持 `--json` / `--seed` / `--offline`；日志改走 stderr，保证 JSON 可解析；`--top-n` 上限 16、计数参数只接受正整数；`predict` 结果返回下期信息、数据新鲜度与逐模型号码。
4. **校验与评分统一**: 新增 `validate_combination` 与 `analyze_combination`；`analyze` 覆盖红球重复/数量/范围与蓝球范围校验；`compare` 使用同一套评分并输出排名；修复未知蓝球在输出时 `:02d` 崩溃。
5. **缺陷修复**: 第一组蓝球改为使用降权后的概率（此前降权结果被丢弃）；`self-test` 不再写入预测记录；数据源/缓存/模型失败信息改走 stderr。
6. **数据与文档**: 内置历史缓存刷新至 300 期（最近一期 2026127）；同步 README 与 references；测试 49 → 117 个用例全绿。
