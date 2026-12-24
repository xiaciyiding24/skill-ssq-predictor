# 双色球预测系统 (SSQ Predictor)

<a id="top"></a>

![封面：双色球 概率实验室 — SSQ Predictor · 12-Model Ensemble](assets/cover.png)

> **中文** · 双色球号码分析：12 种数学模型加权集成，逐模型分解、回测验证与自我迭代；仅供娱乐，不保证中奖
>
> **English** · SSQ lottery analyzer: 12 weighted math models with per-model breakdowns, backtesting and self-iterating weights. For fun only — no guarantees

**Start here / 从这里开始** · [⚡ Quickstart / 30 秒上手](#quickstart) · [English](#english) · [Download ZIP / 下载](https://github.com/xiaciyiding24/skill-ssq-predictor/releases/latest/download/skill-ssq-predictor.zip) · [All 29 Skills / 全部合集](https://github.com/xiaciyiding24/xiaciyiding24)

**中文** · [English](#english)

---

<!-- quickstart:start -->
## ⚡ 30 秒上手 · 30-second quickstart

**1. 让 Agent 自己装（推荐）**：把本仓库链接发给支持 `SKILL.md` 的 Agent（Claude Code / Codex / WorkBuddy 等），直接说：

> 帮我安装这个 Skill：https://github.com/xiaciyiding24/skill-ssq-predictor。阅读 SKILL.md 后，用 ssq-predictor 分析下一期双色球号码，并解释各模型的依据。

**Let your Agent install it (English)**: send this repo URL to a `SKILL.md`-compatible Agent and say:

> Install this skill: https://github.com/xiaciyiding24/skill-ssq-predictor. Read SKILL.md and help me with my first task.

**2. 下载 ZIP / Download ZIP**

[![Download ZIP](https://img.shields.io/badge/Download_ZIP-2ea44f?style=for-the-badge&logo=github&logoColor=white)](https://github.com/xiaciyiding24/skill-ssq-predictor/releases/latest/download/skill-ssq-predictor.zip) [![All 29 Skills](https://img.shields.io/badge/All_29_Skills-0969da?style=for-the-badge&logo=github&logoColor=white)](https://github.com/xiaciyiding24/xiaciyiding24)

⭐ [喜欢就点个 Star / Star this repo](https://github.com/xiaciyiding24/skill-ssq-predictor/stargazers) — 你的 Star 会帮助更多人发现这个 Skill。/ Your star helps more people discover it.

解压后，把仓库根目录（`SKILL.md` 所在处）放进 Agent 的 Skills 目录；也可以从命令行安装：

```bash
# 一条命令安装（推荐，自动识别 SKILL.md）/ one-command install via skills CLI
npx skills@latest add xiaciyiding24/skill-ssq-predictor
# 或者 / or clone the repo
git clone https://github.com/xiaciyiding24/skill-ssq-predictor.git
```

**English**: unzip the download and put the repository root (where `SKILL.md` lives) into your Agent’s skills directory, or run the git clone command above.

**环境 / Requires**：Python · no API key · math research & entertainment only · [完整说明 / Docs ↓](#english) · [回到顶部 / Top ↑](#top)
<!-- quickstart:end -->

---
基于 **12 种数学模型集成** 与 **自我迭代机制** 的双色球预测工具。
当前版本: **v2.3**（开奖时程 + 逐模型对账 + JSON/可复现输出）

## ⚠️ 免责声明

双色球开奖为**独立随机事件**，任何数学模型都无法真正预测开奖结果。本工具仅供**数学研究、
统计分析学习与娱乐参考**，**不构成任何投注建议**。请理性对待彩票，量力而行。

## 功能特性

- 🎯 **12 种数学模型集成**: 频率分析、冷热号、遗漏值、马尔可夫链、贝叶斯推断、和值/奇偶/大小约束等
- 🔄 **自我迭代**: 基于历史预测准确率动态调整模型权重；v2.3 起优先按每个模型自己的 top 号单独对账
- 🧠 **逐模型分解**: `explain` 展示各模型权重与各自 top-6 红球/首选蓝球
- 🗓️ **开奖时程**: `next` 给出下期期号、开奖时间与倒计时；跨年自动切换期号
- 📡 **多数据源自动获取**: cwl.gov.cn 官方 API / 500.com / zhcw.com 中彩网，自动回退
- 🕒 **数据新鲜度检测**: 缓存超 3 天自动告警，提示先刷新再预测
- 🧩 **预测多样性约束**: 多组预测红球重叠 ≤ 4、蓝球不重复，避免雷同
- 🏆 **命中闭环**: 按官方规则自动判定奖级，`latest` 自动对账本期预测
- 🤖 **可集成**: 所有命令支持 `--json`（stdout 只有 JSON）、`--seed`（可复现）、`--offline`（离线）
- 📝 **详细理由说明**: 每组预测附带 10+ 维度分析理由
- 💾 **持久化存储**: 历史数据、预测记录、模型权重本地缓存

## 快速开始

### 环境要求

- Python 3.8+
- 依赖库: `requests`, `numpy`, `beautifulsoup4`, `lxml`, `scipy`

```bash
pip install requests numpy beautifulsoup4 lxml scipy
```

### 基本使用

```bash
# 预测下期 3 组号码
python scripts/ssq_predictor.py predict

# 预测 5 组号码并保存结果
python scripts/ssq_predictor.py predict --top-n 5 --save

# 获取最新开奖结果
python scripts/ssq_predictor.py latest

# 下期期号 / 开奖时间 / 倒计时
python scripts/ssq_predictor.py next

# 查看各模型权重与各自 top 号码
python scripts/ssq_predictor.py explain

# 可复现的预测（固定随机种子）
python scripts/ssq_predictor.py predict --top-n 5 --seed 42

# 机器可读输出（适合脚本/看板）
python scripts/ssq_predictor.py predict --json --offline
python scripts/ssq_predictor.py stats --json

# 刷新历史数据
python scripts/ssq_predictor.py fetch --count 300

# 自我迭代优化模型权重
python scripts/ssq_predictor.py iterate

# 评估历史预测准确率
python scripts/ssq_predictor.py evaluate

# 回测验证模型准确率和自我迭代效果
python scripts/ssq_predictor.py backtest

# 回测50期并保存详细结果
python scripts/ssq_predictor.py backtest --test-count 50 --save

# 综合统计分析 (遗漏排行/冷热号/区间分布/重号/数据健康)
python scripts/ssq_predictor.py stats

# 深度分析一组号码的合理性
python scripts/ssq_predictor.py analyze --reds 1 5 12 18 25 30 --blue 8

# 对比多组号码的综合指标
python scripts/ssq_predictor.py compare "01 05 12 18 25 30 08" "02 06 13 19 26 31 09"

# 自检测试 (含数据新鲜度检查)
python scripts/ssq_predictor.py self-test
```

## 命令列表

| 命令 | 说明 | 参数 |
|------|------|------|
| `predict` | 预测下一期开奖号码 | `--top-n N`, `--count N`, `--save` |
| `next` | 下期期号、开奖时间与倒计时 | `--count N` |
| `explain` | 各模型权重与各自 top-6 红球/首选蓝球 | `--count N` |
| `fetch` | 获取历史开奖数据 | `--count N` |
| `latest` | 获取最新一期开奖结果（含本期预测自动对账） | - |
| `iterate` | 执行自我迭代（优先逐模型对账） | - |
| `evaluate` | 评估历史预测准确率（含奖级统计） | - |
| `backtest` | 回测验证模型准确率和自我迭代效果 | `--test-count N`, `--train-count N`, `--no-iteration`, `--save` |
| `stats` | 综合统计分析 | `--count N`, `--save` |
| `analyze` | 深度分析单组号码合理性 | `--reds` (6个), `--blue`, `--count N` |
| `compare` | 对比多组号码并排名 | 号码组列表, `--count N` |
| `self-test` | 自检测试（不写入预测记录） | - |

公共参数：`--json`（stdout 只输出 JSON，日志走 stderr）、`--seed N`（固定随机种子）、
`--offline`（只读本地缓存）。

## 数学模型

| 模型 | 默认权重 | 原理 |
|------|----------|------|
| 频率分析 | 12% | 带时间衰减的历史出现频率 |
| 遗漏值分析 | 13% | 遗漏值越大，回归概率越高 |
| 贝叶斯推断 | 12% | Dirichlet 先验 + 观测更新 |
| 冷热号分析 | 10% | 热号追踪 + 冷号回补 |
| 马尔可夫链 | 10% | 基于上期号码的状态转移 |
| 和值约束 | 8% | 高斯分布约束和值范围 |
| 奇偶比约束 | 7% | 历史奇偶比分布加权 |
| 大小比约束 | 7% | 大(17-33)/小(1-16)比分布 |
| 连号分析 | 6% | 连号对出现频率 |
| 尾数分布 | 5% | 个位数分布规律 |
| AC值分析 | 5% | 差值集合大小约束 |
| 跨度分析 | 5% | 最大-最小值跨度分布 |

> 权重通过自我迭代动态调整，详见 `references/self-iteration.md`

## 数据来源

| 优先级 | 来源 | URL |
|--------|------|-----|
| 1 | 中国福彩官方 API | cwl.gov.cn |
| 2 | 500.com | datachart.500.com |
| 3 | 中彩网 | zhcw.com |
| 4 | 本地缓存 | data/history.json |

## 文件结构

```
skill-ssq-predictor/
├── SKILL.md                      # 技能定义文件
├── README.md                     # 本文件
├── references/
│   ├── data-source.md            # 数据获取方法详解
│   ├── math-models.md            # 12种数学模型原理
│   ├── self-iteration.md         # 自我迭代机制详解
│   └── output-examples.md        # 输出示例与解读
├── scripts/
│   └── ssq_predictor.py          # 核心预测脚本
└── data/                         # 运行时数据（自动生成）
    ├── history.json              # 历史开奖缓存
    ├── predictions.json          # 预测记录
    ├── model_weights.json        # 模型权重
    ├── iteration_log.json        # 迭代日志
    ├── prediction_*.json         # 预测结果快照 (--save)
    └── backtest_*.json           # 回测结果快照 (--save)
```

## 自我迭代机制

1. 每次预测后记录预测号码、对应期号，以及 12 个模型各自的 top-6 红球/首选蓝球（同期号去重）
2. 获取开奖结果后，逐条对比预测与实际结果（`latest` 自动对账）
3. 单条评分: `红球命中数 × 10 + 蓝球命中 × 30`，并按官方规则判定奖级（一至六等奖）
4. **逐模型调权**: 每个模型用自己的号码单独评分，优于模型平均则加权、弱于平均则减权，
   单次幅度 ≤ 5%，最后归一化
5. **旧记录回退**: 预测记录没有 `model_picks` 字段时，改用整体平均得分调整（v2.2 行为）

## 测试

```bash
python -m pytest -q
```

测试使用独立的模拟历史数据，不访问网络、不改写 `data/predictions.json`。



## 使用边界 / Usage boundaries

- **中文**：请先阅读 `SKILL.md` 与仓库内的 `references/`；核验输入、来源、假设与输出，再用于实际决策。涉及外部发送、提交、付款、投资或隐私数据时，最终操作由用户确认。
- **English**: Read `SKILL.md` and the repository references first. Verify inputs, sources, assumptions and outputs before acting. For external messages, submissions, payments, investments or private data, the user should make the final decision.

## 许可证

MIT License © 2026 xiaciyiding24 · 可自由使用、复制、修改、合并、发布、分发、再许可及销售，须保留版权与许可声明。见 [LICENSE](LICENSE)。
## English

**Double-color-ball lottery analyzer.** An ensemble of 12 mathematical models projects the next draw's most probable number combinations, with auto-fetching of draw history, next-draw time estimation, per-model breakdowns and self-iterating weight optimization. For entertainment only — no winning guarantee.

<p align="right"><sub><a href="#top">↑ 中文 / Back to top</a></sub></p>
