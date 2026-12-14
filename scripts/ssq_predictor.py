#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双色球预测系统 (SSQ Predictor)
==============================
基于多模型集成与自我迭代的双色球预测工具。

数据来源:
  1. cwl.gov.cn (中国福彩官方 API, 首选)
  2. 500.com (备用)
  3. zhcw.com (中彩网, 用户指定来源, 备选; 站点改版后常无法解析)
  4. 本地缓存 (离线模式)

数学模型:
  - 频率分析 (Frequency Analysis)
  - 冷热号分析 (Hot/Cold Analysis)
  - 遗漏值分析 (Gap/Missing Value Analysis)
  - 马尔可夫链 (Markov Chain)
  - 贝叶斯推断 (Bayesian Inference)
  - 和值约束 (Sum Value Constraint)
  - 奇偶比约束 (Odd/Even Ratio)
  - 大小比约束 (Big/Small Ratio)
  - 连号分析 (Consecutive Numbers)
  - 尾数分布 (Tail Number Distribution)
  - AC值分析 (AC Value)
  - 跨度分析 (Span Analysis)

⚠️ 免责声明: 双色球为随机事件，本工具仅供数学研究与娱乐参考，不构成投注建议。
"""

import argparse
import json
import os
import re
import sys
import time
import random
import math
from datetime import datetime, timedelta, date, time as dt_time
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
from typing import List, Dict, Tuple, Optional, Any

__version__ = "2.3.0"

# Third-party imports (graceful degradation)
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# Windows 控制台 (GBK) 无法编码 emoji 等字符时会抛 UnicodeEncodeError，
# 这里将 stdout/stderr 的错误处理改为 replace，保证输出不崩溃。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError, OSError):
        pass


# ============================================================================
# 常量定义
# ============================================================================
SKILL_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = SKILL_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_FILE = DATA_DIR / "history.json"
PREDICTIONS_FILE = DATA_DIR / "predictions.json"
WEIGHTS_FILE = DATA_DIR / "model_weights.json"

RED_MIN, RED_MAX = 1, 33
BLUE_MIN, BLUE_MAX = 1, 16
RED_COUNT = 6
BLUE_COUNT = 1

# 数据源 URL
URL_CWL_API = "https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice"
URL_ZHCW = "https://www.zhcw.com/kjxx/ssq/kjxq/"
URL_500_HISTORY = "https://datachart.500.com/ssq/history/newinc/history.php"

# 默认模型权重 (会在自我迭代中动态调整)
DEFAULT_WEIGHTS = {
    "frequency":       0.12,
    "hot_cold":        0.10,
    "gap":             0.13,
    "markov":          0.10,
    "bayesian":        0.12,
    "sum_value":       0.08,
    "odd_even":        0.07,
    "big_small":       0.07,
    "consecutive":     0.06,
    "tail_number":     0.05,
    "ac_value":        0.05,
    "span":            0.05,
}

# 和值统计范围 (6个红球和值)
SUM_MEAN = 102
SUM_STD = 18
SUM_LOW, SUM_HIGH = 80, 125

# 数据新鲜度阈值 [NEW v2.2]: 双色球每周二/四/日开奖，缓存超过该天数视为陈旧
STALE_THRESHOLD_DAYS = 3

# 预测组多样性约束 [NEW v2.2]: 任意两组红球最大重叠个数 (至少 2 个不同)
MAX_RED_OVERLAP = 4

# 奇偶比常见分布
ODD_EVEN_RATIOS = [(3, 3), (2, 4), (4, 2), (1, 5), (5, 1)]

# 大小比 (1-16小, 17-33大)
BIG_SMALL_RATIOS = [(3, 3), (2, 4), (4, 2), (1, 5), (5, 1)]

REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json, text/html, */*",
    "Referer": "https://www.cwl.gov.cn/ygkj/wqkjgg/",
}

# 开奖时程 [NEW v2.3]: 每周二/四/日 21:15 (周一=0)
DRAW_WEEKDAYS = (1, 3, 6)
DRAW_CLOCK = dt_time(21, 15)
WEEKDAY_LABELS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


# ============================================================================
# 期号 / 开奖时程 [NEW v2.3]
# ============================================================================
def parse_issue(issue: Any) -> Optional[Tuple[int, int]]:
    """解析期号 `YYYYNNN`，返回 (年, 期次)；非法返回 None。"""
    m = re.fullmatch(r"(\d{4})(\d{3})", str(issue or "").strip())
    if not m:
        return None
    year, seq = int(m.group(1)), int(m.group(2))
    if not (2000 <= year <= 2099) or seq <= 0:
        return None
    return year, seq


def parse_draw_date(text: Any) -> Optional[date]:
    """解析开奖日期：兼容 `2026-11-05(四)` / `2026-11-05` / `2026/11/05`。"""
    if not text:
        return None
    m = re.match(r"\s*(\d{4})[-/](\d{1,2})[-/](\d{1,2})", str(text))
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def next_draw_datetime(latest_date: date) -> datetime:
    """给定上期开奖日，返回其后的下一个开奖时刻（周二/四/日 21:15）。"""
    d = latest_date + timedelta(days=1)
    while d.weekday() not in DRAW_WEEKDAYS:
        d += timedelta(days=1)
    return datetime.combine(d, DRAW_CLOCK)


def next_issue_for(latest: Dict) -> str:
    """由最新一期推算下期期号，跨年时回到 `YYYY001`。

    旧实现只做 `seq + 1`，12 月底会推出 `2025152` 这种不存在的期号。
    这里优先用开奖日期判断跨年（12/30 周四 → 次年 01/01），
    日期不可解析时退回 `seq + 1`。
    """
    parsed = parse_issue(latest.get("issue"))
    if not parsed:
        return "unknown"
    year, seq = parsed
    latest_date = parse_draw_date(latest.get("date"))
    if latest_date:
        nxt = next_draw_datetime(latest_date)
        if nxt.year > year:
            return f"{nxt.year}001"
    return f"{year}{seq + 1:03d}"


def next_draw_info(latest: Dict, now: Optional[datetime] = None) -> Dict:
    """下期期号 + 开奖时间 + 倒计时，供 `next` 命令与 predict 输出使用。"""
    now = now or datetime.now()
    latest_date = parse_draw_date(latest.get("date"))
    info = {
        "latest_issue": latest.get("issue"),
        "latest_date": latest.get("date"),
        "next_issue": next_issue_for(latest),
        "next_draw_at": None,
        "weekday": None,
        "hours_until": None,
        "is_draw_imminent": False,
    }
    if latest_date:
        nxt = next_draw_datetime(latest_date)
        hours = (nxt - now).total_seconds() / 3600
        info.update({
            "next_draw_at": nxt.isoformat(sep=" ", timespec="minutes"),
            "weekday": WEEKDAY_LABELS[nxt.weekday()],
            "hours_until": round(hours, 1),
            "is_draw_imminent": 0 <= hours <= 24,
        })
    return info


# ============================================================================
# 数据获取模块
# ============================================================================
def log(message: str):
    """运行期日志走 stderr，保证 `--json` 的 stdout 只有一份合法 JSON。"""
    print(message, file=sys.stderr)


class DataFetcher:
    """从多个数据源获取双色球历史开奖数据，支持自动回退。"""

    def __init__(self):
        self.session = None
        if HAS_REQUESTS:
            self.session = requests.Session()
            self.session.headers.update(REQUEST_HEADERS)

    def _get(self, url: str, params: Optional[Dict] = None, retries: int = 2):
        """带简单重试的 GET 请求 (指数退避)，失败时抛出最后一次异常。"""
        last_err = None
        for attempt in range(retries + 1):
            try:
                resp = self.session.get(url, params=params, timeout=15)
                resp.raise_for_status()
                return resp
            except Exception as e:
                last_err = e
                if attempt < retries:
                    time.sleep(1.0 * (attempt + 1))
        raise last_err

    def fetch_all(self, count: int = 200, offline: bool = False) -> List[Dict]:
        """获取历史开奖数据，依次尝试多个数据源。

        offline=True 时跳过全部网络源，只读本地缓存（供离线环境与测试使用）。
        """
        draw_list = []

        if offline:
            draw_list = self._load_cache()
            if draw_list:
                log(f"[数据获取] 离线模式：使用本地缓存 {len(draw_list)} 期数据")
                fresh = cache_freshness()
                if fresh["is_stale"] and fresh.get("hint"):
                    log(f"[数据获取] ⚠️ {fresh['hint']}")
                return draw_list[:count]
            log("[数据获取] 离线模式：本地无缓存，请先联网运行 fetch")
            return []

        # 源1: cwl.gov.cn 官方 API
        if HAS_REQUESTS:
            draw_list = self._fetch_from_cwl(count)
            if draw_list:
                log(f"[数据获取] 成功从 cwl.gov.cn 获取 {len(draw_list)} 期数据")
                self._save_cache(draw_list)
                return draw_list

        # 源2: 500.com 历史数据
        if HAS_REQUESTS and HAS_BS4 and not draw_list:
            draw_list = self._fetch_from_500(count)
            if draw_list:
                log(f"[数据获取] 成功从 500.com 获取 {len(draw_list)} 期数据")
                self._save_cache(draw_list)
                return draw_list

        # 源3: zhcw.com (用户指定来源)
        if HAS_REQUESTS and HAS_BS4 and not draw_list:
            draw_list = self._fetch_from_zhcw(count)
            if draw_list:
                log(f"[数据获取] 成功从 zhcw.com 获取 {len(draw_list)} 期数据")
                self._save_cache(draw_list)
                return draw_list

        # 源4: 本地缓存
        draw_list = self._load_cache()
        if draw_list:
            log(f"[数据获取] 使用本地缓存 {len(draw_list)} 期数据 (网络源不可用)")
            fresh = cache_freshness()
            if fresh["is_stale"] and fresh.get("hint"):
                log(f"[数据获取] ⚠️ {fresh['hint']}")
            return draw_list[:count]

        log("[数据获取] 错误: 无法获取任何数据，且无本地缓存")
        return []

    def _fetch_from_cwl(self, count: int) -> List[Dict]:
        """从中国福彩官方 API 获取数据。"""
        try:
            # cwl.gov.cn 使用 pageNo/pageSize 分页参数
            page_size = min(count, 100)
            page_no = 1
            draws = []
            pages_needed = (count + page_size - 1) // page_size

            for _ in range(pages_needed):
                params = {
                    "name": "ssq",
                    "pageNo": str(page_no),
                    "pageSize": str(page_size),
                    "systemType": "PC",
                }
                resp = self._get(URL_CWL_API, params=params)
                data = resp.json()

                # resultCode 为 0 或 None 时表示成功
                result_code = data.get("resultCode")
                if result_code not in (0, None):
                    log(f"[cwl.gov.cn] API返回错误: {data.get('errorMessage', '未知')}")
                    break

                result = data.get("result", [])
                if not result:
                    break

                for item in result:
                    code = item.get("code", "")
                    red_str = item.get("red", "")
                    blue_str = item.get("blue", "")
                    date_str = item.get("date", "")

                    reds = sorted([int(x) for x in red_str.split(",") if x.strip().isdigit()])
                    blues = [int(x) for x in blue_str.split(",") if x.strip().isdigit()]

                    if len(reds) == RED_COUNT and len(blues) >= 1:
                        draws.append({
                            "issue": code,
                            "date": date_str,
                            "reds": reds,
                            "blue": blues[0],
                            "source": "cwl.gov.cn",
                        })

                page_no += 1
                # 避免请求过快
                time.sleep(0.3)

            # 按期号排序 (降序: 最新在前)
            draws.sort(key=lambda x: x["issue"], reverse=True)
            # 去重 (按期号)
            seen = set()
            unique_draws = []
            for d in draws:
                if d["issue"] not in seen:
                    seen.add(d["issue"])
                    unique_draws.append(d)
            return unique_draws[:count]

        except Exception as e:
            log(f"[cwl.gov.cn] 获取失败: {e}")
            return []

    def _fetch_from_500(self, count: int) -> List[Dict]:
        """从 500.com 获取历史数据。"""
        try:
            params = {
                "start": "00001",
                "end": "99999",
                "limit": str(count),
            }
            resp = self._get(URL_500_HISTORY, params=params)
            resp.encoding = "gb2312"

            soup = BeautifulSoup(resp.text, "lxml")
            draws = []
            tbody = soup.find("tbody", class_="t_tr1")
            if not tbody:
                rows = soup.select("tr.t_tr1")
            else:
                rows = tbody.find_all("tr", class_="t_tr1")

            for row in rows:
                cells = row.find_all("td")
                if len(cells) < 8:
                    continue
                issue = cells[0].get_text(strip=True)
                red_balls = []
                for i in range(1, 7):
                    txt = cells[i].get_text(strip=True)
                    if txt.isdigit():
                        red_balls.append(int(txt))
                blue_txt = cells[7].get_text(strip=True)
                blue = int(blue_txt) if blue_txt.isdigit() else None
                date_txt = cells[-1].get_text(strip=True) if len(cells) > 8 else ""

                if len(red_balls) == RED_COUNT and blue is not None:
                    draws.append({
                        "issue": issue,
                        "date": date_txt,
                        "reds": sorted(red_balls),
                        "blue": blue,
                        "source": "500.com",
                    })

            draws.sort(key=lambda x: x["issue"], reverse=True)
            return draws[:count]

        except Exception as e:
            log(f"[500.com] 获取失败: {e}")
            return []

    def _fetch_from_zhcw(self, count: int) -> List[Dict]:
        """从中彩网 zhcw.com 获取数据 (用户指定来源)。"""
        try:
            resp = self._get(URL_ZHCW)

            soup = BeautifulSoup(resp.text, "lxml")
            draws = []

            # 尝试多种表格选择器
            tables = soup.select("table.kj_table, table.result-table, table")
            for table in tables:
                rows = table.find_all("tr")
                for row in rows:
                    cells = row.find_all(["td", "th"])
                    if len(cells) < 8:
                        continue
                    text_cells = [c.get_text(strip=True) for c in cells]
                    # 尝试解析: 期号 + 6红球 + 1蓝球 + 日期
                    issue = text_cells[0]
                    if not issue.isdigit():
                        continue
                    red_balls = []
                    for i in range(1, 7):
                        if text_cells[i].isdigit():
                            red_balls.append(int(text_cells[i]))
                    blue_txt = text_cells[7]
                    blue = int(blue_txt) if blue_txt.isdigit() else None

                    if len(red_balls) == RED_COUNT and blue is not None:
                        date_txt = text_cells[-1] if len(text_cells) > 8 else ""
                        draws.append({
                            "issue": issue,
                            "date": date_txt,
                            "reds": sorted(red_balls),
                            "blue": blue,
                            "source": "zhcw.com",
                        })

            draws.sort(key=lambda x: x["issue"], reverse=True)
            if len(draws) > count:
                draws = draws[:count]
            return draws

        except Exception as e:
            log(f"[zhcw.com] 获取失败: {e}")
            return []

    def _save_cache(self, draws: List[Dict]):
        """保存数据到本地缓存。

        与已有缓存按期号合并后再写入，避免 `latest` 等只拉取少量期数的调用
        把完整历史缓存覆盖成 1 期。
        """
        try:
            merged = {d["issue"]: d for d in self._load_cache()}
            for d in draws:
                merged[d["issue"]] = d
            all_draws = sorted(merged.values(), key=lambda x: x["issue"], reverse=True)
            with open(HISTORY_FILE, "w", encoding="utf-8") as f:
                json.dump({
                    "fetched_at": datetime.now().isoformat(),
                    "count": len(all_draws),
                    "draws": all_draws,
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            log(f"[缓存] 保存失败: {e}")

    def _load_cache(self) -> List[Dict]:
        """从本地缓存加载数据。"""
        if not HISTORY_FILE.exists():
            return []
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get("draws", [])
        except Exception:
            return []

    def fetch_latest(self) -> Optional[Dict]:
        """获取最新一期开奖结果。"""
        draws = self.fetch_all(count=1)
        return draws[0] if draws else None


def cache_freshness(path: Optional[Path] = None) -> Dict:
    """检查本地历史缓存的新鲜度 [NEW v2.2]。

    双色球每周二/四/日开奖，缓存写入时间超过 STALE_THRESHOLD_DAYS 天视为陈旧。
    返回: {exists, fetched_at, age_days, latest_issue, latest_date, is_stale, hint}
    """
    file_path = path or HISTORY_FILE
    info = {"exists": False, "fetched_at": None, "age_days": None,
            "latest_issue": None, "latest_date": None,
            "is_stale": False, "hint": ""}
    if not file_path.exists():
        info["hint"] = "无本地缓存，请先运行 fetch 获取数据"
        return info
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        info["is_stale"] = True
        info["hint"] = "缓存文件无法解析，建议重新运行 fetch"
        return info

    info["exists"] = True
    draws = data.get("draws", [])
    if draws:
        info["latest_issue"] = draws[0].get("issue")
        info["latest_date"] = draws[0].get("date")

    fetched_at = data.get("fetched_at")
    info["fetched_at"] = fetched_at
    if fetched_at:
        try:
            age = datetime.now() - datetime.fromisoformat(fetched_at)
            info["age_days"] = round(age.total_seconds() / 86400, 1)
            if info["age_days"] > STALE_THRESHOLD_DAYS:
                info["is_stale"] = True
                info["hint"] = (f"数据缓存于 {info['age_days']:.0f} 天前"
                                f"(最新期 {info['latest_issue'] or '?'})，建议先运行 fetch 刷新")
        except ValueError:
            info["is_stale"] = True
            info["hint"] = "缓存时间戳无法解析，建议重新运行 fetch 刷新"
    else:
        info["is_stale"] = True
        info["hint"] = "缓存无时间戳，建议重新运行 fetch 刷新"
    return info


# ============================================================================
# 数学模型模块
# ============================================================================
class BaseModel:
    """所有预测模型的基类。"""

    name = "base"

    def predict(self, history: List[Dict]) -> Dict:
        """
        返回每个红球和蓝球的概率分布。
        格式: {"reds": {1: 0.03, 2: 0.04, ...}, "blue": {1: 0.06, ...}}
        """
        raise NotImplementedError

    def _uniform_reds(self) -> Dict[int, float]:
        return {i: 1.0 / RED_MAX for i in range(RED_MIN, RED_MAX + 1)}

    def _uniform_blue(self) -> Dict[int, float]:
        return {i: 1.0 / BLUE_MAX for i in range(BLUE_MIN, BLUE_MAX + 1)}


class FrequencyModel(BaseModel):
    """频率分析模型: 基于历史出现频率，带时间衰减加权。"""
    name = "frequency"

    def predict(self, history: List[Dict]) -> Dict:
        if not history:
            return {"reds": self._uniform_reds(), "blue": self._uniform_blue()}

        red_freq = Counter()
        blue_freq = Counter()

        for i, draw in enumerate(history):
            # 时间衰减: 越近的期数权重越高 (history 按时间倒序, i=0 为最新一期)
            weight = math.exp(-0.003 * i)
            for r in draw["reds"]:
                red_freq[r] += weight
            blue_freq[draw["blue"]] += weight

        total_red = sum(red_freq.values()) or 1
        total_blue = sum(blue_freq.values()) or 1

        reds = {i: red_freq.get(i, 0) / total_red for i in range(RED_MIN, RED_MAX + 1)}
        blue = {i: blue_freq.get(i, 0) / total_blue for i in range(BLUE_MIN, BLUE_MAX + 1)}

        return {"reds": reds, "blue": blue}


class HotColdModel(BaseModel):
    """冷热号分析模型: 近期出现为热号，长期未出为冷号，两者结合。"""
    name = "hot_cold"

    def predict(self, history: List[Dict]) -> Dict:
        if len(history) < 10:
            return {"reds": self._uniform_reds(), "blue": self._uniform_blue()}

        recent = history[:10]  # 最近10期
        red_hot = Counter()
        blue_hot = Counter()
        for draw in recent:
            for r in draw["reds"]:
                red_hot[r] += 1
            blue_hot[draw["blue"]] += 1

        # 冷号: 在最近30期未出现的号码
        recent_30 = set()
        for draw in history[:30]:
            recent_30.update(draw["reds"])

        reds = {}
        for i in range(RED_MIN, RED_MAX + 1):
            hot_score = red_hot.get(i, 0) / 10.0
            cold_bonus = 0.15 if i not in recent_30 else 0.0
            reds[i] = hot_score + cold_bonus

        total_r = sum(reds.values()) or 1
        reds = {k: v / total_r for k, v in reds.items()}

        blue = {}
        blue_recent_30 = set(d["blue"] for d in history[:30])
        for i in range(BLUE_MIN, BLUE_MAX + 1):
            hot_score = blue_hot.get(i, 0) / 10.0
            cold_bonus = 0.15 if i not in blue_recent_30 else 0.0
            blue[i] = hot_score + cold_bonus

        total_b = sum(blue.values()) or 1
        blue = {k: v / total_b for k, v in blue.items()}

        return {"reds": reds, "blue": blue}


class GapModel(BaseModel):
    """遗漏值分析模型: 遗漏值越大，出现概率越高 (回归均值效应)。

    增强版：
    - 使用 O(n) 一次遍历算法计算遗漏值
    - 非线性回归曲线：遗漏值越大，回归概率增幅越大（对数曲线）
    - 区分红球和蓝球的遗漏基准
    """
    name = "gap"

    def predict(self, history: List[Dict]) -> Dict:
        if not history:
            return {"reds": self._uniform_reds(), "blue": self._uniform_blue()}

        # O(n) 一次遍历计算遗漏值
        red_gap = {i: len(history) for i in range(RED_MIN, RED_MAX + 1)}
        blue_gap = {i: len(history) for i in range(BLUE_MIN, BLUE_MAX + 1)}

        for i, draw in enumerate(history):
            for r in draw["reds"]:
                if red_gap[r] == len(history):
                    red_gap[r] = i
            if blue_gap[draw["blue"]] == len(history):
                blue_gap[draw["blue"]] = i

        # 计算平均遗漏值
        avg_red_gap = sum(red_gap.values()) / len(red_gap) if red_gap else 1
        avg_blue_gap = sum(blue_gap.values()) / len(blue_gap) if blue_gap else 1

        # 非线性回归曲线：遗漏值越大，回归概率增幅越大
        # 使用对数曲线：增益 = log2(1 + gap_ratio) 而非线性 gap_ratio
        reds = {}
        for i in range(RED_MIN, RED_MAX + 1):
            gap_ratio = red_gap[i] / (avg_red_gap + 1)
            # 对数曲线：遗漏值越大，边际增益递减但总增益持续增加
            gap_bonus = math.log2(1 + gap_ratio) * 0.5
            reds[i] = 1.0 + gap_bonus

        total_r = sum(reds.values()) or 1
        reds = {k: v / total_r for k, v in reds.items()}

        blue = {}
        for i in range(BLUE_MIN, BLUE_MAX + 1):
            gap_ratio = blue_gap[i] / (avg_blue_gap + 1)
            gap_bonus = math.log2(1 + gap_ratio) * 0.5
            blue[i] = 1.0 + gap_bonus

        total_b = sum(blue.values()) or 1
        blue = {k: v / total_b for k, v in blue.items()}

        return {"reds": reds, "blue": blue, "_meta": {"avg_red_gap": round(avg_red_gap, 1), "avg_blue_gap": round(avg_blue_gap, 1)}}


class MarkovModel(BaseModel):
    """马尔可夫链模型: 基于上期开奖号码预测下期。"""
    name = "markov"

    def predict(self, history: List[Dict]) -> Dict:
        if len(history) < 20:
            return {"reds": self._uniform_reds(), "blue": self._uniform_blue()}

        # 构建红球转移矩阵: P(下一期出现号码j | 上一期出现号码i)
        # 先累计原始计数，统计完成后再统一归一化
        transition = defaultdict(lambda: defaultdict(float))
        for i in range(len(history) - 1):
            curr_reds = set(history[i]["reds"])
            next_reds = set(history[i + 1]["reds"])
            for r in curr_reds:
                for nr in next_reds:
                    transition[r][nr] += 1

        # 归一化: 每个当前号码的转移概率
        for r in transition:
            total = sum(transition[r].values())
            if total > 0:
                for k in transition[r]:
                    transition[r][k] /= total

        # 基于最新一期预测
        latest_reds = set(history[0]["reds"])
        red_scores = {i: 0.0 for i in range(RED_MIN, RED_MAX + 1)}

        for r in latest_reds:
            if r in transition:
                for nr, prob in transition[r].items():
                    red_scores[nr] += prob / len(latest_reds)

        # 蓝球马尔可夫
        blue_transition = defaultdict(lambda: defaultdict(float))
        for i in range(len(history) - 1):
            curr_b = history[i]["blue"]
            next_b = history[i + 1]["blue"]
            blue_transition[curr_b][next_b] += 1

        latest_blue = history[0]["blue"]
        blue_scores = {i: 0.0 for i in range(BLUE_MIN, BLUE_MAX + 1)}
        if latest_blue in blue_transition:
            total = sum(blue_transition[latest_blue].values())
            if total > 0:
                for nb, cnt in blue_transition[latest_blue].items():
                    blue_scores[nb] = cnt / total

        # 归一化
        total_r = sum(red_scores.values())
        if total_r > 0:
            reds = {k: v / total_r for k, v in red_scores.items()}
        else:
            reds = self._uniform_reds()

        total_b = sum(blue_scores.values())
        if total_b > 0:
            blue = {k: v / total_b for k, v in blue_scores.items()}
        else:
            blue = self._uniform_blue()

        return {"reds": reds, "blue": blue}


class BayesianModel(BaseModel):
    """贝叶斯推断模型: 结合先验(均匀)和观测数据更新后验概率。"""
    name = "bayesian"

    def predict(self, history: List[Dict]) -> Dict:
        if not history:
            return {"reds": self._uniform_reds(), "blue": self._uniform_blue()}

        # Dirichlet 先验 (alpha=1, 即均匀分布)
        alpha = 1.0

        red_counts = Counter()
        blue_counts = Counter()
        for draw in history:
            for r in draw["reds"]:
                red_counts[r] += 1
            blue_counts[draw["blue"]] += 1

        total_red_draws = len(history) * RED_COUNT
        total_blue_draws = len(history)

        # 后验均值: (alpha + count) / (K*alpha + N)
        reds = {}
        for i in range(RED_MIN, RED_MAX + 1):
            posterior = (alpha + red_counts.get(i, 0)) / (RED_MAX * alpha + total_red_draws)
            reds[i] = posterior

        blue = {}
        for i in range(BLUE_MIN, BLUE_MAX + 1):
            posterior = (alpha + blue_counts.get(i, 0)) / (BLUE_MAX * alpha + total_blue_draws)
            blue[i] = posterior

        return {"reds": reds, "blue": blue}


class SumValueModel(BaseModel):
    """和值约束模型: 基于历史和值分布给概率加权。"""
    name = "sum_value"

    def predict(self, history: List[Dict]) -> Dict:
        if len(history) < 20:
            return {"reds": self._uniform_reds(), "blue": self._uniform_blue()}

        # 计算历史和值
        sums = [sum(d["reds"]) for d in history]
        mean_sum = sum(sums) / len(sums)
        std_sum = (sum((s - mean_sum) ** 2 for s in sums) / len(sums)) ** 0.5 or SUM_STD

        # 为每个号码计算: 如果该号码被选中，对和值落在合理区间的贡献
        # 号码接近 mean_sum/6 的获得更高权重
        target_avg = mean_sum / 6.0  # 理论平均每个红球

        reds = {}
        for i in range(RED_MIN, RED_MAX + 1):
            # 高斯权重: 距离平均值越近权重越高
            dist = abs(i - target_avg)
            weight = math.exp(-(dist ** 2) / (2 * (std_sum / 6) ** 2))
            reds[i] = weight

        total_r = sum(reds.values()) or 1
        reds = {k: v / total_r for k, v in reds.items()}

        # 蓝球不受和值约束，使用均匀分布
        return {"reds": reds, "blue": self._uniform_blue(), "_meta": {"mean_sum": mean_sum, "std_sum": std_sum}}


class OddEvenModel(BaseModel):
    """奇偶比约束模型: 基于历史奇偶比分布加权。"""
    name = "odd_even"

    def predict(self, history: List[Dict]) -> Dict:
        if len(history) < 20:
            return {"reds": self._uniform_reds(), "blue": self._uniform_blue()}

        # 统计历史奇偶比
        ratio_counts = Counter()
        for draw in history:
            odd_count = sum(1 for r in draw["reds"] if r % 2 == 1)
            even_count = RED_COUNT - odd_count
            ratio_counts[(odd_count, even_count)] += 1

        # 计算每个号码在常见奇偶比下的期望出现次数
        # 奇数号码的期望 = sum(odd_ratio * odd_count / 17) (17个奇数: 1,3,...,33)
        # 偶数号码的期望 = sum(even_ratio * even_count / 16) (16个偶数: 2,4,...,32)
        odd_numbers = [i for i in range(RED_MIN, RED_MAX + 1) if i % 2 == 1]
        even_numbers = [i for i in range(RED_MIN, RED_MAX + 1) if i % 2 == 0]

        odd_expectation = 0.0
        even_expectation = 0.0
        total_draws = len(history)

        for (odd_c, even_c), cnt in ratio_counts.items():
            ratio = cnt / total_draws
            odd_expectation += ratio * (odd_c / len(odd_numbers)) if odd_numbers else 0
            even_expectation += ratio * (even_c / len(even_numbers)) if even_numbers else 0

        reds = {}
        for i in range(RED_MIN, RED_MAX + 1):
            if i % 2 == 1:
                reds[i] = odd_expectation
            else:
                reds[i] = even_expectation

        total_r = sum(reds.values()) or 1
        reds = {k: v / total_r for k, v in reds.items()}

        return {"reds": reds, "blue": self._uniform_blue()}


class BigSmallModel(BaseModel):
    """大小比约束模型: 1-16为小，17-33为大。"""
    name = "big_small"

    def predict(self, history: List[Dict]) -> Dict:
        if len(history) < 20:
            return {"reds": self._uniform_reds(), "blue": self._uniform_blue()}

        small_numbers = [i for i in range(RED_MIN, RED_MAX + 1) if i <= 16]
        big_numbers = [i for i in range(RED_MIN, RED_MAX + 1) if i > 16]

        ratio_counts = Counter()
        for draw in history:
            small_count = sum(1 for r in draw["reds"] if r <= 16)
            big_count = RED_COUNT - small_count
            ratio_counts[(small_count, big_count)] += 1

        small_exp = 0.0
        big_exp = 0.0
        total_draws = len(history)

        for (s_c, b_c), cnt in ratio_counts.items():
            ratio = cnt / total_draws
            small_exp += ratio * (s_c / len(small_numbers)) if small_numbers else 0
            big_exp += ratio * (b_c / len(big_numbers)) if big_numbers else 0

        reds = {}
        for i in range(RED_MIN, RED_MAX + 1):
            if i <= 16:
                reds[i] = small_exp
            else:
                reds[i] = big_exp

        total_r = sum(reds.values()) or 1
        reds = {k: v / total_r for k, v in reds.items()}

        return {"reds": reds, "blue": self._uniform_blue()}


class ConsecutiveModel(BaseModel):
    """连号分析模型: 基于历史连号模式加权。

    增强版：
    - 统计连号起点和终点的频率（方向性）
    - 统计连号长度分布（2连、3连等）
    - 约 65% 的期数包含至少一对连号
    """
    name = "consecutive"

    def predict(self, history: List[Dict]) -> Dict:
        if len(history) < 20:
            return {"reds": self._uniform_reds(), "blue": self._uniform_blue()}

        # 统计连号对出现的频率（区分起点和终点）
        consecutive_start = Counter()  # 连号起点
        consecutive_end = Counter()    # 连号终点
        consecutive_any = Counter()    # 参与连号的任意位置
        has_consecutive_count = 0

        for draw in history[:200]:
            reds_sorted = sorted(draw["reds"])
            has_consec = False
            i = 0
            while i < len(reds_sorted) - 1:
                if reds_sorted[i + 1] - reds_sorted[i] == 1:
                    has_consec = True
                    consecutive_start[reds_sorted[i]] += 1
                    consecutive_end[reds_sorted[i + 1]] += 1
                    consecutive_any[reds_sorted[i]] += 1
                    consecutive_any[reds_sorted[i + 1]] += 1
                    # 跳过已统计的连号
                    j = i + 1
                    while j < len(reds_sorted) - 1 and reds_sorted[j + 1] - reds_sorted[j] == 1:
                        consecutive_any[reds_sorted[j + 1]] += 1
                        consecutive_end[reds_sorted[j + 1]] += 1
                        j += 1
                    i = j
                else:
                    i += 1
            if has_consec:
                has_consecutive_count += 1

        consec_rate = has_consecutive_count / min(len(history), 200)

        # 号码参与连号的频率越高，权重越大
        # 起点号码权重略高于终点（因为起点更容易被选为"种子"）
        reds = {}
        for i in range(RED_MIN, RED_MAX + 1):
            start_freq = consecutive_start.get(i, 0)
            end_freq = consecutive_end.get(i, 0)
            any_freq = consecutive_any.get(i, 0)
            # 综合权重：参与连号频率 + 起点加成
            reds[i] = 1.0 + any_freq * 0.05 + start_freq * 0.03

        total_r = sum(reds.values()) or 1
        reds = {k: v / total_r for k, v in reds.items()}

        return {"reds": reds, "blue": self._uniform_blue(),
                "_meta": {"consec_rate": round(consec_rate, 3)}}


class TailNumberModel(BaseModel):
    """尾数分布模型: 基于历史个位数分布加权。"""
    name = "tail_number"

    def predict(self, history: List[Dict]) -> Dict:
        if len(history) < 20:
            return {"reds": self._uniform_reds(), "blue": self._uniform_blue()}

        # 统计尾数分布
        tail_freq = Counter()
        for draw in history:
            for r in draw["reds"]:
                tail_freq[r % 10] += 1

        total = sum(tail_freq.values()) or 1
        tail_prob = {t: tail_freq.get(t, 0) / total for t in range(10)}

        # 每个号码的权重 = 其尾数的概率 / 该尾数对应的号码数量
        tail_count = Counter()
        for i in range(RED_MIN, RED_MAX + 1):
            tail_count[i % 10] += 1

        reds = {}
        for i in range(RED_MIN, RED_MAX + 1):
            t = i % 10
            reds[i] = tail_prob.get(t, 0.1) / tail_count[t]

        total_r = sum(reds.values()) or 1
        reds = {k: v / total_r for k, v in reds.items()}

        return {"reds": reds, "blue": self._uniform_blue()}


class ACValueModel(BaseModel):
    """AC值分析模型: AC值 = 不同差值个数 - (n-1)。

    增强版：基于历史 AC 值的真实分布，给能产生常见 AC 值的号码组合加权。
    AC 值高 → 号码分散 → 两端号码和中间号码都需要。
    AC 值低 → 号码集中 → 相邻号码多。
    常见 AC 值范围 6-10，均值约 7-8。
    """
    name = "ac_value"

    def predict(self, history: List[Dict]) -> Dict:
        if len(history) < 20:
            return {"reds": self._uniform_reds(), "blue": self._uniform_blue()}

        # 计算历史 AC 值分布
        ac_values = []
        for draw in history[:200]:
            reds = draw["reds"]
            diffs = set()
            for i in range(len(reds)):
                for j in range(i + 1, len(reds)):
                    diffs.add(abs(reds[j] - reds[i]))
            ac = len(diffs) - (RED_COUNT - 1)
            ac_values.append(ac)

        mean_ac = sum(ac_values) / len(ac_values)
        std_ac = (sum((a - mean_ac) ** 2 for a in ac_values) / len(ac_values)) ** 0.5 or 1.5

        # 统计每个号码在不同 AC 值组合中的出现频率
        # 高 AC 值组合中出现的号码 → 分散型号码
        # 低 AC 值组合中出现的号码 → 集中型号码
        # 目标：均值附近 AC 值的组合中出现频率高的号码获得更高权重
        target_ac = mean_ac  # 目标 AC 值
        num_scores = {i: 0.0 for i in range(RED_MIN, RED_MAX + 1)}

        for draw, ac in zip(history[:200], ac_values):
            # AC 值接近目标的组合中的号码获得更高权重
            ac_weight = math.exp(-((ac - target_ac) ** 2) / (2 * std_ac ** 2))
            for r in draw["reds"]:
                num_scores[r] += ac_weight

        # 归一化
        total = sum(num_scores.values()) or 1
        reds = {k: v / total for k, v in num_scores.items()}

        return {"reds": reds, "blue": self._uniform_blue(), "_meta": {"mean_ac": round(mean_ac, 2), "std_ac": round(std_ac, 2)}}


class SpanModel(BaseModel):
    """跨度分析模型: 跨度 = 最大红球 - 最小红球。

    增强版：基于历史跨度的真实分布，给能产生常见跨度的号码加权。
    跨度均值约 25，常见范围 18-30。
    极端号码（很小或很大）有助于形成合理跨度，但需要中间号码填充。
    """
    name = "span"

    def predict(self, history: List[Dict]) -> Dict:
        if len(history) < 20:
            return {"reds": self._uniform_reds(), "blue": self._uniform_blue()}

        # 计算历史跨度分布
        spans = [max(d["reds"]) - min(d["reds"]) for d in history[:200]]
        mean_span = sum(spans) / len(spans)
        std_span = (sum((s - mean_span) ** 2 for s in spans) / len(spans)) ** 0.5 or 5.0

        # 统计每个号码在不同跨度组合中的出现频率
        # 目标跨度接近均值的组合中的号码获得更高权重
        num_scores = {i: 0.0 for i in range(RED_MIN, RED_MAX + 1)}

        for draw, span in zip(history[:200], spans):
            # 跨度接近目标的组合中的号码获得更高权重
            span_weight = math.exp(-((span - mean_span) ** 2) / (2 * std_span ** 2))
            for r in draw["reds"]:
                num_scores[r] += span_weight

        # 归一化
        total = sum(num_scores.values()) or 1
        reds = {k: v / total for k, v in num_scores.items()}

        return {"reds": reds, "blue": self._uniform_blue(), "_meta": {"mean_span": round(mean_span, 2), "std_span": round(std_span, 2)}}


# 模型注册表
MODEL_REGISTRY = {
    "frequency":    FrequencyModel,
    "hot_cold":     HotColdModel,
    "gap":          GapModel,
    "markov":       MarkovModel,
    "bayesian":     BayesianModel,
    "sum_value":    SumValueModel,
    "odd_even":     OddEvenModel,
    "big_small":    BigSmallModel,
    "consecutive":  ConsecutiveModel,
    "tail_number":  TailNumberModel,
    "ac_value":     ACValueModel,
    "span":         SpanModel,
}


# ============================================================================
# 集成预测器
# ============================================================================
def _top_numbers(dist: Dict[int, float], k: int) -> List[int]:
    """按概率降序取前 k 个号码（平局取小号，保证确定性）。"""
    return [n for n, _ in sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


class EnsemblePredictor:
    """多模型集成预测器，使用加权平均融合各模型结果。"""

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or DEFAULT_WEIGHTS.copy()
        self.models = {name: cls() for name, cls in MODEL_REGISTRY.items()}
        self.model_outputs = {}

    def predict(self, history: List[Dict], top_n: int = 3) -> List[Dict]:
        """生成 top_n 组预测号码。"""
        top_n = max(1, min(BLUE_MAX, int(top_n)))
        # 1. 运行所有模型
        self.model_outputs = {}
        for name, model in self.models.items():
            try:
                self.model_outputs[name] = model.predict(history)
            except Exception as e:
                log(f"[模型 {name}] 运行失败: {e}")
                self.model_outputs[name] = {"reds": model._uniform_reds(), "blue": model._uniform_blue()}

        # 2. 加权融合红球概率
        fused_red = {i: 0.0 for i in range(RED_MIN, RED_MAX + 1)}
        fused_blue = {i: 0.0 for i in range(BLUE_MIN, BLUE_MAX + 1)}

        total_weight = sum(self.weights.values())
        if total_weight <= 0:
            # 权重全部无效时退化为等权集成，避免除零
            total_weight = float(len(self.model_outputs)) or 1.0
            equal_w = 1.0 / total_weight
            self.weights = {name: equal_w for name in self.model_outputs}
            total_weight = 1.0
        for name, output in self.model_outputs.items():
            w = self.weights.get(name, 0) / total_weight
            for i in range(RED_MIN, RED_MAX + 1):
                fused_red[i] += w * output["reds"].get(i, 0)
            for i in range(BLUE_MIN, BLUE_MAX + 1):
                fused_blue[i] += w * output["blue"].get(i, 0)

        # 3. 生成多组预测 (多样性约束 [NEW v2.2]: 任意两组红球重叠 ≤ MAX_RED_OVERLAP，蓝球不重复)
        predictions = []

        for rank in range(top_n):
            existing_reds = [p["reds"] for p in predictions]
            used_blues = {p["blue"] for p in predictions}

            # 加权采样红球：超重叠上限则重试 (最多20次)，保留重叠最小的候选兜底。
            red_numbers = None
            best_overlap = RED_COUNT + 1
            for attempt in range(20):
                candidate = self._weighted_sample_reds(fused_red, history, jitter=(attempt > 0))
                overlap = max((len(set(candidate) & set(e)) for e in existing_reds), default=0)
                if overlap <= MAX_RED_OVERLAP:
                    red_numbers = candidate
                    break
                if overlap < best_overlap:
                    red_numbers, best_overlap = candidate, overlap

            # 选蓝球 (与前序组不重复)
            blue_number = self._select_blue(fused_blue, rank, history, exclude=used_blues)

            # 计算置信度
            confidence = self._calculate_confidence(red_numbers, blue_number, fused_red, fused_blue)

            # 生成理由
            reasoning = self._generate_reasoning(red_numbers, blue_number, history)

            predictions.append({
                "rank": rank + 1,
                "reds": red_numbers,
                "blue": blue_number,
                "confidence": round(confidence, 4),
                "reasoning": reasoning,
            })

        return predictions

    def model_picks(self) -> Dict[str, Dict[str, Any]]:
        """各模型自己的 top-6 红球 + 首选蓝球 [NEW v2.3]。

        融合结果只能回答"整体选了哪些号"，无法回答"这次是谁猜得准"。
        只有把每个模型的独立 top 号一起落盘，迭代时才能按模型分别对账。
        """
        picks = {}
        for name, output in self.model_outputs.items():
            reds = _top_numbers(output.get("reds", {}), RED_COUNT)
            blues = _top_numbers(output.get("blue", {}), BLUE_COUNT)
            picks[name] = {"reds": sorted(reds), "blue": blues[0] if blues else None}
        return picks

    def _weighted_sample_reds(self, probs: Dict[int, float], history: List[Dict],
                               jitter: bool = False) -> List[int]:
        """加权采样6个红球（健壮版：防御负权重/零权重/重复）。"""
        numbers = list(range(RED_MIN, RED_MAX + 1))
        weights = [max(0.0, probs.get(n, 0)) for n in numbers]  # 防御负权重

        if jitter:
            # 添加随机扰动以产生不同结果，确保结果非负
            weights = [max(0.0, w * (1 + random.uniform(-0.3, 0.3))) for w in weights]

        # 归一化
        total = sum(weights)
        if total <= 0:
            return sorted(random.sample(numbers, RED_COUNT))
        weights = [w / total for w in weights]

        # 无重复采样（使用 numpy 如果可用，更健壮）
        if HAS_NUMPY:
            try:
                selected = list(np.random.choice(
                    numbers, size=RED_COUNT, replace=False, p=weights
                ))
                return sorted(int(x) for x in selected)
            except ValueError:
                pass  # fallback to manual

        # 手动无重复采样
        selected = []
        remaining_numbers = numbers[:]
        remaining_weights = weights[:]
        for _ in range(RED_COUNT):
            if not remaining_numbers:
                break
            total_r = sum(remaining_weights)
            if total_r <= 0:
                # 剩余权重全为 0，均匀采样
                chosen = random.choice(remaining_numbers)
            else:
                norm_w = [w / total_r for w in remaining_weights]
                chosen = random.choices(remaining_numbers, weights=norm_w, k=1)[0]
            selected.append(chosen)
            idx = remaining_numbers.index(chosen)
            remaining_numbers.pop(idx)
            remaining_weights.pop(idx)

        return sorted(selected)

    def _select_blue(self, probs: Dict[int, float], rank: int, history: List[Dict],
                     exclude: Optional[set] = None) -> int:
        """选择蓝球（增强版：考虑近期出现频率，避免连续重复）。

        策略：
        - 第一组：选融合概率最高且近期未出现的蓝球（避免追连续号）
        - 其他组：加权随机，但对近期出现过的蓝球适当降权
        - exclude [NEW v2.2]: 前序组已用的蓝球置零，保证各组蓝球不重复
        """
        numbers = list(range(BLUE_MIN, BLUE_MAX + 1))
        weights = [max(0.0, probs.get(n, 0)) for n in numbers]

        # 近期蓝球降权：最近 3 期出现过的蓝球降权 30%
        if history:
            recent_blues = set(d["blue"] for d in history[:3])
            for i, n in enumerate(numbers):
                if n in recent_blues:
                    weights[i] *= 0.7

        # 排除前序组已用蓝球
        exclude = exclude or set()
        if exclude:
            for i, n in enumerate(numbers):
                if n in exclude:
                    weights[i] = 0.0

        total = sum(weights)
        if total <= 0:
            candidates = [n for n in numbers if n not in exclude] or numbers
            return random.choice(candidates)
        weights = [w / total for w in weights]

        if rank == 0:
            # 第一组: 选调整后（含近期降权与排除）概率最高的蓝球。
            # 旧实现这里重新按原始 probs 取值，把上面的降权结果丢掉了。
            return max(numbers, key=lambda n: weights[n - BLUE_MIN])
        else:
            # 其他组: 加权随机
            return random.choices(numbers, weights=weights, k=1)[0]

    def _calculate_confidence(self, reds: List[int], blue: int,
                               fused_red: Dict, fused_blue: Dict) -> float:
        """计算预测置信度（增强版：考虑多维度约束合理性）。

        置信度由以下维度加权计算：
        1. 概率融合得分 (40%)：号码在融合概率分布中的位置
        2. 和值合理性 (15%)：和值是否在常见范围 [80, 125]
        3. 奇偶比合理性 (10%)：是否为常见比例 3:3/2:4/4:2
        4. 大小比合理性 (10%)：是否为常见比例 3:3/2:4/4:2
        5. 连号合理性 (10%)：含连号（约 65% 期数有连号）
        6. 跨度合理性 (10%)：跨度是否在常见范围 [18, 30]
        7. 蓝球概率 (5%)
        """
        # 1. 概率融合得分
        red_conf = sum(fused_red.get(r, 0) for r in reds) / RED_COUNT
        blue_conf = fused_blue.get(blue, 0)
        prob_score = (red_conf * 0.85 + blue_conf * 0.15) * 100

        # 2. 和值合理性
        s = sum(reds)
        if SUM_LOW <= s <= SUM_HIGH:
            sum_score = 100.0
        elif 70 <= s <= 135:
            sum_score = 60.0
        else:
            sum_score = 20.0

        # 3. 奇偶比合理性
        odd_count = sum(1 for r in reds if r % 2 == 1)
        even_count = RED_COUNT - odd_count
        oe_ratio = (odd_count, even_count)
        if oe_ratio in [(3, 3), (2, 4), (4, 2)]:
            oe_score = 100.0
        elif oe_ratio in [(1, 5), (5, 1)]:
            oe_score = 50.0
        else:
            oe_score = 20.0

        # 4. 大小比合理性
        small_count = sum(1 for r in reds if r <= 16)
        big_count = RED_COUNT - small_count
        bs_ratio = (big_count, small_count)
        if bs_ratio in [(3, 3), (2, 4), (4, 2)]:
            bs_score = 100.0
        elif bs_ratio in [(1, 5), (5, 1)]:
            bs_score = 50.0
        else:
            bs_score = 20.0

        # 5. 连号合理性
        has_consec = any(reds[i + 1] - reds[i] == 1 for i in range(len(reds) - 1))
        consec_score = 80.0 if has_consec else 50.0  # 有连号更常见

        # 6. 跨度合理性
        span = max(reds) - min(reds)
        if 18 <= span <= 30:
            span_score = 100.0
        elif 12 <= span <= 32:
            span_score = 60.0
        else:
            span_score = 20.0

        # 加权合成
        confidence = (
            prob_score * 0.40 +
            sum_score * 0.15 +
            oe_score * 0.10 +
            bs_score * 0.10 +
            consec_score * 0.10 +
            span_score * 0.10 +
            blue_conf * 100 * 0.05
        )

        return confidence

    def _generate_reasoning(self, reds: List[int], blue: int,
                             history: List[Dict]) -> str:
        """生成预测理由说明。"""
        reasons = []

        # 1. 频率分析
        freq_model = self.model_outputs.get("frequency", {})
        red_probs = freq_model.get("reds", {})
        top_freq = sorted(red_probs.items(), key=lambda x: x[1], reverse=True)[:5]
        top_freq_nums = [n for n, _ in top_freq]
        hits = [r for r in reds if r in top_freq_nums]
        if hits:
            reasons.append(f"频率分析: 号码 {hits} 在历史数据中出现频率较高")

        # 2. 冷热号
        hot_cold_model = self.model_outputs.get("hot_cold", {})
        if history:
            recent_reds = set()
            for d in history[:5]:
                recent_reds.update(d["reds"])
            hot_hits = [r for r in reds if r in recent_reds]
            if hot_hits:
                reasons.append(f"热号追踪: 号码 {hot_hits} 在近5期内出现过(热号)")

            cold_hits = [r for r in reds if r not in recent_reds]
            if cold_hits:
                reasons.append(f"冷号回补: 号码 {cold_hits} 近期未出现(冷号回归)")

        # 3. 遗漏值
        gap_model = self.model_outputs.get("gap", {})
        gap_meta = gap_model.get("_meta", {})
        if gap_meta:
            reasons.append(f"遗漏分析: 平均遗漏值 红={gap_meta.get('avg_red_gap', 0):.1f}期, "
                          f"蓝={gap_meta.get('avg_blue_gap', 0):.1f}期")

        # 4. 和值
        s = sum(reds)
        if history:
            hist_sums = [sum(d["reds"]) for d in history[:50]]
            mean_sum = sum(hist_sums) / len(hist_sums) if hist_sums else SUM_MEAN
            reasons.append(f"和值约束: 本组红球和值={s}, 历史均值={mean_sum:.0f}")

        # 5. 奇偶比
        odd_count = sum(1 for r in reds if r % 2 == 1)
        even_count = RED_COUNT - odd_count
        reasons.append(f"奇偶比: {odd_count}:{even_count} (历史常见3:3/2:4/4:2)")

        # 6. 大小比
        small_count = sum(1 for r in reds if r <= 16)
        big_count = RED_COUNT - small_count
        reasons.append(f"大小比: {big_count}:{small_count} (大17-33:小1-16)")

        # 7. 连号
        has_consec = any(reds[i + 1] - reds[i] == 1 for i in range(len(reds) - 1))
        consec_pairs = []
        for i in range(len(reds) - 1):
            if reds[i + 1] - reds[i] == 1:
                consec_pairs.append(f"{reds[i]}-{reds[i+1]}")
        if consec_pairs:
            reasons.append(f"连号模式: 包含连号对 {consec_pairs}")
        else:
            reasons.append("连号模式: 无连号(散号分布)")

        # 8. 跨度
        span = max(reds) - min(reds)
        reasons.append(f"跨度分析: 跨度={span}")

        # 9. AC值
        diffs = set()
        for i in range(len(reds)):
            for j in range(i + 1, len(reds)):
                diffs.add(abs(reds[j] - reds[i]))
        ac = len(diffs) - (RED_COUNT - 1)
        reasons.append(f"AC值: {ac}")

        # 10. 蓝球分析
        blue_reasons = []
        if history:
            recent_blues = [d["blue"] for d in history[:10]]
            if blue in recent_blues:
                blue_reasons.append("近期出现过(热号)")
            else:
                gap = 0
                for d in history:
                    if d["blue"] == blue:
                        break
                    gap += 1
                blue_reasons.append(f"遗漏{gap}期后回归")
        reasons.append(f"蓝球选择: {blue} - {'; '.join(blue_reasons)}")

        # 11. 模型权重
        top_models = sorted(self.weights.items(), key=lambda x: x[1], reverse=True)[:3]
        model_names = " > ".join(f"{n}({w:.0%})" for n, w in top_models)
        reasons.append(f"集成模型权重: {model_names}")

        return "\n".join(reasons)


# ============================================================================
# 自我迭代模块
# ============================================================================
def _normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """权重归一化；全零时退化为等权，避免除零。"""
    total = sum(max(0.0, w) for w in weights.values())
    if total <= 0:
        n = len(weights) or 1
        return {k: 1.0 / n for k in weights}
    return {k: max(0.0, w) / total for k, w in weights.items()}


def prize_level(red_hits: int, blue_hit: int) -> Optional[str]:
    """按双色球官方中奖规则判定奖级 [NEW v2.2]，未中奖返回 None。"""
    if red_hits == 6 and blue_hit:
        return "一等奖"
    if red_hits == 6:
        return "二等奖"
    if red_hits == 5 and blue_hit:
        return "三等奖"
    if red_hits == 5 or (red_hits == 4 and blue_hit):
        return "四等奖"
    if red_hits == 4 or (red_hits == 3 and blue_hit):
        return "五等奖"
    if blue_hit:
        return "六等奖"
    return None


class SelfIterator:
    """自我迭代机制: 基于历史预测准确率调整模型权重。"""

    def __init__(self):
        self.predictions = self._load_predictions()
        self.weights = self._load_weights()

    def evaluate_prediction(self, prediction: Dict, actual: Dict) -> Dict:
        """评估单次预测的准确率。"""
        pred_reds = set(prediction.get("reds", []))
        actual_reds = set(actual.get("reds", []))
        pred_blue = prediction.get("blue")
        actual_blue = actual.get("blue")

        red_hits = len(pred_reds & actual_reds)
        blue_hit = 1 if pred_blue == actual_blue else 0

        # 评分: 红球命中数 * 10 + 蓝球命中 * 30
        score = red_hits * 10 + blue_hit * 30

        return {
            "red_hits": red_hits,
            "blue_hit": blue_hit,
            "score": score,
            "prize_level": prize_level(red_hits, blue_hit),
            "pred_reds": sorted(pred_reds),
            "actual_reds": sorted(actual_reds),
            "pred_blue": pred_blue,
            "actual_blue": actual_blue,
        }

    def iterate(self, history: List[Dict], min_evaluations: int = 3) -> Dict:
        """执行自我迭代，更新模型权重。"""
        if len(self.predictions) < min_evaluations:
            return {"status": "insufficient_data", "message": f"需要至少{min_evaluations}次预测记录才能迭代"}

        # 评估每条有对应开奖结果的预测
        evaluations = []
        for pred in self.predictions:
            actual = self._find_actual_draw(pred["target_issue"], history)
            if actual:
                eval_result = self.evaluate_prediction(pred, actual)
                eval_result["model_weights"] = pred.get("model_weights", DEFAULT_WEIGHTS.copy())
                eval_result["target_issue"] = pred["target_issue"]
                eval_result["model_picks"] = pred.get("model_picks")
                evaluations.append(eval_result)

        if len(evaluations) < min_evaluations:
            return {"status": "insufficient_data", "message": f"有对应结果的预测仅{len(evaluations)}条"}

        # 计算整体得分
        avg_score = sum(e["score"] for e in evaluations) / len(evaluations)
        avg_red_hits = sum(e["red_hits"] for e in evaluations) / len(evaluations)
        blue_hit_rate = sum(e["blue_hit"] for e in evaluations) / len(evaluations)

        learning_rate = 0.05
        old_weights = self.weights.copy()

        # [NEW v2.3] 优先按模型独立对账：每条预测落盘了各模型的 top 号时，
        # 才能回答"哪个模型这次猜得准"，而不是拿整体得分当所有模型的代理。
        model_stats = self._per_model_stats(evaluations)
        if model_stats:
            new_weights = self._update_weights_per_model(model_stats, learning_rate)
            mode = "per_model"
        else:
            new_weights = self._update_weights_by_score(avg_score, learning_rate)
            mode = "ensemble"

        self.weights = new_weights
        self._save_weights()

        # 保存评估结果
        iteration_record = {
            "timestamp": datetime.now().isoformat(),
            "evaluations_count": len(evaluations),
            "avg_score": round(avg_score, 2),
            "avg_red_hits": round(avg_red_hits, 2),
            "blue_hit_rate": round(blue_hit_rate, 4),
            "mode": mode,
            "model_stats": model_stats,
            "old_weights": old_weights,
            "new_weights": new_weights,
            "weight_changes": {k: round(new_weights[k] - old_weights.get(k, 0), 4) for k in new_weights},
        }

        self._save_iteration_log(iteration_record)
        return iteration_record

    def _per_model_stats(self, evaluations: List[Dict]) -> Dict[str, Dict]:
        """按模型统计命中表现（只统计记录里带 model_picks 的预测）。

        每条预测记录都保存了 12 个模型各自的 top-6 红球与首选蓝球，
        这里把每个模型的号码单独与开奖结果对账，得到"谁更准"的直接证据。
        """
        buckets: Dict[str, List[Dict]] = defaultdict(list)
        for ev in evaluations:
            picks = ev.get("model_picks") or {}
            actual_reds = set(ev.get("actual_reds") or [])
            actual_blue = ev.get("actual_blue")
            for name, pick in picks.items():
                reds = set(pick.get("reds") or [])
                red_hits = len(reds & actual_reds)
                blue_hit = 1 if pick.get("blue") == actual_blue else 0
                buckets[name].append({
                    "red_hits": red_hits,
                    "blue_hit": blue_hit,
                    "score": red_hits * 10 + blue_hit * 30,
                })
        stats = {}
        for name, rows in buckets.items():
            n = len(rows)
            stats[name] = {
                "evaluations": n,
                "avg_score": round(sum(r["score"] for r in rows) / n, 2),
                "avg_red_hits": round(sum(r["red_hits"] for r in rows) / n, 2),
                "blue_hit_rate": round(sum(r["blue_hit"] for r in rows) / n, 4),
            }
        return stats

    def _update_weights_per_model(self, stats: Dict[str, Dict], lr: float) -> Dict[str, float]:
        """按各模型相对表现调整权重：优于平均加分，弱于平均减分（单次 ±5% 以内）。"""
        overall = sum(s["avg_score"] for s in stats.values()) / len(stats)
        new_weights = {}
        for name, w in self.weights.items():
            s = stats.get(name)
            if not s or overall <= 0:
                new_weights[name] = w
                continue
            rel = s["avg_score"] / overall  # 1.0 = 与模型平均持平
            factor = 1.0 + lr * 2 * (rel - 1.0)
            new_weights[name] = w * max(1.0 - lr, min(1.0 + lr, factor))
        return _normalize_weights(new_weights)

    def _update_weights_by_score(self, avg_score: float, lr: float) -> Dict[str, float]:
        """兼容路径：没有按模型记录时，用整体得分升降权重（v2.2 行为）。"""
        new_weights = self.weights.copy()
        if avg_score >= 30:  # 表现好
            sorted_weights = sorted(new_weights.items(), key=lambda x: x[1], reverse=True)
            for i, (name, w) in enumerate(sorted_weights):
                if i < 3:  # 前3名增强
                    new_weights[name] = w * (1 + lr)
                else:
                    new_weights[name] = w * (1 - lr * 0.5)
        else:  # 表现一般，向均匀靠拢
            uniform = 1.0 / len(new_weights)
            for name in new_weights:
                new_weights[name] = new_weights[name] * (1 - lr) + uniform * lr
        return _normalize_weights(new_weights)

    def record_prediction(self, prediction: Dict, target_issue: str, model_weights: Dict,
                          model_picks: Optional[Dict] = None):
        """记录一次预测，用于后续迭代评估。"""
        record = {
            "timestamp": datetime.now().isoformat(),
            "target_issue": target_issue,
            "reds": prediction["reds"],
            "blue": prediction["blue"],
            "confidence": prediction.get("confidence", 0),
            "model_weights": model_weights,
        }
        if model_picks:
            record["model_picks"] = model_picks
        self.predictions.append(record)
        self._save_predictions()

    def _find_actual_draw(self, issue: str, history: List[Dict]) -> Optional[Dict]:
        """在历史数据中查找指定期号的开奖结果。"""
        for draw in history:
            if draw["issue"] == issue:
                return draw
        return None

    def _load_predictions(self) -> List[Dict]:
        if PREDICTIONS_FILE.exists():
            try:
                with open(PREDICTIONS_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return []
        return []

    def _save_predictions(self):
        try:
            with open(PREDICTIONS_FILE, "w", encoding="utf-8") as f:
                json.dump(self.predictions, f, ensure_ascii=False, indent=2)
        except Exception as e:
            log(f"[迭代] 保存预测记录失败: {e}")

    def _load_weights(self) -> Dict[str, float]:
        if WEIGHTS_FILE.exists():
            try:
                with open(WEIGHTS_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if isinstance(saved, dict):
                    # 以默认权重为底合并: 缺失的模型补默认值，非法值忽略，最后归一化
                    weights = DEFAULT_WEIGHTS.copy()
                    for name in weights:
                        v = saved.get(name)
                        if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
                            weights[name] = float(v)
                    total = sum(weights.values())
                    if total > 0:
                        return {k: v / total for k, v in weights.items()}
            except Exception:
                pass
        return DEFAULT_WEIGHTS.copy()

    def _save_weights(self):
        try:
            with open(WEIGHTS_FILE, "w", encoding="utf-8") as f:
                json.dump(self.weights, f, ensure_ascii=False, indent=2)
        except Exception as e:
            log(f"[迭代] 保存权重失败: {e}")

    def _save_iteration_log(self, record: Dict):
        log_file = DATA_DIR / "iteration_log.json"
        logs = []
        if log_file.exists():
            try:
                with open(log_file, "r", encoding="utf-8") as f:
                    logs = json.load(f)
            except Exception:
                pass
        logs.append(record)
        try:
            with open(log_file, "w", encoding="utf-8") as f:
                json.dump(logs, f, ensure_ascii=False, indent=2)
        except Exception as e:
            log(f"[迭代] 保存日志失败: {e}")


# ============================================================================
# 主控制器
# ============================================================================
class SSQPredictor:
    """双色球预测主控制器。"""

    def __init__(self):
        self.fetcher = DataFetcher()
        self.iterator = SelfIterator()
        self.history = []

    def load_history(self, count: int = 200, offline: bool = False) -> List[Dict]:
        """加载历史数据；offline=True 时只用本地缓存。"""
        self.history = self.fetcher.fetch_all(count, offline=offline)
        return self.history

    def predict(self, top_n: int = 3, record: bool = True) -> Dict:
        """执行预测。

        record=False 用于自检/调试：不写入 predictions.json，
        否则一次 self-test 就会污染后续的迭代与开奖对账。
        """
        top_n = max(1, min(BLUE_MAX, int(top_n)))  # 蓝球只有16个，组数超过无意义
        if not self.history:
            self.load_history()

        if not self.history:
            return {"error": "无法获取历史数据"}

        latest = self.history[0]
        draw_info = next_draw_info(latest)
        next_issue = draw_info["next_issue"]

        # 创建集成预测器 (使用迭代后的权重)
        predictor = EnsemblePredictor(self.iterator.weights)
        predictions = predictor.predict(self.history, top_n)
        picks = predictor.model_picks()

        if record:
            # 同一目标期号只保留最新一次预测，避免重复运行 predict 导致迭代时重复计数
            self.iterator.predictions = [
                r for r in self.iterator.predictions if r.get("target_issue") != next_issue
            ]
            for p in predictions:
                self.iterator.record_prediction(
                    p, next_issue, self.iterator.weights, model_picks=picks
                )

        # 收集模型元数据
        model_metas = {}
        for name, output in predictor.model_outputs.items():
            if "_meta" in output:
                model_metas[name] = output["_meta"]

        return {
            "prediction_time": datetime.now().isoformat(),
            "version": __version__,
            "latest_draw": {
                "issue": latest.get("issue"),
                "date": latest.get("date", ""),
                "reds": latest["reds"],
                "blue": latest["blue"],
            },
            "next_issue": next_issue,
            "next_draw": draw_info,
            "data_source": latest.get("source", "unknown"),
            "data_freshness": cache_freshness(),
            "history_count": len(self.history),
            "model_weights": self.iterator.weights,
            "model_metas": model_metas,
            "model_picks": picks,
            "predictions": predictions,
            "disclaimer": "⚠️ 双色球为随机事件，本预测仅供数学研究与娱乐参考，不构成投注建议。",
        }

    def iterate(self) -> Dict:
        """执行自我迭代。"""
        if not self.history:
            self.load_history()
        return self.iterator.iterate(self.history)

    def get_latest(self) -> Optional[Dict]:
        """获取最新开奖结果。"""
        return self.fetcher.fetch_latest()

    def evaluate_history(self) -> Dict:
        """评估历史预测准确率。"""
        if not self.history:
            self.load_history()

        preds = self.iterator.predictions
        evaluations = []
        for pred in preds:
            actual = self.iterator._find_actual_draw(pred["target_issue"], self.history)
            if actual:
                evaluations.append(self.iterator.evaluate_prediction(pred, actual))

        if not evaluations:
            return {"status": "no_evaluable_predictions", "message": "暂无可评估的预测记录"}

        avg_red = sum(e["red_hits"] for e in evaluations) / len(evaluations)
        blue_hits = sum(e["blue_hit"] for e in evaluations)
        blue_rate = blue_hits / len(evaluations)

        # 统计各红球命中数分布
        red_dist = Counter(e["red_hits"] for e in evaluations)
        # 奖级分布 [NEW v2.2]
        prize_dist = Counter(e["prize_level"] for e in evaluations if e.get("prize_level"))

        return {
            "total_predictions": len(preds),
            "evaluated": len(evaluations),
            "pending": len(preds) - len(evaluations),
            "avg_red_hits": round(avg_red, 2),
            "blue_hit_rate": round(blue_rate, 4),
            "blue_hits": blue_hits,
            "red_hit_distribution": dict(sorted(red_dist.items())),
            "prize_distribution": dict(sorted(prize_dist.items())),
            "winning_count": sum(prize_dist.values()),
            "best_prediction": max(evaluations, key=lambda x: x["score"]),
            "recent_evaluations": evaluations[-5:],
        }

    def backtest(self, test_count: int = 20, train_count: int = 100,
                  run_iteration: bool = True, offline: bool = False,
                  verbose: bool = True) -> Dict:
        """
        回测: 用历史数据模拟预测，验证模型准确率和自我迭代效果。
        
        参数:
            test_count: 测试期数 (最近N期作为测试目标)
            train_count: 每次预测使用的训练数据期数
            run_iteration: 是否在回测中执行自我迭代
            offline: 只使用本地缓存
            verbose: 是否打印进度（JSON 输出时关闭）
        """
        if not self.history:
            self.load_history(max(test_count + train_count + 50, 200), offline=offline)

        if len(self.history) < test_count + train_count:
            return {"error": f"历史数据不足，需要至少{test_count + train_count}期"}

        # history[0] 是最新的，我们需要从旧到新测试
        # 测试范围: history[test_count+train_count-1] 到 history[train_count]
        # 即倒数第 test_count 期到倒数第1期
        test_draws = list(reversed(self.history[:test_count]))  # 从旧到新

        # 使用初始权重开始回测
        backtest_weights = DEFAULT_WEIGHTS.copy()
        evaluations = []
        weight_history = [backtest_weights.copy()]

        if verbose:
            log(f"[回测] 测试 {test_count} 期, 每期训练数据 {train_count} 期")
            log(f"[回测] 初始权重: {dict(sorted(backtest_weights.items(), key=lambda x: x[1], reverse=True)[:3])}")

        # 期号 -> 索引映射，避免每期线性扫描整个 history
        issue_index = {d["issue"]: j for j, d in enumerate(self.history)}

        for i, target_draw in enumerate(test_draws):
            # 找到目标期在 history 中的位置
            target_idx = issue_index.get(target_draw["issue"])
            if target_idx is None:
                continue

            # 训练数据: target_idx 之后的数据 (更早的期数)
            train_data = self.history[target_idx + 1: target_idx + 1 + train_count]
            if len(train_data) < 20:
                continue

            # 预测
            predictor = EnsemblePredictor(backtest_weights)
            predictions = predictor.predict(train_data, top_n=1)

            if predictions:
                pred = predictions[0]
                eval_result = self.iterator.evaluate_prediction(pred, target_draw)
                eval_result["target_issue"] = target_draw["issue"]
                eval_result["target_date"] = target_draw.get("date", "")
                evaluations.append(eval_result)

                # 打印进度
                status = "✅" if eval_result["blue_hit"] or eval_result["red_hits"] >= 3 else "  "
                if verbose:
                    print(f"  [{i+1}/{test_count}] {status} 期号{target_draw['issue']} "
                          f"红命中{eval_result['red_hits']}/6 "
                          f"蓝{'✓' if eval_result['blue_hit'] else '✗'} "
                          f"得分{eval_result['score']}")

                # 执行迭代
                if run_iteration and len(evaluations) >= 3:
                    avg_score = sum(e["score"] for e in evaluations[-10:]) / min(len(evaluations[-10:]), 10)
                    learning_rate = 0.05

                    if avg_score >= 30:
                        sorted_w = sorted(backtest_weights.items(), key=lambda x: x[1], reverse=True)
                        for idx, (name, w) in enumerate(sorted_w):
                            if idx < 3:
                                backtest_weights[name] = w * (1 + learning_rate)
                            else:
                                backtest_weights[name] = w * (1 - learning_rate * 0.5)
                    else:
                        uniform = 1.0 / len(backtest_weights)
                        for name in backtest_weights:
                            backtest_weights[name] = backtest_weights[name] * (1 - learning_rate) + uniform * learning_rate

                    total = sum(backtest_weights.values())
                    backtest_weights = {k: v / total for k, v in backtest_weights.items()}
                    weight_history.append(backtest_weights.copy())

        # 统计结果
        if not evaluations:
            return {"error": "回测未能产生任何评估结果"}

        avg_red = sum(e["red_hits"] for e in evaluations) / len(evaluations)
        blue_hits = sum(e["blue_hit"] for e in evaluations)
        blue_rate = blue_hits / len(evaluations)
        avg_score = sum(e["score"] for e in evaluations) / len(evaluations)
        red_dist = Counter(e["red_hits"] for e in evaluations)

        # 计算随机基准
        # 红球: 从33选6, 命中k个的概率服从超几何分布
        # E[命中] = 6 * 6/33 ≈ 1.09
        # 蓝球: 1/16 = 0.0625
        random_red_expect = RED_COUNT * RED_COUNT / RED_MAX  # ≈ 1.09
        random_blue_expect = 1.0 / BLUE_MAX  # ≈ 0.0625

        return {
            "test_count": len(evaluations),
            "train_count": train_count,
            "avg_red_hits": round(avg_red, 2),
            "random_red_expect": round(random_red_expect, 2),
            "blue_hit_rate": round(blue_rate, 4),
            "random_blue_expect": round(random_blue_expect, 4),
            "blue_hits": blue_hits,
            "avg_score": round(avg_score, 2),
            "red_hit_distribution": dict(sorted(red_dist.items())),
            "initial_weights": DEFAULT_WEIGHTS,
            "final_weights": backtest_weights,
            "weight_changes": {k: round(backtest_weights[k] - DEFAULT_WEIGHTS.get(k, 0), 4)
                              for k in backtest_weights},
            "weight_history": weight_history,
            "best_prediction": max(evaluations, key=lambda x: x["score"]),
            "evaluations": evaluations,
        }


# ============================================================================
# 统计分析模块 [NEW v2.0]
# ============================================================================
class StatsAnalyzer:
    """综合统计分析：遗漏排行、区间分布、重号、数据健康检查。"""

    def __init__(self, history: List[Dict]):
        self.history = history

    def gap_ranking(self, top_n: int = 10) -> Dict:
        """红球和蓝球遗漏排行榜。"""
        if not self.history:
            return {"error": "无历史数据"}

        # 计算每个号码的遗漏值
        red_gap = {}
        for i in range(RED_MIN, RED_MAX + 1):
            gap = 0
            for draw in self.history:
                if i in draw["reds"]:
                    break
                gap += 1
            red_gap[i] = gap

        blue_gap = {}
        for i in range(BLUE_MIN, BLUE_MAX + 1):
            gap = 0
            for draw in self.history:
                if draw["blue"] == i:
                    break
                gap += 1
            blue_gap[i] = gap

        # 排序
        red_ranking = sorted(red_gap.items(), key=lambda x: x[1], reverse=True)[:top_n]
        blue_ranking = sorted(blue_gap.items(), key=lambda x: x[1], reverse=True)[:top_n]

        # 计算平均遗漏
        avg_red_gap = sum(red_gap.values()) / len(red_gap) if red_gap else 0
        avg_blue_gap = sum(blue_gap.values()) / len(blue_gap) if blue_gap else 0

        return {
            "red_top_cold": [{"number": n, "gap": g, "cold_level": _cold_level(g, avg_red_gap)} for n, g in red_ranking],
            "blue_top_cold": [{"number": n, "gap": g, "cold_level": _cold_level(g, avg_blue_gap)} for n, g in blue_ranking],
            "avg_red_gap": round(avg_red_gap, 1),
            "avg_blue_gap": round(avg_blue_gap, 1),
        }

    def hot_cold_summary(self, hot_window: int = 10, cold_window: int = 30) -> Dict:
        """冷热号汇总。"""
        if not self.history:
            return {"error": "无历史数据"}

        recent_hot = self.history[:hot_window]
        recent_cold = self.history[:cold_window]

        red_hot = set()
        for d in recent_hot:
            red_hot.update(d["reds"])
        blue_hot = {d["blue"] for d in recent_hot}

        red_in_cold_window = set()
        for d in recent_cold:
            red_in_cold_window.update(d["reds"])
        blue_in_cold_window = {d["blue"] for d in recent_cold}

        red_cold = [i for i in range(RED_MIN, RED_MAX + 1) if i not in red_in_cold_window]
        blue_cold = [i for i in range(BLUE_MIN, BLUE_MAX + 1) if i not in blue_in_cold_window]

        return {
            "red_hot": sorted(red_hot),
            "red_cold": sorted(red_cold),
            "red_warm": sorted(set(range(RED_MIN, RED_MAX + 1)) - red_hot - set(red_cold)),
            "blue_hot": sorted(blue_hot),
            "blue_cold": sorted(blue_cold),
            "blue_warm": sorted(set(range(BLUE_MIN, BLUE_MAX + 1)) - blue_hot - set(blue_cold)),
        }

    def zone_distribution(self) -> Dict:
        """区间分布 (一区1-11, 二区12-22, 三区23-33)。"""
        if len(self.history) < 20:
            return {"error": "数据不足"}

        zone_counts = {"zone1": [], "zone2": [], "zone3": []}
        for draw in self.history[:100]:
            z1 = sum(1 for r in draw["reds"] if 1 <= r <= 11)
            z2 = sum(1 for r in draw["reds"] if 12 <= r <= 22)
            z3 = sum(1 for r in draw["reds"] if 23 <= r <= 33)
            zone_counts["zone1"].append(z1)
            zone_counts["zone2"].append(z2)
            zone_counts["zone3"].append(z3)

        return {
            "zone1_avg": round(sum(zone_counts["zone1"]) / len(zone_counts["zone1"]), 2),
            "zone2_avg": round(sum(zone_counts["zone2"]) / len(zone_counts["zone2"]), 2),
            "zone3_avg": round(sum(zone_counts["zone3"]) / len(zone_counts["zone3"]), 2),
            "typical": "各区间约 2 个号码为最常见分布",
        }

    def repeat_analysis(self) -> Dict:
        """重号分析：与上期重复的号码统计。"""
        if len(self.history) < 2:
            return {"error": "数据不足"}

        repeat_counts = []
        for i in range(min(100, len(self.history) - 1)):
            curr = set(self.history[i]["reds"])
            prev = set(self.history[i + 1]["reds"])
            repeat_counts.append(len(curr & prev))

        avg_repeat = sum(repeat_counts) / len(repeat_counts) if repeat_counts else 0
        dist = Counter(repeat_counts)

        return {
            "avg_repeat": round(avg_repeat, 2),
            "distribution": dict(sorted(dist.items())),
            "typical": "平均每期有 1-2 个重号",
            "latest_repeats": [],
        }

    def data_health_check(self) -> Dict:
        """数据健康检查：验证期号连续性、数据完整性。"""
        if not self.history:
            return {"status": "no_data", "issues": ["无历史数据"]}

        issues = []
        info = []

        # 1. 检查期号格式和排序
        issues_sorted = sorted(self.history, key=lambda x: x["issue"], reverse=True)
        if issues_sorted != self.history:
            issues.append("数据未按期号降序排列")

        # 2. 检查期号连续性
        for i in range(len(self.history) - 1):
            curr = self.history[i].get("issue", "")
            next_i = self.history[i + 1].get("issue", "")
            if len(curr) >= 7 and len(next_i) >= 7:
                try:
                    cy = int(curr[:4])
                    cs = int(curr[4:])
                    ny = int(next_i[:4])
                    ns = int(next_i[4:])
                    # 跳过跨年边界，只报告缺失超过 2 期的情况
                    expected = cs - 1
                    if cy == ny and ns != expected and abs(ns - expected) > 1:
                        issues.append(f"期号不连续: {curr} → {next_i} (预期 {cy}{expected:03d})")
                except (ValueError, IndexError):
                    pass

        # 3. 检查数据完整性
        total = len(self.history)
        invalid = 0
        for d in self.history:
            reds = d.get("reds", [])
            blue = d.get("blue")
            if len(reds) != RED_COUNT or not all(RED_MIN <= r <= RED_MAX for r in reds):
                invalid += 1
            elif not (BLUE_MIN <= (blue or 0) <= BLUE_MAX):
                invalid += 1

        if invalid > 0:
            issues.append(f"{invalid} 条记录数据不完整")

        # 4. 数据时间跨度
        if len(self.history) >= 2:
            first_date = self.history[-1].get("date", "?")
            last_date = self.history[0].get("date", "?")
            info.append(f"数据跨度: {first_date} ~ {last_date}")

        info.append(f"总期数: {total}")
        info.append(f"数据源: {self.history[0].get('source', 'unknown') if self.history else 'none'}")

        return {
            "status": "healthy" if not issues else "issues_found",
            "total_draws": total,
            "info": info,
            "issues": issues,
            "is_healthy": len(issues) == 0,
        }


def _cold_level(gap: int, avg: float) -> str:
    """判断冷号等级。"""
    if gap == 0:
        return "当期"
    if gap < avg * 0.5:
        return "热号"
    if gap < avg:
        return "温号"
    if gap < avg * 2:
        return "冷号"
    return "极冷"


# ============================================================================
# 号码组合评估 [NEW v2.3]
# ============================================================================
def validate_combination(reds: List[int], blue: int) -> List[str]:
    """校验一组号码是否合法，返回问题列表（空列表表示合法）。"""
    problems = []
    if len(reds) != RED_COUNT:
        problems.append(f"红球数量应为 {RED_COUNT} 个，实际 {len(reds)} 个")
    if len(set(reds)) != len(reds):
        duplicated = sorted({r for r in reds if reds.count(r) > 1})
        problems.append(f"红球存在重复: {' '.join(f'{r:02d}' for r in duplicated)}")
    out_of_range = [r for r in reds if not (RED_MIN <= r <= RED_MAX)]
    if out_of_range:
        problems.append(f"红球超出 {RED_MIN}-{RED_MAX}: {out_of_range}")
    if not isinstance(blue, int) or isinstance(blue, bool) or not (BLUE_MIN <= blue <= BLUE_MAX):
        problems.append(f"蓝球超出 {BLUE_MIN}-{BLUE_MAX}: {blue}")
    return problems


def analyze_combination(reds: List[int], blue: int,
                        history: Optional[List[Dict]] = None) -> Dict[str, Any]:
    """对一组号码做多维度合理性评估，返回可机读的结构化结果。

    analyze 与 compare 共用同一套口径，避免两个命令给出互相矛盾的评价。
    """
    reds = sorted(int(r) for r in reds)
    scores: Dict[str, int] = {}
    details: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {}

    def add(name: str, score: int, verdict: str, detail: str = ""):
        scores[name] = score
        details.append({"name": name, "score": score, "verdict": verdict, "detail": detail})

    # 1. 和值
    s = sum(reds)
    stats["sum"] = s
    if history:
        hist_sums = [sum(d["reds"]) for d in history[:200]]
        mean_sum = sum(hist_sums) / len(hist_sums)
        std_sum = (sum((x - mean_sum) ** 2 for x in hist_sums) / len(hist_sums)) ** 0.5 or SUM_STD
        z_score = (s - mean_sum) / std_sum
        stats.update({"sum_mean": round(mean_sum, 1), "sum_std": round(std_sum, 1),
                      "sum_z": round(z_score, 2)})
        if abs(z_score) < 0.5:
            add("和值", 100, "✅ 非常合理", f"{s} (均值 {mean_sum:.0f}, z={z_score:+.2f})")
        elif abs(z_score) < 1.0:
            add("和值", 80, "✅ 合理", f"{s} (均值 {mean_sum:.0f}, z={z_score:+.2f})")
        elif abs(z_score) < 1.5:
            add("和值", 50, "⚠️ 偏离常见范围", f"{s} (z={z_score:+.2f})")
        else:
            add("和值", 20, "❌ 明显偏离", f"{s} (z={z_score:+.2f})")
    else:
        add("和值", 100 if SUM_LOW <= s <= SUM_HIGH else 50,
            "✅ 常见范围" if SUM_LOW <= s <= SUM_HIGH else "⚠️ 偏离常见范围", str(s))

    # 2. 奇偶比
    odd_count = sum(1 for r in reds if r % 2 == 1)
    even_count = RED_COUNT - odd_count
    stats["odd_even"] = f"{odd_count}:{even_count}"
    if (odd_count, even_count) in [(3, 3), (2, 4), (4, 2)]:
        add("奇偶比", 100, "✅ 最常见比例", stats["odd_even"])
    elif (odd_count, even_count) in [(1, 5), (5, 1)]:
        add("奇偶比", 50, "⚠️ 较少见", stats["odd_even"])
    else:
        add("奇偶比", 20, "❌ 罕见比例", stats["odd_even"])

    # 3. 大小比
    small_count = sum(1 for r in reds if r <= 16)
    big_count = RED_COUNT - small_count
    stats["big_small"] = f"{big_count}:{small_count}"
    if (big_count, small_count) in [(3, 3), (2, 4), (4, 2)]:
        add("大小比", 100, "✅ 最常见比例", stats["big_small"])
    elif (big_count, small_count) in [(1, 5), (5, 1)]:
        add("大小比", 50, "⚠️ 较少见", stats["big_small"])
    else:
        add("大小比", 20, "❌ 罕见比例", stats["big_small"])

    # 4. 连号
    consec_pairs = [f"{reds[i]:02d}-{reds[i+1]:02d}"
                    for i in range(len(reds) - 1) if reds[i + 1] - reds[i] == 1]
    stats["consecutive"] = consec_pairs
    if consec_pairs:
        add("连号", 80, "✅ 含连号", ", ".join(consec_pairs))
    else:
        add("连号", 50, "⚠️ 无连号", "约35%期数无连号")

    # 5. 跨度
    span = max(reds) - min(reds)
    stats["span"] = span
    if 18 <= span <= 30:
        add("跨度", 100, "✅ 常见范围", str(span))
    elif 12 <= span <= 32:
        add("跨度", 60, "⚠️ 接近边界", str(span))
    else:
        add("跨度", 20, "❌ 罕见跨度", str(span))

    # 6. AC 值
    diffs = {abs(reds[j] - reds[i]) for i in range(len(reds)) for j in range(i + 1, len(reds))}
    ac = len(diffs) - (RED_COUNT - 1)
    stats["ac"] = ac
    if 6 <= ac <= 10:
        add("AC值", 100, "✅ 常见范围", str(ac))
    elif 4 <= ac <= 12:
        add("AC值", 60, "⚠️ 接近边界", str(ac))
    else:
        add("AC值", 20, "❌ 罕见AC值", str(ac))

    # 7. 区间分布
    z1 = sum(1 for r in reds if 1 <= r <= 11)
    z2 = sum(1 for r in reds if 12 <= r <= 22)
    z3 = sum(1 for r in reds if 23 <= r <= 33)
    stats["zones"] = f"{z1}:{z2}:{z3}"
    if 0 not in (z1, z2, z3):
        add("区间", 100, "✅ 各区间均有号码", stats["zones"])
    elif min(z1, z2, z3) == 0 and max(z1, z2, z3) <= 4:
        add("区间", 50, "⚠️ 某区间为空", stats["zones"])
    else:
        add("区间", 20, "❌ 分布极不均匀", stats["zones"])

    # 8. 尾数
    tails = [r % 10 for r in reds]
    unique_tails = len(set(tails))
    stats["tails"] = tails
    if unique_tails >= 5:
        add("尾数", 100, "✅ 尾数分散", f"{unique_tails} 个不同尾数")
    elif unique_tails >= 4:
        add("尾数", 60, "⚠️ 有重复尾数", f"{unique_tails} 个不同尾数")
    else:
        add("尾数", 30, "❌ 尾数过于集中", f"{unique_tails} 个不同尾数")

    # 9. 蓝球
    stats["blue"] = blue
    if history:
        blue_gap = 0
        for d in history:
            if d.get("blue") == blue:
                break
            blue_gap += 1
        stats["blue_gap"] = blue_gap
        recent_blues = {d["blue"] for d in history[:10]}
        if blue in recent_blues:
            verdict = "⚠️ 近期出现过（热号）"
        elif blue_gap > 20:
            verdict = "✅ 遗漏较久（冷号回补）"
        else:
            verdict = "✅ 正常"
        add("蓝球", 80, verdict, f"遗漏 {blue_gap} 期")
        repeats = sorted(set(reds) & set(history[0]["reds"]))
        stats["repeat_with_last"] = repeats
    else:
        add("蓝球", 80, "✅ 无从判断（无历史数据）", str(blue))

    composite = round(sum(scores.values()) / len(scores), 1) if scores else 0.0
    if composite >= 80:
        verdict = "优秀"
    elif composite >= 60:
        verdict = "良好"
    elif composite >= 40:
        verdict = "一般"
    else:
        verdict = "较差"

    return {
        "reds": reds,
        "blue": blue,
        "scores": scores,
        "details": details,
        "stats": stats,
        "composite": composite,
        "verdict": verdict,
    }


# ============================================================================
# CLI 接口
# ============================================================================
def _fmt_num(value: Any) -> str:
    """号码格式化：None/非整数时回退为字符串，避免 `:02d` 崩溃。"""
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:02d}"
    return "?" if value is None else str(value)


def emit_json(payload: Any):
    """统一的 JSON 输出入口（脚本可解析、可复现）。"""
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def format_output(result: Dict) -> str:
    """格式化输出结果。"""
    lines = []
    lines.append("=" * 70)
    lines.append("  🎯 双色球预测系统 (SSQ Predictor)")
    lines.append("=" * 70)
    lines.append("")

    # 最新开奖
    latest = result.get("latest_draw", {})
    lines.append(f"📌 最新开奖: 第{latest.get('issue', '?')}期 ({latest.get('date', '?')})")
    reds_str = " ".join(f"{r:02d}" for r in latest.get("reds", []))
    lines.append(f"   红球: {reds_str}  |  蓝球: {_fmt_num(latest.get('blue'))}")
    lines.append(f"   数据来源: {result.get('data_source', '?')}  |  历史数据: {result.get('history_count', 0)}期")

    freshness = result.get("data_freshness") or {}
    if freshness.get("is_stale"):
        lines.append(f"   ⚠️ {freshness.get('hint') or '本地缓存可能过期，建议先运行 fetch'}")
    lines.append("")

    # 下期预测
    lines.append(f"🔮 预测下期: 第{result.get('next_issue', '?')}期")
    next_draw = result.get("next_draw") or {}
    if next_draw.get("next_draw_at"):
        lines.append(f"   🕘 开奖时间: {next_draw['next_draw_at']} ({next_draw.get('weekday', '?')})")
    lines.append("-" * 70)

    for pred in result.get("predictions", []):
        reds_str = " ".join(f"{r:02d}" for r in pred["reds"])
        lines.append(f"  第{pred['rank']}组  🔴 {reds_str}  🔵 {_fmt_num(pred.get('blue'))}")
        lines.append(f"  置信度: {pred['confidence']}%")
        lines.append(f"  理由:")
        for line in pred["reasoning"].split("\n"):
            lines.append(f"    {line}")
        lines.append("")

    # 模型信息
    lines.append("-" * 70)
    lines.append("📊 模型权重 (经自我迭代优化):")
    weights = result.get("model_weights", {})
    for name, w in sorted(weights.items(), key=lambda x: x[1], reverse=True):
        bar = "█" * int(w * 100)
        lines.append(f"  {name:15s} {w:.2%} {bar}")

    # 模型元数据
    metas = result.get("model_metas", {})
    if metas:
        lines.append("")
        lines.append("📈 模型分析数据:")
        for name, meta in metas.items():
            meta_str = ", ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in meta.items())
            lines.append(f"  {name}: {meta_str}")

    lines.append("")
    lines.append(result.get("disclaimer", ""))
    lines.append("=" * 70)
    return "\n".join(lines)


def cmd_predict(args):
    """预测命令。"""
    predictor = SSQPredictor()
    predictor.load_history(args.count, offline=args.offline)
    result = predictor.predict(args.top_n)

    if "error" in result:
        if args.json:
            emit_json(result)
        else:
            print(f"❌ {result['error']}")
        sys.exit(1)

    if args.json:
        emit_json(result)
    else:
        print(format_output(result))

    # 保存结果
    if args.save:
        output_file = DATA_DIR / f"prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        if not args.json:
            print(f"\n💾 预测结果已保存至: {output_file}")


def cmd_next(args):
    """下期期号 / 开奖时间 / 倒计时 [NEW v2.3]。"""
    predictor = SSQPredictor()
    predictor.load_history(args.count, offline=args.offline)
    if not predictor.history:
        payload = {"error": "无法获取历史数据"}
        if args.json:
            emit_json(payload)
        else:
            print(f"❌ {payload['error']}")
        sys.exit(1)

    latest = predictor.history[0]
    info = next_draw_info(latest)
    payload = {
        **info,
        "history_count": len(predictor.history),
        "data_freshness": cache_freshness(),
    }

    if args.json:
        emit_json(payload)
        return

    print("=" * 60)
    print("  🗓️  双色球开奖时程")
    print("=" * 60)
    print(f"  最新一期: 第{info['latest_issue']}期 ({info['latest_date']})")
    print(f"  下期期号: 第{info['next_issue']}期")
    if info["next_draw_at"]:
        print(f"  开奖时间: {info['next_draw_at']} ({info['weekday']})")
        hours = info["hours_until"]
        if hours is not None and hours >= 0:
            print(f"  倒计时:   约 {hours:.1f} 小时")
        elif hours is not None:
            print(f"  倒计时:   已过 {abs(hours):.1f} 小时（数据可能尚未更新）")
        if info["is_draw_imminent"]:
            print("  ⏰ 24 小时内开奖，建议先 fetch 刷新最新一期")
    else:
        print("  开奖时间: 无法解析最新开奖日期")
    fresh = payload["data_freshness"]
    if fresh.get("is_stale"):
        print(f"  ⚠️ {fresh.get('hint')}")
    print("=" * 60)


def cmd_explain(args):
    """解释本期融合过程：各模型权重与各自 top 号码 [NEW v2.3]。"""
    predictor = SSQPredictor()
    predictor.load_history(args.count, offline=args.offline)
    if not predictor.history:
        payload = {"error": "无法获取历史数据"}
        if args.json:
            emit_json(payload)
        else:
            print(f"❌ {payload['error']}")
        sys.exit(1)

    ensemble = EnsemblePredictor(predictor.iterator.weights)
    ensemble.predict(predictor.history, top_n=1)
    picks = ensemble.model_picks()
    metas = {name: out["_meta"] for name, out in ensemble.model_outputs.items() if "_meta" in out}

    payload = {
        "next_issue": next_issue_for(predictor.history[0]),
        "history_count": len(predictor.history),
        "model_weights": predictor.iterator.weights,
        "model_picks": picks,
        "model_metas": metas,
        "disclaimer": "⚠️ 各模型给出的只是概率排序，不代表真实开奖结果。",
    }

    if args.json:
        emit_json(payload)
        return

    print("=" * 72)
    print(f"  🧠 模型分解: 第{payload['next_issue']}期")
    print("=" * 72)
    print(f"  {'模型':<14} {'权重':>7}   红球 top-6                 蓝球")
    print("-" * 72)
    for name, w in sorted(predictor.iterator.weights.items(), key=lambda kv: -kv[1]):
        pick = picks.get(name, {})
        reds = " ".join(f"{r:02d}" for r in pick.get("reds", []))
        blue = _fmt_num(pick.get("blue"))
        print(f"  {name:<14} {w:>6.2%}   {reds:<26} {blue}")
    print("-" * 72)
    print("  说明: 权重由自我迭代维护，跨模型不可直接比较各自概率；")
    print("        top-6 是该模型自己的排序结果，用于事后逐模型对账。")
    print("=" * 72)


def cmd_fetch(args):
    """获取数据命令。"""
    fetcher = DataFetcher()
    draws = fetcher.fetch_all(args.count, offline=args.offline)
    payload = {
        "count": len(draws),
        "latest": draws[0] if draws else None,
        "earliest": draws[-1] if draws else None,
        "offline": args.offline,
        "data_freshness": cache_freshness(),
    }
    if args.json:
        emit_json(payload)
        return
    if draws:
        print(f"✅ 成功获取 {len(draws)} 期双色球开奖数据")
        print(f"   最新: 第{draws[0]['issue']}期 ({draws[0].get('date', '?')})")
        print(f"   红球: {' '.join(f'{r:02d}' for r in draws[0]['reds'])} 蓝球: {_fmt_num(draws[0]['blue'])}")
        print(f"   最早: 第{draws[-1]['issue']}期 ({draws[-1].get('date', '?')})")
        print(f"   数据来源: {draws[0].get('source', '?')}")
    else:
        print("❌ 获取数据失败")


def cmd_iterate(args):
    """自我迭代命令。"""
    predictor = SSQPredictor()
    predictor.load_history(offline=args.offline)
    result = predictor.iterate()

    if args.json:
        emit_json(result)
        return

    print("\n" + "=" * 70)
    print("  🔄 自我迭代结果")
    print("=" * 70)

    if result.get("status") == "insufficient_data":
        print(f"  ⚠️ {result['message']}")
        print("  请先多次运行预测命令，待有足够数据后再迭代。")
    else:
        print(f"  评估预测数: {result['evaluations_count']}")
        print(f"  平均得分: {result['avg_score']}")
        print(f"  平均红球命中: {result['avg_red_hits']}")
        print(f"  蓝球命中率: {result['blue_hit_rate']:.2%}")
        print(f"  调整模式: {result.get('mode', 'ensemble')} "
              f"({'逐模型对账' if result.get('mode') == 'per_model' else '整体得分代理'})")
        print()
        print("  权重调整:")
        for name, change in result.get("weight_changes", {}).items():
            direction = "↑" if change > 0 else "↓" if change < 0 else "→"
            print(f"    {name:15s} {direction} {abs(change):.4f}")
        stats = result.get("model_stats") or {}
        if stats:
            print()
            print("  各模型近期表现:")
            for name, s in sorted(stats.items(), key=lambda kv: -kv[1]["avg_score"]):
                print(f"    {name:15s} 得分{s['avg_score']:6.2f}  红球{s['avg_red_hits']:.2f}  "
                      f"蓝球{s['blue_hit_rate']:.2%}  (n={s['evaluations']})")
    print("=" * 70)


def cmd_evaluate(args):
    """评估历史预测命令。"""
    predictor = SSQPredictor()
    predictor.load_history(offline=args.offline)
    result = predictor.evaluate_history()

    if args.json:
        emit_json(result)
        return

    print("\n" + "=" * 70)
    print("  📊 历史预测评估")
    print("=" * 70)

    if result.get("status") == "no_evaluable_predictions":
        print(f"  ⚠️ {result['message']}")
    else:
        print(f"  总预测次数: {result['total_predictions']}")
        print(f"  可评估数: {result['evaluated']}  (待开奖: {result.get('pending', 0)})")
        print(f"  平均红球命中: {result['avg_red_hits']}")
        print(f"  蓝球命中: {result['blue_hits']}次 ({result['blue_hit_rate']:.2%})")
        print(f"  红球命中分布: {result['red_hit_distribution']}")

        # 奖级统计 [NEW v2.2]
        prize_dist = result.get("prize_distribution", {})
        if prize_dist:
            print(f"  中奖组数: {result.get('winning_count', 0)}  奖级分布: {prize_dist}")
        else:
            print("  中奖组数: 0")

        best = result.get("best_prediction", {})
        if best:
            print()
            print(f"  最佳预测:")
            print(f"    预测红球: {' '.join(f'{r:02d}' for r in best.get('pred_reds', []))}")
            print(f"    实际红球: {' '.join(f'{r:02d}' for r in best.get('actual_reds', []))}")
            print(f"    预测蓝球: {_fmt_num(best.get('pred_blue'))}")
            print(f"    实际蓝球: {_fmt_num(best.get('actual_blue'))}")
            print(f"    红球命中: {best.get('red_hits', 0)}个")
            print(f"    蓝球命中: {'✅' if best.get('blue_hit') else '❌'}")
            print(f"    得分: {best.get('score', 0)}")
    print("=" * 70)


def cmd_latest(args):
    """获取最新开奖命令。"""
    predictor = SSQPredictor()
    if args.offline:
        predictor.load_history(offline=True)
        latest = predictor.history[0] if predictor.history else None
    else:
        latest = predictor.get_latest()

    if latest:
        matched = [r for r in predictor.iterator.predictions
                   if r.get("target_issue") == latest["issue"]]
        reconciliation = []
        for idx, rec in enumerate(matched, 1):
            ev = predictor.iterator.evaluate_prediction(rec, latest)
            reconciliation.append({"index": idx, **ev})

        payload = {
            "latest": latest,
            "next_draw": next_draw_info(latest),
            "reconciliation": reconciliation,
        }
        if args.json:
            emit_json(payload)
            return

        print(f"\n📌 最新双色球开奖结果:")
        print(f"  期号: {latest['issue']}")
        print(f"  日期: {latest.get('date', '?')}")
        print(f"  红球: {' '.join(f'{r:02d}' for r in latest['reds'])}")
        print(f"  蓝球: {_fmt_num(latest['blue'])}")
        print(f"  来源: {latest.get('source', '?')}")
        nd = payload["next_draw"]
        if nd.get("next_draw_at"):
            print(f"  下期: 第{nd['next_issue']}期 {nd['next_draw_at']} ({nd['weekday']})")

        # 预测自动对账 [NEW v2.2]: 命中本期开奖的历史预测自动评估命中与奖级
        if reconciliation:
            print(f"\n🔁 本期预测自动对账 (共{len(reconciliation)}组):")
            for ev in reconciliation:
                level = ev["prize_level"] or "未中奖"
                print(f"  预测{ev['index']}: {' '.join(f'{r:02d}' for r in ev['pred_reds'])} + "
                      f"{_fmt_num(ev['pred_blue'])} "
                      f"→ 红中{ev['red_hits']}/6 蓝{'✓' if ev['blue_hit'] else '✗'} ({level})")
    else:
        if args.json:
            emit_json({"error": "获取最新开奖结果失败"})
        else:
            print("❌ 获取最新开奖结果失败")


def cmd_backtest(args):
    """回测命令: 用历史数据验证预测准确率和自我迭代效果。"""
    predictor = SSQPredictor()
    result = predictor.backtest(
        test_count=args.test_count,
        train_count=args.train_count,
        run_iteration=not args.no_iteration,
        offline=args.offline,
        verbose=not args.json,
    )

    if "error" in result:
        if args.json:
            emit_json(result)
        else:
            print(f"❌ {result['error']}")
        sys.exit(1)

    if args.json:
        emit_json(result)
        return

    print("\n" + "=" * 70)
    print("  🧪 回测结果报告")
    print("=" * 70)
    print(f"  测试期数: {result['test_count']}")
    print(f"  训练数据: 每期{result['train_count']}期")
    print()

    # 准确率对比
    print("  📊 准确率对比 (模型 vs 随机基准):")
    print(f"    红球平均命中: {result['avg_red_hits']}  (随机基准: {result['random_red_expect']})")
    diff_red = result['avg_red_hits'] - result['random_red_expect']
    print(f"    红球超额命中: {diff_red:+.2f}  {'✅ 优于随机' if diff_red > 0 else '⚠️ 未优于随机'}")
    print(f"    蓝球命中率:   {result['blue_hit_rate']:.2%}  (随机基准: {result['random_blue_expect']:.2%})")
    diff_blue = result['blue_hit_rate'] - result['random_blue_expect']
    print(f"    蓝球超额命中: {diff_blue:+.4f}  {'✅ 优于随机' if diff_blue > 0 else '⚠️ 未优于随机'}")
    print(f"    平均得分:     {result['avg_score']}  (随机期望约20)")
    print()

    # 红球命中分布
    print("  📈 红球命中分布:")
    dist = result['red_hit_distribution']
    for hits in sorted(dist.keys()):
        count = dist[hits]
        bar = "█" * count
        print(f"    命中{hits}个: {count:3d}次 {bar}")
    print()

    # 权重变化
    print("  🔄 自我迭代权重变化:")
    changes = result.get('weight_changes', {})
    for name, change in sorted(changes.items(), key=lambda x: abs(x[1]), reverse=True):
        direction = "↑" if change > 0 else "↓" if change < 0 else "="
        initial = result['initial_weights'].get(name, 0)
        final = result['final_weights'].get(name, 0)
        print(f"    {name:15s} {initial:.2%} -> {final:.2%} ({direction}{abs(change):.4f})")
    print()

    # 最佳预测
    best = result.get('best_prediction', {})
    if best:
        print("  🏆 最佳预测:")
        print(f"    期号: {best.get('target_issue', '?')}")
        print(f"    预测红球: {' '.join(f'{r:02d}' for r in best.get('pred_reds', []))}")
        print(f"    实际红球: {' '.join(f'{r:02d}' for r in best.get('actual_reds', []))}")
        print(f"    预测蓝球: {_fmt_num(best.get('pred_blue'))}  实际蓝球: {_fmt_num(best.get('actual_blue'))}")
        print(f"    红球命中: {best.get('red_hits', 0)}/6  蓝球: {'✅' if best.get('blue_hit') else '❌'}")
        print(f"    得分: {best.get('score', 0)}")

    print()
    print("  ⚠️ 双色球为随机事件，回测结果仅供研究参考，不保证未来表现。")
    print("=" * 70)

    if args.save:
        output_file = DATA_DIR / f"backtest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n💾 回测结果已保存至: {output_file}")


def cmd_stats(args):
    """综合统计命令。"""
    predictor = SSQPredictor()
    predictor.load_history(args.count, offline=args.offline)
    analyzer = StatsAnalyzer(predictor.history)

    health = analyzer.data_health_check()
    gaps = analyzer.gap_ranking()
    hc = analyzer.hot_cold_summary()
    zones = analyzer.zone_distribution()
    repeats = analyzer.repeat_analysis()

    output = {
        "history_count": len(predictor.history),
        "data_freshness": cache_freshness(),
        "health": health,
        "gap_ranking": gaps,
        "hot_cold": hc,
        "zone_distribution": zones,
        "repeat_analysis": repeats,
    }
    if args.json:
        emit_json(output)
        return

    print("\n" + "=" * 70)
    print("  📊 双色球综合统计分析")
    print("=" * 70)

    # 数据健康
    print(f"\n📋 数据状态: {'✅ 健康' if health['is_healthy'] else '⚠️ 有问题'}")
    for info in health.get("info", []):
        print(f"   {info}")
    for issue in health.get("issues", []):
        print(f"   ⚠️ {issue}")

    # 遗漏排行
    print(f"\n📈 红球遗漏排行 (平均遗漏 {gaps.get('avg_red_gap', 0):.1f} 期):")
    for item in gaps.get("red_top_cold", [])[:10]:
        bar = "█" * min(item["gap"], 30)
        print(f"   {item['number']:02d}  遗漏 {item['gap']:3d} 期 [{item['cold_level']}] {bar}")

    print(f"\n📈 蓝球遗漏排行 (平均遗漏 {gaps.get('avg_blue_gap', 0):.1f} 期):")
    for item in gaps.get("blue_top_cold", []):
        bar = "█" * min(item["gap"], 30)
        print(f"   {item['number']:02d}  遗漏 {item['gap']:3d} 期 [{item['cold_level']}] {bar}")

    # 冷热号
    print(f"\n🔥 冷热号:")
    print(f"   红球热号(近10期): {' '.join(f'{r:02d}' for r in hc.get('red_hot', []))}")
    print(f"   红球冷号(≥30期未出): {' '.join(f'{r:02d}' for r in hc.get('red_cold', []))}")
    print(f"   蓝球热号(近10期): {' '.join(f'{b:02d}' for b in hc.get('blue_hot', []))}")
    print(f"   蓝球冷号(≥30期未出): {' '.join(f'{b:02d}' for b in hc.get('blue_cold', []))}")

    # 区间分布
    if "error" not in zones:
        print(f"\n📐 区间分布 (近100期平均):")
        print(f"   一区(01-11): {zones['zone1_avg']:.1f} 个 | 二区(12-22): {zones['zone2_avg']:.1f} 个 | 三区(23-33): {zones['zone3_avg']:.1f} 个")
        print(f"   {zones.get('typical', '')}")

    # 重号分析
    if "error" not in repeats:
        print(f"\n🔄 重号分析:")
        print(f"   平均重号数: {repeats['avg_repeat']:.1f} 个/期")
        for k, v in sorted(repeats.get("distribution", {}).items()):
            bar = "█" * v
            print(f"   重号 {k} 个: {v:3d} 次 {bar}")
        print(f"   {repeats.get('typical', '')}")

    # 和值统计
    if predictor.history:
        sums = [sum(d["reds"]) for d in predictor.history[:100]]
        print(f"\n📐 和值统计 (近{len(sums)}期):")
        print(f"   均值: {sum(sums)/len(sums):.0f} | 最小: {min(sums)} | 最大: {max(sums)}")
        span_vals = [max(d["reds"]) - min(d["reds"]) for d in predictor.history[:100]]
        print(f"   跨度均值: {sum(span_vals)/len(span_vals):.0f} | 最小: {min(span_vals)} | 最大: {max(span_vals)}")

    print("\n" + "=" * 70)
    print("  ⚠️ 统计仅供参考，双色球为独立随机事件")
    print("=" * 70)

    if args.save:
        output_file = DATA_DIR / f"stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n💾 统计结果已保存至: {output_file}")


def cmd_analyze(args):
    """深度分析单个号码组合的合理性。"""
    reds = sorted(args.reds)
    blue = args.blue
    problems = validate_combination(reds, blue)
    if problems:
        if args.json:
            emit_json({"error": problems})
        else:
            for problem in problems:
                print(f"❌ {problem}")
        sys.exit(1)
    predictor = SSQPredictor()
    predictor.load_history(args.count, offline=args.offline)
    analysis = analyze_combination(reds, blue, predictor.history)

    if args.json:
        emit_json(analysis)
        return

    print("\n" + "=" * 70)
    print("  🔍 号码组合深度分析")
    print("=" * 70)
    reds_str = " ".join(f"{r:02d}" for r in reds)
    print(f"  红球: {reds_str}  |  蓝球: {blue:02d}")
    print()

    icons = {"和值": "📐", "奇偶比": "🔢", "大小比": "📏", "连号": "🔗",
             "跨度": "📏", "AC值": "🔢", "区间": "📐", "尾数": "🔢", "蓝球": "🔵"}
    for item in analysis["details"]:
        icon = icons.get(item["name"], "•")
        detail = f" ({item['detail']})" if item["detail"] else ""
        print(f"  {icon} {item['name']}: {detail.strip()} {item['verdict']}")

    stats = analysis["stats"]
    repeats = stats.get("repeat_with_last")
    if repeats is not None:
        print(f"  🔄 重号: {repeats if repeats else '无'} "
              f"(与上期重复{len(repeats)}个)")
    tail_repeat = sorted({t for t in stats.get("tails", []) if stats.get("tails", []).count(t) > 1})
    if tail_repeat:
        print(f"  🔢 重复尾数: {tail_repeat}")

    print()
    print("-" * 70)
    print(f"  {'✅' if analysis['composite'] >= 80 else '⚠️' if analysis['composite'] >= 40 else '❌'} "
          f"综合评分: {analysis['verdict']} ({analysis['composite']:.0f}/100)")
    for name, score in analysis["scores"].items():
        bar = "█" * (score // 10)
        print(f"    {name:6s} {score:3d} {bar}")
    print()
    print("  ⚠️ 分析仅供参考，双色球为独立随机事件")
    print("=" * 70)


def cmd_compare(args):
    """对比多组号码的综合评分（使用与 analyze 相同的口径）。"""
    groups = []
    for group_str in args.groups:
        parts = group_str.replace(",", " ").split()
        try:
            nums = [int(x) for x in parts]
        except ValueError:
            log(f"❌ 无法解析: {group_str}")
            continue
        if len(nums) != 7:
            log(f"❌ 每组需要 7 个号码（6红+1蓝），实际 {len(nums)} 个: {group_str}")
            continue
        reds, blue = sorted(nums[:6]), nums[6]
        problems = validate_combination(reds, blue)
        if problems:
            log(f"❌ {group_str}: {'; '.join(problems)}")
            continue
        groups.append((reds, blue))

    if not groups:
        if args.json:
            emit_json({"error": "无有效号码组"})
        sys.exit(1)

    predictor = SSQPredictor()
    predictor.load_history(args.count, offline=args.offline)
    analyses = [analyze_combination(reds, blue, predictor.history) for reds, blue in groups]
    ranking = sorted(range(len(analyses)), key=lambda i: -analyses[i]["composite"])

    if args.json:
        emit_json({
            "groups": analyses,
            "ranking": [{"rank": r + 1, "group": i + 1, "composite": analyses[i]["composite"],
                         "verdict": analyses[i]["verdict"]} for r, i in enumerate(ranking)],
        })
        return

    print("\n" + "=" * 70)
    print("  📊 号码组合对比")
    print("=" * 70)

    for idx, analysis in enumerate(analyses):
        reds_str = " ".join(f"{r:02d}" for r in analysis["reds"])
        s = analysis["stats"]
        print(f"\n  第{idx+1}组: 🔴 {reds_str}  🔵 {analysis['blue']:02d}  "
              f"综合 {analysis['composite']:.0f} ({analysis['verdict']})")
        print(f"    和值={s['sum']}  奇偶={s['odd_even']}  大小={s['big_small']}  "
              f"跨度={s['span']}  AC={s['ac']}  区间={s['zones']}  "
              f"连号={'有' if s['consecutive'] else '无'}")

    print()
    print("-" * 70)
    print("  🏆 排名:")
    for rank, idx in enumerate(ranking, 1):
        analysis = analyses[idx]
        mark = "👑" if rank == 1 else "  "
        print(f"    {mark} 第{rank}名: 第{idx+1}组  {analysis['composite']:.0f}/100  "
              f"({analysis['verdict']})  🔵{analysis['blue']:02d}")
    print()
    print("  ⚠️ 评分基于历史统计特征，双色球为独立随机事件，不构成投注建议。")
    print("=" * 70)


def _run_self_test() -> Dict:
    """自检测试核心，返回检查项字典。"""
    print("=" * 50)
    print("  SSQ Predictor 自检测试")
    print("=" * 50)

    checks = {}

    # 1. 模块导入
    checks["data_dir_exists"] = DATA_DIR.exists()
    checks["history_file"] = HISTORY_FILE.exists()
    print(f"  [{'✅' if checks['data_dir_exists'] else '❌'}] 数据目录: {DATA_DIR}")
    print(f"  [{'✅' if checks['history_file'] else '⚠️'}] 历史缓存: {'存在' if checks['history_file'] else '需要 fetch'}")

    # 2. 依赖库
    for lib, flag in [("requests", HAS_REQUESTS), ("numpy", HAS_NUMPY),
                       ("bs4", HAS_BS4), ("scipy", HAS_SCIPY)]:
        status = "✅" if flag else "⚠️"
        print(f"  [{status}] {lib}: {'可用' if flag else '未安装'}")

    # 3. 模型注册
    checks["models"] = len(MODEL_REGISTRY)
    print(f"  [✅] 模型注册: {checks['models']} 个")

    # 4. 数据加载测试
    fetcher = DataFetcher()
    cache = fetcher._load_cache()
    checks["cache_loaded"] = len(cache) > 0
    print(f"  [{'✅' if checks['cache_loaded'] else '⚠️'}] 缓存数据: {len(cache)} 期")

    # 4.5 数据新鲜度检查 [NEW v2.2]
    fresh = cache_freshness()
    if fresh["exists"]:
        age = fresh["age_days"] if fresh["age_days"] is not None else 0
        checks["data_fresh"] = not fresh["is_stale"]
        mark = "✅" if checks["data_fresh"] else "⚠️"
        suffix = f" ({fresh['hint']})" if fresh["is_stale"] else ""
        print(f"  [{mark}] 数据新鲜度: 缓存于 {age:.0f} 天前, 最新期 {fresh['latest_issue']}{suffix}")

    # 5. 基础预测测试（离线模式，不写预测记录）
    predict_result = {}
    if cache:
        predictor = SSQPredictor()
        predictor.history = cache[:50]
        result = predictor.predict(top_n=1, record=False)
        predict_result = result
        checks["predict_ok"] = "error" not in result
        pred = result.get("predictions", [{}])[0] if result.get("predictions") else {}
        reds_ok = len(pred.get("reds", [])) == RED_COUNT
        blue_ok = BLUE_MIN <= pred.get("blue", 0) <= BLUE_MAX
        checks["pred_valid"] = reds_ok and blue_ok
        print(f"  [{'✅' if checks.get('predict_ok') else '❌'}] 预测功能: {'OK' if checks.get('predict_ok') else '失败'}")
        if checks.get("predict_ok") and pred.get("reds"):
            print(f"      预测号码: {' '.join(f'{r:02d}' for r in pred.get('reds', []))} + {_fmt_num(pred.get('blue'))}")

    # 6. 统计功能测试
    if cache:
        analyzer = StatsAnalyzer(cache[:50])
        gaps = analyzer.gap_ranking(5)
        hc = analyzer.hot_cold_summary()
        checks["stats_ok"] = "error" not in gaps and "error" not in hc
        print(f"  [{'✅' if checks.get('stats_ok') else '❌'}] 统计功能: {'OK' if checks.get('stats_ok') else '失败'}")

    # 7. v2.3 能力检查
    if cache:
        latest = cache[0]
        parsed = parse_issue(latest.get("issue"))
        checks["issue_parse"] = parsed is not None
        print(f"  [{'✅' if checks['issue_parse'] else '❌'}] 期号解析: {latest.get('issue')} -> {parsed}")

        draw_info = next_draw_info(latest)
        checks["next_draw"] = bool(draw_info.get("next_issue")) and draw_info["next_issue"] != "unknown"
        print(f"  [{'✅' if checks['next_draw'] else '⚠️'}] 下期推算: 第{draw_info.get('next_issue')}期 "
              f"{draw_info.get('next_draw_at') or ''}")

        picks = predict_result.get("model_picks") or {}
        picks_ok = len(picks) == len(MODEL_REGISTRY) and all(
            len(v.get("reds", [])) == RED_COUNT for v in picks.values())
        checks["model_picks"] = picks_ok
        print(f"  [{'✅' if picks_ok else '❌'}] 逐模型号码: {len(picks)}/{len(MODEL_REGISTRY)} 个模型")

        problems = validate_combination([1, 1, 2, 3, 4, 34], 0)
        checks["validation"] = len(problems) >= 3
        print(f"  [{'✅' if checks['validation'] else '❌'}] 输入校验: 检出 {len(problems)} 类非法输入")

    # 汇总
    ok = sum(1 for v in checks.values() if isinstance(v, bool) and v)
    total = sum(1 for v in checks.values() if isinstance(v, bool))
    print(f"\n  通过: {ok}/{total}")
    print("=" * 50)
    return checks


def cmd_self_test(args):
    """自检测试。"""
    if getattr(args, "json", False):
        import io
        from contextlib import redirect_stdout

        buffer = io.StringIO()
        with redirect_stdout(buffer):
            checks = _run_self_test()
        emit_json(checks)
        return
    _run_self_test()


def _positive_int(text: str) -> int:
    """argparse 类型：只接受正整数。"""
    try:
        value = int(text)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"需要正整数，收到 {text!r}")
    if value <= 0:
        raise argparse.ArgumentTypeError(f"需要正整数，收到 {value}")
    return value


def main():
    parser = argparse.ArgumentParser(
        description="双色球预测系统 - 基于多模型集成与自我迭代",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
⚠️ 免责声明: 双色球为随机事件，本工具仅供数学研究与娱乐参考，不构成投注建议。

公共参数 (所有命令可用):
  --json        输出机器可读 JSON（便于脚本/看板消费）
  --seed N      固定随机种子，预测结果可复现
  --offline     离线模式，只读本地缓存，不访问网络

示例:
  python ssq_predictor.py predict              # 预测下期 (默认3组)
  python ssq_predictor.py predict --top-n 5 --seed 42        # 可复现的5组
  python ssq_predictor.py predict --json       # JSON 输出
  python ssq_predictor.py next                 # 下期期号/开奖时间/倒计时
  python ssq_predictor.py explain              # 各模型权重与各自 top 号码
  python ssq_predictor.py fetch --count 300    # 获取300期历史数据
  python ssq_predictor.py iterate              # 执行自我迭代
  python ssq_predictor.py evaluate             # 评估历史预测准确率
  python ssq_predictor.py latest               # 获取最新开奖结果 (含预测自动对账)
  python ssq_predictor.py backtest             # 回测验证模型准确率
  python ssq_predictor.py backtest --test-count 50 --save  # 回测50期并保存
  python ssq_predictor.py stats                # 综合统计分析
  python ssq_predictor.py analyze --reds 1 5 12 18 25 30 --blue 8  # 组合深度分析
  python ssq_predictor.py compare "01 05 12 18 25 30 08" "02 06 13 19 26 31 09"  # 多组对比
        """,
    )

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="以 JSON 输出（脚本可解析）")
    common.add_argument("--seed", type=int, default=None, help="随机种子，固定后预测可复现")
    common.add_argument("--offline", action="store_true", help="离线模式：只读本地缓存")

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # predict
    p_predict = subparsers.add_parser("predict", parents=[common], help="预测下一期开奖号码")
    p_predict.add_argument("--top-n", type=_positive_int, default=3, help="预测组数 (默认3，最多16)")
    p_predict.add_argument("--count", type=_positive_int, default=200, help="使用历史数据期数 (默认200)")
    p_predict.add_argument("--save", action="store_true", help="保存预测结果到文件")

    # next [NEW v2.3]
    p_next = subparsers.add_parser("next", parents=[common], help="下期期号、开奖时间与倒计时")
    p_next.add_argument("--count", type=_positive_int, default=200, help="使用历史数据期数 (默认200)")

    # explain [NEW v2.3]
    p_explain = subparsers.add_parser("explain", parents=[common], help="分解各模型权重与各自 top 号码")
    p_explain.add_argument("--count", type=_positive_int, default=200, help="使用历史数据期数 (默认200)")

    # fetch
    p_fetch = subparsers.add_parser("fetch", parents=[common], help="获取历史开奖数据")
    p_fetch.add_argument("--count", type=_positive_int, default=200, help="获取期数 (默认200)")

    # iterate
    subparsers.add_parser("iterate", parents=[common], help="执行自我迭代，优化模型权重")

    # evaluate
    subparsers.add_parser("evaluate", parents=[common], help="评估历史预测准确率")

    # latest
    subparsers.add_parser("latest", parents=[common], help="获取最新一期开奖结果")

    # backtest
    p_backtest = subparsers.add_parser("backtest", parents=[common],
                                      help="回测验证模型准确率和自我迭代效果")
    p_backtest.add_argument("--test-count", type=_positive_int, default=20, help="测试期数 (默认20)")
    p_backtest.add_argument("--train-count", type=_positive_int, default=100, help="每次预测训练数据期数 (默认100)")
    p_backtest.add_argument("--no-iteration", action="store_true", help="不执行自我迭代，仅测试固定权重")
    p_backtest.add_argument("--save", action="store_true", help="保存回测结果到文件")

    # stats
    p_stats = subparsers.add_parser("stats", parents=[common],
                                    help="综合统计分析：遗漏排行/冷热号/区间分布/重号/数据健康")
    p_stats.add_argument("--count", type=_positive_int, default=200, help="使用历史数据期数 (默认200)")
    p_stats.add_argument("--save", action="store_true", help="保存统计结果到文件")

    # self-test
    subparsers.add_parser("self-test", parents=[common], help="自检测试：验证模块和数据是否正常")

    # analyze
    p_analyze = subparsers.add_parser("analyze", parents=[common], help="深度分析单个号码组合的合理性")
    p_analyze.add_argument("--reds", type=int, nargs=6, required=True, help="6个红球号码")
    p_analyze.add_argument("--blue", type=int, required=True, help="蓝球号码")
    p_analyze.add_argument("--count", type=_positive_int, default=200, help="使用历史数据期数 (默认200)")

    # compare
    p_compare = subparsers.add_parser("compare", parents=[common], help="对比多组号码的综合评分")
    p_compare.add_argument("groups", nargs="+", help="号码组，每组格式: '01 05 12 18 25 30 08'")
    p_compare.add_argument("--count", type=_positive_int, default=200, help="使用历史数据期数 (默认200)")

    args = parser.parse_args()

    # 固定随机种子 [NEW v2.3]: random 与 numpy 两条路径都要设置，否则采样仍不可复现
    if getattr(args, "seed", None) is not None:
        random.seed(args.seed)
        if HAS_NUMPY:
            try:
                np.random.seed(args.seed % (2 ** 32))
            except (ValueError, TypeError):
                pass

    if args.command == "predict":
        cmd_predict(args)
    elif args.command == "next":
        cmd_next(args)
    elif args.command == "explain":
        cmd_explain(args)
    elif args.command == "fetch":
        cmd_fetch(args)
    elif args.command == "iterate":
        cmd_iterate(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "latest":
        cmd_latest(args)
    elif args.command == "backtest":
        cmd_backtest(args)
    elif args.command == "stats":
        cmd_stats(args)
    elif args.command == "self-test":
        cmd_self_test(args)
    elif args.command == "analyze":
        cmd_analyze(args)
    elif args.command == "compare":
        cmd_compare(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

# ============================================================================
# LOGGING_AND_COMMENTS_DECISIONS
# ============================================================================
# 日志：
#   - 运行期进度/回退/失败信息统一走 stderr（log()），stdout 只留给结果与 --json，
#     保证 `predict --json | jq` 这类管道不会拿到混入的 "[数据获取]" 行。
#   - CLI 面向人的错误用 print（stdout），因为此时没有 JSON 消费者。
#   - 预测记录/权重/迭代日志写盘失败只告警不中断，属于可降级副作用。
# 注释：
#   - 保留解释"为什么"的注释：跨年期号、逐模型对账回退、蓝球降权、多样性约束。
#   - 删除或未新增逐行 what 注释；函数/类名已表达行为。
#   - 文档字符串保留参数与返回结构，便于 tests 直接对照字段。
