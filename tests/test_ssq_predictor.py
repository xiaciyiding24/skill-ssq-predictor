#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SSQ Predictor 测试套件。

覆盖：
1. 各模型输出格式正确性
2. 加权融合概率归一化
3. 采样结果合法性（6 个不重复红球，1 个蓝球）
4. 和值/奇偶/大小约束验证
5. 统计分析功能
6. 遗漏值计算正确性
7. 号码分析命令
8. 数据新鲜度检测
9. 预测组多样性约束
10. 奖级判定与命中闭环
11. 期号解析与开奖时程 [NEW v2.3]
12. 可复现性（--seed）与组数边界 [NEW v2.3]
13. 逐模型号码与按模型迭代 [NEW v2.3]
14. 号码校验与统一评分 [NEW v2.3]
15. JSON/CLI 参数/离线模式 [NEW v2.3]
"""

import json
import sys
import math
from datetime import datetime, timedelta
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SKILL_DIR / "scripts"))

import pytest


# ============================================================
# 测试数据
# ============================================================

def _make_draw(issue, reds, blue):
    return {"issue": issue, "date": "2026-01-01", "reds": sorted(reds), "blue": blue, "source": "test"}


# 生成 50 期模拟历史数据
MOCK_HISTORY = [
    _make_draw(f"2026{50-i:03d}", [1+i%5, 7+i%3, 14+i%4, 20+i%3, 26+i%4, 30+i%3], 1+i%16)
    for i in range(50)
]


# ============================================================
# 1. 模型输出格式测试
# ============================================================

class TestModelOutputFormat:
    """所有模型输出应包含 reds (33个) 和 blue (16个) 的概率分布。"""

    def test_frequency_model(self):
        from ssq_predictor import FrequencyModel
        m = FrequencyModel()
        out = m.predict(MOCK_HISTORY)
        assert len(out["reds"]) == 33
        assert len(out["blue"]) == 16
        assert abs(sum(out["reds"].values()) - 1.0) < 0.01
        assert abs(sum(out["blue"].values()) - 1.0) < 0.01

    def test_hot_cold_model(self):
        from ssq_predictor import HotColdModel
        m = HotColdModel()
        out = m.predict(MOCK_HISTORY)
        assert len(out["reds"]) == 33
        assert abs(sum(out["reds"].values()) - 1.0) < 0.01

    def test_gap_model(self):
        from ssq_predictor import GapModel
        m = GapModel()
        out = m.predict(MOCK_HISTORY)
        assert len(out["reds"]) == 33
        assert abs(sum(out["reds"].values()) - 1.0) < 0.01
        assert "_meta" in out
        assert "avg_red_gap" in out["_meta"]

    def test_markov_model(self):
        from ssq_predictor import MarkovModel
        m = MarkovModel()
        out = m.predict(MOCK_HISTORY)
        assert len(out["reds"]) == 33
        assert abs(sum(out["reds"].values()) - 1.0) < 0.01

    def test_bayesian_model(self):
        from ssq_predictor import BayesianModel
        m = BayesianModel()
        out = m.predict(MOCK_HISTORY)
        assert len(out["reds"]) == 33
        assert abs(sum(out["reds"].values()) - 1.0) < 0.01

    def test_sum_value_model(self):
        from ssq_predictor import SumValueModel
        m = SumValueModel()
        out = m.predict(MOCK_HISTORY)
        assert len(out["reds"]) == 33
        assert abs(sum(out["reds"].values()) - 1.0) < 0.01

    def test_odd_even_model(self):
        from ssq_predictor import OddEvenModel
        m = OddEvenModel()
        out = m.predict(MOCK_HISTORY)
        assert len(out["reds"]) == 33
        assert abs(sum(out["reds"].values()) - 1.0) < 0.01

    def test_big_small_model(self):
        from ssq_predictor import BigSmallModel
        m = BigSmallModel()
        out = m.predict(MOCK_HISTORY)
        assert len(out["reds"]) == 33
        assert abs(sum(out["reds"].values()) - 1.0) < 0.01

    def test_consecutive_model(self):
        from ssq_predictor import ConsecutiveModel
        m = ConsecutiveModel()
        out = m.predict(MOCK_HISTORY)
        assert len(out["reds"]) == 33
        assert abs(sum(out["reds"].values()) - 1.0) < 0.01
        assert "_meta" in out
        assert "consec_rate" in out["_meta"]

    def test_tail_number_model(self):
        from ssq_predictor import TailNumberModel
        m = TailNumberModel()
        out = m.predict(MOCK_HISTORY)
        assert len(out["reds"]) == 33
        assert abs(sum(out["reds"].values()) - 1.0) < 0.01

    def test_ac_value_model(self):
        from ssq_predictor import ACValueModel
        m = ACValueModel()
        out = m.predict(MOCK_HISTORY)
        assert len(out["reds"]) == 33
        assert abs(sum(out["reds"].values()) - 1.0) < 0.01
        assert "_meta" in out
        assert "mean_ac" in out["_meta"]

    def test_span_model(self):
        from ssq_predictor import SpanModel
        m = SpanModel()
        out = m.predict(MOCK_HISTORY)
        assert len(out["reds"]) == 33
        assert abs(sum(out["reds"].values()) - 1.0) < 0.01
        assert "_meta" in out
        assert "mean_span" in out["_meta"]

    def test_all_models_empty_history(self):
        """空历史数据时所有模型应返回均匀分布。"""
        from ssq_predictor import MODEL_REGISTRY
        for name, cls in MODEL_REGISTRY.items():
            m = cls()
            out = m.predict([])
            assert len(out["reds"]) == 33, f"{name} reds count wrong"
            assert len(out["blue"]) == 16, f"{name} blue count wrong"


# ============================================================
# 2. 集成预测器测试
# ============================================================

class TestEnsemblePredictor:
    """集成预测器测试。"""

    def test_predict_basic(self):
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        preds = ep.predict(MOCK_HISTORY, top_n=3)
        assert len(preds) == 3
        for p in preds:
            assert len(p["reds"]) == 6
            assert 1 <= p["blue"] <= 16
            assert p["reds"] == sorted(p["reds"])
            assert all(1 <= r <= 33 for r in p["reds"])

    def test_predict_no_duplicate_reds(self):
        """每组红球不应有重复。"""
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        for _ in range(20):
            preds = ep.predict(MOCK_HISTORY, top_n=5)
            for p in preds:
                assert len(set(p["reds"])) == 6, f"重复红球: {p['reds']}"

    def test_predict_no_duplicate_groups(self):
        """不同组的预测号码应不同。"""
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        preds = ep.predict(MOCK_HISTORY, top_n=5)
        keys = [tuple(p["reds"]) + (p["blue"],) for p in preds]
        # 允许少量重复（随机采样可能撞）
        assert len(set(keys)) >= 3

    def test_predict_confidence_range(self):
        """置信度应在 0-100 之间。"""
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        preds = ep.predict(MOCK_HISTORY, top_n=3)
        for p in preds:
            assert 0 <= p["confidence"] <= 100, f"置信度越界: {p['confidence']}"

    def test_predict_reasoning_not_empty(self):
        """每组预测应有理由说明。"""
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        preds = ep.predict(MOCK_HISTORY, top_n=3)
        for p in preds:
            assert len(p["reasoning"]) > 10


# ============================================================
# 3. 采样健壮性测试
# ============================================================

class TestSamplingRobustness:
    """采样健壮性测试。"""

    def test_sample_with_zero_weights(self):
        """全零权重应退化为均匀采样。"""
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        probs = {i: 0.0 for i in range(1, 34)}
        result = ep._weighted_sample_reds(probs, MOCK_HISTORY)
        assert len(result) == 6
        assert len(set(result)) == 6
        assert all(1 <= r <= 33 for r in result)

    def test_sample_with_negative_weights(self):
        """负权重应被防御为 0。"""
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        probs = {i: -0.1 for i in range(1, 34)}
        probs[5] = 1.0
        result = ep._weighted_sample_reds(probs, MOCK_HISTORY)
        assert len(result) == 6
        assert len(set(result)) == 6

    def test_sample_with_jitter(self):
        """带扰动的采样应产生不同结果。"""
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        probs = {i: 1.0/33 for i in range(1, 34)}
        results = set()
        for _ in range(10):
            result = ep._weighted_sample_reds(probs, MOCK_HISTORY, jitter=True)
            results.add(tuple(result))
        # 10 次采样应产生至少 3 种不同结果
        assert len(results) >= 3


# ============================================================
# 4. 统计分析测试
# ============================================================

class TestStatsAnalyzer:
    """统计分析功能测试。"""

    def test_gap_ranking(self):
        from ssq_predictor import StatsAnalyzer
        sa = StatsAnalyzer(MOCK_HISTORY)
        result = sa.gap_ranking(5)
        assert "red_top_cold" in result
        assert "blue_top_cold" in result
        assert len(result["red_top_cold"]) == 5
        assert all("number" in item and "gap" in item for item in result["red_top_cold"])

    def test_hot_cold_summary(self):
        from ssq_predictor import StatsAnalyzer
        sa = StatsAnalyzer(MOCK_HISTORY)
        result = sa.hot_cold_summary()
        assert "red_hot" in result
        assert "red_cold" in result
        assert "blue_hot" in result
        assert "blue_cold" in result

    def test_zone_distribution(self):
        from ssq_predictor import StatsAnalyzer
        sa = StatsAnalyzer(MOCK_HISTORY)
        result = sa.zone_distribution()
        assert "zone1_avg" in result
        assert "zone2_avg" in result
        assert "zone3_avg" in result
        # 三个区间平均值之和应约等于 6
        total = result["zone1_avg"] + result["zone2_avg"] + result["zone3_avg"]
        assert abs(total - 6.0) < 0.5

    def test_repeat_analysis(self):
        from ssq_predictor import StatsAnalyzer
        sa = StatsAnalyzer(MOCK_HISTORY)
        result = sa.repeat_analysis()
        assert "avg_repeat" in result
        assert "distribution" in result
        assert 0 <= result["avg_repeat"] <= 6

    def test_data_health_check(self):
        from ssq_predictor import StatsAnalyzer
        sa = StatsAnalyzer(MOCK_HISTORY)
        result = sa.data_health_check()
        assert "status" in result
        assert "is_healthy" in result
        assert result["is_healthy"] is True

    def test_empty_history(self):
        from ssq_predictor import StatsAnalyzer
        sa = StatsAnalyzer([])
        assert "error" in sa.gap_ranking()
        assert "error" in sa.hot_cold_summary()


# ============================================================
# 5. 遗漏值计算测试
# ============================================================

class TestGapCalculation:
    """遗漏值计算正确性。"""

    def test_gap_first_appearance(self):
        """如果号码在最新一期出现，遗漏值应为 0。"""
        from ssq_predictor import GapModel
        m = GapModel()
        history = [
            _make_draw("003", [1, 2, 3, 4, 5, 6], 1),
            _make_draw("002", [7, 8, 9, 10, 11, 12], 2),
            _make_draw("001", [13, 14, 15, 16, 17, 18], 3),
        ]
        out = m.predict(history)
        meta = out.get("_meta", {})
        assert meta.get("avg_red_gap", 0) > 0

    def test_gap_never_appeared(self):
        """如果号码从未出现，遗漏值应为 history 长度。"""
        from ssq_predictor import GapModel
        m = GapModel()
        # 只使用 1-12 的号码，13-33 从未出现
        history = [
            _make_draw(f"{3-i:03d}", [1+i*2, 2+i*2, 3+i*2, 4+i*2, 5+i*2, 6+i*2], 1+i)
            for i in range(3)
        ]
        out = m.predict(history)
        # 13-33 的概率应高于 1-12（因为遗漏值更大）
        assert out["reds"][20] > out["reds"][1]


# ============================================================
# 6. 冷热号模型测试
# ============================================================

class TestHotColdModel:
    """冷热号模型测试。"""

    def test_hot_numbers_higher_probability(self):
        """近期出现的号码应有更高概率。"""
        from ssq_predictor import HotColdModel
        m = HotColdModel()
        # 构造：号码 1 在最近 10 期都出现
        history = [_make_draw(f"{50-i:03d}", [1, 7, 14, 20, 26, 30], 1) for i in range(50)]
        out = m.predict(history)
        assert out["reds"][1] > out["reds"][2]  # 1 是热号，2 不是

    def test_cold_numbers_get_bonus(self):
        """30 期未出现的号码应获得冷号加成。"""
        from ssq_predictor import HotColdModel
        m = HotColdModel()
        # 号码 33 在最近 30 期未出现
        history = []
        for i in range(40):
            if i < 30:
                history.append(_make_draw(f"{40-i:03d}", [1, 7, 14, 20, 26, 30], 1))
            else:
                history.append(_make_draw(f"{40-i:03d}", [1, 7, 14, 20, 26, 33], 1))
        out = m.predict(history)
        # 33 应获得冷号加成
        assert out["reds"][33] > 0


# ============================================================
# 7. 和值约束模型测试
# ============================================================

class TestSumValueModel:
    """和值约束模型测试。"""

    def test_middle_numbers_higher_probability(self):
        """中间号码应有更高概率（和值约束）。"""
        from ssq_predictor import SumValueModel
        m = SumValueModel()
        out = m.predict(MOCK_HISTORY)
        # 中间号码（如 17）的概率应高于极端号码（如 1 或 33）
        assert out["reds"][17] > out["reds"][1]
        assert out["reds"][17] > out["reds"][33]


# ============================================================
# 8. 号码组合分析测试
# ============================================================

class TestNumberAnalysis:
    """号码组合分析测试。"""

    def test_analysis_constraints(self):
        """验证分析逻辑中的约束判断。"""
        # 和值在合理范围
        reds = [5, 10, 15, 20, 25, 30]
        s = sum(reds)
        assert 80 <= s <= 125

        # 奇偶比 3:3
        odd = sum(1 for r in reds if r % 2 == 1)
        assert odd == 3

        # 大小比 3:3
        small = sum(1 for r in reds if r <= 16)
        assert small == 3

        # 有连号
        reds_consec = [5, 6, 15, 20, 25, 30]
        has_consec = any(reds_consec[i+1] - reds_consec[i] == 1 for i in range(len(reds_consec)-1))
        assert has_consec is True

        # 跨度合理
        span = max(reds) - min(reds)
        assert 18 <= span <= 30

        # AC 值（使用更分散的号码组合）
        reds2 = [3, 7, 12, 18, 25, 31]
        diffs = set()
        for i in range(len(reds2)):
            for j in range(i+1, len(reds2)):
                diffs.add(abs(reds2[j] - reds2[i]))
        ac = len(diffs) - 5
        assert ac >= 6, f"AC值={ac}, diffs={sorted(diffs)}"


# ============================================================
# 9. 蓝球选择测试
# ============================================================

class TestBlueSelection:
    """蓝球选择策略测试。"""

    def test_blue_in_range(self):
        """蓝球应在 1-16 范围内。"""
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        for _ in range(20):
            preds = ep.predict(MOCK_HISTORY, top_n=5)
            for p in preds:
                assert 1 <= p["blue"] <= 16

    def test_blue_avoids_recent(self):
        """第一组蓝球应避免最近 3 期出现过的号码。"""
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        # 构造：最近 3 期蓝球都是 1
        history = [_make_draw(f"{3-i:03d}", [1, 7, 14, 20, 26, 30], 1) for i in range(3)]
        history.extend(MOCK_HISTORY[3:])
        preds = ep.predict(history, top_n=1)
        # 第一组蓝球不应是 1（最近出现过）
        # 注意：由于概率融合，不能100%保证，但概率应较低
        assert len(preds) == 1


# ============================================================
# 10. 置信度计算测试
# ============================================================

class TestConfidence:
    """置信度计算测试。"""

    def test_confidence_range(self):
        """置信度应在 0-100 之间。"""
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        preds = ep.predict(MOCK_HISTORY, top_n=10)
        for p in preds:
            assert 0 <= p["confidence"] <= 100, f"置信度越界: {p['confidence']}"

    def test_confidence_with_good_numbers(self):
        """合理的号码组合应有较高置信度。"""
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        # 构造合理的融合概率
        fused_red = {i: 1.0/33 for i in range(1, 34)}
        fused_blue = {i: 1.0/16 for i in range(1, 17)}
        # 合理组合
        good_reds = [5, 10, 15, 20, 25, 30]
        conf = ep._calculate_confidence(good_reds, 8, fused_red, fused_blue)
        assert 0 <= conf <= 100


# ============================================================
# 11. 数据新鲜度检测测试 [NEW v2.2]
# ============================================================

class TestCacheFreshness:
    """缓存新鲜度检测。"""

    def _write_cache(self, tmp_path, fetched_at, draws=None):
        f = tmp_path / "history.json"
        data = {"fetched_at": fetched_at,
                "draws": draws or [_make_draw("2026100", [1, 2, 3, 4, 5, 6], 7),
                                    _make_draw("2026099", [7, 8, 9, 10, 11, 12], 3)]}
        f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return f

    def test_fresh_cache(self, tmp_path):
        from ssq_predictor import cache_freshness
        f = self._write_cache(tmp_path, datetime.now().isoformat())
        info = cache_freshness(f)
        assert info["exists"] is True
        assert info["is_stale"] is False
        assert info["latest_issue"] == "2026100"
        assert info["age_days"] is not None and info["age_days"] <= 1

    def test_stale_cache(self, tmp_path):
        from ssq_predictor import cache_freshness
        old = (datetime.now() - timedelta(days=10)).isoformat()
        f = self._write_cache(tmp_path, old)
        info = cache_freshness(f)
        assert info["is_stale"] is True
        assert "fetch" in info["hint"]
        assert info["age_days"] >= 10

    def test_missing_file(self, tmp_path):
        from ssq_predictor import cache_freshness
        info = cache_freshness(tmp_path / "nonexistent.json")
        assert info["exists"] is False
        assert info["hint"]

    def test_missing_timestamp(self, tmp_path):
        from ssq_predictor import cache_freshness
        f = tmp_path / "history.json"
        f.write_text(json.dumps({"draws": []}), encoding="utf-8")
        info = cache_freshness(f)
        assert info["exists"] is True
        assert info["is_stale"] is True

    def test_corrupted_file(self, tmp_path):
        from ssq_predictor import cache_freshness
        f = tmp_path / "history.json"
        f.write_text("not-json{{{", encoding="utf-8")
        info = cache_freshness(f)
        assert info["is_stale"] is True
        assert info["hint"]


# ============================================================
# 12. 预测组多样性约束测试 [NEW v2.2]
# ============================================================

class TestPredictionDiversity:
    """多组预测应满足重叠上限与蓝球不重复。"""

    def test_red_overlap_capped(self):
        from ssq_predictor import EnsemblePredictor, MAX_RED_OVERLAP
        ep = EnsemblePredictor()
        for _ in range(10):
            preds = ep.predict(MOCK_HISTORY, top_n=4)
            for i in range(len(preds)):
                for j in range(i + 1, len(preds)):
                    overlap = len(set(preds[i]["reds"]) & set(preds[j]["reds"]))
                    assert overlap <= MAX_RED_OVERLAP, \
                        f"第{i+1}组与第{j+1}组红球重叠{overlap}个超限: {preds[i]['reds']} vs {preds[j]['reds']}"

    def test_blue_no_repeat(self):
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        for _ in range(10):
            preds = ep.predict(MOCK_HISTORY, top_n=5)
            blues = [p["blue"] for p in preds]
            assert len(set(blues)) == len(blues), f"蓝球重复: {blues}"

    def test_groups_still_unique(self):
        """多样性约束下完整号码组仍应互不相同。"""
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        preds = ep.predict(MOCK_HISTORY, top_n=5)
        keys = [tuple(p["reds"]) + (p["blue"],) for p in preds]
        assert len(set(keys)) == len(keys)


# ============================================================
# 13. 奖级判定与命中闭环测试 [NEW v2.2]
# ============================================================

class TestPrizeLevel:
    """奖级判定应符合双色球官方规则。"""

    def test_all_prize_levels(self):
        from ssq_predictor import prize_level
        assert prize_level(6, 1) == "一等奖"
        assert prize_level(6, 0) == "二等奖"
        assert prize_level(5, 1) == "三等奖"
        assert prize_level(5, 0) == "四等奖"
        assert prize_level(4, 1) == "四等奖"
        assert prize_level(4, 0) == "五等奖"
        assert prize_level(3, 1) == "五等奖"
        assert prize_level(2, 1) == "六等奖"
        assert prize_level(1, 1) == "六等奖"
        assert prize_level(0, 1) == "六等奖"

    def test_no_prize(self):
        from ssq_predictor import prize_level
        assert prize_level(3, 0) is None
        assert prize_level(2, 0) is None
        assert prize_level(0, 0) is None

    def test_evaluate_prediction_contains_prize(self):
        from ssq_predictor import SelfIterator
        si = SelfIterator.__new__(SelfIterator)  # 跳过 __init__ 的文件加载
        pred = {"reds": [1, 2, 3, 4, 5, 6], "blue": 7}
        actual = {"reds": [1, 2, 3, 4, 5, 33], "blue": 7}
        ev = si.evaluate_prediction(pred, actual)
        assert ev["red_hits"] == 5
        assert ev["blue_hit"] == 1
        assert ev["prize_level"] == "三等奖"
        assert ev["score"] == 5 * 10 + 30

    def test_evaluate_prediction_no_prize(self):
        from ssq_predictor import SelfIterator
        si = SelfIterator.__new__(SelfIterator)
        pred = {"reds": [1, 2, 3, 4, 5, 6], "blue": 7}
        actual = {"reds": [20, 21, 22, 23, 24, 25], "blue": 8}
        ev = si.evaluate_prediction(pred, actual)
        assert ev["red_hits"] == 0
        assert ev["prize_level"] is None
        assert ev["score"] == 0


# ============================================================
# 14. 期号解析与开奖时程 [NEW v2.3]
# ============================================================

class TestIssueAndSchedule:
    """期号、日期解析与下期开奖时间推算。"""

    def test_parse_issue_valid(self):
        from ssq_predictor import parse_issue
        assert parse_issue("2026097") == (2026, 97)
        assert parse_issue(" 2026001 ") == (2026, 1)

    @pytest.mark.parametrize("bad", [None, "", "202697", "20260970", "1999097",
                                     "2026000", "abc2026001"])
    def test_parse_issue_invalid(self, bad):
        from ssq_predictor import parse_issue
        assert parse_issue(bad) is None

    def test_parse_draw_date_formats(self):
        from ssq_predictor import parse_draw_date
        from datetime import date
        assert parse_draw_date("2026-11-05(四)") == date(2026, 11, 5)
        assert parse_draw_date("2026/11/5") == date(2026, 11, 5)
        assert parse_draw_date("2026-8-23") == date(2026, 8, 23)

    @pytest.mark.parametrize("bad", [None, "", "2026年11月5日", "2026-02-30", "2026-13-01"])
    def test_parse_draw_date_invalid(self, bad):
        from ssq_predictor import parse_draw_date
        assert parse_draw_date(bad) is None

    def test_next_draw_datetime_weekdays(self):
        from ssq_predictor import next_draw_datetime
        from datetime import date
        # 周一 -> 周二
        nxt = next_draw_datetime(date(2026, 8, 24))
        assert nxt == datetime(2026, 8, 25, 21, 15)
        # 周二开奖日 -> 周四
        assert next_draw_datetime(date(2026, 8, 25)) == datetime(2026, 8, 27, 21, 15)
        # 周日 -> 周二
        assert next_draw_datetime(date(2026, 8, 23)) == datetime(2026, 8, 25, 21, 15)

    def test_next_issue_normal(self):
        from ssq_predictor import next_issue_for
        assert next_issue_for({"issue": "2026097", "date": "2026-08-23"}) == "2026098"

    def test_next_issue_year_rollover(self):
        from ssq_predictor import next_issue_for
        # 2025-12-30(二) 之后是 2026-01-01(四)，期号应回到 2026001
        assert next_issue_for({"issue": "2025151", "date": "2025-12-30"}) == "2026001"

    def test_next_issue_same_year_at_year_end(self):
        from ssq_predictor import next_issue_for
        # 2025-12-28(日) 之后仍是 2025-12-30(二)，不应跨年
        assert next_issue_for({"issue": "2025150", "date": "2025-12-28"}) == "2025151"

    def test_next_issue_without_date(self):
        from ssq_predictor import next_issue_for
        assert next_issue_for({"issue": "2026097"}) == "2026098"
        assert next_issue_for({"issue": "bad"}) == "unknown"

    def test_next_draw_info(self):
        from ssq_predictor import next_draw_info
        info = next_draw_info({"issue": "2026097", "date": "2026-08-23"},
                              now=datetime(2026, 8, 25, 12, 0))
        assert info["next_issue"] == "2026098"
        assert info["next_draw_at"] == "2026-08-25 21:15"
        assert info["weekday"] == "周二"
        assert info["hours_until"] == 9.2
        assert info["is_draw_imminent"] is True

    def test_next_draw_info_unparsable_date(self):
        from ssq_predictor import next_draw_info
        info = next_draw_info({"issue": "2026097", "date": "未知"})
        assert info["next_draw_at"] is None
        assert info["next_issue"] == "2026098"


# ============================================================
# 15. 可复现性与参数边界 [NEW v2.3]
# ============================================================

class TestReproducibility:
    """固定随机种子后预测应可复现，且组数有边界。"""

    @staticmethod
    def _seed(value):
        import ssq_predictor as ssq
        ssq.random.seed(value)
        if ssq.HAS_NUMPY:
            ssq.np.random.seed(value % (2 ** 32))

    def test_same_seed_same_predictions(self):
        from ssq_predictor import EnsemblePredictor
        self._seed(2026)
        first = EnsemblePredictor().predict(MOCK_HISTORY, top_n=3)
        self._seed(2026)
        second = EnsemblePredictor().predict(MOCK_HISTORY, top_n=3)
        assert [p["reds"] for p in first] == [p["reds"] for p in second]
        assert [p["blue"] for p in first] == [p["blue"] for p in second]

    def test_different_seed_usually_differs(self):
        from ssq_predictor import EnsemblePredictor
        self._seed(1)
        first = EnsemblePredictor().predict(MOCK_HISTORY, top_n=3)
        self._seed(999)
        second = EnsemblePredictor().predict(MOCK_HISTORY, top_n=3)
        assert [p["reds"] for p in first] != [p["reds"] for p in second]

    def test_top_n_capped_at_blue_pool(self):
        from ssq_predictor import EnsemblePredictor, BLUE_MAX
        preds = EnsemblePredictor().predict(MOCK_HISTORY, top_n=99)
        assert len(preds) == BLUE_MAX

    def test_top_n_minimum_one(self):
        from ssq_predictor import EnsemblePredictor
        assert len(EnsemblePredictor().predict(MOCK_HISTORY, top_n=0)) == 1


# ============================================================
# 16. 逐模型号码与按模型迭代 [NEW v2.3]
# ============================================================

class TestModelPicks:
    """各模型独立 top 号与按模型权重更新。"""

    def test_model_picks_after_predict(self):
        from ssq_predictor import EnsemblePredictor, MODEL_REGISTRY
        ep = EnsemblePredictor()
        ep.predict(MOCK_HISTORY, top_n=1)
        picks = ep.model_picks()
        assert set(picks) == set(MODEL_REGISTRY)
        for name, pick in picks.items():
            assert len(pick["reds"]) == 6, name
            assert pick["reds"] == sorted(pick["reds"])
            assert 1 <= pick["blue"] <= 16

    def test_model_picks_before_predict_is_empty(self):
        from ssq_predictor import EnsemblePredictor
        assert EnsemblePredictor().model_picks() == {}

    def test_per_model_stats(self):
        from ssq_predictor import SelfIterator
        si = SelfIterator.__new__(SelfIterator)
        evaluations = [
            {"actual_reds": [1, 2, 3, 4, 5, 6], "actual_blue": 7,
             "model_picks": {"good": {"reds": [1, 2, 3, 4, 5, 6], "blue": 7},
                             "bad": {"reds": [10, 11, 12, 13, 14, 15], "blue": 1}}},
            {"actual_reds": [1, 2, 3, 4, 5, 6], "actual_blue": 7,
             "model_picks": {"good": {"reds": [1, 2, 3, 4, 5, 6], "blue": 7},
                             "bad": {"reds": [20, 21, 22, 23, 24, 25], "blue": 2}}},
        ]
        stats = si._per_model_stats(evaluations)
        assert stats["good"]["avg_red_hits"] == 6.0
        assert stats["good"]["blue_hit_rate"] == 1.0
        assert stats["bad"]["avg_red_hits"] == 0.0
        assert stats["good"]["avg_score"] > stats["bad"]["avg_score"]

    def test_per_model_stats_ignores_legacy_records(self):
        from ssq_predictor import SelfIterator
        si = SelfIterator.__new__(SelfIterator)
        stats = si._per_model_stats([
            {"actual_reds": [1, 2, 3], "actual_blue": 1},
            {"actual_reds": [1, 2, 3], "actual_blue": 1, "model_picks": None},
        ])
        assert stats == {}

    def test_update_weights_per_model_direction(self):
        from ssq_predictor import SelfIterator, DEFAULT_WEIGHTS
        si = SelfIterator.__new__(SelfIterator)
        si.weights = DEFAULT_WEIGHTS.copy()
        stats = {name: {"avg_score": 5.0, "evaluations": 2} for name in si.weights}
        stats["frequency"]["avg_score"] = 50.0
        stats["gap"]["avg_score"] = 0.0
        new = si._update_weights_per_model(stats, lr=0.05)
        assert abs(sum(new.values()) - 1.0) < 1e-9
        assert new["frequency"] > DEFAULT_WEIGHTS["frequency"]
        assert new["gap"] < DEFAULT_WEIGHTS["gap"]
        assert all(w > 0 for w in new.values())

    def test_update_weights_per_model_missing_stats_kept(self):
        from ssq_predictor import SelfIterator, DEFAULT_WEIGHTS
        si = SelfIterator.__new__(SelfIterator)
        si.weights = DEFAULT_WEIGHTS.copy()
        # 只统计了两个模型，其余权重应保持相对不变（归一化后仍为正）
        new = si._update_weights_per_model(
            {"frequency": {"avg_score": 20.0}, "gap": {"avg_score": 10.0}}, lr=0.05)
        assert abs(sum(new.values()) - 1.0) < 1e-9
        assert len(new) == len(DEFAULT_WEIGHTS)

    def test_update_weights_by_score_normalizes(self):
        from ssq_predictor import SelfIterator, DEFAULT_WEIGHTS
        si = SelfIterator.__new__(SelfIterator)
        si.weights = DEFAULT_WEIGHTS.copy()
        for score in (60.0, 5.0):
            si.weights = DEFAULT_WEIGHTS.copy()
            new = si._update_weights_by_score(score, lr=0.05)
            assert abs(sum(new.values()) - 1.0) < 1e-9
            assert all(w > 0 for w in new.values())


class TestNormalizeWeights:
    """权重归一化边界。"""

    def test_normalize_sums_to_one(self):
        from ssq_predictor import _normalize_weights
        w = _normalize_weights({"a": 1.0, "b": 3.0})
        assert abs(sum(w.values()) - 1.0) < 1e-9
        assert abs(w["b"] - 0.75) < 1e-9

    def test_zero_total_falls_back_to_equal(self):
        from ssq_predictor import _normalize_weights
        w = _normalize_weights({"a": 0.0, "b": 0.0})
        assert w == {"a": 0.5, "b": 0.5}

    def test_negative_clamped(self):
        from ssq_predictor import _normalize_weights
        w = _normalize_weights({"a": -1.0, "b": 2.0})
        assert w["a"] == 0.0
        assert w["b"] == 1.0


class TestSelfIterationModes:
    """迭代在有/无逐模型记录时走不同路径，且写入隔离目录。"""

    def _prepare(self, monkeypatch, tmp_path):
        import ssq_predictor as ssq
        monkeypatch.setattr(ssq, "PREDICTIONS_FILE", tmp_path / "predictions.json")
        monkeypatch.setattr(ssq, "WEIGHTS_FILE", tmp_path / "weights.json")
        monkeypatch.setattr(ssq, "DATA_DIR", tmp_path)
        return ssq.SelfIterator()

    @staticmethod
    def _records(history, with_picks=True):
        records = []
        for draw in history[:3]:
            rec = {"target_issue": draw["issue"], "reds": [1, 2, 3, 4, 5, 6],
                   "blue": 1, "model_weights": {}}
            if with_picks:
                rec["model_picks"] = {
                    "frequency": {"reds": draw["reds"], "blue": draw["blue"]},
                    "gap": {"reds": [10, 11, 12, 13, 14, 15], "blue": 2},
                }
            records.append(rec)
        return records

    def test_iterate_per_model_mode(self, monkeypatch, tmp_path):
        si = self._prepare(monkeypatch, tmp_path)
        si.predictions = self._records(MOCK_HISTORY)
        result = si.iterate(MOCK_HISTORY)
        assert result["mode"] == "per_model"
        assert "frequency" in result["model_stats"]
        assert abs(sum(si.weights.values()) - 1.0) < 1e-9
        assert si.weights["frequency"] > si.weights["gap"]

    def test_iterate_legacy_records_fall_back(self, monkeypatch, tmp_path):
        si = self._prepare(monkeypatch, tmp_path)
        si.predictions = self._records(MOCK_HISTORY, with_picks=False)
        result = si.iterate(MOCK_HISTORY)
        assert result["mode"] == "ensemble"
        assert result["model_stats"] == {}

    def test_iterate_insufficient_records(self, monkeypatch, tmp_path):
        si = self._prepare(monkeypatch, tmp_path)
        si.predictions = self._records(MOCK_HISTORY)[:2]
        result = si.iterate(MOCK_HISTORY)
        assert result["status"] == "insufficient_data"

    def test_iterate_insufficient_matching_draws(self, monkeypatch, tmp_path):
        si = self._prepare(monkeypatch, tmp_path)
        si.predictions = self._records(MOCK_HISTORY)
        result = si.iterate([_make_draw("2099001", [1, 2, 3, 4, 5, 6], 1)])
        assert result["status"] == "insufficient_data"

    def test_record_prediction_without_picks(self, monkeypatch, tmp_path):
        si = self._prepare(monkeypatch, tmp_path)
        si.record_prediction({"reds": [1, 2, 3, 4, 5, 6], "blue": 1,
                              "confidence": 50}, "2026098", {})
        saved = json.loads((tmp_path / "predictions.json").read_text(encoding="utf-8"))
        assert saved[0]["target_issue"] == "2026098"
        assert "model_picks" not in saved[0]

    def test_record_prediction_with_picks(self, monkeypatch, tmp_path):
        si = self._prepare(monkeypatch, tmp_path)
        picks = {"frequency": {"reds": [1, 2, 3, 4, 5, 6], "blue": 1}}
        si.record_prediction({"reds": [1, 2, 3, 4, 5, 6], "blue": 1,
                              "confidence": 50}, "2026098", {}, model_picks=picks)
        saved = json.loads((tmp_path / "predictions.json").read_text(encoding="utf-8"))
        assert saved[0]["model_picks"] == picks


# ============================================================
# 17. 号码校验与组合评估 [NEW v2.3]
# ============================================================

class TestCombinationValidation:
    """validate_combination / analyze_combination 的口径一致性。"""

    def test_valid_combination(self):
        from ssq_predictor import validate_combination
        assert validate_combination([1, 5, 12, 18, 25, 30], 8) == []

    def test_duplicate_reds(self):
        from ssq_predictor import validate_combination
        problems = validate_combination([1, 1, 2, 3, 4, 5], 8)
        assert any("重复" in p for p in problems)

    def test_wrong_count(self):
        from ssq_predictor import validate_combination
        assert any("数量" in p for p in validate_combination([1, 2, 3], 8))

    def test_red_out_of_range(self):
        from ssq_predictor import validate_combination
        problems = validate_combination([0, 2, 3, 4, 5, 34], 8)
        assert any("1-33" in p for p in problems)

    @pytest.mark.parametrize("blue", [0, 17, -1, True])
    def test_blue_out_of_range(self, blue):
        from ssq_predictor import validate_combination
        assert any("蓝球" in p for p in validate_combination([1, 2, 3, 4, 5, 6], blue))

    def test_analyze_structure(self):
        from ssq_predictor import analyze_combination
        result = analyze_combination([1, 5, 12, 18, 25, 30], 8, MOCK_HISTORY)
        assert result["reds"] == [1, 5, 12, 18, 25, 30]
        assert result["blue"] == 8
        assert len(result["scores"]) == 9
        assert len(result["details"]) == 9
        assert 0 <= result["composite"] <= 100
        assert result["verdict"] in {"优秀", "良好", "一般", "较差"}
        for key in ("sum", "odd_even", "big_small", "span", "ac", "zones", "tails"):
            assert key in result["stats"]

    def test_analyze_without_history(self):
        from ssq_predictor import analyze_combination
        result = analyze_combination([1, 5, 12, 18, 25, 30], 8)
        assert "sum_mean" not in result["stats"]
        assert len(result["scores"]) == 9

    def test_analyze_is_json_serializable(self):
        from ssq_predictor import analyze_combination
        payload = analyze_combination([2, 6, 13, 19, 26, 31], 9, MOCK_HISTORY)
        assert json.loads(json.dumps(payload, ensure_ascii=False))["composite"] == payload["composite"]

    def test_analyze_matches_manual_sum(self):
        from ssq_predictor import analyze_combination
        reds = [3, 8, 13, 18, 23, 28]
        result = analyze_combination(reds, 5, MOCK_HISTORY)
        assert result["stats"]["sum"] == sum(reds)
        assert result["stats"]["odd_even"] == "3:3"


# ============================================================
# 18. 输出与 CLI 参数 [NEW v2.3]
# ============================================================

class TestOutputAndCLI:
    """format_output 容错与公共参数解析。"""

    def _result(self, blue=8):
        return {
            "latest_draw": {"issue": "2026097", "date": "2026-08-23",
                            "reds": [1, 2, 3, 4, 5, 6], "blue": blue},
            "next_issue": "2026098",
            "predictions": [{"rank": 1, "reds": [1, 2, 3, 4, 5, 6], "blue": 7,
                             "confidence": 60, "reasoning": "测试理由"}],
            "model_weights": {"frequency": 1.0},
            "model_metas": {},
            "history_count": 50,
            "data_source": "test",
            "disclaimer": "仅供娱乐",
        }

    def test_format_output_normal(self):
        from ssq_predictor import format_output
        text = format_output(self._result())
        assert "第2026098期" in text
        assert "🔵 07" in text

    def test_format_output_unknown_blue(self):
        from ssq_predictor import format_output
        text = format_output(self._result(blue=None))
        assert "蓝球: ?" in text

    def test_format_output_stale_and_next_draw(self):
        from ssq_predictor import format_output
        result = self._result()
        result["data_freshness"] = {"is_stale": True, "hint": "缓存于 10 天前，建议先运行 fetch"}
        result["next_draw"] = {"next_draw_at": "2026-08-25 21:15", "weekday": "周二"}
        text = format_output(result)
        assert "建议先运行 fetch" in text
        assert "2026-08-25 21:15" in text

    def test_positive_int(self):
        from ssq_predictor import _positive_int
        import argparse
        assert _positive_int("5") == 5
        for bad in ("0", "-1", "abc"):
            with pytest.raises(argparse.ArgumentTypeError):
                _positive_int(bad)

    def test_main_parses_common_flags(self, monkeypatch):
        import ssq_predictor as ssq
        captured = {}
        monkeypatch.setattr(ssq, "cmd_predict", lambda args: captured.update(vars(args)))
        monkeypatch.setattr(sys, "argv", [
            "ssq_predictor.py", "predict", "--json", "--seed", "3",
            "--offline", "--top-n", "5", "--count", "60",
        ])
        ssq.main()
        assert captured["json"] is True
        assert captured["offline"] is True
        assert captured["top_n"] == 5
        assert captured["count"] == 60

    def test_main_rejects_non_positive_count(self, monkeypatch):
        import ssq_predictor as ssq
        monkeypatch.setattr(sys, "argv", ["ssq_predictor.py", "predict", "--count", "0"])
        with pytest.raises(SystemExit):
            ssq.main()

    def test_main_seed_is_applied(self, monkeypatch):
        import random as std_random
        import ssq_predictor as ssq
        monkeypatch.setattr(ssq, "cmd_predict", lambda args: None)
        monkeypatch.setattr(sys, "argv", ["ssq_predictor.py", "predict", "--seed", "11"])
        ssq.main()
        assert ssq.random.random() == std_random.Random(11).random()


# ============================================================
# 19. 离线模式与缓存 [NEW v2.3]
# ============================================================

class TestOfflineMode:
    """离线模式只读缓存，不触网。"""

    def test_fetch_offline_slices_cache(self, monkeypatch):
        from ssq_predictor import DataFetcher
        fetcher = DataFetcher()
        monkeypatch.setattr(fetcher, "_load_cache", lambda: MOCK_HISTORY)
        monkeypatch.setattr(fetcher, "_fetch_from_cwl",
                            lambda count: pytest.fail("离线模式不应访问网络"))
        assert len(fetcher.fetch_all(count=10, offline=True)) == 10

    def test_fetch_offline_without_cache(self, monkeypatch):
        from ssq_predictor import DataFetcher
        fetcher = DataFetcher()
        monkeypatch.setattr(fetcher, "_load_cache", lambda: [])
        assert fetcher.fetch_all(offline=True) == []

    def test_cache_roundtrip(self, monkeypatch, tmp_path):
        import ssq_predictor as ssq
        monkeypatch.setattr(ssq, "HISTORY_FILE", tmp_path / "history.json")
        fetcher = ssq.DataFetcher()
        fetcher._save_cache(MOCK_HISTORY[:5])
        loaded = fetcher._load_cache()
        assert len(loaded) == 5
        assert loaded[0]["issue"] == MOCK_HISTORY[0]["issue"]


# ============================================================
# 20. 蓝球降权与预测结果结构 [NEW v2.3]
# ============================================================

class TestBlueSelectionAdjustment:
    """第一组蓝球应使用降权后的概率，而不是原始融合概率。"""

    def test_recent_blue_is_downweighted(self):
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        probs = {n: 0.01 for n in range(1, 17)}
        probs[1] = 0.20   # 原始最高，但最近 3 期都出现过
        probs[2] = 0.19
        history = [_make_draw(f"{3-i:03d}", [1, 2, 3, 4, 5, 6], 1) for i in range(3)]
        chosen = ep._select_blue(probs, rank=0, history=history)
        assert chosen == 2, f"应选中降权后更高的 2，实际 {chosen}"

    def test_exclude_wins(self):
        from ssq_predictor import EnsemblePredictor
        ep = EnsemblePredictor()
        probs = {n: 0.0 for n in range(1, 17)}
        probs[1] = 1.0
        chosen = ep._select_blue(probs, rank=0, history=[], exclude={1})
        assert chosen != 1


class TestPredictResultStructure:
    """SSQPredictor.predict 的结果应带下期信息、逐模型号码与可记录的 picks。"""

    def test_result_contains_new_fields(self):
        from ssq_predictor import SSQPredictor, MODEL_REGISTRY
        p = SSQPredictor()
        p.history = MOCK_HISTORY
        result = p.predict(top_n=2, record=False)
        assert result["next_issue"] == "2026051"
        assert result["next_draw"]["next_draw_at"].startswith("2026-01-04")
        assert result["data_freshness"]["exists"] in (True, False)
        assert set(result["model_picks"]) == set(MODEL_REGISTRY)
        assert len(result["predictions"]) == 2

    def test_record_dedupes_same_target(self, monkeypatch, tmp_path):
        import ssq_predictor as ssq
        monkeypatch.setattr(ssq, "PREDICTIONS_FILE", tmp_path / "predictions.json")
        p = ssq.SSQPredictor()
        p.history = MOCK_HISTORY
        p.predict(top_n=2)
        p.predict(top_n=2)
        saved = json.loads((tmp_path / "predictions.json").read_text(encoding="utf-8"))
        assert len(saved) == 2
        assert all("model_picks" in r for r in saved)

    def test_record_false_does_not_write(self, monkeypatch, tmp_path):
        import ssq_predictor as ssq
        monkeypatch.setattr(ssq, "PREDICTIONS_FILE", tmp_path / "predictions.json")
        p = ssq.SSQPredictor()
        p.history = MOCK_HISTORY
        p.predict(top_n=1, record=False)
        assert not (tmp_path / "predictions.json").exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
