"""日期口径统一的测试。

必须钉住的核心事实：``pd.to_datetime(20240102)`` 会把整数当 epoch 纳秒，
得到 1970 年。行情源大量返回这种整数日期，一旦漏一处，基准对齐就会静默失配。
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from finhack_pro.utils.dates import coerce_datetime


class TestIntegerDates:
    def test_yyyymmdd_int(self):
        out = coerce_datetime(pd.Series([20240102, 20240103]))
        assert out.iloc[0] == pd.Timestamp("2024-01-02")
        assert out.iloc[1] == pd.Timestamp("2024-01-03")

    def test_yyyymmdd_float(self):
        out = coerce_datetime(pd.Series([20240102.0]))
        assert out.iloc[0] == pd.Timestamp("2024-01-02")

    def test_epoch_seconds(self):
        ts = int(pd.Timestamp("2024-01-02").timestamp())
        out = coerce_datetime(pd.Series([ts]))
        assert out.iloc[0].year == 2024

    def test_epoch_millis(self):
        ts = int(pd.Timestamp("2024-01-02").timestamp() * 1000)
        out = coerce_datetime(pd.Series([ts]))
        assert out.iloc[0].year == 2024


class TestOtherFormats:
    def test_iso_string(self):
        out = coerce_datetime(pd.Series(["2024-01-02", "2024-01-03"]))
        assert out.iloc[0] == pd.Timestamp("2024-01-02")

    def test_datetime_passthrough(self):
        src = pd.Series(pd.to_datetime(["2024-01-02"]))
        out = coerce_datetime(src)
        assert out.iloc[0] == pd.Timestamp("2024-01-02")
        assert pd.api.types.is_datetime64_any_dtype(out)

    def test_python_date(self):
        out = coerce_datetime(pd.Series([dt.date(2024, 1, 2)]))
        assert out.iloc[0] == pd.Timestamp("2024-01-02")

    def test_list_input(self):
        out = coerce_datetime([20240102])
        assert out.iloc[0] == pd.Timestamp("2024-01-02")


class TestEdgeCases:
    def test_empty(self):
        out = coerce_datetime(pd.Series([], dtype="object"))
        assert out.empty
        assert pd.api.types.is_datetime64_any_dtype(out)

    def test_garbage_becomes_nat_not_1970(self):
        out = coerce_datetime(pd.Series(["2024-01-02", "not-a-date"]))
        assert out.iloc[0] == pd.Timestamp("2024-01-02")
        assert pd.isna(out.iloc[1])

    def test_mixed_numeric_and_text(self):
        """混合类型不硬转数字，回退到通用解析，不得整列变成 1970。"""
        out = coerce_datetime(pd.Series([20240102, "2024-01-03"]))
        assert out.iloc[0] == pd.Timestamp("2024-01-02")
        assert out.iloc[1] == pd.Timestamp("2024-01-03")

    def test_out_of_range_int_treated_as_epoch(self):
        """20240102000000 这类 14 位时间戳不该被当 YYYYMMDD。"""
        out = coerce_datetime(pd.Series([20240102000000]))
        assert out.iloc[0].year >= 2024


class TestRegression:
    def test_not_1970(self):
        """最直接的一条：整数日期解析后年份必须是 2024，不是 1970。"""
        out = coerce_datetime(pd.Series([20240102]))
        assert out.iloc[0].year == 2024
        assert out.iloc[0] != pd.Timestamp("1970-01-01")
