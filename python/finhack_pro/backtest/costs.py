"""A 股交易成本模型 —— 单一实现，全引擎共用。

为什么必须收敛成一处：此前 `runner` / `vectorized_engine` / `async_engine` /
`accelerated` / `portfolio` 各自内联了一份成本计算，四份实现互相不一致：

- 只有 `runner` 算了「佣金最低 5 元」，其余三处是 `max(..., 0)`；
- 全部都没有过户费；
- 印花税一律按 0.1% —— 而 2023-08-28 起已减半为 0.05%，回测跨该日时两头都错。

成本算错的方向不一定"虚高"，但一定"不可比"：同一个策略换一个引擎跑，收益率
能差出几个点，而这几个点会被误读成策略差异。所以成本必须先统一，再谈调参。

费率来源：
- 佣金：万三（券商默认），单笔最低 5 元 —— 小资金高频时最低佣金是主要成本
- 印花税：卖出单边，2023-08-28 起 0.05%，此前 0.1%（按成交日查表）
- 过户费：双向 0.001%（2022-04-29 起沪深统一，含在成交金额里）
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional, Tuple, Union

#: 印花税历史分段：(生效日, 卖出单边税率)，按日期倒序查第一个 <= 当日的档
STAMP_TAX_SCHEDULE: Tuple[Tuple[str, float], ...] = (
    ("2023-08-28", 0.0005),
    ("1900-01-01", 0.0010),
)


def _to_date(value: Union[None, str, date, datetime]) -> Optional[date]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except ValueError:
        return None


@dataclass(frozen=True)
class CostBreakdown:
    """单笔成交的费用明细（元）"""

    commission: float = 0.0
    stamp_tax: float = 0.0
    transfer_fee: float = 0.0

    @property
    def total(self) -> float:
        """该笔成交的总费用。买入卖出都按"从现金里扣"处理。"""
        return self.commission + self.stamp_tax + self.transfer_fee


@dataclass(frozen=True)
class CostModel:
    """交易成本参数与计算。

    Args:
        commission_rate: 佣金费率（默认万三）
        min_commission: 单笔佣金下限（默认 5 元，A 股通行）
        stamp_tax_rate: 印花税率（仅在未启用历史分段时使用）
        transfer_fee_rate: 过户费率（双向）
        use_historical_stamp_tax: True 时按成交日查 :data:`STAMP_TAX_SCHEDULE`
        slippage: 滑点比例（成本模型不施加滑点，仅供引擎读取，避免两处各存一份）
    """

    commission_rate: float = 0.0003
    min_commission: float = 5.0
    stamp_tax_rate: float = 0.0005
    transfer_fee_rate: float = 0.00001
    use_historical_stamp_tax: bool = True
    slippage: float = 0.001

    # ------------------------------------------------------------------
    # 费率
    # ------------------------------------------------------------------
    def stamp_rate_on(self, on_date: Union[None, str, date, datetime] = None) -> float:
        """按成交日取印花税率。日期缺失/无法解析时用当前档（0.05%）。"""
        if not self.use_historical_stamp_tax:
            return self.stamp_tax_rate
        day = _to_date(on_date)
        if day is None:
            return self.stamp_tax_rate
        for start, rate in STAMP_TAX_SCHEDULE:
            if day >= date.fromisoformat(start):
                return rate
        return self.stamp_tax_rate

    def commission_on(self, notional: float) -> float:
        """佣金：按成交金额计提，不足下限按下限（卖出也适用）。"""
        if notional <= 0:
            return 0.0
        return max(notional * self.commission_rate, self.min_commission)

    # ------------------------------------------------------------------
    # 买入 / 卖出
    # ------------------------------------------------------------------
    def buy(self, notional: float) -> CostBreakdown:
        """买入费用：佣金 + 过户费（无印花税）。"""
        if notional <= 0:
            return CostBreakdown()
        return CostBreakdown(
            commission=self.commission_on(notional),
            stamp_tax=0.0,
            transfer_fee=notional * self.transfer_fee_rate,
        )

    def sell(self, notional: float, on_date: Union[None, str, date, datetime] = None) -> CostBreakdown:
        """卖出费用：佣金 + 印花税（单边） + 过户费。"""
        if notional <= 0:
            return CostBreakdown()
        return CostBreakdown(
            commission=self.commission_on(notional),
            stamp_tax=notional * self.stamp_rate_on(on_date),
            transfer_fee=notional * self.transfer_fee_rate,
        )

    # ------------------------------------------------------------------
    # 便捷构造
    # ------------------------------------------------------------------
    @classmethod
    def from_rates(
        cls,
        commission_rate: float = 0.0003,
        stamp_tax_rate: Optional[float] = None,
        slippage: float = 0.001,
        min_commission: float = 5.0,
    ) -> "CostModel":
        """由"旧式三参数"构造。

        `stamp_tax_rate` 显式传入时关闭历史分段（调用方明确知道自己在做什么，
        例如复现历史报告）；不传则用按日查表的正确口径。
        """
        if stamp_tax_rate is None:
            return cls(commission_rate=commission_rate, slippage=slippage,
                       min_commission=min_commission)
        return cls(
            commission_rate=commission_rate,
            stamp_tax_rate=stamp_tax_rate,
            use_historical_stamp_tax=False,
            slippage=slippage,
            min_commission=min_commission,
        )


__all__ = ["CostModel", "CostBreakdown", "STAMP_TAX_SCHEDULE"]
