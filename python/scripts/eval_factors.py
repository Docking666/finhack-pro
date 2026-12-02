"""评估仓库内因子的有效性（IC / ICIR / 分层单调性）。

用法：
    # 评估默认因子集（前 300 只，足够得到统计结论）
    python scripts/eval_factors.py --limit 300 --as-of 2024-12-31

    # 只看某几个因子，输出 JSON 供其他系统消费
    python scripts/eval_factors.py --factors ret_20,vol_ratio_5_20 --json

为什么需要这个脚本：选股因子的权重目前是经验值（0.4/0.3/0.2/0.1），
在跑任何回测之前，应当先回答"这些因子到底有没有区分度"。
否则策略表现差时无法区分是因子无效、还是执行/成本问题。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finhack_pro.config import get_config, require_data_root  # noqa: E402
from finhack_pro.data.warehouse import MarketWarehouse  # noqa: E402
from finhack_pro.screening import (  # noqa: E402
    FactorEvalConfig,
    FactorEvaluator,
    build_default_factor_registry,
)
from finhack_pro.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)


def _load_panel(
    warehouse: MarketWarehouse,
    symbols: List[str],
    start: str,
    as_of: str,
) -> Dict[str, object]:
    """读取面板。优先 qfq（因子是价格比率，送转会造假跌幅），缺因子则降级 raw。"""
    panel: Dict[str, object] = {}
    fallback = 0
    for sym in symbols:
        try:
            df = warehouse.get(sym, start=start, end=as_of, freq="daily", adjust="qfq")
        except (TypeError, ValueError):
            df = warehouse.get(sym, start=start, end=as_of, freq="daily")
            fallback += 1
        if df is not None and len(df) > 0:
            panel[sym] = df
    if fallback:
        logger.warning(f"{fallback} 只标的缺少 adj_factor，已退回原始价（结果可能被送转污染）")
    return panel


def main() -> int:
    parser = argparse.ArgumentParser(description="因子有效性检验（IC/ICIR/分层）")
    parser.add_argument("--symbols", default="", help="逗号分隔；默认取仓库前 N 只")
    parser.add_argument("--limit", type=int, default=300, help="默认取样标的数")
    parser.add_argument("--start", default="2020-01-01", help="数据起点")
    parser.add_argument("--as-of", default="", help="决策日（默认取仓库最新日期）")
    parser.add_argument("--horizon", type=int, default=5, help="预测窗口（交易日）")
    parser.add_argument("--step", type=int, default=5, help="采样/调仓间隔（交易日）")
    parser.add_argument("--min-symbols", type=int, default=30)
    parser.add_argument("--factors", default="", help="逗号分隔的因子名；默认全部")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()

    require_data_root()
    warehouse = MarketWarehouse(get_config().data.warehouse_dir)

    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    else:
        symbols = warehouse.symbols()[: max(1, args.limit)]
    if not symbols:
        logger.error("仓库为空：请先导入行情数据（见 scripts/import_free_stockdb.py）")
        return 1

    as_of = args.as_of
    if not as_of:
        # 用仓库覆盖的最新日期，避免把 as_of 硬编码成某个过去的时间点
        latest = max((info["end"] for info in warehouse.coverage().values()), default="")
        as_of = latest
    if not as_of:
        logger.error("无法确定决策日：仓库覆盖信息为空")
        return 1

    panel = _load_panel(warehouse, symbols, args.start, as_of)
    logger.info(f"面板: {len(panel)} 只 / as_of={as_of} / start={args.start}")

    names = [s.strip() for s in args.factors.split(",") if s.strip()] or None
    evaluator = FactorEvaluator(
        build_default_factor_registry(),
        FactorEvalConfig(
            horizon=args.horizon,
            step=args.step,
            min_symbols=args.min_symbols,
        ),
    )
    results = evaluator.evaluate_all(panel, names)

    if args.json:
        print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
        return 0

    header = f"{'因子':<20} {'IC':>7} {'ICIR':>7} {'t':>7} {'正IC':>6} {'期数':>5} {'单调':>6}  判定"
    print(header)
    print("-" * len(header))
    for r in results:
        flag = "通过" if r.passed else "未过"
        print(
            f"{r.factor:<20} {r.ic_mean:>7.3f} {r.icir:>7.2f} {r.t_stat:>7.1f} "
            f"{r.positive_ratio:>6.0%} {r.periods:>5} {r.monotonicity:>6.2f}  {flag}"
        )
        if not r.passed and r.reason:
            print(f"{'':<20} └─ {r.reason}")

    passed = sum(1 for r in results if r.passed)
    print(f"\n通过 {passed}/{len(results)}。未通过的因子不应进入综合打分权重。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
