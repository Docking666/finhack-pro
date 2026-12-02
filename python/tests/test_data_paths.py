"""数据落盘路径回归测试

不变量：
  1. 配置 data_root 后，仓库 / 缓存 / DuckDB 全部从它派生，且为绝对路径
  2. 未配置 data_root 时 require_data_root() 报错，不静默回退 cwd 相对路径
  3. 本机生效配置不得指向系统盘（数据不放 C 盘）
"""

from __future__ import annotations

from pathlib import Path

import pytest

from finhack_pro.config import (
    FinhackProConfig,
    get_config,
    require_data_root,
    reset_config,
    set_global_config,
)


def test_paths_derived_from_data_root(tmp_path):
    root = tmp_path / "quant-data"
    cfg = FinhackProConfig(_env_file=None, data={"data_root": str(root)})

    assert Path(cfg.data.warehouse_dir) == root.resolve() / "warehouse"
    assert Path(cfg.data.cache_dir) == root.resolve() / "cache"
    assert Path(cfg.data.duckdb_path) == root.resolve() / "market.duckdb"
    assert all(
        Path(p).is_absolute()
        for p in (cfg.data.warehouse_dir, cfg.data.cache_dir, cfg.data.duckdb_path)
    )


def test_explicit_duckdb_path_wins(tmp_path):
    root = tmp_path / "quant-data"
    custom = tmp_path / "custom" / "bars.duckdb"
    cfg = FinhackProConfig(
        _env_file=None,
        data={"data_root": str(root), "duckdb_path": str(custom)},
    )
    assert Path(cfg.data.duckdb_path) == custom.resolve()


def test_relative_duckdb_path_is_resolved_under_root(tmp_path):
    root = tmp_path / "quant-data"
    cfg = FinhackProConfig(
        _env_file=None,
        data={"data_root": str(root), "duckdb_path": "my.duckdb"},
    )
    assert Path(cfg.data.duckdb_path) == root.resolve() / "my.duckdb"


def test_require_data_root_fails_loud_when_unset():
    cfg = FinhackProConfig(_env_file=None, data={"data_root": ""})
    set_global_config(cfg)
    try:
        with pytest.raises(RuntimeError, match="未配置数据根目录"):
            require_data_root()
    finally:
        reset_config()


def test_effective_config_never_targets_system_drive():
    """本机 .env 生效时，所有数据路径必须是非系统盘的绝对路径。"""
    cfg = get_config()
    if not cfg.data.data_root:
        pytest.skip("本机未配置 FINHACK_DATA__DATA_ROOT")
    for value in (cfg.data.warehouse_dir, cfg.data.cache_dir, cfg.data.duckdb_path):
        path = Path(value)
        assert path.is_absolute()
        assert not str(path).lower().startswith("c:"), f"数据路径落在系统盘: {path}"
