"""生成占位图标（无外部字体依赖，可复现）。

背景：仓库里 `assets/` 只有一份 README 说明，图标文件根本不存在。
`electron-builder` 找不到图标会静默用 Electron 默认图标，`getIconPath()` 也会
返回一个不存在的路径（托盘图标退化为空图）。这里生成一组最小可用的占位图标，
让打包链路先跑通；正式品牌图标直接覆盖同名文件即可。

用法：
    python assets/make_icons.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

BRAND = (79, 70, 229, 255)      # #4F46E5
BRAND_DARK = (49, 42, 160, 255)
WHITE = (255, 255, 255, 255)
OUT_DIR = Path(__file__).resolve().parent


def _rounded_rect(draw: ImageDraw.ImageDraw, box, radius: int, fill) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill)


def make_icon(size: int = 512) -> Image.Image:
    """圆角底 + 三根递增柱 + 一条上升折线。"""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    pad = int(size * 0.06)
    _rounded_rect(d, (pad, pad, size - pad, size - pad), int(size * 0.22), BRAND)

    # 三根递增柱（K 线意象）
    base_y = int(size * 0.76)
    bar_w = int(size * 0.12)
    gap = int(size * 0.07)
    heights = [0.16, 0.26, 0.38]
    total_w = len(heights) * bar_w + (len(heights) - 1) * gap
    x = (size - total_w) // 2
    for h in heights:
        top = base_y - int(size * h)
        _rounded_rect(d, (x, top, x + bar_w, base_y), max(2, bar_w // 4), WHITE)
        x += bar_w + gap

    # 上升折线
    pts = [
        (int(size * 0.20), int(size * 0.60)),
        (int(size * 0.40), int(size * 0.44)),
        (int(size * 0.58), int(size * 0.50)),
        (int(size * 0.80), int(size * 0.26)),
    ]
    d.line(pts, fill=BRAND_DARK, width=max(3, size // 48), joint="curve")
    return img


def make_tray(size: int = 32) -> Image.Image:
    """托盘图标：小尺寸下只用柱形，避免线条糊成一坨。"""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    base_y = int(size * 0.86)
    bar_w = max(2, int(size * 0.18))
    gap = max(1, int(size * 0.10))
    heights = [0.30, 0.50, 0.70]
    total_w = len(heights) * bar_w + (len(heights) - 1) * gap
    x = (size - total_w) // 2
    for h in heights:
        top = base_y - int(size * h)
        _rounded_rect(d, (x, top, x + bar_w, base_y), max(1, bar_w // 4), BRAND)
        x += bar_w + gap
    return img


def main() -> None:
    icon = make_icon(512)
    icon.save(OUT_DIR / "icon.png")
    icon.resize((256, 256), Image.LANCZOS).save(
        OUT_DIR / "icon.ico",
        format="ICO",
        sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)],
    )
    make_tray(32).save(OUT_DIR / "tray.png")
    for name in ("icon.png", "icon.ico", "tray.png"):
        p = OUT_DIR / name
        print(f"生成 {name}: {p.stat().st_size} bytes")


if __name__ == "__main__":
    main()
