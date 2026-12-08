# -*- coding: utf-8 -*-
"""生成 LLM Studio 应用图标：渐变圆角底 + 对话气泡 + 神经网络节点。
输出 assets/llm-studio.ico(多尺寸) 与 assets/llm-studio.png。"""
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
S = 1024

# 品牌渐变色（紫 -> 青）
C_PURPLE = np.array([110, 92, 236])
C_CYAN = np.array([36, 192, 205])


def build() -> Image.Image:
    # 1) 对角渐变底
    yy, xx = np.mgrid[0:S, 0:S]
    t = np.clip((xx * 0.55 + yy * 0.45) / S, 0, 1)[..., None]
    grad = C_PURPLE[None, None, :] * (1 - t) + C_CYAN[None, None, :] * t
    grad = np.clip(grad, 0, 255).astype(np.uint8)
    bg = Image.fromarray(grad, "RGB").convert("RGBA")

    # 圆角方形蒙版
    mask = Image.new("L", (S, S), 0)
    md = ImageDraw.Draw(mask)
    pad, radius = 92, 226
    md.rounded_rectangle([pad, pad, S - pad, S - pad], radius=radius, fill=255)

    # 顶部柔光，增加质感
    hl = np.zeros((S, S), dtype=np.float32)
    for y in range(S):
        hl[y, :] = max(0.0, 1 - (y - pad) / (S * 0.5)) * 0.16
    hl_img = Image.fromarray((np.clip(hl, 0, 1) * 255).astype(np.uint8), "L")
    bg.paste((255, 255, 255, 255), (0, 0), Image.composite(hl_img, Image.new("L", (S, S), 0), mask))

    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    img.paste(bg, (0, 0), mask)

    # 2) 对话气泡（白色）+ 柔和阴影
    bub = [266, 292, 790, 652]
    sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.rounded_rectangle(bub, radius=116, fill=(18, 16, 44, 110))
    sh = sh.filter(ImageFilter.GaussianBlur(30))
    img = Image.alpha_composite(img, sh)

    d = ImageDraw.Draw(img)
    # 尾巴：从气泡左下延伸，先画三角再画圆角矩形，连接自然
    d.polygon([(352, 636), (292, 758), (486, 648)], fill=(255, 255, 255, 255))
    d.rounded_rectangle(bub, radius=116, fill=(255, 255, 255, 255))

    # 3) 气泡内神经网络：中心大节点 + 四个外围节点 + 连线
    nodes = [
        (526, 472, 54),   # 中心
        (396, 400, 30),   # 左上
        (656, 400, 30),   # 右上
        (396, 556, 30),   # 左下
        (656, 556, 30),   # 右下
    ]
    cx, cy, _ = nodes[0]
    link = (108, 92, 236, 235)
    for nx, ny, _nr in nodes[1:]:
        d.line([(cx, cy), (nx, ny)], fill=link, width=15)
    # 外围节点浅色，中心节点渐变紫
    for nx, ny, nr in nodes[1:]:
        d.ellipse([nx - nr, ny - nr, nx + nr, ny + nr], fill=(150, 138, 246, 255))
    d.ellipse([cx - 54, cy - 54, cx + 54, cy + 54], fill=(96, 78, 224, 255))
    # 中心高光点
    d.ellipse([cx - 18, cy - 26, cx + 16, cy + 8], fill=(198, 190, 255, 255))

    # 4) 右下角小圆点：暗示「本地 / 离线」
    d.ellipse([748, 706, 820, 778], fill=(255, 255, 255, 255))
    d.ellipse([766, 724, 802, 760], fill=(36, 192, 205, 255))

    return img


def main():
    ASSETS.mkdir(exist_ok=True)
    img = build()
    # PNG 512
    img.resize((512, 512), Image.LANCZOS).save(ASSETS / "llm-studio.png")
    # ICO 多尺寸
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    img.save(ASSETS / "llm-studio.ico", sizes=sizes)
    # 预览
    img.resize((256, 256), Image.LANCZOS).convert("RGB").save(
        Path(tempfile.gettempdir()) / "llm-studio-new-preview.png"
    )
    print("saved:", ASSETS / "llm-studio.ico", ASSETS / "llm-studio.png")


if __name__ == "__main__":
    main()
