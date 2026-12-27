"""AI 원본(400x223)의 빛과 색을 바탕으로 입자를 1920x1080에 다시 그린다."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops

W, H, SS = 1920, 1080, 2
CX, CY, K = 1430, 570, 3.9          # 폭발 중심, 확대 배율
src = Image.open("images/main-ai-original.jpg").convert("RGB")
a = np.asarray(src, float)
sy, sx = np.mgrid[:a.shape[0], :a.shape[1]]
w = np.clip(a.sum(2) - 600, 0, None)
ox, oy = (sx * w).sum() / w.sum(), (sy * w).sum() / w.sum()

# 1. 바탕: 흐린 AI 이미지의 빛 + 남색 우주
INK = np.array([4, 17, 31.])
big = src.filter(ImageFilter.GaussianBlur(3)).resize((round(400 * K), round(223 * K)), Image.BICUBIC).filter(ImageFilter.GaussianBlur(14))
layer = Image.new("RGB", (W, H))
layer.paste(big, (round(CX - ox * K), round(CY - oy * K)))
Y, X = np.mgrid[:H, :W]
r = np.hypot(X - CX, Y - CY)
fade = np.clip(1 - r / 500, 0, 1)[..., None] ** .8
base = INK + np.clip(np.asarray(layer, float) - INK, 0, None) * fade * .9
base += np.array([255, 238, 205.]) * (np.exp(-(r / 20) ** 2) + .25 * np.exp(-(r / 60) ** 2))[..., None]

# 2. 입자: 같은 위치의 AI 이미지 색을 밝게 해서 사용
rng = np.random.default_rng(7)
def color(x, y, gain):
    u = int(np.clip((x - CX) / K + ox, 1, 398)); v = int(np.clip((y - CY) / K + oy, 1, 221))
    p = a[v-1:v+2, u-1:u+2].reshape(-1, 3); c = p[p.sum(1).argmax()] + 12
    c = np.clip(c.mean() + (c - c.mean()) * 1.7, 1, None)   # 채도 보정
    return tuple(int(t) for t in np.clip(c / c.max() * 255 * gain, 0, 255))
sharp = Image.new("RGB", (W * SS, H * SS)); d = ImageDraw.Draw(sharp)
reach = np.interp(np.linspace(0, 2 * np.pi, 720), np.linspace(0, 2 * np.pi, 91), np.r_[(q := rng.uniform(.6, 1.25, 90)), q[0]])
def dot(x, y, s, c): d.ellipse([(x - s) * SS, (y - s) * SS, (x + s) * SS, (y + s) * SS], fill=c)
for _ in range(10000):
    t = rng.uniform(0, 2 * np.pi); m = reach[int(t / 2 / np.pi * 719)]
    p = rng.gamma(2.1, 58) * m
    if p > 340 * m: continue
    x, y = CX + p * np.cos(t), CY + p * np.sin(t)
    c = color(x, y, rng.uniform(.25, 1) * np.clip(1.15 - p / 420, .2, 1))
    if rng.random() < .3:
        n = rng.uniform(8, 20 + p * .22)
        d.line([x * SS, y * SS, (x + n * np.cos(t)) * SS, (y + n * np.sin(t)) * SS], fill=c, width=int(rng.integers(1, 4)))
        dot(x + n * np.cos(t), y + n * np.sin(t), rng.uniform(.6, 1.5), c)
    else:
        dot(x, y, rng.uniform(.4, 1.5), c)
for _ in range(260):
    g = int(rng.uniform(50, 170)); dot(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(.4, 1), (g, g, min(255, g + 20)))
sharp = sharp.resize((W, H), Image.LANCZOS)
glow = sharp.filter(ImageFilter.GaussianBlur(5))
noise = rng.normal(0, 1.2, (H, W, 1))   # 어두운 부분의 색 띠 방지
out = Image.fromarray(np.clip(base + noise, 0, 255).astype("uint8"))
out = ImageChops.screen(ImageChops.screen(out, glow), sharp)
out.save("images/main-bg.jpg", quality=95)
