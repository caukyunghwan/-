"""과적합 점검용 검증셋 val_indep — 학습 증강(aug.py)과 '다른 방식'으로 만든 변형 (train 만, dev 안 씀).

왜 필요한가
  val_hard(#7)는 학습 증강과 같은 코드(aug.augment)로 만들어, 모델이 "우리 증강 방식 자체"에
  맞춰졌는지(과적합) 보지 못한다. 그래서 같은 공지 변경점을 일부러 다른 수식·모양으로 만든다.

변형 종류 (각각 따로 990장, 마지막 all 은 섞어서)
  - warp    : 원근(호모그래피) 변환 + 사인파 모양으로 휘기. 학습 증강은 아핀 + 5x5 격자 탄성.
  - noise   : 2x2 덩어리 솔트앤페퍼(밀도 5~12%) + 가우시안 노이즈(표준편차 0.1~0.25).
              학습 증강은 픽셀 하나 단위 솔트앤페퍼만.
  - curves  : 2차 베지어 곡선 1~2개 + 점(원) 1~3개. 학습 증강은 곧은 짧은 선분만.
  - lines   : 가로·세로·임의 방향의 긴 직선 1~2개 (대각선에 한정하지 않음, 두께 1~4px).
  - occlude : 글자를 옮기지 않고 한쪽 가장자리 띠를 흰색으로 지움 (글자 폭의 10~35%).
              학습 증강의 잘림은 글자를 가장자리로 밀어 프레임 밖으로 내보냄.
  - thick   : 가우시안 흐림 후 다른 문턱값으로 다시 이진화 → 획 굵기 변화. 학습 증강은 3x3 최대/최소 필터.
  - all     : 위 변형을 확률적으로 섞음.
출발 이미지: tmp/val_split.npz 의 val 990장 (설계 실험의 학습에서 빠진 것), 시드 31337.
한계: 이것도 공지 문장으로 짐작한 변형이라 실제 test 와는 다를 수 있다.
실행: py scripts/make_indep.py  ->  tmp/val_indep.npz (키: 변형 이름, 값 X [990,4096], 1=흰 배경)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import median3, bilinear, moments

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
H = 64
YY, XX = np.mgrid[0:H, 0:H].astype(np.float32)


def warp(ink, rng):
    """원근 변환(작은 호모그래피) + 회전 ±20° + 사인파 휘기. 역방향 좌표로 샘플링."""
    N = len(ink)
    c = (H - 1) / 2
    th = np.deg2rad(rng.uniform(-20, 20, N))
    px = rng.uniform(-0.006, 0.006, N); py = rng.uniform(-0.006, 0.006, N)   # 원근 계수
    u = XX[None] - c; v = YY[None] - c
    w = 1 + px[:, None, None] * u + py[:, None, None] * v
    uu = u / w; vv = v / w
    cos, sin = np.cos(th)[:, None, None], np.sin(th)[:, None, None]
    su = cos * uu + sin * vv; sv = -sin * uu + cos * vv
    amp = rng.uniform(0, 2.5, N)[:, None, None]; lam = rng.uniform(16, 40, N)[:, None, None]
    ph = rng.uniform(0, 2 * np.pi, N)[:, None, None]
    horiz = (rng.random(N) < 0.5)[:, None, None]
    su = su + np.where(horiz, amp * np.sin(2 * np.pi * sv / lam + ph), 0)
    sv = sv + np.where(~horiz, amp * np.sin(2 * np.pi * su / lam + ph), 0)
    return bilinear(ink, (sv + c).astype(np.float32), (su + c).astype(np.float32))


def noise(ink, rng):
    N = len(ink)
    dens = rng.uniform(0.05, 0.12, N)[:, None, None]
    r = rng.random((N, H // 2, H // 2))
    blk = lambda a: np.repeat(np.repeat(a, 2, 1), 2, 2)
    salt = blk(r < dens / 2); pep = blk((r >= dens / 2) & (r < dens))
    out = np.where(pep, 1.0, np.where(salt, 0.0, ink))
    out = out + rng.normal(0, 1, out.shape) * rng.uniform(0.1, 0.25, N)[:, None, None]
    return np.clip(out, 0, 1).astype(np.float32)


def _dist_to_points(pts):
    """pts [N,P,2] → 각 픽셀에서 가장 가까운 점까지의 거리 [N,64,64]."""
    d = (YY[None, None] - pts[:, :, 0, None, None]) ** 2 + (XX[None, None] - pts[:, :, 1, None, None]) ** 2
    return np.sqrt(d.min(1))


def curves(ink, rng):
    N = len(ink)
    out = ink.copy()
    t = np.linspace(0, 1, 40, dtype=np.float32)[None, :, None]
    for _ in range(2):
        m = rng.random(N) < 0.7
        p0, p1, p2 = (rng.uniform(4, 60, (N, 1, 2)) for _ in range(3))
        p2 = p0 + (p2 - p0) * rng.uniform(0.2, 0.5, (N, 1, 1))          # 짧은 곡선
        p1 = (p0 + p2) / 2 + rng.normal(0, 6, (N, 1, 2))
        pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
        width = rng.uniform(1.5, 3.5, N)[:, None, None]
        stroke = np.clip(width / 2 + 0.5 - _dist_to_points(pts), 0, 1)
        out = np.where(m[:, None, None], np.maximum(out, stroke), out)
    for _ in range(3):  # 점
        m = rng.random(N) < 0.5
        ctr = rng.uniform(3, 61, (N, 1, 2)); r = rng.uniform(1, 2.5, N)[:, None, None]
        dot = np.clip(r + 0.5 - _dist_to_points(ctr), 0, 1)
        out = np.where(m[:, None, None], np.maximum(out, dot), out)
    return out.astype(np.float32)


def lines(ink, rng):
    N = len(ink)
    out = ink.copy()
    for k in range(2):
        m = rng.random(N) < (0.9 if k == 0 else 0.4)
        ang = rng.uniform(0, np.pi, N)                                   # 모든 방향 (가로·세로 포함)
        off = rng.uniform(-20, 20, N)                                    # 가운데에서 떨어진 거리
        nx, ny = np.cos(ang), np.sin(ang)
        dist = np.abs((XX[None] - 31.5) * nx[:, None, None] + (YY[None] - 31.5) * ny[:, None, None] - off[:, None, None])
        width = rng.uniform(1, 4, N)[:, None, None]
        stroke = np.clip(width / 2 + 0.5 - dist, 0, 1)
        out = np.where(m[:, None, None], np.maximum(out, stroke), out)
    return out.astype(np.float32)


def occlude(ink, rng):
    """글자 영역(잉크 0.5 이상)의 한쪽 끝에서 폭의 10~35% 를 흰색으로 지움."""
    N = len(ink)
    out = ink.copy()
    side = rng.integers(0, 4, N); frac = rng.uniform(0.10, 0.35, N)
    for i in range(N):
        ys, xs = np.nonzero(ink[i] > 0.5)
        if len(ys) == 0:
            continue
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        if side[i] == 0: out[i, :y0 + int(frac[i] * (y1 - y0 + 1)), :] = 0
        elif side[i] == 1: out[i, y1 - int(frac[i] * (y1 - y0 + 1)) + 1:, :] = 0
        elif side[i] == 2: out[i, :, :x0 + int(frac[i] * (x1 - x0 + 1))] = 0
        else: out[i, :, x1 - int(frac[i] * (x1 - x0 + 1)) + 1:] = 0
    return out


def _gauss_blur(a, sigma):
    r = 3
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2)); k /= k.sum()
    p = np.pad(a, ((0, 0), (r, r), (r, r)), mode="edge")
    tmp = sum(k[j] * p[:, :, j:j + H] for j in range(2 * r + 1))
    return sum(k[j] * tmp[:, j:j + H, :] for j in range(2 * r + 1))


def thick(ink, rng):
    N = len(ink)
    b = _gauss_blur(ink, 1.2)
    thr = rng.uniform(0.2, 0.65, N)[:, None, None]                       # 낮으면 굵게, 높으면 얇게
    return np.clip((b - thr) / 0.15 + 0.5, 0, 1).astype(np.float32)


KINDS = {"warp": warp, "noise": noise, "curves": curves, "lines": lines, "occlude": occlude, "thick": thick}


def make_all(ink, rng):
    out = ink
    for name, p in [("thick", 0.5), ("warp", 0.8), ("occlude", 0.3), ("curves", 0.5), ("lines", 0.4)]:
        m = rng.random(len(out)) < p
        if m.any():
            out = out.copy(); out[m] = KINDS[name](out[m], rng)
    return noise(out, rng)


def main():
    d = np.load(os.path.join(ROOT, "data", "train.npz"))
    sp = np.load(os.path.join(ROOT, "tmp", "val_split.npz"))
    ink = median3(1.0 - d["X"][sp["val"]].reshape(-1, H, H).astype(np.float32))
    rng = np.random.default_rng(31337)
    res = {}
    for name, f in KINDS.items():
        out = f(ink, rng)
        if name != "noise":                                              # 원본 정도의 약한 노이즈는 깔아 둠
            r = rng.random(out.shape); dens = 0.03
            out = np.where(r < dens / 2, 1.0, np.where(r < dens, 0.0, out))
        res[name] = (1.0 - out).reshape(len(out), -1).astype(np.float32)
    res["all"] = (1.0 - make_all(ink, rng)).reshape(len(ink), -1).astype(np.float32)
    np.savez_compressed(os.path.join(ROOT, "tmp", "val_indep.npz"), **res)
    print({k: v.shape for k, v in res.items()})


if __name__ == "__main__":
    main()
