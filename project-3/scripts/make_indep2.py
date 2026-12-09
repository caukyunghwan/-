"""과적합 점검용 두 번째 독립 검증셋 val_indep2 (train 만, dev 안 씀).

#12 부터 학습 증강에 val_indep(#11)과 비슷한 변형(모든 방향 직선, 곡선, 지우는 잘림, 원근, 덩어리 노이즈 등)을
넣으므로, val_indep 는 더 이상 "처음 보는 방식"이 아니다. 그래서 학습에도 val_indep 에도 없는 변형으로 하나 더 만든다.

변형 종류 (각각 990장, all 은 섞어서)
  - lens    : 렌즈 왜곡 (가운데가 볼록/오목, 반지름 제곱에 비례해 밀고 당김)
  - breaks  : 획 끊김 — 글자 위 무작위 위치에 작은 흰 원(반지름 1~2.5px) 4~10개
  - scratch : 긁힌 자국 — 무작위 걸음으로 그린 가는 구불구불한 선 1~2개 (두께 1~2px)
  - blob    : 얼룩 — 글자 주변 무작위 위치의 검은 타원 1개 (반지름 2~5px)
  - frame   : 이미지 가장자리를 따라 그은 테두리 선 일부 (1~3변, 두께 1~3px)
  - all     : 위 변형을 확률적으로 섞고 솔트앤페퍼 5~20%
출발 이미지: tmp/val_split.npz 의 val 990장, 시드 4242.
한계: 공지와 직접 연결되지 않는 변형도 있다 (일반화 점검용). 실제 test 와는 다를 수 있다.
실행: py scripts/make_indep2.py  ->  tmp/val_indep2.npz
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import median3, bilinear

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
H = 64
YY, XX = np.mgrid[0:H, 0:H].astype(np.float32)


def lens(ink, rng):
    N = len(ink)
    k = rng.uniform(-0.25, 0.25, N)[:, None, None]                     # +: 볼록, -: 오목
    u = (XX[None] - 31.5) / 31.5; v = (YY[None] - 31.5) / 31.5
    r2 = u * u + v * v
    f = 1 + k * r2
    return bilinear(ink, (v * f * 31.5 + 31.5).astype(np.float32), (u * f * 31.5 + 31.5).astype(np.float32))


def breaks(ink, rng):
    N = len(ink)
    out = ink.copy()
    for i in range(N):
        ys, xs = np.nonzero(ink[i] > 0.5)
        if len(ys) == 0:
            continue
        for j in rng.choice(len(ys), rng.integers(4, 11)):
            r = rng.uniform(1, 2.5)
            out[i][(YY - ys[j]) ** 2 + (XX - xs[j]) ** 2 <= r * r] = 0
    return out


def scratch(ink, rng):
    N = len(ink)
    out = ink.copy()
    for i in range(N):
        for _ in range(rng.integers(1, 3)):
            p = rng.uniform(5, 59, 2); ang = rng.uniform(0, 2 * np.pi); w = rng.uniform(1, 2)
            for _ in range(rng.integers(20, 45)):
                ang += rng.normal(0, 0.35); p = p + 1.2 * np.array([np.sin(ang), np.cos(ang)])
                d2 = (YY - p[0]) ** 2 + (XX - p[1]) ** 2
                out[i] = np.maximum(out[i], np.clip(w / 2 + 0.5 - np.sqrt(d2), 0, 1))
    return out


def blob(ink, rng):
    N = len(ink)
    cy = rng.uniform(6, 58, N)[:, None, None]; cx = rng.uniform(6, 58, N)[:, None, None]
    ry = rng.uniform(2, 5, N)[:, None, None]; rx = rng.uniform(2, 5, N)[:, None, None]
    e = ((YY[None] - cy) / ry) ** 2 + ((XX[None] - cx) / rx) ** 2
    return np.maximum(ink, np.clip((1 - e) * 3, 0, 1)).astype(np.float32)


def frame(ink, rng):
    N = len(ink)
    out = ink.copy()
    for i in range(N):
        w = rng.integers(1, 4); off = rng.integers(0, 4)
        for side in rng.choice(4, rng.integers(1, 4), replace=False):
            a, b = sorted(rng.integers(0, 64, 2))
            if side == 0: out[i, off:off + w, a:b + 1] = 1
            elif side == 1: out[i, 63 - off - w + 1:63 - off + 1, a:b + 1] = 1
            elif side == 2: out[i, a:b + 1, off:off + w] = 1
            else: out[i, a:b + 1, 63 - off - w + 1:63 - off + 1] = 1
    return out


KINDS = {"lens": lens, "breaks": breaks, "scratch": scratch, "blob": blob, "frame": frame}


def sp_noise(out, rng, lo, hi):
    dens = rng.uniform(lo, hi, len(out))[:, None, None]
    r = rng.random(out.shape)
    return np.where(r < dens / 2, 1.0, np.where(r < dens, 0.0, out)).astype(np.float32)


def main():
    d = np.load(os.path.join(ROOT, "data", "train.npz"))
    sp = np.load(os.path.join(ROOT, "tmp", "val_split.npz"))
    ink = median3(1.0 - d["X"][sp["val"]].reshape(-1, H, H).astype(np.float32))
    rng = np.random.default_rng(4242)
    res = {}
    for name, f in KINDS.items():
        res[name] = (1.0 - sp_noise(f(ink, rng), rng, 0.0, 0.05)).reshape(len(ink), -1)
    out = ink
    for name, p in [("lens", 0.7), ("breaks", 0.5), ("scratch", 0.5), ("blob", 0.4), ("frame", 0.3)]:
        m = rng.random(len(out)) < p
        if m.any():
            out = out.copy(); out[m] = KINDS[name](out[m], rng)
    res["all"] = (1.0 - sp_noise(out, rng, 0.05, 0.2)).reshape(len(ink), -1)
    np.savez_compressed(os.path.join(ROOT, "tmp", "val_indep2.npz"), **{k: v.astype(np.float32) for k, v in res.items()})
    print({k: v.shape for k, v in res.items()})


if __name__ == "__main__":
    main()
