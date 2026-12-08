"""설계용 검증셋을 train 에서만 만든다 (dev 는 쓰지 않음).

- train 의 10% (클래스별 33장, 고정 시드)를 떼어 val_near 로 쓴다.
- 같은 이미지에 명세의 far 설명(회전 최대 ±36°, 크기·위치 변화 더 큼, 노이즈 더 강함)을
  흉내 낸 변형을 걸어 val_far_syn 을 만든다. 결과는 원본과 같은 형식(64x64, 1=흰 배경)이다.
- 한계: 떼어 낸 이미지도 학습 폰트와 같은 폰트라서, 처음 보는 필체에 대한 성능은 재지 못한다.
실행: py scripts/make_val.py  ->  tmp/val_split.npz
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import median3, bilinear, moments

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def far_like(X, rng):
    """X [N,4096] -> far 처럼 바꾼 [N,4096]. 원본 회전(near 최대 ±22°)에 ±14°를 더해 최대 ±36° 정도."""
    # 노이즈를 지운 깨끗한 글자에서 시작해, 무게중심 기준으로 돌리고·키우고·옮긴 뒤 노이즈를 다시 뿌린다.
    # 증강(aug.py)과 비슷하지만 범위를 명세의 far 설명에 맞췄다 (명세 표 외의 정보는 쓰지 않음).
    ink = median3(1.0 - X.reshape(-1, 64, 64).astype(np.float32))
    N = len(ink)
    cy, cx, rg = moments(ink)
    th = np.deg2rad(rng.uniform(-14, 14, N))          # 추가 회전 ±14° (원래 최대 ±22° 와 합쳐 ±36° 정도)
    sc = np.exp(rng.uniform(-0.3, 0.3, N))            # 크기 e^±0.3 배 (near 보다 크게 축소·확대)
    c = 31.5
    # 크기를 바꾼 뒤에도 글자가 프레임 안에 남도록 이동 범위를 제한
    half = np.minimum(2.3 * rg * sc, 30.0)
    ty = rng.uniform(-1, 1, N) * np.maximum(0, 31 - half); tx = rng.uniform(-1, 1, N) * np.maximum(0, 31 - half)
    g = np.arange(64, dtype=np.float32) - c
    v = g[None, :, None] - ty[:, None, None]; u = g[None, None, :] - tx[:, None, None]
    cos, sin = np.cos(th)[:, None, None], np.sin(th)[:, None, None]; s = sc[:, None, None]
    sy = cy[:, None, None] + (sin * u + cos * v) / s
    sx = cx[:, None, None] + (cos * u - sin * v) / s
    out = bilinear(ink, sy.astype(np.float32), sx.astype(np.float32))
    # 솔트앤페퍼 12~20% (train 은 보통 1~3%, 최대 약 25%. 명세상 far 는 노이즈가 강함)
    dens = rng.uniform(0.12, 0.2, N)[:, None, None]
    r = rng.random(out.shape)
    out = np.where(r < dens / 2, 1.0, np.where(r < dens, 0.0, out))
    return (1.0 - out).reshape(N, -1).astype(np.float32)


def main():
    d = np.load(os.path.join(ROOT, "data", "train.npz")); X, y = d["X"], d["y"]
    rng = np.random.default_rng(12345)     # 고정 시드 → 언제 실행해도 같은 990장
    # 클래스마다 33장씩 뽑아 클래스 비율을 train 과 같게 유지 (30 × 33 = 990)
    val = np.concatenate([rng.choice(np.flatnonzero(y == c), 33, replace=False) for c in range(30)])
    val.sort()
    tr = np.setdiff1d(np.arange(len(y)), val)   # 나머지 8,910장이 설계 실험의 학습용
    Xfar = far_like(X[val], rng)
    np.savez_compressed(os.path.join(ROOT, "tmp", "val_split.npz"), tr=tr, val=val, Xfar=Xfar)
    print("train", len(tr), "val", len(val))


if __name__ == "__main__":
    main()
