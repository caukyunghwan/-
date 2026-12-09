"""학습용 데이터 증강 (numpy만). 입력은 미디언으로 정리한 잉크맵 [N,64,64].

회전·크기·기울임(shear)·종횡비·이동 + 탄성 변형 + 획 두께 + 솔트앤페퍼 노이즈를
걸어 '64x64 원본처럼' 만든 뒤, 평가 때와 같은 preprocess 를 다시 통과시킨다.

왜 이렇게 하나
  - 증강은 "test 에서 나올 법한 변화" 를 학습 때 미리 보여 주는 것이다.
    far: 회전 최대 ±36°, 강한 노이즈 / test: 처음 보는 필체(폰트) → 회전·노이즈·필체 변형을 넣었다.
  - 정규화된 32×32 가 아니라 64×64 원본 단계에서 변형하고, 노이즈를 다시 뿌린 뒤 미디언·정규화를
    다시 거친다. 그래야 "예측 때 실제로 들어오는 입력" 과 같은 과정을 거친 이미지로 학습한다.
  - 매 에폭 새로 만들므로 모델은 같은 이미지를 두 번 보지 않는다 → 외우기(과적합)가 어렵다.

설정값(최종 모델): rot=30, scale=0.25, aspect=0.15, shear=0.2, shift=4, elastic=1.5,
                   p_dilate=0.25, p_erode=0.15, noise=0.30   (scripts/train.py 의 AUG)
"""
import numpy as np
from prep import bilinear, median3, normalize


def _maxf(a):
    """3x3 최대값 필터 = 잉크를 한 픽셀 두껍게 (팽창, dilation)."""
    p = np.pad(a, ((0, 0), (1, 1), (1, 1)))
    H, W = a.shape[1:]
    return np.max([p[:, i:i + H, j:j + W] for i in range(3) for j in range(3)], 0)


def _minf(a):
    """3x3 최소값 필터 = 잉크를 한 픽셀 얇게 (침식, erosion)."""
    p = np.pad(a, ((0, 0), (1, 1), (1, 1)))
    H, W = a.shape[1:]
    return np.min([p[:, i:i + H, j:j + W] for i in range(3) for j in range(3)], 0)


_YY, _XX = np.mgrid[0:64, 0:64].astype(np.float32)


def draw_segments(img, p0, p1, width):
    """img [N,64,64] 에 선분 p0→p1 (각 [N,2], (y,x) 좌표) 을 두께 width [N] 로 그린다 (잉크=1).

    각 픽셀에서 선분까지의 가장 가까운 거리를 구해, 두께의 절반보다 가까우면 잉크로 칠한다
    (경계 0.5픽셀은 부드럽게). 공지의 "작은 획"·"대각선" 흉내에 쓴다.
    """
    d = p1 - p0
    L2 = (d ** 2).sum(1) + 1e-6
    t = ((_YY[None] - p0[:, 0, None, None]) * d[:, 0, None, None]
         + (_XX[None] - p0[:, 1, None, None]) * d[:, 1, None, None]) / L2[:, None, None]
    t = np.clip(t, 0, 1)                                   # 선분 위에서 가장 가까운 점의 위치 (0~1)
    py = p0[:, 0, None, None] + t * d[:, 0, None, None]; px = p0[:, 1, None, None] + t * d[:, 1, None, None]
    dist = np.sqrt((_YY[None] - py) ** 2 + (_XX[None] - px) ** 2)
    stroke = np.clip(width[:, None, None] / 2 + 0.5 - dist, 0, 1)
    return np.maximum(img, stroke)


def add_strokes(out, rng, p, n=3):
    """공지 '기존 문자와 무관한 작은 획': 짧은 선분(길이 4~16px, 두께 1~3px)을 최대 n 개, 각각 확률 p 로."""
    N = len(out)
    for _ in range(n):
        m = rng.random(N) < p
        p0 = rng.uniform(2, 62, (N, 2)); ang = rng.uniform(0, 2 * np.pi, N); L = rng.uniform(4, 16, N)
        p1 = p0 + np.stack([np.sin(ang), np.cos(ang)], 1) * L[:, None]
        out = np.where(m[:, None, None], draw_segments(out, p0, p1, rng.uniform(1, 3, N)), out)
    return out


def add_diagonal(out, rng, p):
    """공지 '일부 데이터에 대각선': 이미지를 가로지르는 긴 선 1개 (확률 p, 두께 1~3px, 방향 무작위)."""
    N = len(out)
    m = rng.random(N) < p
    a = rng.uniform(-10, 24, N); b = rng.uniform(40, 74, N)
    flip = rng.random(N) < 0.5                             # ↘ 방향과 ↗ 방향 반반
    p0 = np.stack([a, np.where(flip, b, a)], 1); p1 = np.stack([b, np.where(flip, a, b)], 1)
    return np.where(m[:, None, None], draw_segments(out, p0, p1, rng.uniform(1, 3, N)), out)


def crop_shift(out, rng, p, lo, hi):
    """공지 '약간의 글자 잘림': 확률 p 로 글자를 가장자리 쪽으로 밀어, 글자 반경(약 2.2·rg)의
    lo~hi 비율만큼이 프레임 밖으로 나가게 한다."""
    from prep import moments
    N = len(out)
    m = rng.random(N) < p
    if not m.any():
        return out
    sel = out[m]
    cy, cx, rg = moments(sel)
    k = len(sel)
    ang = rng.uniform(0, 2 * np.pi, k)
    reach = 2.2 * rg
    target = 31.5 + (31.5 - reach * (1 - rng.uniform(lo, hi, k))) * np.stack([np.sin(ang), np.cos(ang)], 0)  # 새 중심
    dy = target[0] - cy; dx = target[1] - cx
    g = np.arange(64, dtype=np.float32)
    sy = np.broadcast_to(g[None, :, None] - dy[:, None, None], (k, 64, 64)).astype(np.float32)
    sx = np.broadcast_to(g[None, None, :] - dx[:, None, None], (k, 64, 64)).astype(np.float32)
    out = out.copy(); out[m] = bilinear(sel, sy, sx)
    return out


def augment(ink, rng, cfg):
    """ink [N,64,64] -> 무작위 변형한 [N,64,64]. 이미지마다 변형 값이 다르다."""
    N = len(ink)
    H = 64
    c = (H - 1) / 2                                                    # 이미지 가운데 (31.5)
    # 1) 이미지마다 변형 크기를 무작위로 뽑음
    th = np.deg2rad(rng.uniform(-cfg["rot"], cfg["rot"], N))          # 회전각
    sc = np.exp(rng.uniform(-cfg["scale"], cfg["scale"], N))          # 크기 (로그 균등 → 확대·축소 대칭)
    asp = np.exp(rng.uniform(-cfg["aspect"], cfg["aspect"], N))       # 종횡비 (가로로 넓게 ↔ 세로로 길게)
    sh = rng.uniform(-cfg["shear"], cfg["shear"], N)                  # 기울임 (이탤릭처럼)
    ty = rng.uniform(-cfg["shift"], cfg["shift"], N); tx = rng.uniform(-cfg["shift"], cfg["shift"], N)
    # 2) 출력 좌표 -> 원본 좌표 (역변환)
    #    "출력 픽셀 (v,u) 에 원본의 어디를 가져올까" 를 계산해야 구멍 없이 채울 수 있다 (역방향 매핑).
    #    a11~a22 는 회전·크기·종횡비·기울임을 합친 2×2 행렬의 역행렬 성분.
    cos, sin = np.cos(th), np.sin(th)
    a11 = cos / (sc * asp); a12 = (-sin + sh * cos) / (sc * asp)
    a21 = sin * asp / sc;   a22 = (cos + sh * sin) * asp / sc
    g = np.arange(H, dtype=np.float32) - c
    v = g[None, :, None] - ty[:, None, None]; u = g[None, None, :] - tx[:, None, None]  # 이동을 먼저 되돌림
    sy = c + a21[:, None, None] * u + a22[:, None, None] * v
    sx = c + a11[:, None, None] * u + a12[:, None, None] * v
    # 3) 탄성 변형: 손글씨처럼 획이 부드럽게 휘는 효과 (처음 보는 필체 대비)
    if cfg["elastic"] > 0:  # 5x5 거친 격자의 무작위 변위를 쌍선형 보간 행렬로 키움
        q = np.linspace(0, 4, H)
        # M [64,5]: 거친 격자 5칸 → 64픽셀로 늘리는 선형 보간 가중치 (삼각형 모양)
        M = np.maximum(0, 1 - np.abs(q[:, None] - np.arange(5)[None, :])).astype(np.float32)  # [64,5]
        for s in (sy, sx):
            coarse = rng.normal(0, cfg["elastic"], (N, 5, 5)).astype(np.float32)  # 격자점마다 무작위 밀림
            s += M @ coarse @ M.T                                                  # 64×64 의 부드러운 변위장
    out = bilinear(ink, sy.astype(np.float32), sx.astype(np.float32))
    # 4) 획 두께: 일부는 두껍게, 일부는 얇게 (폰트마다 획 굵기가 다르므로)
    r = rng.random(N)
    d = r < cfg["p_dilate"]; e = (r >= cfg["p_dilate"]) & (r < cfg["p_dilate"] + cfg["p_erode"])
    if d.any(): out[d] = _maxf(out[d])
    if e.any(): out[e] = _minf(out[e])
    # 4-b) 공지(2026-12-09) 변경점 흉내: 잘림·작은 획·대각선. 설정이 없으면(예전 실험) 건너뜀 → 예전 결과 그대로 재현
    if cfg.get("p_crop", 0) > 0:
        out = crop_shift(out, rng, cfg["p_crop"], cfg.get("crop_lo", 0.1), cfg.get("crop_hi", 0.4))
    if cfg.get("p_strokes", 0) > 0:
        out = add_strokes(out, rng, cfg["p_strokes"])
    if cfg.get("p_diag", 0) > 0:
        out = add_diagonal(out, rng, cfg["p_diag"])
    # 5) 솔트앤페퍼 노이즈 다시 뿌리기: 이미지마다 밀도 0~noise, 절반은 검은 점(잉크), 절반은 흰 점(구멍)
    dens = rng.uniform(0, cfg["noise"], N)[:, None, None]
    u = rng.random(out.shape)
    out = np.where(u < dens / 2, rng.uniform(0.5, 1.0, out.shape),
                   np.where(u < dens, rng.uniform(0.0, 0.3, out.shape), out)).astype(np.float32)
    return out


def augment_and_prep(ink, rng, cfg, S, R, workers=12, chunk=500, robust=False, med=1):
    """청크로 나눠 스레드 병렬 처리 (free-threaded 파이썬에서 실제 병렬).

    증강 → 미디언 → 정규화 를 500장씩 12개 스레드로 동시에 처리 (1에폭 9,900장에 약 9초).
    청크마다 시드를 미리 뽑아 두므로, 스레드 실행 순서와 상관없이 같은 결과가 나온다 (재현 가능).
    """
    from concurrent.futures import ThreadPoolExecutor
    seeds = rng.integers(0, 2**31, (len(ink) + chunk - 1) // chunk)

    def job(k):
        r = np.random.default_rng(seeds[k]); part = ink[k * chunk:(k + 1) * chunk]
        a = augment(part, r, cfg)
        for _ in range(med):
            a = median3(a)
        return normalize(a, S, R, robust)
    with ThreadPoolExecutor(workers) as ex:
        return np.concatenate(list(ex.map(job, range(len(seeds)))), 0)
