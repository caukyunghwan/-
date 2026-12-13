"""학습용 데이터 증강 (numpy만). 입력은 미디언으로 정리한 잉크맵 [N,64,64].

회전·크기·기울임(shear)·종횡비·이동 + 탄성 변형 + 획 두께 + 솔트앤페퍼 노이즈를
걸어 '64x64 원본처럼' 만든 뒤, 평가 때와 같은 preprocess 를 다시 통과시킨다.

왜 이렇게 하나
  - 증강은 "test 에서 나올 법한 변화" 를 학습 때 미리 보여 주는 것이다.
    far: 회전 최대 ±36°, 강한 노이즈 / test: 처음 보는 필체(폰트) → 회전·노이즈·필체 변형을 넣었다.
  - 정규화된 32×32 가 아니라 64×64 원본 단계에서 변형하고, 노이즈를 다시 뿌린 뒤 미디언·정규화를
    다시 거친다. 그래야 "예측 때 실제로 들어오는 입력" 과 같은 과정을 거친 이미지로 학습한다.
  - 매 에폭 새로 만들므로 모델은 같은 이미지를 두 번 보지 않는다 → 외우기(과적합)가 어렵다.

설정값(12/08 모델): rot=30, scale=0.25, aspect=0.15, shear=0.2, shift=4, elastic=1.5,
                   p_dilate=0.25, p_erode=0.15, noise=0.30   (scripts/train.py 의 AUG 기본값)
설정값(v5 = #30-full + EMA, 2026-12-11 제출본): 기본값 위에 train.py 실행 인자로 덮어씀
  - 기하: rot=50, shear=0.6, aspect=0.6 (scale·shift·elastic 은 기본값)
  - 굵기: p_dilate=0.35 + 그중 p_dilate2=0.4 는 한 번 더 굵게, p_erode=0.15, p_blurthr=0.25
  - 노이즈: noise=0.45, 덩어리 p_clump=0.3 (2~clump_smax=5 px 네모), 가우시안 p_gauss=0.15
  - 공지 변경점: 잘림 p_crop=0.15·p_erase=0.15, 작은 획 p_strokes=0.2·p_curves=0.2, 대각선 p_diag=0.15, 원근 p_persp=0.3
  - 긴 직선: p_lines=0.4, 이미지마다 1~lines_k=4 개, 두께 lines_wlo=2~lines_whi=7 px
    (dev A 오답 대부분에 글자 획만큼 굵은 긴 선이 지나가서 넣음, 실험 #20·#21)
"""
import numpy as np
from prep import bilinear, median3, normalize, prep_ink, width_shift, width_norm, add_skel, thin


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


def redraw_strokes(out, rng, p):
    """(2026-12-13 #57) 글씨체 바꾸기 흉내: p 확률로 고른 이미지의 획을 1픽셀 뼈대로 깎은 뒤 1~3번 굵게 다시 그림 (4번은 고리 안이 메워져 뺌).
    폰트마다 다른 획 끝·굵기·모서리 모양을 지우고 새 굵기로 그려 "처음 보는 폰트" 에 덜 의존하게 하려는 것.
    뼈대가 거의 없으면 (잉크 20픽셀 미만) 원래 이미지를 그대로 둔다."""
    sel = np.nonzero(rng.random(len(out)) < p)[0]
    if len(sel) == 0:
        return out
    k = rng.integers(1, 4, len(sel))
    sk = thin(out[sel] > 0.5).astype(np.float32)
    new = sk.copy()
    for t in range(1, 4):
        m = k >= t
        if m.any(): new[m] = _maxf(new[m])
    ok = sk.sum((1, 2)) >= 20
    out = out.copy(); out[sel[ok]] = new[ok]
    return out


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


# ---------------------------------------------------------------------------
# 2026-12-09 (#12) 증강 다양화: 한 가지 방식에만 맞춰지는 것(과적합, #11)을 줄이려고
# 같은 공지 변경점을 여러 방식으로 만든다. 설정이 없으면 모두 꺼짐 → 예전 실험 그대로 재현.
# ---------------------------------------------------------------------------

def perspective_bend(out, rng, p):
    """확률 p 로 원근 변환(작은 호모그래피) + 사인파 휘기. 아핀·격자 탄성과 다른 모양의 기하 변형."""
    N = len(out)
    m = rng.random(N) < p
    if not m.any():
        return out
    k = int(m.sum())
    c = 31.5
    px = rng.uniform(-0.007, 0.007, k)[:, None, None]; py = rng.uniform(-0.007, 0.007, k)[:, None, None]
    u = _XX[None] - c; v = _YY[None] - c
    w = 1 + px * u + py * v
    su = u / w; sv = v / w
    amp = rng.uniform(0, 3, k)[:, None, None]; lam = rng.uniform(14, 40, k)[:, None, None]
    ph = rng.uniform(0, 2 * np.pi, k)[:, None, None]
    horiz = (rng.random(k) < 0.5)[:, None, None]
    su2 = su + np.where(horiz, amp * np.sin(2 * np.pi * sv / lam + ph), 0)
    sv2 = sv + np.where(~horiz, amp * np.sin(2 * np.pi * su / lam + ph), 0)
    out = out.copy()
    out[m] = bilinear(out[m], (sv2 + c).astype(np.float32), (su2 + c).astype(np.float32))
    return out


def blur_threshold(out, rng, p):
    """확률 p 로 가우시안 흐림 뒤 다른 문턱값으로 다시 선명하게 → 획 굵기가 부드럽게 바뀜."""
    N = len(out)
    m = rng.random(N) < p
    if not m.any():
        return out
    a = out[m]
    k = np.exp(-np.arange(-3, 4) ** 2 / (2 * 1.2 ** 2)).astype(np.float32); k /= k.sum()
    pa = np.pad(a, ((0, 0), (3, 3), (3, 3)), mode="edge")
    t = sum(k[j] * pa[:, :, j:j + 64] for j in range(7))
    b = sum(k[j] * t[:, j:j + 64, :] for j in range(7))
    thr = rng.uniform(0.2, 0.65, len(a))[:, None, None]
    out = out.copy(); out[m] = np.clip((b - thr) / 0.15 + 0.5, 0, 1)
    return out


def erase_edge(out, rng, p, lo=0.1, hi=0.4):
    """확률 p 로 글자를 옮기지 않고, 글자 영역(잉크 0.5 이상)의 한쪽 끝 띠(폭의 lo~hi)를 지운다."""
    N = len(out)
    m = rng.random(N) < p
    if not m.any():
        return out
    a = out[m].copy()
    k = len(a)
    ink = a > 0.5
    rows = ink.any(2); cols = ink.any(1)
    has = rows.any(1)
    y0 = rows.argmax(1); y1 = 63 - rows[:, ::-1].argmax(1)
    x0 = cols.argmax(1); x1 = 63 - cols[:, ::-1].argmax(1)
    f = rng.uniform(lo, hi, k); side = rng.integers(0, 4, k)
    hy = (f * (y1 - y0 + 1)).astype(int); hx = (f * (x1 - x0 + 1)).astype(int)
    g = np.arange(64)
    Y = g[None, :, None]; X = g[None, None, :]
    s = side[:, None, None]
    mask = (((s == 0) & (Y < (y0 + hy)[:, None, None])) | ((s == 1) & (Y > (y1 - hy)[:, None, None]))
            | ((s == 2) & (X < (x0 + hx)[:, None, None])) | ((s == 3) & (X > (x1 - hx)[:, None, None])))
    mask &= has[:, None, None]
    a[mask] = 0
    out = out.copy(); out[m] = a
    return out


def _line(out, rng, m, off_max, w_lo, w_hi):
    """m 이 참인 이미지에 무작위 방향의 긴 직선 하나를 그린다 (중심에서 off_max 이내, 두께 w_lo~w_hi px)."""
    N = len(out)
    ang = rng.uniform(0, np.pi, N); off = rng.uniform(-off_max, off_max, N)
    nx, ny = np.cos(ang)[:, None, None], np.sin(ang)[:, None, None]
    dist = np.abs((_XX[None] - 31.5) * nx + (_YY[None] - 31.5) * ny - off[:, None, None])
    stroke = np.clip(rng.uniform(w_lo, w_hi, N)[:, None, None] / 2 + 0.5 - dist, 0, 1)
    return np.where(m[:, None, None], np.maximum(out, stroke), out)


def add_long_lines(out, rng, p, kmax=0, w_lo=1.0, w_hi=4.0):
    """확률 p 로 모든 방향(가로·세로 포함)의 긴 직선 1개, 그 이미지 중 40% 는 1개 더. 두께 1~4px.
    (#20) kmax>0 이면: 확률 p 로 고른 이미지에 직선 1~kmax 개, 두께 w_lo~w_hi px
    (dev A 오답 대부분에 글자 획만큼 굵은 선이 2~4개 지나감)."""
    N = len(out)
    if kmax <= 0:                                   # 예전 방식 (난수 순서까지 그대로)
        for prob in (p, 0.4 * p):
            out = _line(out, rng, rng.random(N) < prob, 22, 1.0, 4.0)
        return out
    sel = rng.random(N) < p; k = rng.integers(1, kmax + 1, N)
    for i in range(kmax):
        out = _line(out, rng, sel & (k > i), 26, w_lo, w_hi)
    return out


def add_curves_dots(out, rng, p):
    """확률 p 로 짧은 2차 베지어 곡선 1~2개와 점(원) 0~3개."""
    N = len(out)
    t = np.linspace(0, 1, 30, dtype=np.float32)[None, :, None]
    sel = rng.random(N) < p
    for j in range(2):
        m = sel & (rng.random(N) < (1.0 if j == 0 else 0.5))
        if not m.any():
            continue
        k = int(m.sum())
        p0 = rng.uniform(4, 60, (k, 1, 2)); p2 = p0 + rng.normal(0, 8, (k, 1, 2))
        p1 = (p0 + p2) / 2 + rng.normal(0, 5, (k, 1, 2))
        pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
        d = np.sqrt(((_YY[None, None] - pts[:, :, 0, None, None]) ** 2 + (_XX[None, None] - pts[:, :, 1, None, None]) ** 2).min(1))
        o = out[m]; out = out.copy()
        out[m] = np.maximum(o, np.clip(rng.uniform(1.5, 3.5, k)[:, None, None] / 2 + 0.5 - d, 0, 1))
    for _ in range(3):
        m = sel & (rng.random(N) < 0.4)
        if not m.any():
            continue
        k = int(m.sum())
        cy = rng.uniform(3, 61, k)[:, None, None]; cx = rng.uniform(3, 61, k)[:, None, None]
        r = rng.uniform(1, 2.5, k)[:, None, None]
        dot = np.clip(r + 0.5 - np.sqrt((_YY[None] - cy) ** 2 + (_XX[None] - cx) ** 2), 0, 1)
        out = out.copy(); out[m] = np.maximum(out[m], dot)
    return out


def other_noise(out, rng, p_clump, p_gauss, smax=2):
    """덩어리(2x2) 솔트앤페퍼 (확률 p_clump, 밀도 3~12%) 와 가우시안 노이즈 (확률 p_gauss, 표준편차 0.05~0.25).
    (#23) smax>2 이면 덩어리 크기를 이미지마다 2~smax px 네모 중에서 고름 (예전 방식은 smax=2, 난수 순서 그대로)."""
    N = len(out)
    m = rng.random(N) < p_clump
    if m.any():
        dens = rng.uniform(0.03, 0.12, N)[:, None, None]
        if smax <= 2:
            r = np.repeat(np.repeat(rng.random((N, 32, 32)), 2, 1), 2, 2)
        else:
            bs = rng.integers(2, smax + 1, N); r = np.empty((N, 64, 64))
            for b in range(2, smax + 1):
                k = -(-64 // b); oy, ox = rng.integers(0, b, 2)             # 격자 위치도 조금 흔듦
                rb = np.repeat(np.repeat(rng.random((N, k + 1, k + 1)), b, 1), b, 2)[:, oy:oy + 64, ox:ox + 64]
                r = np.where((bs == b)[:, None, None], rb, r)
        cl = np.where(r < dens / 2, 1.0, np.where(r < dens, 0.0, out))
        out = np.where(m[:, None, None], cl, out)
    m = rng.random(N) < p_gauss
    if m.any():
        g = out + rng.normal(0, 1, out.shape) * rng.uniform(0.05, 0.25, N)[:, None, None]
        out = np.where(m[:, None, None], np.clip(g, 0, 1), out)
    return out.astype(np.float32)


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
    if cfg.get("p_redraw", 0) > 0:                     # (#57) 뼈대로 깎아 새 굵기로 다시 그리기 (변형 전 64 원본에서)
        ink = redraw_strokes(ink, rng, cfg["p_redraw"])
    out = bilinear(ink, sy.astype(np.float32), sx.astype(np.float32))
    if cfg.get("p_persp", 0) > 0:                       # (#12) 원근 + 사인파 휘기
        out = perspective_bend(out, rng, cfg["p_persp"])
    if cfg.get("p_blurthr", 0) > 0:                     # (#12) 흐림 + 문턱 굵기 변화
        out = blur_threshold(out, rng, cfg["p_blurthr"])
    # 4) 획 두께: 일부는 두껍게, 일부는 얇게 (폰트마다 획 굵기가 다르므로)
    r = rng.random(N)
    d = r < cfg["p_dilate"]; e = (r >= cfg["p_dilate"]) & (r < cfg["p_dilate"] + cfg["p_erode"])
    if d.any(): out[d] = _maxf(out[d])
    if e.any(): out[e] = _minf(out[e])
    if cfg.get("p_dilate2", 0) > 0:                     # (#23) 굵게 한 것 중 일부를 한 번 더 굵게 (더 굵은 필체 대비)
        d2 = d & (rng.random(N) < cfg["p_dilate2"])
        if d2.any(): out[d2] = _maxf(out[d2])
    # 4-b) 공지(2026-12-09) 변경점 흉내: 잘림·작은 획·대각선. 설정이 없으면(예전 실험) 건너뜀 → 예전 결과 그대로 재현
    if cfg.get("p_crop", 0) > 0:
        out = crop_shift(out, rng, cfg["p_crop"], cfg.get("crop_lo", 0.1), cfg.get("crop_hi", 0.4))
    if cfg.get("p_strokes", 0) > 0:
        out = add_strokes(out, rng, cfg["p_strokes"])
    if cfg.get("p_diag", 0) > 0:
        out = add_diagonal(out, rng, cfg["p_diag"])
    if cfg.get("p_erase", 0) > 0:                       # (#12) 지우는 방식의 잘림
        out = erase_edge(out, rng, cfg["p_erase"], cfg.get("crop_lo", 0.1), cfg.get("crop_hi", 0.4))
    if cfg.get("p_lines", 0) > 0:                       # (#12) 모든 방향의 긴 직선
        out = add_long_lines(out, rng, cfg["p_lines"], cfg.get("lines_k", 0), cfg.get("lines_wlo", 1.0), cfg.get("lines_whi", 4.0))
    if cfg.get("p_curves", 0) > 0:                      # (#12) 곡선·점
        out = add_curves_dots(out, rng, cfg["p_curves"])
    if cfg.get("p_clump", 0) > 0 or cfg.get("p_gauss", 0) > 0:   # (#12) 다른 모양의 노이즈
        out = other_noise(out, rng, cfg.get("p_clump", 0), cfg.get("p_gauss", 0), cfg.get("clump_smax", 2))
    # 5) 솔트앤페퍼 노이즈 다시 뿌리기: 이미지마다 밀도 0~noise, 절반은 검은 점(잉크), 절반은 흰 점(구멍)
    dens = rng.uniform(0, cfg["noise"], N)[:, None, None]
    u = rng.random(out.shape)
    out = np.where(u < dens / 2, rng.uniform(0.5, 1.0, out.shape),
                   np.where(u < dens, rng.uniform(0.0, 0.3, out.shape), out)).astype(np.float32)
    return out


def augment_and_prep(ink, rng, cfg, S, R, workers=12, chunk=500, **pk):
    """청크로 나눠 스레드 병렬 처리 (free-threaded 파이썬에서 실제 병렬).

    증강 → 미디언 → 정규화 를 500장씩 12개 스레드로 동시에 처리 (1에폭 9,900장에 약 9초).
    청크마다 시드를 미리 뽑아 두므로, 스레드 실행 순서와 상관없이 같은 결과가 나온다 (재현 가능).
    """
    from concurrent.futures import ThreadPoolExecutor
    seeds = rng.integers(0, 2**31, (len(ink) + chunk - 1) // chunk)

    def job(k):
        r = np.random.default_rng(seeds[k]); part = ink[k * chunk:(k + 1) * chunk]
        if cfg.get("p_wjit", 0) <= 0:
            return prep_ink(augment(part, r, cfg), S, R, **pk)   # 예측 때와 같은 전처리 (prep.prep_ink)
        # (#41) 정규화된 화면에서 획 굵기 흔들기 → 그 뒤에 (켜져 있으면) 굵기 정규화. 순서: 흔들기 → 정규화 (예측 때는 정규화만)
        wn = pk.get("wnorm", 0.0)
        P = prep_ink(augment(part, r, cfg), S, R, **dict(pk, wnorm=0.0, skel=False))
        n = len(P); a = np.where(r.random(n) < cfg["p_wjit"], r.uniform(-cfg["wjit"], cfg["wjit"], n), 0.0)
        P = width_shift(P, a)
        P = width_norm(P, wn) if wn else P
        return add_skel(P) if pk.get("skel") else P
    with ThreadPoolExecutor(workers) as ex:
        return np.concatenate(list(ex.map(job, range(len(seeds)))), 0)
