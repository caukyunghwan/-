"""챌린지 3 · 상형 문자 30클래스 분류 제출 — NumPy만 사용.

model.pkl = dict(spec=층 목록, S=출력 크기, R=정규화 반경, params=가중치 dict, ...)
predict(model, X): X [N,4096] (1=흰 배경) -> 클래스 [N] (int64, 0..29)

흐름: 잉크맵(1-X) -> 3x3 미디언으로 솔트앤페퍼 제거 -> 무게중심·회전반경으로
위치·크기 정규화(S x S) -> CNN(conv-BN-ReLU-pool ... FC) 순전파 -> argmax.
학습 코드는 scripts/ (train.py, nn.py, aug.py, prep.py).
"""
import numpy as np

BN_EPS = 1e-5


def median3(img):
    """img [N,H,W] -> 3x3 미디언 (가장자리 복제). 9개 값의 미디언을 min/max 비교망으로 계산.

    미디언 필터: 각 픽셀을 주변 3x3 = 9개 값의 중앙값으로 바꾼다.
      - 솔트앤페퍼 노이즈는 "주변과 동떨어진 점 하나" 라서 중앙값을 취하면 사라진다.
      - 평균 필터와 달리 획의 경계를 흐리게 만들지 않는다.
    속도: np.median 은 느려서, 9개 값을 정렬하는 "비교망"(min/max 짝 19번)으로 중앙값만 뽑는다.
          np.median 과 결과가 완전히 같은지 확인함 (차이 0.0).
    """
    N, H, W = img.shape
    p = np.pad(img, ((0, 0), (1, 1), (1, 1)), mode="edge")             # 가장자리는 바깥 값을 복제
    v = [p[:, i:i + H, j:j + W] for i in range(3) for j in range(3)]   # 9방향으로 한 칸씩 민 이미지 9장

    def s(a, b):  # v[a] <= v[b] 가 되도록 두 값을 맞바꿈 (원소별)
        v[a], v[b] = np.minimum(v[a], v[b]), np.maximum(v[a], v[b])
    # 9개 값의 중앙값을 v[4] 에 모으는 고정된 비교 순서 (알려진 median-of-9 비교망)
    for a, b in ((1, 2), (4, 5), (7, 8), (0, 1), (3, 4), (6, 7), (1, 2), (4, 5), (7, 8),
                 (0, 3), (5, 8), (4, 7), (3, 6), (1, 4), (2, 5), (4, 7), (4, 2), (6, 4), (4, 2)):
        s(a, b)
    return v[4]


def bilinear(img, sy, sx):
    """img [N,H,W], sy/sx [N,S,S] 원본 좌표 -> [N,S,S]. 범위 밖은 0.

    쌍선형 보간: 출력 픽셀마다 "원본의 어느 좌표(소수점)에서 값을 가져올지" (sy, sx) 를 받아,
    그 주변 네 픽셀 a(왼위) b(오위) c(왼아래) d(오아래)를 거리 비율로 섞는다.
      top    = a + (b - a)·fx          (위쪽 두 점을 가로로 섞음)
      bottom = c + (d - c)·fx          (아래쪽 두 점)
      결과   = top + (bottom - top)·fy (위아래를 세로로 섞음)
    회전·확대·이동 같은 모든 기하 변환은 "좌표 (sy, sx) 를 어떻게 정하느냐" 로만 표현된다.
    """
    N, H, W = img.shape
    pad = np.zeros((N, H + 2, W + 2), np.float32)   # 바깥 한 줄을 0(배경)으로 둘러쌈
    pad[:, 1:-1, 1:-1] = img
    flat = pad.reshape(-1)                            # 1차원으로 펴서 한 번에 인덱싱 (빠름)
    sy = np.clip(sy + 1, 0, H + 0.999); sx = np.clip(sx + 1, 0, W + 0.999)  # 밖은 0 테두리로
    y0 = sy.astype(np.int32); x0 = sx.astype(np.int32)          # 왼위 픽셀의 정수 좌표
    fy = (sy - y0).astype(np.float32); fx = (sx - x0).astype(np.float32)  # 소수 부분 = 섞는 비율
    base = (np.arange(N, dtype=np.int64) * ((H + 2) * (W + 2)))[:, None, None] + y0 * (W + 2) + x0
    a = flat[base]; b = flat[base + 1]; c = flat[base + W + 2]; d = flat[base + W + 3]
    top = a + (b - a) * fx
    return top + (c + (d - c) * fx - top) * fy


def _min3(a):
    """3x3 최소값 필터 (침식). 가장자리 바깥은 0."""
    N, H, W = a.shape
    p = np.pad(a, ((0, 0), (1, 1), (1, 1)))
    out = p[:, 0:H, 0:W]
    for i in range(3):
        for j in range(3):
            out = np.minimum(out, p[:, i:i + H, j:j + W])
    return out


def _max3(a):
    """3x3 최대값 필터 (팽창)."""
    N, H, W = a.shape
    p = np.pad(a, ((0, 0), (1, 1), (1, 1)))
    out = p[:, 0:H, 0:W]
    for i in range(3):
        for j in range(3):
            out = np.maximum(out, p[:, i:i + H, j:j + W])
    return out


def moments(ink, trim=3.0, robust=False, return_cov=False):
    """무게중심(cy,cx)과 회전반경 rg. 먼 곳의 잔여 노이즈를 빼려고 2번 반복.

    - 무게중심: 잉크 양을 무게로 한 좌표 평균 → 글자의 "가운데".
    - 회전반경 rg: 무게중심에서의 거리 제곱을 잉크 무게로 평균한 값의 제곱근 → 글자의 "크기".
      bounding box 와 달리 회전해도 거의 변하지 않고, 노이즈 점 하나에 크게 흔들리지 않는다.
    - 무게 w: 잉크 값 0.2 이하는 0, 0.8 이상은 1 로 잘라 희미한 얼룩의 영향을 줄인다.
    - 2번째 반복에서는 무게중심에서 trim·rg(=3·rg) 보다 먼 점을 빼고 다시 계산한다
      (미디언 뒤에도 남은 먼 노이즈 점이 무게중심을 끌어가지 않게).
    - robust=True (2026-12-09 추가, 새 데이터 공지 대응): 무게를 잴 때 "열림(opening)" 을 한 번 건다.
      잉크를 0.5 기준으로 흑백으로 만든 뒤 3x3 침식 → 3x3 팽창하면, 두께 2~3픽셀 이하의 가는 선
      (공지의 대각선·작은 획)은 사라지고 굵은 글자 획은 거의 그대로 남는다. 그 위치만 무게로 쓴다.
      가는 폰트라서 열림 뒤 잉크가 30% 미만만 남으면 그 이미지는 원래 무게를 쓴다.
      (CNN 에 들어가는 이미지는 바꾸지 않는다. 중심·크기 계산에만 쓴다.)
    - return_cov=True (2026-12-09 추가, 회전 정규화용): 잉크 좌표의 공분산 (세로 분산, 가로 분산, 공분산) 도 돌려준다.
    """
    N, H, W = ink.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    w = np.clip((ink - 0.2) / 0.6, 0, 1)
    if robust:
        opened = _max3(_min3((w > 0.5).astype(np.float32)))
        wo = w * opened
        keep = wo.sum((1, 2)) >= 0.3 * w.sum((1, 2))
        w = np.where(keep[:, None, None], wo, w)
    mask = np.ones_like(w)
    for _ in range(2):
        ww = w * mask
        m = ww.sum((1, 2)) + 1e-6                     # 총 잉크 양 (0 으로 나누기 방지 1e-6)
        cy = (ww * yy).sum((1, 2)) / m
        cx = (ww * xx).sum((1, 2)) / m
        d2 = (yy - cy[:, None, None]) ** 2 + (xx - cx[:, None, None]) ** 2
        rg = np.sqrt((ww * d2).sum((1, 2)) / m) + 1e-3
        mask = (d2 <= (trim * rg[:, None, None]) ** 2).astype(np.float32)
    if return_cov:
        dy = yy - cy[:, None, None]; dx = xx - cx[:, None, None]
        vyy = (ww * dy * dy).sum((1, 2)) / m; vxx = (ww * dx * dx).sum((1, 2)) / m; vxy = (ww * dy * dx).sum((1, 2)) / m
        return cy, cx, rg, vyy, vxx, vxy
    return cy, cx, rg


def normalize(ink, S=32, R=7.0, robust=False, deskew=False, slant=False, aspect=0.0):
    """ink [N,64,64] (잉크=1) -> [N,S,S]. 회전반경 rg 가 출력에서 R 픽셀이 되게 맞춤.

    출력 S×S 격자의 각 점 (가운데 기준 좌표 g) 을 원본 좌표로 옮긴다:
        원본 좌표 = 무게중심 + g · (rg / R)
    → 글자 가운데가 출력 가운데에 오고, 글자 크기(rg)가 항상 R 픽셀이 된다.
    최종 모델은 S=32, R=6.5 (train 에서 글자 끝이 rg 의 2.31배 이내(99%) → 6.5×2.31 ≈ 15픽셀 < 16).
    """
    k = None
    g = (np.arange(S, dtype=np.float32) - (S - 1) / 2)  # 출력 격자의 가운데 기준 좌표 (-15.5 ~ 15.5)
    if deskew:
        # 회전 정규화 (2026-12-09, 실험 #13): 잉크 좌표의 공분산에서 가장 길게 퍼진 방향(주축)의 각도 ψ 를 구해
        # 그 방향이 출력의 세로축이 되도록 격자를 돌린다. ψ = ½·atan2(2·공분산, 세로분산 − 가로분산), 세로축 기준.
        # 주축은 180° 를 구별하지 못하고, 둥근 글자는 주축이 불안정하다 → 이런 경우는 증강으로 함께 배운다.
        cy, cx, rg, vyy, vxx, vxy = moments(ink, robust=robust, return_cov=True)
        psi = 0.5 * np.arctan2(2 * vxy, vyy - vxx)
        c_, s_ = np.cos(psi)[:, None, None], np.sin(psi)[:, None, None]
        k = (rg / R)[:, None, None]
        gy = g[None, :, None]; gx = g[None, None, :]
        sy = cy[:, None, None] + k * (c_ * gy - s_ * gx)
        sx = cx[:, None, None] + k * (s_ * gy + c_ * gx)
        return bilinear(ink, sy.astype(np.float32), sx.astype(np.float32))
    if slant or aspect > 0:
        # 기울임·종횡비 정규화 (2026-12-09, 공지의 "기울기·종횡비 변화폭 증가" 대응)
        # - slant: 이탤릭처럼 기운 정도 s = 공분산 / 세로분산 (세로로 1 내려갈 때 가로로 s 만큼 밀림) 을 되돌림.
        #   MNIST 에서 쓰는 deslant 와 같은 방식. 회전과 달리 세로 획은 세로로 남는다.
        # - aspect = α (0~1): 기울임을 편 뒤의 가로/세로 퍼짐 비율 ρ = √(가로분산'/세로분산) 을 ρ^α 만큼 되돌림.
        #   α=1 이면 가로·세로 퍼짐을 똑같이, α=0.5 면 절반만 (원래 넓적·길쭉한 글자 모양 정보를 일부 남김).
        cy, cx, rg, vyy, vxx, vxy = moments(ink, robust=robust, return_cov=True)
        sh = (vxy / (vyy + 1e-6)) if slant else np.zeros_like(vyy)
        vxx2 = np.maximum(vxx - sh * sh * vyy, 1e-6) if slant else vxx       # 기울임을 편 뒤 가로 분산
        rho = np.sqrt(vxx2 / (vyy + 1e-6))
        ay = rho ** (aspect / 2); ax = rho ** (-aspect / 2)                    # 세로·가로 배율 (넓이는 유지)
        k = (rg / R)[:, None, None]
        gy = g[None, :, None]; gx = g[None, None, :]
        sy = cy[:, None, None] + k * gy / ay[:, None, None]
        sx = cx[:, None, None] + k * (gx / ax[:, None, None] + sh[:, None, None] * gy / ay[:, None, None])
        return bilinear(ink, sy.astype(np.float32), sx.astype(np.float32))
    cy, cx, rg = moments(ink, robust=robust)
    k = (rg / R)[:, None, None]                        # 출력 1픽셀 = 원본 몇 픽셀인지
    sy = cy[:, None, None] + g[None, :, None] * k
    sx = cx[:, None, None] + g[None, None, :] * k
    sy = np.broadcast_to(sy, (len(ink), S, S)); sx = np.broadcast_to(sx, (len(ink), S, S))
    return bilinear(ink, sy, sx)


def remove_thin(ink, keep_ratio=0.3):
    """가는 선 지우기 (2026-12-09): 이미지에서 두께 2~3픽셀 이하의 구조(대각선·작은 획·긁힘)를 지운다.
    잉크를 0.5 기준 흑백으로 만들고 열림(3x3 침식→팽창)을 건 뒤, 그 결과를 한 번 더 팽창한 영역 안의 잉크만 남긴다
    (굵은 글자 획의 가장자리는 살림). 가는 폰트라서 잉크가 keep_ratio 미만만 남으면 그 이미지는 그대로 둔다.
    moments(robust=True) 는 '중심·크기를 잴 때만' 무시했고, 이 함수는 CNN 에 들어가는 이미지에서도 지운다.
    """
    b = (ink > 0.5).astype(np.float32)
    keep = _max3(_max3(_min3(b)))
    out = ink * keep
    ok = out.sum((1, 2)) >= keep_ratio * ink.sum((1, 2))
    return np.where(ok[:, None, None], out, ink).astype(np.float32)


def _neighbors(b):
    """b [N,H,W] (0/1) → Zhang-Suen 순서의 8이웃 P2..P9 (위부터 시계 방향)."""
    p = np.pad(b, ((0, 0), (1, 1), (1, 1)))
    H, W = b.shape[1:]
    sl = lambda dy, dx: p[:, 1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
    return [sl(-1, 0), sl(-1, 1), sl(0, 1), sl(1, 1), sl(1, 0), sl(1, -1), sl(0, -1), sl(-1, -1)]


def thin(b, max_iter=30):
    """Zhang-Suen 세선화: 흑백 이미지의 획을 1픽셀 두께 뼈대로 깎는다 (모든 이미지를 한꺼번에)."""
    b = b.astype(np.uint8).copy()
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            P = _neighbors(b)
            Bn = sum(P)                                               # 잉크 이웃 수
            seq = P + [P[0]]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))  # 0→1 바뀌는 횟수
            p2, p4, p6, p8 = P[0], P[2], P[4], P[6]
            if step == 0:
                c1 = p2 * p4 * p6 == 0; c2 = p4 * p6 * p8 == 0
            else:
                c1 = p2 * p4 * p8 == 0; c2 = p2 * p6 * p8 == 0
            rm = (b == 1) & (Bn >= 2) & (Bn <= 6) & (A == 1) & c1 & c2
            if rm.any():
                b[rm] = 0; changed = True
        if not changed:
            break
    return b


def stroke_norm(P, width=1):
    """획 굵기 통일 (2026-12-09): 정규화된 S x S 이미지를 흑백 → 1픽셀 뼈대 → + 모양 팽창 width 번 → 일정한 굵기 (width 1 이면 약 3픽셀).
    폰트마다 다른 획 굵기를 없애 처음 보는 필체에 덜 흔들리게 하려는 것. 뼈대가 거의 없으면 원래 이미지를 쓴다."""
    sk = thin(P > 0.5).astype(np.float32)
    out = sk
    for _ in range(width):                                            # + 모양 팽창 (3x3 보다 덜 뭉개짐, 고리가 덜 막힘)
        p = np.pad(out, ((0, 0), (1, 1), (1, 1)))
        out = np.maximum.reduce([out, p[:, :-2, 1:-1], p[:, 2:, 1:-1], p[:, 1:-1, :-2], p[:, 1:-1, 2:]])
    ok = sk.sum((1, 2)) >= 5
    return np.where(ok[:, None, None], out, P).astype(np.float32)


def preprocess(X, S=32, R=7.0, chunk=2000, robust=False, med=1, deskew=False, slant=False, aspect=0.0,
               dethin=False, stroke=0):
    """X [N,4096] (1=흰 배경) -> [N,S,S] float32 (잉크=1).

    메모리를 아끼려고 2000장씩 나눠 처리한다. 학습·예측 모두 R=6.5 를 넘겨서 쓴다 (기본값 7.0 은 안 쓰임).
    robust: moments 설명 참고. med: 미디언 필터를 몇 번 걸지 (노이즈가 아주 강할 때 2).
    deskew: 회전 정규화, slant·aspect: 기울임·종횡비 정규화 (normalize 설명),
    dethin: 가는 선 지우기 (remove_thin), stroke: 0 이면 끔, 1 이상이면 획 굵기 통일 (stroke_norm 의 width).
    기본값(robust=False, med=1)이면 2026-12-08 제출 모델과 똑같이 처리한다.
    """
    X = np.asarray(X, np.float32).reshape(-1, 64, 64)
    out = []
    for s in range(0, len(X), chunk):
        out.append(prep_ink(1.0 - X[s:s + chunk], S, R, robust, med, deskew, slant, aspect, dethin, stroke))
    return np.concatenate(out, 0)


def prep_ink(ink, S=32, R=7.0, robust=False, med=1, deskew=False, slant=False, aspect=0.0, dethin=False, stroke=0):
    """잉크맵 [N,64,64] (잉크=1) → [N,S,S]. preprocess 와 학습 증강(aug.augment_and_prep)이 같이 쓰는 처리 순서:
    미디언 med 번 → (가는 선 지우기) → 위치·크기(·회전·기울임·종횡비) 정규화 → (획 굵기 통일)."""
    for _ in range(med):
        ink = median3(ink)
    if dethin:
        ink = remove_thin(ink)
    P = normalize(ink, S, R, robust, deskew, slant, aspect)
    if stroke:
        P = stroke_norm(P, stroke)
    return P


def _im2col(x):
    N, H, W, C = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    cols = np.concatenate([xp[:, a:a + H, b:b + W, :] for a in range(3) for b in range(3)], axis=-1)
    return cols.reshape(N * H * W, 9 * C)


def _forward(spec, p, x):
    """추론 전용 순전파. x [N,S,S,1] -> 로짓 [N,30]. BN 은 이동평균, 드롭아웃은 끔."""
    for i, layer in enumerate(spec):
        t = layer[0]
        if t == "conv":
            N, H, W, C = x.shape
            x = (_im2col(x) @ p[f"{i}_W"] + p[f"{i}_b"]).reshape(N, H, W, -1)
        elif t == "bn":
            x = (x - p[f"{i}_rm"]) / np.sqrt(p[f"{i}_rv"] + BN_EPS) * p[f"{i}_g"] + p[f"{i}_b"]
        elif t == "relu":
            x = np.maximum(x, 0)
        elif t == "pool":
            N, H, W, C = x.shape
            x = x.reshape(N, H // 2, 2, W // 2, 2, C).max(axis=(2, 4))
        elif t == "gap":
            x = x.mean(axis=(1, 2))
        elif t == "flat":
            x = x.reshape(len(x), -1)
        elif t == "fc":
            x = x @ p[f"{i}_W"] + p[f"{i}_b"]
    return x


def rotate(P, deg):
    """정규화된 [N,S,S] 이미지를 가운데 기준으로 deg 도 회전 (회전 TTA 용)."""
    if deg == 0:
        return P
    N, S, _ = P.shape
    c = (S - 1) / 2
    th = np.deg2rad(deg)
    g = np.arange(S, dtype=np.float32) - c
    v = g[:, None]; u = g[None, :]
    sy = c + np.sin(th) * u + np.cos(th) * v
    sx = c + np.cos(th) * u - np.sin(th) * v
    return bilinear(P, np.broadcast_to(sy, (N, S, S)).astype(np.float32),
                    np.broadcast_to(sx, (N, S, S)).astype(np.float32))


def predict_proba(model, X, bs=500):
    """확률 [N,30]. model 에 members(여러 모델, 앙상블)·tta(회전 각도 목록)가 있으면 확률을 평균."""
    P0 = preprocess(X, model["S"], model["R"], robust=model.get("robust", False), med=model.get("med", 1),
                    deskew=model.get("deskew", False), slant=model.get("slant", False), aspect=model.get("aspect", 0.0),
                    dethin=model.get("dethin", False), stroke=model.get("stroke", 0))
    models = model["members"] if "members" in model else [model]
    angles = model.get("tta", [0])
    out = 0
    for deg in angles:
        P = rotate(P0, deg)[..., None]
        for m in models:
            z = np.concatenate([_forward(m["spec"], m["params"], P[s:s + bs]) for s in range(0, len(P), bs)], 0)
            z = z - z.max(1, keepdims=True); e = np.exp(z)
            out = out + e / e.sum(1, keepdims=True)
    return out / (len(models) * len(angles))


def predict(model, X):
    """클래스 라벨 벡터 [N] (int64, 0..29)."""
    return np.argmax(predict_proba(model, X), axis=1).astype(np.int64)
