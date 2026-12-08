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
    """img [N,H,W] -> 3x3 미디언 (가장자리 복제). 9개 값의 미디언을 min/max 비교망으로 계산."""
    N, H, W = img.shape
    p = np.pad(img, ((0, 0), (1, 1), (1, 1)), mode="edge")
    v = [p[:, i:i + H, j:j + W] for i in range(3) for j in range(3)]

    def s(a, b):
        v[a], v[b] = np.minimum(v[a], v[b]), np.maximum(v[a], v[b])
    for a, b in ((1, 2), (4, 5), (7, 8), (0, 1), (3, 4), (6, 7), (1, 2), (4, 5), (7, 8),
                 (0, 3), (5, 8), (4, 7), (3, 6), (1, 4), (2, 5), (4, 7), (4, 2), (6, 4), (4, 2)):
        s(a, b)
    return v[4]


def bilinear(img, sy, sx):
    """img [N,H,W], sy/sx [N,S,S] 원본 좌표 -> [N,S,S]. 범위 밖은 0."""
    N, H, W = img.shape
    pad = np.zeros((N, H + 2, W + 2), np.float32)
    pad[:, 1:-1, 1:-1] = img
    flat = pad.reshape(-1)
    sy = np.clip(sy + 1, 0, H + 0.999); sx = np.clip(sx + 1, 0, W + 0.999)  # 밖은 0 테두리로
    y0 = sy.astype(np.int32); x0 = sx.astype(np.int32)
    fy = (sy - y0).astype(np.float32); fx = (sx - x0).astype(np.float32)
    base = (np.arange(N, dtype=np.int64) * ((H + 2) * (W + 2)))[:, None, None] + y0 * (W + 2) + x0
    a = flat[base]; b = flat[base + 1]; c = flat[base + W + 2]; d = flat[base + W + 3]
    top = a + (b - a) * fx
    return top + (c + (d - c) * fx - top) * fy


def moments(ink, trim=3.0):
    """무게중심(cy,cx)과 회전반경 rg. 먼 곳의 잔여 노이즈를 빼려고 2번 반복."""
    N, H, W = ink.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    w = np.clip((ink - 0.2) / 0.6, 0, 1)
    mask = np.ones_like(w)
    for _ in range(2):
        ww = w * mask
        m = ww.sum((1, 2)) + 1e-6
        cy = (ww * yy).sum((1, 2)) / m
        cx = (ww * xx).sum((1, 2)) / m
        d2 = (yy - cy[:, None, None]) ** 2 + (xx - cx[:, None, None]) ** 2
        rg = np.sqrt((ww * d2).sum((1, 2)) / m) + 1e-3
        mask = (d2 <= (trim * rg[:, None, None]) ** 2).astype(np.float32)
    return cy, cx, rg


def normalize(ink, S=32, R=7.0):
    """ink [N,64,64] (잉크=1) -> [N,S,S]. 회전반경 rg 가 출력에서 R 픽셀이 되게 맞춤."""
    cy, cx, rg = moments(ink)
    k = (rg / R)[:, None, None]
    g = (np.arange(S, dtype=np.float32) - (S - 1) / 2)
    sy = cy[:, None, None] + g[None, :, None] * k
    sx = cx[:, None, None] + g[None, None, :] * k
    sy = np.broadcast_to(sy, (len(ink), S, S)); sx = np.broadcast_to(sx, (len(ink), S, S))
    return bilinear(ink, sy, sx)


def preprocess(X, S=32, R=7.0, chunk=2000):
    """X [N,4096] (1=흰 배경) -> [N,S,S] float32 (잉크=1)."""
    X = np.asarray(X, np.float32).reshape(-1, 64, 64)
    out = []
    for s in range(0, len(X), chunk):
        ink = median3(1.0 - X[s:s + chunk])
        out.append(normalize(ink, S, R))
    return np.concatenate(out, 0)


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
    P0 = preprocess(X, model["S"], model["R"])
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
