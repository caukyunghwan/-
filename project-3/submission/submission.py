import numpy as np

BN_EPS = 1e-5


def median3(img):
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
    N, H, W = img.shape
    pad = np.zeros((N, H + 2, W + 2), np.float32)
    pad[:, 1:-1, 1:-1] = img
    flat = pad.reshape(-1)
    sy = np.clip(sy + 1, 0, H + 0.999); sx = np.clip(sx + 1, 0, W + 0.999)
    y0 = sy.astype(np.int32); x0 = sx.astype(np.int32)
    fy = (sy - y0).astype(np.float32); fx = (sx - x0).astype(np.float32)
    base = (np.arange(N, dtype=np.int64) * ((H + 2) * (W + 2)))[:, None, None] + y0 * (W + 2) + x0
    a = flat[base]; b = flat[base + 1]; c = flat[base + W + 2]; d = flat[base + W + 3]
    top = a + (b - a) * fx
    return top + (c + (d - c) * fx - top) * fy


def _min3(a):
    N, H, W = a.shape
    p = np.pad(a, ((0, 0), (1, 1), (1, 1)))
    out = p[:, 0:H, 0:W]
    for i in range(3):
        for j in range(3):
            out = np.minimum(out, p[:, i:i + H, j:j + W])
    return out


def _max3(a):
    N, H, W = a.shape
    p = np.pad(a, ((0, 0), (1, 1), (1, 1)))
    out = p[:, 0:H, 0:W]
    for i in range(3):
        for j in range(3):
            out = np.maximum(out, p[:, i:i + H, j:j + W])
    return out


def moments(ink, trim=3.0, robust=False, return_cov=False):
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
        m = ww.sum((1, 2)) + 1e-6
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
    k = None
    g = (np.arange(S, dtype=np.float32) - (S - 1) / 2)
    if deskew:
        cy, cx, rg, vyy, vxx, vxy = moments(ink, robust=robust, return_cov=True)
        psi = 0.5 * np.arctan2(2 * vxy, vyy - vxx)
        c_, s_ = np.cos(psi)[:, None, None], np.sin(psi)[:, None, None]
        k = (rg / R)[:, None, None]
        gy = g[None, :, None]; gx = g[None, None, :]
        sy = cy[:, None, None] + k * (c_ * gy - s_ * gx)
        sx = cx[:, None, None] + k * (s_ * gy + c_ * gx)
        return bilinear(ink, sy.astype(np.float32), sx.astype(np.float32))
    if slant or aspect > 0:
        cy, cx, rg, vyy, vxx, vxy = moments(ink, robust=robust, return_cov=True)
        sh = (vxy / (vyy + 1e-6)) if slant else np.zeros_like(vyy)
        vxx2 = np.maximum(vxx - sh * sh * vyy, 1e-6) if slant else vxx
        rho = np.sqrt(vxx2 / (vyy + 1e-6))
        ay = rho ** (aspect / 2); ax = rho ** (-aspect / 2)
        k = (rg / R)[:, None, None]
        gy = g[None, :, None]; gx = g[None, None, :]
        sy = cy[:, None, None] + k * gy / ay[:, None, None]
        sx = cx[:, None, None] + k * (gx / ax[:, None, None] + sh[:, None, None] * gy / ay[:, None, None])
        return bilinear(ink, sy.astype(np.float32), sx.astype(np.float32))
    cy, cx, rg = moments(ink, robust=robust)
    k = (rg / R)[:, None, None]
    sy = cy[:, None, None] + g[None, :, None] * k
    sx = cx[:, None, None] + g[None, None, :] * k
    sy = np.broadcast_to(sy, (len(ink), S, S)); sx = np.broadcast_to(sx, (len(ink), S, S))
    return bilinear(ink, sy, sx)


def remove_thin(ink, keep_ratio=0.3):
    b = (ink > 0.5).astype(np.float32)
    keep = _max3(_max3(_min3(b)))
    out = ink * keep
    ok = out.sum((1, 2)) >= keep_ratio * ink.sum((1, 2))
    return np.where(ok[:, None, None], out, ink).astype(np.float32)


def _neighbors(b):
    p = np.pad(b, ((0, 0), (1, 1), (1, 1)))
    H, W = b.shape[1:]
    sl = lambda dy, dx: p[:, 1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
    return [sl(-1, 0), sl(-1, 1), sl(0, 1), sl(1, 1), sl(1, 0), sl(1, -1), sl(0, -1), sl(-1, -1)]


def thin(b, max_iter=30):
    b = b.astype(np.uint8).copy()
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            P = _neighbors(b)
            Bn = sum(P)
            seq = P + [P[0]]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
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
    sk = thin(P > 0.5).astype(np.float32)
    out = sk
    for _ in range(width):
        p = np.pad(out, ((0, 0), (1, 1), (1, 1)))
        out = np.maximum.reduce([out, p[:, :-2, 1:-1], p[:, 2:, 1:-1], p[:, 1:-1, :-2], p[:, 1:-1, 2:]])
    ok = sk.sum((1, 2)) >= 5
    return np.where(ok[:, None, None], out, P).astype(np.float32)


def preprocess(X, S=32, R=7.0, chunk=2000, robust=False, med=1, deskew=False, slant=False, aspect=0.0,
               dethin=False, stroke=0):
    X = np.asarray(X, np.float32).reshape(-1, 64, 64)
    out = []
    for s in range(0, len(X), chunk):
        out.append(prep_ink(1.0 - X[s:s + chunk], S, R, robust, med, deskew, slant, aspect, dethin, stroke))
    return np.concatenate(out, 0)


def prep_ink(ink, S=32, R=7.0, robust=False, med=1, deskew=False, slant=False, aspect=0.0, dethin=False, stroke=0):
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


def predict_proba(model, X, bs=32):
    P0 = preprocess(X, model["S"], model["R"], robust=model.get("robust", False), med=model.get("med", 1),
                    deskew=model.get("deskew", False), slant=model.get("slant", False), aspect=model.get("aspect", 0.0),
                    dethin=model.get("dethin", False), stroke=model.get("stroke", 0))
    models = model["members"] if "members" in model else [model]
    angles = model.get("tta", [0])
    out = 0
    for deg in angles:
        P = rotate(P0, deg)[..., None]
        for m in models:
            prm = {k: (v.astype(np.float32) if v.dtype == np.float16 else v) for k, v in m["params"].items()}
            z = np.concatenate([_forward(m["spec"], prm, P[s:s + bs]) for s in range(0, len(P), bs)], 0)
            z = z - z.max(1, keepdims=True); e = np.exp(z)
            out = out + e / e.sum(1, keepdims=True)
    return out / (len(models) * len(angles))


def predict(model, X):
    return np.argmax(predict_proba(model, X), axis=1).astype(np.int64)
