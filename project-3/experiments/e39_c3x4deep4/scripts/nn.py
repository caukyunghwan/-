"""NumPy만으로 구현한 CNN (순전파·역전파·AdamW). 텐서는 NHWC.

spec 예: [("conv",32),("bn",),("relu",),("pool",),("flat",),("drop",0.3),("fc",256),("relu",),("fc",30)]
params 는 dict, 키는 f"{i}_W" 처럼 층 번호를 붙인다. BN 이동평균은 f"{i}_rm", f"{i}_rv".

구조 한눈에
  - 모델 = 층 목록(spec). 각 층은 ("종류", 설정값) 튜플.
  - forward: 층을 앞에서부터 차례로 계산. 학습 때는 역전파에 필요한 값을 cache 에 저장.
  - backward: 층을 뒤에서부터 거꾸로, 연쇄법칙(chain rule)으로 기울기를 계산.
      dout = "이 층의 출력에 대한 손실의 기울기" 를 받아서
      → 이 층 파라미터의 기울기(g) 를 구하고
      → "이 층의 입력에 대한 기울기" 로 바꿔 앞 층에 넘긴다.
  - NHWC: [장수, 세로, 가로, 채널] 순서.
  - 검증: scripts/gradcheck.py 로 수치 미분과 비교 (상대오차 약 1e-10).
"""
import numpy as np

BN_MOM = 0.9    # BN 이동평균 모멘텀: 새 값 = 0.9·이전 + 0.1·이번 배치
BN_EPS = 1e-5   # BN 분산이 0 일 때 나누기 방지


def init_params(spec, in_shape, rng, dtype=np.float32):
    """in_shape = (H,W,C). He 초기화.

    He 초기화: 가중치를 표준편차 sqrt(2 / 입력 개수) 인 정규분포로 뽑는다.
    ReLU 를 거쳐도 층마다 신호 크기가 비슷하게 유지돼, 깊은 망에서도 학습이 시작된다.
    층을 따라가며 출력 크기(H, W, C 또는 D)를 계산해 다음 층 가중치 크기를 정한다.
    """
    p = {}
    H, W, C = in_shape
    D = None     # 펼친 뒤(완전연결 층)의 벡터 길이
    for i, layer in enumerate(spec):
        t = layer[0]
        if t == "conv":
            F = layer[1]                                   # 출력 채널 수 (필터 개수)
            # 3×3 합성곱 = 입력 9·C 개 값에 대한 선형결합 → 가중치 [9·C, F]
            p[f"{i}_W"] = (rng.standard_normal((C * 9, F)) * np.sqrt(2.0 / (C * 9))).astype(dtype)
            p[f"{i}_b"] = np.zeros(F, dtype)
            C = F
        elif t == "bn":
            n = C if D is None else D
            p[f"{i}_g"] = np.ones(n, dtype); p[f"{i}_b"] = np.zeros(n, dtype)    # 학습되는 배율 γ, 이동 β
            p[f"{i}_rm"] = np.zeros(n, dtype); p[f"{i}_rv"] = np.ones(n, dtype)  # 예측용 이동평균 (학습 안 됨)
        elif t == "pool":
            H //= 2; W //= 2
        elif t == "gap":
            D = C
        elif t == "flat":
            D = H * W * C
        elif t == "fc":
            F = layer[1]
            p[f"{i}_W"] = (rng.standard_normal((D, F)) * np.sqrt(2.0 / D)).astype(dtype)
            p[f"{i}_b"] = np.zeros(F, dtype)
            D = F
    return p


def _im2col(x):
    """[N,H,W,C] -> [N*H*W, 9*C], 열 순서는 (kh, kw, C).

    im2col: 합성곱을 행렬곱 한 번으로 바꾸는 요령.
      출력 픽셀 하나 = 입력의 3×3 이웃(9칸 × C채널)과 필터의 내적.
      → 모든 출력 픽셀의 3×3 이웃을 한 줄씩 펼쳐 [픽셀 수, 9·C] 행렬로 만들면
        합성곱 = (이 행렬) @ (가중치 [9·C, F]).
    구현: 패딩 1을 두른 뒤, 9방향으로 한 칸씩 민 조각 9개를 채널 방향으로 이어붙인다 (빠름).
    """
    N, H, W, C = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))   # 패딩 1 → 출력 크기가 입력과 같음
    cols = np.concatenate([xp[:, a:a + H, b:b + W, :] for a in range(3) for b in range(3)], axis=-1)
    return cols.reshape(N * H * W, 9 * C)


def forward(spec, p, x, train=False, rng=None, cache=None):
    """x [N,H,W,C] -> logits [N,K]. train=True 이면 BN 배치통계·드롭아웃 사용, cache 에 기록."""
    for i, layer in enumerate(spec):
        t = layer[0]
        if t == "conv":
            N, H, W, C = x.shape
            cols = _im2col(x)
            out = cols @ p[f"{i}_W"] + p[f"{i}_b"]
            if cache is not None: cache[i] = (cols, x.shape)      # 역전파 때 가중치 기울기에 필요
            x = out.reshape(N, H, W, -1)
        elif t == "bn":
            # 배치 정규화: 채널마다 평균 0·분산 1로 맞춘 뒤 γ 배·β 이동.
            #   학습: 이번 배치의 평균·분산 사용 / 예측: 학습 중 쌓은 이동평균 사용
            ax = tuple(range(x.ndim - 1))          # 채널을 뺀 나머지 축 (N,H,W 또는 N)
            if train:  # 배치 통계. 이동평균 갱신은 update_bn 에서 (스레드 안전)
                mu = x.mean(ax); var = x.var(ax)
                if cache is not None: cache[f"stat{i}"] = (mu, var)
            else:
                mu = p[f"{i}_rm"]; var = p[f"{i}_rv"]
            inv = 1.0 / np.sqrt(var + BN_EPS)
            xh = (x - mu) * inv                     # 정규화된 값 x̂
            if cache is not None: cache[i] = (xh, inv)
            x = xh * p[f"{i}_g"] + p[f"{i}_b"]
        elif t == "relu":
            if cache is not None: cache[i] = x > 0  # 양수였던 자리만 기울기가 통과
            x = np.maximum(x, 0)
        elif t == "pool":
            # 2×2 최대 풀링: 2×2 칸마다 가장 큰 값만 남김 → 크기 절반, 작은 위치 변화에 둔감
            N, H, W, C = x.shape
            xr = x.reshape(N, H // 2, 2, W // 2, 2, C)
            m = xr.max(axis=(2, 4))
            if cache is not None: cache[i] = (xr == m[:, :, None, :, None, :])  # 최대값이었던 자리 표시
            x = m
        elif t == "mix":
            # (2026-12-13 #56) MixStyle: 학습 때만, layer[1] 확률로 이미지마다 채널별 평균·표준편차(= 글씨 "스타일")를
            #   같은 조각 안 다른 이미지의 것과 무작위 비율 λ~U(0,1) 로 섞음 → 처음 보는 폰트 스타일에 덜 민감하게.
            #   평균·표준편차는 상수로 취급(기울기 안 흘림, 원 논문과 같음) → 역전파는 배율 (σ_mix/σ) 만 곱하면 됨.
            #   예측 때는 아무것도 안 함 (submission.py 는 모르는 층을 건너뜀).
            if train and float(rng.random()) < layer[1]:
                N = x.shape[0]
                mu = x.mean(axis=(1, 2), keepdims=True); sig = np.sqrt(x.var(axis=(1, 2), keepdims=True) + 1e-6)
                perm = rng.random(N).argsort()
                lam = rng.random((N, 1, 1, 1)).astype(x.dtype)
                mu2 = lam * mu + (1 - lam) * mu[perm]; sig2 = lam * sig + (1 - lam) * sig[perm]
                scale = sig2 / sig
                if cache is not None: cache[i] = scale
                x = (x - mu) * scale + mu2
        elif t == "gap":
            if cache is not None: cache[i] = x.shape
            x = x.mean(axis=(1, 2))
        elif t == "flat":
            if cache is not None: cache[i] = x.shape
            x = x.reshape(len(x), -1)
        elif t == "drop":
            # 드롭아웃: 학습 때만 일부 값을 0 으로 끄고, 남은 값은 1/(1-p) 배로 키워 기대값을 맞춤.
            # 특정 뉴런에 기대지 못하게 해서 과적합을 줄인다. 예측 때는 아무것도 안 함.
            if train:
                keep = (rng.random(x.shape) >= layer[1]).astype(x.dtype) / (1 - layer[1])
                if cache is not None: cache[i] = keep
                x = x * keep
        elif t == "fc":
            if cache is not None: cache[i] = x
            x = x @ p[f"{i}_W"] + p[f"{i}_b"]
    return x


def backward(spec, p, cache, dout):
    """dout = dL/dlogits. 반환: grads dict.

    층을 뒤에서부터 돌며 연쇄법칙을 적용한다. 각 층에서:
      파라미터 기울기 = (forward 때 저장한 입력) 과 dout 의 조합
      앞 층으로 넘길 기울기 = dout 을 이 층의 연산을 거꾸로 통과시킨 것
    """
    g = {}
    for i in range(len(spec) - 1, -1, -1):
        t = spec[i][0]
        if t == "fc":
            # y = x W + b  →  dW = xᵀ·dy,  db = Σ dy,  dx = dy·Wᵀ
            x = cache[i]
            g[f"{i}_W"] = x.T @ dout; g[f"{i}_b"] = dout.sum(0)
            dout = dout @ p[f"{i}_W"].T
        elif t == "drop":
            if i in cache: dout = dout * cache[i]       # 꺼졌던 자리는 기울기도 0
        elif t == "mix":
            if i in cache: dout = dout * cache[i]       # (#56) 평균·표준편차를 상수로 보면 x → (x-μ)·s + μ2 의 미분은 s
        elif t == "flat":
            dout = dout.reshape(cache[i])
        elif t == "gap":
            N, H, W, C = cache[i]
            dout = np.broadcast_to(dout[:, None, None, :] / (H * W), (N, H, W, C)).copy()
        elif t == "pool":
            # 최대값이었던 자리에만 기울기를 돌려주고 나머지는 0
            mask = cache[i]
            dout = (mask * dout[:, :, None, :, None, :])
            N, h, _, w, _, C = dout.shape
            dout = dout.reshape(N, h * 2, w * 2, C)
        elif t == "relu":
            dout = dout * cache[i]
        elif t == "bn":
            # y = γ·x̂ + β,  x̂ = (x - μ)/σ  (μ, σ 도 x 로 계산되므로 x 에 대한 미분이 조금 복잡)
            #   dγ = Σ dy·x̂,  dβ = Σ dy
            #   dx̂ = dy·γ
            #   dx = (1/σ)/M · ( M·dx̂ - Σ dx̂ - x̂·Σ(dx̂·x̂) )     (M = 평균에 쓴 값의 개수)
            xh, inv = cache[i]
            ax = tuple(range(dout.ndim - 1))
            M = dout.size // dout.shape[-1]
            g[f"{i}_g"] = (dout * xh).sum(ax); g[f"{i}_b"] = dout.sum(ax)
            dxh = dout * p[f"{i}_g"]
            dout = inv / M * (M * dxh - dxh.sum(ax) - xh * (dxh * xh).sum(ax))
        elif t == "conv":
            # 합성곱 = im2col 행렬 @ W 이므로 fc 와 같은 식:
            #   dW = colsᵀ·dy,  dcols = dy·Wᵀ
            # dcols 는 "펼친 3×3 이웃" 에 대한 기울기 → 원래 이미지 자리로 되돌려 더한다 (col2im).
            cols, (N, H, W, C) = cache[i]
            d2 = dout.reshape(-1, dout.shape[-1])
            g[f"{i}_W"] = cols.T @ d2; g[f"{i}_b"] = d2.sum(0)
            if i == 0:
                break  # 입력 기울기는 필요 없음
            dcols = (d2 @ p[f"{i}_W"].T).reshape(N, H, W, 9, C)
            dxp = np.zeros((N, H + 2, W + 2, C), dout.dtype)
            for a in range(3):
                for b in range(3):
                    dxp[:, a:a + H, b:b + W, :] += dcols[..., 3 * a + b, :]   # 9방향 조각을 제자리에 더함
            dout = dxp[:, 1:-1, 1:-1, :]                                      # 패딩 부분은 버림
    return g


def update_bn(spec, p, caches):
    """여러 샤드의 배치 통계 평균으로 BN 이동평균 갱신.

    학습은 배치 128장을 스레드 8개 × 16장(샤드)으로 나눠 계산한다.
    각 스레드가 p 를 동시에 고치면 충돌하므로, forward 에서는 통계만 cache 에 적고
    여기서 8개 샤드의 평균으로 한 번에 이동평균을 갱신한다.
    """
    for i, layer in enumerate(spec):
        if layer[0] == "bn":
            mu = np.mean([c[f"stat{i}"][0] for c in caches], 0)
            var = np.mean([c[f"stat{i}"][1] for c in caches], 0)
            p[f"{i}_rm"] = (BN_MOM * p[f"{i}_rm"] + (1 - BN_MOM) * mu).astype(p[f"{i}_rm"].dtype)
            p[f"{i}_rv"] = (BN_MOM * p[f"{i}_rv"] + (1 - BN_MOM) * var).astype(p[f"{i}_rv"].dtype)


def softmax_ce(logits, y, smooth=0.0):
    """소프트맥스 + 교차엔트로피 손실, 라벨 스무딩 포함. 반환: (손실, dL/dlogits).

    - 소프트맥스: p = exp(z) / Σ exp(z). 최대값을 빼고 계산해 exp 가 넘치지 않게 함.
    - 라벨 스무딩: 정답 확률 목표를 1 대신 (1 - smooth) + smooth/K, 나머지 클래스에 smooth/K 씩.
      모델이 100% 확신하도록 몰아가지 않게 해서 과신(과적합)을 줄인다. 최종 모델 smooth = 0.1.
    - 소프트맥스와 교차엔트로피를 합쳐 미분하면 기울기가 깔끔하게 (p - 목표) / N 이 된다.
    """
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z); pr = e / e.sum(1, keepdims=True)
    N, K = pr.shape
    T = np.full((N, K), smooth / K, pr.dtype); T[np.arange(N), y] += 1 - smooth   # 목표 분포
    loss = -(T * np.log(pr + 1e-12)).sum() / N
    return loss, (pr - T) / N


class AdamW:
    """AdamW 최적화.

    Adam: 기울기의 이동평균 m(방향)과 기울기 제곱의 이동평균 v(크기)를 쌓아,
          파라미터마다 m / sqrt(v) 만큼 움직인다 → 기울기 크기가 제각각이어도 보폭이 고르다.
          초반에는 m, v 가 0 쪽으로 치우쳐 있어 1 - β^t 로 나눠 보정한다.
    W(weight decay 분리): 가중치를 조금씩 0 쪽으로 당기는 항(wd·W)을 Adam 보정 뒤에 따로 더한다.
          가중치 행렬(_W)에만 적용하고 편향·BN 에는 적용하지 않는다.
    BN 이동평균(_rm, _rv)은 학습 대상이 아니므로 제외.
    """
    def __init__(self, p, lr=1e-3, b1=0.9, b2=0.999, wd=5e-4):
        self.lr, self.b1, self.b2, self.wd = lr, b1, b2, wd
        self.m = {k: np.zeros_like(v) for k, v in p.items() if not k.endswith(("_rm", "_rv"))}
        self.v = {k: np.zeros_like(v) for k in self.m for v in [p[k]]}
        self.t = 0

    def step(self, p, g):
        self.t += 1
        c1 = 1 - self.b1 ** self.t; c2 = 1 - self.b2 ** self.t     # 초반 치우침 보정값
        for k, gk in g.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * gk
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * gk * gk
            upd = (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + 1e-8)
            if k.endswith("_W"):
                upd = upd + self.wd * p[k]
            p[k] = (p[k] - self.lr * upd).astype(p[k].dtype)
