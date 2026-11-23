"""챌린지 2 제출7 — 제출6(후보 D)에서 near 배치에는 노이즈 보조 정보를 쓰지 않도록 바꾼 것.

[제출6 vs 제출7 차이]
- ★ predict_diag_variants 안, 제출5 방식으로 맞춘 최종 파라미터에서 퍼짐 배율 평균 c̄ = Σ π_k c_k 를 구해
  c̄ ≤ FAR_CBAR(1.2) 이면 (near 배치) 노이즈 보조 정보 없이 제출5 예측을 그대로 반환. far 배치는 제출6과 같음.
- 이유: 명세상 near 는 train 과 같은 분포라 노이즈 보조 정보의 이득이 없고, 실제 dev_near 에서 D 가 −0.33,
  무작위 300개 30회 −0.11, 서버 near 96.8 → 96.4. far 판별 기준 1.2 는 제출4 때 정한 값을 그대로 씀 (새로 튜닝 안 함).
- model.pkl 은 제출6과 같음.

(아래는 제출6 원래 머리말)
Challenge 2 research candidate D: original six-dimensional GMM + Gaussian auxiliary density.
Signal parameters remain unchanged. Auxiliary reference ratios use train X without labels.
The original loss-frequency condition failed; the user explicitly authorized exporting this candidate. Hidden-set improvement is not guaranteed.
"""
FAR_CBAR = 1.2    # ★ 제출7: 퍼짐 배율 평균이 이보다 크면 far 배치 (제출4와 같은 값)
"""챌린지 2 제출5 — full GMM (d0~d5) + test-time adaptation, 공분산 가정을 배치 안 5-fold 교차검증으로 선택.

model.pkl : {"dims": [6], "weights": [K], "means": [K, d], "covs": [K, d, d]}  (train X 로 학습한 source GMM, 제출1·2·3과 같음)
predict   :
  1. 들어온 X 를 5조각으로 나눠, 4조각으로 공분산 가정 4가지 각각의 EM 을 source 에서 출발해 돌리고
     나머지 1조각의 평균 로그우도(혼합 밀도)를 잰다. 5번 반복해 모든 점의 held-out 로그우도 평균이 가장 큰 가정을 고른다.
  2. 고른 가정으로 X 전체에 EM 을 다시 돌려 군집 확률 최대인 군집을 반환.
  수치 오류가 나면 그 가정은 후보에서 빠지고, 모두 실패하면 source 로 예측. numpy 만 사용.

공분산 가정 (M-step 에서 Σ_k 갱신 규칙, π_k·μ_k 는 모두 자유롭게 재추정)
  "scale" : Σ_k = c_k Σ0_k                     모양 = train, 크기만     ← 제출2
  "axis"  : Σ_k = V0_k diag(λ_k) V0_kᵀ         축 방향 = train, 축마다 크기
  "a0.5"  : Σ_k = 0.5·c_k Σ0_k + 0.5·S_k        scale 과 free 의 중간 (★ 제출5에서 추가)
  "free"  : Σ_k = S_k                           전부                     ← 제출1

[제출3 vs 제출5 차이]
- model.pkl 은 같다. 다른 건 "가정을 고르는 기준"과 후보에 a0.5 가 추가된 것.
- 제출3: BIC (−2·로그우도 + 파라미터 수·log N). 파라미터 수 벌점이 커서 거의 항상 scale.
- 제출5: 교차검증 로그우도. 실제로 안 본 점을 잘 설명하는 가정을 고름 → 군집 모양이 바뀐 배치에서는 a0.5 를 고름.
- 근거 (EXPERIMENTS #27, #28, far 600개, 제출3 대비):
  * 크기만 바뀐 shift (명세대로): scale 98% 선택, +0.03, 손해 확률 0.00
  * 모양까지 바뀐 shift: a0.5 100% 선택, +0.75 ~ +1.40
  * 크게 다른 shift (synthetic): −0.03, near: 0.00
"""

import numpy as np

REG = 1e-4        # 공분산 대각선에 더하는 값
W_FLOOR = 1e-3    # 군집 비율 하한 (군집이 사라지는 것 방지)
MAX_ITER = 200
TOL = 1e-6
COVS = ("scale", "axis", "a0.5", "free")   # 단순한 순서. 같은 점수면 앞쪽
N_FOLDS = 5
SEED = 0          # 조각 나누기 시드 (같은 입력이면 같은 결과)


def _log_gauss(X, mean, cov):
    d = X.shape[1]
    L = np.linalg.cholesky(cov)
    sol = np.linalg.solve(L, (X - mean).T)
    maha = np.sum(sol ** 2, axis=0)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (maha + logdet + d * np.log(2 * np.pi))


def _log_joint(Z, w, mu, S):
    return np.stack([np.log(w[k]) + _log_gauss(Z, mu[k], S[k]) for k in range(len(w))], axis=1)


def _lse(J):
    m = J.max(1, keepdims=True)
    return m.squeeze(1) + np.log(np.exp(J - m).sum(1))


def _fit(Z, w0, mu0, S0, cov):
    """source 에서 출발한 EM. 반환: 최종 (w, mu, S)"""
    N, d = Z.shape
    K = len(w0)
    w, mu, S = w0.copy(), mu0.copy(), S0.copy()
    inv0 = np.linalg.inv(S0)
    eig0 = [np.linalg.eigh(S0[k])[1] for k in range(K)]
    prev = -np.inf
    for _ in range(MAX_ITER):
        J = _log_joint(Z, w, mu, S)              # E-step
        L = _lse(J)
        ll = L.mean()
        if ll - prev < TOL:
            break
        prev = ll
        R = np.exp(J - L[:, None])
        Nk = R.sum(0)                            # M-step
        w = np.maximum(Nk / N, W_FLOOR)
        w = w / w.sum()
        mu = (R.T @ Z) / Nk[:, None]
        for k in range(K):
            diff = Z - mu[k]
            Sk = (R[:, k, None] * diff).T @ diff / Nk[k]     # 가중 표본공분산
            sc = (np.trace(inv0[k] @ Sk) / d) * S0[k]       # 모양 = train, 크기만
            if cov == "scale":
                S[k] = sc
            elif cov == "axis":
                V = eig0[k]
                S[k] = (V * np.einsum("ij,jk,ki->i", V.T, Sk, V)) @ V.T
            elif cov == "a0.5":                              # ★ 제출5에서 추가: scale 과 free 반반
                S[k] = 0.5 * sc + 0.5 * Sk
            else:
                S[k] = Sk
            S[k] = S[k] + REG * np.eye(d)
    return w, mu, S


def _choose_cov(Z, w0, mu0, S0):
    """★ 제출5에서 추가: 5-fold 교차검증 held-out 평균 로그우도가 가장 큰 가정."""
    N = len(Z)
    folds = np.array_split(np.random.default_rng(SEED).permutation(N), N_FOLDS)
    held = {c: [] for c in COVS}
    for f in folds:
        tr = np.setdiff1d(np.arange(N), f)
        for c in COVS:
            try:
                held[c].append(_lse(_log_joint(Z[f], *_fit(Z[tr], w0, mu0, S0, c))))
            except (np.linalg.LinAlgError, FloatingPointError, ValueError):
                held[c].append(np.full(len(f), -np.inf))
    score = {c: np.concatenate(held[c]).mean() for c in COVS}
    best = None
    for c in COVS:
        if np.isfinite(score[c]) and (best is None or score[c] > score[best]):
            best = c
    return best


def predict(model, X):
    Z = np.asarray(X, dtype=np.float64)[:, model["dims"]]
    w0 = np.asarray(model["weights"], dtype=np.float64)
    mu0 = np.asarray(model["means"], dtype=np.float64)
    S0 = np.asarray(model["covs"], dtype=np.float64)
    order = list(COVS)
    try:
        if len(Z) >= 10 * N_FOLDS:               # 너무 작은 배치는 조각이 작아 교차검증 생략 → scale 부터
            best = _choose_cov(Z, w0, mu0, S0)
            if best is not None:
                order = [best] + [c for c in COVS if c != best]
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        pass
    for cov in order:                            # 고른 가정, 실패하면 다음 가정
        try:
            J = _log_joint(Z, *_fit(Z, w0, mu0, S0, cov))
            if np.all(np.isfinite(J)):
                return np.argmax(J, axis=1).astype(np.int64)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            continue
    J = _log_joint(Z, w0, mu0, S0)               # 안전장치: source 그대로
    return np.argmax(J, axis=1).astype(np.int64)


"""NumPy-only conditional auxiliary model on frozen submission-5 signal fits.

No labels, datasets, paths or training libraries enter this inference kernel.
"""
import numpy as np


def pooled_noise(noise):
    if noise.shape[1]==0 or np.all(np.ptp(noise,axis=0)==0):
        return None
    mean=noise.mean(0);d=noise-mean;p=noise.shape[1]
    covariance=d.T@d/len(noise)
    scale=float(np.trace(covariance)/p)
    covariance+=1e-4*max(scale,np.finfo(float).tiny)*np.eye(p)
    chol=np.linalg.cholesky(covariance)
    return mean,chol,float(2*np.log(np.diag(chol)).sum()),p


def noise_distance(noise,stats):
    mean,chol,_,_=stats
    z=np.linalg.solve(chol,(noise-mean).T)
    return np.sum(z*z,axis=0)


def noise_log(q,stats,variance):
    _,_,logdet,p=stats
    return -.5*(q[:,None]/variance[None,:]+p*np.log(variance)[None,:]+logdet+p*np.log(2*np.pi))


def fit_variance(log_prior,q,p,variant,lse,diagnostics=False):
    k=log_prior.shape[1]
    variance=np.ones(k)
    history=[]
    for _ in range(1 if variant=='P' else 100):
        j=log_prior-.5*(q[:,None]/variance[None,:]+p*np.log(variance)[None,:])
        normalizer=lse(j)
        objective=float(normalizer.mean()-.5*(p+2)*np.sum(np.log(variance)+1/variance)/len(q))
        history.append(objective)
        if len(history)>1 and history[-1]-history[-2]<1e-7:
            break
        weights=np.exp(j-normalizer[:,None])
        mass=weights.sum(0)
        variance=(weights.T@q+p+2)/(p*mass+p+2)
    if diagnostics:
        j=log_prior-.5*(q[:,None]/variance[None,:]+p*np.log(variance)[None,:])
        history.append(float(lse(j).mean()-.5*(p+2)*np.sum(np.log(variance)+1/variance)/len(q)))
        return variance,history
    return variance


def predict_variants(model,x,signal,variants=('P','C'),diagnostics=False):
    x=np.asarray(x,float);dims=np.asarray(model['dims'],int)
    z=x[:,dims];others=np.setdiff1d(np.arange(x.shape[1]),dims);u=x[:,others]
    w0,mu0,s0=(np.asarray(model[k],float) for k in ('weights','means','covs'))
    if len(x)<50:
        pred=signal.predict(model,x)
        result=({'base':pred,**{v:pred.copy() for v in variants}},dict(base='small',**{v:'small' for v in variants}))
        return (*result,{v:dict(held_gain=0.,selected=False,reason='small') for v in variants}) if diagnostics else result
    folds=np.array_split(np.random.default_rng(0).permutation(len(x)),5)
    covariances=tuple(signal.COVS)
    fold_params=[];held={c:[] for c in covariances}
    for fold in folds:
        train=np.setdiff1d(np.arange(len(x)),fold);params={}
        for c in covariances:
            params[c]=signal._fit(z[train],w0,mu0,s0,c)
            held[c].append(signal._lse(signal._log_joint(z[fold],*params[c])))
        fold_params.append(params)
    # Same fold-concatenation and tie order as the original submission.
    best=max(covariances,key=lambda c:np.concatenate(held[c]).mean())
    fitted=signal._fit(z,w0,mu0,s0,best)
    joint=signal._log_joint(z,*fitted)
    base=np.argmax(joint,axis=1).astype(np.int64)
    predictions={'base':base};choices={'base':best};details={}
    total_stats=pooled_noise(u)
    if total_stats is None:
        result=({**predictions,**{v:base.copy() for v in variants}},{**choices,**{v:'constant_noise' for v in variants}})
        return (*result,{v:dict(held_gain=0.,selected=False,reason='constant_noise') for v in variants}) if diagnostics else result
    reference=np.empty(len(x));new={v:np.empty(len(x)) for v in variants}
    for fold,params in zip(folds,fold_params):
        train=np.setdiff1d(np.arange(len(x)),fold)
        stats=pooled_noise(u[train])
        if stats is None:
            for v in variants:new[v][fold]=-np.inf
            reference[fold]=0
            continue
        jtrain=signal._log_joint(z[train],*params[best]);jtest=signal._log_joint(z[fold],*params[best])
        prior=jtrain-signal._lse(jtrain)[:,None]
        qtrain=noise_distance(u[train],stats);qtest=noise_distance(u[fold],stats)
        reference[fold]=signal._lse(jtest)+noise_log(qtest,stats,np.ones(len(w0)))[:,0]
        for variant in variants:
            variance=fit_variance(prior,qtrain,stats[-1],variant,signal._lse)
            new[variant][fold]=signal._lse(jtest+noise_log(qtest,stats,variance))
    for variant in variants:
        difference=new[variant]-reference
        use=bool(np.isfinite(difference).all() and difference.mean()>2.58*difference.std(ddof=1)/np.sqrt(len(x)))
        if use:
            prior=joint-signal._lse(joint)[:,None]
            q=noise_distance(u,total_stats)
            variance=fit_variance(prior,q,total_stats[-1],variant,signal._lse)
            predictions[variant]=np.argmax(joint+noise_log(q,total_stats,variance),axis=1).astype(np.int64)
            choices[variant]=variant
        else:
            predictions[variant]=base.copy();choices[variant]=best
        details[variant]=dict(held_gain=float(difference.mean()),selected=use)
    return (predictions,choices,details) if diagnostics else (predictions,choices)


"""Gaussian source diagonal patterns with frozen signal fits; optional conditional-MAP override."""
import numpy as np


def whiten(noise,stats):
    return np.linalg.solve(stats[1],(noise-stats[0]).T).T


def attach_diag_ratio(model,train,signal):
    result=dict(model);dims=np.asarray(model['dims'],int);other=np.setdiff1d(np.arange(train.shape[1]),dims)
    x=np.asarray(train,float);stats=pooled_noise(x[:,other]);t=whiten(x[:,other],stats)
    j=signal._log_joint(x[:,dims],np.asarray(model['weights'],float),np.asarray(model['means'],float),np.asarray(model['covs'],float))
    r=np.exp(j-signal._lse(j)[:,None]);ratio=(r.T@(t*t)+3)/(r.sum(0)[:,None]+3)
    ratio/=np.asarray(model['weights'],float)@ratio
    result['noise_diag_ratio']=ratio.tolist()
    return result


def pattern(params,inv0,ratio,d):
    c=np.einsum('kij,kji->k',inv0,params[2])/d
    raw=np.maximum(c[:,None]*ratio,np.finfo(float).tiny)
    return raw/(params[0]@raw)


def log_variance(value,logpattern,weights):
    scaled=value*logpattern
    normalizer=np.log(np.sum(weights[:,:,None]*np.exp(scaled),axis=1))
    return scaled-normalizer[:,None,:]


def choose_lambda(joint,squared,logpattern,weights,lse):
    reference=lse(joint)-.5*squared.sum(1)
    def density(value):
        lv=log_variance(value,logpattern,weights)
        return lse(joint-.5*np.sum(squared[:,None,:]*np.exp(-lv)+lv,axis=2))
    def objective(value):return float(np.sum(density(value)-reference)+np.log1p(-value))
    grid=np.linspace(0,1-1e-8,11);values=[objective(t) for t in grid];i=int(np.argmax(values))
    lo=grid[max(i-1,0)];hi=grid[min(i+1,10)];g=(np.sqrt(5)-1)/2
    a=hi-g*(hi-lo);b=lo+g*(hi-lo);fa,fb=objective(a),objective(b)
    for _ in range(32):
        if fa>fb:hi=b;b=a;fb=fa;a=hi-g*(hi-lo);fa=objective(a)
        else:lo=a;a=b;fa=fb;b=lo+g*(hi-lo);fb=objective(b)
    score,value=max([(values[i],grid[i]),(fa,a),(fb,b),(0.,0.)],key=lambda x:x[0])
    if score<=1e-10:value=0.;score=0.
    return float(value),float(score),density


def predict_diag_variants(model,x,signal,variants=('D','E')):
    x=np.asarray(x,float);dims=np.asarray(model['dims'],int);other=np.setdiff1d(np.arange(x.shape[1]),dims)
    z=x[:,dims];u=x[:,other];statsfull=pooled_noise(u)
    if len(x)<50 or statsfull is None:
        base=signal.predict(model,x)
        return {'base':base,**{v:base.copy() for v in variants}},dict(base='fallback',**{v:'fallback' for v in variants}),{}
    w0,mu0,s0=(np.asarray(model[k],float) for k in ('weights','means','covs'))
    inv0=np.linalg.inv(s0);ratio=np.asarray(model['noise_diag_ratio'],float);p=u.shape[1]
    folds=np.array_split(np.random.default_rng(0).permutation(len(x)),5);covariances=tuple(signal.COVS)
    fits=[];held={c:[] for c in covariances}
    for fold in folds:
        train=np.setdiff1d(np.arange(len(x)),fold);current={}
        for c in covariances:
            current[c]=signal._fit(z[train],w0,mu0,s0,c)
            held[c].append(signal._lse(signal._log_joint(z[fold],*current[c])))
        fits.append(current)
    best=max(covariances,key=lambda c:np.concatenate(held[c]).mean());final=signal._fit(z,w0,mu0,s0,best)
    jfull=signal._log_joint(z,*final);base=np.argmax(jfull,axis=1).astype(np.int64)
    cbar=float(final[0]@(np.einsum('kij,kji->k',inv0,final[2])/len(dims)))   # ★ 제출7: near 배치면 제출5 그대로
    if cbar<=FAR_CBAR:
        return {'base':base,**{v:base.copy() for v in variants}},dict(base=best,**{v:'near' for v in variants}),{}
    jheld=np.empty((len(x),len(w0)));square=np.empty((len(x),p));lp=np.empty((len(x),len(w0),p));weight=np.empty((len(x),len(w0)))
    held_c=np.empty(len(x))
    for fold,current in zip(folds,fits):
        train=np.setdiff1d(np.arange(len(x)),fold);stats=pooled_noise(u[train])
        if stats is None:
            return {'base':base,**{v:base.copy() for v in variants}},dict(base=best,**{v:'fallback' for v in variants}),{}
        jtrain=signal._log_joint(z[train],*current[best]);jtest=signal._log_joint(z[fold],*current[best])
        jheld[fold]=jtest;square[fold]=whiten(u[fold],stats)**2
        lp[fold]=np.log(pattern(current[best],inv0,ratio,len(dims)));weight[fold]=current[best][0]
        logprior=jtrain-signal._lse(jtrain)[:,None]
        variance=fit_variance(logprior,noise_distance(u[train],stats),p,'C',signal._lse)
        held_c[fold]=signal._lse(jtest-.5*(square[fold].sum(1)[:,None]/variance+p*np.log(variance)))
    lam,objective,density=choose_lambda(jheld,square,lp,weight,signal._lse)
    held_d=density(lam);delta=held_c-held_d
    override=bool(np.isfinite(delta).all() and delta.mean()>max(2.58*delta.std(ddof=1)/np.sqrt(len(x)),1e-12))
    square_full=whiten(u,statsfull)**2;lpfull=np.log(pattern(final,inv0,ratio,len(dims)))
    lv=log_variance(lam,lpfull[None,:,:],final[0][None,:])[0]
    pred_d=base.copy() if lam==0 else np.argmax(jfull-.5*np.sum(square_full[:,None,:]*np.exp(-lv)+lv,axis=2),axis=1).astype(np.int64)
    if override:
        logprior=jfull-signal._lse(jfull)[:,None]
        variance=fit_variance(logprior,square_full.sum(1),p,'C',signal._lse)
        pred_e=np.argmax(jfull-.5*(square_full.sum(1)[:,None]/variance+p*np.log(variance)),axis=1).astype(np.int64)
    else:pred_e=pred_d.copy()
    predictions={'base':base};choices={'base':best};details={}
    for v in variants:
        predictions[v]=pred_d if v=='D' else pred_e
        choices[v]='conditional_C' if v=='E' and override else ('D' if lam>0 else best)
        details[v]=dict(lam=lam,map_objective=objective,conditional_override=bool(v=='E' and override),
                        held_conditional_gain=float(delta.mean()))
    return predictions,choices,details


# Preserve the original signal-only predictor for small/constant auxiliary inputs.
_baseline_predict = predict
class _FrozenSignal:
    COVS = COVS
    _fit = staticmethod(_fit)
    _log_joint = staticmethod(_log_joint)
    _lse = staticmethod(_lse)
    predict = staticmethod(_baseline_predict)

def predict(model, X):
    X = np.asarray(X)
    if len(X) == 0:
        return np.empty(0, dtype=np.int64)
    predictions, _, _ = predict_diag_variants(model, X, _FrozenSignal, ('D',))
    return predictions['D']
