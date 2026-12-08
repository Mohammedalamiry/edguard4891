"""Pure-numpy federated learning engine for the ExSA revision.

MLP d-128-64-C (ReLU, dropout 0.1), Adam local training, Integrated Gradients,
Byzantine attacks and robust aggregation rules.  No torch dependency, so it runs
in the Claude Science VM.  Everything is float32.
"""
import numpy as np
from scipy.stats import norm as _norm

H1, H2, DROP = 128, 64, 0.1


# ----------------------------------------------------------------------- model
class Shapes:
    def __init__(self, d, C):
        self.d, self.C = d, C
        self.shapes = [(d, H1), (H1,), (H1, H2), (H2,), (H2, C), (C,)]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.offs = np.cumsum([0] + self.sizes)
        self.P = int(self.offs[-1])

    def unpack(self, w):
        return [w[self.offs[i]:self.offs[i + 1]].reshape(s) for i, s in enumerate(self.shapes)]


def init_params(S, rng):
    """PyTorch nn.Linear default init: U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
    parts = []
    for (fi, fo) in [(S.d, H1), (H1, H2), (H2, S.C)]:
        b = 1.0 / np.sqrt(fi)
        parts += [rng.uniform(-b, b, fi * fo), rng.uniform(-b, b, fo)]
    return np.concatenate(parts).astype(np.float32)


def forward(S, w, X):
    W1, b1, W2, b2, W3, b3 = S.unpack(w)
    h1 = np.maximum(X @ W1 + b1, 0)
    h2 = np.maximum(h1 @ W2 + b2, 0)
    return h2 @ W3 + b3


def predict(S, w, X, bs=65536):
    out = np.empty(len(X), dtype=np.int64)
    for i in range(0, len(X), bs):
        out[i:i + bs] = forward(S, w, X[i:i + bs]).argmax(1)
    return out


def loss_grad(S, w, X, y, rng, drop=DROP):
    """Cross-entropy gradient with inverted dropout (training mode)."""
    W1, b1, W2, b2, W3, b3 = S.unpack(w)
    n = len(X)
    z1 = X @ W1 + b1
    a1 = np.maximum(z1, 0)
    m1 = (rng.random(a1.shape, dtype=np.float32) >= drop) / (1 - drop)
    a1d = a1 * m1
    z2 = a1d @ W2 + b2
    a2 = np.maximum(z2, 0)
    m2 = (rng.random(a2.shape, dtype=np.float32) >= drop) / (1 - drop)
    a2d = a2 * m2
    z3 = a2d @ W3 + b3
    z3 -= z3.max(1, keepdims=True)
    p = np.exp(z3)
    p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    g3 = p
    g3[np.arange(n), y] -= 1
    g3 /= n
    gW3 = a2d.T @ g3
    gb3 = g3.sum(0)
    ga2 = (g3 @ W3.T) * m2 * (z2 > 0)
    gW2 = a1d.T @ ga2
    gb2 = ga2.sum(0)
    ga1 = (ga2 @ W2.T) * m1 * (z1 > 0)
    gW1 = X.T @ ga1
    gb1 = ga1.sum(0)
    g = np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2, gW3.ravel(), gb3])
    return loss, g.astype(np.float32)


def local_train(S, w0, X, y, rng, epochs=1, bs=512, lr=1e-3):
    """Fresh Adam each round (as torch.optim.Adam created per round)."""
    w = w0.copy()
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    b1, b2, eps = 0.9, 0.999, 1e-8
    t = 0
    n = len(X)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            _, g = loss_grad(S, w, X[idx], y[idx], rng)
            t += 1
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            mh = m / (1 - b1 ** t)
            vh = v / (1 - b2 ** t)
            w -= lr * mh / (np.sqrt(vh) + eps)
    return w


# ------------------------------------------------------------- attributions
def input_grad(S, w, X, target):
    """d logit_target / d X (eval mode)."""
    W1, b1, W2, b2, W3, b3 = S.unpack(w)
    z1 = X @ W1 + b1
    a1 = np.maximum(z1, 0)
    z2 = a1 @ W2 + b2
    g = W3.T[target]                       # (n, H2)
    g = g * (z2 > 0)
    g = (g @ W2.T) * (z1 > 0)
    return g @ W1.T


def class_attr(S, w, Xr, yr, C, steps=16, method="ig"):
    """C x d matrix: L1-normalised mean |attribution| per class on a reference set.

    Rows for classes absent from (Xr, yr) are NaN.
    """
    d = Xr.shape[1]
    A = np.full((C, d), np.nan, dtype=np.float64)
    if method == "ig":
        alphas = (np.arange(1, steps + 1) / steps).astype(np.float32)
        Xs = (alphas[:, None, None] * Xr[None]).reshape(-1, d)
        ts = np.tile(yr, steps)
        G = input_grad(S, w, Xs, ts).reshape(steps, len(Xr), d).mean(0)
        att = np.abs(Xr * G)
    else:  # gradient x input
        att = np.abs(Xr * input_grad(S, w, Xr, yr))
    for c in range(C):
        ic = yr == c
        if ic.sum() == 0:
            continue
        r = att[ic].mean(0)
        A[c] = r / (r.sum() + 1e-12)
    return A


# ------------------------------------------------------------------ metrics
def metrics(y, p, C, benign=0):
    f1s = []
    for c in range(C):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        if tp + fn == 0:
            continue
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    b = y == benign
    rec = [float(np.mean(p[y == c] == c)) if np.any(y == c) else float("nan") for c in range(C)]
    return dict(rec=rec, f1=float(np.mean(f1s)), acc=float(np.mean(p == y)),
                far=float(np.mean(p[b] != benign)), dr=float(np.mean(p[~b] != benign)))


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# -------------------------------------------------------- aggregation rules
def agg_fedavg(U, n, **k):
    w = n / n.sum()
    return w @ U, np.ones(len(U), bool)


def agg_median(U, n, **k):
    return np.median(U, 0), np.ones(len(U), bool)


def agg_trimmed(U, n, beta=0.2, **k):
    K = len(U)
    t = int(np.floor(beta * K))
    s = np.sort(U, 0)
    return s[t:K - t].mean(0), np.ones(K, bool)


def _krum_scores(U, f):
    K = len(U)
    sq = (U * U).sum(1)
    D = sq[:, None] + sq[None] - 2 * U @ U.T
    np.fill_diagonal(D, np.inf)
    m = max(K - f - 2, 1)
    return np.sort(D, 1)[:, :m].sum(1)


def agg_multikrum(U, n, f=4, **k):
    K = len(U)
    sel = np.argsort(_krum_scores(U, f))[:max(K - f, 1)]
    keep = np.zeros(K, bool)
    keep[sel] = True
    return U[sel].mean(0), keep


def agg_bulyan(U, n, f=4, **k):
    K = len(U)
    theta = max(K - 2 * f, 1)
    idx = list(range(K))
    chosen = []
    for _ in range(theta):
        sub = U[idx]
        sc = _krum_scores(sub, f) if len(idx) > f + 2 else np.zeros(len(idx))
        j = idx[int(np.argmin(sc))]
        chosen.append(j)
        idx.remove(j)
    Sel = U[chosen]
    beta = max(theta - 2 * f, 1)
    med = np.median(Sel, 0)
    order = np.argsort(np.abs(Sel - med), 0)[:beta]
    agg = np.take_along_axis(Sel, order, 0).mean(0)
    keep = np.zeros(K, bool)
    keep[chosen] = True
    return agg, keep


def agg_geomed(U, n, iters=50, eps=1e-6, **k):
    z = np.median(U, 0)
    for _ in range(iters):
        d = np.linalg.norm(U - z, axis=1)
        wts = 1.0 / np.maximum(d, eps)
        z_new = wts @ U / wts.sum()
        if np.linalg.norm(z_new - z) < 1e-7 * (1 + np.linalg.norm(z)):
            z = z_new
            break
        z = z_new
    return z, np.ones(len(U), bool)


def agg_cclip(U, n, state=None, tau=None, iters=3, **k):
    """Centered clipping (Karimireddy et al., 2021), centre = previous aggregate."""
    v = state.get("prev", np.zeros(U.shape[1], np.float32))
    if tau is None:
        tau = float(np.median(np.linalg.norm(U - v, axis=1)))
    for _ in range(iters):
        d = U - v
        nr = np.linalg.norm(d, axis=1)
        sc = np.minimum(1.0, tau / np.maximum(nr, 1e-12))
        v = v + (d * sc[:, None]).mean(0)
    state["prev"] = v
    return v, np.ones(len(U), bool)


def agg_foolsgold(U, n, state=None, ids=None, **k):
    """FoolsGold (Fung et al., 2020) on accumulated update histories."""
    H = state.setdefault("hist", {})
    for i, u in zip(ids, U):
        H[i] = H.get(i, 0) + u
    Hm = np.stack([H[i] for i in ids])
    Hn = Hm / (np.linalg.norm(Hm, axis=1, keepdims=True) + 1e-12)
    cs = Hn @ Hn.T
    np.fill_diagonal(cs, -np.inf)
    mx = cs.max(1)
    K = len(U)
    cs2 = cs.copy()
    for i in range(K):
        for j in range(K):
            if i != j and mx[i] < mx[j]:
                cs2[i, j] = cs[i, j] * mx[i] / mx[j]
    np.fill_diagonal(cs2, -np.inf)
    wv = 1 - cs2.max(1)
    wv = np.clip(wv, 0, 1)
    if wv.max() > 0:
        wv = wv / wv.max()
    wv[wv == 1] = 0.99
    wv = np.log(wv / (1 - wv) + 1e-12) + 0.5
    wv = np.clip(np.nan_to_num(wv, neginf=0, posinf=1), 0, 1)
    if wv.sum() == 0:
        wv = np.ones(K)
    return (wv / wv.sum()) @ U, wv > 0


def agg_fltrust(U, n, server_update=None, **k):
    g0 = server_update
    g0n = np.linalg.norm(g0)
    ts = np.array([max(cos(u, g0), 0.0) for u in U])
    if ts.sum() == 0:
        return np.zeros_like(g0), ts > 0
    Un = U * (g0n / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12))
    return (ts / ts.sum()) @ Un, ts > 0


def _row_median_cos(A):
    """A: K x C x d attribution tensor (NaN rows allowed). Mean per-class cosine to the median row."""
    K, C, d = A.shape
    sc = np.zeros(K)
    cnt = np.zeros(K)
    for c in range(C):
        ok = ~np.isnan(A[:, c, 0])
        if ok.sum() < 3:
            continue
        med = np.median(A[ok, c], 0)
        for i in np.where(ok)[0]:
            sc[i] += cos(A[i, c], med)
            cnt[i] += 1
    return np.where(cnt > 0, sc / np.maximum(cnt, 1), 1.0)


def exsa_scores(U, A, lam=0.5):
    med = np.median(U, 0)
    u = np.array([cos(x, med) for x in U])
    a = _row_median_cos(A) if lam > 0 else np.zeros(len(U))
    s = lam * a + (1 - lam) * u
    return s, a, u


def robust_z(s):
    med = np.median(s)
    mad = 1.4826 * np.median(np.abs(s - med)) + 1e-9
    return (s - med) / mad


def agg_exsa(U, n, A=None, lam=0.5, kappa=1.5, clip=True, ncap=2.0, **k):
    """ExSA: explanation + update agreement, MAD filter, median-norm clipping, capped weights."""
    s, a, u = exsa_scores(U, A, lam)
    z = robust_z(s)
    keep = z >= -kappa
    if keep.sum() == 0:
        keep[:] = True
    Uk = U[keep]
    if clip:
        nr = np.linalg.norm(U, axis=1)
        tau = np.median(nr)
        Uk = Uk * np.minimum(1.0, tau / np.maximum(nr[keep], 1e-12))[:, None]
    nk = np.minimum(n[keep], ncap * np.median(n)) if ncap else n[keep]
    return (nk / nk.sum()) @ Uk, keep


def agg_xaiweight(U, n, A=None, temp=10.0, **k):
    """Gutti-style baseline: soft weights from explanation agreement, no removal."""
    a = _row_median_cos(A)
    wv = np.exp(temp * (a - a.max())) * n
    return (wv / wv.sum()) @ U, np.ones(len(U), bool)


def agg_sherpa(U, n, A=None, **k):
    """SHERPA-style baseline: 2-means on flattened attributions, keep the larger cluster."""
    K = len(U)
    F = np.nan_to_num(A.reshape(K, -1))
    rng = np.random.default_rng(0)
    c = F[rng.choice(K, 2, replace=False)]
    for _ in range(30):
        lab = np.argmin(((F[:, None] - c[None]) ** 2).sum(2), 1)
        newc = np.stack([F[lab == j].mean(0) if np.any(lab == j) else c[j] for j in range(2)])
        if np.allclose(newc, c):
            break
        c = newc
    big = np.argmax(np.bincount(lab, minlength=2))
    keep = lab == big
    return (n[keep] / n[keep].sum()) @ U[keep], keep


AGG = dict(fedavg=agg_fedavg, median=agg_median, trimmed=agg_trimmed, multikrum=agg_multikrum,
           bulyan=agg_bulyan, geomed=agg_geomed, cclip=agg_cclip, foolsgold=agg_foolsgold,
           fltrust=agg_fltrust, xaiweight=agg_xaiweight, sherpa=agg_sherpa, exsa=agg_exsa)


# ------------------------------------------------------------------ attacks
def lie_z(K, m):
    s = int(np.floor(K / 2 + 1)) - m
    return float(_norm.ppf((K - s) / K))


def minmax_vector(ref):
    """Shejwalkar & Houmansadr (2021) Min-Max with inverse-std perturbation."""
    mu = ref.mean(0)
    p = -ref.std(0)
    D = np.linalg.norm(ref[:, None] - ref[None], axis=2)
    dmax = D.max()
    lo, hi, g = 0.0, 50.0, 0.0
    for _ in range(40):
        mid = (lo + hi) / 2
        cand = mu + mid * p
        if np.linalg.norm(ref - cand, axis=1).max() <= dmax:
            g, lo = mid, mid
        else:
            hi = mid
    return mu + g * p


# ---------------------------------------------- class-wise shift test (ExSA v2)
def shift_outlyingness(A, Ag):
    """Per-class attribution shift D_kc = A_k[c] - A_g[c]; robust z of the L1 distance
    of D_kc to the coordinate-wise median shift.  Returns K x C matrix of z (NaN-safe)."""
    K, C, d = A.shape
    Z = np.zeros((K, C))
    for c in range(C):
        if np.isnan(Ag[c, 0]):
            continue
        D = A[:, c] - Ag[c]
        M = np.median(D, 0)
        dist = np.abs(D - M).sum(1)
        med = np.median(dist)
        mad = 1.4826 * np.median(np.abs(dist - med)) + 1e-12
        Z[:, c] = (dist - med) / mad
    return Z


def agg_exsa2(U, n, A=None, Ag=None, kappa_e=3.5, kappa=1.5, lam=0.5, clip=True, ncap=2.0,
              use_update=True, use_expl=True, **k):
    """ExSA (revised): a gateway is removed when ANY class row of its server-verified
    attribution shift is an outlier (robust z > kappa_e), or its update direction is an
    outlier (robust z of cosine-to-median < -kappa).  Kept updates are clipped to the median
    norm and averaged with capped data-size weights."""
    K = len(U)
    keep = np.ones(K, bool)
    if use_expl:
        Z = shift_outlyingness(A, Ag)
        keep &= Z.max(1) <= kappa_e
    if use_update:
        med = np.median(U, 0)
        u = np.array([cos(x, med) for x in U])
        keep &= robust_z(u) >= -kappa
    if keep.sum() == 0:
        keep[:] = True
    Uk = U[keep]
    if clip:
        nr = np.linalg.norm(U, axis=1)
        Uk = Uk * np.minimum(1.0, np.median(nr) / np.maximum(nr[keep], 1e-12))[:, None]
    nk = np.minimum(n[keep], ncap * np.median(n)) if ncap else n[keep]
    return (nk / nk.sum()) @ Uk, keep


def agg_refacc(U, n, R=None, kappa=1.5, clip=True, ncap=2.0, **k):
    """Control: same filter, but the signal is per-class recall on the server reference set
    (validation-style, no explanations). R: K x C recall matrix."""
    K, C = R.shape
    Z = np.zeros((K, C))
    for c in range(C):
        r = R[:, c]
        med = np.median(r)
        mad = 1.4826 * np.median(np.abs(r - med)) + 1e-3
        Z[:, c] = (r - med) / mad
    keep = Z.min(1) >= -3.5
    if keep.sum() == 0:
        keep[:] = True
    Uk = U[keep]
    if clip:
        nr = np.linalg.norm(U, axis=1)
        Uk = Uk * np.minimum(1.0, np.median(nr) / np.maximum(nr[keep], 1e-12))[:, None]
    nk = np.minimum(n[keep], ncap * np.median(n)) if ncap else n[keep]
    return (nk / nk.sum()) @ Uk, keep


AGG.update(exsa2=agg_exsa2, refacc=agg_refacc,
           exsa2_expl=lambda U, n, **k: agg_exsa2(U, n, **{**k, "use_update": False}),
           exsa2_upd=lambda U, n, **k: agg_exsa2(U, n, **{**k, "use_expl": False}))


# ------------------------------------------- ExSA final: class-wise drift evidence
def _cosm(a, b):
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)


_UNIQ = None   # indices of distinct submissions for the current round (set by expl_evidence)


def _rz(x):
    """Robust z across gateways (axis 0).  Median and MAD are taken over distinct
    submissions only, so that colluders sending identical updates cannot shrink the
    dispersion estimate and push honest gateways over the threshold."""
    ref = x if _UNIQ is None else x[_UNIQ]
    med = np.median(ref, 0, keepdims=True)
    mad = 1.4826 * np.median(np.abs(ref - med), 0, keepdims=True) + 1e-12
    return (x - med) / mad


def distinct_rows(A, tol=1e-9):
    K = len(A)
    F = np.nan_to_num(A.reshape(K, -1))
    keep = []
    for i in range(K):
        if all(np.abs(F[i] - F[j]).max() > tol for j in keep):
            keep.append(i)
    return np.array(keep)


def expl_evidence(A, Ag, return_detail=False, dedup=True):
    """Per-gateway explanation-drift evidence from server-verified attributions.

    A : K x C x d attributions of the candidate models on the reference set
    Ag: C x d attributions of the current global model
    Two class-wise statistics, each a robust z across gateways:
      (i) feature-mass gain  A_k[c,j] - Ag[c,j]      (which feature gained weight in which class)
     (ii) cross-class drift  cos(A_k[c], Ag[b]) - cos(Ag[c], Ag[b]), b != c
          (class c starts to be explained like class b)
    Evidence e_k = max over all entries of both; the arg-max names the class/feature/class pair.
    """
    global _UNIQ
    K, C, d = A.shape
    ok = ~np.isnan(Ag[:, 0])
    A = np.nan_to_num(A)
    Ag = np.nan_to_num(Ag)
    _UNIQ = distinct_rows(A) if dedup else None
    D = A - Ag
    fz = _rz(D)[:, ok]                                   # K x C' x d
    base = _cosm(Ag[:, None], Ag[None])                  # C x C
    G = np.stack([_cosm(A[:, c][:, None, :], Ag[None]) - base[c][None] for c in range(C)], 1)  # K,C,C
    gz = _rz(G)
    mask = np.ones((C, C), bool)
    np.fill_diagonal(mask, False)
    mask &= ok[:, None] & ok[None]
    gz = np.where(mask[None], gz, -np.inf)
    e = np.maximum(fz.reshape(K, -1).max(1), gz.reshape(K, -1).max(1))
    _UNIQ = None
    if not return_detail:
        return e
    return e, fz, gz


def agg_exsa3(U, n, A=None, Ag=None, state=None, tau=None, kappa=2.0, rho=0.7, clip=True,
              ncap=2.0, core="mean", use_expl=True, use_update=True, **k):
    K = len(U)
    keep = np.ones(K, bool)
    if use_expl:
        e = expl_evidence(A, Ag)
        r = state.get("rep")
        r = (1 - rho) * e if r is None else rho * r + (1 - rho) * e
        state["rep_next"] = r                           # committed by the caller after the round
        keep &= r <= tau
    if use_update:
        med = np.median(U, 0)
        u = np.array([cos(x, med) for x in U])
        keep &= robust_z(u) >= -kappa
    if keep.sum() < max(3, K // 2):                     # never drop below half (honest-majority assumption)
        order = np.argsort(state.get("rep_next", np.zeros(K)))
        keep[:] = False
        keep[order[:max(3, K // 2)]] = True
    nr = np.linalg.norm(U, axis=1)
    Uk = U[keep]
    if clip:
        Uk = Uk * np.minimum(1.0, np.median(nr) / np.maximum(nr[keep], 1e-12))[:, None]
    if core == "median":
        return np.median(Uk, 0), keep
    if core == "trimmed":
        return agg_trimmed(Uk, None, beta=0.1)[0], keep
    nk = np.minimum(n[keep], ncap * np.median(n)) if ncap else n[keep]
    return (nk / nk.sum()) @ Uk, keep


AGG.update(exsa3=agg_exsa3,
           exsa3m=lambda U, n, **k: agg_exsa3(U, n, **{**k, "core": "median"}),
           exsa3_expl=lambda U, n, **k: agg_exsa3(U, n, **{**k, "use_update": False}),
           exsa3_upd=lambda U, n, **k: agg_exsa3(U, n, **{**k, "use_expl": False}))
AGG.update(exsa3m_expl=lambda U, n, **k: agg_exsa3(U, n, **{**k, "core": "median", "use_update": False}),
           exsa3t_expl=lambda U, n, **k: agg_exsa3(U, n, **{**k, "core": "trimmed", "use_update": False}))


def agg_exsa_final(U, n, **k):
    """ExSA (final): server-verified class-wise explanation-drift evidence, EMA over rounds,
    threshold tau calibrated on attack-free runs, median-norm clipping, coordinate-wise median
    of the kept updates."""
    return agg_exsa3(U, n, **{**k, "core": k.get("core", "median"), "use_update": False})


AGG.update(exsa_v2=agg_exsa_final,
           exsa_v2_mean=lambda U, n, **k: agg_exsa3(U, n, **{**k, "core": "mean", "use_update": False}),
           exsa_v2_noema=lambda U, n, **k: agg_exsa_final(U, n, **{**k, "rho": 0.0}),
           clipmed=lambda U, n, **k: agg_exsa3(U, n, **{**k, "core": "median", "use_update": False, "use_expl": False}))


def refacc_evidence(R):
    """Largest per-class recall deficit on the reference set relative to the median gateway."""
    return (np.median(R, 0)[None] - R).max(1)


def agg_refacc2(U, n, R=None, state=None, tau_r=None, rho=0.7, **k):
    """Validation-based control with the same EMA / threshold / clipping / median machinery as
    ExSA, but the evidence is per-class recall on the server reference set (no explanations)."""
    K = len(U)
    e = refacc_evidence(R)
    r = state.get("rep")
    r = (1 - rho) * e if r is None else rho * r + (1 - rho) * e
    state["rep_next"] = r
    keep = r <= tau_r
    if keep.sum() < max(3, K // 2):
        keep[:] = False
        keep[np.argsort(r)[:max(3, K // 2)]] = True
    nr = np.linalg.norm(U, axis=1)
    Uk = U[keep] * np.minimum(1.0, np.median(nr) / np.maximum(nr[keep], 1e-12))[:, None]
    return np.median(Uk, 0), keep


AGG.update(refacc2=agg_refacc2)


def agg_sherpa_h(U, n, A=None, min_cluster_size=2, **k):
    """Closer re-implementation of SHERPA (Sandeepa et al., 2024): per-class HDBSCAN on the
    server-side attribution rows; +1 suspicion for HDBSCAN noise and for clients outside the
    largest cluster; exclude clients with suspicion >= the round mean (strictly greater when the
    mean is zero); FedAvg on the rest."""
    from sklearn.cluster import HDBSCAN
    K, C, d = A.shape
    sc = np.zeros(K)
    for c in range(C):
        X = A[:, c]
        if np.isnan(X[:, 0]).any():
            continue
        lab = HDBSCAN(min_cluster_size=min_cluster_size, copy=True).fit_predict(X)
        sc += lab == -1
        valid = lab[lab >= 0]
        if len(valid):
            big = np.bincount(valid).argmax()
            sc += (lab != big) & (lab >= 0)
    th = sc.mean()
    keep = sc < th if th > 0 else sc <= th
    if keep.sum() == 0:
        keep[:] = True
    return (n[keep] / n[keep].sum()) @ U[keep], keep


AGG.update(sherpa_h=agg_sherpa_h)


# ------------------------------------------------------------ added baselines
def agg_flame(U, n, noise_lambda=0.001, seed=0, **k):
    """FLAME (Nguyen et al., USENIX Sec 2022): HDBSCAN on pairwise cosine distances with
    min_cluster_size = K/2+1, keep the majority cluster, clip to the median norm of all updates,
    average, add Gaussian noise with sigma = lambda * clipping bound."""
    from sklearn.cluster import HDBSCAN
    K = len(U)
    Un = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)
    D = np.clip(1 - Un @ Un.T, 0, 2).astype(np.float64)
    lab = HDBSCAN(min_cluster_size=K // 2 + 1, min_samples=1, metric="precomputed", copy=True).fit_predict(D)
    if (lab >= 0).any():
        big = np.bincount(lab[lab >= 0]).argmax()
        keep = lab == big
    else:
        keep = np.ones(K, bool)
    nr = np.linalg.norm(U, axis=1)
    S = np.median(nr)
    Uk = U[keep] * np.minimum(1.0, S / np.maximum(nr[keep], 1e-12))[:, None]
    agg = Uk.mean(0)
    rng = np.random.default_rng(seed)
    return agg + rng.normal(0, noise_lambda * S, size=agg.shape).astype(np.float32), keep


def agg_dnc(U, n, f=4, niters=5, sub_dim=1000, c=1.0, seed=0, **k):
    """Divide-and-Conquer (Shejwalkar & Houmansadr, NDSS 2021): repeated random-coordinate
    SVD filtering; removes the c*f gateways with the largest projection on the top singular
    vector in each iteration; keeps gateways that survive every iteration."""
    K, P = U.shape
    rng = np.random.default_rng(seed)
    good = np.ones(K, bool)
    for _ in range(niters):
        idx = rng.choice(P, min(sub_dim, P), replace=False)
        X = U[:, idx].astype(np.float64)
        Xc = X - X.mean(0)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        s = (Xc @ vt[0]) ** 2
        bad = np.argsort(s)[-int(c * f):] if f > 0 else []
        g = np.ones(K, bool)
        g[bad] = False
        good &= g
    if good.sum() == 0:
        good[:] = True
    return U[good].mean(0), good


def agg_xaiweight_nn(U, n, A=None, temp=10.0, **k):
    """Explanation weighting without claimed record counts (equal base weights)."""
    a = _row_median_cos(A)
    wv = np.exp(temp * (a - a.max()))
    return (wv / wv.sum()) @ U, np.ones(len(U), bool)


def update_feature_attr(U, S):
    """Update-coordinate attribution baseline: per input feature, the L2 norm of the change
    of the first-layer weights leaving that feature (K x d)."""
    W1 = U[:, :S.offs[1]].reshape(len(U), S.d, H1)
    return np.linalg.norm(W1, axis=2)


AGG.update(flame=agg_flame, dnc=agg_dnc, xaiweight_nn=agg_xaiweight_nn)
