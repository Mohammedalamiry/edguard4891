"""One federated run: data split, clients, attacks, aggregation, metrics."""
import numpy as np
import fl

_DATA = {}


def load(name, path=None):
    if name not in _DATA:
        import os
        d = np.load(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", f"{name}.npz"))
        D = dict(Xtr=d["X_train"].astype(np.float32), ytr=d["y_train"].astype(np.int64),
                 Xte=d["X_test"].astype(np.float32), yte=d["y_test"].astype(np.int64),
                 classes=list(d["classes"]))
        D["C"] = len(D["classes"])
        # backdoor trigger: the three lowest-variance features that are not constant
        v = D["Xtr"].var(0)
        order = [i for i in np.argsort(v) if v[i] > 1e-3]
        D["trig"] = order[:3]
        _DATA[name] = D
    return _DATA[name]


def dirichlet(y, K, alpha, rng, min_size=50):
    C = y.max() + 1
    while True:
        parts = [[] for _ in range(K)]
        for c in range(C):
            ic = np.where(y == c)[0]
            rng.shuffle(ic)
            p = rng.dirichlet(alpha * np.ones(K))
            cuts = (np.cumsum(p) * len(ic)).astype(int)[:-1]
            for k, s in enumerate(np.split(ic, cuts)):
                parts[k] += s.tolist()
        if min(len(p) for p in parts) >= min_size:
            return [np.array(p) for p in parts]


def add_trigger(X, trig, val=3.0):
    X = X.copy()
    X[:, trig] = val
    return X


def run(dataset="cic", alpha=0.5, K=20, T=30, attack="none", frac=0.2, defense="fedavg", seed=0,
        kappa=1.5, kappa_e=3.5, tau=None, tau_r=None, rho=0.7, lam=0.5, attr="server", attr_method="ig", ref_per_class=32, eval_every=5,
        epochs=1, clip=True, ncap=2.0, sybil_mult=10.0, bkd_frac=0.5, path=None, log_scores=False, calib=False, dump=None, log_decisions=False,
        ref_noise=0.0, sleeper_period=3, log_expl_quality=False, eva_margin=0.95):
    D = load(dataset, path)
    C, S = D["C"], fl.Shapes(D["Xtr"].shape[1], D["C"])
    rng = np.random.default_rng(seed)
    Xtr, ytr = D["Xtr"], D["ytr"]

    # server reference set (also FLTrust root data), removed from the client pool
    ref_idx = []
    for c in range(C):
        ic = np.where(ytr == c)[0]
        ref_idx += rng.choice(ic, min(ref_per_class, len(ic) // 10), replace=False).tolist()
    ref_idx = np.array(ref_idx)
    Xr, yr = Xtr[ref_idx], ytr[ref_idx].copy()
    if ref_noise > 0:   # mislabel a share of the reference flows (separate RNG: same partition)
        nr_ = np.random.default_rng([seed, 4242])
        bad = nr_.choice(len(yr), int(round(ref_noise * len(yr))), replace=False)
        yr[bad] = (yr[bad] + nr_.integers(1, C, len(bad))) % C
    pool = np.setdiff1d(np.arange(len(ytr)), ref_idx)
    parts = [pool[p] for p in dirichlet(ytr[pool], K, alpha, rng)]
    n = np.array([len(p) for p in parts], dtype=np.float64)

    m = int(round(frac * K)) if attack != "none" else 0
    mal = set(rng.permutation(K)[:m].tolist())
    trig = D["trig"]
    benign = 0

    # local datasets with data-poisoning attacks applied once
    local = []
    for k in range(K):
        X, y = Xtr[parts[k]], ytr[parts[k]].copy()
        if k in mal:
            if attack in ("lf", "sybil", "adaptive", "sleeper", "eaevade"):
                y[y != benign] = benign
            elif attack == "tlf":
                y[y == 1] = benign
            elif attack == "bkd":
                atk = np.where(y != benign)[0]
                sel = rng.choice(atk, int(bkd_frac * len(atk)), replace=False) if len(atk) else atk
                X = np.concatenate([X, add_trigger(X[sel], trig)])
                y = np.concatenate([y, np.full(len(sel), benign)])
        local.append((X, y))
    n_claim = n.copy()
    if attack == "sybil":
        for k in mal:
            n_claim[k] *= sybil_mult

    w = fl.init_params(S, rng)
    state = {}
    hist = []
    rem_mal, rem_hon = [], []
    eval_rounds = set(range(eval_every - 1, T, eval_every)) | set(range(T - 5, T))
    for t in range(T):
        U = np.zeros((K, S.P), np.float32)
        Hon = {}
        for k in range(K):
            X, y = local[k]
            if attack == "sleeper" and k in mal and t % sleeper_period != 0:
                X, y = Xtr[parts[k]], ytr[parts[k]]          # dormant round: honest training
            crng = np.random.default_rng([seed, t, k])
            U[k] = fl.local_train(S, w, X, y, crng, epochs=epochs) - w
            if k in mal and attack in ("lie", "minmax", "sf1", "sf3", "adaptive", "eaevade"):
                Xh, yh = Xtr[parts[k]], ytr[parts[k]]
                Hon[k] = fl.local_train(S, w, Xh, yh, np.random.default_rng([seed, t, k, 7]),
                                        epochs=epochs) - w if attack in ("adaptive", "eaevade") else U[k].copy()
        malist = sorted(mal)
        if attack in ("sf1", "sf3"):
            s = 1.0 if attack == "sf1" else 3.0
            for k in malist:
                U[k] = -s * Hon[k]
        elif attack == "lie" and m > 0:
            R = np.stack([Hon[k] for k in malist])
            z = fl.lie_z(K, m)
            v = R.mean(0) - z * R.std(0)
            for k in malist:
                U[k] = v
        elif attack == "minmax" and m > 0:
            R = np.stack([Hon[k] for k in malist])
            v = fl.minmax_vector(R)
            for k in malist:
                U[k] = v

        # attributions
        A = None
        need_A = calib or defense in ("exsa", "xaiweight", "sherpa", "exsa2", "exsa2_expl", "exsa3", "exsa3m", "exsa3_expl", "exsa3_upd", "exsa3m_expl", "exsa3t_expl", "exsa_v2", "exsa_v2_mean", "exsa_v2_noema", "sherpa_h", "xaiweight_nn") or attack == "eaevade" or log_expl_quality
        def attr_of(Uk, k):
            if attr == "server":
                return fl.class_attr(S, w + Uk, Xr, yr, C, method=attr_method)
            # client-reported: own data, grouped by global prediction
            X, _ = local[k]
            sub = np.random.default_rng([seed, t, k, 3]).choice(len(X), min(512, len(X)), replace=False)
            Xs = X[sub]
            g = fl.predict(S, w, Xs)
            if k in mal and attack == "adaptive":
                return fl.class_attr(S, w, Xs, g, C, method=attr_method)   # forged: global model
            return fl.class_attr(S, w + Uk, Xs, g, C, method=attr_method)

        if need_A:
            A = np.stack([attr_of(U[k], k) for k in range(K)])

        Ag = fl.class_attr(S, w, Xr, yr, C, method=attr_method) if need_A else None

        # explanation-aware evasion: white-box attackers steer their update so that EDGuard's
        # evidence stays below the level that would push their reputation over tau
        if attack == "eaevade" and m > 0 and tau is not None:
            okc = [c for c in range(C) if not np.isnan(Ag[c, 0])]
            shadow = state.get("shadow_rep", np.zeros(K))
            kept_frac = []
            for k in malist:
                Dk = U[k] - Hon[k]
                brow = np.ones(S.d, np.float32); bcol = np.ones(C, np.float32); g = 1.0
                def cand():
                    W1, b1, W2, b2, W3, b3 = [p.copy() for p in S.unpack(Dk)]
                    W1 *= brow[:, None]; b1 *= g; W2 *= g; b2 *= g
                    W3 *= bcol[None, :]; b3 *= bcol
                    return Hon[k] + np.concatenate([W1.ravel(), b1, W2.ravel(), b2, W3.ravel(), b3]).astype(np.float32)
                emax = (eva_margin * tau - rho * shadow[k]) / (1 - rho)
                for it in range(40):
                    U[k] = cand()
                    A[k] = attr_of(U[k], k)
                    e, fz, gz = fl.expl_evidence(A, Ag, return_detail=True)
                    if e[k] <= emax:
                        break
                    fi = np.unravel_index(np.argmax(fz[k]), fz[k].shape)
                    gzk = np.where(np.isinf(gz[k]), -1e9, gz[k])
                    gi = np.unravel_index(np.argmax(gzk), gzk.shape)
                    if fz[k][fi] >= gzk[gi]:
                        brow[fi[1]] *= 0.5; bcol[okc[fi[0]]] *= 0.8
                    else:
                        bcol[gi[0]] *= 0.5; bcol[gi[1]] *= 0.8
                    if it % 10 == 9:
                        g *= 0.7
                kept_frac.append(float(np.linalg.norm(U[k] - Hon[k]) / (np.linalg.norm(Dk) + 1e-12)))
            e = fl.expl_evidence(A, Ag)
            state["shadow_rep"] = rho * shadow + (1 - rho) * e
            state.setdefault("eva_kept", []).append(float(np.mean(kept_frac)))

        if log_expl_quality:
            e, fz, gz = fl.expl_evidence(A, Ag, return_detail=True)
            okc = [c for c in range(C) if not np.isnan(Ag[c, 0])]
            Ax = np.stack([fl.class_attr(S, w + U[k], Xr, yr, C, method="gxi") for k in range(K)])
            Agx = fl.class_attr(S, w, Xr, yr, C, method="gxi")
            _, fzx, _ = fl.expl_evidence(Ax, Agx, return_detail=True)
            uz = fl._rz(fl.update_feature_attr(U, S))
            rec = []
            for k in range(K):
                fi = np.unravel_index(np.argmax(fz[k]), fz[k].shape)
                fx = np.unravel_index(np.argmax(fzx[k]), fzx[k].shape)
                rec.append(dict(k=k, mal=k in mal, ig=int(fi[1]), ig_cls=int(okc[fi[0]]), gxi=int(fx[1]),
                                upd=int(np.argmax(uz[k]))))
            state.setdefault("explq", []).append(rec)
        R = None
        if defense in ("refacc", "refacc2") or calib:
            R = np.zeros((K, C))
            for k in range(K):
                pr = fl.predict(S, w + U[k], Xr)
                R[k] = [np.mean(pr[yr == c] == c) for c in range(C)]
        kw = dict(A=A, Ag=Ag, R=R, kappa_e=kappa_e, tau=tau, tau_r=tau_r, rho=rho, lam=lam, kappa=kappa, clip=clip, ncap=ncap, f=max(m, 1) if m else 2,
                  state=state, ids=list(range(K)))
        if defense == "fltrust":
            kw["server_update"] = fl.local_train(S, w, Xr, yr, np.random.default_rng([seed, t, 99]),
                                                 epochs=10, bs=64) - w

        # score-aware adaptive attacker (omniscient): largest blend that survives the defence
        if attack == "adaptive" and m > 0:
            Ulf = {k: U[k].copy() for k in malist}
            chosen = 0.0
            for beta in (1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1):
                for k in malist:
                    U[k] = Hon[k] + beta * (Ulf[k] - Hon[k])
                if need_A:
                    for k in malist:
                        A[k] = attr_of(U[k], k)
                kw["A"] = A
                if R is not None:
                    for k in malist:
                        pr = fl.predict(S, w + U[k], Xr)
                        R[k] = [np.mean(pr[yr == c] == c) for c in range(C)]
                    kw["R"] = R
                st = {kk: (vv.copy() if isinstance(vv, np.ndarray) else vv) for kk, vv in state.items()}
                _, keep = fl.AGG[defense](U, n_claim, **{**kw, "state": st})
                if all(keep[k] for k in malist):
                    chosen = beta
                    break
            if chosen == 0.0:
                beta = 1.0
                for k in malist:
                    U[k] = Ulf[k]
                    if need_A:
                        A[k] = attr_of(U[k], k)
                    if R is not None:
                        pr = fl.predict(S, w + U[k], Xr)
                        R[k] = [np.mean(pr[yr == c] == c) for c in range(C)]
                kw["A"] = A
                kw["R"] = R
            state.setdefault("betas", []).append(chosen)

        if calib:
            Z = fl.shift_outlyingness(A, Ag)
            med = np.median(U, 0)
            zu = fl.robust_z(np.array([fl.cos(x, med) for x in U]))
            ZR = np.zeros((K, C))
            for c in range(C):
                r = R[:, c]; md = np.median(r)
                ZR[:, c] = (r - md) / (1.4826 * np.median(np.abs(r - md)) + 1e-3)
            if dump:
                state.setdefault("dump", []).append((A.astype(np.float32), Ag.astype(np.float32), R.astype(np.float32), zu))
            state.setdefault("calib", []).append(dict(ze=Z.max(1).tolist(), zu=zu.tolist(),
                                                      zr=ZR.min(1).tolist(), mal=malist))
        agg, keep = fl.AGG[defense](U, n_claim, **kw)
        if log_decisions and A is not None:
            e, fz, gz = fl.expl_evidence(A, Ag, return_detail=True)
            okc = [c for c in range(C) if not np.isnan(Ag[c, 0])]
            dec = []
            for k in range(K):
                fi = np.unravel_index(np.argmax(fz[k]), fz[k].shape)
                gi = np.unravel_index(np.argmax(np.where(np.isinf(gz[k]), -1e9, gz[k])), gz[k].shape)
                if fz[k][fi] >= gz[k][gi]:
                    why = ("feature", int(okc[fi[0]]), int(fi[1]), float(fz[k][fi]))
                else:
                    why = ("drift", int(gi[0]), int(gi[1]), float(gz[k][gi]))
                dec.append(dict(k=k, mal=k in mal, kept=bool(keep[k]), e=float(e[k]),
                                rep=float(state["rep_next"][k]) if "rep_next" in state else None, why=why))
            state.setdefault("decisions", []).append(dec)
        if "rep_next" in state:
            state["rep"] = state.pop("rep_next")
        w = w + agg.astype(np.float32)
        if m:
            rem_mal.append(float(np.mean([not keep[k] for k in malist])))
        rem_hon.append(float(np.mean([not keep[k] for k in range(K) if k not in mal])))

        if t in eval_rounds:
            p = fl.predict(S, w, D["Xte"])
            r = fl.metrics(D["yte"], p, C, benign)
            r["round"] = t
            if attack == "bkd":
                atk = D["yte"] != benign
                pt = fl.predict(S, w, add_trigger(D["Xte"][atk], trig))
                r["asr"] = float(np.mean(pt == benign))
            if log_scores and A is not None:
                s, a, u = fl.exsa_scores(U, A, lam)
                r["scores"] = dict(s=s.tolist(), a=a.tolist(), u=u.tolist(), mal=malist)
            hist.append(r)
    if dump:
        dd = state["dump"]
        np.savez_compressed(dump, A=np.stack([x[0] for x in dd]), Ag=np.stack([x[1] for x in dd]),
                            R=np.stack([x[2] for x in dd]), zu=np.stack([x[3] for x in dd]),
                            mal=np.array(sorted(mal)), n=n)
    last = [h for h in hist if h["round"] >= T - 5]
    out = dict(final={k: float(np.mean([h[k] for h in last])) for k in last[0]
                      if k not in ("round", "scores", "rec")},
               rec_last=np.nanmean([h["rec"] for h in last], 0).tolist(),
               hist=hist, rem_mal=float(np.mean(rem_mal)) if rem_mal else None,
               client_hist=[np.bincount(ytr[p], minlength=C).tolist() for p in parts], mal=sorted(mal),
               rem_hon=float(np.mean(rem_hon)), betas=state.get("betas"), calib=state.get("calib"), decisions=state.get("decisions"),
               eva_kept=state.get("eva_kept"), explq=state.get("explq"), trig=list(map(int, trig)))
    return out
