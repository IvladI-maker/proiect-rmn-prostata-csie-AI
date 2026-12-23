#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Separarea matematică a proceselor inflamatorii și a leziunilor prostatice
suspecte (BPH / cancer) în imagistica RMN multiparametrică, folosind
descompuneri de rang redus, SVD și metode tensoriale.

Cod însoțitor al documentului teoretic (Proiect_Teorie.pdf).

Rulare:   python unmixing_prostata.py            (experiment complet)
          python unmixing_prostata.py --quick    (verificare rapidă)
Dependențe: numpy, scipy, matplotlib.
"""
import argparse
import json
import os
import time

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment, nnls
from scipy.stats import rankdata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# Configurare generală
# --------------------------------------------------------------------------
H = W = 96
K = 4
NAMES = ["Țesut normal", "BPH", "Cancer", "Inflamație"]
BVALS = np.array([0.0, 100.0, 500.0, 1000.0, 1500.0])          # s/mm^2
TIMES = np.arange(0.0, 301.0, 15.0)                            # s (21 puncte)
F = 1 + len(BVALS) + len(TIMES)                                # 27 canale
IDX_T2 = [0]
IDX_DWI = list(range(1, 1 + len(BVALS)))
IDX_DCE = list(range(1 + len(BVALS), F))
OKABE = ["#0072B2", "#E69F00", "#D55E00", "#009E73"]           # normal,BPH,cancer,inflam
RANKS_TRUE = [1, 3, 2, 3]                                      # rangul spațial al hărților

# parametri tisulari (valori de tip literatură, scalate arbitrar; vezi PDF)
T2 = [1.00, 0.60, 0.35, 0.55]
S0 = [1.00, 0.95, 1.00, 1.10]
ADC = np.array([1.70, 1.25, 0.75, 0.95]) * 1e-3                # mm^2/s
DCE_S0 = [1.00, 0.90, 0.85, 1.00]
DCE_A = [0.50, 1.00, 2.00, 1.60]
DCE_ALPHA = [0.020, 0.015, 0.050, 0.045]
DCE_BETA = [0.0005, 0.0, 0.0045, 0.0008]


# --------------------------------------------------------------------------
# 1. Fantomul
# --------------------------------------------------------------------------
def _g(n, c, s):
    x = np.arange(n)
    return np.exp(-0.5 * ((x - c) / s) ** 2)


def signatures():
    """Matricea semnăturilor C_true (F x K): coloana k = vectorul de canale al țesutului k."""
    C = np.zeros((F, K))
    for k in range(K):
        C[0, k] = T2[k]
        C[IDX_DWI, k] = S0[k] * np.exp(-BVALS * ADC[k])
        E = DCE_A[k] * (1 - np.exp(-DCE_ALPHA[k] * TIMES)) * np.exp(-DCE_BETA[k] * TIMES)
        C[IDX_DCE, k] = DCE_S0[k] * (1 + E)
    return C


def make_factors():
    """Factorii spațiali (A_k: H x L_k, B_k: W x L_k) ai hărților de abundență
    S_k = A_k B_k^T  -> hărți nenegative de rang spațial L_k (fantom 'ideal')."""
    env_y = np.exp(-(np.abs(np.arange(H) - 47.5) / 23.0) ** 4)
    env_x = np.exp(-(np.abs(np.arange(W) - 47.5) / 29.0) ** 4)
    spec = {
        1: [(42, 38, 8, 7, 1.0), (40, 54, 7, 8, 0.9), (50, 46, 6, 9, 0.8)],   # BPH
        2: [(64, 58, 5, 6, 1.0), (58, 64, 6, 4, 0.8)],                       # cancer
        3: [(52, 54, 7, 9, 0.9), (62, 62, 6, 7, 0.7), (50, 34, 7, 6, 0.8)],  # inflamație
    }
    A, B = [env_y[:, None]], [env_x[:, None]]
    for k in (1, 2, 3):
        A.append(np.stack([a * _g(H, cy, sy) for (cy, cx, sy, sx, a) in spec[k]], 1))
        B.append(np.stack([_g(W, cx, sx) for (cy, cx, sy, sx, a) in spec[k]], 1))
    return A, B


def make_phantom(pv=False):
    A, B = make_factors()
    maps = np.stack([A[k] @ B[k].T for k in range(K)], -1)       # (H,W,K)
    if pv:   # variantă „volum parțial”: țesutul normal = anvelopă - leziuni (rang mare!)
        env = maps[..., 0]
        les = np.clip(maps[..., 1:].sum(-1), 0, None)
        maps[..., 0] = np.clip(env - 0.8 * les, 0, None)
    C = signatures()
    X = np.einsum("hwk,fk->hwf", maps, C)
    gland = maps[..., 0] > 0.5 if not pv else (A[0] @ B[0].T) > 0.5
    return X, maps, C, gland


def add_rician(X, gland, snr, rng):
    """Zgomot Rician: M = sqrt((s+n1)^2 + n2^2), n_i ~ N(0, sigma^2).
    SNR = media semnalului curat în glandă / sigma."""
    sigma = X[gland].mean() / snr
    n1 = rng.normal(0, sigma, X.shape)
    n2 = rng.normal(0, sigma, X.shape)
    return np.sqrt((X + n1) ** 2 + n2 ** 2), sigma


def rician_correct(M):
    """Estimează sigma din colțuri (fundal, unde semnalul ~ 0) și corectează
    biasul E[M^2] = s^2 + 2 sigma^2."""
    c = 10
    patch = np.concatenate([M[:c, :c].ravel(), M[:c, -c:].ravel(),
                            M[-c:, :c].ravel(), M[-c:, -c:].ravel()])
    sig = np.sqrt(np.mean(patch ** 2) / 2.0)
    return np.sqrt(np.clip(M ** 2 - 2 * sig ** 2, 0, None)), sig


# --------------------------------------------------------------------------
# 2. Metode
# --------------------------------------------------------------------------
def svd_trunc(Xm, k):
    U, s, Vt = np.linalg.svd(Xm, full_matrices=False)
    return U[:, :k] * s[:k], Vt[:k].T, s            # S (P,k), C (F,k), sing. values


def gavish_donoho_rank(s, P, Fdim, sigma):
    """Pragul optim (Gavish & Donoho 2014) pentru valori singulare, sigma cunoscut."""
    n, m = max(P, Fdim), min(P, Fdim)
    beta = m / n
    lam = np.sqrt(2 * (beta + 1) + 8 * beta / ((beta + 1) + np.sqrt(beta ** 2 + 14 * beta + 1)))
    tau = lam * np.sqrt(n) * sigma
    return int(np.sum(s > tau)), tau


def nndsvd(X, k):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    Wm = np.zeros((X.shape[0], k))
    Hm = np.zeros((X.shape[1], k))
    Wm[:, 0] = np.sqrt(s[0]) * np.abs(U[:, 0])
    Hm[:, 0] = np.sqrt(s[0]) * np.abs(Vt[0])
    for j in range(1, k):
        u, v = U[:, j], Vt[j]
        up, un = np.maximum(u, 0), np.maximum(-u, 0)
        vp, vn = np.maximum(v, 0), np.maximum(-v, 0)
        mp = np.linalg.norm(up) * np.linalg.norm(vp)
        mn = np.linalg.norm(un) * np.linalg.norm(vn)
        if mp >= mn:
            uu, vv, mm = up, vp, mp
        else:
            uu, vv, mm = un, vn, mn
        nu, nv = np.linalg.norm(uu) + 1e-16, np.linalg.norm(vv) + 1e-16
        sc = np.sqrt(s[j] * mm)
        Wm[:, j] = sc * uu / nu
        Hm[:, j] = sc * vv / nv
    avg = X.mean()
    Wm[Wm < 1e-9] = avg * 0.01
    Hm[Hm < 1e-9] = avg * 0.01
    return Wm, Hm


def nmf_hals(Xm, k, n_iter=400, init="nndsvd", rng=None):
    """NMF Xm ≈ S C^T cu HALS (Cichocki & Phan, 2009)."""
    if init == "nndsvd":
        S, C = nndsvd(Xm, k)
    else:
        sc = np.sqrt(Xm.mean() / k)
        S = rng.random((Xm.shape[0], k)) * sc
        C = rng.random((Xm.shape[1], k)) * sc
    eps = 1e-12
    for _ in range(n_iter):
        CtC, XC = C.T @ C, Xm @ C
        for j in range(k):
            S[:, j] = np.maximum(eps, S[:, j] + (XC[:, j] - S @ CtC[:, j]) / (CtC[j, j] + eps))
        StS, XtS = S.T @ S, Xm.T @ S
        for j in range(k):
            C[:, j] = np.maximum(eps, C[:, j] + (XtS[:, j] - C @ StS[:, j]) / (StS[j, j] + eps))
    nrm = np.linalg.norm(C, axis=0)
    C, S = C / nrm, S * nrm
    return S, C, np.linalg.norm(Xm - S @ C.T)


def nmf_best(Xm, k, rng, n_rand=3, n_iter=400):
    best = nmf_hals(Xm, k, n_iter)
    for _ in range(n_rand):
        r = nmf_hals(Xm, k, n_iter, init="rand", rng=rng)
        if r[2] < best[2]:
            best = r
    return best


def khatri_rao(A, B):
    return (A[:, None, :] * B[None, :, :]).reshape(-1, A.shape[1])


def btd_ll1(X, ranks, n_starts=8, n_iter=300, rng=None, init_maps=None, tol=1e-10):
    """Descompunere în blocuri de tip (L_k, L_k, 1) (De Lathauwer, 2008):
            X ≈ sum_k (A_k B_k^T) ∘ c_k ,   c_k >= 0,
    prin ALS: pașii pentru A și B sunt probleme de cele mai mici pătrate exacte,
    pasul pentru C este NNLS exact (deci reziduul scade monoton).
    Returnează (S (P,K), C (F,K), reziduu, factori)."""
    Hh, Ww, Ff = X.shape
    Kk = len(ranks)
    R = int(sum(ranks))
    blk = np.repeat(np.arange(Kk), ranks)                  # blocul fiecărei coloane
    E = np.zeros((Kk, R))
    E[blk, np.arange(R)] = 1.0
    X1 = X.reshape(Hh, Ww * Ff)
    X2 = X.transpose(1, 0, 2).reshape(Ww, Hh * Ff)
    Xm = X.reshape(Hh * Ww, Ff)

    def run(A, B, C):
        prev = np.inf
        res = np.inf
        for _ in range(n_iter):
            Ce = C[:, blk]
            G = (B.T @ B) * (Ce.T @ Ce)
            A = np.linalg.solve(G + 1e-12 * np.eye(R), (X1 @ khatri_rao(B, Ce)).T).T
            G = (A.T @ A) * (Ce.T @ Ce)
            B = np.linalg.solve(G + 1e-12 * np.eye(R), (X2 @ khatri_rao(A, Ce)).T).T
            na = np.linalg.norm(A, axis=0) + 1e-16
            A, B = A / na, B * na
            S = khatri_rao(A, B) @ E.T                      # (P,K)
            Gs = S.T @ S + 1e-12 * np.eye(Kk)
            Rm = np.linalg.cholesky(Gs).T
            rhs = S.T @ Xm
            for f in range(Ff):
                C[f] = nnls(Rm, solve_triangular(Rm.T, rhs[:, f], lower=True))[0]
            nc = np.linalg.norm(C, axis=0) + 1e-16
            C = C / nc
            B = B * nc[blk]
            S = khatri_rao(A, B) @ E.T
            res = np.linalg.norm(Xm - S @ C.T)
            if abs(prev - res) < tol * (res + 1e-16):
                break
            prev = res
        return A, B, C, res

    best = None
    starts = []
    if init_maps is not None:                              # inițializare din NMF
        S0m, C0 = init_maps
        A0, B0 = [], []
        for k in range(Kk):
            u, s, vt = np.linalg.svd(S0m[:, k].reshape(Hh, Ww), full_matrices=False)
            L = ranks[k]
            A0.append(u[:, :L])
            B0.append(vt[:L].T * s[:L])
        starts.append((np.concatenate(A0, 1), np.concatenate(B0, 1), C0.copy()))
    for _ in range(n_starts):
        starts.append((rng.random((Hh, R)), rng.random((Ww, R)), rng.random((Ff, Kk))))
    for A, B, C in starts:
        out = run(A, B, C)
        if best is None or out[3] < best[3]:
            best = out
    A, B, C, res = best
    S = khatri_rao(A, B) @ E.T
    return S, C, res, (A, B, blk)


# --------------------------------------------------------------------------
# 3. Evaluare
# --------------------------------------------------------------------------
def auc_score(score, label):
    r = rankdata(score)
    n1 = label.sum()
    n0 = label.size - n1
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def adc_map(Xc):
    """ADC voxel-cu-voxel prin regresie liniară ponderată a log S(b) (ponderi S^2)."""
    Sb = np.clip(Xc[..., IDX_DWI], 1e-3, None)
    y = np.log(Sb)
    w = Sb ** 2
    b = BVALS[None, None, :]
    sw = w.sum(-1)
    sb = (w * b).sum(-1)
    sbb = (w * b * b).sum(-1)
    sy = (w * y).sum(-1)
    sby = (w * b * y).sum(-1)
    den = sw * sbb - sb ** 2 + 1e-30
    slope = (sw * sby - sb * sy) / den
    return -slope                                          # mm^2/s


def sig_adc(c):
    """ADC dintr-o semnătură estimată (fit log-liniar pe canalele DWI)."""
    y = np.log(np.clip(c[IDX_DWI], 1e-6, None))
    return -np.polyfit(BVALS, y, 1)[0]


def match(S_est, S_ref):
    """Asociere Hungarian după |corelație| între hărți."""
    k = S_est.shape[1]
    cm = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            a, b = S_est[:, i], S_ref[:, j]
            if a.std() < 1e-14 or b.std() < 1e-14:
                cm[i, j] = 0
            else:
                cm[i, j] = abs(np.corrcoef(a, b)[0, 1])
    ri, ci = linear_sum_assignment(-cm)
    perm = np.zeros(k, int)
    perm[ci] = ri
    return perm, cm


def best_dice_map(score, gland, truth_mask):
    best = 0.0
    sc = score[gland]
    for t in np.quantile(sc, np.linspace(0.5, 0.995, 80)):
        m = (score > t) & gland
        d = 2 * (m & truth_mask).sum() / (m.sum() + truth_mask.sum() + 1e-12)
        best = max(best, d)
    return best


def evaluate(S_est, C_est, C_true_n, maps_scaled, gland, signed=False):
    """Metrici pentru o metodă. S_est (P,K) hărți estimate."""
    out = {}
    perm, cm = match(S_est, maps_scaled.reshape(-1, K))
    Se = S_est[:, perm]
    out["corr"] = float(np.mean([cm[perm[j], j] for j in range(K)]))
    out["corr_k"] = [float(cm[perm[j], j]) for j in range(K)]
    if not signed:
        Ce = C_est[:, perm]
        Ce = Ce / np.linalg.norm(Ce, axis=0)
        Se = Se * np.linalg.norm(C_est[:, perm], axis=0)
        out["nrmse"] = float(np.linalg.norm(Se - maps_scaled.reshape(-1, K)) /
                             np.linalg.norm(maps_scaled.reshape(-1, K)))
        out["sam"] = float(np.mean(np.degrees(np.arccos(np.clip(np.sum(Ce * C_true_n, 0), -1, 1)))))
    q = maps_scaled
    qc, qi = q[..., 2], q[..., 3]
    R = (qc > 0.25 * qc.max()) | (qi > 0.25 * qi.max())
    y = (qc > qi)[R]
    truth_mask = qc > 0.5 * qc.max()
    Sm = Se.reshape(H, W, K)
    if signed:
        best_auc, best_dice = 0.5, 0.0
        for j in range(K):
            a = auc_score(Sm[..., j][R], y)
            best_auc = max(best_auc, a, 1 - a)
            for sgn in (1, -1):
                best_dice = max(best_dice, best_dice_map(sgn * Sm[..., j], gland, truth_mask))
        out["auc"], out["dice"] = float(best_auc), float(best_dice)
    else:
        sc = Sm[..., 2] / (Sm[..., 2] + Sm[..., 3] + 1e-12)
        out["auc"] = float(auc_score(sc[R], y))
        est_mask = Sm[..., 2] > 0.5 * Sm[..., 2].max()
        out["dice"] = float(2 * (est_mask & truth_mask).sum() / (est_mask.sum() + truth_mask.sum()))
    out["_Se"] = Se
    return out


def baseline_clinical(Xc, maps_scaled, gland):
    """ADC și T2 (un singur parametru) - baseline clinic."""
    qc, qi = maps_scaled[..., 2], maps_scaled[..., 3]
    R = (qc > 0.25 * qc.max()) | (qi > 0.25 * qi.max())
    y = (qc > qi)[R]
    truth_mask = qc > 0.5 * qc.max()
    adc = adc_map(Xc)
    t2 = Xc[..., 0]
    out = {"ADC": {"auc": float(auc_score(-adc[R], y)),
                   "dice": float(best_dice_map(-adc, gland, truth_mask))},
           "T2": {"auc": float(auc_score(-t2[R], y)),
                  "dice": float(best_dice_map(-t2, gland, truth_mask))}}
    return out, adc, R, y


def run_all(X, maps, C_true, gland, snr, seed, ranks, n_starts, k_fit=K, with_btd=True):
    rng = np.random.default_rng(seed)
    if snr is None:
        Xc, sig = X.copy(), 0.0
    else:
        M, _ = add_rician(X, gland, snr, rng)
        Xc, sig = rician_correct(M)
    Xm = Xc.reshape(-1, F)
    C_true_n = C_true / np.linalg.norm(C_true, axis=0)
    maps_scaled = maps * np.linalg.norm(C_true, axis=0)[None, None, :]
    res = {}
    base, adc, R, y = baseline_clinical(Xc, maps_scaled, gland)
    res["ADC"], res["T2"] = base["ADC"], base["T2"]
    S, C, sv = svd_trunc(Xm, k_fit)
    res["SVD"] = evaluate(S, C, C_true_n, maps_scaled, gland, signed=True)
    res["SVD"]["sv"] = sv.tolist()
    if sig > 0:
        res["SVD"]["k_est"] = gavish_donoho_rank(sv, Xm.shape[0], F, sig)[0]
    t0 = time.time()
    Sn, Cn, rn = nmf_best(Xm, k_fit, rng)
    res["NMF"] = evaluate(Sn, Cn, C_true_n, maps_scaled, gland)
    res["NMF"]["res"] = float(rn)
    res["NMF"]["t"] = time.time() - t0
    if with_btd:
        t0 = time.time()
        Sb, Cb, rb, _ = btd_ll1(Xc, ranks, n_starts=n_starts, rng=rng, init_maps=(Sn, Cn))
        res["BTD"] = evaluate(Sb, Cb, C_true_n, maps_scaled, gland)
        res["BTD"]["res"] = float(rb)
        res["BTD"]["t"] = time.time() - t0
        res["_C_btd"] = Cb
    res["_Xc"], res["_adc"] = Xc, adc
    res["_R"], res["_y"] = R, y
    res["sigma"] = float(sig)
    return res


# --------------------------------------------------------------------------
# 4. Figuri
# --------------------------------------------------------------------------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight"})


def fig_phantom(maps, C_true, X, outdir):
    fig, ax = plt.subplots(2, 4, figsize=(11, 5.2))
    for k in range(K):
        ax[0, k].imshow(maps[..., k], cmap="magma", vmin=0, vmax=1)
        ax[0, k].set_title(f"Hartă adevărată: {NAMES[k]}")
        ax[0, k].axis("off")
    adc_true = adc_map(X)
    ax[1, 0].imshow(X[..., 0], cmap="gray"); ax[1, 0].set_title("Canal T2W"); ax[1, 0].axis("off")
    im = ax[1, 1].imshow(np.where(X[..., 0] > 0.02, adc_true * 1e3, np.nan), cmap="viridis", vmin=0.6, vmax=1.8)
    ax[1, 1].set_title("ADC [$10^{-3}$ mm²/s] (curat)"); ax[1, 1].axis("off")
    plt.colorbar(im, ax=ax[1, 1], fraction=0.046)
    ax[1, 2].imshow(X[..., IDX_DCE[-1]], cmap="gray"); ax[1, 2].set_title("Cadru DCE (t = 300 s)"); ax[1, 2].axis("off")
    for k in range(K):
        ax[1, 3].plot(TIMES, C_true[IDX_DCE, k] / C_true[IDX_DCE[0], k], color=OKABE[k], lw=2)
        ax[1, 3].text(TIMES[-1] + 4, C_true[IDX_DCE[-1], k] / C_true[IDX_DCE[0], k], NAMES[k],
                      color=OKABE[k], va="center", fontsize=8)
    ax[1, 3].set_xlim(0, 400); ax[1, 3].set_xlabel("t [s]"); ax[1, 3].set_title("Curbe DCE (semnal relativ)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig1_fantom.png")); plt.close(fig)


def fig_spectra(Xc, sv, outdir):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    ax[0].semilogy(range(1, 13), sv[:12], "o-", color=OKABE[0])
    ax[0].axvline(K + 0.5, ls="--", color="gray")
    ax[0].set_xlabel("index $i$"); ax[0].set_ylabel("$\\sigma_i$")
    ax[0].set_title("Valori singulare, matricea desfășurată")
    for m, (title, mat) in enumerate([("mod 1 (linii)", Xc.reshape(H, -1)),
                                       ("mod 2 (coloane)", Xc.transpose(1, 0, 2).reshape(W, -1))]):
        s = np.linalg.svd(mat, compute_uv=False)
        ax[1].semilogy(range(1, 21), s[:20], "o-", label=title, color=OKABE[m * 2])
    ax[1].axvline(sum(RANKS_TRUE) + 0.5, ls="--", color="gray")
    ax[1].legend(frameon=False); ax[1].set_xlabel("index"); ax[1].set_title("HOSVD: valori singulare mod 1, 2")
    ax[2].semilogy(range(1, 11), np.linalg.svd(Xc.reshape(-1, F), compute_uv=False)[:10], "o-", color=OKABE[3])
    ax[2].axvline(K + 0.5, ls="--", color="gray"); ax[2].set_title("HOSVD: mod 3 (canale)")
    ax[2].set_xlabel("index")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig2_spectre.png")); plt.close(fig)


def fig_maps(maps_scaled, res, outdir):
    rows = [("Adevăr", maps_scaled.reshape(-1, K)),
            ("SVD (PC 1–4)", None),
            ("NMF", res["NMF"]["_Se"]),
            ("BTD-(L,L,1)", res["BTD"]["_Se"])]
    fig, ax = plt.subplots(4, K, figsize=(9, 9))
    for r, (name, M) in enumerate(rows):
        for k in range(K):
            if name.startswith("SVD"):
                img = res["SVD"]["_Se"][:, k].reshape(H, W)
                ax[r, k].imshow(img, cmap="RdBu_r", vmin=-np.abs(img).max(), vmax=np.abs(img).max())
                ax[r, k].set_title(f"PC → {NAMES[k]}" if r == 1 else "")
            else:
                img = M[:, k].reshape(H, W)
                ax[r, k].imshow(img, cmap="magma", vmin=0, vmax=maps_scaled[..., k].max())
                if r == 0:
                    ax[r, k].set_title(NAMES[k])
            ax[r, k].axis("off")
            if k == 0:
                ax[r, k].text(-0.08, 0.5, name, transform=ax[r, k].transAxes, rotation=90,
                              va="center", ha="right", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig3_harti.png")); plt.close(fig)


def fig_signatures(C_true, res, outdir):
    Cb = res["_C_btd"]
    Ct = C_true / np.linalg.norm(C_true, axis=0)
    cm = np.abs(Ct.T @ (Cb / np.linalg.norm(Cb, axis=0)))
    ri, ci = linear_sum_assignment(-cm.T)
    perm = np.zeros(K, int); perm[ci] = ri
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for k in range(K):
        ce = Cb[:, perm[k]]; ce = ce / np.linalg.norm(ce)
        ax[0].plot(BVALS, ce[IDX_DWI], "o--", color=OKABE[k]); ax[0].plot(BVALS, Ct[IDX_DWI, k], "-", color=OKABE[k])
        ax[1].plot(TIMES, ce[IDX_DCE], "o--", color=OKABE[k], ms=3); ax[1].plot(TIMES, Ct[IDX_DCE, k], "-", color=OKABE[k])
    ax[0].set_xlabel("b [s/mm²]"); ax[0].set_title("Semnătură DWI"); ax[1].set_xlabel("t [s]"); ax[1].set_title("Semnătură DCE")
    ce_t2 = [Cb[0, perm[k]] / np.linalg.norm(Cb[:, perm[k]]) for k in range(K)]
    ax[2].bar(np.arange(K) - 0.18, Ct[0], 0.36, color=OKABE, alpha=0.9, label="adevărat")
    ax[2].bar(np.arange(K) + 0.18, ce_t2, 0.36, color=OKABE, alpha=0.45, hatch="//", label="BTD")
    ax[2].set_xticks(range(K)); ax[2].set_xticklabels(["N", "BPH", "Ca", "Inf"]); ax[2].set_title("Componenta T2W (normată)")
    ax[0].plot([], [], "k-", label="adevărat"); ax[0].plot([], [], "k--o", label="BTD"); ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig4_semnaturi.png")); plt.close(fig)
    return perm


def roc(score, y):
    o = np.argsort(-score)
    yy = y[o]
    tpr = np.concatenate([[0], np.cumsum(yy) / yy.sum()])
    fpr = np.concatenate([[0], np.cumsum(~yy) / (~yy).sum()])
    return fpr, tpr


def fig_discrimination(res, outdir):
    R, y = res["_R"], res["_y"]
    adc = res["_adc"][R] * 1e3
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    bins = np.linspace(0.5, 1.5, 40)
    ax[0].hist(adc[y], bins, alpha=0.7, color=OKABE[2], label="dominant cancer")
    ax[0].hist(adc[~y], bins, alpha=0.7, color=OKABE[3], label="dominant inflamație")
    ax[0].set_xlabel("ADC [$10^{-3}$ mm²/s]"); ax[0].set_ylabel("nr. voxeli"); ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("Suprapunerea ADC în regiunea ambiguă")
    Sb = res["BTD"]["_Se"].reshape(H, W, K)
    sc = (Sb[..., 2] / (Sb[..., 2] + Sb[..., 3] + 1e-12))[R]
    ax[1].hist(sc[y], np.linspace(0, 1, 40), alpha=0.7, color=OKABE[2])
    ax[1].hist(sc[~y], np.linspace(0, 1, 40), alpha=0.7, color=OKABE[3])
    ax[1].set_xlabel("scor BTD $\\hat s_{cancer}/(\\hat s_{cancer}+\\hat s_{infl})$"); ax[1].set_title("Scor după separare BTD")
    for name, score, col in [("ADC", -res["_adc"][R], "#777777"), ("T2", -res["_Xc"][..., 0][R], "#aaaaaa"),
                             ("NMF", (res["NMF"]["_Se"].reshape(H, W, K)[..., 2] /
                                      (res["NMF"]["_Se"].reshape(H, W, K)[..., 2] + res["NMF"]["_Se"].reshape(H, W, K)[..., 3] + 1e-12))[R], OKABE[1]),
                             ("BTD", sc, OKABE[0])]:
        fpr, tpr = roc(score, y)
        ax[2].plot(fpr, tpr, color=col, lw=2, label=f"{name}  AUC={auc_score(score, y):.3f}")
    ax[2].plot([0, 1], [0, 1], ":", color="gray"); ax[2].legend(frameon=False, fontsize=8, loc="lower right")
    ax[2].set_xlabel("1 − specificitate"); ax[2].set_ylabel("sensibilitate"); ax[2].set_title("ROC: cancer vs. inflamație")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig5_discriminare.png")); plt.close(fig)


def fig_snr(agg, snrs, outdir):
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.2))
    spec = [("corr", "Corelația hărților"), ("sam", "Unghi spectral [°]"), ("auc", "AUC cancer vs. inflamație"), ("dice", "Dice (cancer)")]
    cols = {"SVD": "#999999", "NMF": OKABE[1], "BTD": OKABE[0], "ADC": OKABE[2], "T2": OKABE[3]}
    for a, (key, title) in zip(ax, spec):
        for m in ["SVD", "NMF", "BTD", "ADC", "T2"]:
            vals = [(agg[s][m].get(key)) for s in snrs]
            if vals[0] is None:
                continue
            mu = np.array([v[0] for v in vals]); sd = np.array([v[1] for v in vals])
            a.errorbar(snrs, mu, sd, marker="o", ms=4, capsize=2, color=cols[m], label=m, lw=1.6)
        a.set_xscale("log"); a.set_xticks(snrs); a.set_xticklabels([str(s) for s in snrs])
        a.set_xlabel("SNR"); a.set_title(title)
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig6_snr.png")); plt.close(fig)


# --------------------------------------------------------------------------
# 5. Program principal
# --------------------------------------------------------------------------
def mean_sd(vals):
    v = np.array(vals, float)
    return float(v.mean()), float(v.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="rezultate")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    n_rep = 3 if args.quick else 10
    n_starts = 4 if args.quick else 8
    snrs = [10, 15, 20, 30, 50]
    results = {"config": {"H": H, "W": W, "F": F, "K": K, "ranks_true": RANKS_TRUE, "n_rep": n_rep,
                          "n_starts": n_starts, "snrs": snrs}}
    t_all = time.time()

    X, maps, C_true, gland = make_phantom()
    Ct_n = C_true / np.linalg.norm(C_true, axis=0)
    maps_scaled = maps * np.linalg.norm(C_true, axis=0)[None, None, :]
    results["phantom"] = {
        "adc_true_e-3": (ADC * 1e3).tolist(),
        "sig_norm": np.linalg.norm(C_true, axis=0).tolist(),
        "cos_sig": np.round(Ct_n.T @ Ct_n, 4).tolist(),
        "numeric_rank_maps": [int(np.sum(np.linalg.svd(maps[..., k], compute_uv=False) > 1e-10)) for k in range(K)],
    }
    print("Rang numeric hărți:", results["phantom"]["numeric_rank_maps"])
    print("Cosinus între semnături:\n", np.round(Ct_n.T @ Ct_n, 3))

    # --- E0: identificabilitate fără zgomot
    print("\n[E0] fără zgomot")
    r0 = run_all(X, maps, C_true, gland, None, 0, RANKS_TRUE, n_starts)
    results["E0_noiseless"] = {m: {k: v for k, v in r0[m].items() if not k.startswith("_") and k != "sv"}
                               for m in ["ADC", "T2", "SVD", "NMF", "BTD"]}
    for m in ["SVD", "NMF", "BTD"]:
        print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r0[m].items() if not k.startswith("_") and k not in ("sv", "corr_k")})

    # --- E1: demonstrație SNR=30
    print("\n[E1] demonstrație SNR = 30")
    r1 = run_all(X, maps, C_true, gland, 30, 123, RANKS_TRUE, n_starts)
    results["E1_demo"] = {m: {k: v for k, v in r1[m].items() if not k.startswith("_") and k != "sv"}
                          for m in ["ADC", "T2", "SVD", "NMF", "BTD"]}
    results["E1_demo"]["sigma_est"] = r1["sigma"]
    results["E1_demo"]["sv"] = r1["SVD"]["sv"][:12]
    for m in ["SVD", "NMF", "BTD"]:
        print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r1[m].items() if not k.startswith("_") and k not in ("sv", "corr_k")})
    print("ADC:", r1["ADC"], " T2:", r1["T2"])
    perm = fig_signatures(C_true, r1, args.out)
    adc_est = [sig_adc(r1["_C_btd"][:, perm[k]]) * 1e3 for k in range(K)]
    results["E1_demo"]["adc_btd_e-3"] = adc_est
    print("ADC din semnăturile BTD [1e-3 mm2/s]:", np.round(adc_est, 3), " (adevărat:", np.round(ADC * 1e3, 3), ")")
    fig_phantom(maps, C_true, X, args.out)
    fig_spectra(r1["_Xc"], np.array(r1["SVD"]["sv"]), args.out)
    fig_maps(maps_scaled, r1, args.out)
    fig_discrimination(r1, args.out)

    # --- E2: Monte Carlo vs SNR
    print("\n[E2] Monte Carlo")
    agg = {}
    kest = {}
    for snr in snrs:
        runs = [run_all(X, maps, C_true, gland, snr, 1000 + 17 * i + snr, RANKS_TRUE, n_starts) for i in range(n_rep)]
        agg[snr] = {}
        for m in ["SVD", "NMF", "BTD", "ADC", "T2"]:
            agg[snr][m] = {}
            for key in ["corr", "nrmse", "sam", "auc", "dice"]:
                vals = [r[m][key] for r in runs if key in r[m]]
                if vals:
                    agg[snr][m][key] = mean_sd(vals)
        kest[snr] = [r["SVD"]["k_est"] for r in runs]
        print("SNR", snr, "K_est:", kest[snr], {m: {k: round(v[0], 3) for k, v in agg[snr][m].items()} for m in ["SVD", "NMF", "BTD"]},
              "ADC auc %.3f" % agg[snr]["ADC"]["auc"][0], flush=True)
    results["E2_snr"] = {str(s): agg[s] for s in snrs}
    results["E2_kest"] = {str(s): kest[s] for s in snrs}
    fig_snr(agg, snrs, args.out)

    # --- E3: robustețe la rang specificat greșit și la volum parțial
    print("\n[E3] robustețe")
    e3 = {}
    for name, rk in [("L adevărat [1,3,2,3]", RANKS_TRUE), ("L = 2 peste tot", [2, 2, 2, 2]),
                     ("L = 4 peste tot", [4, 4, 4, 4]), ("L = 1 peste tot", [1, 1, 1, 1])]:
        runs = [run_all(X, maps, C_true, gland, 30, 2000 + i, rk, n_starts) for i in range(n_rep)]
        e3[name] = {key: mean_sd([r["BTD"][key] for r in runs]) for key in ["corr", "nrmse", "sam", "auc", "dice"]}
        print(name, {k: round(v[0], 3) for k, v in e3[name].items()}, flush=True)
    Xp, mp, Cp, gp = make_phantom(pv=True)
    for name, rk in [("volum parțial, L=[1,3,2,3]", RANKS_TRUE), ("volum parțial, L=[6,3,2,3]", [6, 3, 2, 3])]:
        runs = [run_all(Xp, mp, Cp, gp, 30, 3000 + i, rk, n_starts) for i in range(n_rep)]
        e3[name] = {key: mean_sd([r["BTD"][key] for r in runs]) for key in ["corr", "nrmse", "sam", "auc", "dice"]}
        e3[name + " | NMF"] = {key: mean_sd([r["NMF"][key] for r in runs]) for key in ["corr", "nrmse", "sam", "auc", "dice"]}
        print(name, {k: round(v[0], 3) for k, v in e3[name].items()}, "NMF", {k: round(v[0], 3) for k, v in e3[name + " | NMF"].items()}, flush=True)
    results["E3_robust"] = e3
    results["runtime_s"] = time.time() - t_all
    with open(os.path.join(args.out, "rezultate.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("\nTimp total: %.1f s" % results["runtime_s"])


if __name__ == "__main__":
    main()