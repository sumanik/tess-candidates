"""Check a periodic signal (P, t0, dur) in our detrended photometry.
Functions return metrics: depth/SNR, odd/even, secondary, sine-vs-box, per-transit consistency, half-split."""
import numpy as np
def rs(x): return 1.4826 * np.median(np.abs(x - np.median(x)))
def phase(t, t0, P): return ((t - t0 + 0.5 * P) % P) - 0.5 * P
def check(t, f, P, t0, dur_h, sec=None):
    D = dur_h / 24.
    ph = phase(t, t0, P)
    inb = np.abs(ph) < D / 2; oot = (np.abs(ph) > D) & (np.abs(ph) < max(3 * D, 0.3))
    sd = rs(f[np.abs(ph) > D])
    n = inb.sum()
    out = dict(n_in=int(n))
    if n < 3: return out
    dep = 1 - np.mean(f[inb]) / np.median(f[oot]) if oot.sum() > 5 else 1 - np.mean(f[inb])
    # red noise: scatter of out-of-transit means at duration scale
    npt = max(int(round(D / (10 / 1440))), 1)
    m = np.convolve(1 - f[~inb], np.ones(npt) / npt, mode='valid')[::npt]
    sig_box = max(rs(m), sd / np.sqrt(npt)) if len(m) > 10 else sd / np.sqrt(npt)
    ntr_ev = np.unique(np.round((t[inb] - t0) / P)).astype(int)
    out.update(depth=dep * 1e6, snr_white=dep / (sd / np.sqrt(n)), snr_red=dep / (sig_box / np.sqrt(len(ntr_ev))), n_tr=len(ntr_ev))
    # per transit depths
    ep = np.round((t - t0) / P).astype(int)
    pd_ = []
    for k in ntr_ev:
        mm = inb & (ep == k)
        if mm.sum() >= max(2, 0.5 * npt): pd_.append(1 - np.mean(f[mm]))
    pd_ = np.array(pd_)
    if len(pd_) >= 2:
        out['pt_chi2r'] = float(np.sum((pd_ - dep) ** 2 / (sig_box ** 2)) / (len(pd_) - 1))
        out['pt_max_share'] = float(np.max(pd_) / np.sum(np.clip(pd_, 0, None))) if np.sum(np.clip(pd_, 0, None)) > 0 else np.nan
    # odd/even
    odd = inb & (ep % 2 == 1); even = inb & (ep % 2 == 0)
    if odd.sum() > 2 and even.sum() > 2:
        do, de = 1 - np.mean(f[odd]), 1 - np.mean(f[even])
        eo = sd / np.sqrt(odd.sum()); ee = sd / np.sqrt(even.sum())
        out['oe_sig'] = float(abs(do - de) / np.hypot(eo, ee))
    # secondary at phase 0.5 (and max over phases excluding primary)
    ph2 = phase(t, t0 + P / 2, P); s2 = np.abs(ph2) < D / 2
    if s2.sum() > 2:
        out['sec_depth'] = float((1 - np.mean(f[s2])) * 1e6); out['sec_snr'] = float((1 - np.mean(f[s2])) / (sd / np.sqrt(s2.sum())))
    # sine vs box: fit sinusoid at P and P/2 to binned phase curve, compare chi2 with box
    x = (ph / P) * 2 * np.pi
    A = np.c_[np.ones_like(x), np.cos(x), np.sin(x), np.cos(2 * x), np.sin(2 * x)]
    c, *_ = np.linalg.lstsq(A, f, rcond=None)
    chi_sin = np.sum((f - A @ c) ** 2)
    bx = np.where(inb, 1 - dep, 1.0); chi_box = np.sum((f - bx) ** 2)
    chi0 = np.sum((f - np.median(f)) ** 2)
    out['dchi_box'] = float((chi0 - chi_box) / sd ** 2); out['dchi_sin'] = float((chi0 - chi_sin) / sd ** 2)
    # first half vs second half of data
    h = t < np.median(t)
    for nm, mm in [('h1', h), ('h2', ~h)]:
        q = inb & mm
        out[nm + '_snr'] = float((1 - np.mean(f[q])) / (sd / np.sqrt(q.sum()))) if q.sum() > 2 else np.nan
    return out
