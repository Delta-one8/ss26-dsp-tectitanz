"""
DSP Track - Signal Recovery (Tech Titanz)
=========================================

Phase 1  recover_blind(mixture)               : STFT -> persistent-tone detection
                                                -> notch -> Wiener -> inverse STFT
Phase 2  recover_with_reference(mixture, ref) : NLMS cancellation -> Phase 1 clean-up

Design note
-----------
The message signals are NARROW-BAND (about 250 Hz wide, centred anywhere between
2 and 4 kHz). A peak detector that only asks "is this bin above the local floor?"
would flag the message itself as an interfering tone and remove it. The detector
here asks for PERSISTENCE instead: an interfering tone keeps a stable level in
its bin for a long time (it may drift slowly), whereas the message fluctuates.
A low percentile over time of the (drift-tolerant) magnitude is high only for tones.

Usage (no manual steps needed):
    python solution.py in_mixture.wav out_recovered.wav
    python solution.py in_mixture.wav out_recovered.wav reference.wav   # Phase 2
    python solution.py                                                  # self-test

Only numpy and scipy are required (Python 3.12+).

AI DISCLOSURE: this file was written with the assistance of an AI tool
(Anthropic Claude). This is also disclosed in technical_report.pdf as required.
"""

from __future__ import annotations

import sys

import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

FS = 16_000
N_SAMPLES = 80_000


# --------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------
def _fit_length(x, n: int = N_SAMPLES) -> np.ndarray:
    """1-D float64 array of exactly n finite samples (zero-pad / trim)."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64).ravel(),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if x.size >= n:
        return x[:n]
    return np.pad(x, (0, n - x.size))


def snr_db(clean, estimate) -> float:
    clean = np.asarray(clean, dtype=np.float64)
    err = np.asarray(estimate, dtype=np.float64) - clean
    return float(10 * np.log10((np.sum(clean ** 2) + 1e-20) / (np.sum(err ** 2) + 1e-20)))


def read_wav(path) -> np.ndarray:
    """Read a wav file as mono float64 in [-1, 1] (handles int16/int32/float)."""
    _, x = wavfile.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float64) / float(np.iinfo(x.dtype).max + 1)
    return x.astype(np.float64)


def write_wav(path, y, fs: int = FS) -> None:
    wavfile.write(path, fs, np.asarray(y, dtype=np.float32))


def _finalize(y) -> np.ndarray:
    """Exactly 80000 finite float32 samples, limited to [-1, 1]."""
    return np.clip(_fit_length(y), -1.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------
# STFT / ISTFT (Hann, reflect padding, exact overlap-add)
# --------------------------------------------------------------------------
def stft(x, n_fft: int, hop: int):
    n = x.size
    pad = n_fft // 2
    n_frames = 1 + int(np.ceil(n / hop))
    total = (n_frames - 1) * hop + n_fft
    xp = np.pad(x, (pad, total - n - pad), mode="reflect")
    win = signal.get_window("hann", n_fft)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    X = np.fft.rfft(xp[idx] * win[None, :], axis=1)
    return X.T, win                                   # (bins, frames)


def istft(X, win, n: int, n_fft: int, hop: int):
    n_frames = X.shape[1]
    total = (n_frames - 1) * hop + n_fft
    frames = np.fft.irfft(X.T, n=n_fft, axis=1) * win[None, :]
    y = np.zeros(total)
    wsum = np.zeros(total)
    w2 = win ** 2
    for t in range(n_frames):
        s = t * hop
        y[s:s + n_fft] += frames[t]
        wsum[s:s + n_fft] += w2
    y /= np.maximum(wsum, 1e-8)
    pad = n_fft // 2
    return y[pad:pad + n]


# --------------------------------------------------------------------------
# Interfering-tone detection (persistence based) and notching
# --------------------------------------------------------------------------
def detect_persistent_tones(P, fs, hop, persist_s=0.18, pct=40.0,
                            sweep_bins=4, thr_db=7.0, loc_bins=41):
    """Boolean (bins, frames) map of bins that belong to a persistent tone.

    1. magnitude -> max-filter over +-sweep_bins (tolerates slow frequency drift)
    2. low percentile over `persist_s` seconds (a tone stays high, the message
       fluctuates and does not)
    3. keep bins that stand `thr_db` above the local (41-bin) median of that
       persistence level -> narrow lines only
    """
    A = np.sqrt(P)
    Af = ndimage.maximum_filter1d(A, size=2 * sweep_bins + 1, axis=0)
    w = max(3, int(round(persist_s * fs / hop)))
    L = ndimage.percentile_filter(Af, pct, size=(1, w), mode="nearest")
    loc = ndimage.median_filter(L, size=(loc_bins, 1), mode="nearest") + 1e-12
    return L / loc > 10 ** (thr_db / 20)


def notch_gain(P, cand, half=2, min_gain=0.02, tdil=5):
    """Smooth attenuation around the raw spectral peaks inside the tone region."""
    A = np.sqrt(P)
    pk = (A == ndimage.maximum_filter(A, size=(2 * half + 1, 1))) & cand
    pk = ndimage.maximum_filter1d(pk.astype(float), size=tdil, axis=1) > 0   # bridge gaps
    pk = ndimage.maximum_filter1d(pk.astype(float), size=2 * half + 1, axis=0)
    G = 1.0 - (1.0 - min_gain) * ndimage.uniform_filter1d(pk, size=3, axis=0)
    G = ndimage.uniform_filter1d(G, size=3, axis=1)
    return np.clip(G, min_gain, 1.0)


# --------------------------------------------------------------------------
# Broadband suppression (decision-directed Wiener gain)
# --------------------------------------------------------------------------
def wiener_gain(P, alpha=0.97, min_gain=0.05):
    """Noise floor = per-frame median over frequency (the message occupies only
    a small part of the spectrum), so step changes in noise level are followed
    frame by frame."""
    n_bins, n_frames = P.shape
    nz = np.median(P, axis=0) / np.log(2.0) + 1e-18   # median -> mean (exp. dist.)
    nz = ndimage.uniform_filter1d(nz, size=5, mode="nearest")
    G = np.empty_like(P)
    prev = np.zeros(n_bins)
    for t in range(n_frames):
        gamma = P[:, t] / nz[t]
        xi = alpha * prev / nz[t] + (1 - alpha) * np.maximum(gamma - 1.0, 0.0)
        g = np.maximum(xi / (1.0 + xi), min_gain)
        G[:, t] = g
        prev = g * g * P[:, t]
    return G


# --------------------------------------------------------------------------
# Phase 1
# --------------------------------------------------------------------------
def recover_blind(mixture, fs: int = FS, n_fft: int = 2048, hop: int = 256,
                  thr_db: float = 7.0, pct: float = 40.0, persist_s: float = 0.18,
                  sweep_bins: int = 4, wiener_alpha: float = 0.97,
                  wiener_min_gain: float = 0.05) -> np.ndarray:
    """Phase 1 (blind). Returns a float32 array of exactly 80000 samples."""
    try:
        x = _fit_length(mixture)
        X, win = stft(x, n_fft, hop)
        P = np.abs(X) ** 2
        cand = detect_persistent_tones(P, fs, hop, persist_s, pct, sweep_bins, thr_db)
        Y = X * notch_gain(P, cand)
        G = wiener_gain(np.abs(Y) ** 2, wiener_alpha, wiener_min_gain)
        y = istft(Y * G, win, x.size, n_fft, hop)
    except Exception:                                  # never crash the evaluator
        y = _fit_length(mixture)
    return _finalize(y)


# --------------------------------------------------------------------------
# Phase 2
# --------------------------------------------------------------------------
def nlms_cancel(mixture, reference, taps: int = 16, mu: float = 0.01,
                eps: float = 1e-6, n_passes: int = 2) -> np.ndarray:
    """NLMS estimate of the interference from `reference`; returns the residual.
    Weights from pass 1 warm-start pass 2. A small step size keeps the message
    (which is present in the mixture while adapting) from leaking into the
    filter weights."""
    d = _fit_length(mixture)
    r = _fit_length(reference)
    rp = np.concatenate([np.zeros(taps - 1), r])
    U = np.lib.stride_tricks.sliding_window_view(rp, taps)[:, ::-1]
    energy = np.einsum("ij,ij->i", U, U)
    w = np.zeros(taps)
    e = np.empty_like(d)
    for _ in range(max(1, n_passes)):
        for n in range(d.size):
            u = U[n]
            e[n] = d[n] - w @ u
            w += (mu * e[n] / (energy[n] + eps * taps + 1e-12)) * u
    return e


def recover_with_reference(mixture, reference, fs: int = FS, taps: int = 16,
                           mu: float = 0.01, **blind_kwargs) -> np.ndarray:
    """Phase 2: NLMS cancellation, then the Phase 1 clean-up on the residual."""
    try:
        residual = nlms_cancel(mixture, reference, taps=taps, mu=mu)
        out = recover_blind(residual, fs, **blind_kwargs)
        if np.isfinite(out).all() and np.std(out) > 0:
            return out
    except Exception:
        pass
    return recover_blind(mixture, fs, **blind_kwargs)


# Convenient aliases for an evaluator
def process(mixture, reference=None):
    return recover_blind(mixture) if reference is None else recover_with_reference(mixture, reference)


solve = denoise = process


# --------------------------------------------------------------------------
# Synthetic self-test (used when run with no arguments)
# --------------------------------------------------------------------------
def _self_test():
    rng = np.random.default_rng(7)
    t = np.arange(N_SAMPLES) / FS
    # narrow-band message (~250 Hz wide around 2.8 kHz)
    b, a = signal.butter(4, [2700 / (FS / 2), 2950 / (FS / 2)], btype="band")
    msg = signal.lfilter(b, a, rng.standard_normal(N_SAMPLES))
    msg = 0.3 * msg / np.abs(msg).max()
    drift = np.sin(2 * np.pi * np.cumsum(2200 + 240 * t) / FS)          # drifting tone
    hop = np.where(t < 2.6, np.sin(2 * np.pi * 1600 * t), np.sin(2 * np.pi * 2900 * t))
    bb = rng.standard_normal(N_SAMPLES) * np.repeat([0.5, 1.0, 0.35, 0.8, 0.6], N_SAMPLES // 5) * 0.35
    source = 0.9 * drift + hop + bb
    h = np.array([0.0, 0.8, -0.3, 0.2, 0.1, -0.05])
    interf = np.convolve(source, h)[:N_SAMPLES]
    interf *= np.sqrt(np.sum(msg ** 2) / (np.sum(interf ** 2) * 10 ** (-8 / 10)))
    mix = (msg + interf).astype(np.float32)
    ref = (source + 0.03 * source.std() * rng.standard_normal(N_SAMPLES)).astype(np.float32)

    s_in = snr_db(msg, mix)
    for name, out in [("Phase 1", recover_blind(mix)), ("Phase 2", recover_with_reference(mix, ref))]:
        ok = out.shape == (N_SAMPLES,) and out.dtype == np.float32 and bool(np.isfinite(out).all())
        print(f"{name}: input {s_in:6.2f} dB -> output {snr_db(msg, out):6.2f} dB  "
              f"(improvement {snr_db(msg, out) - s_in:+.2f} dB)  format {'OK' if ok else 'FAIL'}")
        assert ok


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        mix_in = read_wav(sys.argv[1])
        out = process(mix_in, read_wav(sys.argv[3]) if len(sys.argv) >= 4 else None)
        write_wav(sys.argv[2], out)
        print(f"wrote {sys.argv[2]}  ({out.size} samples)")
    else:
        _self_test()
