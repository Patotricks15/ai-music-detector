"""Forensic detector for AI-generated music (Suno, Udio, text-to-music models) — NumPy/SciPy only.

Each signal is a pure function ``f(ctx) -> Signal`` that reads shared precomputations
(``Context``) and returns:
    value : raw measurement (physical unit documented per signal)
    score : evidence of AI in [0, 1]  (0 = real, 1 = AI, None = not applicable)

Signals and where they come from:
  * UPSAMPLE_PEAKS    fixed-frequency spectral peaks left by the transposed convolutions of the
                      decoder / neural codec (Afchar, Meseguer-Brocal & Hennequin, Deezer 2024)
  * BANDWIDTH         content cutoff (models trained at 24–32 kHz, upsampled for delivery)
  * HF_RATIO          high-band energy deficit (spectral bias of generative models)
  * BICOHERENCE       higher-order spectral correlations (AlBadawy, Lyu & Farid 2019)
  * GLOBAL_VARIANCE   over-smoothed spectral trajectories (Toda & Tokuda 2007)
  * STEREO_WIDTH      side/mid energy: generated stereo images tend to be narrower
  * STEREO_HF_COHERENCE  L/R coherence at high frequencies (real rooms/mixes decorrelate)
  * CREST_FACTOR      peak-to-RMS ratio (mastering / limiting)
  * LOUDNESS_RANGE    spread of short-term loudness (dynamics over-smoothing)
  * REPETITION        long-range self-similarity: DAW productions repeat sections exactly,
                      generators re-synthesise them (long-range structure, cf. SONICS, ICLR 2025)
  * METADATA          generator tags (ID3 / Vorbis comments)
  * BITRATE, DURATION, ENCODER_FFMPEG   container shortcuts — diagnostic only (weight 0)

Optimizations ("coding challenge" style):
  * float32 everywhere; only a central excerpt (``MAX_SECONDS``) is decoded and analysed;
  * one STFT per channel via a zero-copy ``sliding_window_view`` + batched ``rfft``; mid/side,
    log-mel, Welch PSD and LFCC are derived from it ONCE and shared;
  * long-range repetition = autocorrelation of the whole feature sequence for EVERY lag at once
    via FFT (Wiener–Khinchin) instead of an O(T²) self-similarity matrix;
  * bicoherence of all frequency pairs at once with cached index triplets;
  * independent signals run in parallel (ThreadPool); batches of tracks use a ProcessPool.
"""
from __future__ import annotations

import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft as sfft
from scipy import signal as ssig
from scipy.ndimage import median_filter

EPS = 1e-12
MAX_SECONDS = 60.0     # central excerpt analysed (long enough for repeated sections)
HOP_S = 0.025          # STFT hop (s)
N_MELS = 64
MEL_FMAX = 16000.0
FFT_WORKERS = -1       # scipy.fft threads; batch workers set 1 to avoid oversubscription

# Thresholds ("typically real" value, "typically AI" value) used by ramp().
# "lit" = direction taken from the cited literature, "exp" = hypothesis of this experiment.
# Magnitudes are priors, NOT tuned on labels.
THRESHOLDS: dict[str, tuple[float, float, str]] = {
    "UPSAMPLE_PEAKS": (1.5, 4.0, "lit"),      # comb excess (dB)
    "BANDWIDTH": (0.85, 0.70, "lit"),         # content cutoff / Nyquist
    "HF_RATIO": (-25.0, -35.0, "lit"),        # E[0.6–0.95 cutoff] / E[0.5–4 kHz] (dB)
    "BICOHERENCE": (0.10, 0.20, "exp"),       # bias-corrected mean bicoherence
    "GLOBAL_VARIANCE": (6.0, 4.5, "lit"),     # mean temporal std of log-mel (dB)
    "STEREO_WIDTH": (-12.0, -20.0, "exp"),    # side/mid energy (dB)
    "STEREO_HF_COHERENCE": (0.6, 0.85, "exp"),  # mean L/R magnitude-squared coherence, 4–12 kHz
    "CREST_FACTOR": (14.0, 10.0, "exp"),      # peak / RMS (dB)
    "LOUDNESS_RANGE": (4.0, 2.5, "exp"),      # std of 3 s short-term level (dB)
    "REPETITION": (0.75, 0.50, "exp"),        # best long-lag feature autocorrelation (unrelated ≈ 0.47)
}


def th(key: str) -> tuple[float, float]:
    return THRESHOLDS[key][:2]


# --------------------------------------------------------------------------- utilities
def ramp(v: float, real: float, ai: float) -> float:
    """Linearly maps ``v`` to [0,1]: ``real``→0, ``ai``→1 (works in both directions)."""
    if not np.isfinite(v):
        return 0.5
    return float(np.clip((v - real) / (ai - real), 0.0, 1.0))


def next_pow2(n: float) -> int:
    return 1 << int(np.ceil(np.log2(max(n, 2))))


@lru_cache(maxsize=8)
def hann(n: int) -> np.ndarray:
    return np.hanning(n + 2)[1:-1].astype(np.float32)


@lru_cache(maxsize=8)
def mel_filterbank(sr: int, n_fft: int, n_mels: int = N_MELS, fmin: float = 30.0,
                   fmax: float = MEL_FMAX) -> np.ndarray:
    """Triangular mel filterbank (n_mels, n_fft//2+1), HTK mel scale."""
    fmax = min(fmax, sr / 2)
    mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    imel = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    pts = imel(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    lo, mid, hi = pts[:-2, None], pts[1:-1, None], pts[2:, None]
    return np.maximum(0, np.minimum((f - lo) / (mid - lo), (hi - f) / (hi - mid))).astype(np.float32)


@lru_cache(maxsize=8)
def linear_filterbank(sr: int, n_fft: int, n_filters: int = 20) -> np.ndarray:
    """Triangular filters equally spaced on a LINEAR frequency axis (LFCC front-end)."""
    pts = np.linspace(0, sr / 2, n_filters + 2)
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    lo, mid, hi = pts[:-2, None], pts[1:-1, None], pts[2:, None]
    return np.maximum(0, np.minimum((f - lo) / (mid - lo), (hi - f) / (hi - mid))).astype(np.float32)


@lru_cache(maxsize=4)
def dct2_matrix(n: int) -> np.ndarray:
    k = np.arange(n)
    m = np.cos(np.pi * k[:, None] * (2 * k[None, :] + 1) / (2 * n)) * np.sqrt(2 / n)
    m[0] /= np.sqrt(2)
    return m.astype(np.float32)


@lru_cache(maxsize=4)
def bispectrum_triplets(n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All (f1, f2, f1+f2) with 1 ≤ f2 ≤ f1, f1+f2 < n_bins (non-redundant bispectrum region)."""
    f1, f2 = np.meshgrid(np.arange(1, n_bins), np.arange(1, n_bins), indexing="ij")
    keep = (f2 <= f1) & (f1 + f2 < n_bins)
    return f1[keep], f2[keep], (f1 + f2)[keep]


def stft(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """(T, F) complex STFT of a 1-D signal; frames are a zero-copy view."""
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    fr = sliding_window_view(x, n_fft)[::hop]
    return sfft.rfft(fr * hann(n_fft), axis=1, workers=FFT_WORKERS)


# --------------------------------------------------------------------------- context
AI_KEYS = ("suno", "udio", "musicgen", "stable audio", "stableaudio", "riffusion", "boomy", "aiva",
           "soundraw", "mubert", "beatoven", "soundful", "loudly", "ai generated", "ai-generated",
           "generated with", "made with ai", "jukebox", "musiclm", "lyria", "elevenlabs music")


@dataclass
class Meta:
    fmt: str = ""
    subtype: str = ""
    sr: int = 0
    n_frames: int = 0
    channels: int = 1
    file_bytes: int = 0
    tags: dict = field(default_factory=dict)
    encoder: str = ""
    ai_markers: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.n_frames / self.sr if self.sr else 0.0

    @property
    def kbps(self) -> float:
        return self.file_bytes * 8 / self.duration / 1000 if self.duration else np.nan


def read_meta(f: sf.SoundFile, path: str | Path) -> Meta:
    m = Meta(fmt=f.format, subtype=f.subtype, sr=f.samplerate, n_frames=f.frames,
             channels=f.channels, file_bytes=os.path.getsize(path))
    try:
        m.tags = {k: str(v) for k, v in f.copy_metadata().items() if v}
    except Exception:  # broken tags must not break the analysis
        pass
    with open(path, "rb") as fh:
        raw = fh.read(65536)
    # free-text search ONLY inside the ID3v2 tag (searching MPEG frames matches random bytes)
    id3_len = 0
    if raw[:3] == b"ID3" and len(raw) >= 10:
        b = raw[6:10]
        id3_len = 10 + ((b[0] & 0x7F) << 21 | (b[1] & 0x7F) << 14 | (b[2] & 0x7F) << 7 | (b[3] & 0x7F))
    id3 = raw[:id3_len].decode("latin-1", "ignore")
    # encoder signature lives in the Xing/Info header of the first MPEG frame
    first = raw[id3_len:id3_len + 4096].decode("latin-1", "ignore")
    enc = re.search(r"(LAME\d\.\d+[a-z]?|Lavf[\d.]+|Lavc[\d.]+|Xing|Info)", first + id3)
    m.encoder = enc.group(1) if enc else ""
    text = " ".join([*m.tags.values(), id3]).lower()
    m.ai_markers = sorted(k for k in AI_KEYS if re.search(rf"(?<![a-z]){re.escape(k)}(?![a-z])", text))
    return m


@dataclass
class Context:
    """Shared precomputations (done ONCE per track, before going parallel)."""
    path: str
    meta: Meta
    sr: int
    x: np.ndarray              # (n,) float32 mono excerpt
    lr: np.ndarray             # (2, n) float32 stereo excerpt (duplicated if mono)
    n_fft: int
    hop: int
    spec_l: np.ndarray         # (T, F) complex STFT, left
    spec_r: np.ndarray         # (T, F) complex STFT, right
    power: np.ndarray          # (T, F) mono (mid) power
    freqs: np.ndarray
    frame_db: np.ndarray       # (T,)
    active: np.ndarray         # (T,) bool, frames within 30 dB of the loud part
    logmel: np.ndarray         # (T, N_MELS) dB
    psd_f: np.ndarray          # fine Welch PSD frequencies
    psd_db: np.ndarray         # fine Welch PSD (dB)
    cutoff_hz: float           # detected content cutoff (steepest drop)
    max_drop_db: float
    lfcc: np.ndarray           # (60,) LFCC baseline embedding


def load_audio(path: str | Path, max_seconds: float = MAX_SECONDS) -> tuple[np.ndarray, Meta]:
    with sf.SoundFile(str(path)) as f:
        meta = read_meta(f, path)
        maxn = int(max_seconds * f.samplerate)
        n = f.frames
        if n > maxn:
            f.seek((n - maxn) // 2)
        x = f.read(min(n, maxn), dtype="float32", always_2d=True)
    x = x.T[:2] if x.shape[1] >= 2 else np.repeat(x.T, 2, axis=0)
    return np.ascontiguousarray(x), meta


def _cutoff(psd_f: np.ndarray, psd_db: np.ndarray, sr: int, win_hz: float = 500.0,
            drop_db: float = 20.0) -> tuple[float, float]:
    """Frequency of the steepest spectral drop (≥ drop_db within win_hz) in the upper half."""
    df = psd_f[1] - psd_f[0]
    sm = median_filter(psd_db, size=max(3, int(150 / df) | 1), mode="nearest")
    w = max(1, int(win_hz / df))
    drop = sm[:-w] - sm[w:]
    lo, hi = int(0.25 * sr / 2 / df), len(drop) - int(0.005 * sr / 2 / df)
    seg = drop[lo:hi]
    if seg.size == 0:
        return sr / 2, 0.0
    k = int(seg.argmax())
    if seg[k] < drop_db:
        return sr / 2, float(seg[k])
    return float(psd_f[lo + k] + win_hz / 2), float(seg[k])


def build_context(path: str | Path, max_seconds: float = MAX_SECONDS) -> Context:
    lr, meta = load_audio(path, max_seconds)
    sr = meta.sr
    x = (0.5 * (lr[0] + lr[1])).astype(np.float32)
    n_fft, hop = next_pow2(0.046 * sr), max(1, int(round(HOP_S * sr)))
    spec_l, spec_r = stft(lr[0], n_fft, hop), stft(lr[1], n_fft, hop)
    mid = 0.5 * (spec_l + spec_r)
    power = (mid.real ** 2 + mid.imag ** 2).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr).astype(np.float32)
    frame_db = (10 * np.log10(power.mean(axis=1) + EPS)).astype(np.float32)
    active = frame_db > np.percentile(frame_db, 95) - 30.0
    logmel = (10 * np.log10(power @ mel_filterbank(sr, n_fft).T + EPS)).astype(np.float32)

    nps = min(next_pow2(sr / 4), max(256, 1 << int(np.log2(max(len(x), 256)))))
    psd_f, psd = ssig.welch(x, sr, window="hann", nperseg=nps, noverlap=nps // 2)
    psd_db = (10 * np.log10(psd + 1e-20)).astype(np.float32)
    cutoff_hz, max_drop = _cutoff(psd_f, psd_db, sr)

    cc = np.log(power[active] @ linear_filterbank(sr, n_fft).T + 1e-10) @ dct2_matrix(20).T
    lfcc = (np.concatenate([cc.mean(0), cc.std(0), np.abs(np.diff(cc, axis=0)).mean(0)])
            if len(cc) >= 3 else np.full(60, np.nan)).astype(np.float32)
    return Context(str(path), meta, sr, x, lr, n_fft, hop, spec_l, spec_r, power, freqs, frame_db,
                   active, logmel, psd_f.astype(np.float32), psd_db, cutoff_hz, max_drop, lfcc)


# --------------------------------------------------------------------------- signals
@dataclass
class Signal:
    name: str
    value: float
    score: float | None
    detail: dict = field(default_factory=dict)


def upsample_peaks(c: Context, factors=(16, 32, 64, 128, 256, 512)) -> Signal:
    """Comb of fixed spectral peaks at multiples of sr/k (decoder upsampling artefacts).

    Residual of the fine Welch PSD after a median-filter detrend, compared at m·sr/k vs half-way
    between multiples; only frequencies below the detected content cutoff are used, so an MP3
    low-pass does not create a fake comb. Value = max over k of the median excess (dB).
    """
    f, db = c.psd_f, c.psd_db
    df = f[1] - f[0]
    resid = db - median_filter(db, size=max(5, int(60 / df) | 1), mode="nearest")
    fmax = 0.95 * c.cutoff_hz
    excess = {}
    for k in factors:
        period = c.sr / k
        if period < 6 * df:
            continue
        on = np.arange(1, int(fmax / period) + 1) * period
        on = on[(on > 60) & (on < fmax)]
        if on.size < 4:
            continue
        b_on, b_off = np.rint(on / df).astype(int), np.rint((on - period / 2) / df).astype(int)
        nb = np.stack([resid[np.clip(b_on + d, 0, len(resid) - 1)] for d in (-1, 0, 1)]).max(axis=0)
        excess[k] = float(np.median(nb) - np.median(resid[b_off]))
    if not excess:
        return Signal("upsample_peaks", np.nan, None)
    best = max(excess, key=excess.get)
    v = excess[best]
    return Signal("upsample_peaks", v, ramp(v, *th("UPSAMPLE_PEAKS")),
                  {"excess_db": excess, "best_factor": best})


def bandwidth(c: Context) -> Signal:
    """Content cutoff (steepest drop ≥ 20 dB / 500 Hz) relative to Nyquist.

    Caveat: MP3 encoders also low-pass (≈16 kHz at 128 kbps, ≈19–20 kHz at 256–320 kbps).
    """
    v = float(c.cutoff_hz / (c.sr / 2))
    return Signal("bandwidth", v, ramp(v, *th("BANDWIDTH")),
                  {"cutoff_hz": c.cutoff_hz, "max_drop_db": c.max_drop_db})


def hf_ratio(c: Context) -> Signal:
    """Energy of [0.6, 0.95]·cutoff relative to the 0.5–4 kHz band (dB)."""
    lin = 10 ** (c.psd_db.astype(np.float64) / 10)
    top = (c.psd_f >= 0.6 * c.cutoff_hz) & (c.psd_f <= 0.95 * c.cutoff_hz)
    ref = (c.psd_f >= 500) & (c.psd_f <= 4000)
    if not top.any() or not ref.any():
        return Signal("HF_ratio", np.nan, None)
    v = float(10 * np.log10(lin[top].mean() / (lin[ref].mean() + 1e-30) + 1e-30))
    return Signal("HF_ratio", v, ramp(v, *th("HF_RATIO")))


def _bicoherence(x: np.ndarray, n: int = 256, max_frames: int = 600):
    """Bicoherence of every (f1, f2) pair in 0 – sr/4 over active frames (one batched FFT)."""
    if len(x) < 4 * n:
        return None
    fr = sliding_window_view(x, n)[:: n // 2]
    lvl = 10 * np.log10((fr * fr).mean(axis=1) + EPS)
    fr = fr[lvl > np.percentile(lvl, 95) - 30]
    if len(fr) > max_frames:
        fr = fr[np.linspace(0, len(fr) - 1, max_frames).astype(int)]
    if len(fr) < 16:
        return None
    X = sfft.rfft((fr - fr.mean(axis=1, keepdims=True)) * hann(n), axis=1, workers=FFT_WORKERS)
    X = X / (np.abs(X) + EPS) ** 0.5                      # partial whitening: tame the spectral tilt
    i, j, k = bispectrum_triplets(n // 4)
    p = X[:, i] * X[:, j]
    trip = (p * np.conj(X[:, k])).mean(axis=0)
    den = np.sqrt((np.abs(p) ** 2).mean(axis=0) * (np.abs(X[:, k]) ** 2).mean(axis=0)) + EPS
    return np.abs(trip) / den, np.angle(trip), len(fr), (i, j)


def bicoherence_matrix(x: np.ndarray, n: int = 256) -> np.ndarray:
    """(n/4, n/4) bicoherence map (NaN outside the non-redundant region), for plotting."""
    out = _bicoherence(x, n)
    m = np.full((n // 4, n // 4), np.nan)
    if out is not None:
        b, _, _, (i, j) = out
        m[i, j] = b
    return m


def bicoherence(c: Context) -> Signal:
    """Mean bicoherence minus the independent-phase bias √(π/4T)."""
    out = _bicoherence(c.x)
    if out is None:
        return Signal("bicoherence", np.nan, None)
    b, phase, T, _ = out
    v = float(b.mean() - np.sqrt(np.pi / (4 * T)))
    return Signal("bicoherence", v, ramp(v, *th("BICOHERENCE")), {"frames": T})


def global_variance(c: Context) -> Signal:
    """Mean over mel bands of the temporal std of log-mel energy in active frames (dB)."""
    lm = c.logmel[c.active]
    if len(lm) < 20:
        return Signal("global_variance", np.nan, None)
    lm = lm[:, c.freqs[np.argmax(mel_filterbank(c.sr, c.n_fft), axis=1)] < 0.95 * c.cutoff_hz]
    gv = lm.std(axis=0)
    v = float(gv.mean())
    return Signal("global_variance", v, ramp(v, *th("GLOBAL_VARIANCE")), {"gv_per_band": gv.tolist()})


def stereo_width(c: Context) -> Signal:
    """Side / mid energy ratio (dB); −60 dB means (near) mono."""
    m = 0.5 * (c.lr[0] + c.lr[1])
    s = 0.5 * (c.lr[0] - c.lr[1])
    v = float(np.clip(10 * np.log10((s * s).mean() / ((m * m).mean() + EPS) + EPS), -60, 20))
    return Signal("stereo_width", v, ramp(v, *th("STEREO_WIDTH")), {"mono": bool(v <= -59)})


def stereo_hf_coherence(c: Context, lo: float = 4000.0, hi: float = 12000.0) -> Signal:
    """Mean magnitude-squared coherence between L and R over 4–12 kHz (time-averaged)."""
    band = (c.freqs >= lo) & (c.freqs <= min(hi, 0.95 * c.cutoff_hz))
    if band.sum() < 5 or c.active.sum() < 20:
        return Signal("stereo_HF_coherence", np.nan, None)
    L, R = c.spec_l[c.active][:, band], c.spec_r[c.active][:, band]
    sxy = np.abs((L * np.conj(R)).mean(axis=0)) ** 2
    sxx, syy = (np.abs(L) ** 2).mean(axis=0), (np.abs(R) ** 2).mean(axis=0)
    coh = sxy / (sxx * syy + EPS)
    v = float(coh.mean())
    if stereo_width(c).detail["mono"]:
        return Signal("stereo_HF_coherence", v, None, {"mono": True})
    return Signal("stereo_HF_coherence", v, ramp(v, *th("STEREO_HF_COHERENCE")))


def crest_factor(c: Context) -> Signal:
    """Peak-to-RMS ratio of the mono excerpt (dB)."""
    rms = np.sqrt((c.x.astype(np.float64) ** 2).mean()) + EPS
    v = float(20 * np.log10(np.abs(c.x).max() / rms + EPS))
    return Signal("crest_factor", v, ramp(v, *th("CREST_FACTOR")))


def loudness_range(c: Context, win_s: float = 3.0) -> Signal:
    """Std of short-term (3 s) level over the excerpt (dB) — a simple loudness-range proxy."""
    k = max(1, int(win_s / HOP_S))
    p = c.power.mean(axis=1).astype(np.float64)
    if len(p) < 3 * k:
        return Signal("loudness_range", np.nan, None)
    cs = np.cumsum(np.r_[0, p])
    st = 10 * np.log10((cs[k:] - cs[:-k]) / k + EPS)       # moving average in O(T)
    st = st[st > st.max() - 20]                              # ignore silence / fades
    v = float(st.std())
    return Signal("loudness_range", v, ramp(v, *th("LOUDNESS_RANGE")))


def repetition(c: Context, min_lag_s: float = 3.0) -> Signal:
    """Long-range self-similarity: max over lags ≥ 3 s of the variance-weighted feature autocorrelation.

    Features = centred log-mel frames (dB). R(L) = Σ_b Σ_t f_b(t) f_b(t+L) / ((T-L) Σ_b var_b), so
    bands carrying musical content dominate and noise-only bands do not dilute it. It is computed
    for EVERY lag at once with an FFT along time (Wiener–Khinchin): O(T log T · B) instead of an
    O(T²·B) self-similarity matrix. Exact copy-paste repetition gives R ≈ 1.
    """
    F = c.logmel
    T, B = F.shape
    lag0 = int(min_lag_s / HOP_S)
    if T < 3 * lag0:
        return Signal("repetition", np.nan, None)
    Z = (F - F.mean(0)).astype(np.float64)
    nfft = next_pow2(2 * T)
    S = sfft.rfft(Z, n=nfft, axis=0, workers=FFT_WORKERS)
    ac = sfft.irfft(np.abs(S) ** 2, n=nfft, axis=0, workers=FFT_WORKERS)[:T].sum(axis=1)
    ac = ac / np.arange(T, 0, -1) / (Z.var(axis=0).sum() + EPS)
    lags = np.arange(lag0, T // 2)
    k = int(np.argmax(ac[lags]))
    v = float(ac[lags][k])
    return Signal("repetition", v, ramp(v, *th("REPETITION")),
                  {"best_lag_s": float(lags[k] * HOP_S), "acf": ac[: T // 2].astype(np.float32)})


def metadata(c: Context) -> Signal:
    m = c.meta
    if m.ai_markers:
        return Signal("metadata", 1.0, 1.0, {"ai_markers": m.ai_markers, "tags": m.tags})
    return Signal("metadata", 0.5, None, {"tags": m.tags, "encoder": m.encoder})


def bitrate(c: Context) -> Signal:
    """Container bitrate (kbps). Diagnostic shortcut."""
    return Signal("bitrate", float(c.meta.kbps), None, {"format": f"{c.meta.fmt}/{c.meta.subtype}"})


def duration(c: Context) -> Signal:
    """Track duration (s). Diagnostic shortcut (generators have fixed/maximum lengths)."""
    return Signal("duration", float(c.meta.duration), None)


def encoder_ffmpeg(c: Context) -> Signal:
    """1 if the file was written by FFmpeg (Lavf/Lavc) rather than LAME etc. Diagnostic shortcut."""
    return Signal("encoder_ffmpeg", float(c.meta.encoder.startswith(("Lavf", "Lavc"))), None,
                  {"encoder": c.meta.encoder})


# --------------------------------------------------------------------------- verdict
SIGNALS: dict[str, tuple[Callable[[Context], Signal], str, float]] = {
    # name: (function, group, base weight)
    "UPSAMPLE_PEAKS": (upsample_peaks, "spectral", 1.2),
    "BANDWIDTH": (bandwidth, "spectral", 0.6),
    "HF_RATIO": (hf_ratio, "spectral", 0.8),
    "BICOHERENCE": (bicoherence, "spectral", 0.8),
    "GLOBAL_VARIANCE": (global_variance, "spectral", 1.0),
    "STEREO_WIDTH": (stereo_width, "stereo", 0.8),
    "STEREO_HF_COHERENCE": (stereo_hf_coherence, "stereo", 0.6),
    "CREST_FACTOR": (crest_factor, "dynamics", 0.6),
    "LOUDNESS_RANGE": (loudness_range, "dynamics", 0.8),
    "REPETITION": (repetition, "structure", 1.0),
    "METADATA": (metadata, "metadata", 2.0),
    "BITRATE": (bitrate, "shortcut", 0.0),
    "DURATION": (duration, "shortcut", 0.0),
    "ENCODER_FFMPEG": (encoder_ffmpeg, "shortcut", 0.0),
}
SHORTCUTS = [k for k, v in SIGNALS.items() if v[1] == "shortcut"]


def weights_for(meta: Meta, use_metadata: bool = True) -> dict[str, float]:
    w = {k: v[2] for k, v in SIGNALS.items()}
    if meta.ai_markers:
        w["METADATA"] = 10.0       # an explicit generator tag is practically conclusive
    if not use_metadata:
        w["METADATA"] = 0.0
    return w


@dataclass
class Result:
    path: str
    verdict: str
    score: float
    confidence: float
    signals: dict[str, Signal]
    weights: dict[str, float]
    timings: dict[str, float]
    lfcc: np.ndarray = field(default_factory=lambda: np.full(60, np.nan))
    calibrated: bool = False

    def row(self) -> dict:
        d = {"path": self.path, "verdict": self.verdict, "score": self.score, "confidence": self.confidence}
        for k, s in self.signals.items():
            d[f"{k}_value"] = s.value
            d[f"{k}_score"] = s.score
        d["time_total_ms"] = self.timings.get("total", np.nan) * 1e3
        return d


def combine(signals: dict[str, Signal], weights: dict[str, float],
            lo: float = 0.42, hi: float = 0.58) -> tuple[str, float, float]:
    """Weighted mean of the applicable scores + an 'Inconclusive' band."""
    num = den = 0.0
    for k, s in signals.items():
        if s.score is None or weights.get(k, 0) <= 0:
            continue
        num += weights[k] * s.score
        den += weights[k]
    score = num / den if den else 0.5
    verdict = "AI" if score >= hi else "Real" if score <= lo else "Inconclusive"
    return verdict, float(score), float(min(1.0, abs(score - 0.5) * 2))


FEATURES = list(SIGNALS)


def feature_vector(r: Result) -> np.ndarray:
    """Raw signal values (NaN = not applicable) for the calibrator."""
    return np.asarray([r.signals[k].value for k in FEATURES], dtype=np.float64)


class Logistic:
    """L2 logistic regression in pure NumPy (Newton/IRLS) with median imputation + standardisation."""

    def __init__(self, l2: float = 1.0):
        self.l2 = l2

    def _design(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, self.med_)
        return np.c_[np.ones(len(X)), (X - self.mu_) / self.sd_]

    def fit(self, X: np.ndarray, y: np.ndarray, iters: int = 50):
        X = np.asarray(X, dtype=np.float64)
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        self.med_ = np.where(np.isfinite(med), med, 0.0)
        Xf = np.where(np.isfinite(X), X, self.med_)
        self.mu_, self.sd_ = Xf.mean(0), Xf.std(0) + 1e-9
        A = self._design(X)
        y = np.asarray(y, dtype=np.float64)
        w = np.zeros(A.shape[1])
        reg = np.eye(A.shape[1]) * self.l2
        reg[0, 0] = 0.0                      # do not regularise the intercept
        for _ in range(iters):
            p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
            g = A.T @ (p - y) + reg @ w
            H = (A * (p * (1 - p))[:, None]).T @ A + reg
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        self.w_ = w
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(self._design(np.atleast_2d(X)) @ self.w_, -30, 30)))


class Calibrator(Logistic):
    """Logistic regression on the raw values of selected signals (default: all but shortcuts)."""

    def __init__(self, features: list[str] | None = None, l2: float = 1.0):
        super().__init__(l2)
        self.features = list(features or [k for k in FEATURES if k not in SHORTCUTS])
        self.idx = [FEATURES.index(f) for f in self.features]

    def fit(self, X: np.ndarray, y: np.ndarray, iters: int = 50) -> "Calibrator":
        return super().fit(np.asarray(X, dtype=np.float64)[:, self.idx], y, iters)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return super().predict_proba(np.atleast_2d(np.asarray(X, dtype=np.float64))[:, self.idx])

    def coef(self) -> dict[str, float]:
        return dict(zip(self.features, self.w_[1:].tolist()))

    def save(self, path: str | Path) -> None:
        import json
        Path(path).write_text(json.dumps({"features": self.features, "l2": self.l2,
                                          **{k: getattr(self, k).tolist() for k in
                                             ("med_", "mu_", "sd_", "w_")}}, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Calibrator":
        import json
        d = json.loads(Path(path).read_text())
        c = cls(d["features"], d["l2"])
        for k in ("med_", "mu_", "sd_", "w_"):
            setattr(c, k, np.asarray(d[k]))
        return c


def _run_one(name: str, ctx: Context) -> tuple[str, Signal, float]:
    t = time.perf_counter()
    fn = SIGNALS[name][0]
    try:
        s = fn(ctx)
    except Exception as e:  # a failing signal becomes "not applicable" instead of breaking the verdict
        s = Signal(fn.__name__, np.nan, None, {"error": repr(e)})
    return name, s, time.perf_counter() - t


def analyze(path: str | Path, parallel: bool = True, use_metadata: bool = True,
            max_workers: int | None = None, max_seconds: float = MAX_SECONDS,
            thresholds: tuple[float, float] = (0.42, 0.58),
            calibrator: Calibrator | None = None) -> Result:
    t0 = time.perf_counter()
    ctx = build_context(path, max_seconds)
    t_ctx = time.perf_counter() - t0
    names = list(SIGNALS)
    if parallel:
        with ThreadPoolExecutor(max_workers=max_workers or min(8, len(names))) as ex:
            out = list(ex.map(lambda n: _run_one(n, ctx), names))
    else:
        out = [_run_one(n, ctx) for n in names]
    sigs = {n: s for n, s, _ in out}
    # keep results picklable and light: drop the per-lag ACF array
    sigs["REPETITION"].detail.pop("acf", None)
    timings = {n: dt for n, _, dt in out}
    timings["context"] = t_ctx
    w = weights_for(ctx.meta, use_metadata)
    verdict, score, conf = combine(sigs, w, *thresholds)
    res = Result(str(path), verdict, score, conf, sigs, w, timings, ctx.lfcc)
    if calibrator is not None:
        res.score = float(calibrator.predict_proba(feature_vector(res))[0])
        if ctx.meta.ai_markers and use_metadata:   # a declared generator stays conclusive
            res.score = max(res.score, 0.99)
        lo, hi = thresholds
        res.verdict = "AI" if res.score >= hi else "Real" if res.score <= lo else "Inconclusive"
        res.confidence = min(1.0, abs(res.score - 0.5) * 2)
        res.calibrated = True
    timings["total"] = time.perf_counter() - t0
    return res


def _batch_worker(args) -> Result:
    global FFT_WORKERS
    FFT_WORKERS = 1                # one process per core already saturates the CPU
    path, use_metadata, max_seconds = args
    return analyze(path, parallel=False, use_metadata=use_metadata, max_seconds=max_seconds)


def analyze_batch(paths: list[str | Path], workers: int | None = None,
                  use_metadata: bool = True, max_seconds: float = MAX_SECONDS) -> list[Result]:
    """Parallelises ACROSS tracks (processes); within each track the signals run sequentially."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    jobs = [(str(p), use_metadata, max_seconds) for p in paths]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_batch_worker, jobs, chunksize=2))


def explain(r: Result) -> str:
    lines = [f"{Path(r.path).name}: {r.verdict}  (AI score={r.score:.2f}, confidence={r.confidence:.2f}"
             f"{', calibrator verdict' if r.calibrated else ', rule-based'})"]
    for k, s in r.signals.items():
        sc = "  n/a" if s.score is None else f"{s.score:5.2f}"
        lines.append(f"  {k:<20}{s.name:<20} value={s.value:>9.4f}  score={sc}  weight={r.weights[k]:.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        print(explain(analyze(p)))
