# AI-generated music detector (forensic signals, NumPy)

An **explainable** detector for AI-generated songs (Suno, Udio and other text-to-music models),
written in pure **NumPy/SciPy**. It includes a reproducible experiment on end-to-end synthetic songs
(SONICS, ICLR 2025) vs Creative Commons music (Free Music Archive), with:
- an LFCC baseline;
- a format-shortcut audit;
- leave-one-generator-out tests;
- a compression robustness test.

The 14 signals are independent pure functions. They run in parallel on a shared precomputed
context, and their scores are combined into a verdict: **Real / Inconclusive / AI**. A pure-NumPy
logistic calibrator learns each signal's weight and direction from labelled data.

Companion projects, same design:
- [ai-image-detector](https://github.com/Patotricks15/ai-image-detector)
- [ai-speech-detector](https://github.com/Patotricks15/ai-speech-detector)
- [ai-text-detector](https://github.com/Patotricks15/ai-text-detector)
- the cross-modal [report](https://github.com/Patotricks15/ai-detection-report)
- related, same method applied to LLM evaluation: [llm-contamination-audit](https://github.com/Patotricks15/llm-contamination-audit)

> **TL;DR of the experiment:**
> - **As distributed, the benchmark is solved by the container.** Sample rate or bitrate alone gives AUC 1.00 (SONICS fakes are 16 kHz mono ~37 kbps; FMA songs 44.1 kHz stereo ~256 kbps).
> - **After matching format *and* compression history**, calibrated explainable signals reach AUC 0.85, the LFCC baseline 0.95 and both 0.96, with 0.84–0.95 on generators never seen in training.
> - **The most informative explainable signals:** lower **bicoherence** for AI (the same direction as in the speech project), and less exact **long-range repetition**.
>
> See [Results](#results).

![Spectrograms, format-matched](docs/spectrograms.png)

## Signals

| Key | Measurement | Literature / rationale |
|---|---|---|
| `UPSAMPLE_PEAKS` | comb of fixed peaks at m·sr/k in the detrended PSD, below the content cutoff (dB) | deconvolution artefacts of decoders / neural codecs (Afchar, Meseguer-Brocal & Hennequin, Deezer 2024) |
| `BANDWIDTH` | content cutoff / Nyquist | models trained at 24–32 kHz (confounded by the MP3 low-pass) |
| `HF_RATIO` | E[0.6–0.95·cutoff] / E[0.5–4 kHz] (dB) | spectral bias of generative models |
| `BICOHERENCE` | bias-corrected mean bicoherence, 0–sr/4 | higher-order spectral correlations (AlBadawy, Lyu & Farid 2019) |
| `GLOBAL_VARIANCE` | temporal std of log-mel (dB) | over-smoothing (Toda & Tokuda 2007) |
| `STEREO_WIDTH` | side / mid energy (dB) | generated stereo images (hypothesis) |
| `STEREO_HF_COHERENCE` | L/R magnitude-squared coherence, 4–12 kHz | real rooms and mixes decorrelate HF (hypothesis) |
| `CREST_FACTOR` | peak / RMS (dB) | mastering / limiting (hypothesis) |
| `LOUDNESS_RANGE` | std of 3 s short-term level (dB) | dynamics (hypothesis) |
| `REPETITION` | max long-lag (≥ 3 s) variance-weighted feature autocorrelation | DAW copy-paste vs re-synthesised sections: long-range structure (cf. SONICS) |
| `METADATA` | generator tags inside the ID3 tag | container |
| `BITRATE` ⚠ / `DURATION` ⚠ / `ENCODER_FFMPEG` ⚠ | container properties | **shortcuts**, weight 0, diagnostic only |

The LFCC baseline is also computed: a 60-d embedding with the mean, std and mean |Δ| of 20 linear-frequency cepstral coefficients.

The signals were validated on synthetic audio:
- **REPETITION:** 0.96 for exact copy-paste, 0.66 when 25% of the notes change, 0.47 for unrelated phrases.
- **Stereo width/coherence:** mono (−60 dB / 1.0) vs decorrelated stereo (−7 dB / 0.5).
- **LOUDNESS_RANGE:** 0.02 dB for a constant level vs 7.3 dB for a stepped level.
- **UPSAMPLE_PEAKS, BANDWIDTH and BICOHERENCE:** share their validated implementation with the speech project.

![Per-signal scores and timing for one real/AI pair](docs/signal_scores.png)

## Performance techniques

- **Single precomputation per track** (`Context`):
  - only a 60 s central excerpt is decoded;
  - one STFT per channel over a zero-copy `sliding_window_view` with a batched `rfft`;
  - mid power, log-mel (cached filterbank), Welch PSD, content cutoff and LFCC are derived once and shared.
- **REPETITION for every lag at once:** the variance-weighted autocorrelation of the whole log-mel sequence via one FFT along time (Wiener–Khinchin). That is O(T log T · B) instead of an O(T² · B) self-similarity matrix.
- **Bicoherence of ~1000 frequency pairs in one vectorised product** with cached index triplets and an analytic bias correction.
- **O(T) moving averages** with `cumsum` for short-term loudness.
- **Parallelism:**
  - signals in a `ThreadPoolExecutor`;
  - tracks in a `ProcessPoolExecutor`, with scipy.fft forced to 1 thread per worker to avoid oversubscription;
  - a failing signal degrades to "not applicable".
- **Speed and memory:** ≈ 100 ms per format-matched track in a process batch (~550× real time). Peak memory is < 200 MiB for a 44.1 kHz stereo original.
- **Random access into huge remote ZIPs.** `download_dataset.py` wraps HTTP Range requests in a seekable file object (`HTTPRangeFile`, with an LRU block cache). Python's `zipfile` then reads only the central directory and the sampled members: of FMA *full* (**943 GB**, 106,574 files) and SONICS (10 × 3.5 GB), the total download is < 1 GB.

## Quick start

```bash
git clone https://github.com/Patotricks15/ai-music-detector.git
cd ai-music-detector
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python detector.py path/to/song.mp3            # rule-based verdict + per-signal breakdown
```

```python
import detector as D

res = D.analyze("song.mp3")                     # MP3 / WAV / FLAC / OGG
print(res.verdict, res.score)
print(D.explain(res))

cal = D.Calibrator.load("calibrator.json")      # calibrated on 16 kHz mono ~36 kbps MP3 excerpts
res = D.analyze("song.mp3", calibrator=cal)     # convert inputs to that format for a fair score

results = D.analyze_batch(paths)                # multi-process batch
```

## Reproducing the experiment

```bash
python download_dataset.py --per-generator 20 --real 100    # ~0.9 GB into data/
jupyter nbconvert --to notebook --execute --inplace ai_music_detector_experiment.ipynb
```

| Set | Content |
|---|---|
| **SONICS** test split (Rahman et al., ICLR 2025) | 20 songs each from Suno chirp-v2, chirp-v3, chirp-v3.5, Udio-30s and Udio-120s |
| **FMA full** (Defferrard et al., ISMIR 2017) | 99 untrimmed CC-licensed songs, 11 from each of Pop, Rock, Hip-Hop, Folk, Electronic, Soul-RnB, Country, Blues, Jazz |

**Format-matched protocol (the main condition).** SONICS only distributes 16 kHz mono ~37 kbps MP3s. Every track therefore goes through the same pipeline:
1. central ≤ 60 s excerpt;
2. mono, 16 kHz, same peak level;
3. real tracks get **one extra** ~36 kbps MP3 pass, mirroring the SONICS distribution pass every fake already went through;
4. a final MP3 VBR ~36 kbps encode with the same encoder.

Both classes thus end with **two low-bitrate MP3 generations**. Without step 3, a detector can learn compression history instead of generation artefacts.

The notebook (executed, with all outputs) contains:
1. the format-confound audit;
2. a per-signal visual walkthrough;
3. benchmarks;
4. per-signal and per-generator AUCs;
5. the rule-based verdict;
6. grouped cross-validation, where both SONICS variants of a prompt share a fold;
7. leave-one-generator-out;
8. the Opus robustness test;
9. a `test_music(path_or_url)` helper.

## Results

| Setting | AUC |
|---|---|
| A single container property (sample rate or bitrate), **as distributed** | **1.00** |
| Explainable signals, as distributed (CV) | 1.00 |
| Rule-based verdict (prior thresholds), format-matched | 0.52 |
| Explainable signals, format-matched (CV) | 0.85 |
| Explainable signals + shortcuts, format-matched (CV) | 0.90 |
| LFCC baseline, format-matched (CV) | 0.95 |
| LFCC + explainable signals, format-matched (CV) | 0.96 |

**Generalisation and robustness (format-matched):**

| | explainable signals | LFCC | LFCC + signals |
|---|---|---|---|
| Leave-one-generator-out (mean of 5) | 0.84 | 0.93 | 0.95 |
| … worst held-out generator | 0.70 (Suno v2) | 0.86 (Udio-120s) | 0.90 (Udio-120s) |
| Opus ~24 kbps (CV) | 0.86 | 0.94 | 0.97 |
| Train MP3 → test Opus (CV) | 0.82 | 0.82 | 0.87 |

![Out-of-sample ROC and learned weights](docs/calibrated_roc.png)

Key findings:
1. **Format is the first thing a detector learns.** On the files as distributed, the stereo signals look excellent (AUC 0.98) only because the fakes are mono, and HF_RATIO only because they are 16 kHz.
2. **What survives format matching:**
   * **BICOHERENCE** is lower for AI (the strongest calibrated weight). It is the same direction found in the speech project on WaveFake and ASVspoof.
   * **REPETITION** is lower for AI: sections repeat less exactly, which supports the long-range-structure hypothesis.
   * GLOBAL_VARIANCE and LOUDNESS_RANGE come out *higher* for AI, the opposite of the over-smoothing prior.
   * The rules with prior thresholds are at chance.
3. **The Deezer-style upsampling comb is not measurable at SONICS' distribution quality** (pooled AUC ≈ 0.5). There is a per-generator exception: against Udio-120s it reaches 0.87 (inverted).
4. **Another shortcut, caught in our own robustness test.** Encoding the Opus copy from the *originals* re-exposed the SONICS low-pass and gave LFCC a meaningless AUC of 1.00 (and 0.17 when transferring from MP3). The Opus copy is now derived from the matched MP3.

![Per-generator AUC](docs/per_generator_auc.png)

| Long-range repetition (self-similarity + all-lag ACF) | Class-average spectrum, global variance, short-term loudness |
|---|---|
| ![Repetition](docs/repetition.png) | ![Spectral & dynamics](docs/spectral_dynamics.png) |

![Upsampling comb residual and bicoherence maps](docs/comb_bicoherence.png)

![Raw values per generator](docs/raw_values.png)

## Limitations

- Small sample (199 tracks) of 2024 generators.
- Real music is from independent FMA artists (genres chosen to overlap) and fake music from SONICS prompts, so a style/genre gap remains.
- The Udio-30s excerpts are shorter (33 s), and VBR bitrate still differs per generator. Both are kept as diagnostic shortcuts, excluded from the explainable set.
- Stereo and high-frequency signals cannot really be tested without original-quality generator outputs (44.1/48 kHz stereo). Newer models (Suno v4+, Udio v1.5+, open text-to-music) are not covered.
- The state of the art uses long-context spectrogram transformers (SONICS' SpecTTTra). These signals are best used as a diagnostic and shortcut-audit layer next to such a model.

## Project layout

```
detector.py                          signals, LFCC, parallel runner, verdict, NumPy logistic/calibrator, CLI
download_dataset.py                  SONICS + FMA sampler with HTTP-Range random access into remote ZIPs
ai_music_detector_experiment.ipynb   full experiment with plots and results
calibrator.json                      calibrator fitted on the format-matched set (explainable signals)
data/manifest.csv                    exact track list (generator/genre, license, source archive member)
docs/                                figures used in this README
```

## License

Code: [MIT](LICENSE). Audio is **not** included in this repository; `download_dataset.py` fetches it from the original archives.
- **SONICS:** CC BY-NC 4.0.
- **FMA tracks:** each under its own Creative Commons license, listed per track in `data/manifest.csv`.

Please cite the original datasets and papers if you use these results.
