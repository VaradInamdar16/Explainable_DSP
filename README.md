# Explainable DSP: Visualizing Why a Filter Changes a Signal

An interactive Streamlit application that links **filter specifications**
(family, type, order, cutoff, window) to their **time-domain**,
**frequency-domain**, and **phase-domain** effects on a signal -- built as
an educational/research DSP visualization tool, not a generic
signal-filtering app.

**Objective:** develop visual explanations linking filter specifications to
time/frequency-domain effects, so that changing one parameter (order,
cutoff, window, IIR family) and watching every view update together builds
real intuition for *why* the filtered signal looks the way it does.

## Features

- **Synthetic signal generation:** single sine, multi-tone, chirp (linear
  frequency sweep), and composite (fundamental + harmonics) signals, with
  configurable frequency, amplitude, duration, and sampling frequency.
- **Real signal input:** upload a WAV file (mono or stereo, 8/16/32-bit PCM
  or float); stereo is converted to mono automatically, and basic stats
  (sampling rate, duration, sample count, mean/RMS/peak) are shown.
- **Controlled noise:** Gaussian or white noise added at a target
  signal-to-noise ratio (SNR); the actually realized SNR is measured and
  reported (it will differ slightly from the target due to randomness).
- **FIR filters** (`scipy.signal.firwin`): low-pass, high-pass, band-pass,
  band-stop, with Hamming / Hann / Blackman / Rectangular windows.
- **IIR filters** (`scipy.signal.butter` / `scipy.signal.cheby1`, via
  second-order sections for numerical stability): the same four filter
  types, Butterworth or Chebyshev Type I (with a configurable passband
  ripple).
- **Zero-phase offline filtering** (`filtfilt` / `sosfiltfilt`), so the
  filtered output shown is not time-shifted relative to the input.
- **Time-domain, FFT, magnitude/phase response, and group-delay plots**
  (interactive Plotly charts, each with a built-in PNG-export toolbar
  icon).
- **Dynamically generated explanations** -- a "WHY DID THE SIGNAL CHANGE?"
  panel, and inline notes on order/cutoff changes -- that describe the
  filter that was *actually* designed, never a canned, unrelated paragraph.
- **Signal-distortion metrics:** RMSE, MAE, correlation, input/output SNR,
  and SNR improvement, with an explicit note whenever a metric cannot
  honestly be computed (e.g. no clean reference for an unmodified upload).
- **Compare Filters:** configure two independent filters side by side and
  compare their time-domain output, FFT, magnitude response, and metrics.
- **Experiments / DSP Study:** four predefined sweeps -- effect of filter
  order, effect of cutoff frequency, FIR vs IIR, and FIR window comparison
  -- each downloadable as CSV.
- **Exports:** filtered signal as WAV, analysis data as CSV, metrics as
  CSV, and each experiment's results as CSV.
- **Input validation throughout:** invalid cutoffs, cutoffs at/above
  Nyquist, inverted band edges, signals too short for the chosen filter
  order, corrupt/empty WAV uploads, and non-finite filter output are all
  caught and shown as a clear message -- never a raw crash/traceback.
- **10 short "What is...?" glossary expanders**, placed next to the tab
  where each concept is relevant, for quick viva/exam prep.

## DSP concepts covered

FIR and IIR digital filters, FFT (frequency-domain analysis), frequency
response (magnitude and phase), group delay, linear vs. nonlinear phase,
filter order and its trade-offs, cutoff frequency and Nyquist frequency,
and signal-distortion / quality metrics (RMSE, MAE, correlation, SNR).

## Architecture

```
explainable_dsp/
|
├── app.py                    # Streamlit entry point: wires dsp/ + ui/ into 7 tabs
├── requirements.txt
├── README.md
├── test_dsp_core.py           # standalone correctness tests for dsp/ (numpy/scipy only)
│
├── dsp/                       # pure signal-processing core -- no Streamlit import
│   ├── __init__.py
│   ├── signal_generator.py    # synthetic signals, noise, WAV read/write, basic stats
│   ├── filters.py             # FIR/IIR design, zero-phase apply, freq response,
│   │                          #   group delay, pole-zero/stability check
│   ├── analysis.py            # FFT magnitude spectrum, dominant-peak detection
│   ├── metrics.py             # RMSE / MAE / correlation / SNR / SNR improvement
│   └── explanations.py        # dynamic natural-language explanations + glossary
│
├── ui/                        # Streamlit widgets and Plotly figures
│   ├── __init__.py
│   ├── controls.py             # sidebar / inline widget builders -> FilterSpec, config dicts
│   └── plots.py                # Plotly figure builders (time domain, FFT, freq response, ...)
│
└── sample_data/
    └── README.md               # how to get/generate a test WAV file
```

`dsp/` never imports Streamlit, so every DSP function can be (and is)
tested with plain `numpy`/`scipy` calls, independent of the web UI. `ui/`
never imports from `app.py`. `app.py` is the only place that wires
Streamlit widgets to `dsp/` calls to Plotly figures.

## Installation

```bash
pip install -r requirements.txt
```

(Python 3.10+ recommended.)

## How to run

```bash
streamlit run app.py
```

This opens the dashboard in your browser (typically `http://localhost:8501`).

To run the DSP correctness tests on their own (no Streamlit needed):

```bash
python3 test_dsp_core.py
```

## How to use

1. **Signal Settings** (sidebar): choose a synthetic signal type and its
   parameters, or upload a WAV file. Add Gaussian/white noise at a target
   SNR if you want to see denoising in action.
2. **Filter Settings** (sidebar): choose FIR or IIR, a filter type
   (low/high/band-pass/band-stop), cutoff(s), order, and (for FIR) a
   window or (for IIR) Butterworth/Chebyshev Type I.
3. Explore the tabs:
   - **Signal** -- overview and stats of the input.
   - **Filter** -- the filter you configured, in plain language, plus
     order/cutoff explanations that update as you change them.
   - **Time & Frequency Analysis** -- time-domain and FFT plots, dominant
     frequencies, the metrics dashboard, and exports.
   - **Filter Response** -- magnitude/phase response and group delay.
   - **Explainability** -- the "WHY DID THE SIGNAL CHANGE?" panel.
   - **Experiments** -- Compare Filters, plus the four predefined studies.
   - **About Project** -- objective, technology, and references.

## Mathematical formulas

**Discrete Fourier Transform (computed via the FFT):**

```
X[k] = sum_{n=0}^{N-1} x[n] * e^(-j 2*pi*k*n / N)
```

**Root Mean Squared Error:**

```
RMSE = sqrt( (1/N) * sum( (x[n] - y[n])^2 ) )
```

**Mean Absolute Error:**

```
MAE = (1/N) * sum( |x[n] - y[n]| )
```

**Signal-to-Noise Ratio (dB):**

```
SNR = 10 * log10( P_signal / P_noise )
```

**Cutoff / Nyquist frequency:** the cutoff frequency is where a filter's
response transitions between its passband and stopband; it must always be
below the Nyquist frequency `fs / 2`, since that is the highest frequency a
sampled signal at rate `fs` can unambiguously represent.

**Frequency response:** obtained by evaluating the filter's transfer
function `H(z)` on the unit circle, `z = e^(j*omega)`, giving a complex
number per frequency whose magnitude and angle are the magnitude and phase
response respectively (`scipy.signal.freqz` / `sosfreqz`).

## Experiments

Run from the **Experiments** tab; each is downloadable as CSV:

1. **Effect of filter order** -- sweeps an FIR filter (at the sidebar's
   current type/cutoff) over 5, 15, 31, 51, and 81 taps, plotting RMSE,
   output SNR, runtime, and three overlaid magnitude responses to show the
   transition sharpening as order increases.
2. **Effect of cutoff frequency** -- sweeps 5 cutoff values (at the
   sidebar's current family/type/order) and plots RMSE vs. cutoff.
3. **FIR vs IIR** -- a matched-cutoff comparison of FIR (order 30, Hamming
   window) vs. IIR Butterworth (order 4), showing that IIR reaches a
   comparable sharpness at a much lower order, at the cost of a nonlinear
   phase response.
4. **FIR window comparison** -- Rectangular, Hamming, Hann, and Blackman
   windows at matched order/cutoff, overlaid as magnitude responses to
   compare transition width and stopband ripple.

## Evaluation metrics

Per the project's evaluation criteria, user/task-accuracy studies are
optional and not included; **signal-distortion metrics** are included
throughout (Time & Frequency Analysis tab, Compare Filters, and every
experiment):

| Metric | Meaning |
|---|---|
| RMSE | typical size of the sample-by-sample difference |
| MAE | mean absolute sample-by-sample difference |
| Correlation | how closely the filtered signal's shape tracks the reference |
| Input SNR | SNR of the noisy signal relative to the clean reference |
| Output SNR | SNR of the filtered signal relative to the clean reference |
| SNR Improvement | Output SNR − Input SNR |

When a synthetic signal is used, the clean signal generated before noise
was added is the reference. When a WAV file is uploaded **without**
adding synthetic noise on top of it, there is no known ground truth, so
RMSE/MAE/correlation are instead computed against the original upload
(i.e. "how much did filtering change the audio"), and the app states
plainly that **"Reference signal unavailable; reference-based SNR
improvement cannot be calculated"** rather than fabricating a number.

## Project limitations

- Metrics and explanations are pedagogical aids, not a substitute for a
  full quantitative DSP evaluation.
- "Composite signal" is a fixed harmonic series (fundamental + `k`
  harmonics at `1/k` amplitude), not an arbitrary user-drawn spectrum.
- The four predefined experiments use fixed, illustrative parameter
  choices (e.g. FIR order 30 / IIR order 4 for the FIR-vs-IIR study)
  rather than an exhaustive search.
- Plot-to-image export uses each chart's built-in Plotly toolbar (camera
  icon) rather than a separate server-side export button, to avoid an
  extra, fragile dependency (`kaleido`) for a mini-project.
- Very large WAV uploads (e.g. several minutes at 44.1 kHz) will work but
  will make zero-phase filtering and plotting noticeably slower, since the
  Streamlit caching in this app is scoped to the four experiment sweeps
  rather than every intermediate computation.

## Future scope

- Additional filter families (elliptic, Bessel) and FIR design methods
  (Parks-McClellan/`remez`, least-squares).
- Real-time / streaming filtering mode (as opposed to the offline,
  zero-phase mode used throughout this project) to demonstrate causal
  group delay directly.
- A user/task-accuracy study (e.g. asking users to identify a filter type
  from its plots alone), which the project brief marks as optional.
- Batch processing of multiple uploaded files for the Experiments tab.

## References

Agrawal, A., & Sahu, O. P. (2013). Two-Channel Quadrature Mirror Filter
Bank: An Overview. *International Scholarly Research Notices*.
DOI: [10.1155/2013/815619](https://doi.org/10.1155/2013/815619)

SciPy: Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy
1.0: Fundamental Algorithms for Scientific Computing in Python. *Nature
Methods*, 17, 261-272. -- the open-source signal-processing library
(`scipy.signal`, `scipy.io.wavfile`) this project's filter design,
filtering, and frequency-response analysis are built on.
