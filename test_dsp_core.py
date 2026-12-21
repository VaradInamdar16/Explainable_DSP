"""
Standalone correctness tests for the dsp/ package -- no Streamlit/Plotly
dependency, only numpy/scipy (already required by this project), so this
can be run as-is once requirements.txt is installed.

Run with: python3 test_dsp_core.py
"""
import io
import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dsp import signal_generator as sg
from dsp import filters as flt
from dsp import analysis as an
from dsp import metrics as met
from dsp import explanations as ex

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def expect_raises(name, fn, exc_types=(Exception,)):
    try:
        fn()
        check(name, False, "did not raise")
    except exc_types:
        check(name, True)
    except Exception as e:
        check(name, False, f"raised wrong type: {type(e)} {e}")


print("=" * 70)
print("1. SIGNAL GENERATION")
print("=" * 70)

t = sg.time_vector(2.0, 1000.0)
check("time_vector length", len(t) == 2000, f"len={len(t)}")
check("time_vector spacing", np.isclose(t[1] - t[0], 1.0 / 1000.0))

expect_raises("time_vector too short raises", lambda: sg.time_vector(0.001, 100.0), (sg.SignalError,))
expect_raises("time_vector negative duration raises", lambda: sg.time_vector(-1, 1000), (sg.SignalError,))
expect_raises("time_vector zero fs raises", lambda: sg.time_vector(1, 0), (sg.SignalError,))

x_sine = sg.single_sine(t, freq=50.0, amplitude=2.0)
check("single_sine shape", x_sine.shape == t.shape)
check("single_sine peak ~ amplitude", np.isclose(np.max(np.abs(x_sine)), 2.0, atol=0.01),
      f"peak={np.max(np.abs(x_sine))}")
check("single_sine finite", np.all(np.isfinite(x_sine)))
expect_raises("single_sine rejects non-positive freq", lambda: sg.single_sine(t, freq=0), (sg.SignalError,))

x_multi = sg.multitone(t, freqs=[20, 60, 150], amplitudes=[1.0, 0.5, 0.25])
check("multitone shape", x_multi.shape == t.shape)
check("multitone finite", np.all(np.isfinite(x_multi)))
expect_raises("multitone mismatched lengths raises", lambda: sg.multitone(t, [1, 2], [1.0]), (sg.SignalError,))
expect_raises("multitone empty raises", lambda: sg.multitone(t, [], []), (sg.SignalError,))

x_chirp = sg.chirp_signal(t, f0=20, f1=300)
check("chirp shape", x_chirp.shape == t.shape)
check("chirp finite", np.all(np.isfinite(x_chirp)))
check("chirp bounded", np.max(np.abs(x_chirp)) <= 1.05)

x_comp = sg.composite_signal(t, fundamental=40.0, num_harmonics=4, amplitude=1.5)
check("composite shape", x_comp.shape == t.shape)
check("composite finite", np.all(np.isfinite(x_comp)))
check("composite peak ~ amplitude", np.isclose(np.max(np.abs(x_comp)), 1.5, atol=0.05),
      f"peak={np.max(np.abs(x_comp))}")

print()
print("=" * 70)
print("2. NOISE")
print("=" * 70)

rng = np.random.default_rng(42)
noisy_g, measured_g = sg.add_noise(x_sine, "gaussian", target_snr_db=10.0, rng=rng)
check("add_noise gaussian shape", noisy_g.shape == x_sine.shape)
check("add_noise gaussian measured SNR close to target",
      measured_g is not None and abs(measured_g - 10.0) < 1.5,
      f"measured={measured_g}")

noisy_w, measured_w = sg.add_noise(x_sine, "white", target_snr_db=5.0, rng=rng)
check("add_noise white measured SNR close to target",
      measured_w is not None and abs(measured_w - 5.0) < 1.5, f"measured={measured_w}")

noisy_none, measured_none = sg.add_noise(x_sine, "none", target_snr_db=5.0, rng=rng)
check("add_noise none returns unchanged copy", np.allclose(noisy_none, x_sine))
check("add_noise none measured is None", measured_none is None)

expect_raises("add_noise on zero-power signal raises",
              lambda: sg.add_noise(np.zeros(100), "gaussian", 10.0, rng=rng), (sg.SignalError,))

print()
print("=" * 70)
print("3. WAV I/O")
print("=" * 70)

from scipy.io import wavfile

# mono int16
buf = io.BytesIO()
mono_i16 = (np.sin(2 * np.pi * 440 * np.arange(8000) / 8000.0) * 20000).astype(np.int16)
wavfile.write(buf, 8000, mono_i16)
buf.seek(0)
fs_r, x_r, stereo_r = sg.read_wav(buf)
check("read_wav mono int16 fs", fs_r == 8000.0, f"fs={fs_r}")
check("read_wav mono int16 range", np.max(np.abs(x_r)) <= 1.0001, f"max={np.max(np.abs(x_r))}")
check("read_wav mono int16 finite", np.all(np.isfinite(x_r)))
check("read_wav mono int16 flagged not stereo", stereo_r is False)

# stereo int16
buf2 = io.BytesIO()
stereo = np.stack([mono_i16, -mono_i16], axis=1)
wavfile.write(buf2, 8000, stereo)
buf2.seek(0)
fs_r2, x_r2, stereo_r2 = sg.read_wav(buf2)
check("read_wav stereo -> mono shape", x_r2.ndim == 1, f"ndim={x_r2.ndim}")
check("read_wav stereo -> mono near-zero (opposite channels cancel)",
      np.max(np.abs(x_r2)) < 0.01, f"max={np.max(np.abs(x_r2))}")
check("read_wav stereo flagged correctly", stereo_r2 is True)

# uint8 (unsigned, centered at 128) -- should be recentered to roughly [-1, 1]
buf3 = io.BytesIO()
uint8_sig = (np.sin(2 * np.pi * 100 * np.arange(4000) / 8000.0) * 100 + 128).astype(np.uint8)
wavfile.write(buf3, 8000, uint8_sig)
buf3.seek(0)
fs_r3, x_r3, _ = sg.read_wav(buf3)
check("read_wav uint8 recentred around 0", abs(np.mean(x_r3)) < 0.05, f"mean={np.mean(x_r3):.4f}")
check("read_wav uint8 in range", np.max(np.abs(x_r3)) <= 1.0001, f"max={np.max(np.abs(x_r3))}")

# empty / corrupted
expect_raises("read_wav on garbage bytes raises", lambda: sg.read_wav(io.BytesIO(b"not a wav")),
              (sg.SignalError,))

# round-trip through write_wav_bytes
rt_bytes = sg.write_wav_bytes(x_sine, 1000.0)
rt_fs, rt_x, _ = sg.read_wav(io.BytesIO(rt_bytes))
check("write_wav_bytes round-trips fs", rt_fs == 1000.0)
check("write_wav_bytes round-trips shape/finite", rt_x.shape == x_sine.shape and np.all(np.isfinite(rt_x)))
check("write_wav_bytes preserves waveform shape (high correlation)",
      np.corrcoef(rt_x, x_sine)[0, 1] > 0.999, f"corr={np.corrcoef(rt_x, x_sine)[0, 1]:.5f}")

print()
print("=" * 70)
print("4. FILTER DESIGN + APPLICATION")
print("=" * 70)

fs = 1000.0
t2 = sg.time_vector(3.0, fs)
test_sig = sg.single_sine(t2, freq=30.0, amplitude=1.0) + sg.single_sine(t2, freq=300.0, amplitude=1.0)

for family in ("FIR", "IIR"):
    for ftype, cutoff in [
        ("Low-pass", 100.0),
        ("High-pass", 100.0),
        ("Band-pass", (80.0, 150.0)),
        ("Band-stop", (80.0, 150.0)),
    ]:
        for extra in ([{"window": "Hamming"}] if family == "FIR" else
                       [{"iir_family": "Butterworth"}, {"iir_family": "Chebyshev Type I", "ripple_db": 1.0}]):
            spec = flt.FilterSpec(family=family, filter_type=ftype, order=6, fs=fs, cutoff=cutoff, **extra)
            try:
                designed = flt.design_filter(spec)
                y = flt.apply_filter(designed, test_sig)
                ok = y.shape == test_sig.shape and np.all(np.isfinite(y))
                check(f"design+apply {family} {ftype} {extra}", ok)
            except Exception as e:
                check(f"design+apply {family} {ftype} {extra}", False, f"{e}")
                traceback.print_exc()

# FIR high-pass: order=9 -> numtaps=10 (even) -> must bump to 11 (odd) since
# a high-pass filter needs nonzero gain at Nyquist, which firwin only supports
# for an odd number of taps.
spec_hp_even = flt.FilterSpec(family="FIR", filter_type="High-pass", order=9, fs=fs, cutoff=100.0, window="Hamming")
designed_hp = flt.design_fir(spec_hp_even)
check("FIR High-pass bumps even numtaps to odd", len(designed_hp.b) % 2 == 1 and designed_hp.numtaps_adjusted,
      f"numtaps={len(designed_hp.b)} adjusted={designed_hp.numtaps_adjusted}")

# FIR high-pass: order=10 -> numtaps=11 (already odd) -> no adjustment needed
spec_hp_odd = flt.FilterSpec(family="FIR", filter_type="High-pass", order=10, fs=fs, cutoff=100.0, window="Hamming")
designed_hp2 = flt.design_fir(spec_hp_odd)
check("FIR High-pass leaves already-odd numtaps alone",
      len(designed_hp2.b) == 11 and not designed_hp2.numtaps_adjusted,
      f"numtaps={len(designed_hp2.b)} adjusted={designed_hp2.numtaps_adjusted}")

# Validation errors
expect_raises("cutoff >= Nyquist raises",
              lambda: flt.validate_cutoffs("Low-pass", 500.0, 1000.0), (flt.FilterError,))
expect_raises("negative cutoff raises",
              lambda: flt.validate_cutoffs("Low-pass", -10.0, 1000.0), (flt.FilterError,))
expect_raises("band low >= high raises",
              lambda: flt.validate_cutoffs("Band-pass", (200.0, 100.0), 1000.0), (flt.FilterError,))
expect_raises("band-pass with scalar cutoff raises",
              lambda: flt.validate_cutoffs("Band-pass", 100.0, 1000.0), (flt.FilterError,))

# Zero-phase check: filtering a signal well inside the passband should not shift its peak location
lp_spec = flt.FilterSpec(family="IIR", filter_type="Low-pass", order=4, fs=fs, cutoff=100.0, iir_family="Butterworth")
lp_designed = flt.design_filter(lp_spec)
pure_tone = sg.single_sine(t2, freq=20.0, amplitude=1.0)
filtered_tone = flt.apply_filter(lp_designed, pure_tone)
# cross-correlation lag of near-zero indicates negligible net time shift (zero-phase behavior)
lag = np.argmax(np.correlate(filtered_tone - filtered_tone.mean(), pure_tone - pure_tone.mean(), mode="full")) - (len(pure_tone) - 1)
check("zero-phase filtering: negligible net time shift", abs(lag) <= 1, f"lag={lag} samples")

# Too-short signal should raise, not crash
short_sig = np.random.randn(5)
expect_raises("apply_filter on too-short signal raises",
              lambda: flt.apply_filter(lp_designed, short_sig), (flt.FilterError,))

# Frequency response sanity: passband ~0dB, deep in stopband very negative
freqs_fr, mag_db, phase_deg = flt.frequency_response(lp_designed, worN=4096)
idx_pass = np.argmin(np.abs(freqs_fr - 20))
idx_stop = np.argmin(np.abs(freqs_fr - 400))
check("LPF passband near 0 dB", mag_db[idx_pass] > -1.0, f"{mag_db[idx_pass]:.2f} dB")
check("LPF stopband strongly attenuated", mag_db[idx_stop] < -20.0, f"{mag_db[idx_stop]:.2f} dB")

# Group delay: FIR should be ~constant (linear phase); IIR should vary more
fir_spec = flt.FilterSpec(family="FIR", filter_type="Low-pass", order=40, fs=fs, cutoff=100.0, window="Hamming")
fir_designed = flt.design_filter(fir_spec)
gd_freqs, gd_vals = flt.group_delay(fir_designed, worN=1024)
if gd_vals is not None:
    passband_mask = gd_freqs < 80
    gd_std = np.std(gd_vals[passband_mask])
    check("FIR group delay ~constant in passband", gd_std < 1e-3, f"std={gd_std}")
else:
    check("FIR group delay computed", False, "group_delay returned None")

gd_freqs_iir, gd_vals_iir = flt.group_delay(lp_designed, worN=1024)
check("IIR group delay computed", gd_vals_iir is not None)

# Stability
check("FIR always stable", flt.is_stable(fir_designed))
check("IIR (reasonable order) stable", flt.is_stable(lp_designed))

print()
print("=" * 70)
print("5. FFT / SPECTRAL ANALYSIS")
print("=" * 70)

fs3 = 2000.0
t3 = sg.time_vector(2.0, fs3)
tone = sg.single_sine(t3, freq=123.0, amplitude=3.0)
freqs_fft, mag_fft = an.compute_fft(tone, fs3, nfft=4096)
peak_idx = np.argmax(mag_fft)
check("FFT peak near expected frequency", abs(freqs_fft[peak_idx] - 123.0) < (fs3 / 4096) * 2,
      f"peak at {freqs_fft[peak_idx]:.2f} Hz")
check("FFT peak magnitude near amplitude", abs(mag_fft[peak_idx] - 3.0) < 0.15, f"mag={mag_fft[peak_idx]:.3f}")

# nfft smaller and larger than signal length should not crash
_ = an.compute_fft(tone, fs3, nfft=256)
_ = an.compute_fft(tone, fs3, nfft=len(tone) * 4)
check("FFT with nfft smaller/larger than signal length does not crash", True)

peaks = an.dominant_peaks(freqs_fft, mag_fft, max_peaks=5)
check("dominant_peaks finds the tone", any(abs(f - 123.0) < 2 for f, m in peaks), f"peaks={peaks}")

# zero-variance / tiny arrays should not crash
check("dominant_peaks on flat spectrum returns []", an.dominant_peaks(np.array([0, 1, 2]), np.zeros(3)) == [])

print()
print("=" * 70)
print("6. METRICS")
print("=" * 70)

a = np.array([1.0, 2.0, 3.0, 4.0])
b = np.array([1.0, 2.0, 3.0, 4.0])
c = np.array([1.1, 2.2, 2.8, 4.3])

check("rmse identical signals is 0", met.rmse(a, b) == 0.0)
check("mae identical signals is 0", met.mae(a, b) == 0.0)
check("correlation identical signals is 1", np.isclose(met.correlation(a, b), 1.0))
check("rmse differing signals > 0", met.rmse(a, c) > 0)
check("correlation of constant signal is None",
      met.correlation(np.ones(10), np.arange(10, dtype=float)) is None)

dm_with_ref = met.compute_distortion_metrics(filtered=c, noisy_input=c, clean=a)
check("compute_distortion_metrics with clean ref sets reference_type", dm_with_ref.reference_type == "clean")
check("compute_distortion_metrics with clean ref computes SNRs",
      dm_with_ref.input_snr_db is not None and dm_with_ref.output_snr_db is not None)

dm_no_ref = met.compute_distortion_metrics(filtered=c, noisy_input=a, clean=None)
check("compute_distortion_metrics without clean ref sets reference_type", dm_no_ref.reference_type == "input")
check("compute_distortion_metrics without clean ref has no SNR improvement",
      dm_no_ref.snr_improvement_db is None and dm_no_ref.input_snr_db is None)
check("compute_distortion_metrics without clean ref still computes rmse/mae", dm_no_ref.rmse > 0)

print()
print("=" * 70)
print("7. EXPLANATIONS / GLOSSARY")
print("=" * 70)

for ftype in ("Low-pass", "High-pass", "Band-pass", "Band-stop"):
    s1 = ex.filter_type_summary(ftype)
    s2 = ex.time_domain_effect(ftype)
    s3 = ex.frequency_domain_effect(ftype, 100.0 if ftype in ("Low-pass", "High-pass") else (80.0, 150.0))
    check(f"explanations non-empty for {ftype}", all(len(s) > 10 for s in (s1, s2, s3)))

check("phase_effect FIR mentions linear", "linear" in ex.phase_effect("FIR").lower())
check("phase_effect IIR mentions nonlinear", "nonlinear" in ex.phase_effect("IIR").lower())

order_txt = ex.order_effect_text(31, "FIR", previous_order=15)
check("order_effect_text mentions change", "15" in order_txt and "31" in order_txt)

cutoff_txt = ex.cutoff_effect_text("Low-pass", 100.0, previous_cutoff=50.0)
check("cutoff_effect_text mentions change", "50.0" in cutoff_txt and "100.0" in cutoff_txt)

why = ex.why_did_it_change(lp_spec, has_noise=True)
check("why_did_it_change has all expected keys",
      set(why.keys()) == {"filter_name", "order", "cutoff", "summary", "time_domain", "freq_domain", "phase", "order_effect"})

expected_glossary_keys = {
    "What is a Digital Filter?", "What is FIR?", "What is IIR?", "What is Cutoff Frequency?",
    "What is Filter Order?", "What is Frequency Response?", "What is Phase Response?",
    "What is FFT?", "What is RMSE?", "What is SNR?",
}
check("GLOSSARY has exactly the 10 required entries", set(ex.GLOSSARY.keys()) == expected_glossary_keys,
      f"got {set(ex.GLOSSARY.keys())}")

print()
print("=" * 70)
if FAILURES:
    print(f"RESULT: {len(FAILURES)} FAILURE(S):")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1)
else:
    print("RESULT: ALL CHECKS PASSED")
    sys.exit(0)
