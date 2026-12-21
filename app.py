"""
Explainable DSP -- Streamlit entry point.

Digital Filter Visualization & Analysis: an interactive tool for exploring
how FIR/IIR filter specifications (family, type, order, cutoff, window)
shape a signal in the time domain, frequency domain, and phase domain.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from dsp import signal_generator as sg
from dsp import filters as flt
from dsp import analysis as an
from dsp import metrics as met
from dsp import explanations as ex
from ui.controls import (
    render_signal_controls, render_filter_controls, render_analysis_controls,
    NOISE_TYPE_MAP,
)
from ui.plots import (
    plot_time_domain, plot_fft, plot_frequency_response, plot_multi_magnitude,
    plot_experiment_line,
)

ORDER_SWEEP = [4, 14, 30, 50, 80]  # FIR *orders*; numtaps = order + 1 -> 5, 15, 31, 51, 81 taps


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def fmt(value, decimals: int = 4, suffix: str = "") -> str:
    """Format a metric for display, without ever fabricating a number."""
    if value is None:
        return "N/A"
    if isinstance(value, float) and not np.isfinite(value):
        return "N/A"
    return f"{value:.{decimals}f}{suffix}"


def _cutoff_str(cutoff) -> str:
    if isinstance(cutoff, tuple):
        return f"{cutoff[0]:.1f}-{cutoff[1]:.1f} Hz"
    return f"{cutoff:.1f} Hz"


def short_filter_label(designed: flt.DesignedFilter) -> str:
    spec = designed.spec
    return f"FIR ({spec.window})" if spec.family == "FIR" else spec.iir_family


def describe_filter(designed: flt.DesignedFilter) -> str:
    spec = designed.spec
    if spec.family == "FIR":
        order_s = f"order {spec.order} ({len(designed.b)} taps)"
    else:
        order_s = f"order {spec.order}"
    return f"{short_filter_label(designed)} · {spec.filter_type} · {order_s} · cutoff {_cutoff_str(spec.cutoff)}"


def glossary_expander(container, key: str) -> None:
    exp = container.expander(key)
    exp.write(ex.GLOSSARY[key])


@dataclass
class SignalBundle:
    t: np.ndarray
    clean: Optional[np.ndarray]
    noisy: np.ndarray
    fs: float
    has_reference: bool
    has_noise: bool
    measured_input_snr: Optional[float]
    warnings: list


def build_signal(cfg: dict) -> SignalBundle:
    """Turn the sidebar's signal config into concrete arrays. May call
    st.stop() for an "Upload Signal" source with no file yet, or on a WAV
    read error -- both are shown to the user via st.error/st.info first."""
    warnings: list = []

    if cfg["source"] == "Synthetic Signal":
        fs, duration = cfg["fs"], cfg["duration"]
        t = sg.time_vector(duration, fs)
        sig_type = cfg["sig_type"]

        if sig_type == "Single sine":
            clean = sg.single_sine(t, cfg["freq"], cfg["amp"])
        elif sig_type == "Multi-tone":
            clean = sg.multitone(t, cfg["freqs"], cfg["amps"])
        elif sig_type == "Chirp":
            clean = sg.chirp_signal(t, cfg["f0"], cfg["f1"])
        else:  # Composite signal
            clean = sg.composite_signal(t, cfg["fundamental"], cfg["num_harmonics"], cfg["amp"])

        noisy, measured = sg.add_noise(clean, NOISE_TYPE_MAP[cfg["noise_type"]], cfg["target_snr_db"])
        has_noise = cfg["noise_type"] != "None"
        return SignalBundle(t=t, clean=clean, noisy=noisy, fs=fs, has_reference=True,
                              has_noise=has_noise, measured_input_snr=measured, warnings=warnings)

    # -- Upload Signal --
    uploaded = cfg.get("uploaded_file")
    if uploaded is None:
        st.info("Upload a WAV file in the sidebar to continue, or switch to a Synthetic Signal.")
        st.stop()
    try:
        fs, x, was_stereo = sg.read_wav(uploaded)
    except sg.SignalError as e:
        st.error(str(e))
        st.stop()
    if was_stereo:
        warnings.append("Stereo input detected; converted to mono by averaging channels.")
    t = np.arange(len(x)) / fs

    if cfg["noise_type"] == "None":
        return SignalBundle(t=t, clean=None, noisy=x, fs=fs, has_reference=False,
                              has_noise=False, measured_input_snr=None, warnings=warnings)

    try:
        noisy, measured = sg.add_noise(x, NOISE_TYPE_MAP[cfg["noise_type"]], cfg["target_snr_db"])
    except sg.SignalError as e:
        st.error(str(e))
        st.stop()
    warnings.append("Synthetic noise was layered on top of the uploaded audio; the original "
                      "upload is used as the clean reference for the metrics below.")
    return SignalBundle(t=t, clean=x, noisy=noisy, fs=fs, has_reference=True,
                          has_noise=True, measured_input_snr=measured, warnings=warnings)


# ----------------------------------------------------------------------------
# Cached experiment sweeps (pure functions of their arguments -> safe to cache)
# ----------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def run_order_sweep(filter_type: str, cutoff, fs: float, noisy: np.ndarray,
                      clean: Optional[np.ndarray], window: str):
    rows, freq_responses = [], {}
    for order in ORDER_SWEEP:
        t0 = time.perf_counter()
        spec = flt.FilterSpec(family="FIR", filter_type=filter_type, order=order, fs=fs,
                                 cutoff=cutoff, window=window)
        designed = flt.design_filter(spec)
        y = flt.apply_filter(designed, noisy)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        dm = met.compute_distortion_metrics(y, noisy, clean)
        rows.append({"Order": order, "Taps": len(designed.b), "RMSE": dm.rmse,
                       "Correlation": dm.correlation, "Output SNR (dB)": dm.output_snr_db,
                       "Runtime (ms)": round(elapsed_ms, 3)})
        if order in (ORDER_SWEEP[0], ORDER_SWEEP[len(ORDER_SWEEP) // 2], ORDER_SWEEP[-1]):
            freqs, mag_db, _ = flt.frequency_response(designed)
            freq_responses[f"{len(designed.b)} taps"] = (freqs, mag_db)
    return pd.DataFrame(rows), freq_responses


@st.cache_data(show_spinner=False)
def run_cutoff_sweep(family: str, filter_type: str, order: int, fs: float, noisy: np.ndarray,
                       clean: Optional[np.ndarray], window: Optional[str],
                       iir_family: Optional[str], ripple_db: Optional[float]):
    nyq = fs / 2.0
    if filter_type in ("Band-pass", "Band-stop"):
        centers = np.linspace(nyq * 0.15, nyq * 0.6, 5)
        half_width = nyq * 0.05
        cutoffs = [(float(max(1.0, c - half_width)), float(min(nyq - 1.0, c + half_width)))
                    for c in centers]
    else:
        cutoffs = [float(c) for c in np.linspace(nyq * 0.05, nyq * 0.7, 5)]

    rows = []
    for c in cutoffs:
        spec = flt.FilterSpec(family=family, filter_type=filter_type, order=order, fs=fs,
                                 cutoff=c, window=window, iir_family=iir_family, ripple_db=ripple_db)
        designed = flt.design_filter(spec)
        y = flt.apply_filter(designed, noisy)
        dm = met.compute_distortion_metrics(y, noisy, clean)
        label = f"{c[0]:.0f}-{c[1]:.0f}" if isinstance(c, tuple) else f"{c:.0f}"
        rows.append({"Cutoff (Hz)": label, "RMSE": dm.rmse, "Correlation": dm.correlation,
                       "Output SNR (dB)": dm.output_snr_db})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def run_fir_vs_iir(cutoff, filter_type: str, fs: float, noisy: np.ndarray,
                     clean: Optional[np.ndarray], fir_order: int = 30, fir_window: str = "Hamming",
                     iir_order: int = 4):
    fir_spec = flt.FilterSpec(family="FIR", filter_type=filter_type, order=fir_order, fs=fs,
                                 cutoff=cutoff, window=fir_window)
    iir_spec = flt.FilterSpec(family="IIR", filter_type=filter_type, order=iir_order, fs=fs,
                                 cutoff=cutoff, iir_family="Butterworth")
    fir_designed = flt.design_filter(fir_spec)
    iir_designed = flt.design_filter(iir_spec)
    y_fir = flt.apply_filter(fir_designed, noisy)
    y_iir = flt.apply_filter(iir_designed, noisy)
    dm_fir = met.compute_distortion_metrics(y_fir, noisy, clean)
    dm_iir = met.compute_distortion_metrics(y_iir, noisy, clean)
    fr_fir = flt.frequency_response(fir_designed)
    fr_iir = flt.frequency_response(iir_designed)
    return dict(y_fir=y_fir, y_iir=y_iir, dm_fir=dm_fir, dm_iir=dm_iir,
                 fr_fir=fr_fir, fr_iir=fr_iir, fir_designed=fir_designed, iir_designed=iir_designed)


@st.cache_data(show_spinner=False)
def run_window_comparison(cutoff_lp: float, fs: float, noisy: np.ndarray,
                            clean: Optional[np.ndarray], order: int = 30):
    windows = list(flt.FIR_WINDOWS.keys())
    rows, freq_responses = [], {}
    for w in windows:
        spec = flt.FilterSpec(family="FIR", filter_type="Low-pass", order=order, fs=fs,
                                 cutoff=cutoff_lp, window=w)
        designed = flt.design_filter(spec)
        y = flt.apply_filter(designed, noisy)
        dm = met.compute_distortion_metrics(y, noisy, clean)
        freqs, mag_db, _ = flt.frequency_response(designed)
        freq_responses[w] = (freqs, mag_db)
        rows.append({"Window": w, "RMSE": dm.rmse, "Correlation": dm.correlation,
                       "Output SNR (dB)": dm.output_snr_db})
    return pd.DataFrame(rows), freq_responses


# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------

def render_signal_tab(bundle: SignalBundle) -> None:
    st.subheader("Signal Overview")
    for w in bundle.warnings:
        st.info(w)

    stats = sg.basic_stats(bundle.noisy, bundle.fs)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sampling rate", f"{stats.fs:.0f} Hz")
    c2.metric("Duration", f"{stats.duration:.3f} s")
    c3.metric("Samples", f"{stats.num_samples}")
    c4.metric("Input SNR", f"{bundle.measured_input_snr:.1f} dB"
                if bundle.measured_input_snr is not None else "N/A")

    c5, c6, c7 = st.columns(3)
    c5.metric("Mean", f"{stats.mean:.4f}")
    c6.metric("RMS", f"{stats.rms:.4f}")
    c7.metric("Peak", f"{stats.peak:.4f}")

    fig = plot_time_domain(bundle.t, {
        "Clean": bundle.clean if bundle.has_reference else None,
        "Noisy": bundle.noisy,
    }, "Input Signal")
    st.plotly_chart(fig, use_container_width=True, key="signal_tab_time")

    if not bundle.has_reference:
        st.caption("No clean reference is available for an uploaded signal unless synthetic "
                     "noise is layered on top of it in the sidebar's Noise section.")


def render_filter_tab(designed: flt.DesignedFilter, prev_order: Optional[int],
                        prev_cutoff) -> None:
    spec = designed.spec
    st.subheader("Filter Configuration")
    st.info(describe_filter(designed))
    if designed.numtaps_adjusted:
        st.caption(f"This filter type needs an odd number of taps for a valid design, so the "
                     f"tap count was bumped up by one internally (now {len(designed.b)} taps).")
    st.write("Zero-phase filtering (`filtfilt` for FIR, `sosfiltfilt` for IIR) is used here for "
                "offline analysis, so the filtered output shown is not time-shifted relative to "
                "the input signal -- appropriate for this kind of analysis, but not how a "
                "real-time streaming system would apply the same filter.")

    st.markdown("#### Effect of increasing filter order")
    st.write(ex.order_effect_text(spec.order, spec.family, previous_order=prev_order))

    st.markdown("#### Cutoff frequency")
    st.write(ex.cutoff_effect_text(spec.filter_type, spec.cutoff, previous_cutoff=prev_cutoff))

    st.markdown("---")
    glossary_expander(st, "What is a Digital Filter?")
    glossary_expander(st, "What is FIR?")
    glossary_expander(st, "What is IIR?")
    glossary_expander(st, "What is Cutoff Frequency?")
    glossary_expander(st, "What is Filter Order?")


def render_time_freq_tab(bundle: SignalBundle, filtered: np.ndarray, nfft: int, n_display: int,
                           dm: met.DistortionMetrics) -> None:
    st.subheader("Time Domain")
    n = min(n_display, len(bundle.noisy))
    fig_t = plot_time_domain(bundle.t[:n], {
        "Clean": bundle.clean[:n] if bundle.has_reference else None,
        "Noisy": bundle.noisy[:n],
        "Filtered": filtered[:n],
    }, f"Time Domain (first {n} of {len(bundle.noisy)} samples)")
    st.plotly_chart(fig_t, use_container_width=True, key="tf_time")

    st.subheader("Frequency Domain (FFT)")
    freqs, mag_n = an.compute_fft(bundle.noisy, bundle.fs, nfft)
    _, mag_f = an.compute_fft(filtered, bundle.fs, nfft)
    spectra = {"Noisy": mag_n, "Filtered": mag_f}
    if bundle.has_reference:
        _, mag_c = an.compute_fft(bundle.clean, bundle.fs, nfft)
        spectra = {"Clean": mag_c, **spectra}
    peaks = an.dominant_peaks(freqs, mag_f, max_peaks=5)
    st.plotly_chart(plot_fft(freqs, spectra, "FFT Magnitude Spectrum", peaks=peaks),
                       use_container_width=True, key="tf_fft")
    if peaks:
        st.markdown("**Dominant frequencies (filtered signal)**")
        st.dataframe(pd.DataFrame(peaks, columns=["Frequency (Hz)", "Magnitude"]),
                        use_container_width=True, hide_index=True)

    st.subheader("Signal Distortion Metrics")
    rows = [
        ("RMSE", fmt(dm.rmse)),
        ("MAE", fmt(dm.mae)),
        ("Correlation", fmt(dm.correlation)),
        ("Input SNR", fmt(dm.input_snr_db, 1, " dB")),
        ("Output SNR", fmt(dm.output_snr_db, 1, " dB")),
        ("SNR Improvement", fmt(dm.snr_improvement_db, 1, " dB")),
    ]
    df_metrics = pd.DataFrame(rows, columns=["Metric", "Value"])
    st.table(df_metrics)
    st.caption(dm.note)

    st.markdown("---")
    glossary_expander(st, "What is FFT?")
    glossary_expander(st, "What is RMSE?")
    glossary_expander(st, "What is SNR?")

    st.subheader("Export")
    colx, coly, colz = st.columns(3)
    colx.download_button("Filtered signal (WAV)", sg.write_wav_bytes(filtered, bundle.fs),
                            "filtered_signal.wav", "audio/wav", key="dl_wav")
    df_data = pd.DataFrame({"time_s": bundle.t, "noisy": bundle.noisy, "filtered": filtered})
    if bundle.has_reference:
        df_data.insert(1, "clean", bundle.clean)
    coly.download_button("Analysis data (CSV)", df_data.to_csv(index=False).encode(),
                            "analysis_data.csv", "text/csv", key="dl_data")
    colz.download_button("Metrics (CSV)", df_metrics.to_csv(index=False).encode(),
                            "metrics.csv", "text/csv", key="dl_metrics")


def render_filter_response_tab(designed: flt.DesignedFilter) -> None:
    spec = designed.spec
    st.subheader("Filter Frequency Response")
    freqs, mag_db, phase_deg = flt.frequency_response(designed, worN=4096)
    fig = plot_frequency_response(freqs, mag_db, phase_deg, cutoff=spec.cutoff,
                                     title_prefix=short_filter_label(designed))
    st.plotly_chart(fig, use_container_width=True, key="fr_plot")

    st.markdown(f"**Linear phase:** "
                  f"{'Yes -- FIR with symmetric coefficients' if designed.is_fir else 'No -- IIR'}")
    st.write(ex.phase_effect(spec.family))

    gd_freqs, gd_vals = flt.group_delay(designed)
    if gd_vals is not None:
        st.plotly_chart(
            plot_experiment_line(gd_freqs, gd_vals * 1000.0, "Frequency (Hz)",
                                    "Group delay (ms)", "Group Delay"),
            use_container_width=True, key="fr_groupdelay")

    if not designed.is_fir:
        stable = flt.is_stable(designed)
        if stable:
            st.success("Pole-stability check passed: all poles lie inside the unit circle.")
        else:
            st.error("Pole-stability check FAILED: this configuration is not stable. Try a "
                       "lower order or a different cutoff.")

    st.markdown("---")
    phase_exp = st.expander("What is phase distortion?")
    phase_exp.write(ex.phase_distortion_explainer())
    glossary_expander(st, "What is Frequency Response?")
    glossary_expander(st, "What is Phase Response?")


def render_explainability_tab(designed: flt.DesignedFilter, bundle: SignalBundle) -> None:
    spec = designed.spec
    st.subheader("WHY DID THE SIGNAL CHANGE?")
    panel = ex.why_did_it_change(spec, has_noise=bundle.has_noise)

    c1, c2, c3 = st.columns(3)
    c1.metric("Filter", panel["filter_name"])
    c2.metric("Order", panel["order"])
    c3.metric("Cutoff", panel["cutoff"])

    st.markdown("**What happened?**")
    st.write(panel["summary"])
    st.markdown("**Time-domain effect**")
    st.write(panel["time_domain"])
    st.markdown("**Frequency-domain effect**")
    st.write(panel["freq_domain"])
    st.markdown("**Phase effect**")
    st.write(panel["phase"])
    st.markdown("**Order effect**")
    st.write(panel["order_effect"])


def render_experiments_tab(bundle: SignalBundle, main_spec: flt.FilterSpec) -> None:
    st.subheader("Compare Filters")
    st.caption("Configure two independent filters and compare their effect on the same "
                 "(noisy) input signal.")
    colA, colB = st.columns(2)
    specA = render_filter_controls(colA, bundle.fs, key_prefix="cmpA_", default_order=30,
                                      title="Filter A")
    specB = render_filter_controls(colB, bundle.fs, key_prefix="cmpB_", default_order=4,
                                      title="Filter B")

    clean_ref = bundle.clean if bundle.has_reference else None

    if st.button("Run comparison", key="run_compare"):
        try:
            designedA = flt.design_filter(specA)
            designedB = flt.design_filter(specB)
            yA = flt.apply_filter(designedA, bundle.noisy)
            yB = flt.apply_filter(designedB, bundle.noisy)
        except flt.FilterError as e:
            st.error(str(e))
        else:
            st.plotly_chart(
                plot_time_domain(bundle.t, {"Noisy": bundle.noisy, "Filter A": yA, "Filter B": yB},
                                    "Comparison — Time Domain"),
                use_container_width=True, key="cmp_time")

            freqs, magA = an.compute_fft(yA, bundle.fs, 2048)
            _, magB = an.compute_fft(yB, bundle.fs, 2048)
            st.plotly_chart(plot_fft(freqs, {"Filter A": magA, "Filter B": magB},
                                        "Comparison — FFT"),
                                use_container_width=True, key="cmp_fft")

            frA = flt.frequency_response(designedA)
            frB = flt.frequency_response(designedB)
            st.plotly_chart(
                plot_multi_magnitude({"Filter A": frA[:2], "Filter B": frB[:2]},
                                        "Comparison — Magnitude Response"),
                use_container_width=True, key="cmp_magresp")

            dmA = met.compute_distortion_metrics(yA, bundle.noisy, clean_ref)
            dmB = met.compute_distortion_metrics(yB, bundle.noisy, clean_ref)
            df_cmp = pd.DataFrame({
                "Metric": ["Family", "Order", "RMSE", "MAE", "Correlation",
                             "Output SNR (dB)", "SNR Improvement (dB)"],
                "Filter A": [specA.family, specA.order, fmt(dmA.rmse), fmt(dmA.mae),
                               fmt(dmA.correlation), fmt(dmA.output_snr_db, 1, " dB"),
                               fmt(dmA.snr_improvement_db, 1, " dB")],
                "Filter B": [specB.family, specB.order, fmt(dmB.rmse), fmt(dmB.mae),
                               fmt(dmB.correlation), fmt(dmB.output_snr_db, 1, " dB"),
                               fmt(dmB.snr_improvement_db, 1, " dB")],
            })
            st.table(df_cmp)
            st.caption(dmA.note)
            st.download_button("Download comparison as CSV", df_cmp.to_csv(index=False).encode(),
                                  "filter_comparison.csv", "text/csv", key="dl_compare")

    st.divider()
    st.subheader("Experiments / DSP Study")
    st.caption("Predefined studies that sweep one parameter at a time to build intuition, "
                 "using the current signal and (where relevant) the main sidebar's cutoff.")

    experiment = st.selectbox("Choose an experiment", [
        "1. Effect of filter order",
        "2. Effect of cutoff frequency",
        "3. FIR vs IIR",
        "4. FIR window comparison",
    ], key="experiment_choice")

    if experiment.startswith("1"):
        st.write(f"Sweeping FIR {main_spec.filter_type} order over "
                    f"{[o + 1 for o in ORDER_SWEEP]} taps at the sidebar's current cutoff "
                    f"({_cutoff_str(main_spec.cutoff)}).")
        if st.button("Run experiment", key="run_exp1"):
            df, freq_responses = run_order_sweep(main_spec.filter_type, main_spec.cutoff,
                                                     bundle.fs, bundle.noisy, clean_ref,
                                                     main_spec.window or "Hamming")
            st.dataframe(df, use_container_width=True, hide_index=True)
            c1, c2 = st.columns(2)
            c1.plotly_chart(plot_experiment_line(df["Order"], df["RMSE"], "Order", "RMSE",
                                                     "RMSE vs Filter Order"),
                                use_container_width=True, key="exp1_rmse")
            if df["Output SNR (dB)"].notna().any():
                c2.plotly_chart(plot_experiment_line(df["Order"], df["Output SNR (dB)"], "Order",
                                                         "SNR (dB)", "Output SNR vs Order"),
                                    use_container_width=True, key="exp1_snr")
            else:
                c2.info("Reference signal unavailable; reference-based SNR cannot be calculated.")
            st.plotly_chart(plot_multi_magnitude(freq_responses,
                                                     "Transition Sharpening with Increasing Order"),
                                use_container_width=True, key="exp1_freqresp")
            st.download_button("Download results as CSV", df.to_csv(index=False).encode(),
                                  "experiment_order_sweep.csv", "text/csv", key="dl_exp1")

    elif experiment.startswith("2"):
        st.write(f"Sweeping cutoff frequency for the current filter "
                    f"({main_spec.family} {main_spec.filter_type}, order {main_spec.order}).")
        if st.button("Run experiment", key="run_exp2"):
            df = run_cutoff_sweep(main_spec.family, main_spec.filter_type, main_spec.order,
                                     bundle.fs, bundle.noisy, clean_ref, main_spec.window,
                                     main_spec.iir_family, main_spec.ripple_db)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.plotly_chart(plot_experiment_line(df["Cutoff (Hz)"], df["RMSE"], "Cutoff (Hz)",
                                                     "RMSE", "RMSE vs Cutoff Frequency"),
                                use_container_width=True, key="exp2_rmse")
            st.download_button("Download results as CSV", df.to_csv(index=False).encode(),
                                  "experiment_cutoff_sweep.csv", "text/csv", key="dl_exp2")

    elif experiment.startswith("3"):
        st.write(f"Comparing FIR (order 30, Hamming window) vs IIR Butterworth (order 4) at "
                    f"matched cutoff {_cutoff_str(main_spec.cutoff)}, {main_spec.filter_type}.")
        if st.button("Run experiment", key="run_exp3"):
            res = run_fir_vs_iir(main_spec.cutoff, main_spec.filter_type, bundle.fs,
                                    bundle.noisy, clean_ref)
            st.plotly_chart(
                plot_time_domain(bundle.t, {"Noisy": bundle.noisy, "FIR": res["y_fir"],
                                               "IIR": res["y_iir"]}, "FIR vs IIR — Time Domain"),
                use_container_width=True, key="exp3_time")
            st.plotly_chart(
                plot_multi_magnitude({"FIR (order 30)": res["fr_fir"][:2],
                                         "IIR Butterworth (order 4)": res["fr_iir"][:2]},
                                        "FIR vs IIR — Magnitude Response"),
                use_container_width=True, key="exp3_freqresp")
            df3 = pd.DataFrame({
                "Metric": ["Order", "Taps / poles", "RMSE", "Correlation", "Output SNR (dB)"],
                "FIR": [30, len(res["fir_designed"].b), fmt(res["dm_fir"].rmse),
                          fmt(res["dm_fir"].correlation), fmt(res["dm_fir"].output_snr_db, 1, " dB")],
                "IIR (Butterworth)": [4, 4, fmt(res["dm_iir"].rmse),
                                         fmt(res["dm_iir"].correlation),
                                         fmt(res["dm_iir"].output_snr_db, 1, " dB")],
            })
            st.table(df3)
            st.caption("IIR filters typically reach a comparable transition sharpness at a "
                         "much lower order than FIR, at the cost of a nonlinear phase response.")
            st.download_button("Download results as CSV", df3.to_csv(index=False).encode(),
                                  "experiment_fir_vs_iir.csv", "text/csv", key="dl_exp3")

    else:
        cutoff_lp = main_spec.cutoff if not isinstance(main_spec.cutoff, tuple) else bundle.fs * 0.1
        st.write(f"Comparing FIR window functions at order 30, low-pass, cutoff "
                    f"{cutoff_lp:.0f} Hz.")
        if st.button("Run experiment", key="run_exp4"):
            df, freq_responses = run_window_comparison(cutoff_lp, bundle.fs, bundle.noisy, clean_ref)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.plotly_chart(plot_multi_magnitude(freq_responses,
                                                     "Window Comparison — Magnitude Response"),
                                use_container_width=True, key="exp4_freqresp")
            st.download_button("Download results as CSV", df.to_csv(index=False).encode(),
                                  "experiment_window_comparison.csv", "text/csv", key="dl_exp4")


def render_about_tab() -> None:
    st.subheader("Explainable DSP: Visualizing Why a Filter Changes a Signal")
    st.write("**Objective:** Develop visual explanations linking filter specifications to "
                "time/frequency-domain effects.")
    st.markdown("**DSP concepts covered:** FIR, IIR, FFT, frequency response, phase response, "
                  "digital filtering.")
    st.markdown("**Technology:** Python, Streamlit, NumPy, SciPy, Plotly.")
    st.markdown("**Expected contribution:** an interactive, interpretable DSP visualization "
                  "tool paired with a small structured study (order/cutoff sweeps, FIR vs IIR, "
                  "window comparison).")
    st.markdown("---")
    st.markdown("**Reference**")
    st.write("Agrawal, A., & Sahu, O. P. (2013). Two-Channel Quadrature Mirror Filter Bank: "
                "An Overview. DOI: [10.1155/2013/815619](https://doi.org/10.1155/2013/815619)")
    st.write("Filter design and analysis in this project use SciPy (`scipy.signal`), an "
                "open-source scientific computing library.")
    st.caption("Every interactive chart above has a camera icon in its toolbar to save it as "
                 "a PNG image directly from the browser.")


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Explainable DSP", layout="wide", page_icon="📡")
    st.title("Explainable DSP")
    st.caption("Digital Filter Visualization & Analysis")
    st.write("Visualizing how filter specifications affect signals in the time and frequency "
                "domains.")

    signal_cfg = render_signal_controls()
    bundle = build_signal(signal_cfg)

    main_spec = render_filter_controls(st.sidebar, bundle.fs, default_order=30)
    analysis_cfg = render_analysis_controls()

    prev_order = st.session_state.get("prev_order")
    prev_cutoff = st.session_state.get("prev_cutoff")
    st.session_state["prev_order"] = main_spec.order
    st.session_state["prev_cutoff"] = main_spec.cutoff

    try:
        designed = flt.design_filter(main_spec)
        filtered = flt.apply_filter(designed, bundle.noisy)
    except flt.FilterError as e:
        st.error(f"Filter error: {e}")
        st.stop()
    except Exception as e:  # final safety net -- never show a raw traceback to the user
        st.error(f"Unexpected error while designing/applying the filter: {e}")
        st.stop()

    dm = met.compute_distortion_metrics(filtered, bundle.noisy,
                                           bundle.clean if bundle.has_reference else None)

    tab_names = ["Signal", "Filter", "Time & Frequency Analysis", "Filter Response",
                  "Explainability", "Experiments", "About Project"]
    tabs = st.tabs(tab_names)

    with tabs[0]:
        render_signal_tab(bundle)
    with tabs[1]:
        render_filter_tab(designed, prev_order, prev_cutoff)
    with tabs[2]:
        render_time_freq_tab(bundle, filtered, analysis_cfg["nfft"], analysis_cfg["n_display"], dm)
    with tabs[3]:
        render_filter_response_tab(designed)
    with tabs[4]:
        render_explainability_tab(designed, bundle)
    with tabs[5]:
        render_experiments_tab(bundle, main_spec)
    with tabs[6]:
        render_about_tab()


if __name__ == "__main__":
    main()
