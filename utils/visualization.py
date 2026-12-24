"""
NeuroGuard AI - Visualization Utilities
Elegant Dark Theme
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from typing import Dict, List, Optional


# ============================================================
# ELEGANT DARK COLOUR PALETTE
# ============================================================

THEME = {
    "bg_dark": "#10151F",
    "bg_card": "#192432",
    "border": "#344256",
    "grid": "#526174",
    "text_primary": "#F1F5F9",
    "text_secondary": "#C5CFDC",
    "text_muted": "#9AA9BA",
    "blue": "#78A9D1",
    "blue_light": "#A8C8E5",
    "teal": "#78B7AE",
    "teal_light": "#A2D2C9",
    "purple": "#A99BCB",
    "warning": "#D99A78",
    "amber": "#D9B875",
    "green": "#91B99B",
}


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": THEME["text_primary"],
    "axes.labelcolor": THEME["text_secondary"],
    "xtick.color": THEME["text_muted"],
    "ytick.color": THEME["text_muted"],
    "axes.edgecolor": THEME["border"],
    "axes.linewidth": 0.9,
    "figure.facecolor": THEME["bg_dark"],
})


def _apply_axes_styling(ax, fig):
    """Apply consistent dark styling to charts."""

    fig.patch.set_facecolor(THEME["bg_dark"])
    ax.set_facecolor(THEME["bg_card"])

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["bottom"].set_color(THEME["border"])
    ax.spines["left"].set_color(THEME["border"])

    ax.tick_params(colors=THEME["text_muted"], labelsize=9)

    ax.xaxis.label.set_color(THEME["text_secondary"])
    ax.yaxis.label.set_color(THEME["text_secondary"])
    ax.title.set_color(THEME["text_primary"])

    ax.grid(
        True,
        linestyle="--",
        linewidth=0.6,
        alpha=0.18,
        color=THEME["grid"]
    )


def _style_legend(ax, **kwargs):
    legend = ax.legend(
        framealpha=1,
        facecolor=THEME["bg_card"],
        edgecolor=THEME["border"],
        **kwargs
    )

    if legend:
        for text in legend.get_texts():
            text.set_color(THEME["text_secondary"])

    return legend


# ============================================================
# EEG SIGNAL VISUALIZATION
# ============================================================

def plot_eeg_signals(
    time: np.ndarray,
    signals_dict: Dict[str, np.ndarray],
    title: str = "EEG Multi-Channel Signal Traces",
    max_duration_sec: float = 10.0,
    offset_scale: float = 80.0
) -> plt.Figure:

    time = np.asarray(time)
    mask = time <= max_duration_sec
    t_sub = time[mask]

    channel_names = list(signals_dict.keys())
    n_channels = len(channel_names)

    fig, ax = plt.subplots(
        figsize=(11, max(4, n_channels * 1.1)),
        dpi=120
    )
    _apply_axes_styling(ax, fig)

    colors = [
        THEME["blue"],
        THEME["teal"],
        THEME["purple"],
        THEME["green"],
        THEME["blue_light"],
        THEME["teal_light"],
    ]

    y_ticks = []

    for i, channel in enumerate(channel_names):
        signal = np.asarray(signals_dict[channel])
        signal = signal[mask]

        if len(signal) == 0:
            continue

        centered = signal - np.mean(signal)
        offset = (n_channels - 1 - i) * offset_scale

        ax.plot(
            t_sub,
            centered + offset,
            color=colors[i % len(colors)],
            linewidth=1.0,
            label=channel
        )

        y_ticks.append(offset)

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(
        list(reversed(channel_names))[:len(y_ticks)],
        fontsize=9
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel(f"Channel Amplitude Offset ({offset_scale:.0f} uV)")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=14)

    if len(t_sub):
        ax.set_xlim(t_sub[0], max_duration_sec)

    fig.tight_layout()
    return fig


# ============================================================
# ECG SIGNAL VISUALIZATION
# ============================================================

def plot_ecg_signal(
    time: np.ndarray,
    ecg_signal: np.ndarray,
    r_peaks: Optional[np.ndarray] = None,
    title: str = "ECG Signal and R-Peak Analysis",
    max_duration_sec: float = 10.0
) -> plt.Figure:

    time = np.asarray(time)
    ecg_signal = np.asarray(ecg_signal)

    mask = time <= max_duration_sec
    t_sub = time[mask]
    sig_sub = ecg_signal[mask]

    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=120)
    _apply_axes_styling(ax, fig)

    ax.plot(
        t_sub,
        sig_sub,
        color=THEME["teal"],
        linewidth=1.35,
        label="ECG Signal"
    )

    if r_peaks is not None and len(r_peaks) > 0:

        valid_peaks = [
            int(p) for p in r_peaks
            if 0 <= p < len(time)
            and time[int(p)] <= max_duration_sec
        ]

        if valid_peaks:
            ax.scatter(
                time[valid_peaks],
                ecg_signal[valid_peaks],
                color=THEME["amber"],
                edgecolors=THEME["text_primary"],
                linewidth=0.7,
                s=45,
                marker="o",
                label="Detected R-Peaks",
                zorder=5
            )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude (mV)")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=14)

    if len(t_sub):
        ax.set_xlim(t_sub[0], max_duration_sec)

    _style_legend(ax, loc="upper right")
    fig.tight_layout()

    return fig


# ============================================================
# EEG POWER SPECTRUM
# ============================================================

def plot_power_spectrum(
    freqs: np.ndarray,
    psd: np.ndarray,
    title: str = "EEG Power Spectral Density",
    max_freq: float = 45.0
) -> plt.Figure:

    freqs = np.asarray(freqs)
    psd = np.asarray(psd)

    mask = (freqs >= 0.5) & (freqs <= max_freq)

    f_sub = freqs[mask]
    p_sub = psd[mask]

    fig, ax = plt.subplots(figsize=(10, 4.4), dpi=120)
    _apply_axes_styling(ax, fig)

    if len(f_sub):
        ax.semilogy(
            f_sub,
            p_sub,
            color=THEME["blue"],
            linewidth=1.8,
            label="Power Spectral Density",
            zorder=4
        )

    bands = [
        ("Delta", 0.5, 4, THEME["blue"]),
        ("Theta", 4, 8, THEME["teal"]),
        ("Alpha", 8, 13, THEME["green"]),
        ("Beta", 13, 30, THEME["purple"]),
        ("Gamma", 30, 45, THEME["amber"]),
    ]

    for name, low, high, color in bands:
        if low <= max_freq:
            ax.axvspan(
                low,
                min(high, max_freq),
                color=color,
                alpha=0.10,
                label=name
            )

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power Density (uV²/Hz)")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=14)
    ax.set_xlim(0.5, max_freq)

    _style_legend(ax, loc="upper right", fontsize=8)

    fig.tight_layout()
    return fig


# ============================================================
# PREDICTION TIMELINE
# ============================================================

def plot_prediction_timeline(
    time_minutes: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
    seizure_onset_min: Optional[float] = None,
    sph_min: float = 5.0,
    title: str = "Prediction Probability Timeline"
) -> plt.Figure:

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=120)
    _apply_axes_styling(ax, fig)

    ax.plot(
        time_minutes,
        probabilities,
        color=THEME["blue"],
        linewidth=2,
        label="Predicted Preictal Probability",
        zorder=4
    )

    ax.axhline(
        threshold,
        color=THEME["warning"],
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold ({threshold:.2f})"
    )

    ax.fill_between(
        time_minutes,
        probabilities,
        threshold,
        where=(probabilities >= threshold),
        color=THEME["warning"],
        alpha=0.15,
        label="Above Threshold"
    )

    if seizure_onset_min is not None:

        ax.axvline(
            seizure_onset_min,
            color=THEME["amber"],
            linewidth=2,
            linestyle="-",
            label="Annotated Seizure Onset"
        )

        sph_start = max(0, seizure_onset_min - sph_min)

        ax.axvspan(
            sph_start,
            seizure_onset_min,
            color=THEME["amber"],
            alpha=0.10,
            label=f"SPH Window ({sph_min:.0f} min)"
        )

    ax.set_xlabel("Recording Time (Minutes)")
    ax.set_ylabel("Preictal Probability")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=14)

    _style_legend(ax, loc="upper left", fontsize=8)

    fig.tight_layout()
    return fig


# ============================================================
# CONFUSION MATRIX
# ============================================================

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str] = ["Interictal", "Preictal"],
    title: str = "Confusion Matrix"
) -> plt.Figure:

    cm = np.asarray(cm)

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=120)
    _apply_axes_styling(ax, fig)

    cmap = LinearSegmentedColormap.from_list(
        "ElegantBlue",
        [
            "#192432",
            "#354E68",
            "#547D9C",
            "#91B9D2"
        ]
    )

    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)

    colorbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    colorbar.ax.tick_params(colors=THEME["text_muted"])
    colorbar.outline.set_edgecolor(THEME["border"])

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted Label",
        ylabel="Actual Label",
        title=title
    )

    threshold = cm.max() / 2 if cm.size else 0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):

            value = cm[i, j]
            text_color = (
                "#10151F"
                if value > threshold
                else "#FFFFFF"
            )

            ax.text(
                j,
                i,
                f"{value:,}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=13,
                fontweight="bold"
            )

    fig.tight_layout()
    return fig


# ============================================================
# MODEL PERFORMANCE COMPARISON
# ============================================================

def plot_model_comparison_bar(
    metrics_eeg: Dict[str, float],
    metrics_multi: Dict[str, float]
) -> plt.Figure:

    metric_keys = [
        "sensitivity",
        "specificity",
        "precision",
        "f1_score"
    ]

    display_names = [
        "Sensitivity",
        "Specificity",
        "Precision",
        "F1-Score"
    ]

    eeg_values = [
        metrics_eeg.get(k, 0.0) * 100
        for k in metric_keys
    ]

    multi_values = [
        metrics_multi.get(k, 0.0) * 100
        for k in metric_keys
    ]

    x = np.arange(len(display_names))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=120)
    _apply_axes_styling(ax, fig)

    bars1 = ax.bar(
        x - width / 2,
        eeg_values,
        width,
        label="EEG Only",
        color=THEME["blue"],
        edgecolor=THEME["blue_light"]
    )

    bars2 = ax.bar(
        x + width / 2,
        multi_values,
        width,
        label="EEG + ECG",
        color=THEME["teal"],
        edgecolor=THEME["teal_light"]
    )

    ax.set_ylabel("Score (%)")
    ax.set_title(
        "EEG-Only vs EEG+ECG Model Comparison",
        fontsize=12,
        fontweight="bold",
        pad=14
    )

    ax.set_xticks(x)
    ax.set_xticklabels(display_names, fontsize=9)
    ax.set_ylim(0, 115)

    _style_legend(ax, loc="upper right")

    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()

            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=THEME["text_primary"]
            )

    add_labels(bars1)
    add_labels(bars2)

    fig.tight_layout()
    return fig


# ============================================================
# FALSE ALARM RATE COMPARISON
# ============================================================

def plot_far_comparison_bar(
    far_eeg: float,
    far_multi: float
) -> plt.Figure:

    fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
    _apply_axes_styling(ax, fig)

    models = ["EEG Only", "EEG + ECG"]
    rates = [far_eeg, far_multi]

    bars = ax.bar(
        models,
        rates,
        color=[THEME["blue"], THEME["teal"]],
        width=0.45,
        edgecolor=[THEME["blue_light"], THEME["teal_light"]],
        linewidth=1
    )

    ax.set_ylabel("False Alarms per Hour")
    ax.set_title(
        "False Alarm Rate Comparison",
        fontsize=12,
        fontweight="bold",
        pad=14
    )

    max_rate = max(rates) if max(rates) > 0 else 1
    ax.set_ylim(0, max_rate * 1.35)

    for bar in bars:
        height = bar.get_height()

        ax.annotate(
            f"{height:.2f} / hr",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=THEME["text_primary"]
        )

    fig.tight_layout()
    return fig


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def plot_feature_importance(
    feature_names: List[str],
    importances: np.ndarray,
    top_n: int = 10,
    title: str = "Top Predictive Features"
) -> plt.Figure:

    importances = np.asarray(importances)

    if len(feature_names) != len(importances):
        raise ValueError(
            "Feature names and importance values must have equal lengths."
        )

    if len(importances) == 0:
        fig, ax = plt.subplots(figsize=(8, 3.5), dpi=120)
        _apply_axes_styling(ax, fig)
        ax.text(
            0.5, 0.5,
            "No feature importance data available",
            ha="center",
            va="center",
            color=THEME["text_muted"],
            transform=ax.transAxes
        )
        ax.set_title(title)
        fig.tight_layout()
        return fig

    indices = np.argsort(importances)[::-1][:top_n]

    names = [feature_names[i] for i in indices]
    values = importances[indices]

    names.reverse()
    values = values[::-1]

    fig, ax = plt.subplots(
        figsize=(8, max(3.5, len(names) * 0.38)),
        dpi=120
    )

    _apply_axes_styling(ax, fig)

    colors = [
        THEME["teal"]
        if any(
            key in name.lower()
            for key in ["ecg", "hrv", "rr"]
        )
        else THEME["blue"]
        for name in names
    ]

    ax.barh(
        names,
        values,
        color=colors,
        edgecolor=THEME["border"],
        linewidth=0.8
    )

    ax.set_xlabel("Relative Importance")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=14)

    fig.tight_layout()
    return fig