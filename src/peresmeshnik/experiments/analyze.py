from __future__ import annotations

import json
from itertools import pairwise

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy.stats import wilcoxon

from peresmeshnik.config import get_config
from peresmeshnik.experiments.common import FIGURES_DIR, RUN_DIR, TABLES_DIR, JsonlStore

ENGINE_TITLES = {"xtts": "XTTS-v2", "qwen3": "Qwen3-TTS"}
ENGINE_COLORS = {"xtts": "#f47230", "qwen3": "#257de0"}
SNR_ORDER = ["clean", "20", "10", "0"]
SNR_TITLES = {"clean": "чистый", "20": "20 дБ", "10": "10 дБ", "0": "0 дБ"}
NOISE_TITLES = {"cafe": "кафе", "street": "улица", "music": "музыка"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BOOTSTRAP_ROUNDS = 5000
DECIMAL_COMMA = FuncFormatter(lambda value, _: f"{value:.2f}".replace(".", ",").replace("-", "−"))

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "savefig.dpi": 200,
    }
)


def load_results() -> pd.DataFrame:
    prepared = JsonlStore(RUN_DIR / "prepared.jsonl").frame()
    parts = []
    for engine in ENGINE_TITLES:
        scores = JsonlStore(RUN_DIR / f"scores_{engine}.jsonl").frame()
        if scores.empty:
            continue
        synthesis = JsonlStore(RUN_DIR / f"synthesis_{engine}.jsonl").frame()
        merged = scores.merge(synthesis, on="key").merge(prepared, on="key", suffixes=("", "_prepared"))
        parts.append(merged)
    return pd.concat(parts, ignore_index=True)


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    means = rng.choice(values, size=(BOOTSTRAP_ROUNDS, len(values))).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def speaker_means(frame: pd.DataFrame, metric: str) -> np.ndarray:
    return frame.groupby("speaker")[metric].mean().to_numpy()


def summarize(frame: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for key, group in frame.groupby(by, sort=False):
        row = dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True))
        row["n"] = len(group)
        for metric in metrics:
            values = speaker_means(group, metric)
            row[metric] = values.mean()
            row[f"{metric}_low"], row[f"{metric}_high"] = bootstrap_ci(values, rng)
        rows.append(row)
    return pd.DataFrame(rows)


def denoise_effect(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for (engine, snr), group in frame.groupby(["engine", "snr"]):
        pivot = group.pivot_table(index="speaker", columns="denoise", values=metric, aggfunc="mean")
        delta = (pivot[True] - pivot[False]).to_numpy()
        low, high = bootstrap_ci(delta, rng)
        rows.append(
            {
                "engine": engine,
                "snr": snr,
                "raw": pivot[False].mean(),
                "demucs": pivot[True].mean(),
                "delta": delta.mean(),
                "delta_low": low,
                "delta_high": high,
                "improved_speakers": int((delta > 0).sum()),
                "speakers": len(delta),
                "p_value": wilcoxon(delta).pvalue,
            }
        )
    result = pd.DataFrame(rows)
    result["p_holm"] = holm(result["p_value"].to_numpy())
    result["snr"] = pd.Categorical(result["snr"], SNR_ORDER, ordered=True)
    return result.sort_values(["engine", "snr"], ignore_index=True)


def compare_durations(clean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for engine, group in clean.groupby("engine"):
        pivot = group.pivot_table(index="speaker", columns="duration_s", values="similarity")
        for short, long in pairwise(sorted(pivot.columns)):
            delta = pivot[long] - pivot[short]
            rows.append((engine, short, long, delta.mean(), wilcoxon(delta).pvalue))
    table = pd.DataFrame(rows, columns=["engine", "from_s", "to_s", "delta", "p_value"])
    table["p_holm"] = holm(table["p_value"].to_numpy())
    return table


def compare_engines(clean: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for metric in ("similarity", "wer"):
        pivot = clean.pivot_table(index="speaker", columns="engine", values=metric)
        delta = (pivot["qwen3"] - pivot["xtts"]).to_numpy()
        low, high = bootstrap_ci(delta, rng)
        rows.append((metric, delta.mean(), low, high, int((delta > 0).sum()), wilcoxon(delta).pvalue))
    return pd.DataFrame(rows, columns=["metric", "qwen3_minus_xtts", "low", "high", "speakers_higher", "p_value"])


def holm(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    scaled = p_values[order] * np.arange(len(p_values), 0, -1)
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1)
    return adjusted


def draw_lines(axis, table: pd.DataFrame, x: str, order: list, metric: str, color: str, label: str, dashed=False):
    table = table.set_index(x).loc[order]
    positions = np.arange(len(order))
    axis.fill_between(positions, table[f"{metric}_low"], table[f"{metric}_high"], color=color, alpha=0.12, lw=0)
    axis.plot(
        positions,
        table[metric],
        color=color,
        lw=2,
        ls=(0, (4, 2)) if dashed else "-",
        marker="o",
        ms=8,
        mfc="white" if dashed else color,
        mec=color,
        mew=2,
        label=label,
    )


def threshold(axis, value: float, text: str, align: str = "right") -> None:
    axis.axhline(value, color=MUTED, lw=1.2, ls=":")
    axis.annotate(
        text,
        (1 if align == "right" else 0.01, value),
        xycoords=("axes fraction", "data"),
        xytext=(0, 3),
        textcoords="offset points",
        ha=align,
        color=MUTED,
        fontsize=9,
    )


def save(figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES_DIR / f"{name}.png", facecolor="white")
    plt.close(figure)


def plot_duration(frame: pd.DataFrame) -> None:
    config = get_config()
    durations = config.experiment.durations_s
    clean = frame[(frame.snr == "clean") & ~frame.denoise]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for engine in clean.engine.unique():
        table = summarize(clean[clean.engine == engine], ["duration_s"], ["similarity", "wer"])
        for axis, metric in zip(axes, ("similarity", "wer"), strict=True):
            draw_lines(axis, table, "duration_s", durations, metric, ENGINE_COLORS[engine], ENGINE_TITLES[engine])
    threshold(axes[0], config.evaluation.similarity_threshold, "порог ТЗ 0,75", align="left")
    threshold(axes[1], config.evaluation.wer_threshold, "порог ТЗ 10%")
    axes[0].set_ylabel("Сходство диктора")
    axes[0].yaxis.set_major_formatter(DECIMAL_COMMA)
    axes[1].set_ylabel("WER")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].set_ylim(bottom=0)
    for axis, title in zip(axes, ("а)", "б)"), strict=True):
        axis.set_xticks(range(len(durations)), [f"{d} с" for d in durations])
        axis.set_xlabel("Длительность образца")
        axis.set_title(title, loc="left", fontsize=11)
    axes[0].legend(loc="lower right")
    save(figure, "duration")


def plot_noise(frame: pd.DataFrame, metric: str, ylabel: str, name: str, target: float, target_text: str) -> None:
    engines = [e for e in ENGINE_TITLES if e in set(frame.engine)]
    figure, axes = plt.subplots(
        1, len(engines), figsize=(5 * len(engines), 4), sharey=True, layout="constrained", squeeze=False
    )
    for axis, engine, letter in zip(axes[0], engines, "аб", strict=False):
        for denoise in (False, True):
            subset = frame[(frame.engine == engine) & (frame.denoise == denoise)]
            table = summarize(subset, ["snr"], [metric])
            label = "с Demucs" if denoise else "без очистки"
            draw_lines(axis, table, "snr", SNR_ORDER, metric, ENGINE_COLORS[engine], label, dashed=not denoise)
        threshold(axis, target, target_text)
        axis.set_xticks(range(len(SNR_ORDER)), [SNR_TITLES[s] for s in SNR_ORDER])
        axis.set_xlabel("Отношение сигнал/шум образца")
        axis.set_title(f"{letter}) {ENGINE_TITLES[engine]}", loc="left", fontsize=11)
        axis.legend(loc="best")
    axes[0, 0].set_ylabel(ylabel)
    if metric == "wer":
        axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes[0, 0].set_ylim(bottom=0)
    else:
        axes[0, 0].yaxis.set_major_formatter(DECIMAL_COMMA)
    save(figure, name)


def plot_heatmaps(frame: pd.DataFrame) -> None:
    durations = get_config().experiment.durations_s
    engines = [e for e in ENGINE_TITLES if e in set(frame.engine)]
    figure, axes = plt.subplots(len(engines), 2, figsize=(10, 3.6 * len(engines)), layout="constrained", squeeze=False)
    means = frame.groupby(["engine", "denoise", "duration_s", "snr"])["similarity"].mean()
    low, high = means.min(), means.max()
    letters = iter("абвг")
    for i, engine in enumerate(engines):
        for j, denoise in enumerate((False, True)):
            axis = axes[i, j]
            grid = means[engine, denoise].unstack("snr").loc[durations, SNR_ORDER].to_numpy()
            image = axis.imshow(grid, cmap="Blues", vmin=low - 0.02, vmax=high + 0.05, aspect="auto")
            for (y, x), value in np.ndenumerate(grid):
                dark = (value - low) / (high - low + 1e-9) > 0.6
                axis.text(
                    x, y, f"{value:.2f}".replace(".", ","), ha="center", va="center", color="white" if dark else INK
                )
            axis.grid(False)
            axis.set_xticks(range(len(SNR_ORDER)), [SNR_TITLES[s] for s in SNR_ORDER])
            axis.set_yticks(range(len(durations)), [f"{d} с" for d in durations])
            suffix = "с Demucs" if denoise else "без очистки"
            axis.set_title(f"{next(letters)}) {ENGINE_TITLES[engine]}, {suffix}", loc="left", fontsize=11)
    figure.colorbar(image, ax=axes, label="Сходство диктора", pad=0.01, format=DECIMAL_COMMA)
    save(figure, "heatmaps")


def plot_denoise_effect(effect: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(9, 4.2), layout="constrained")
    engines = [e for e in ENGINE_TITLES if e in set(effect.engine)]
    for index, engine in enumerate(engines):
        table = effect[effect.engine == engine].set_index("snr").loc[SNR_ORDER]
        positions = np.arange(len(SNR_ORDER)) + (index - (len(engines) - 1) / 2) * 0.3
        errors = np.abs(table[["delta_low", "delta_high"]].to_numpy().T - table["delta"].to_numpy())
        axis.errorbar(
            positions,
            table["delta"],
            yerr=errors,
            fmt="o",
            ms=9,
            lw=2,
            color=ENGINE_COLORS[engine],
            label=ENGINE_TITLES[engine],
        )
        for x, y in zip(positions, table["delta_high"], strict=True):
            value = table["delta"].iloc[int(round(x))]
            axis.annotate(
                f"{value:+.3f}".replace(".", ",").replace("-", "−"),
                (x, y),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=9.5,
                bbox={"fc": "white", "ec": "none", "pad": 1},
            )
    axis.axhline(0, color=MUTED, lw=1)
    threshold(axis, 0.05, "порог ТЗ +0,05", align="left")
    axis.set_ylim(top=0.058)
    axis.yaxis.set_major_formatter(DECIMAL_COMMA)
    axis.set_xticks(range(len(SNR_ORDER)), [SNR_TITLES[s] for s in SNR_ORDER])
    axis.set_xlabel("Отношение сигнал/шум образца")
    axis.set_ylabel("Прирост сходства от Demucs")
    axis.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2)
    save(figure, "denoise_effect")


def plot_enhancement(prepared: pd.DataFrame) -> pd.DataFrame:
    noisy = prepared[prepared.snr != "clean"]
    table = (
        noisy.groupby(["noise", "snr", "denoise"])[["si_sdr_db", "input_similarity_clean"]].mean().unstack("denoise")
    )
    levels = SNR_ORDER[1:]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    markers = {"cafe": "o", "street": "s", "music": "^"}
    colors = {"cafe": "#257de0", "street": "#f47230", "music": "#00b894"}
    for axis, metric, letter in zip(axes, ("si_sdr_db", "input_similarity_clean"), "аб", strict=True):
        for noise, marker in markers.items():
            for denoise in (False, True):
                values = [table.loc[(noise, level), (metric, denoise)] for level in levels]
                axis.plot(
                    range(len(levels)),
                    values,
                    marker=marker,
                    ms=8,
                    lw=2,
                    mew=2,
                    color=colors[noise],
                    ls="-" if denoise else (0, (4, 2)),
                    mfc=colors[noise] if denoise else "white",
                    label=f"{NOISE_TITLES[noise]}, {'Demucs' if denoise else 'без очистки'}",
                )
        axis.set_xticks(range(len(levels)), [SNR_TITLES[s] for s in levels])
        axis.set_xlabel("Отношение сигнал/шум образца")
        axis.set_title(f"{letter})", loc="left", fontsize=11)
    axes[0].set_ylabel("SI-SDR, дБ")
    axes[1].set_ylabel("Сходство образца с чистой записью")
    axes[1].yaxis.set_major_formatter(DECIMAL_COMMA)
    axes[1].legend(fontsize=9, loc="lower left")
    save(figure, "enhancement")
    return table


def acceptance(frame: pd.DataFrame, effect: pd.DataFrame) -> pd.DataFrame:
    config = get_config().evaluation
    rows = []
    for engine in [e for e in ENGINE_TITLES if e in set(frame.engine)]:
        clean = frame[(frame.engine == engine) & (frame.snr == "clean") & ~frame.denoise & (frame.duration_s >= 5)]
        gain = effect[(effect.engine == engine) & (effect.snr == "10")]["delta"].item()
        similarity, wer = clean.similarity.mean(), clean.wer.mean()
        rows += [
            (engine, "similarity", similarity, config.similarity_threshold, similarity >= config.similarity_threshold),
            (engine, "wer", wer, config.wer_threshold, wer <= config.wer_threshold),
            (engine, "denoise_gain_snr10", gain, 0.05, gain >= 0.05),
        ]
    return pd.DataFrame(rows, columns=["engine", "criterion", "value", "threshold", "passed"])


def summarize_speed() -> pd.DataFrame:
    frame = JsonlStore(RUN_DIR / "speed.jsonl").frame()
    return (
        frame.groupby("engine")
        .agg(
            runs=("rtf", "size"),
            duration_s=("duration_s", "mean"),
            generation_time_s=("generation_time_s", "mean"),
            rtf=("rtf", "mean"),
            rtf_max=("rtf", "max"),
            peak_vram_gb=("peak_vram_gb", "max"),
        )
        .reset_index()
    )


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config = get_config()
    frame = load_results()
    prepared = JsonlStore(RUN_DIR / "prepared.jsonl").frame()
    metrics = ["similarity", "similarity_anchor", "wer", "cer"]

    summary = summarize(frame, ["engine", "denoise", "duration_s", "snr"], metrics)
    summary.round(4).to_csv(TABLES_DIR / "summary.csv", index=False)
    summarize(frame, ["engine", "denoise", "snr"], metrics).round(4).to_csv(TABLES_DIR / "by_snr.csv", index=False)
    clean = frame[(frame.snr == "clean") & ~frame.denoise]
    summarize(clean, ["engine", "duration_s"], metrics).round(4).to_csv(TABLES_DIR / "by_duration.csv", index=False)
    summarize(clean[clean.duration_s >= 5], ["engine", "language"], metrics).round(4).to_csv(
        TABLES_DIR / "by_language.csv", index=False
    )
    compare_durations(clean).to_csv(TABLES_DIR / "duration_steps.csv", index=False)
    if frame.engine.nunique() == 2:
        compare_engines(clean[clean.duration_s >= 5]).to_csv(TABLES_DIR / "engine_comparison.csv", index=False)
    effect = denoise_effect(frame, "similarity")
    effect.to_csv(TABLES_DIR / "denoise_effect_similarity.csv", index=False)
    denoise_effect(frame, "wer").to_csv(TABLES_DIR / "denoise_effect_wer.csv", index=False)
    verdict = acceptance(frame, effect)
    verdict.round(4).to_csv(TABLES_DIR / "acceptance.csv", index=False)

    summarize_speed().round(3).to_csv(TABLES_DIR / "speed.csv", index=False)

    plot_duration(frame)
    plot_noise(
        frame,
        "similarity",
        "Сходство диктора",
        "noise_similarity",
        config.evaluation.similarity_threshold,
        "порог ТЗ 0,75",
    )
    plot_noise(frame, "wer", "WER", "noise_wer", config.evaluation.wer_threshold, "порог ТЗ 10%")
    plot_heatmaps(frame)
    plot_denoise_effect(effect)
    enhancement = plot_enhancement(prepared)
    enhancement.columns = [f"{metric}_{'demucs' if flag else 'raw'}" for metric, flag in enhancement.columns]
    enhancement.round(3).to_csv(TABLES_DIR / "enhancement.csv")
    print(verdict.to_string(index=False))
    print(json.dumps({"rows": len(frame), "speakers": int(frame.speaker.nunique())}))


if __name__ == "__main__":
    main()
