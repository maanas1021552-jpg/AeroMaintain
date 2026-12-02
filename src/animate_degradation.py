"""Render the README's one-shot animation from the FD001 training fleet."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

from .data_loader import load_fd001

OUTPUT = Path(__file__).resolve().parents[1] / "docs/assets/sensor-11.gif"


def render() -> None:
    train, _, _ = load_fd001()
    final_cycles = train.loc[train["rul"].le(75)]
    band = (
        final_cycles.groupby("rul")["sensor_11"]
        .quantile([0.25, 0.5, 0.75])
        .unstack()
        .sort_index(ascending=False)
    )
    background, panel = "#101618", "#141d20"
    ink, muted, accent, rule = "#edf4ee", "#a0b5b1", "#b9f76b", "#30413f"
    fig = Figure(figsize=(10, 4), dpi=110, facecolor=background)
    canvas = FigureCanvasAgg(fig)
    fig.text(0.045, 0.88, "Approaching simulated failure", color=ink,
             fontsize=23, weight="bold")
    fig.text(0.047, 0.797, "FD001 / 100 TRAINING ENGINES",
             color=muted, fontsize=10, family="monospace")
    readout = fig.add_axes([0.735, 0.13, 0.22, 0.61], facecolor=panel)
    readout.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    for spine in readout.spines.values():
        spine.set_color(rule)
    readout.text(0.10, 0.85, "CYCLES REMAINING", color=muted, fontsize=9,
                 family="monospace")
    remaining = readout.text(0.09, 0.64, "", color=accent, fontsize=33,
                             family="monospace", weight="bold")
    readout.axhline(0.52, xmin=0.10, xmax=0.90, color=rule, lw=0.75)
    readout.text(0.10, 0.38, "SENSOR 11 MEDIAN", color=muted, fontsize=9,
                 family="monospace")
    median = readout.text(0.09, 0.23, "", color=ink, fontsize=21, family="monospace")
    readout.add_patch(Rectangle((0.10, 0.10), 0.80, 0.018, color=rule))
    progress = readout.add_patch(Rectangle((0.10, 0.10), 0, 0.018, color=accent))

    ax = fig.add_axes([0.09, 0.21, 0.59, 0.47], facecolor=background)
    ax.set(xlim=(75, -2), ylim=(47.30, 48.32), xticks=[75, 50, 25, 0],
           yticks=[47.4, 47.8, 48.2])
    ax.set_title("SENSOR 11  /  MEDIAN + MIDDLE 50%", color=muted, loc="left",
                 family="monospace", fontsize=10, pad=10)
    ax.set_xlabel("Cycles to simulated failure", color=muted, labelpad=8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors=muted)
    ax.grid(color=rule, linewidth=0.65)
    ax.set_axisbelow(True)
    trace, = ax.plot([], [], color=accent, lw=2)
    marker, = ax.plot([], [], "o", color=accent, markersize=5)
    cursor = ax.axvline(75, color=accent, alpha=0.40, lw=0.8, linestyle=(0, (3, 4)))

    frames = []
    # Sample the countdown every two cycles, including both endpoints.
    for count in [*range(1, len(band), 2), len(band)]:
        view = band.iloc[:count]
        shading = ax.fill_between(view.index, view[0.25], view[0.75],
                                  color=accent, alpha=0.14)
        trace.set_data(view.index, view[0.5])
        marker.set_data(view.index[-1:], view[0.5].iloc[-1:])
        cycle = int(view.index[-1])
        cursor.set_xdata([cycle, cycle])
        remaining.set_text(f"{cycle:02d}")
        median.set_text(f"{view[0.5].iloc[-1]:.3f}")
        progress.set_width(0.80 * (1 - cycle / band.index[0]))
        canvas.draw()
        frame = Image.fromarray(np.asarray(canvas.buffer_rgba()))
        frames.append(frame.convert("RGB"))
        shading.remove()

    durations = [80] * (len(frames) - 1) + [1000]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUTPUT, save_all=True, append_images=frames[1:], duration=durations)


if __name__ == "__main__":
    render()
