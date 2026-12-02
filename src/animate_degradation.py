"""Render the README's one-shot animation from the FD001 training fleet."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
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
    color = "#096864"
    fig = Figure(figsize=(8, 2.7), dpi=120, facecolor="#f4f7f9")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.09, 0.24, 0.86, 0.53], facecolor="#f4f7f9")
    fig.text(0.09, 0.91, "Sensor 11 near simulated failure", color="#172d3b",
             fontsize=15, weight="bold")
    fig.text(0.09, 0.82, "FD001  ·  Fleet median and middle 50% across 100 engines",
             color="#465c68", fontsize=10)
    ax.set(xlim=(75, -1), ylim=(47.30, 48.30), xticks=[75, 50, 25, 0],
           yticks=[47.4, 47.8, 48.2], xlabel="Cycles remaining")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors="#465c68")
    ax.xaxis.label.set_color("#465c68")
    ax.grid(axis="y", color="#d7e1e5")
    ax.set_axisbelow(True)
    trace, = ax.plot([], [], color=color, lw=2)
    marker, = ax.plot([], [], "o", color=color, markersize=4)

    frames = []
    # Add two observed cycles per frame, then leave the finished chart on screen.
    for count in range(2, len(band) + 1, 2):
        view = band.iloc[:count]
        shading = ax.fill_between(view.index, view[0.25], view[0.75],
                                  color=color, alpha=0.16)
        trace.set_data(view.index, view[0.5])
        marker.set_data(view.index[-1:], view[0.5].iloc[-1:])
        canvas.draw()
        frame = Image.fromarray(np.asarray(canvas.buffer_rgba()))
        frames.append(frame.convert("RGB"))
        shading.remove()

    durations = [80] * (len(frames) - 1) + [1000]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUTPUT, save_all=True, append_images=frames[1:], duration=durations)


if __name__ == "__main__":
    render()
