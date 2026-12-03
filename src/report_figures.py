"""Reproduce the final report's three standalone PNG figures from the stored results."""

import argparse
import csv
import json
import tempfile
import warnings
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont

from src.report_analysis import check_close, index_cases
from src.report_diagrams import attention_detail, mlp_placements


def report_fonts(directory):
    """Select Times New Roman, or an installed serif for machines without the licensed fonts."""
    if directory is not None:
        paths = [directory / name for name in ("times.ttf", "timesbd.ttf")]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Missing font: {path}")
        return tuple(FontProperties(fname=str(path), size=12) for path in paths)
    for family in ("Times New Roman", "Liberation Serif", "STIXGeneral"):
        try:
            paths = [findfont(FontProperties(family=family, weight=weight), fallback_to_default=False)
                     for weight in ("normal", "bold")]
        except ValueError:
            continue
        if family != "Times New Roman":
            warnings.warn(f"Drawing with {family}; pass --fonts DIR for the report's Times New Roman.")
        return tuple(FontProperties(fname=path, size=12) for path in paths)
    raise ValueError("No suitable serif font is available; pass --fonts DIR")


def latency_savings(rows, fonts):
    """Plot percentage reductions from the official placement over the full input-level grid."""
    fig = Figure(figsize=(16/2.54, 2.224), facecolor="white")
    ax = fig.add_axes([.101, .300, .884, .666])
    levels = list(range(15))
    blue, brown, ink = "#19516d", "#985022", "#182026"
    series = {}
    for block in ("MLP", "Attention"):
        values = []
        for level in levels:
            row = rows[block, level]
            official = float(row["baseline_ms"])
            values.append(100 * (official - float(row["bnb_ms"])) / official)
        series[block] = values
    ax.plot(levels, series["MLP"], label="MLP", color=blue, marker="o", ms=4.6, lw=1.5)
    ax.plot(levels, series["Attention"], label="Attention", color=brown, linestyle="--",
            marker="s", ms=4.4, lw=1.4, mfc="white", mew=1.1)
    ax.set(xlim=(-.22, 14.22), ylim=(-1.1, 24.3), xticks=levels, yticks=[0, 10, 20])
    ax.set_xlabel("Initial ciphertext level", fontproperties=fonts[0], color=ink, labelpad=2)
    ax.set_ylabel("Latency saved (%)", fontproperties=fonts[0], color=ink, labelpad=2)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontproperties(fonts[0])
    ax.tick_params(axis="both", length=2.5, width=.8, colors=ink, pad=2.5)
    ax.spines[["right", "top"]].set_visible(False)
    for name in ("left", "bottom"):
        ax.spines[name].set(color="#737d80", linewidth=.8)
    ax.grid(axis="y", color="#cfd5d7", linewidth=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", ncol=2, prop=fonts[0], labelcolor=ink,
              frameon=False, borderpad=0, borderaxespad=.22, handlelength=1.8,
              handletextpad=.4, columnspacing=1)
    ax.text(.65, 8.2, f"{series['MLP'][1]:.2f}%", color=blue, fontproperties=fonts[0])
    ax.text(13.8, 21.9, f"{series['MLP'][14]:.2f}%", color=blue,
            fontproperties=fonts[0], ha="right")
    ax.annotate(f"{series['Attention'][8]:.2f}%", (8, series["Attention"][8]),
                xytext=(9.3, 2.4), color="#723c1d", fontproperties=fonts[0],
                arrowprops={"arrowstyle": "-", "lw": .8, "color": "#723c1d"})
    return fig


def build(results, out, fonts):
    """Read and cross-check both result files, render all figures, then publish the PNGs."""
    with (results / "bnb_search.csv").open(encoding="utf-8", newline="") as stream:
        rows = index_cases(csv.DictReader(stream))
    report = json.loads((results / "report_analysis.json").read_text(encoding="utf-8"))
    figures = {"latency_savings": latency_savings(rows, fonts)}
    for block, levels, draw, name in (
            ("MLP", (6, 14), mlp_placements, "mlp_placements"),
            ("Attention", (7, 8), attention_detail, "attention_detail")):
        evidence = report[block.lower()]
        for level in levels:
            key = block, level
            case = evidence["placements_by_level"][str(level)]
            check_close(case["official"]["total_ms"], rows[key]["baseline_ms"], f"{key} baseline")
            for field, column in (("total_ms", "bnb_ms"), ("b1_ciphertexts", "b1"), ("b2_pairs", "b2"),
                                  ("depth", "depth"), ("budget", "budget"), ("utilization", "utilization")):
                check_close(case["found"][field], rows[key][column], f"{key} {column}")
        figures[name] = draw(evidence, fonts)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as staging:
        for name, figure in figures.items():
            figure.savefig(Path(staging) / f"{name}.png", dpi=450, facecolor="white")
        for name in figures:
            filename = f"{name}.png"
            (Path(staging) / filename).replace(out / filename)
            print(out / filename)


def main():
    """Rebuild the three report figures through the repository's command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"),
                        help="directory containing bnb_search.csv and the scored report_analysis.json")
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    parser.add_argument("--fonts", type=Path, help="directory containing times.ttf and timesbd.ttf")
    args = parser.parse_args()
    build(args.results, args.out, report_fonts(args.fonts))


if __name__ == "__main__":
    main()
