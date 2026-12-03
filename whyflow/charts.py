"""Small SVG charts for the report, drawn directly so the report needs no plotting library."""

import math

GREEN = "#16a34a"
RED = "#dc2626"
ORANGE = "#ea580c"
BAR = "#94a3b8"
TEXT = "#374151"
FONT = "font-family='system-ui, sans-serif' font-size='12'"
MARGIN = 28  # room at the sides for the axis numbers


def _domain(values: list[float], truth: float) -> tuple[float, float]:
    low, high = min(*values, truth), max(*values, truth)
    pad = (high - low) * 0.06 or 1.0
    return low - pad, high + pad


def _ticks(low: float, high: float, count: int = 5) -> list[float]:
    step = (high - low) / (count - 1)
    return [low + i * step for i in range(count)]


def _label(value: float) -> str:
    return f"{value:.3g}" if abs(value) >= 1 else f"{value:.2g}"


def _axis(scale, low: float, high: float, y: float, width: float) -> str:
    parts = [f"<line x1='{MARGIN}' y1='{y}' x2='{width - MARGIN}' y2='{y}' stroke='#d1d5db'/>"]
    for tick in _ticks(low, high):
        x = scale(tick)
        parts.append(f"<line x1='{x:.1f}' y1='{y}' x2='{x:.1f}' y2='{y + 4}' stroke='#9ca3af'/>")
        parts.append(f"<text x='{x:.1f}' y='{y + 17}' text-anchor='middle' fill='{TEXT}' {FONT}>{_label(tick)}</text>")
    return "".join(parts)


def estimate_histogram(estimates: list[float], truth: float, width: int = 640, height: int = 190) -> str:
    """Where the estimates landed across all simulations, with the true value and their average marked."""
    low, high = _domain(estimates, truth)
    plot_height = height - 50

    def scale(value: float) -> float:
        return MARGIN + (value - low) / (high - low) * (width - 2 * MARGIN)

    bins = 24
    counts = [0] * bins
    for value in estimates:
        index = min(int((value - low) / (high - low) * bins), bins - 1)
        counts[index] += 1
    tallest = max(counts) or 1
    bar_width = (width - 2 * MARGIN) / bins

    parts = [f"<svg viewBox='0 -18 {width} {height + 18}' width='100%' role='img' xmlns='http://www.w3.org/2000/svg'>"]
    for index, count in enumerate(counts):
        bar_height = count / tallest * (plot_height - 10)
        x = MARGIN + index * bar_width
        parts.append(
            f"<rect x='{x + 1:.1f}' y='{plot_height - bar_height:.1f}' width='{bar_width - 2:.1f}' "
            f"height='{bar_height:.1f}' fill='{BAR}' rx='2'/>"
        )
    mean = sum(estimates) / len(estimates)
    for value, color, dash in ((truth, GREEN, ""), (mean, ORANGE, "stroke-dasharray='5 4'")):
        x = scale(value)
        parts.append(
            f"<line x1='{x:.1f}' y1='0' x2='{x:.1f}' y2='{plot_height}' stroke='{color}' stroke-width='2' {dash}/>"
        )
    # a legend instead of labels on the lines, which collide when the estimator is good (average ≈ truth)
    parts.append(f"<line x1='{MARGIN}' y1='-10' x2='{MARGIN + 18}' y2='-10' stroke='{GREEN}' stroke-width='2'/>")
    parts.append(f"<text x='{MARGIN + 24}' y='-6' fill='{TEXT}' {FONT}>true value {_label(truth)}</text>")
    parts.append(
        f"<line x1='{MARGIN + 160}' y1='-10' x2='{MARGIN + 178}' y2='-10' stroke='{ORANGE}' stroke-width='2' "
        "stroke-dasharray='5 4'/>"
    )
    parts.append(f"<text x='{MARGIN + 184}' y='-6' fill='{TEXT}' {FONT}>average estimate {_label(mean)}</text>")
    parts.append(_axis(scale, low, high, plot_height, width))
    parts.append("</svg>")
    return "".join(parts)


def interval_strip(
    estimates: list[float], lows: list[float], highs: list[float], truth: float, width: int = 640, rows: int = 60
) -> str:
    """Each simulation's range as a line: green if it caught the true value, red if it missed."""
    order = sorted(range(len(estimates)), key=lambda i: estimates[i])
    if len(order) > rows:  # spread the shown rows evenly across all simulations
        order = [order[math.floor(i * len(order) / rows)] for i in range(rows)]
    low, high = _domain(lows + highs, truth)
    row_height = 5
    plot_height = len(order) * row_height + 6

    def scale(value: float) -> float:
        return MARGIN + (value - low) / (high - low) * (width - 2 * MARGIN)

    parts = [f"<svg viewBox='0 0 {width} {plot_height + 26}' width='100%' role='img' xmlns='http://www.w3.org/2000/svg'>"]
    for row, i in enumerate(order):
        y = 3 + row * row_height + row_height / 2
        color = GREEN if lows[i] <= truth <= highs[i] else RED
        parts.append(
            f"<line x1='{scale(lows[i]):.1f}' y1='{y:.1f}' x2='{scale(highs[i]):.1f}' y2='{y:.1f}' "
            f"stroke='{color}' stroke-width='2' stroke-linecap='round'/>"
        )
        parts.append(f"<circle cx='{scale(estimates[i]):.1f}' cy='{y:.1f}' r='1.6' fill='{TEXT}'/>")
    x = scale(truth)
    parts.append(f"<line x1='{x:.1f}' y1='0' x2='{x:.1f}' y2='{plot_height}' stroke='{TEXT}' stroke-width='1.5'/>")
    parts.append(_axis(scale, low, high, plot_height, width))
    parts.append("</svg>")
    return "".join(parts)
