#!/usr/bin/env python3
"""Generate performance SVG charts from the PR cards' measured data.

Pure standard library (no matplotlib needed); compatible with Python 3.9+.

Usage (from repo root or anywhere):
    python3 scripts/plot_perf.py

Inputs  (parsed from Markdown tables):
    pr-cards/70753-cpu-bad-words-suffix.md   -> per-step apply latency (us), main vs head
    pr-cards/70576-cpu-penalties-fp-only.md  -> fp_only median_ms base vs pr, speedup
Outputs:
    visuals/70753-latency-curve.svg
    visuals/70576-speedup-bars.svg
"""
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARDS = ROOT / "pr-cards"
VISUALS = ROOT / "visuals"

# "5.08 → 3.72 μs（0.73x）" / "0.052 → 0.036（1.44x）"
CELL_RE = re.compile(r"([\d.]+)\s*→\s*([\d.]+)[^（(]*[（(][\s*]*([\d.]+)x")

FONT = "-apple-system, 'PingFang SC', 'Helvetica Neue', Arial, sans-serif"

MAIN_COLORS = ["#f4a6a6", "#e05c5c", "#a61b1b"]
HEAD_COLORS = ["#9cc7f0", "#3d8bd9", "#0d4f99"]
BAR_COLORS = ["#9cc7f0", "#3d8bd9", "#0d4f99"]


# --------------------------------------------------------------------------- parsing
def parse_table(md_path, first_header):
    """Return {row_key: [(base, new, ratio), ...]} for the table whose header
    starts with `| first_header`, plus the column labels."""
    lines = md_path.read_text(encoding="utf-8").splitlines()
    rows, cols, in_table = {}, [], False
    for line in lines:
        s = line.strip()
        if not in_table:
            if s.startswith("|") and s.strip("|").strip().startswith(first_header):
                in_table = True
                cols = [c.strip() for c in s.strip("|").split("|")][1:]
            continue
        if not s.startswith("|"):
            break
        cells = [c.strip() for c in s.strip("|").split("|")]
        if set(cells[0]) <= set("-: "):
            continue  # separator row
        vals = []
        for c in cells[1:]:
            m = CELL_RE.search(c)
            if not m:
                raise ValueError("cannot parse cell %r in %s" % (c, md_path.name))
            vals.append(tuple(float(x) for x in m.groups()))
        rows[int(cells[0])] = vals
    if not rows:
        raise ValueError("table %r not found in %s" % (first_header, md_path.name))
    return rows, cols


# --------------------------------------------------------------------------- svg helpers
def esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=12, anchor="middle", weight="normal", fill="#333", extra=""):
    return ('<text x="%.1f" y="%.1f" font-size="%s" text-anchor="%s" font-weight="%s" '
            'fill="%s" %s>%s</text>' % (x, y, size, anchor, weight, fill, extra, esc(s)))


def svg_doc(w, h, body):
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
            'viewBox="0 0 %d %d" font-family="%s">\n'
            '<rect width="100%%" height="100%%" fill="#ffffff"/>\n%s\n</svg>\n'
            % (w, h, w, h, FONT, "\n".join(body)))


def fmt_num(v):
    return ("%g" % v) if v < 1000 else "{:,}".format(int(v))


# --------------------------------------------------------------------------- chart 1
# Real (n_bw, max_pfx) combination for each of the 3 columns in the 70753 card table,
# in column order (配置 1 / 2 / 3).
CFG_LABELS_70753 = [
    "(n_bw=1, max_pfx=0)",
    "(n_bw=16, max_pfx=3)",
    "(n_bw=128, max_pfx=7)",
]


def plot_70753():
    rows, cols = parse_table(CARDS / "70753-cpu-bad-words-suffix.md", "out_len")
    xs = sorted(rows)
    n_cfg = len(cols)
    if len(CFG_LABELS_70753) != n_cfg:
        raise ValueError("expected %d config labels, got %d" % (n_cfg, len(CFG_LABELS_70753)))
    labels = CFG_LABELS_70753

    W, H = 980, 520
    L, R, T, B = 80, 300, 70, 70
    pw, ph = W - L - R, H - T - B
    xmin, xmax = math.log10(100), math.log10(50000)
    ymin, ymax = math.log10(2), math.log10(400)

    def px(v):
        return L + (math.log10(v) - xmin) / (xmax - xmin) * pw

    def py(v):
        return T + ph - (math.log10(v) - ymin) / (ymax - ymin) * ph

    b = [text(W / 2, 32, "PR #70753 · CPUBadWords 单步 apply 耗时：main vs head",
              size=18, weight="bold"),
         text(W / 2, 54, "macOS darwin_arm64 · torch 2.15.0 · threads=1 · 单请求单行 decode（双对数坐标）",
              size=12, fill="#666")]

    # grid + y ticks
    for yv in [2, 5, 10, 20, 50, 100, 200, 400]:
        y = py(yv)
        b.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e6e6e6"/>' % (L, y, L + pw, y))
        b.append(text(L - 8, y + 4, fmt_num(yv), size=11, anchor="end", fill="#555"))
    for xv in xs:
        x = px(xv)
        b.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#e6e6e6"/>' % (x, T, x, T + ph))
        b.append(text(x, T + ph + 18, fmt_num(xv), size=11, fill="#555"))
    b.append('<rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="#999"/>' % (L, T, pw, ph))
    b.append(text(L + pw / 2, H - 22, "out_len（已生成输出长度，tokens）", size=13))
    b.append(text(22, T + ph / 2, "单步 apply 耗时（μs）", size=13,
                  extra='transform="rotate(-90 22 %.1f)"' % (T + ph / 2)))

    def series(idx, which, color, dashed):
        pts = [(px(x), py(rows[x][idx][which])) for x in xs]
        d = " ".join("%.1f,%.1f" % p for p in pts)
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        out = ['<polyline points="%s" fill="none" stroke="%s" stroke-width="2.2"%s/>' % (d, color, dash)]
        for x, y in pts:
            out.append('<circle cx="%.1f" cy="%.1f" r="3.6" fill="%s"/>' % (x, y, color))
        return out

    for i in range(n_cfg):
        b += series(i, 0, MAIN_COLORS[i], False)
        b += series(i, 1, HEAD_COLORS[i], True)

    # annotate the 32000 point
    last = xs[-1]
    mains = [rows[last][i][0] for i in range(n_cfg)]
    heads = [rows[last][i][1] for i in range(n_cfg)]
    ax = px(last)
    b.append(text(ax - 8, py(max(mains)) - 10, "%.2f–%.2f μs" % (min(mains), max(mains)),
                  size=11, anchor="end", fill="#a61b1b", weight="bold"))
    b.append(text(ax - 8, py(min(heads)) + 22, "%.2f–%.2f μs（0.02x–0.03x）" % (min(heads), max(heads)),
                  size=11, anchor="end", fill="#0d4f99", weight="bold"))

    # legend
    lx, ly = L + pw + 20, T + 10
    b.append(text(lx, ly, "图例", size=12, anchor="start", weight="bold"))
    for i in range(n_cfg):
        for j, (lab, colors, dashed) in enumerate([("main", MAIN_COLORS, False), ("head", HEAD_COLORS, True)]):
            y = ly + 22 + (i * 2 + j) * 22
            dash = ' stroke-dasharray="6 4"' if dashed else ""
            b.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="2.2"%s/>'
                     % (lx, y - 4, lx + 28, y - 4, colors[i], dash))
            b.append(text(lx + 36, y, "%s · %s" % (lab, labels[i]), size=11, anchor="start"))

    out = VISUALS / "70753-latency-curve.svg"
    out.write_text(svg_doc(W, H, b), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- chart 2
def plot_70576():
    rows, cols = parse_table(CARDS / "70576-cpu-penalties-fp-only.md", "bs")
    bss = sorted(rows)
    n_p = len(cols)

    W, H = 980, 520
    L, R, T, B = 80, 290, 70, 70
    pw, ph = W - L - R, H - T - B
    ymax = 40.0

    def py(v):
        return T + ph - v / ymax * ph

    b = [text(W / 2, 32, "PR #70576 · CPUPenalties fp_only 快路径加速比（base / pr）",
              size=18, weight="bold"),
         text(W / 2, 54, "Apple Silicon macOS arm64 · torch 2.15.0 · threads=4 · vocab=151936 · "
                         "output_len=256 · median_ms", size=12, fill="#666")]

    for yv in range(0, int(ymax) + 1, 5):
        y = py(yv)
        b.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e6e6e6"/>' % (L, y, L + pw, y))
        b.append(text(L - 8, y + 4, "%dx" % yv, size=11, anchor="end", fill="#555"))
    # 1x reference line
    b.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e05c5c" stroke-dasharray="5 4"/>'
             % (L, py(1), L + pw, py(1)))

    group_w = pw / len(bss)
    bar_w = group_w * 0.7 / n_p
    for g, bs in enumerate(bss):
        gx = L + g * group_w + group_w * 0.15
        for k in range(n_p):
            base, new, ratio = rows[bs][k]
            x = gx + k * bar_w
            y = py(ratio)
            b.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s" rx="2">'
                     '<title>bs=%d, prompt=%s: %.3f → %.3f ms (%.2fx)</title></rect>'
                     % (x + 2, y, bar_w - 4, T + ph - y, BAR_COLORS[k], bs, cols[k], base, new, ratio))
            b.append(text(x + bar_w / 2, y - 6, "%.2fx" % ratio, size=11, weight="bold"))
        b.append(text(L + g * group_w + group_w / 2, T + ph + 20, "bs = %d" % bs, size=13))

    b.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#999"/>' % (L, T + ph, L + pw, T + ph))
    b.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#999"/>' % (L, T, L, T + ph))
    b.append(text(L + pw / 2, H - 22, "batch size（每组内按 prompt 长度分列）", size=13))
    b.append(text(22, T + ph / 2, "加速比（base median / pr median）", size=13,
                  extra='transform="rotate(-90 22 %.1f)"' % (T + ph / 2)))

    lx, ly = L + pw + 24, T + 10
    b.append(text(lx, ly, "prompt 长度", size=12, anchor="start", weight="bold"))
    for k in range(n_p):
        y = ly + 24 + k * 24
        b.append('<rect x="%d" y="%d" width="16" height="12" fill="%s" rx="2"/>' % (lx, y - 11, BAR_COLORS[k]))
        b.append(text(lx + 24, y, "prompt = %s" % cols[k], size=11, anchor="start"))
    y = ly + 24 + n_p * 24
    b.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#e05c5c" stroke-dasharray="5 4"/>'
             % (lx, y - 5, lx + 16, y - 5))
    b.append(text(lx + 24, y, "1x 基准线（持平）", size=11, anchor="start"))
    n_p_leg = n_p + 1
    best = max((rows[bs][k] + (bs, cols[k]) for bs in bss for k in range(n_p)), key=lambda t: t[2])
    ny = ly + 24 + n_p_leg * 24 + 14
    for i, line in enumerate(["峰值：bs=%d, prompt=%s" % (best[3], best[4]),
                              "%.3f → %.3f ms（%.2fx）" % (best[0], best[1], best[2]),
                              "27 组配置 out_sha256 逐位一致"]):
        b.append(text(lx, ny + i * 17, line, size=10.5, anchor="start", fill="#555"))

    out = VISUALS / "70576-speedup-bars.svg"
    out.write_text(svg_doc(W, H, b), encoding="utf-8")
    return out


if __name__ == "__main__":
    VISUALS.mkdir(parents=True, exist_ok=True)
    for p in (plot_70753(), plot_70576()):
        print("wrote", p.relative_to(ROOT))
