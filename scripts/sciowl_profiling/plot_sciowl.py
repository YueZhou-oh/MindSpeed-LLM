#!/usr/bin/env python3
"""Render analyze_sciowl.py reports or a run comparison CSV with Matplotlib."""
import argparse
import base64
import csv
from collections import defaultdict
from html import escape
from html.parser import HTMLParser
import math
from pathlib import Path
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

BLUE, ORANGE, GREEN, PURPLE, GRAY = "#3E74E5", "#F58232", "#2CA568", "#9252DD", "#79869A"
TEAL, RED = "#17999F", "#CE5368"
INK, SUB, GRID = "#172338", "#4C5A6B", "#DDE4ED"
PALETTE = [GRAY, BLUE, ORANGE, GREEN, PURPLE, TEAL, RED]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "text.color": INK, "axes.labelcolor": SUB, "xtick.color": SUB,
                     "ytick.color": SUB, "axes.edgecolor": GRID, "pdf.fonttype": 42,
                     "svg.fonttype": "none", "axes.facecolor": "#FAFCFE"})


class ReportReader(HTMLParser):
    """Read the analyzer's HTML tables without executing any embedded content."""
    def __init__(self):
        super().__init__()
        self.tables = {}
        self.code = ""
        self.section = ""
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag in ("h2", "code", "td", "th"):
            self.text = []
        if tag == "tr":
            self.row = []
        if tag == "table":
            self.headers = []
            self.tables[self.section] = []

    def handle_data(self, data):
        self.text.append(data)

    def handle_endtag(self, tag):
        if tag == "h2":
            self.section = "_".join("".join(self.text).lower().split())
        elif tag == "code":
            self.code = "".join(self.text)
        elif tag in ("td", "th"):
            self.row.append("".join(self.text).strip())
        elif tag == "tr":
            if not self.headers:
                self.headers = self.row
            elif self.row:
                self.tables[self.section].append(dict(zip(self.headers, self.row)))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_profile(source):
    reader = ReportReader()
    report = source / "report.html" if source.is_dir() else source
    if report.is_file():
        reader.feed(report.read_text(encoding="utf-8-sig"))
    # An explicit directory selects complete CSVs over the HTML's 25-row previews.
    if source.is_dir():
        for name in ("steps", "kernels", "host_self", "hccl"):
            path = source / (name + ".csv")
            if path.is_file():
                reader.tables[name] = read_csv(path)
    return reader.tables, reader.code


def page(title, subtitle, label):
    fig = plt.figure(figsize=(15, 8), facecolor="white")
    fig.text(.055, .923, title, fontsize=24, weight="bold", va="center")
    fig.text(.055, .864, subtitle, fontsize=12.4, color=SUB)
    fig.text(.055, .040, label, fontsize=10.8, color=SUB)
    fig.add_artist(plt.Line2D([.055, .945], [.083, .083], color=GRID, lw=1))
    return fig


def note(fig, msg):
    fig.text(.50, .125, msg, fontsize=12, weight="bold", ha="center")


def panel(fig, rect, title, horizontal=False):
    ax = fig.add_axes(rect)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=15, loc="left", color=INK)
    ax.set_axisbelow(True)
    axis = ax.xaxis if horizontal else ax.yaxis
    axis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    axis.set_major_formatter(StrMethodFormatter("{x:,.6g}"))
    ax.grid(axis="x" if horizontal else "y", color=GRID, lw=.75)
    ax.tick_params(length=0, pad=8, labelsize=10.5)
    return ax


def vertical(ax, labels, values, colors, fmt, limit=None):
    valid = [x for x in values if x is not None]
    top = limit or (max(valid, default=0) * 1.17 or 1)
    ax.set_ylim(0, top)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-.58, len(labels)-.42)
    for i, (value, color) in enumerate(zip(values, colors)):
        if value is not None:
            ax.bar(i, value, color=color, width=.59)
        ax.text(i, (value or 0) + .018 * top, fmt(value) if value is not None else "N/A",
                ha="center", va="bottom", fontsize=11.5 if len(labels) <= 5 else 10, weight="bold")


def horizontal(ax, labels, values, colors, fmt, show_labels=True):
    top = max(values) * 1.26 or 1
    ax.set_xlim(0, top)
    ax.set_ylim(len(labels)-.5, -.5)
    ax.set_yticks(range(len(labels)), labels if show_labels else [""] * len(labels))
    ax.barh(range(len(labels)), values, height=.58, color=colors)
    for i, v in enumerate(values):
        ax.text(v + top*.014, i, fmt(v), ha="left", va="center", fontsize=10.5, weight="bold")


def step_chart(rows, label):
    total = lambda k: sum(float(r[k]) for r in rows)/1000
    compute, overlap, comm, only, free, span = map(total, (
        "compute_ms", "overlapped_ms", "comm_ms", "comm_only_ms", "free_ms", "accounted_ms"))
    if span <= 0 or overlap > compute + 1e-5 or min(only, free, overlap) < 0:
        raise ValueError("Inspect step timing before plotting: inconsistent intervals.")
    if not math.isclose(comm, overlap + only, abs_tol=1e-4, rel_tol=.001):
        raise ValueError("Communication and overlap data disagree.")
    fig = page("Step time and communication overlap",
               f"Accounted time totals {span:,.3f} s. Compute occupies {compute:,.3f} s, including {overlap:,.3f} s concurrent with communication.", label)
    ax = panel(fig, [.078, .248, .414, .505], "Time by activity  (s)")
    vals = [compute-overlap, overlap, only, free]
    vertical(ax, ["Compute\nonly", "Compute +\ncommunication", "Communication\nonly", "Free"], vals,
             [BLUE, GREEN, ORANGE, GRAY], lambda x: f"{x:,.3f}")
    ax = panel(fig, [.56, .248, .385, .505], f"Share of communication time  ({comm:,.3f} s)")
    if comm:
        vertical(ax, ["Overlapping compute", "Without concurrent compute"],
                 [100*overlap/comm, 100*only/comm], [GREEN, ORANGE], lambda x: f"{x:.2f}%", 110)
        note(fig, f"Communication alone accounts for {100*only/span:.2f}% of the captured time. Free time accounts for {100*free/span:.2f}%.")
    else:
        ax.text(.5, .5, "No communication recorded", ha="center", transform=ax.transAxes)
        note(fig, f"Free time accounts for {100*free/span:.2f}% of the captured time.")
    return fig


def kernel_chart(rows, label):
    top = sorted(rows, key=lambda r: -float(r["sum_ms"]))[:9]
    names = [r["operation"] for r in top]
    colors = [ORANGE if re.search("hcom|allreduce|hccl", s, re.I) else
              BLUE if "MatMul" in s else PURPLE if "Attention" in s else
              GREEN if "Norm" in s else GRAY for s in names]
    fig = page("Kernel duration and latency",
               f"The {len(top)} longest-running kernel types by cumulative duration. Concurrent streams can contribute time simultaneously.", label)
    left = panel(fig, [.218, .217, .325, .54], "Summed duration  (s)", True)
    right = panel(fig, [.610, .217, .334, .54], "Mean latency per call  (µs)", True)
    horizontal(left, [textwrap.shorten(s, width=28, placeholder="…") if len(s)>29 and " " in s else
                      s if len(s)<=29 else s[:27]+"…" for s in names],
               [float(r["sum_ms"])/1000 for r in top], colors, lambda x:f"{x:,.3f}")
    horizontal(right, names, [float(r["mean_us"]) for r in top], colors, lambda x:f"{x:,.1f}", False)
    share = sum(float(r["pct_of_summed_durations"]) for r in top)
    note(fig, f"These {len(top)} types account for {share:.2f}% of summed kernel duration across the capture.")
    return fig


def paired_chart(rows, label):
    by_name = {r["operation"]:r for r in rows}
    pairs = [("FlashAttentionScore", "Flash\nAttention"), ("RmsNorm", "RMSNorm"),
             ("SwiGlu", "SwiGLU"), ("RotaryPositionEmbedding", "RoPE")]
    pairs = [(k, name) for k, name in pairs if k in by_name and k+"Grad" in by_name]
    if not pairs:
        return None
    fig = page("Forward and gradient kernels",
               "Each pair uses the exported operator type and its Grad counterpart. The right panel compares mean latency per call.", label)
    for left, metric, title in [(.078,"sum_ms","Summed kernel duration  (ms)"),(.562,"mean_us","Mean kernel latency  (µs)")]:
        ax = panel(fig, [left,.26,.385,.466], title)
        values = [[float(by_name[k+suffix][metric]) for k, _ in pairs] for suffix in ("","Grad")]
        ceiling = max(max(x) for x in values)*1.19 or 1
        ax.set_ylim(0, ceiling)
        ax.set_xticks(range(len(pairs)), [n for k,n in pairs])
        for offset, vals, color in zip((-.18,.18), values, (BLUE,ORANGE)):
            xs = [j+offset for j in range(len(pairs))]
            ax.bar(xs, vals, color=color, width=.32)
            for x,y in zip(xs, vals):
                ax.text(x, y+.02*ceiling, f"{y:,.1f}", fontsize=9.6, ha="center", weight="bold")
    fig.legend(handles=[Patch(color=BLUE,label="Forward"),Patch(color=ORANGE,label="Gradient")],
               loc="center", bbox_to_anchor=(.5,.79), ncol=2, frameon=False)
    ratios = [(float(by_name[k+"Grad"]["mean_us"])/float(by_name[k]["mean_us"]), n.replace("\n"," "))
              for k,n in pairs if float(by_name[k]["mean_us"])>0]
    note(fig, "Gradient / forward latency      " + "      ·      ".join(f"{n}  {v:.2f}×" for v,n in ratios))
    return fig


def hccl_chart(rows, label):
    totals = defaultdict(lambda: [0, 0.])
    for r in rows:
        if not r["sum_elapsed_ms"]:
            return None
        row = totals[r["collective"]]
        row[0] += int(r["calls"])
        row[1] += float(r["sum_elapsed_ms"])
    ordered = sorted(totals, key=lambda k: -totals[k][1])
    total_ms = sum(x[1] for x in totals.values())
    if not total_ms or any(x[0] <= 0 for x in totals.values()):
        return None
    pretty = dict(allreduce="AllReduce", allgather="AllGather", broadcast="Broadcast",
                  reducescatter="ReduceScatter", alltoall="AllToAll",alltoallv="AllToAllV")
    n = min(6, len(ordered))
    names = [pretty.get(k,k) for k in ordered[:n]]
    calls = [totals[k][0] for k in ordered[:n]]
    means = [1000*totals[k][1]/totals[k][0] for k in ordered[:n]]
    colors = [ORANGE, BLUE, GREEN, PURPLE, TEAL, GRAY]
    fig = page("HCCL collective communication",
               f"{sum(a[0] for a in totals.values()):,} calls across the reported groups. Elapsed times are summed across calls and can overlap.",label)
    ax = panel(fig, [.078,.24,.39,.51], "Collective calls")
    vertical(ax,names,calls,colors,lambda v:f"{v:,}")
    ax = panel(fig, [.556,.24,.39,.51], "Mean elapsed time per call  (µs)")
    vertical(ax,names,means,colors,lambda v:f"{v:,.1f}")
    ms = totals[ordered[0]][1]
    note(fig, f"{names[0]} accounts for {ms:,.2f} ms of {total_ms:,.2f} ms in summed collective time ({100*ms/total_ms:.2f}%).")
    return fig


def host_chart(rows, label):
    top = sorted(rows,key=lambda r:-float(r["sum_ms"]))[:7]
    if len(top)<2:
        return None
    first = top[0]
    share = float(first["pct_of_summed_durations"])
    op = first["operation"]
    aliases = {"LinearWithGradAccumulationAndAsyncCommunicationBackward":"Linear backward¹",
               "LinearWithGradAccumulationAndAsyncCommunication":"Linear forward¹",
               "autograd::engine::evaluate_function: torch::autograd::AccumulateGrad":"AccumulateGrad",
               "_ReduceFromModelParallelRegion":"Reduce from model parallel"}
    names = [aliases.get(r["operation"],r["operation"]) for r in top[1:]]
    names = [n[:25]+"…" if len(n)>27 else n for n in names]
    fig = page("Host operator self time",
               "Host self time excludes nested calls and may include waiting for device work. Host and device durations can overlap.",label)
    ax = panel(fig,[.075,.254,.314,.505],"Share of host self time  (%)")
    vertical(ax,[op if len(op)<28 else op[:23]+"…","All others"],[share,100-share],[PURPLE,GRAY],lambda v:f"{v:.2f}%",105)
    ax.tick_params(axis="x",labelsize=9.4)
    ax = panel(fig,[.615,.254,.327,.505],"Next highest host self times  (ms)",True)
    horizontal(ax,names,[float(r["sum_ms"]) for r in top[1:]],[BLUE,TEAL,ORANGE,GRAY,GREEN,BLUE],
               lambda v:f"{v:,.1f}")
    if any(n.endswith("¹") for n in names):
        fig.text(.615,.198,"¹ Linear with gradient accumulation and asynchronous communication.",fontsize=9.2,color=SUB)
    note(fig, f"{op[:40]}     ·     {int(first['calls']):,} calls     ·     {float(first['mean_us'])/1000:,.3f} ms per call     ·     {float(first['sum_ms'])/1000:,.3f} s total")
    return fig


def comparisons(path):
    rows = read_csv(path)
    if not 1 <= len(rows) <= 6:
        raise ValueError("Use a comparison CSV with one to six runs.")
    labels = [textwrap.fill(r["run"], 15) for r in rows]
    for filename, title, subtitle, panels in [
        ("steady_state", "Steady-state timing", "Medians over the specified stable window for each run.",
         [("step_ms", "End-to-end step time  (ms)"), ("optimizer_ms", "Optimizer inner step  (ms)")]),
        ("memory", "Peak NPU memory", "Peak values measured in each run. N/A indicates missing measurements.",
         [("allocated_mb","Framework peak allocated  (MB)"), ("hbm_mb","External active HBM peak  (MB)")])]:
        values = []
        for column, _ in panels:
            vals = [float(r[column]) if r.get(column,"").strip().lower() not in ("", "na", "n/a") else None for r in rows]
            if any(v is not None and (v < 0 or not math.isfinite(v)) for v in vals):
                raise ValueError(f"Invalid value in {column}")
            values.append(vals)
        if all(x is None for series in values for x in series):
            continue
        fig = page(title,subtitle,"SciOWL    /    Cross-run comparison    •    " + path.name)
        for left, (_,name), vals in zip([.078,.563],panels,values):
            ax=panel(fig,[left,.26,.385,.488],name)
            vertical(ax,labels,vals,PALETTE,lambda x:f"{x:,.2f}")
            ax.tick_params(axis="x",labelsize=9)
        yield filename,fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default='./sciowl_report/report.html', help="report.html or analyzer output directory")
    parser.add_argument("--runs",type=Path, help="Comparison CSV with run,step_ms,optimizer_ms,allocated_mb,hbm_mb")
    parser.add_argument("--label", default="", help="Short model and topology label")
    parser.add_argument("--out", type=Path, default=Path("./scripts/sciowl_profiling/sciowl_figures"))
    parser.add_argument("--dpi",type=int,default=300)
    args = parser.parse_args()
    if not args.source and not args.runs:
        parser.error("Supply a report, an output directory, or --runs.")
    pages = []
    if args.source:
        data,code = read_profile(args.source)
        steps = data.get("steps",[])
        if not steps:
            parser.error("Missing STEPS table or steps.csv.")
        devices = {r.get("device","") for r in steps}
        if len(devices)>1:
            parser.error("Provide one worker at a time.")
        label = args.label or "SciOWL    /    Ascend"
        rank = re.search(r"rank(\d+)_",code)
        if rank:
            label += "    •    Rank " + rank[1]
        label += "    •    " + ("Profiler step ID " + steps[0]["step"] if len(steps)==1 else f"{len(steps)} profiled steps combined")
        for key,name,draw in [("steps","step_time",step_chart),("kernels","kernel_cost",kernel_chart),
                              ("kernels","forward_gradient",paired_chart),("hccl","hccl",hccl_chart),
                              ("host_self","host_self_time",host_chart)]:
            if data.get(key):
                fig = draw(data[key],label)
                if fig is not None:
                    pages.append((name,fig))
    if args.runs:
        pages.extend(comparisons(args.runs))
    if not pages:
        parser.error("No plottable measurements.")
    args.out.mkdir(parents=True,exist_ok=True)
    gallery = ['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
               '<title>SciOWL profiling figures</title><style>body{background:#edf1f6;margin:0}img{width:100%;display:block;max-width:1500px;margin:1.5em auto} @media print{img{break-after:page;margin:0}}</style>']
    with PdfPages(args.out/"SciOWL_figures.pdf") as pdf:
        for name,fig in pages:
            png = args.out/(name+".png")
            fig.savefig(png,dpi=args.dpi)
            pdf.savefig(fig)
            plt.close(fig)
            img = base64.b64encode(png.read_bytes()).decode()
            gallery.append(f'<img alt="{escape(name)}" src="data:image/png;base64,{img}">')
    (args.out/"SciOWL_figures.html").write_text("\n".join(gallery), encoding="utf-8")
    print(f"Saved {len(pages)} figures to {args.out.resolve()}")


if __name__ == "__main__":
    main()
