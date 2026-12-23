#!/usr/bin/env python3
"""Analyze an entire SciOWL run, compare multiple runs, or inspect one worker. Python 3.9+. Only --tensorboard needs the tensorboard package."""
import argparse
import base64
import io
import textwrap
from html.parser import HTMLParser
import csv
import html
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(128 * 1024 * 1024)


def key(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower().replace("µ", "u").replace("μ", "u"))


def number(value):
    if value is None or str(value).strip().lower() in {"", "n/a", "na", "none", "-", "nan"}:
        return None
    result = float(str(value).strip().replace(",", ""))
    if not math.isfinite(result):
        raise ValueError(f"Non-finite value {value!r}")
    return result


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        fields = [key(c) for c in next(reader, [])]
        for values in reader:
            if values and any(x.strip() for x in values):
                yield dict(zip(fields, values))


def time_ms(row, name, default_unit="us"):
    field = key(name)
    for unit, scale in [("us", .001), ("ms", 1), ("ns", .000001)]:
        if field + unit in row:
            val = number(row[field + unit])
            return None if val is None else val * scale
    val = number(row.get(field))
    return None if val is None else val * (.001 if default_unit == "us" else 1)


def pct(num, den):
    return 100 * num / den if den and num is not None else None


def steps(path, notes):
    result = []
    for row in read_rows(path):
        compute = time_ms(row, "Computing")
        comm = time_ms(row, "Communication")
        only = time_ms(row, "Communication(Not Overlapped)")
        overlap = time_ms(row, "Overlapped")
        free = time_ms(row, "Free")
        if only is None and comm is not None and overlap is not None:
            only = comm - overlap
        if overlap is None and comm is not None and only is not None:
            overlap = comm - only
        if None in (compute, comm, only, overlap, free):
            raise ValueError(f"Missing step timing fields. Columns: {list(row)}")
        if min(compute, comm, only, overlap, free) < -0.001:
            raise ValueError("Negative timing, inspect the step summary")
        accounted = compute + only + free
        if accounted <= 0:
            raise ValueError("No positive accounted time")
        if not math.isclose(comm, only + overlap, abs_tol=.01, rel_tol=.001):
            notes.append("Communication components disagree. Inspect step_trace_time.csv.")
        stage, bubble = time_ms(row, "Stage"), time_ms(row, "Bubble")
        span = stage + bubble if stage is not None and bubble is not None else None
        if span and abs(span - accounted) > .02 * span:
            notes.append("Stage + Bubble differs from accounted time by over 2%. Check trace boundaries.")
        result.append(dict(step=row.get("step") or "capture", device=row.get("deviceid", ""),
                           compute_ms=compute, comm_ms=comm, overlapped_ms=overlap,
                           comm_only_ms=only, free_ms=free, accounted_ms=accounted,
                           comm_overlap_pct=pct(overlap, comm), comm_only_pct=pct(only, accounted),
                           free_pct=pct(free, accounted), stage_plus_bubble_ms=span,
                           preparing_ms=time_ms(row, "Preparing")))
    return result


def durations(path, kind, notes):
    # Aggregate as we stream, avoiding a full trace or dataframe in memory.
    totals = defaultdict(lambda: [0, 0.0])
    skipped = 0
    for row in read_rows(path):
        if kind == "kernel":
            name = row.get("type") or row.get("optype") or row.get("name")
            value = time_ms(row, "Duration")
            if value is None:
                value = time_ms(row, "Task Duration")
        else:
            name = row.get("name")
            value = time_ms(row, "Host Self Duration")
        if not name or value is None or value < 0:
            skipped += 1
            continue
        totals[name][0] += 1
        totals[name][1] += value
    if skipped:
        notes.append(f"{path.name}: omitted {skipped} rows with missing name or timing.")
    total = sum(v[1] for v in totals.values())
    return [dict(operation=name, calls=count, sum_ms=ms, mean_us=1000 * ms / count,
                 pct_of_summed_durations=pct(ms, total))
            for name, (count, ms) in sorted(totals.items(), key=lambda pair: -pair[1][1])]


def collective_name(name):
    compact = key(name.split("@")[0])
    for op in ("allreduce", "allgather", "reducescatter", "alltoallvc", "alltoallv",
               "alltoall", "broadcast", "batchsendrecv", "receive", "send", "reduce", "scatter"):
        if op in compact:
            return op
    return name.split("__")[0].split("@")[0]


def communication(path, notes):
    with path.open(encoding="utf-8-sig") as f:
        tree = json.load(f)
    metrics = ["Elapse Time", "Transit Time", "Wait Time", "Synchronization Time"]
    groups = defaultdict(list)

    def visit(obj, parts):
        if not isinstance(obj, dict):
            return
        for name, child in obj.items():
            if key(name).startswith("total") or not isinstance(child, dict):
                continue
            if key(name) != "communicationtimeinfo":
                visit(child, parts + [name])
                continue
            if not parts:
                continue
            times = {key(k): v for k, v in child.items()}
            values = [time_ms(times, metric, "ms") for metric in metrics]
            if values[0] is None:
                values[0] = time_ms(times, "Elapsed Time", "ms")
            op = parts[-1]
            step = next((s for s in parts[:-1] if s.lower().startswith("step")), "capture")
            group = op.partition("@")[2]
            groups[step, collective_name(op), group].append(values)

    visit(tree, [])
    result = []
    for (step, op, group), calls in groups.items():
        sums = [sum(v) if None not in v else None for v in zip(*calls)]
        result.append(dict(step=step, collective=op, group=group, calls=len(calls),
                           sum_elapsed_ms=sums[0], sum_transit_ms=sums[1],
                           sum_wait_ms=sums[2], sum_sync_ms=sums[3]))
    if any(r["sum_elapsed_ms"] is None for r in result):
        notes.append("Some HCCL calls lack elapsed time. Unavailable sums are blank.")
    return sorted(result, key=lambda r: -(r["sum_elapsed_ms"] or 0))


def log_summary(args, notes):
    first, last = args.window
    if not 0 < first <= last or min(args.gbs, args.seq, args.npus) <= 0:
        raise ValueError("Choose positive dimensions and a valid inclusive log window")
    pattern = re.compile(r"\biteration\s+(\d+)\s*/.*?elapsed time per iteration\s*\(ms\)\s*:\s*([\d.]+)", re.I)
    values = {}
    with args.log.open(errors="replace") as stream:
        for line in stream:
            match = pattern.search(line)
            if not match or not first <= int(match[1]) <= last:
                continue
            i, ms = int(match[1]), float(match[2])
            if i in values or not math.isfinite(ms) or ms <= 0:
                raise ValueError(f"Repeated iteration or invalid time at {i}")
            if re.search(r"skipped iterations\s*:\s*[1-9]", line, re.I):
                raise ValueError(f"Skipped update at iteration {i}")
            values[i] = ms
    if not values:
        raise ValueError("No matching iterations. Check the log path, window and logging rank.")
    if len(values) != last - first + 1:
        raise ValueError("Incomplete timing window. Choose a contiguous range with log interval 1.")
    durations_ms = sorted(values.values())
    rate = args.gbs * args.seq * 1000 / statistics.mean(durations_ms)
    return [dict(first=first, last=last, samples=len(values), mean_ms=statistics.mean(durations_ms),
                 p50_ms=statistics.median(durations_ms), p95_ms=durations_ms[math.ceil(.95*len(values))-1],
                 nominal_tokens_s=rate, nominal_tokens_s_per_npu=rate / args.npus)]


# Keep sampled values distinct from allocator high-water marks. Neither is
# external HBM usage. The maxima of different counters may occur at different times.
MEM_METRICS = ("allocated", "reserved", "active", "max_allocated", "max_reserved")


class MemoryPeaks:
    def __init__(self):
        self.groups = {}

    def record(self, source, scope, unit, values):
        good = {k: v for k, v in values.items() if v is not None and math.isfinite(v) and v >= 0}
        if not good:
            return
        ident = source, scope, unit
        if ident not in self.groups:
            self.groups[ident] = dict(source=source, scope=scope, unit=unit,
                                      **dict.fromkeys(MEM_METRICS))
        row = self.groups[ident]
        for k, v in good.items():
            row[k] = v if row[k] is None else max(row[k], v)


def profiler_memory(folder, peaks, notes):
    """Stream Ascend counters. Keep PTA, GE, combined and process rows separate."""
    for filename, prefix in (("memory_record.csv", ""), ("operator_memory.csv", "allocation")):
        path = folder / filename
        if not path.is_file():
            continue
        before = len(peaks.groups)
        try:
            for row in read_rows(path):
                device = row.get("devicetype") or row.get("deviceid") or "device unspecified"
                if device.strip().lower().startswith("cpu"):
                    continue
                scope = (row.get("component") or "Operator snapshots") + " · " + device
                values = {k: number(row.get(prefix + "total" + k + "mb")) for k in MEM_METRICS[:3]}
                peaks.record(filename, scope, "MB", values)
        except (OSError, ValueError, csv.Error) as exc:
            notes.append(f"{filename} could not be fully parsed. {exc}")
        if len(peaks.groups) > before:
            return
        notes.append(f"No usable memory totals in {filename}.")


def log_memory(path, peaks):
    # Example: [Rank 0] (after 1 iterations) memory (MB) | allocated: ... | max allocated: ...
    label = re.compile(r"\bmemory\s*\((Mi?B|Gi?B)\)", re.I)
    field = re.compile(r"\b((?:max\s+)?(?:allocated|reserved)|active)\s*:\s*"
                       r"([0-9][0-9,.]*(?:[eE][+-]?[0-9]+)?)", re.I)
    with path.open(errors="replace") as stream:
        for line in stream:
            header = label.search(line)
            if not header:
                continue
            match = re.search(r"\brank\s*[:=]?\s*(\d+)", line, re.I)
            scope = "Rank " + match[1] if match else "Rank unspecified"
            unit = header[1].upper()
            scale = {"MB":1, "MIB":1, "GB":1000, "GIB":1024}[unit]
            values = {"_".join(k.lower().split()): number(v) * scale
                      for k,v in field.findall(line[header.end():])}
            peaks.record("Training log", scope, "MiB" if "I" in unit else "MB", values)


def tensorboard_memory(path, peaks, notes):
    files = [path] if path.is_file() else sorted(path.rglob("events.out.tfevents.*"))
    if not files:
        notes.append(f"No TensorBoard events found at {path}.")
        return
    try:
        from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
        from tensorboard.util.tensor_util import make_ndarray
    except ImportError as exc:
        notes.append(f"Reading --tensorboard requires the tensorboard package. {exc}")
        return
    tags = {}
    for metric in MEM_METRICS:
        short = metric.replace("_", "")
        for start in ("mem", "memory", ""):
            tags[start + short + "bytes"] = metric
            if not short.startswith("max"):
                tags[start + short + "bytesallcurrent"] = metric
                if metric != "active":
                    tags[start + short + "bytesallpeak"] = "max_" + metric
    for i, file in enumerate(files, 1):
        seen = set()
        found = False
        try:
            for event in LegacyEventFileLoader(str(file)).Load():
                for summary in event.summary.value:
                    tag = summary.tag.rsplit("/", 1)[-1]
                    if "mem" in tag.lower() or "bytes" in tag.lower():
                        seen.add(tag)
                    metric = tags.get(key(tag))
                    if not metric:
                        continue
                    if summary.HasField("simple_value"):
                        value = summary.simple_value
                    elif summary.HasField("tensor"):
                        value = make_ndarray(summary.tensor)
                        if value.size != 1:
                            continue
                        value = float(value.item())
                    else:
                        continue
                    if math.isfinite(value) and value >= 0:
                        peaks.record(f"TensorBoard {i}", str(file.relative_to(path) if path.is_dir() else file.name),
                                     "MiB", {metric: value / 1048576})
                        found = True
        except Exception as exc:
            # TensorBoard versions use different exceptions for damaged files.
            notes.append(f"Could not finish reading {file.name}. {exc}")
        if not found:
            notes.append(f"No recognized memory scalars in {file.name}. Related tags include "
                         + (", ".join(sorted(seen)[:10]) or "none") + ".")
    if len(files) > 1:
        notes.append("Each TensorBoard file is shown separately. Select a single event file with "
                     "--tensorboard to isolate a run.")


def collect_memory(args, folder, notes):
    peaks = MemoryPeaks()
    if folder:
        profiler_memory(folder, peaks, notes)
    if args.log:
        try:
            log_memory(args.log, peaks)
        except (OSError, ValueError) as exc:
            notes.append(f"Training log memory could not be fully parsed. {exc}")
    if args.tensorboard:
        tensorboard_memory(args.tensorboard, peaks, notes)
    return list(peaks.groups.values())


def memory_panel(add, rows):
    if not rows:
        add("memory", "NPU memory allocation",
            "No allocation measurements were found in the supplied inputs. Peak allocated and reserved memory are unavailable.",
            [], "Use --log with the training log or --tensorboard with the matching event file. "
            "For per-step allocation records, enable --profile-with-memory and analyze the new Ascend export.")
        return
    charts = []
    details = []
    for row in rows:
        source = row["source"]
        unit = row["unit"]
        scope = row["scope"]
        if source.startswith("TensorBoard"):
            heading = source
        elif source == "Training log":
            heading = source + " · " + scope
        else:
            heading = scope
        labels = ["Allocated", "Reserved", "Active", "Max allocated", "Max reserved"]
        present = [(label, row[k], color) for k, label, color in
                   zip(MEM_METRICS, labels, [BLUE, GREEN, GRAY, PURPLE, ORANGE]) if row[k] is not None]
        if present:
            names, values, colors = zip(*present)
            charts.append(chart(heading[:42] + f" ({unit})", list(names), list(values), colors, ",.2f"))
        if source.startswith("TensorBoard") or source == "Training log":
            details.append("Log and TensorBoard maxima cover each supplied file, independent of the timing window. "
                           "The TensorBoard writer may be on another rank.")
        if source == "operator_memory.csv":
            details.append("Operator snapshots cover allocation events only.")
    details.append("Components can overlap. Do not add these values or interpret them as total device HBM usage.")
    add("memory", "NPU memory allocation",
        "Allocated, reserved and active show the highest observed samples. Max allocated and max reserved are "
        "allocator high-water marks reported by the source. Missing counters are omitted. "
        "Units follow the source, with TensorBoard bytes converted to MiB.",
        charts, " ".join(dict.fromkeys(details)), rows)


def display(x):
    if isinstance(x,float) and 0 < abs(x) < .0001:
        return f"{x:.5g}"
    if x is None:
        return ""
    return f"{x:.4f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


class TableReader(HTMLParser):
    """Recover only the tables embedded in the original SciOWL HTML export."""
    def __init__(self):
        super().__init__()
        self.tables = {}
        self.counts = {}
        self.section = ""
        self.text = []
        self.worker = ""

    def handle_starttag(self, tag, attrs):
        if tag in ("h2","code","a","summary","th","td"):
            self.text = []
        if tag == "tr":
            self.row = []
        if tag == "table":
            self.headers = []

    def handle_data(self, data):
        self.text.append(data)

    def handle_endtag(self, tag):
        if tag == "h2":
            self.section = "_".join("".join(self.text).lower().split())
            self.section = {"step_time_and_overlap":"steps","kernel_duration_and_latency":"kernels",
                            "hccl_communication":"hccl","host_operator_self_time":"host_self",
                            "training_log":"log_window","npu_memory_allocation":"memory"}.get(self.section,self.section)
        elif tag == "summary":
            match = re.search(r"of (\d+) rows", "".join(self.text))
            if match:
                self.counts[self.section] = int(match[1])
        elif tag == "code":
            self.worker = "".join(self.text)
        elif tag == "a":
            match = re.search(r"All (\d+) rows", "".join(self.text))
            if match:
                self.counts[self.section] = int(match[1])
        elif tag in ("th","td"):
            self.row.append("".join(self.text).strip())
        elif tag == "tr":
            if not self.headers:
                self.headers = self.row
            elif self.row:
                self.tables.setdefault(self.section,[]).append(dict(zip(self.headers,self.row)))


def restore_tables(source, notes):
    reader = TableReader()
    names = ("steps","kernels","hccl","host_self","log_window","memory")
    if source.is_file():
        reader.feed(source.read_text(encoding="utf-8-sig"))
    else:
        for name in names:
            file = source / (name+".csv")
            if file.exists():
                with file.open(encoding="utf-8-sig",newline="") as stream:
                    reader.tables[name] = list(csv.DictReader(stream))
    tables = {}
    for name in names:
        if not reader.tables.get(name):
            continue
        rows = reader.tables[name]
        for row in rows:
            for col, value in row.items():
                if col in ("step","device","operation","group","collective","source","scope","unit"):
                    continue
                row[col] = int(value) if col in ("calls","first","last","samples") else number(value)
        tables[name] = rows
        count = reader.counts.get(name,len(rows))
        if count > len(rows):
            notes.append(f"Original HTML includes {len(rows)} of {count} {name.replace('_',' ')} rows. "
                         "The table and its CSV download contain the available rows.")
    if "steps" not in tables:
        raise ValueError("Expected the original analyze_sciowl.py report or a directory containing steps.csv.")
    return tables, reader.worker or str(source), reader.counts


BLUE, ORANGE, GREEN, PURPLE, GRAY = "#3c72e5", "#f68333", "#2caa69", "#9357db", "#7b899e"
PALETTE = [GRAY, BLUE, ORANGE, GREEN, PURPLE, "#149aab", "#c84f70"]
esc = html.escape


def encoded(mime, text):
    return "data:" + mime + ";base64," + base64.b64encode(text.encode()).decode()


def chart(title, labels, values, colors, fmt=",.1f", *, horizontal=False, percentage=False, legend=()):
    """Standalone SVG. Empty measurements stay blank rather than becoming zero."""
    width = 570
    height = max(324, 52 + 34 * len(labels)) if horizontal else 327
    series = values if legend else [values]
    valid = [v for s in series for v in s if v is not None]
    if not valid:
        return ""
    maximum = max(valid) or 1
    unit = 10 ** math.floor(math.log10(maximum / 4))
    tick = next(n * unit for n in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if 4*n*unit >= maximum)
    high = 100 if percentage else tick * 4
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           f'role="img" aria-label="{esc(title)}" font-family="Arial, sans-serif" fill="#19243b">',
           f'<title>{esc(title)}</title><rect width="100%" height="100%" fill="white"/>']

    def text(x, y, value, anchor="middle", size=13, bold=False, fill="#26374e"):
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" fill="{fill}">{esc(str(value))}</text>')

    def bar(x, y, w, h, color, tip):
        svg.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" '
                   f'fill="{color}" rx="{min(3,w/2,h/2):.2f}"><title>{esc(tip)}</title></rect>')

    text(4, 20, title, "start", 16, True)
    for i, name in enumerate(legend):
        x = 374 + i*95
        bar(x, 9, 11, 11, colors[i], name)
        text(x+16, 20, name, "start", 12)
    if horizontal:
        left = 207
        for i, (label, value) in enumerate(zip(labels, values)):
            y = 50 + 34*i
            short = label if len(label) <= 28 else label[:25] + "…"
            text(left-10, y+5, short, "end", 12.5)
            bar(left, y-9, 282, 18, "#f0f4fa", label)
            if value is not None:
                val = format(value, fmt)
                bar(left, y-9, 282 * value/maximum, 18, colors[i % len(colors)], label + " · " + val)
                text(width-3, y+5, val, "end", 13, True)
    else:
        left, top, bottom = 61, 57, 263
        span = width - left - 8
        bar(left, top, span, bottom-top, "#f9fbfe", title)
        for i in range(5):
            y = bottom - (bottom-top)*i/4
            svg.append(f'<path d="M{left} {y}h{span}" stroke="#dce3ee"/>')
            tick_label = f"{high*i/4:,.5g}" + ("%" if percentage else "")
            text(left-8, y+4, tick_label, "end", 12, fill="#59687d")
        slot = span/len(labels)
        bw = slot * .63 / len(series)
        for i, label in enumerate(labels):
            middle = left + (i+.5)*slot
            lines = [line for part in label.splitlines() for line in textwrap.wrap(part, max(7, int(slot/7.3)))] or [""]
            for j, line in enumerate(lines[:3]):
                if j == 2 and len(lines) > 3:
                    line = line[:-1] + "…"
                text(middle, bottom+21+16*j, line, size=12.6)
            for k, s in enumerate(series):
                v = s[i]
                if v is not None and (v < 0 or not math.isfinite(v)):
                    raise ValueError(f"Invalid chart value for {label}")
                x = middle + (k - (len(series)-1)/2) * (bw+3)
                size = (bottom-top)*(v or 0)/high
                val = "N/A" if v is None else format(v, fmt) + ("%" if percentage else "")
                tip = (legend[k] + " · " if legend else "") + label + " · " + val
                bar(x-bw/2, bottom-size, bw, size, colors[(k if legend else i) % len(colors)], tip)
                text(x, bottom-size-8, val, size=11.5 if legend or len(labels)>4 else 13, bold=True)
    svg.append("</svg>")
    return "".join(svg)


def table_html(name, rows, count=None):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    partial = count is not None and count > len(rows)
    desc = f"{len(rows)} of {count} rows from the original report" if partial else f"{len(rows):,} rows"
    fname = name + ("_preview" if partial else "") + ".csv"
    parts = [f'<details><summary>Data table · {desc}</summary>',
             f'<a class="download" download="{fname}" href="{encoded("text/csv",buffer.getvalue())}">Download {fname}</a>',
             '<div class="scroll"><table><thead><tr>',
             "".join(f"<th>{esc(k)}</th>" for k in rows[0]), "</tr></thead><tbody>"]
    for row in rows:
        parts.append("<tr>" + "".join(f"<td>{esc(display(x))}</td>" for x in row.values()) + "</tr>")
    parts.append("</tbody></table></div></details>")
    return "".join(parts)


STYLE = """
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:#f3f6fa;color:#17243c;font:15px/1.55 Arial,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1230px,94%);margin:32px auto 64px}header{margin:0 4px 22px}
h1,h2,p{margin:0}h1{font-size:clamp(25px,3vw,34px);letter-spacing:-.7px}
h2{font-size:23px;letter-spacing:-.35px}p,small{color:#52637b}small{font-size:14px}
.kicker{font-size:12px;color:#305fd0;letter-spacing:1.6px;font-weight:700}
nav{display:flex;gap:10px 25px;flex-wrap:wrap;margin-top:16px;font-size:14px}
a,summary{color:#285bb6;text-decoration:none;font-weight:bold;cursor:pointer}a:hover,summary:hover{text-decoration:underline}
section,.metrics{background:white;border:1px solid #dce3ec;border-radius:13px;margin:18px 0;overflow:hidden}
section{padding:23px 27px;scroll-margin:12px}.metrics{display:grid;grid-template-columns:repeat(4,1fr)}
.metrics div{padding:17px 24px;border-left:1px solid #e5eaf1}.metrics div:first-child{border:0}
strong{display:block;font-size:28px;line-height:1.35;letter-spacing:-.5px}
.charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:27px;margin:20px 0 8px}
figure{margin:0;min-width:0}svg{display:block;width:100%}svg rect:hover{opacity:.82}
.share{font-size:12px;display:block;text-align:right;color:#61718a}
.insight{margin:8px 0 0;border-left:3px solid #4073dc;padding:8px 14px;background:#f4f8ff;color:#203e6a;font-weight:600}
details{border-top:1px solid #e6ecf4;margin-top:18px;padding-top:12px;font-size:14px}
.download{display:inline-block;margin:10px 0}.scroll{overflow:auto;max-height:440px}
table{border-collapse:collapse;font-size:13px;width:100%;white-space:nowrap}
td,th{padding:7px 12px;text-align:right;border-bottom:1px solid #e4e9f2}th{position:sticky;top:0;background:#edf2f9}
td:first-child,th:first-child{text-align:left}tr:hover{background:#f5f9fe}
aside{padding:8px 12px;background:#fff6e6;color:#805019;overflow-wrap:anywhere}code{overflow-wrap:anywhere}
@media(max-width:900px){.charts{grid-template-columns:1fr}.metrics{grid-template-columns:1fr 1fr}
section{padding:16px}.metrics div{padding:12px}strong{font-size:22px}h2{font-size:20px}}
@media print{section,.metrics{break-inside:avoid}nav,summary,.share{display:none}body{background:white}
main{width:100%}.charts{grid-template-columns:1fr 1fr}}
"""


def visuals(tables, worker, args, notes, counts):
    sections, links, metrics = [], [], []

    def add(name, title, caption, charts, insight="", data=None):
        links.append(f'<a href="#{name}">{esc(title)}</a>')
        parts = [f'<section id="{name}"><h2>{esc(title)}</h2><p>{esc(caption)}</p>']
        figures = []
        for i, svg in enumerate(charts, 1):
            if svg:
                url = encoded("image/svg+xml", svg)
                figures.append(f'<figure>{svg}<a href="{url}" class="share" download="{name}_{i}.svg">Save SVG ↓</a></figure>')
        if figures:
            parts.append('<div class="charts">' + "".join(figures) + "</div>")
        if insight:
            parts.append(f'<p class="insight">{esc(insight)}</p>')
        if data:
            parts.append(table_html(name, data, counts.get(name)))
        sections.append("".join(parts) + "</section>")

    rows = tables.get("steps", [])
    metadata = []
    rank = re.search(r"rank(\d+)_", str(worker))
    if rank:
        metadata.append("Rank " + rank[1])
    if rows:
        metadata.append("Profiler step ID " + str(rows[0]["step"]) if len(rows)==1 else f"{len(rows)} recorded steps")
        def seconds(field):
            return sum(r[field] for r in rows) / 1000
        compute, comm, overlap, only, free, span = map(seconds, (
            "compute_ms","comm_ms","overlapped_ms","comm_only_ms","free_ms","accounted_ms"))
        share = f"{100*overlap/comm:.2f}%" if comm else "N/A"
        metrics = [("Accounted time", f"{span:,.3f} s"), ("Compute incl. overlap", f"{compute:,.3f} s"),
                   ("Communication", f"{comm:,.3f} s"), ("Communication overlap", share)]
        charts = []
        if compute >= overlap >= 0 and min(only,free) >= 0 and math.isclose(comm, only+overlap, abs_tol=.00001,rel_tol=.001):
            charts.append(chart("Time by activity (s)", ["Compute only","Compute + communication","Communication only","Free"],
                                [compute-overlap, overlap, only, free], [BLUE,GREEN,ORANGE,GRAY],",.3f"))
            if comm:
                charts.append(chart("Share of communication time", ["Overlapping compute","Without concurrent compute"],
                                    [100*overlap/comm,100*only/comm], [GREEN,ORANGE],".2f",percentage=True))
        else:
            notes.append("Check the step timing components before interpreting overlap.")
        add("steps", "Step time and overlap", "Time is summed over the recorded steps. Each interval contributes once to the activity breakdown.",
            charts, f"Communication without concurrent compute took {only:,.3f} s ({100*only/span:.2f}% of accounted time). Free time was {100*free/span:.2f}%.", rows)

    memory_panel(add, tables.get("memory", []))

    kernels = tables.get("kernels", [])
    if kernels:
        top = sorted(kernels, key=lambda r: -r["sum_ms"])[:9]
        names = [r["operation"] for r in top]
        colors = [ORANGE if re.search("hcom|allreduce|hccl",s,re.I) else BLUE if "MatMul" in s else
                  PURPLE if "Attention" in s else GREEN if "Norm" in s else GRAY for s in names]
        add("kernels","Kernel duration and latency", "Top kernel types by cumulative duration. Concurrent streams can contribute time simultaneously.",
            [chart("Summed duration (s)", names, [r["sum_ms"]/1000 for r in top], colors, ",.3f", horizontal=True),
             chart("Mean latency per call (µs)", names, [r["mean_us"] for r in top], colors, horizontal=True)],
            f'These {len(top)} types account for {sum(r["pct_of_summed_durations"] or 0 for r in top):.2f}% of summed kernel duration.', kernels)
        by_name = {r["operation"]:r for r in kernels}
        pairs = [("FlashAttentionScore","FlashAttention"), ("RmsNorm","RMSNorm"),
                 ("SwiGlu","SwiGLU"), ("RotaryPositionEmbedding","RoPE")]
        pairs = [(k,n) for k,n in pairs if k in by_name and k+"Grad" in by_name]
        if pairs:
            charts = []
            for title, field in [("Summed duration (ms)","sum_ms"), ("Mean latency per call (µs)","mean_us")]:
                series = [[by_name[k+suffix][field] for k,n in pairs] for suffix in ("","Grad")]
                charts.append(chart(title, [n for k,n in pairs], series, [BLUE,ORANGE],legend=("Forward","Gradient")))
            ratios = [f'{name} {by_name[k+"Grad"]["mean_us"]/by_name[k]["mean_us"]:.2f}×'
                      for k,name in pairs if by_name[k]["mean_us"]]
            add("gradient","Forward and gradient kernels","Pairs use the recorded operator type and its corresponding gradient kernel.",
                charts, "Gradient / forward latency     " + "   ·   ".join(ratios) if ratios else "")

    if tables.get("hccl"):
        groups = defaultdict(list)
        for row in tables["hccl"]:
            groups[row["collective"]].append(row)
        pretty = dict(allreduce="AllReduce",allgather="AllGather",broadcast="Broadcast",reducescatter="ReduceScatter",
                      alltoall="AllToAll",alltoallv="AllToAllV")
        totals = []
        for op, group in groups.items():
            durations_ms = [r["sum_elapsed_ms"] for r in group]
            elapsed = sum(durations_ms) if None not in durations_ms else None
            totals.append((pretty.get(op,op), sum(r["calls"] for r in group), elapsed))
        totals.sort(key=lambda x: -(x[2] or 0))
        names, calls, times = zip(*totals[:6])
        colors = [ORANGE,BLUE,GREEN,PURPLE,GRAY,"#139c9b"]
        means = [1000*v/n if v is not None and n else None for n,v in zip(calls,times)]
        msg = ""
        if all(t is not None for _,_,t in totals):
            total = sum(t for _,_,t in totals)
            if total:
                msg = f"{names[0]} accounts for {times[0]:,.2f} ms of {total:,.2f} ms in summed collective time ({100*times[0]/total:.2f}%)."
        add("hccl","HCCL communication", "Calls are grouped by collective across process groups. Elapsed times can overlap. Up to six collectives are shown.",
            [chart("Collective calls",names,calls,colors,",d"),chart("Mean elapsed time per call (µs)",names,means,colors)],msg,tables["hccl"])

    if tables.get("host_self"):
        host = sorted(tables["host_self"],key=lambda r:-r["sum_ms"])
        first = host[0]
        share = first["pct_of_summed_durations"]
        charts = []
        if share is not None:
            op = first["operation"]
            charts.append(chart("Share of host self time", [op if len(op)<=32 else op[:30]+"…","All others"],
                                [share,100-share],[PURPLE,GRAY],".2f",percentage=True))
        if len(host)>1:
            aliases = {"LinearWithGradAccumulationAndAsyncCommunicationBackward":"Linear backward",
                       "LinearWithGradAccumulationAndAsyncCommunication":"Linear forward",
                       "autograd::engine::evaluate_function: torch::autograd::AccumulateGrad":"AccumulateGrad",
                       "_ReduceFromModelParallelRegion":"Reduce from model parallel"}
            names = [aliases.get(r["operation"],r["operation"]) for r in host[1:7]]
            charts.append(chart("Next highest host self times (ms)",names,[r["sum_ms"] for r in host[1:7]],
                                [BLUE, GREEN, ORANGE, GRAY, PURPLE, BLUE],horizontal=True))
        add("host_self","Host operator self time","Self time excludes nested calls and may include waits for device work.",
            charts, f'{first["operation"]}   ·   {first["calls"]:,} calls   ·   {first["mean_us"]/1000:.3f} ms per call   ·   {first["sum_ms"]/1000:.3f} s total',host)

    if tables.get("log_window"):
        r = tables["log_window"][0]
        add("log_window","Training log",f'Iterations {r["first"]}–{r["last"]}. Throughput counts nominal token slots.',
            [chart("Step time (ms)",["Mean","Median","P95"],[r["mean_ms"],r["p50_ms"],r["p95_ms"]],[GRAY,BLUE,ORANGE]),
             chart("Throughput (tokens/s)",["All NPUs","Per NPU"],[r["nominal_tokens_s"],r["nominal_tokens_s_per_npu"]],[BLUE,GREEN])],
            data=tables["log_window"])

    if args.runs:
        with args.runs.open(encoding="utf-8-sig", newline="") as stream:
            runs = list(csv.DictReader(stream))
        if not 1 <= len(runs) <= 6 or any(not r.get("run") for r in runs):
            raise ValueError("Comparison CSV requires one to six named runs.")
        for name,title,fields in [
            ("timing","Steady-state timing",[("step_ms","Median step (ms)"),("optimizer_ms","Median optimizer inner step (ms)")]),
            ("memory_comparison","Peak NPU memory comparison",[("allocated_mb","Framework peak allocated (MB)"),("hbm_mb","External active HBM peak (MB)")])]:
            graphs = [chart(t,[r["run"] for r in runs],[number(r.get(k)) for r in runs],PALETTE,",.2f") for k,t in fields]
            if any(graphs):
                add(name,title,"Comparison CSV measurements. N/A indicates an unavailable value.",graphs)

    page = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>SciOWL | Ascend profile</title><style>{STYLE}</style></head><body><main>',
            '<header><div class="kicker">SCIOWL &nbsp; / &nbsp; ASCEND PROFILING</div>',
            f'<h1>{esc(args.label)}</h1><p>{esc("   ·   ".join(metadata))}</p><nav>{"".join(links)}</nav></header>']
    if metrics:
        page.append('<div class="metrics">' + "".join(
            f'<div><small>{title}</small><strong>{v}</strong></div>' for title,v in metrics) + '</div>')
    page.extend(sections)
    page += [f'<aside>{esc(note)}</aside>' for note in notes]
    page.append(f'<details><summary>Source directory</summary><code>{esc(str(worker))}</code></details></main></body></html>')
    return "\n".join(page)


# Multi-rank Level 2 comparison. Read one worker at a time, never trace_view.json.
RUN_PATTERN = re.compile(
    r"(?:moe|dense)_nn(?P<nodes>\d+)tp(?P<tp>\d+)pp(?P<pp>\d+)cp(?P<cp>\d+)"
    r"mbs(?P<mbs>\d+)gbs(?P<gbs>\d+)start(?P<start>\d+)end(?P<end>\d+)"
    r"rank-1level2(?:_.*)?$", re.I)


def configs(paths, per_node, seq):
    dirs = set()
    for root in paths:
        if not root.is_dir():
            raise ValueError(f"Expected a profiling directory at {root}")
        for p in [root] if RUN_PATTERN.fullmatch(root.name) else root.iterdir():
            if p.is_dir() and RUN_PATTERN.fullmatch(p.name):
                dirs.add(p.resolve())
    if not 1 <= len(dirs) <= 6:
        raise ValueError(f"Found {len(dirs)} dense or MoE rank-1level2 runs. Give 1–6 run folders or their parent.")
    runs = []
    for p in sorted(dirs):
        d = {k:int(v) for k,v in RUN_PATTERN.fullmatch(p.name).groupdict().items()}
        d["model"]=p.name.split("_")[0].lower()
        world = d["nodes"]*per_node
        mp = d["tp"]*d["pp"]*d["cp"]
        if min(world,mp,seq,d["mbs"],d["gbs"]) <= 0 or world % mp:
            raise ValueError(f"Invalid parallel dimensions for {p.name}")
        dp = world//mp
        if d["gbs"] % (dp*d["mbs"]):
            raise ValueError(f"Non-integral accumulation for {p.name}")
        runs.append(dict(**d, npus=world, dp=dp, microbatches=d["gbs"]//(dp*d["mbs"]),
                         seq=seq, tokens=d["gbs"]*seq, path=p))
    runs.sort(key=lambda d:(d["model"],d["nodes"],d["tp"] if d["model"]=="moe" else -d["tp"],d["gbs"],d["mbs"]))
    for i,d in enumerate(runs):
        d["run"] = chr(65+i)
    return runs


def rank_of(folder):
    ids = set()
    for path, regex in ((folder.parent, r"profiler_info_(\d+)\.json"),
                        (folder, r"ascend_pytorch_profiler_(\d+)\.db")):
        for p in path.iterdir():
            m = re.fullmatch(regex,p.name)
            if m:
                ids.add(int(m[1]))
    if not ids:
        m = re.search(r"(?:^|[_-])rank[_-]?(\d+)(?:[_-]|$)",folder.parent.name,re.I)
        if m:
            ids.add(int(m[1]))
    if len(ids)>1:
        raise ValueError("conflicting rank IDs in worker metadata")
    return next(iter(ids),None)


def optional_num(v):
    try:
        return number(v)
    except (TypeError,ValueError):
        return None


def percentile95(values):
    return sorted(values)[math.ceil(.95*len(values))-1] if values else None


def avg(xs):
    valid = [x for x in xs if x is not None]
    return statistics.mean(valid) if valid else None


def shape_list(s):
    # Ascend uses semicolon-separated inputs. Accept nested bracket lists too.
    s = re.sub(r"\]\s*,\s*\[",";",s.strip().strip(";"))
    shapes = []
    for part in s.split(";"):
        nums = part.strip(" []()\t\"'")
        if not re.fullmatch(r"\d+(?:\s*[x, ]\s*\d+)+",nums):
            return []
        shapes.append(tuple(map(int,re.findall(r"\d+",nums))))
    return shapes


def gemm_dims(op, ins, outs):
    # Use a strict dense MatMul whitelist. Ambiguous shapes, padding, fusion,
    # grouped and broadcast products get timing only.
    if not re.fullmatch(r"(?:batch)?matmul(?:v\d+)?|gemm|mm|bmm",key(op)):
        return None
    ab, c = shape_list(ins), shape_list(outs)
    if len(ab)!=2 or len(c)!=1 or min(len(x) for x in ab+c)<2:
        return None
    a,b = ab
    out = c[0]
    if a[:-2] != b[:-2] or a[:-2] != out[:-2]:
        return None
    m,n = out[-2:]
    ks = {k for u,k in (a[-2:],a[-2:][::-1]) for v,w in (b[-2:],b[-2:][::-1])
          if u==m and w==n and k==v}
    if len(ks)!=1 or min(a+b+out)<=0:
        return None
    return math.prod(out[:-2]),m,n,ks.pop()


# MoE measurements. Kernel names are hints, never router counters.
MOE_STAGES = ("Grouped GEMM","Routing","Dispatch","Combine","Permutation","Fused exchange")
EXCHANGE = {"alltoall","alltoallv","alltoallvc"}


def moe_stage(op,name):
    for text in (op,name):
        t=key(text)
        if not t:
            continue
        if "moe" in t and "dispatch" in t and "combine" in t:
            return "Fused exchange"
        if "moe" in t and "dispatch" in t:
            return "Dispatch"
        if "moe" in t and "combine" in t:
            return "Combine"
        if any(k in t for k in ("groupedmatmul","groupedgemm","groupmatmul","groupgemm","moegmm","moegemm","expertgemm")) or t=="gmm":
            return "Grouped GEMM"
        if any(k in t for k in ("moeunpermute","moepermute","moetokenpermute","moetokenunpermute",
                                "moefinalizerouting","moereorders","moeinittoken","moeinitrouting")):
            return "Permutation"
        if any(k in t for k in ("moegating","moerouter","moerouting","moetopk","gatingtopk","routertopk","moesoftmax","moegate")):
            return "Routing"
    return None


def moe_worker(samples,ops,meta,steps_n,data):
    def per(x):
        return x/steps_n if steps_n and x is not None else None
    stage_values=defaultdict(list)
    for (stage,op),values in samples.items():
        stage_values[stage].extend(values)
        data["moe_kernels"].append(dict(**meta,stage=stage,operation=op,calls=len(values),
            total_ms=sum(values)/1000,mean_us=statistics.mean(values),p50_us=statistics.median(values),
            p95_us=percentile95(values),max_us=max(values)))
    for stage,v in stage_values.items():
        data["moe_latency"].append(dict(**meta,stage=stage,calls=len(v),calls_per_step=per(len(v)),
            ms_per_step=per(sum(v)/1000),p50_us=statistics.median(v),p95_us=percentile95(v),
            mean_us=statistics.mean(v),max_us=max(v)))
    for op in ops:
        if op["collective"] in EXCHANGE:
            data["moe_latency"].append(dict(**meta,stage=op["collective"],calls=op["calls"],
                calls_per_step=per(op["calls"]),ms_per_step=per(op["elapsed_ms"]),
                **{k:op[k] for k in ("p50_us","p95_us","mean_us","max_us")}))
    comm=[x for x in ops if x["collective"] in EXCHANGE]
    def summed(field):
        values=[r[field] for r in comm]
        return sum(values) if values and None not in values else None
    row=dict(**meta)
    for st in MOE_STAGES:
        row[key(st)+"_ms"]=per(sum(stage_values[st])/1000) if stage_values[st] else None
    row.update(alltoall_ms=per(summed("elapsed_ms")),alltoall_wait_ms=per(summed("wait_ms")),
               alltoall_calls=per(summed("calls")),alltoall_transit_ms=per(summed("transit_ms")))
    data["moe_ranks"].append(row)


def training_points(file,d):
    records={}
    with file.open(errors="replace") as stream:
        for line in stream:
            m=re.search(r"\biteration\s+(\d+)\s*/",line,re.I)
            lm=re.search(r"\blm loss\s*:\s*([-+.\deE]+)",line,re.I)
            if not m or not lm or "validation" in line.lower():
                continue
            step=int(m[1])
            loss=optional_num(lm[1])
            if loss is None:
                continue
            def get(pattern):
                found=re.search(pattern+r"\s*:\s*([-+.\deE]+)",line,re.I)
                return optional_num(found[1]) if found else None
            samples=get(r"consumed samples")
            tokens=get(r"consumed tokens")
            if tokens is None and samples is not None:
                tokens=samples*d["seq"]
            if step in records:
                raise ValueError("Repeated iteration in training.log. Use one logging stream per experiment.")
            records[step]=dict(run=d["run"],step=step,consumed_tokens=tokens,lm_loss=loss,
                aux_loss=get(r"(?:load[_ -]balancing|moe[_ -]aux)[_ -]loss"),step_ms=get(r"elapsed time per iteration \(ms\)"))
    return [records[s] for s in sorted(records)]


def load_experts(d,experts,topk,warnings):
    """Read explicit complete global counts or aggregate validated local router histograms."""
    root=d["path"]
    file=root/"expert_load.csv"
    buckets=defaultdict(dict)
    def issue(msg):
        warnings[d["run"],msg].add("router")
    if file.is_file():
        for r in read_rows(file):
            step,layer,expert,count=map(int,(r["step"],r["layer"],r["expert"],r["tokens"]))
            group=buckets[step,layer]
            if min(step,layer,expert,count)<0 or expert in group or expert>=experts:
                raise ValueError("out-of-range, negative or duplicate expert entry")
            group[expert]=count
        for (step,layer),by_id in sorted(buckets.items()):
            if len(by_id)!=experts:
                issue("Incomplete expert vector skipped. Include explicit zeros for idle experts.")
                continue
            yield step,layer,[by_id[i] for i in range(experts)]
        return
    paths=list((root/"router_counts").glob("rank_*.jsonl"))
    if not paths:
        issue("No expert counts. Provide expert_load.csv or router_counts for measured routing figures.")
        return
    if len(paths)!=d["npus"]:
        issue("Router files do not cover all ranks. Expert counts withheld.")
        return
    seen=set()
    coverage=defaultdict(int)
    totals={}
    for f in paths:
        rank=int(f.stem.split("_")[-1])
        if rank in seen or rank not in range(d["npus"]):
            raise ValueError("duplicate or unexpected global rank in router files")
        seen.add(rank)
        local=set()
        with f.open() as stream:
            for line in stream:
                entry=json.loads(line)
                if (entry["rank"],entry["world"],entry["experts"],entry["topk"],entry["seq"],entry["gbs"])!=(
                        rank,d["npus"],experts,topk,d["seq"],d["gbs"]):
                    raise ValueError("router metadata does not match run settings")
                if d["tp"] is not None and (entry["tp"],entry["mbs"])!=(d["tp"],d["mbs"]):
                    raise ValueError("router TP or MBS does not match run")
                for layer,v in entry["layers"].items():
                    k=(int(entry["step"]),int(layer))
                    if k in local or len(v)!=experts or not all(type(x) is int and x>=0 for x in v):
                        raise ValueError("invalid or repeated rank histogram")
                    local.add(k)
                    coverage[k]+=1
                    old=totals.setdefault(k,[0]*experts)
                    for i,x in enumerate(v):
                        old[i]+=x
    for k,v in sorted(totals.items()):
        if coverage[k]!=d["npus"] or sum(v)!=d["tokens"]*topk:
            issue("Incomplete or duplicated assignments skipped. Expected GBS × sequence length × top-k per layer.")
            continue
        yield k[0],k[1],v


def expert_metrics(d,data,warnings,experts,topk):
    rid=d["run"]
    try:
        vectors=list(load_experts(d,experts,topk,warnings))
    except (OSError,KeyError,ValueError,TypeError,csv.Error) as e:
        warnings[rid,f"Router counts rejected ({e})"].add("router")
        vectors=[]
    for step,layer,counts in vectors:
        total=sum(counts)
        if not total:
            warnings[rid,"Zero-assignment layer excluded"].add("router")
            continue
        mean=total/experts
        entropy=-sum(x/total*math.log(x/total) for x in counts if x)/math.log(experts)
        data["expert_balance"].append(dict(run=rid,step=step,layer=layer,experts=experts,assignments=total,
            mean=mean,peak=max(counts),peak_expert=counts.index(max(counts)),peak_to_mean=max(counts)/mean,
            cv=statistics.pstdev(counts)/mean,entropy_normalized=entropy,idle=counts.count(0)))
        for idx,count in enumerate(counts):
            data["expert_assignments"].append(dict(run=rid,step=step,layer=layer,expert=idx,
                tokens=count,relative_load=count/mean))
    if vectors and any(sum(v)!=d["tokens"]*topk for _,_,v in vectors):
        warnings[rid,"Assignment totals differ from GBS × sequence length × top-k. Check drops, padding and the counting scope."].add("router")
    log=d["path"]/"training.log"
    if log.exists():
        try:
            points=training_points(log,d)
            data["training_history"].extend(points)
            if not points:
                warnings[rid,"No recognized iteration and LM loss records in training.log"].add("log")
        except (ValueError,OSError) as e:
            warnings[rid,str(e)].add("log")


def summarize_moe(d,data,warnings,experts,topk):
    rid=d["run"]
    ranks=[r for r in data["moe_ranks"] if r["run"]==rid]
    for col in ranks[0]:
        if col in ("run","rank"):
            continue
        values={r["rank"]:r[col] for r in ranks if r[col] is not None}
        if values:
            v=list(values.values())
            data["moe_summary"].append(dict(run=rid,metric=col,workers=len(v),mean=statistics.mean(v),
                median=statistics.median(v),maximum=max(v),highest_rank=max(values,key=values.get),
                max_over_mean=max(v)/statistics.mean(v) if sum(v)>0 else None))
    for st in ("groupedgemm_ms","alltoall_ms"):
        if not any(r[st] is not None for r in ranks):
            warnings[rid,f"No usable {st} records. Check fused kernels and exported names."].add("all")
    expert_metrics(d,data,warnings,experts,topk)


def kernel_capture(file, notes, samples=None, stage_steps=None):
    totals = defaultdict(lambda:[0,0.])
    shapes = defaultdict(list)
    counters = defaultdict(lambda:[0.,0.])
    omitted = 0
    grouped_shapes=set()
    for r in read_rows(file):
        name = (r.get("type") or r.get("optype") or r.get("name") or "").strip()
        ms = time_ms(r,"Duration")
        if ms is None:
            ms = time_ms(r,"Task Duration")
        if not name or ms is None or ms<0:
            omitted += 1
            continue
        totals[name][0] += 1
        totals[name][1] += ms
        stage=None
        if samples is not None:
            stage=moe_stage(name,r.get("name",""))
            if stage:
                samples[stage,name].append(ms*1000)
                sid=(r.get("stepid") or r.get("step") or "").strip()
                if key(sid) not in ("","na","none","null") and sid!="-1":
                    row=stage_steps[sid,stage]
                    row[0]+=1
                    row[1]+=ms
        if stage!="Grouped GEMM" and not re.search(r"matmul|gemm|^b?mm$|^addmm$", name, re.I):
            continue
        ident = (name,r.get("inputshapes") or r.get("inputshape",""),
                 r.get("outputshapes") or r.get("outputshape",""),
                 r.get("inputdatatypes") or r.get("inputdatatypestring") or r.get("inputdtype",""),
                 r.get("acceleratorcore",""))
        if stage=="Grouped GEMM":
            grouped_shapes.add(ident)
        shapes[ident].append(ms*1000)
        for col,v in r.items():
            if col.endswith("ratio") and ("aic" in col or "mac" in col or "cube" in col):
                value = optional_num(v)
                if value is not None and value>=0 and ms:
                    counters[col][0] += value*ms
                    counters[col][1] += ms
    if not totals:
        raise ValueError("no timed kernels")
    if omitted:
        notes.append(f"{omitted} rows without kernel type or duration")
    details = []
    for (op,ins,outs,dtype,core),values in shapes.items():
        dims = None if (op,ins,outs,dtype,core) in grouped_shapes else gemm_dims(op,ins,outs)
        batch,m,n,k = dims or (None,)*4
        us = sum(values)
        flops = 2*math.prod(dims)*len(values) if dims and us else None
        details.append(dict(operation=op,inputs=ins,outputs=outs,dtype=dtype,core=core,
                            batch=batch,M=m,N=n,K=k,calls=len(values),total_ms=us/1000,
                            mean_us=us/len(values),p50_us=statistics.median(values),p95_us=percentile95(values),
                            estimated_flops=flops,estimated_tflops=flops/(us*1e6) if flops else None))
    return totals, details, counters


def allocations(file):
    groups = defaultdict(lambda:[0,0.,0.,0.,0])
    for r in read_rows(file):
        size = optional_num(r.get("sizekb"))
        if not size or size<0 or "cpu" in r.get("devicetype","").lower():
            continue
        g = groups[r.get("name") or "Unattributed"]
        g[0] += 1
        g[1] += size
        g[2] = max(g[2],size)
        duration = optional_num(r.get("durationus"))
        if duration is not None and duration>=0:
            g[3] += duration
            g[4] += 1
    return groups


def communication_stats(file, notes):
    """Collect per-operation and per-transport counters without counting Total Op Info twice."""
    with file.open(encoding="utf-8-sig") as stream:
        tree = json.load(stream)
    groups = defaultdict(list)
    bands = defaultdict(list)
    links = defaultdict(lambda:[0.,0.])
    def walk(obj,step):
        if not isinstance(obj,dict):
            return
        for name,child in obj.items():
            if not isinstance(child,dict) or key(name).startswith("total"):
                continue
            if "Communication Time Info" not in child:
                walk(child,name if name.lower().startswith("step") else step)
                continue
            op = collective_name(name)
            t = child["Communication Time Info"]
            vals = tuple(optional_num(t.get(k+" Time(ms)")) for k in
                         ("Elapse","Transit","Wait","Synchronization","Idle"))
            if vals[0] is None:
                vals = (optional_num(t.get("Elapsed Time(ms)")),)+vals[1:]
            if vals[0] is None or vals[0]<0:
                continue
            groups[step,op].append(vals)
            info = child.get("Communication Bandwidth Info",{})
            sdma = optional_num(info.get("SDMA",{}).get("Transit Size(MB)"))
            bands[op,name.partition("@")[2],sdma].append(vals)
            for transport, counters in info.items():
                size = optional_num(counters.get("Transit Size(MB)"))
                ms = optional_num(counters.get("Transit Time(ms)"))
                if size is not None and ms is not None and min(size,ms)>=0:
                    g = links[step,transport]
                    g[0] += size
                    g[1] += ms
    walk(tree,"capture")
    by_step,totals,network = [],[],[]
    all_ops = defaultdict(list)
    def metrics(values):
        times = [v[0] for v in values]
        def total(i):
            a = [v[i] for v in values]
            return sum(a) if None not in a else None
        return dict(calls=len(times),elapsed_ms=sum(times),mean_us=statistics.mean(times)*1000,
                    p50_us=statistics.median(times)*1000,p95_us=percentile95(times)*1000,max_us=max(times)*1000,
                    transit_ms=total(1),wait_ms=total(2),sync_ms=total(3),idle_ms=total(4))
    for (step,op),values in groups.items():
        by_step.append(dict(step=step,collective=op,**metrics(values)))
        all_ops[op].extend(values)
    for op,values in all_ops.items():
        totals.append(dict(collective=op,**metrics(values)))
    for (step,transport),(size,ms) in links.items():
        network.append(dict(step=step,transport=transport,size_mb=size,transit_ms=ms,
                            gb_s=size/ms if ms else None))
    if not totals:
        notes.append("no timed HCCL calls")
    cohorts = [dict(collective=op,group=grp,sdma_mb_per_call=amount,**metrics(values))
               for (op,grp,amount),values in bands.items()]
    return (by_step,sorted(totals,key=lambda r:-r["elapsed_ms"]),network,
            sorted(cohorts,key=lambda r:-r["elapsed_ms"]))


def module_stats(file):
    peaks = {}
    for row in read_rows(file):
        v = optional_num(row.get("totalreservedmb"))
        if v is not None and v>=0:
            name = row.get("component","unspecified")
            peaks[name] = max(peaks.get(name,0),v)
    return [dict(module=k,peak_reserved_mb=v) for k,v in peaks.items()]


def api_stats(file):
    group = defaultdict(lambda:[0,0.])
    for row in read_rows(file):
        op = row.get("apiname") or row.get("title") or row.get("name")
        n = optional_num(row.get("count") or row.get("calls"))
        ms = next((v for v in (time_ms(row,k) for k in ("Time","Total Time","Duration")) if v is not None),None)
        if op and n and n>0 and ms is not None and ms>=0:
            g = group[op]
            g[0] += int(n)
            g[1] += ms
    return [dict(operation=k,calls=n,sum_ms=ms,mean_us=1000*ms/n) for k,(n,ms) in group.items() if n]


def matrix_stats(file):
    # Link identifiers are group-local. Keep the reporting rank and group,
    # since two workers can describe the very same directed edge.
    groups = defaultdict(lambda:[0.,0.])
    def visit(obj,group):
        if not isinstance(obj,dict):
            return
        for k,v in obj.items():
            if key(k).startswith("total") or not isinstance(v,dict):
                continue
            if re.fullmatch(r"\d+[-~]\d+",k):
                size = optional_num(v.get("Transit Size(MB)"))
                ms = optional_num(v.get("Transit Time(ms)"))
                if size and size>0 and ms is not None and ms>=0:
                    dest = groups[group,k,v.get("Transport Type","unknown")]
                    dest[0] += size
                    dest[1] += ms
            else:
                visit(v,k.partition("@")[2] if "@" in k else group)
    with file.open(encoding="utf-8-sig") as stream:
        visit(json.load(stream),"unspecified")
    return [dict(group=g,link=edge,transport=typ,size_mb=size,transit_ms=ms,
                 gb_s=size/ms if ms else None) for (g,edge,typ),(size,ms) in groups.items()]


def communication_report(file,out):
    notes = []
    steps_data,ops,links,cohorts = communication_stats(file,notes)
    if not ops:
        raise ValueError("No individual HCCL calls with elapsed times were found.")
    ids = list(dict.fromkeys(r["step"] for r in steps_data))
    rows = []
    for sid in ids:
        sample = [r for r in steps_data if r["step"]==sid]
        def total(k):
            vals = [r[k] for r in sample]
            return sum(vals) if None not in vals else None
        rows.append(dict(step=sid,calls=total("calls"),elapsed_s=total("elapsed_ms")/1000,
                         wait_ms=total("wait_ms"),sync_ms=total("sync_ms"),transit_ms=total("transit_ms"),
                         idle_ms=total("idle_ms")))
    total_s = sum(r["elapsed_s"] for r in rows)
    calls = sum(r["calls"] for r in rows)
    net = []
    for transport in sorted({r["transport"] for r in links}):
        same = [r for r in links if r["transport"]==transport]
        size = sum(r["size_mb"] for r in same)
        ms = sum(r["transit_ms"] for r in same)
        net.append(dict(transport=transport,steps=len(same),mean_mb_per_step=size/len(same),
                        total_transit_ms=ms,weighted_gb_s=size/ms if ms else None))
    op = ops[0]
    frac = op["elapsed_ms"] / (total_s*10) if total_s else 0
    pretty = dict(allreduce="AllReduce",allgather="AllGather",reducescatter="ReduceScatter",broadcast="Broadcast")
    name = pretty.get(op["collective"],op["collective"])
    page = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>SciOWL · HCCL analysis</title><style>'+STYLE+'</style></head><body><main>',
            '<header><div class="kicker">SCIOWL &nbsp; / &nbsp; ASCEND &nbsp; / &nbsp; ONE WORKER</div>',
            '<h1>Collective communication</h1><p>Source file &nbsp; '+esc(file.name)+' &nbsp; · &nbsp; '+esc(", ".join(ids))+
            ' &nbsp; · &nbsp; Run and global rank unverified</p></header>','<div class="metrics">']
    for title,val in [("Profiler step IDs",str(len(ids))),("Collective calls",f"{calls:,}"),
                      (name+" calls",f'{op["calls"]:,}'),("Summed call time",f"{total_s:.2f} s")]:
        page.append(f"<div><small>{esc(title)}</small><strong>{val}</strong></div>")
    page.append("</div>")
    out.mkdir(parents=True,exist_ok=True)
    def add(title,info,charts,message,tables,figure_id=None):
        page.append(f'<section><h2>{esc(title)}</h2><p>{esc(info)}</p><div class="charts">')
        for i,s in enumerate(charts):
            if s:
                page.append(f'<figure>{s}<a class="share" href="{encoded("image/svg+xml",s)}" download="{figure_id or tables[0][0]}_{i}.svg">Save SVG ↓</a></figure>')
        page.append('</div><p class="insight">'+esc(message)+'</p>')
        for fn,records in tables:
            if not records:
                continue
            with (out/(fn+".csv")).open("w",newline="",encoding="utf-8") as stream:
                w=csv.DictWriter(stream,fieldnames=list(records[0]))
                w.writeheader()
                w.writerows(records)
            page.append(table_html(fn,records))
        page.append('</section>')
    nav_charts = hccl_panels(steps_data,["Worker"])
    used = sorted({x["transport"] for x in links if x["gb_s"]})
    if used:
        nav_charts.append(heat_figure("Transfer rates by step",ids[:16],used,"Profiler step","Transport",
            {(x["step"],x["transport"]):x["gb_s"] for x in links if x["step"] in ids[:16] and x["transport"] in used},"GB/s"))
    add("Latency and communication time",
        "The bars use the left axis. The line uses the right axis and gives summed call time. Up to 16 recorded step IDs are shown.",
        nav_charts,
        "P95 is the latency threshold at or below which 95% of calls finished. "
        "The latency heatmap has one worker. Transport rows show separate counters that can overlap.",[],figure_id="latency_by_step")
    shown = ops[:6]
    labels = [pretty.get(t["collective"],t["collective"]) for t in shown]
    add("Collective mix","Each timed call is counted once. Totals supplied by the profiler are excluded from aggregation.",
        [chart("Calls across the capture",labels,[r["calls"] for r in shown],PALETTE,",d"),
         chart("Mean call latency (µs)",labels,[r["mean_us"] for r in shown],PALETTE,",.2f")],
        f"{name} accounts for {frac:.3f}% of summed collective elapsed time. "
        "Multiple calls can overlap. These totals cannot establish the communication share of wall time.",
        [("collectives",ops)])
    series = [r for r in steps_data if r["collective"]==op["collective"]][:8]
    add("Step variability","The charts show the first eight recorded IDs at most. The tables cover the full file.",
        [chart("Summed elapsed time (s)",ids[:8],[r["elapsed_s"] for r in rows[:8]],[BLUE],",.2f"),
         chart(name+" latency (ms)",[r["step"] for r in series],
               [[r[k]/1000 for r in series] for k in ("p50_us","p95_us")],[BLUE,ORANGE],",.2f",legend=("Median","P95"))],
        f'{name} across all calls had a median of {op["p50_us"]/1000:.3f} ms and a P95 of {op["p95_us"]/1000:.3f} ms. '
        "Wait and synchronization can describe the same intervals. Do not add them.",
        [("step_totals",rows),("step_collectives",steps_data)])
    focus = [r for r in cohorts if r["collective"]==op["collective"]]
    largest = focus[0]
    share = 100*largest["elapsed_ms"]/op["elapsed_ms"] if op["elapsed_ms"] else 0
    if len(focus)>1:
        shown = focus[:6]
        cohort_labels = ["Set "+str(i+1) for i in range(len(shown))]
        for row in cohorts:
            row["label"] = "Set "+str(shown.index(row)+1) if row in shown else ""
        add(name+" by group and transfer size",
            "Each bar represents one communication group and one SDMA transit size. The table maps labels to exact IDs. "
            "Transit size is a transport counter, separate from tensor payload size.",
            [chart("Calls by transfer set",cohort_labels,[r["calls"] for r in shown],PALETTE,",d"),
             chart("Latency (ms)",cohort_labels,[[r[k]/1000 for r in shown] for k in ("p50_us","p95_us")],
                   [BLUE,ORANGE],",.2f",legend=("Median","P95"))],
            f"Set 1 contributed {share:.2f}% of summed {name} time. Within this set the median was "
            f'{largest["p50_us"]/1000:.3f} ms and P95 was {largest["p95_us"]/1000:.3f} ms.',
            [("call_groups",[dict(label=x["label"],**{k:v for k,v in x.items() if k!="label"}) for x in cohorts])])
    if net:
        names = [x["transport"] for x in net]
        msg = "Transport categories can overlap. Do not add counters from different categories."
        if all(r["transit_ms"]==0 for r in rows) and any(t["total_transit_ms"]>0 for t in net):
            msg += " The call timing records report zero transit time, while transport counters report transfers. Use the latter for link rates."
        add("Transport counters","Rate equals total transferred MB divided by total transit ms within each category. N/A means no denominator.",
            [chart("Mean transfer volume (GB / step)",names,[r["mean_mb_per_step"]/1000 for r in net],PALETTE,",.2f"),
             chart("Aggregate rate (GB/s)",names,[r["weighted_gb_s"] for r in net],PALETTE,",.2f")],msg,
            [("transports",net),("step_transports",links)])
    page.append('<aside>This file contains no step wall times, kernel durations or allocation records. '
                'Use the full worker exports for scaling, overlap, GEMM and memory comparisons.</aside></main></body></html>')
    (out/"report.html").write_text("\n".join(page),encoding="utf-8")
    print("Report:", (out/"report.html").resolve())


def worker_summary(folder, run, rank, data, warnings):
    rid = run["run"]
    notes = []
    meta = dict(run=rid,rank=rank)
    def load(name, fn):
        f = folder / name
        if not f.is_file():
            notes.append("missing " + name)
            return None
        try:
            return fn(f)
        except (OSError, csv.Error, ValueError, OverflowError) as exc:
            notes.append(f"{name} failed ({exc})")
            return None
    timings = load("step_trace_time.csv",lambda f:steps(f,notes)) or []
    ids = [x["step"].strip() for x in timings]
    if len(set(ids))!=len(ids) or any(key(x) in ("","na","none","capture","all") for x in ids):
        notes.append("duplicate or absent step IDs, timing excluded")
        timings, ids = [], []
    for t,sid in zip(timings,ids):
        t["step"] = sid
        data["rank_steps"].append(dict(**meta,**t))
    count = len(ids)
    def per(value):
        return value/count if count and value is not None else None
    def ratio(a,b):
        return pct(sum(t[a] for t in timings),sum(t[b] for t in timings))
    rec = dict(**meta,steps=count,step_ids=" ".join(ids),
               median_ms=statistics.median(t["accounted_ms"] for t in timings) if count else None,
               comm_only_pct=ratio("comm_only_ms","accounted_ms"),
               overlap_pct=ratio("overlapped_ms","comm_ms"))
    moe=run["model"]=="moe"
    samples=defaultdict(list) if moe else None
    stage_steps=defaultdict(lambda:[0,0.])
    cap = load("kernel_details.csv",lambda f:kernel_capture(f,notes,samples,stage_steps))
    totals, shapes, counters = cap or ({},[],{})
    if cap and not shapes:
        notes.append("no matching GEMM types")
    if shapes and not any(x["estimated_flops"] for x in shapes):
        notes.append("no unambiguous GEMM shape pairs for TFLOP/s")
    total_ms = sum(t[1] for t in totals.values())
    for op,(calls,ms) in totals.items():
        data["kernel_types"].append(dict(**meta,operation=op,calls=calls,sum_ms=ms,
            share_pct=pct(ms,total_ms),ms_per_step=per(ms),mean_us=1000*ms/calls))
    for row in shapes:
        data["gemm_shapes"].append(dict(**meta,**row))
    for col,(v,ms) in counters.items():
        data["gemm_counters"].append(dict(**meta,counter=col,weighted_mean=v/ms,sampled_ms=ms))
    calls = sum(x["calls"] for x in shapes)
    ms = sum(x["total_ms"] for x in shapes)
    covered = sum(x["total_ms"] for x in shapes if x["estimated_flops"])
    flops = sum(x["estimated_flops"] or 0 for x in shapes)
    rec.update(gemm_ms_per_step=per(ms) if calls else None,gemm_calls_per_step=per(calls) if calls else None,
               gemm_mean_us=1000*ms/calls if calls else None,gemm_share_pct=pct(ms,total_ms) if calls else None,
               gemm_coverage_pct=pct(covered,ms),estimated_tflops=flops/(covered*1e9) if covered else None)
    for family,pattern in [("attention","flashattention|fusedinferattention"),("normalization","rmsnorm|layernorm"),
                           ("swiglu","swiglu"),("copy","memcpy|transdata|transpose")]:
        vals = [v[1] for op,v in totals.items() if re.search(pattern,op,re.I)]
        rec[family+"_ms_per_step"] = per(sum(vals)) if vals else None
    peaks = MemoryPeaks()
    profiler_memory(folder,peaks,notes)
    if not peaks.groups:
        notes.append("no usable memory counters")
    for row in peaks.groups.values():
        component = row["scope"].split(" · ")[0].strip()
        data["memory_peaks"].append(dict(**meta,component=component,**row))
    alloc = load("operator_memory.csv",allocations) or {}
    for op,(n,kb,largest,duration,num) in alloc.items():
        data["allocators"].append(dict(**meta,operation=op,events=n,requested_kb=kb,
            largest_kb=largest,mean_lifetime_us=duration/num if num else None,completed=num))
    rec["allocation_events_per_step"] = per(sum(t[0] for t in alloc.values())) if alloc else None
    rec["largest_request_mb"] = max((g[2]/1024 for g in alloc.values()),default=None)
    host = load("operator_details.csv",lambda f:durations(f,"host",notes)) or []
    for h in host:
        data["host_ops"].append(dict(**meta,**h,ms_per_step=per(h["sum_ms"])))
    rec["host_self_ms_per_step"] = per(sum(x["sum_ms"] for x in host)) if host else None
    comm = load("communication.json", lambda f:communication_stats(f,notes))
    if comm:
        per_step,ops,links,cohorts = comm
        def step_key(value):
            return re.sub(r"^step[ #_-]*","",value.strip(),flags=re.I)
        reported = {step_key(t["step"]) for t in per_step}
        if reported and reported!={step_key(t) for t in ids}:
            notes.append("HCCL step IDs differ from timing IDs, inspect hccl_steps.csv for coverage")
        for row in cohorts:
            data["call_groups"].append(dict(**meta,**row))
        for row in per_step:
            data["hccl_steps"].append(dict(**meta,**row))
        for row in links:
            data["transports"].append(dict(**meta,**row))
        for row in ops:
            data["collectives"].append(dict(**meta,**row,calls_per_step=per(row["calls"]),
                elapsed_ms_per_step=per(row["elapsed_ms"]),wait_ms_per_step=per(row["wait_ms"]),
                transit_ms_per_step=per(row["transit_ms"]),sync_ms_per_step=per(row["sync_ms"])))
    for name,fn,tab in [("api_statistic.csv",api_stats,"api"),("npu_module_mem.csv",module_stats,"module_memory"),
                        ("communication_matrix.json",matrix_stats,"links")]:
        if (folder/name).is_file():
            details = load(name,fn) or []
            if not details:
                notes.append("no recognized records in "+name)
            for row in details:
                if tab=="api":
                    row["ms_per_step"] = per(row["sum_ms"])
                data[tab].append(dict(**meta,**row))
    for op in ["allreduce","allgather","reducescatter"]:
        rec[op+"_ms_per_step"] = next((h["elapsed_ms_per_step"] for h in reversed(data["collectives"])
            if h["run"]==rid and h["rank"]==rank and h["collective"]==op),None)
    if moe:
        if not cap:
            samples.clear()
            stage_steps.clear()
        moe_worker(samples,comm[1] if comm else [],meta,count,data)
        for (sid,stage),(n,ms) in stage_steps.items():
            data["moe_kernel_steps"].append(dict(**meta,step=sid,stage=stage,calls=n,total_ms=ms))
    data["ranks"].append(rec)
    for note in set(notes):
        warnings[rid,note].add(str(rank))
    return {x["step"]:x for x in timings}


def run_summary(d, data, warnings):
    rid = d["run"]
    workers = {}
    invalid = False
    for folder in sorted(d["path"].rglob("ASCEND_PROFILER_OUTPUT")):
        if not folder.is_dir():
            continue
        try:
            rank = rank_of(folder)
        except ValueError as e:
            warnings[rid,str(e)].add(folder.parent.name)
            invalid = True
            continue
        if rank is None:
            rank = "u"+str(len(workers))
            warnings[rid,"unknown rank, preserve profiler_info_<rank>.json or rank DB filenames"].add(str(rank))
            invalid = True
        if rank in workers or isinstance(rank,int) and rank>=d["npus"]:
            warnings[rid,"duplicate or out-of-range rank, additional worker skipped"].add(str(rank))
            invalid = True
            continue
        print(f"{rid}  rank {rank}  {folder.parent.name}",flush=True)
        workers[rank] = worker_summary(folder,d,rank,data,warnings)
    if not workers:
        raise ValueError(f"No worker exports under {d['path'].name}. Expected */ASCEND_PROFILER_OUTPUT.")
    complete = not invalid and set(workers)==set(range(d["npus"]))
    if not complete:
        warnings[rid,"missing or unverified global ranks, scaling estimates withheld"].update(
            list(map(str,set(range(d["npus"]))-set(workers))) or ["?"])
    common = set.intersection(*(set(x) for x in workers.values()))
    if not common or any(set(x)!=common for x in workers.values()):
        warnings[rid,"rank step IDs differ or are missing, only the intersection is used for step timing"].add("all")
    if len(common)<2:
        warnings[rid,"fewer than two aligned steps, inspect the capture"].add("all")
    ordered = sorted(common,key=lambda s:(len(s),s))
    if d["end"] is not None and (len(common)!=d["end"]-d["start"] or ordered and ordered[0]!=str(d["start"])):
        warnings[rid,"recorded IDs differ from folder hints, check profiler indexing and launch arguments"].add("all")
    aligned = []
    for sid in ordered:
        group = [w[sid] for w in workers.values()]
        slow = max(workers,key=lambda r:workers[r][sid]["accounted_ms"])
        span = workers[slow][sid]["accounted_ms"]
        typical = statistics.median(t["accounted_ms"] for t in group)
        data["aligned_steps"].append(dict(run=rid,step=sid,workers=len(group),slowest_rank=slow,
            max_ms=span,median_rank_ms=typical,skew_pct=100*(span/typical-1)))
        aligned.extend(group)
    aligned_rows = [x for x in data["aligned_steps"] if x["run"]==rid]
    spans = [x["max_ms"] for x in aligned_rows]
    med = statistics.median(spans) if spans else None
    rate = d["tokens"]*1000/med if complete and med else None
    def ratio(a,b):
        return pct(sum(t[a] for t in aligned),sum(t[b] for t in aligned))
    rec = {k:v for k,v in d.items() if k!="path"}
    rec.update(workers=len(workers),complete=complete,common_steps=len(ordered),step_ids=" ".join(ordered),
               median_max_ms=med,p95_max_ms=percentile95(spans),tokens_s=rate,
               tokens_s_npu=rate/d["npus"] if rate else None,
               skew_pct=avg([t["skew_pct"] for t in aligned_rows]),
               overlap_pct=ratio("overlapped_ms","comm_ms"),exposed_pct=ratio("comm_only_ms","accounted_ms"),
               free_pct=ratio("free_ms","accounted_ms"))
    for name in ("comm_only_ms","compute_ms","comm_ms","overlapped_ms","free_ms"):
        rec[name] = avg([t[name] for t in aligned])
    ranks = [r for r in data["ranks"] if r["run"]==rid]
    for field in list(ranks[0])[list(ranks[0]).index("gemm_ms_per_step"):]:
        vals = [r[field] for r in ranks if r[field] is not None]
        rec[field] = statistics.median(vals) if vals else None
        rec[field+"_ranks"] = len(vals)
    rec["directory"] = d["path"].name
    data["summary"].append(rec)


def aggregate_comparison(data):
    from itertools import combinations
    runs = data["summary"]
    for a,b in combinations(runs,2):
        if any(a[k]!=b[k] for k in ("model","pp","cp","seq")):
            continue
        kind = None
        if a["nodes"]==b["nodes"] and a["gbs"]==b["gbs"] and a["tp"]!=b["tp"]:
            kind = "TP + MBS" if a["mbs"]!=b["mbs"] else "TP layout"
        elif a["tp"]==b["tp"] and a["mbs"]==b["mbs"]:
            if a["nodes"]==b["nodes"] and a["gbs"]!=b["gbs"]:
                kind = "Batch size"
            elif a["nodes"]!=b["nodes"]:
                if a["gbs"]==b["gbs"]:
                    kind = "Strong scaling"
                elif a["gbs"]*b["npus"]==b["gbs"]*a["npus"]:
                    kind = "Weak scaling"
        if not kind:
            continue
        speedup = b["tokens_s"]/a["tokens_s"] if a["tokens_s"] and b["tokens_s"] else None
        efficiency = 100*speedup*a["npus"]/b["npus"] if speedup and "scaling" in kind else None
        def diff(k):
            return b[k]-a[k] if None not in (b[k],a[k]) else None
        data["contrasts"].append(dict(comparison=kind,pair=a["run"]+" → "+b["run"],
            tokens_s_ratio=speedup,efficiency_pct=efficiency,
            step_change_pct=100*diff("median_max_ms")/a["median_max_ms"] if speedup else None,
            exposed_delta_pp=diff("exposed_pct") if speedup else None,
            overlap_delta_pp=diff("overlap_pct") if speedup else None,
            gemm_ms_delta=diff("gemm_ms_per_step") if speedup and all(
                x["gemm_ms_per_step_ranks"]==x["npus"] for x in (a,b)) else None))
    mem = defaultdict(list)
    for row in data["memory_peaks"]:
        mem[row["run"],row["component"]].append(row)
    for (rid,component),rows in sorted(mem.items()):
        summary = dict(run=rid,component=component,workers=len(set(r["rank"] for r in rows)))
        for k in ("allocated","reserved","active"):
            good = [r for r in rows if r[k] is not None]
            peak = max(good,key=lambda r:r[k]) if good else {}
            summary[k+"_mb"] = peak.get(k)
            summary[k+"_rank"] = peak.get("rank")
            summary[k+"_workers"] = len(set(r["rank"] for r in good))
            summary["median_"+k+"_mb"] = statistics.median(r[k] for r in good) if good else None
        data["memory_summary"].append(summary)
    for rid in [run["run"] for run in runs]:
        for tab,keyname in [("transports","transport"),("module_memory","module")]:
            by_name = defaultdict(list)
            for r in data[tab]:
                if r["run"]==rid:
                    by_name[r[keyname]].append(r)
            for key_value,rows in sorted(by_name.items()):
                rec = dict(run=rid,workers=len(set(t["rank"] for t in rows)))
                if tab=="transports":
                    ms = sum(t["transit_ms"] for t in rows)
                    size = sum(t["size_mb"] for t in rows)
                    rec.update(transport=key_value,mean_mb_per_rank_step=size/len(rows),
                               weighted_gb_s=size/ms if ms else None)
                else:
                    high = max(rows,key=lambda r:r["peak_reserved_mb"])
                    rec.update(module=key_value,peak_reserved_mb=high["peak_reserved_mb"],rank=high["rank"])
                data[tab+"_summary"].append(rec)
    data["call_groups"].sort(key=lambda x:(x["run"],-x["elapsed_ms"]))
    data["links"].sort(key=lambda x:(x["run"],-x["size_mb"]))
    for tab,col,by in [("api","operation","sum_ms"),("allocators","operation","requested_kb"),("kernel_types","operation","sum_ms"),
                       ("host_ops","operation","sum_ms"),("collectives","collective","elapsed_ms_per_step"),
                       ("gemm_shapes","operation","total_ms")]:
        per_run = defaultdict(list)
        for row in data[tab]:
            ident = (row["run"],row[col])
            if tab=="gemm_shapes":
                ident += tuple(row[k] for k in ("inputs","outputs","dtype","core"))
            per_run[ident].append(row)
        temp = []
        for ident,rows in per_run.items():
            r = dict(run=ident[0],operation=ident[1],workers=len(rows))
            valid = [t[by] for t in rows if t[by] is not None]
            if tab=="allocators":
                r.update(events=sum(t["events"] for t in rows),sum_requested_kb=sum(valid),
                         largest_kb=max(t["largest_kb"] for t in rows))
            elif tab=="collectives":
                for k in ("calls_per_step","elapsed_ms_per_step","wait_ms_per_step","transit_ms_per_step","mean_us"):
                    r[k]=avg([t[k] for t in rows])
            else:
                calls = sum(t["calls"] for t in rows)
                r.update(calls=calls,mean_us=1000*sum(valid)/calls)
                if tab=="gemm_shapes":
                    r.update(total_ms=sum(valid),median_rank_p95_us=statistics.median(t["p95_us"] for t in rows),
                             estimated_tflops=sum(t["estimated_flops"] for t in rows)/(sum(valid)*1e9)
                             if all(t["estimated_flops"] for t in rows) else None)
                    r.update({k:rows[0][k] for k in ("batch","M","N","K","inputs","outputs","dtype","core")})
                else:
                    r.update(ms_per_step=avg([t["ms_per_step"] for t in rows]))
            temp.append((ident[0],-sum(valid),r))
        data[tab+"_summary"] = [r for _,_,r in sorted(temp,key=lambda a:a[:2])]


# Self-contained vector figures for the all-rank report.
INK, MUTED = "#17283d", "#455a70"
PAPER = ["#3675ae", "#efa147", "#20928a", "#9b8bc7", "#d7666a", "#91a1b3"]


def fig_text(x,y,s,size=14,anchor="middle",color=INK,bold=False):
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{esc(str(s))}</text>')


def fig_frame(title,w,h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="{esc(title)}" font-family="Arial, sans-serif"><title>{esc(title)}</title>',
            '<rect width="100%" height="100%" fill="#fff"/>',
            fig_text(12,25,title,19,"start",bold=True)]


def fig_num(x):
    if x is None:
        return "—"
    if x==0:
        return "0"
    if abs(x)<1 or abs(x)>=1e6:
        return f"{x:.3g}"
    if abs(x)>=1000:
        return f"{x:,.0f}"
    return f"{x:.{1 if abs(x)>=10 else 2}f}".rstrip("0").rstrip(".")


def axis_top(values):
    high = max((v for v in values if v is not None),default=0)
    if high<=0:
        return 1
    target = high*1.08/5
    unit = 10**math.floor(math.log10(target))
    return 5*next(n*unit for n in (1,1.2,1.5,2,2.5,3,4,5,6,8,10) if n*unit>=target)


def bars_figure(title, labels, xlabel, unit, series, *, stack=False, line=None, colors=PAPER):
    """Series are (name, values) pairs. Line is (name, unit, values) on the right axis."""
    series = [(n,v) for n,v in series if any(x is not None for x in v)]
    if not series or not labels:
        return ""
    if line and all(x is None for x in line[2]):
        line=None
    w,h=680,404
    left,right,bottom=77,601 if line else 663,345
    parts=fig_frame(title,w,h)
    x,y=14,51
    for j,name in enumerate([n for n,_ in series]+([line[0]] if line else [])):
        dx=46+8.0*len(name)
        if x+dx>w-5:
            x,y=14,y+20
        if j==len(series):
            parts.append(f'<path d="M{x} {y-5}h18" stroke="{INK}" stroke-width="2.5"/>'
                         f'<circle cx="{x+9}" cy="{y-5}" r="4.2" fill="{INK}"/>')
        else:
            parts.append(f'<rect x="{x}" y="{y-11}" width="17" height="11" fill="{colors[j%len(colors)]}"/>')
        parts.append(fig_text(x+23,y,name,14,"start",MUTED))
        x+=dx
    top=y+45
    parts.append(fig_text(left,top-13,unit,13,"start",MUTED,True))
    cols=list(zip(*(v for _,v in series)))
    totals=[sum(v) if None not in v else None for v in cols]
    high=axis_top(totals if stack else [x for v in cols for x in v])
    if line:
        rh=100 if line[1]=="%" else axis_top(line[2])
        parts.append(fig_text(right,top-13,line[1],13,"end",INK,True))
    scale=(bottom-top)/high
    for i in range(6):
        yy=bottom-(bottom-top)*i/5
        parts.append(f'<path d="M{left} {yy}H{right}" stroke="#dae3eb" stroke-width="1"/>')
        parts.append(fig_text(left-9,yy+4,fig_num(high*i/5),13,"end",MUTED))
        if line:
            parts.append(fig_text(right+9,yy+4,fig_num(rh*i/5),13,"start",INK))
    slot=(right-left)/len(labels)
    groupw=min(max(106,46*len(series)) if not stack else 106,slot*.74)
    bw=groupw if stack else groupw/len(series)
    last=None
    overlay=[]
    for i,(label,vals) in enumerate(zip(labels,cols)):
        mid=left+(i+.5)*slot
        if i%max(1,math.ceil((6.8*len(str(label))+5)/slot))==0:
            parts.append(fig_text(mid,bottom+20,label,13 if slot>34 else 11))
        base=bottom
        if (stack and None in vals) or all(v is None for v in vals):
            parts.append(fig_text(mid,base-7,"—",14))
        else:
            for j,v in enumerate(vals):
                center=mid if stack else mid-groupw/2+(j+.5)*bw
                if v is None:
                    parts.append(fig_text(center,base-7,"—",12))
                    continue
                bh=max(0,v)*scale
                width=max(.3,bw-min(2,bw*.12))
                tip=f"{xlabel} {label} · {series[j][0]} · {v:,.5g} {unit}"
                parts.append(f'<rect x="{center-width/2:.2f}" y="{base-bh:.2f}" width="{width:.2f}" height="{bh:.2f}" '
                             f'fill="{colors[j%len(colors)]}"><title>{esc(tip)}</title></rect>')
                if stack:
                    base-=bh
                elif not line and bw>len(fig_num(v))*7+3:
                    parts.append(fig_text(center,base-bh-5,fig_num(v),12,bold=True))
            if stack and not line and slot>len(fig_num(totals[i]))*7+3:
                parts.append(fig_text(mid,base-5,fig_num(totals[i]),12,bold=True))
        if line:
            value=line[2][i]
            if value is None:
                last=None
                continue
            yy=bottom-(bottom-top)*value/rh
            if last:
                overlay.append(f'<path d="M{last[0]} {last[1]} L{mid} {yy}" stroke="{INK}" stroke-width="2.7"/>')
            tip=f"{xlabel} {label} · {line[0]} · {value:,.5g} {line[1]}"
            overlay.append(f'<circle cx="{mid}" cy="{yy}" r="4.7" stroke="white" stroke-width="1.5" '
                           f'fill="{INK}"><title>{esc(tip)}</title></circle>')
            last=mid,yy
    parts.append(f'<path d="M{left} {top}V{bottom}H{right}'+(f'V{top}' if line else '')+'" fill="none" stroke="#73869a"/>')
    parts.extend(overlay)
    parts.extend([fig_text((left+right)/2,392,xlabel,14,bold=True),"</svg>"])
    return "".join(parts)


def heat_figure(title, xs, ys, xaxis, yaxis, matrix, unit, limits=None):
    """Rows are displayed top to bottom. Absent measurements stay empty."""
    values=[v for v in matrix.values() if v is not None]
    if not values or not xs or not ys:
        return ""
    lo,hi=limits or (min(values),max(values))
    palette=[(47,38,97),(98,55,143),(166,61,126),(222,87,92),(248,148,81),(255,226,143)]
    def shade(t):
        q=min(1,max(0,t))*(len(palette)-1)
        i=min(len(palette)-2,int(q))
        return "#%02x%02x%02x"%tuple(round(v+(q-i)*(w-v)) for v,w in zip(palette[i],palette[i+1]))
    left,top=90,77
    dx=566/len(xs)
    dy=min(78,max(24,244/len(ys)))
    bottom=top+dy*len(ys)
    items=fig_frame(title,680,round(bottom+64))
    items.append(fig_text(13,55,yaxis,14,"start",MUTED,True))
    items.append(fig_text(350,55,unit,13,"end",MUTED))
    if hi>lo:
        for k in range(100):
            items.append(f'<rect x="{428+1.6*k}" y="44" width="1.8" height="10" fill="{shade(k/99)}"/>')
        items.extend([fig_text(418,55,fig_num(lo),13,"end"),fig_text(598,55,fig_num(hi),13,"start")])
    else:
        items.extend(['<rect x="430" y="44" width="14" height="11" fill="'+shade(.35)+'"/>',
                      fig_text(451,55,fig_num(lo),13,"start")])
    for j,y in enumerate(ys):
        items.append(fig_text(left-10,top+(j+.5)*dy+4,y,13,"end"))
        for i,x in enumerate(xs):
            v=matrix.get((x,y))
            t=(v-lo)/(hi-lo) if hi>lo and v is not None else .35
            cx,cy=left+i*dx,top+j*dy
            color=shade(t) if v is not None else "#f1f4f7"
            tip=f"{xaxis} {x} · {yaxis} {y} · "+(f"{v:,.6g} {unit}" if v is not None else "No measurement")
            items.append(f'<rect x="{cx:.2f}" y="{cy:.2f}" width="{dx-min(.8,dx*.045):.3f}" height="{dy-.8:.2f}" '
                         f'fill="{color}"><title>{esc(tip)}</title></rect>')
            if v is not None and dx>=len(fig_num(v))*7.6+3:
                items.append(fig_text(cx+dx/2,cy+dy/2+4,fig_num(v),13,color="#fff" if t<.54 else "#192538",bold=True))
    stride=max(1,math.ceil((max(len(str(x)) for x in xs)*7+7)/dx))
    for i,x in enumerate(xs):
        if i%stride==0:
            items.append(fig_text(left+(i+.5)*dx,bottom+20,x,13))
    items.extend([fig_text(left+283,bottom+48,xaxis,14,bold=True),"</svg>"])
    return "".join(items)


def hccl_panels(records,rank_order):
    """Use one statistic per reporting rank and step. Never pool P95s as raw calls."""
    if not records:
        return []
    cost=defaultdict(float)
    for r in records:
        cost[r["collective"]]+=r["elapsed_ms"]
    main=max(cost,key=cost.get)
    name={"allreduce":"AllReduce","allgather":"AllGather","reducescatter":"ReduceScatter",
          "alltoall":"AllToAll","alltoallv":"AllToAllV"}.get(main,main[:24])
    groups=defaultdict(list)
    for r in records:
        if r["collective"]==main:
            step=re.sub(r"^step[ #_-]*","",r["step"],flags=re.I)
            groups[step].append(r)
    steps=sorted(groups,key=lambda s:(len(s),s))[:16]
    def median(k):
        return [statistics.median(r[k] for r in groups[s])/1000 for s in steps]
    grid={(s,r.get("rank","Worker")):r["p95_us"]/1000 for s in steps for r in groups[s]}
    charts = [bars_figure(name+" latency and summed call time",steps,"Profiler step","Latency (ms)",
                        [("Median",median("p50_us")),("P95",median("p95_us"))],
                        line=("Summed time","Elapsed (s)",median("elapsed_ms"))),
            heat_figure(name+" P95 latency",steps,rank_order,"Profiler step","Rank",grid,"ms")]
    others=sorted((g for g in cost if g!=main),key=cost.get,reverse=True)[:5]
    if others:
        # A missing entry is unknown. Only draw complete stacks across the selected ranks.
        times=defaultdict(dict)
        for row in records:
            s=re.sub(r"^step[ #_-]*","",row["step"],flags=re.I)
            times[s,row["collective"]][row.get("rank","Worker")]=row["elapsed_ms"]
        series=[]
        for op in others:
            values=[statistics.mean(times[s,op].values()) if len(times[s,op])==len(rank_order) else None for s in steps]
            label={"allgather":"AllGather","reducescatter":"ReduceScatter","broadcast":"Broadcast","allreduce":"AllReduce"}.get(op,op[:17])
            if all(v is not None for v in values):
                series.append((label,values))
        if series:
            charts.append(bars_figure("Other collectives · excluding "+name,steps,"Profiler step",
                                      "Mean rank total (ms)",series,stack=True))
    return charts


def run_figures(data,order,aligned):
    """Generate single-run figures using the same measurements as the CSV summaries."""
    pages=[]
    def page(anchor,title,subtitle,charts):
        charts=[s for s in charts if s]
        if charts:
            pages.append((anchor,title,subtitle,charts))
    steps=[s["step"] for s in aligned][:16]
    records=defaultdict(list)
    for r in data["rank_steps"]:
        records[r["step"]].append(r)
    def times(k):
        return [statistics.mean(t[k] for t in records[s])/1000 for s in steps]
    if steps:
        shared=times("overlapped_ms")
        alone=[a-b for a,b in zip(times("compute_ms"),shared)]
        exposed,free=times("comm_only_ms"),times("free_ms")
        charts=[]
        if min(alone+shared+exposed+free)>=-1e-7:
            charts.append(bars_figure("Step time by activity",steps,"Profiler step","Mean rank time (s)",
                [("Compute only",alone),("Overlap",shared),("Comm. only",exposed),("Free",free)],
                stack=True,colors=[PAPER[0],PAPER[2],PAPER[1],PAPER[5]]))
        rate=[pct(x,y) for x,y in zip(shared,times("comm_ms"))]
        if all(x is None or 0<=x<=100 for x in rate):
            charts.append(bars_figure("How much communication overlaps compute?",steps,"Profiler step","Mean rank time (s)",
                [("Overlapping",shared),("Exposed",exposed)],stack=True,line=("Overlap share","%",rate),
                colors=[PAPER[2],PAPER[1]]))
        run=data["summary"][0]
        if run["complete"]:
            charts.append(bars_figure("Throughput and rank imbalance",steps,"Profiler step","Nominal tokens/s per NPU",
                [("Tokens/s per NPU",[run["tokens"]*1000/(run["npus"]*s["max_ms"]) for s in aligned[:16]])],
                line=("Slowest above median","Skew (%)",[s["skew_pct"] for s in aligned[:16]])))
        charts.append(heat_figure("Exposed communication by rank",steps,order,"Profiler step","Rank",
                      {(s,t["rank"]):t["comm_only_pct"] for s in steps for t in records[s]},"% of step"))
        page("activity","Step breakdown",
             "Bars average all reporting ranks. Overlap counts once in the step total. The line uses the right axis. "
             "Throughput uses the slowest rank per step. Step plots show up to 16 aligned IDs.",charts)
    cohorts=hccl_panels(data["hccl_steps"],order)
    transports=defaultdict(lambda:[0.,0.])
    for r in data["transports"]:
        bucket=transports[r["rank"],r["transport"]]
        bucket[0]+=r["size_mb"]
        bucket[1]+=r["transit_ms"]
    active=sorted({name for (rank,name),(size,ms) in transports.items() if size>0 and ms>0})
    if active:
        cohorts.append(heat_figure("Transport rates across ranks",active,order,"Transport","Rank",
                       {(name,rank):size/ms for (rank,name),(size,ms) in transports.items() if size>0 and ms>0},
                       "GB/s"))
    page("latency","Collective latency",
         "The collective with the greatest summed elapsed time is shown for up to 16 step IDs. "
         "Bars and the line show medians across reporting ranks. Latency cells show individual P95s. Transport rates use total MB divided by transit ms. Secondary bars include up to five other collectives recorded on all ranks and shown steps.",cohorts)
    family=defaultdict(lambda:defaultdict(float))
    for t in data["kernel_types"]:
        if t["ms_per_step"] is None:
            continue
        op=key(t["operation"])
        group=next((g for pat,g in [(r"matmul|gemm|^b?mm$|^addmm$","GEMM"),("flashattention|fusedinferattention","Attention"),
                                    ("allreduce|allgather|alltoall|reducescatter|hccl|hcom","HCCL"),
                                    ("rmsnorm|layernorm","Norm"),("swiglu","SwiGLU")]
                    if re.search(pat,op)),"Other")
        family[t["rank"]][group]+=t["ms_per_step"]/1000
    def vals(g):
        return [family[r].get(g,0) if r in family else None for r in order]
    groups=[g for g in ("GEMM","Attention","HCCL","Norm","SwiGLU","Other") if any(vals(g))]
    charts=[bars_figure("Kernel duration by family",order,"Global rank","Summed kernel time (s / step)",
                        [(g,vals(g)) for g in groups],stack=True)]
    by_op=defaultdict(dict)
    for t in data["kernel_types"]:
        by_op[t["operation"]][t["rank"]]=t["mean_us"]
    names=[("FlashAttentionScore","Attention"),("RmsNorm","RMSNorm"),("SwiGlu","SwiGLU"),("RotaryPositionEmbedding","RoPE")]
    pairs=[]
    for op,short in names:
        both=by_op[op].keys()&by_op[op+"Grad"].keys()
        if both:
            pairs.append((short,*[statistics.median(by_op[op+s][r] for r in both) for s in ("","Grad")]))
    if pairs:
        charts.append(bars_figure("Forward and gradient latency",[x[0] for x in pairs],"Kernel family","Mean call time (µs)",
                                  [("Forward",[x[1] for x in pairs]),("Gradient",[x[2] for x in pairs])]))
    page("families","Kernel composition","Kernel times can overlap across streams. Each kernel type is assigned once. "
         "Forward and gradient bars show medians of rank means for ranks reporting both kernels.",charts)
    charts=[]
    for comp in sorted({r["component"] for r in data["memory_peaks"]}):
        rows=[r for r in data["memory_peaks"] if r["component"]==comp]
        series=[(k.title(),[max((r[k] for r in rows if r["rank"]==rank and r[k] is not None),default=None)
                            for rank in order]) for k in ("allocated","reserved","active")]
        charts.append(bars_figure(comp[:36]+" memory peaks",order,"Global rank","Peak (MB)",series,
                                  colors=[PAPER[0],PAPER[1],PAPER[2]]))
    page("peakchart","Allocator peaks by rank","Peaks can occur at different times. Compare counters within each component. "
         "Adding components or counters can double-count memory.",charts)
    return pages


def gemm_figures(data,order):
    """Compare observed GEMMs within fixed M, batch, dtype, operation and core."""
    panels=[]
    bins=defaultdict(lambda:defaultdict(lambda:[0,0.,0.]))
    timed=defaultdict(float)
    for r in data["gemm_shapes"]:
        if r["estimated_flops"] and r["total_ms"]>0:
            group=(r["operation"],r["M"],r["batch"],r["dtype"],r["core"])
            cell=bins[group][r["K"],r["N"],r["rank"]]
            cell[0]+=r["calls"]
            cell[1]+=r["total_ms"]
            cell[2]+=r["estimated_flops"]
            timed[group]+=r["total_ms"]
    for index,group in enumerate(sorted(bins,key=timed.get,reverse=True)):
        op,m,batch,dtype,core=group
        weight=defaultdict(float)
        grouped=defaultdict(list)
        for (k,n,rank),(calls,ms,flops) in bins[group].items():
            weight[k,n]+=ms
            grouped[k,n].append((rank,calls,ms,flops))
        xy=sorted(grouped,key=weight.get,reverse=True)
        rates={}
        dist={}
        for k,n in xy:
            rows=grouped[k,n]
            total=sum(t[2] for t in rows)
            rate=sum(t[3] for t in rows)/(total*1e9)
            rates[k,n]=rate
            for rank,calls,ms,flops in rows:
                dist[k,n,rank]=flops/(ms*1e9)
            data["gemm_grid"].append(dict(operation=op,M=m,batch=batch,dtype=dtype,core=core,
                K=k,N=n,ranks=len(rows),calls=sum(t[1] for t in rows),summed_ms=total,estimated_tflops=rate))
        if index>=3:
            continue
        xs=sorted({k for k,n in xy[:12]})
        ys=sorted({n for k,n in xy[:12]},reverse=True)
        matrix={(k,n):rates[k,n] for k,n in xy[:12]}
        hot=xy[:6]
        names=[f"S{i+1}" for i in range(len(hot))]
        rank_rates={(names[i],r):dist[k,n,r] for i,(k,n) in enumerate(hot) for r in order if (k,n,r) in dist}
        subtitle=(f"{op} · M = {m:,} · batch = {batch} · {dtype or 'dtype unspecified'} · {core or 'core unspecified'}. "
                  "Cells use estimated FLOPs divided by summed matched kernel time. Only the 12 shapes with the most recorded time are plotted. "
                  "Blank cells have no plotted value. No interpolation. ")
        subtitle+="   ·   ".join(f"{label} (K × N) = {k} × {n}" for label,(k,n) in zip(names,hot))
        figures=[heat_figure("GEMM rate by matrix dimensions",xs,ys,"K","N",matrix,"TFLOP/s"),
                 heat_figure("GEMM rate across ranks",names,order,"Shape","Rank",rank_rates,"TFLOP/s")]
        if len(hot)>1:
            figures.append(bars_figure("GEMM rate and time by shape",names,"Shape","Estimated TFLOP/s",
                      [("Rate",[rates[x] for x in hot])],
                      line=("Summed kernel time","Time (s)",[weight[x]/1000 for x in hot])))
            figures.append(bars_figure("GEMM call latency",names,"Shape","Latency (µs)",
                     [("Mean",[1000*weight[x]/sum(t[1] for t in grouped[x]) for x in hot]),
                      ("Slowest rank mean",[max(1000*t[2]/t[1] for t in grouped[x]) for x in hot])]))
        panels.append(("shape"+str(index+1),f"GEMM shapes · M = {m:,}",subtitle,figures))
    if not panels and data["gemm_shapes"]:
        top=data["gemm_shapes_summary"][:6]
        labels=["S"+str(i+1) for i in range(len(top))]
        panels.append(("shapetime","GEMM timing by signature",
            "No unambiguous matrix dimensions were exported. S1–S6 refer to the leading signatures in gemm_shapes_summary.csv. "
            "Only timing is shown.",[bars_figure("Call latency by signature",labels,"Signature","Latency (µs)",
             [("Mean",[r["mean_us"] for r in top]),("Median rank P95",[r["median_rank_p95_us"] for r in top])])]))
    return panels


def export_svgs(page,output):
    """Save the same SVGs as the offline report, including in the summary bundle."""
    dest=output/"figures"
    saved=[]
    for name,src in re.findall(r'<a class="share" download="([\w.-]+\.svg)" href="data:image/svg\+xml;base64,([A-Za-z0-9+/=]+)"',page):
        dest.mkdir(parents=True,exist_ok=True)
        file=dest/name
        file.write_bytes(base64.b64decode(src))
        saved.append(file)
    return saved


def rank_plot(title, ranks, values, fmt=",.2f"):
    """Horizontal bars share a zero baseline. Keep missing measurements visible."""
    valid = [v for v in values if v is not None]
    if not valid:
        return ""
    high = max(valid) or 1
    height = 54+len(ranks)*27
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 570 {height}" role="img" '
             f'aria-label="{esc(title)}" font-family="Arial, sans-serif" fill="#19243b">',
             f'<title>{esc(title)}</title><rect width="570" height="{height}" fill="white"/>',
             f'<text x="4" y="20" font-size="16" font-weight="700">{esc(title)}</text>']
    for i,(rank,val) in enumerate(zip(ranks,values)):
        y = 50+i*27
        label = "Rank "+str(rank) if isinstance(rank,int) else str(rank)
        txt = format(val,fmt) if val is not None else "N/A"
        parts.append(f'<text x="68" y="{y}" text-anchor="end" font-size="12">{esc(label)}</text>'
                     f'<rect x="80" y="{y-12}" width="385" height="15" rx="3" fill="#eff3fa"/>')
        if val is not None:
            w = max(0,385*val/high)
            parts.append(f'<rect x="80" y="{y-12}" width="{w:.2f}" height="15" rx="3" fill="{BLUE}">'
                         f'<title>{esc(label)} · {txt}</title></rect>')
        parts.append(f'<text x="565" y="{y}" text-anchor="end" font-size="13" font-weight="700">{txt}</text>')
    return "".join(parts)+"</svg>"


def run_views(data):
    """Build rank-local summaries of the same aligned steps used in run timing."""
    config = data["summary"][0]
    by_rank = {r["rank"]: r.copy() for r in data["ranks"]}
    order = sorted(by_rank,key=lambda r:(isinstance(r,str),r))
    cells = {(r["rank"],r["step"]):r for r in data["rank_steps"]}
    steps = data["aligned_steps"]
    for rank in order:
        samples = [cells[rank,s["step"]] for s in steps]
        row = by_rank[rank]
        for col in ("comm_only_ms","compute_ms","comm_ms","free_ms"):
            row[col] = avg([t[col] for t in samples])
        for field,num,den in (("overlap_pct","overlapped_ms","comm_ms"),
                              ("exposed_pct","comm_only_ms","accounted_ms"),
                              ("free_pct","free_ms","accounted_ms")):
            row[field] = pct(sum(t[num] for t in samples),sum(t[den] for t in samples))
        spans = [t["accounted_ms"] for t in samples]
        row["aligned_median_ms"] = statistics.median(spans) if spans else None
        data["rank_timing"].append(dict(rank=rank,aligned_steps=len(spans),
            median_ms=row["aligned_median_ms"],p95_ms=percentile95(spans),
            compute_ms=row["compute_ms"],comm_ms=row["comm_ms"],comm_only_ms=row["comm_only_ms"],
            overlap_pct=row["overlap_pct"],exposed_pct=row["exposed_pct"],free_pct=row["free_pct"]))
    matrix = []
    if steps:
        matrix.append('<div class="scroll"><table><thead><tr><th>Rank</th>'+
                      ''.join('<th>Step '+esc(s["step"])+'</th>' for s in steps)+'</tr></thead><tbody>')
        for rank in order:
            matrix.append(f'<tr><td>{esc(str(rank))}</td>')
            for s in steps:
                ms = cells[rank,s["step"]]["accounted_ms"]
                delta = 100*(ms/s["median_rank_ms"]-1)
                data["rank_deviation"].append(dict(rank=rank,step=s["step"],duration_ms=ms,delta_pct=delta))
                rgb = "240,138,64" if delta>0 else "73,131,229"
                alpha = min(.8,abs(delta)*.16)
                matrix.append(f'<td title="{ms:,.3f} ms" style="background:rgba({rgb},{alpha:.3f})">{delta:+.2f}%</td>')
            matrix.append('</tr>')
        matrix.append('</tbody></table></div>')
    if not config["complete"] or not steps:
        matrix.insert(0,'<aside>Incomplete rank coverage or no common step IDs. Run throughput is unavailable. '
                      'See coverage checks for details.</aside>')
    return order,by_rank,"".join(matrix)


MOE_COLORS=["#126c85","#e87540","#8158bd","#20855e","#c7436d","#4c75c7","#b18b24","#687c8c"]


def trend_plot(title,series,xlabel,ylabel,reference=None):
    """Draw independent series on their real x coordinates. Decimation affects display only."""
    series=[(str(n),sorted((x,y) for x,y in vals if x is not None and y is not None)) for n,vals in series]
    series=[(n,vals) for n,vals in series if vals]
    if not series:
        return ""
    xs=[x for _,points in series for x,_ in points]
    ys=[y for _,points in series for _,y in points]
    if reference is not None:
        ys.append(reference)
    xmin,xmax=min(xs),max(xs)
    ymin,ymax=min(ys),max(ys)
    pad=(ymax-ymin or ymax or 1)*.09
    ymin=max(0,ymin-pad)
    ymax+=pad
    left,right,top,bottom=83,647,110,337
    def xp(x):
        return left+(right-left)*((x-xmin)/(xmax-xmin) if xmax>xmin else .5)
    def yp(y):
        return bottom-(bottom-top)*(y-ymin)/(ymax-ymin)
    out=fig_frame(title,680,402)
    for i,(name,_) in enumerate(series):
        xx=13+165*(i%4)
        yy=51+20*(i//4)
        out.append(f'<path d="M{xx} {yy-5}h19" stroke="{MOE_COLORS[i%8]}" stroke-width="3"/>')
        out.append(fig_text(xx+25,yy,name,13,"start",MUTED))
    out.append(fig_text(left,96,ylabel,13,"start",MUTED,True))
    ticks=sorted(set(xs))
    if len(ticks)>7 or (len(ticks)>1 and min(xp(b)-xp(a) for a,b in zip(ticks,ticks[1:]))<54):
        ticks=[xmin+(xmax-xmin)*j/5 for j in range(6)]
        if xlabel=="Training iteration":
            ticks=sorted(set(round(x) for x in ticks))
        elif xlabel.startswith("Consumed tokens") and xmax-xmin<.0001:
            ticks=ticks[::2]
    def tick(v,span):
        if abs(v)>=1e6:
            return f"{v:.5g}"
        places=max(0,min(7,2-math.floor(math.log10(span)))) if span else 3
        s=f"{v:,.{places}f}"
        return s.rstrip("0").rstrip(".") if "." in s else s
    for x in ticks:
        out.append(f'<path d="M{xp(x)} {top}V{bottom}" stroke="#edf2f6"/>')
        out.append(fig_text(xp(x),bottom+22,tick(x,xmax-xmin),12,color=MUTED))
    for j in range(6):
        v=ymin+(ymax-ymin)*j/5
        out.append(f'<path d="M{left} {yp(v)}H{right}" stroke="#dbe4ec" stroke-dasharray="4 4"/>')
        out.append(fig_text(left-9,yp(v)+4,tick(v,ymax-ymin),12,"end",MUTED))
    if reference is not None:
        out.append(f'<path d="M{left} {yp(reference)}H{right}" stroke="#34485e" stroke-width="1.6" stroke-dasharray="6 4"/>')
    for i,(name,points) in enumerate(series):
        color=MOE_COLORS[i%8]
        if len(points)>900:
            buckets=defaultdict(list)
            for x,y in points:
                buckets[int(xp(x))].append((x,y))
            points=sorted({p for group in buckets.values() for p in (group[0],min(group,key=lambda a:a[1]),max(group,key=lambda a:a[1]),group[-1])})
        d=" ".join(f"{xp(x):.2f},{yp(y):.2f}" for x,y in points)
        stroke=' stroke-dasharray="6 4"' if name=="Mean" else ""
        out.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linejoin="round"{stroke}/>')
        if len(points)<=30:
            for x,y in points:
                out.append(f'<circle cx="{xp(x)}" cy="{yp(y)}" r="3.8" fill="{color}" stroke="#fff" stroke-width="1.1">'
                           f'<title>{esc(name)} · {x:.7g} · {y:.6g}</title></circle>')
    out.append(fig_text((left+right)/2,390,xlabel,14,bold=True))
    return "".join(out)+"</svg>"


def select_even(items,n):
    return items if len(items)<=n else [items[round(i*(len(items)-1)/(n-1))] for i in range(n)]


def moe_report(data,block,table,detail,note):
    runs=[d for d in data["summary"] if d["model"]=="moe"]
    if not runs:
        return
    def title(d):
        return f'{d["run"]} · TP{d["tp"]} MBS{d["mbs"]}' if d["tp"] else d["run"]
    def for_run(tab,d):
        return [r for r in data[tab] if r["run"]==d["run"]]
    def ranks(tab,d):
        return sorted(for_run(tab,d),key=lambda r:(isinstance(r["rank"],str),r["rank"]))
    def med(xs):
        xs=[x for x in xs if x is not None]
        return statistics.median(xs) if xs else None
    def vals(rows,k):
        return [x[k] for x in rows]
    if len(runs)>1:
        labels=[title(d) for d in runs]
        perf=[]
        for d in runs:
            rows=for_run("moe_ranks",d)
            perf.append(dict(run=d["run"],**{k:med(vals(rows,k)) for k in
                ("groupedgemm_ms","routing_ms","dispatch_ms","combine_ms","permutation_ms","alltoall_ms","alltoall_wait_ms")},
                compute_ms=d["compute_ms"],exposed_ms=d["comm_only_ms"],tokens_s_npu=d["tokens_s_npu"],
                grouped_ranks=sum(r["groupedgemm_ms"] is not None for r in rows),
                exchange_ranks=sum(r["alltoall_ms"] is not None for r in rows)))
        data["moe_comparison"].extend(perf)
        def comp(name,fields,unit):
            return bars_figure(name,labels,"Configuration",unit,[(label,vals(perf,k)) for label,k in fields],colors=MOE_COLORS)
        block("moecompare","MoE configuration comparison",
              "Grouped GEMM is a proxy for expert compute. All-to-All includes variable-size variants. "
              "Kernel and HCCL durations can overlap. The table lists the number of reporting ranks.",
              [comp("Compute and exchange",[("Grouped GEMM","groupedgemm_ms"),("All-to-All","alltoall_ms")],"Median rank ms / step"),
               comp("Routing and token movement",[("Routing","routing_ms"),("Dispatch","dispatch_ms"),
                    ("Combine","combine_ms"),("Permutation","permutation_ms")],"Median rank ms / step"),
               comp("Compute and exposed communication",[("Compute","compute_ms"),("Exposed","exposed_ms")],"Mean rank ms / step"),
               comp("Profiled throughput",[("Nominal rate","tokens_s_npu")],"Tokens/s per NPU")],table(perf))
        def tail(stages,caption):
            return bars_figure(caption,labels,"Configuration","Median rank P95 (µs)",
                [(stage,[med(r["p95_us"] for r in for_run("moe_latency",d) if r["stage"]==stage)
                        for d in runs]) for stage in stages],colors=MOE_COLORS)
        tails=[tail(["Grouped GEMM"],"Grouped GEMM latency"),
               tail(["Routing","Dispatch","Combine","Permutation","Fused exchange"],"Token processing latency"),
               tail(sorted(EXCHANGE),"All-to-All latency")]
        if any(tails):
            block("moetail","Tail latency by configuration",
                  "Each bar takes the median of the reporting ranks’ per-call P95 values. HCCL variants remain separate.",tails)
    for d in runs:
        tag=d["run"]
        label=title(d)
        rows=ranks("moe_ranks",d)
        rr=[r["rank"] for r in rows]
        def dist(k):
            return vals(rows,k)
        charts=[]
        for caption,fields in [("Grouped GEMM and All-to-All",[("Grouped GEMM","groupedgemm_ms"),("All-to-All","alltoall_ms")]),
                               ("Routing and token movement",[(s,key(s)+"_ms") for s in MOE_STAGES[1:]])]:
            charts.append(bars_figure(caption,rr,"Global rank","Summed ms / step",[(s,dist(k)) for s,k in fields],colors=MOE_COLORS))
        lat=for_run("moe_latency",d)
        for stage in ("Grouped GEMM","alltoall","alltoallv","alltoallvc"):
            by={x["rank"]:x for x in lat if x["stage"]==stage}
            if by:
                pretty={"alltoall":"All-to-All","alltoallv":"All-to-All V","alltoallvc":"All-to-All VC"}.get(stage,stage)
                charts.append(bars_figure(pretty+" call latency",rr,"Global rank","Time per call (µs)",
                    [(lab,[by.get(r,{}).get(col) for r in rr]) for lab,col in [("Median","p50_us"),("P95","p95_us")]],colors=MOE_COLORS))
        for opname,cap in [("Grouped GEMM","Grouped GEMM"),("All-to-All","All-to-All")]:
            group=for_run("moe_kernel_steps" if opname=="Grouped GEMM" else "hccl_steps",d)
            grid=defaultdict(float)
            for r in group:
                if (opname=="Grouped GEMM" and r["stage"]==opname) or (opname=="All-to-All" and r["collective"] in EXCHANGE):
                    sid=re.sub(r'^step[ _#-]*','',str(r["step"]),flags=re.I)
                    grid[sid,r["rank"]]+=r["total_ms"] if opname=="Grouped GEMM" else r["elapsed_ms"]
            ids=sorted({t[0] for t in grid},key=lambda x:(len(x),x))[:16]
            if grid:
                charts.append(heat_figure(cap+" by rank and step",ids,rr,"Profiler step","Rank",
                              {(s,r):v for (s,r),v in grid.items() if s in ids},"Summed ms"))
        summary=for_run("moe_summary",d)
        kr=sorted(for_run("moe_kernels",d),key=lambda x:-x["total_ms"])
        block("moe"+tag,label+" · Compute and latency",
              "Stage labels use explicit kernel names. Generic MatMul and TopK are excluded from MoE attribution. "
              "Fused kernels stay whole. Grouped GEMM can include backward and recomputation. Latencies are per call.",
              charts,table(summary)+detail("moe_latency","Latency statistics by stage and rank",lat)+
              detail("moe_kernels","Most time-consuming matched kernels",kr[:24]))
    histories=[(d,for_run("training_history",d)) for d in runs if for_run("training_history",d)]
    if histories:
        tokens=all(r["consumed_tokens"] is not None for _,hist in histories for r in hist)
        def history(field,caption,unit):
            series=[(title(d),[(r["consumed_tokens"]/1e9 if tokens else r["step"],r[field]) for r in hist]) for d,hist in histories]
            return trend_plot(caption,series,"Consumed tokens (billions)" if tokens else "Training iteration",unit)
        block("moetrain","Training history","The curves use training.log. When the log gives consumed samples, tokens are nominal sequence slots. "
              "Dense line plots preserve local minima and maxima.",
              [history("lm_loss","Language-model loss","Training loss"),history("step_ms","End-to-end iteration time","Milliseconds"),
               history("aux_loss","Router balancing loss","Auxiliary loss")])
    else:
        block("moetrain","Training history","Add training.log to each run directory for loss and iteration-time curves. Profiler steps alone do not contain training loss.")
    # Use a shared scale for all expert heatmaps. Only label a step by token count
    # when a training record explicitly covers that update.
    max_relative=max((r["relative_load"] for r in data["expert_assignments"]),default=1.)
    token_axis={(r["run"],r["step"]):r["consumed_tokens"]/1e9
                for r in data["training_history"] if r["consumed_tokens"] is not None}
    use_tokens=all((r["run"],r["step"]) in token_axis for r in data["expert_balance"])
    axis="Consumed tokens (billions)" if use_tokens else "Training iteration"
    def coordinate(r):
        return token_axis[r["run"],r["step"]] if use_tokens else r["step"]
    if len(runs)>1 and all(for_run("expert_balance",d) for d in runs):
        series=defaultdict(list)
        common={r["layer"] for r in data["expert_balance"]}
        for d in runs:
            steps=defaultdict(dict)
            for r in for_run("expert_balance",d):
                steps[r["step"]][r["layer"]]=r
            for step,layers in sorted(steps.items()):
                common.intersection_update(layers)
                series[d["run"]].append(layers)
        if common:
            for rid,groups in series.items():
                for layers in groups:
                    r=layers[min(common)]
                    data["expert_comparison"].append(dict(run=rid,step=r["step"],layers=len(common),
                        coordinate=coordinate(r),axis=axis,peak_ratio=max(layers[l]["peak_to_mean"] for l in common),
                        median_cv=statistics.median(layers[l]["cv"] for l in common)))
            def comparison(field,caption,unit,reference=None):
                return trend_plot(caption,[(title(d),[(r["coordinate"],r[field]) for r in for_run("expert_comparison",d)])
                                        for d in runs],axis,unit,reference)
            block("moebalance","Expert balance across configurations",
                  f"Both charts use the same {len(common)} layers present at every recorded update in every run.",
                  [comparison("peak_ratio","Busiest expert across layers","Maximum of layer peak / mean",1),
                   comparison("median_cv","Typical load dispersion","Median layer CV")])
    for d in runs:
        balances=for_run("expert_balance",d)
        tag=d["run"]
        if not balances:
            block("routes"+tag,title(d)+" · Expert load",
                  "No complete assignment counts were available. Timing and kernel shapes cannot identify the token count of each expert.",
                  content=note("Supply expert_load.csv with step, layer, expert and tokens, or collect router_counts in a separate training pass."))
            continue
        layers=sorted({r["layer"] for r in balances})
        plots=[]
        by_layer=defaultdict(list)
        for r in balances:
            by_layer[r["layer"]].append(r)
        sampled=select_even(layers,6)
        def layerplot(k,caption,unit,ref=None):
            return trend_plot(caption,[(f"Layer {l}",[(coordinate(r),r[k]) for r in by_layer[l]]) for l in sampled],
                              axis,unit,ref)
        plots.extend([layerplot("peak_to_mean","Peak load relative to a balanced router","Maximum / mean assignments",1),
                      layerplot("cv","Expert load dispersion","Coefficient of variation"),
                      layerplot("entropy_normalized","Routing diversity","Normalized entropy",1),
                      layerplot("idle","Unused experts","Experts with zero assignments")])
        chosen=select_even(layers,3)
        expert_rows=for_run("expert_assignments",d)
        for layer in chosen:
            expert_points=defaultdict(list)
            for row in expert_rows:
                if row["layer"]==layer:
                    expert_points[row["expert"]].append((coordinate(row),row["tokens"]))
            totals={e:sum(x[1] for x in vs) for e,vs in expert_points.items()}
            ordered=sorted(totals,key=lambda e:(-totals[e],e))
            pick=ordered if len(ordered)<=6 else ordered[:3]+ordered[-3:]
            curves=[(f"Expert {e}",expert_points[e]) for e in pick]
            curves.append(("Mean",[(coordinate(r),r["mean"]) for r in by_layer[layer]]))
            plots.append(trend_plot(f"Layer {layer} · Expert assignments",curves,axis,"Routed assignments"))
            xs=sorted(totals)
            ys=select_even(sorted(r["step"] for r in by_layer[layer]),12)
            cells={(r["expert"],r["step"]):r["relative_load"] for r in expert_rows if r["layer"]==layer and r["step"] in ys}
            plots.append(heat_figure(f"Layer {layer} · All experts",xs,ys,"Global expert ID","Iteration",cells,"Load / mean",limits=(0,max_relative)))
        peak=max(balances,key=lambda r:r["peak_to_mean"])
        block("routes"+tag,title(d)+" · Expert routing",
              "Each count is a token-to-expert assignment. Peak / mean describes observed imbalance at the update level. "
              "Dashed lines mark balance in the ratio and entropy plots and the mean in assignment plots. Charts sample up to six layers. Expert traces show the three busiest and three least used experts "
              "by total assignments plus the mean. Heatmaps show all experts for up to 12 sampled updates.",plots,
              note(f'Largest observed ratio {peak["peak_to_mean"]:.2f}× at layer {peak["layer"]}, iteration {peak["step"]}, expert {peak["peak_expert"]}.')+
              detail("expert_balance","Most imbalanced layer updates",sorted(balances,key=lambda x:-x["peak_to_mean"])[:20]))


def comparison_page(data, issues, seq, label=None):
    single = len(data["summary"]) == 1
    if single:
        config = data["summary"][0]
        order,by_rank,matrix = run_views(data)
        aligned = data["aligned_steps"]
        def stepplot(title,k):
            return rank_plot(title,["Step "+r["step"] for r in aligned],[r[k] for r in aligned])
        def rankplot(title,field,fmt=",.2f"):
            return rank_plot(title,order,[by_rank[r].get(field) for r in order],fmt)

    runs = data["summary"]
    has_moe=any(r["model"]=="moe" for r in runs)
    ids = [r["run"] for r in runs]
    labels = [f"{r['run']} · TP{r['tp']}\nMBS {r['mbs']}" if r["model"]=="moe" else f"{r['run']} · {r['nodes']}N TP{r['tp']}\nGBS {r['gbs']}" for r in runs]
    colors = [BLUE,ORANGE,GREEN,PURPLE,GRAY,"#149aab"]
    nav,sections = [],[]
    def plot(title,keyname,fmt=",.2f",rows=None):
        if single and rows is None:
            return rankplot(title.replace("Median largest request","Largest request"),keyname,fmt)
        vals = [r.get(keyname) for r in (runs if rows is None else rows)]
        return chart(title,labels,vals,colors,fmt)
    def block(anchor,title,subtitle,figures=(),content=""):
        if single:
            subtitle = (subtitle.replace("Values are medians across reporting ranks.","Charts show individual ranks.")
                        .replace("Median largest request","Largest request")
                        .replace("Charts show median rank totals per step.","Charts show per-rank totals per step.")
                        .replace("Rank medians of summed","Rank-specific sums of")
                        .replace("Inspect these checks before comparing runs.","Review rank and step coverage."))
        nav.append(f'<a href="#{anchor}">{esc(title)}</a>')
        parts = [f'<section id="{anchor}"><h2>{esc(title)}</h2><p>{esc(subtitle)}</p>']
        if any(figures):
            parts.append('<div class="charts">')
            for i,svg in enumerate(figures):
                if svg:
                    parts.append(f'<figure>{svg}<a class="share" download="{anchor}_{i+1}.svg" '
                                 f'href="{encoded("image/svg+xml",svg)}">Save SVG ↓</a></figure>')
            parts.append('</div>')
        parts.append(content)
        sections.append("".join(parts)+"</section>")
    def table(rows,cols=None):
        if not rows:
            return '<p class="empty">No matching records in the supplied exports.</p>'
        cols = cols or [(k,k.replace("_"," ")) for k in rows[0]]
        def cell(v):
            return "—" if v is None else esc(f"{v:,.3f}" if isinstance(v,float) else str(v))
        header = "".join("<th>"+esc(title)+"</th>" for _,title in cols)
        body = "".join("<tr>"+"".join("<td>"+cell(r.get(k))+"</td>" for k,_ in cols)+"</tr>" for r in rows)
        return '<div class="scroll"><table><thead><tr>'+header+'</tr></thead><tbody>'+body+'</tbody></table></div>'
    def top(name,n=6):
        return [r for rid in ids for r in [x for x in data[name] if x["run"]==rid][:n]]
    def detail(name,title,rows=None):
        records = data[name] if rows is None else rows
        if not records:
            return ""
        return f'<details><summary>{esc(title)} · {len(records)} rows</summary>'+table(records)+'</details>'
    def note(t):
        return '<p class="insight">'+esc(t)+'</p>'
    def tiles(rows,col):
        if single:
            metrics = [("Workers found",f"{config['workers']} / {config['npus']}"),
                       ("Aligned steps",str(config["common_steps"])),
                       ("Median step proxy",f"{config['median_max_ms']/1000:,.3f} s" if config["median_max_ms"] else "N/A"),
                       ("Nominal tokens/s",f"{config['tokens_s']:,.0f}" if config["tokens_s"] else "N/A"),
                       ("Tokens/s per NPU",f"{config['tokens_s_npu']:,.0f}" if config["tokens_s_npu"] else "N/A"),
                       ("Overlap",f"{config['overlap_pct']:.2f}%" if config["overlap_pct"] is not None else "N/A")]
            return '<div class="metrics" style="grid-template-columns:repeat(auto-fit,minmax(145px,1fr))">'+''.join(
                f'<div><small>{title}</small><strong>{v}</strong></div>' for title,v in metrics)+'</div>'
        cells = []
        for r in rows:
            value = r[col]
            cells.append(f'<div><small>{esc(r["run"])} · {r["npus"]} NPUs</small><strong>'
                         + (f"{value:,.0f}" if value is not None else "N/A")+'</strong><small>tokens/s per NPU</small></div>')
        return '<div class="metrics" style="grid-template-columns:repeat(auto-fit,minmax(145px,1fr))">'+"".join(cells)+'</div>'
    block("layout","Run configuration",
          f"Nominal sequence length {seq:,}. Step IDs come from the profiler. Start and end in the folder names are hints only.",
          content=table(runs,[("run","Run"),("model","Model"),("nodes","Nodes"),("tp","TP"),("pp","PP"),("cp","CP"),("dp","DP"),
          ("mbs","MBS"),("gbs","GBS"),("microbatches","Microbatches"),("tokens","Tokens / update"),
          ("workers","Workers"),("npus","Expected"),("step_ids","Aligned IDs")])+tiles(runs,"tokens_s_npu"))
    if has_moe:
        moe_report(data,block,table,detail,note)
    if single:
        for section in run_figures(data,order,aligned)+gemm_figures(data,order):
            block(*section)
        block("steps","Step timing",
              "Each column compares local durations with the median rank for that step. Orange means slower and blue means faster. "
              "Color intensity saturates at ±5%. Hover over a cell for the duration in milliseconds.",
              [stepplot("Slowest rank duration (ms)","max_ms"),stepplot("Slowest rank above median (%)","skew_pct")],
              matrix+detail("aligned_steps","Slowest rank by step"))
    else:
        contrasts = data["contrasts"]
        messages = []
        for x in contrasts:
            if x["tokens_s_ratio"] is None:
                msg = "Incomplete rank coverage or no common step IDs. Scaling withheld."
            else:
                msg = f'{x["tokens_s_ratio"]:.3f}× throughput, {x["step_change_pct"]:+.2f}% step time'
                if x["efficiency_pct"] is not None:
                    msg += f', {x["efficiency_pct"]:.1f}% scaling efficiency'
                msg += "."
            messages.append(note(x["pair"]+" · "+x["comparison"]+"   "+msg))
        block("scaling","Scaling comparisons",
            "Ratios use the second run divided by the first. Scaling efficiency divides the throughput ratio by the NPU count ratio. "
            "Changing TP also changes DP. A TP + MBS pair cannot isolate the effect of tensor parallelism.",
            [plot("Median slowest rank (ms / step)","median_max_ms"),plot("Nominal throughput (tokens/s)","tokens_s",",.0f"),
             plot("Throughput per NPU (tokens/s)","tokens_s_npu",",.0f"),plot("P95 slowest rank (ms / step)","p95_max_ms")],
            "".join(messages)+detail("contrasts","Comparison details and percentage point changes"))
    block("time","Communication and compute",
        "Times are means over aligned rank-steps. Exposed communication uses accounted time as denominator. "
        "Overlap uses all communication time. Compute includes concurrent communication.",
        [plot("Compute (ms / step)","compute_ms"),plot("Communication (ms / step)","comm_ms"),
         plot("Communication overlap (%)","overlap_pct"),plot("Exposed communication (%)","exposed_pct"),
         plot("Communication only (ms / step)","comm_only_ms"),plot("Free time (ms / step)","free_ms")])
    if single:
        block("ranks","Rank balance","Timing and ratios use steps shared by every reporting worker.",
              [rankplot("Median duration (ms)","aligned_median_ms"),rankplot("Free time (%)","free_pct")],
              table(data["rank_timing"])+detail("ranks","Worker metrics and observed IDs"))
    else:
        block("ranks","Rank balance",
            "For each common step, skew is the slowest rank duration divided by the median rank duration, minus one. "
            "The table identifies the slowest measured rank for each step.",
            [plot("Mean rank skew (%)","skew_pct"),plot("Free time (%)","free_pct")],
            table(data["aligned_steps"])+detail("ranks","Worker metrics and observed IDs"))
    block("gemm","GEMM performance",
        "Includes MatMul, batch MatMul, GEMM and related fused kernel types. Values are medians across reporting ranks. "
        "Share uses summed kernel durations, which can overlap. Per-shape P95 is a median of rank P95s.",
        [plot("GEMM time (ms / rank-step)","gemm_ms_per_step"),plot("GEMM calls per rank-step","gemm_calls_per_step",",.1f"),
         plot("Mean GEMM call (µs)","gemm_mean_us"),plot("Share of kernel duration (%)","gemm_share_pct"),
         plot("Shape-estimated TFLOP/s","estimated_tflops"),plot("GEMM time with usable shapes (%)","gemm_coverage_pct")],
        note("Rates use 2 × batch × M × N × K per call divided by summed matched kernel time. "
             "Only unambiguous dense input and output shapes qualify. Fused and grouped kernels contribute timing only. "
             "Treat rates as kernel estimates, separate from model throughput.")+
        table(top("gemm_shapes_summary",5))+detail("gemm_counters","Available AI Core ratios in original units, weighted by kernel time"))
    if single:
        pairs = [("FlashAttentionScore","FlashAttention"),("RmsNorm","RMSNorm"),
                 ("SwiGlu","SwiGLU"),("RotaryPositionEmbedding","RoPE")]
        index = {(r["rank"],r["operation"]): r for r in data["kernel_types"]}
        for op,name in pairs:
            for rank in order:
                fwd,grad = index.get((rank,op)),index.get((rank,op+"Grad"))
                if fwd and grad:
                    data["gradient_pairs"].append(dict(rank=rank,operation=name,forward_us=fwd["mean_us"],
                        gradient_us=grad["mean_us"],ratio=grad["mean_us"]/fwd["mean_us"] if fwd["mean_us"] else None))
        pairs_found = sorted({r["operation"] for r in data["gradient_pairs"]})
        if pairs_found:
            def medians(col):
                return [statistics.median(r[col] for r in data["gradient_pairs"] if r["operation"]==op)
                        for op in pairs_found]
            block("gradient","Forward and gradient kernels",
                  "Each bar shows the median of the rank-level mean latencies for ranks with both kernels.",
                  [chart("Forward latency (µs)",pairs_found,medians("forward_us"),[BLUE],",.2f"),
                   chart("Gradient latency (µs)",pairs_found,medians("gradient_us"),[ORANGE],",.2f")],
                  detail("gradient_pairs","Forward and gradient latency per rank"))
    memplots = []
    for comp in sorted({m["component"] for m in data["memory_summary"]}):
        rows = [next((m for m in data["memory_summary"] if m["run"]==rid and m["component"]==comp),{}) for rid in ids]
        if single:
            for field in ("allocated","reserved","active"):
                values = [max((m[field] for m in data["memory_peaks"] if m["component"]==comp
                               and m["rank"]==r and m[field] is not None),default=None) for r in order]
                memplots.append(rank_plot(comp+" · "+field+" peak (MB)",order,values))
            continue
        for k in ("allocated","reserved","active","median_allocated"):
            memplots.append(plot(comp+" · "+k.replace("_"," ")+" peak (MB)",k+"_mb",rows=rows))
    block("memory","Memory allocation",
        "Peak per component is the largest observed sample across reporting ranks. The median summarizes rank peaks. "
        "PTA, GE, combined and process counters can overlap. Each uses the exporter’s MB units. No component estimates total HBM.",
        memplots,table(data["memory_summary"])+detail("memory_peaks","Allocation peaks by rank and component"))
    block("allocations","Allocation hotspots",
        "Positive requests only. Cumulative allocation volume includes repeated use of the same memory. "
        "The table ranks operators by total requested KB across the capture. Lifetime uses completed records.",
        [plot("Allocation events per rank-step","allocation_events_per_step",",.0f"),
         plot("Median largest request per rank (MB)","largest_request_mb")],table(top("allocators_summary")))
    block("hccl","HCCL collectives",
        "Charts show median rank totals per step. Table values average the ranks reporting each collective. Wait and transit can overlap. "
        "Missing collectives are left blank.",
        [plot(op+" elapsed (ms / rank-step)",op.lower()+"_ms_per_step") for op in ("AllReduce","AllGather","ReduceScatter")],
        table(data["collectives_summary"])+
        detail("call_groups","Largest group and SDMA-size observations by summed time",
               top("call_groups")))
    if data["transports_summary"] or data["links"]:
        linkplots = []
        for typ in sorted({x["transport"] for x in data["transports_summary"] if x["mean_mb_per_rank_step"]}):
            samples = [next((x for x in data["transports_summary"] if x["run"]==rid and x["transport"]==typ),{}) for rid in ids]
            if single:
                volume,rate = [],[]
                for rank in order:
                    group = [t for t in data["transports"] if t["transport"]==typ and t["rank"]==rank]
                    size = sum(t["size_mb"] for t in group)
                    ms = sum(t["transit_ms"] for t in group)
                    volume.append(size/len(group) if group else None)
                    rate.append(size/ms if ms else None)
                linkplots.extend([rank_plot(typ+" volume (MB / rank-step)",order,volume),
                                  rank_plot(typ+" weighted rate (GB/s)",order,rate)])
                continue
            linkplots.extend([plot(typ+" volume (MB / rank-step)","mean_mb_per_rank_step",rows=samples),
                              plot(typ+" weighted rate (GB/s)","weighted_gb_s",rows=samples)])
        block("network","Communication links",
              "Rates divide transit MB by transit ms within each transport. Different counters can describe the same transfers. "
              "Matrix links are group-local and stay separate by reporting rank. The largest six observations per run are shown.",
              linkplots,table(data["transports_summary"])+detail("links","Largest matrix links by transfer volume",top("links")))
    if data["module_memory_summary"]:
        block("modules","Module memory","Largest observed reserved memory per module, with the rank reporting the maximum. "
              "Module values may overlap with allocator totals.",content=table(data["module_memory_summary"]))
    block("ops","Kernel and host hotspots",
        "Rank medians of summed operation durations per recorded step. The top six operations in each table are ranked by total capture duration within each run.",
        [plot("Flash attention (ms / rank-step)","attention_ms_per_step"),plot("Normalization (ms / rank-step)","normalization_ms_per_step"),
         plot("SwiGLU (ms / rank-step)","swiglu_ms_per_step"),plot("Copies and transforms (ms / rank-step)","copy_ms_per_step"),
         plot("Host self time (ms / rank-step)","host_self_ms_per_step")],
        detail("kernel_types_summary","Top NPU operation types",top("kernel_types_summary"))+
        detail("host_ops_summary","Top host operations",top("host_ops_summary"))+
        detail("api_summary","Top runtime APIs",top("api_summary")))
    info = [note("Step duration is the median over aligned steps of the largest rank-local accounted time. "
                 "Profiled tokens/s is GBS × sequence length divided by this proxy. Validate performance with unprofiled training logs."),
            note("Kernel, host, HCCL and allocation rates divide each rank’s full capture by its own recorded step count. "
                 "Boundary events can fall outside aligned steps. A dash or omitted chart means unavailable data. "
                 "Check contributing rank counts in summary.csv before drawing conclusions.")]
    block("checks","Coverage and methodology","Inspect these checks before comparing runs. Per-rank details are in the accompanying CSV files.",
          content="".join(info)+(table(issues) if issues else "<p>No input warnings.</p>"))
    style = STYLE+"""
    body{background:#f2f6f8;color:#142d42;font-family:Inter,"Segoe UI",Arial,sans-serif}
    header{background:#102d42;border-radius:14px;padding:26px 30px;color:white}
    header p{color:#c3d6e4}.kicker{color:#80dacb}nav a{color:#d5edf3;font-weight:500}
    nav{border-top:1px solid #386075;padding-top:16px;gap:8px 20px}
    section{border-color:#d6e1e8;padding:26px 30px;box-shadow:0 2px 5px #122e3f05}
    .charts{gap:20px}figure{border:1px solid #e0e8ee;border-radius:9px;padding:10px 9px 6px}
    .insight{background:#eef8f7;border-color:#1b8d89;color:#154f54}
    .share,summary{color:#10687a}h2{color:#12334a;font-weight:650}
    @media(max-width:680px){header,section{padding:14px}.charts{gap:12px}.metrics div{padding:10px}}
    @media print{header{background:#fff;color:#10384a}header p,.kicker{color:#194b5b}figure{break-inside:avoid}}

    .scroll{margin-top:16px}section{overflow-wrap:anywhere}.empty{margin:16px 0;color:#805019}
    td:first-child,th:first-child{position:sticky;left:0;background:#edf2f9}th:first-child{z-index:2}
    td,th{padding:9px 12px}td{max-width:460px;white-space:normal;overflow-wrap:anywhere}
    """
    if single:
        title = label or ("SciOWL · MoE training profile" if has_moe else "SciOWL · Single-run profile")
        description = esc(config["directory"])+" · "+str(len(data["ranks"]))+" workers"
    else:
        title = label or ("SciOWL · MoE training on Ascend" if all(r["model"]=="moe" for r in runs)
                          else "SciOWL · Dense and MoE training" if has_moe else "Dense training across Ascend NPUs")
        description = ("Tensor parallelism, microbatch size and expert routing" if has_moe else
                       "Tensor parallelism, node scaling and global batch size")
        description += " · "+str(len(runs))+" runs · "+str(len(data["ranks"]))+" workers"
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>'+esc(title)+'</title><style>'+style+'</style></head><body><main><header>'
            '<div class="kicker">SCIOWL &nbsp; / &nbsp; ASCEND PROFILING</div>'
            '<h1>'+esc(title)+'</h1><p style="overflow-wrap:anywhere">'+description+' · '+str(len(issues))+' input checks flagged</p><nav>'
            +''.join(nav)+'</nav></header>'+''.join(sections)+'</main></body></html>')


def compare(args):
    from zipfile import ZipFile, ZIP_DEFLATED
    if args.run:
        root = args.run.resolve()
        if not root.is_dir() or (root/"ASCEND_PROFILER_OUTPUT").is_dir() or root.name=="ASCEND_PROFILER_OUTPUT":
            raise ValueError("--run expects the experiment directory containing all the worker directories.")
        if RUN_PATTERN.fullmatch(root.name):
            runs = configs([root],args.npus_per_node,args.seq)
            if ((args.npus is not None and args.npus!=runs[0]["npus"]) or
                    (args.gbs is not None and args.gbs!=runs[0]["gbs"])):
                raise ValueError("Explicit --npus or --gbs conflicts with the experiment directory name.")
        else:
            if any(RUN_PATTERN.fullmatch(p.name) for p in root.iterdir() if p.is_dir()):
                raise ValueError("Select one experiment directory under this parent, or use --compare.")
            if not args.npus or not args.gbs or min(args.npus,args.gbs,args.seq,args.npus_per_node)<=0:
                raise ValueError("For a custom run name, provide positive --npus and --gbs and the correct --seq.")
            runs = [dict(run="A",model="moe" if root.name.lower().startswith("moe") else "dense",path=root,npus=args.npus,gbs=args.gbs,seq=args.seq,tokens=args.gbs*args.seq,
                         nodes=None,dp=None,tp=None,pp=None,cp=None,mbs=None,microbatches=None,start=None,end=None)]
    else:
        runs = configs(args.compare,args.npus_per_node,args.seq)
    data = defaultdict(list)
    warnings = defaultdict(set)
    for d in runs:
        run_summary(d,data,warnings)
        if d["model"]=="moe":
            summarize_moe(d,data,warnings,args.experts,args.topk)
    aggregate_comparison(data)
    data["checks"] = [dict(run=rid,issue=note,ranks=", ".join(sorted(ranks)))
                      for (rid,note),ranks in sorted(warnings.items())]
    page = comparison_page(data,data["checks"],args.seq,args.label)
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    (out/"report.html").write_text(page,encoding="utf-8")
    with ZipFile(out/"sciowl_summary.zip","w",compression=ZIP_DEFLATED) as bundle:
        bundle.write(out/"report.html","report.html")
        for svg in export_svgs(page,out):
            bundle.write(svg,svg.relative_to(out))
        for name,rows in sorted(data.items()):
            if not rows:
                continue
            path = out/(name+".csv")
            with path.open("w",encoding="utf-8",newline="") as f:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            bundle.write(path,path.name)
    for item in data["checks"]:
        print(f"{item['run']}  {item['issue']}  [{item['ranks']}]",file=sys.stderr)
    for x in data["contrasts"]:
        print(x["pair"],x["comparison"],"throughput ratio",display(x["tokens_s_ratio"]) or "unavailable")
    print(f"Report: {(out/'report.html').resolve()}\nSummary: {(out/'sciowl_summary.zip').resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("."),
                        help="worker, ASCEND_PROFILER_OUTPUT, communication.json, analyzed CSV directory, or original HTML report")
    parser.add_argument("--label", help="model and run label")
    parser.add_argument("--runs", type=Path, help="optional run,step_ms,optimizer_ms,allocated_mb,hbm_mb CSV")
    parser.add_argument("--out", type=Path, default=Path("sciowl_report"))
    parser.add_argument("--log", type=Path, help="optional MindSpeed training log with interval 1")
    parser.add_argument("--tensorboard", type=Path, help="matching event file or directory for memory counters")
    parser.add_argument("--window", type=int, nargs=2, default=[21, 80], metavar=("FIRST", "LAST"))
    parser.add_argument("--gbs", type=int, help="global batch for custom run names or worker logs")
    parser.add_argument("--seq", type=int, default=4096)
    parser.add_argument("--npus", type=int, help="total NPUs for custom run names or worker logs")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run",type=Path,metavar="DIR",help="analyze all ranks of ONE experiment. Custom directory names need --npus and --gbs")
    modes.add_argument("--compare", nargs="+", type=Path, metavar="DIR",
                        help="compare dense or MoE rank-1level2 directories or give their parent")
    parser.add_argument("--npus-per-node",type=int,default=8,help="NPUs per node when parsing experiment names (default 8)")
    parser.add_argument("--experts",type=int,default=128,help="number of routed experts (default 128)")
    parser.add_argument("--topk",type=int,default=8,help="router selections per token (default 8)")
    args = parser.parse_args()
    if not (args.experts>1 and 1<=args.topk<=args.experts):
        parser.error("Require 1 <= topk <= experts and experts > 1")
    if (args.run or args.compare) and args.path != Path("."):
        parser.error("Supply a positional input, --run or --compare separately.")
    if args.run is None and not args.compare and RUN_PATTERN.fullmatch(args.path.resolve().name):
        args.run = args.path
    if args.compare or args.run is not None:
        if args.runs or args.log or args.tensorboard:
            parser.error("Run analysis reads its worker exports directly. Use --runs, --log or --tensorboard separately with one worker.")
        try:
            compare(args)
        except (ValueError, OSError, csv.Error) as exc:
            parser.error(str(exc))
        return
    args.label = args.label or "Ascend worker profile"
    args.gbs = 128 if args.gbs is None else args.gbs
    args.npus = 8 if args.npus is None else args.npus
    worker = args.path.resolve()
    if worker.is_file() and worker.suffix.lower()==".json":
        try:
            communication_report(worker,args.out)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        return
    if (worker / "ASCEND_PROFILER_OUTPUT").is_dir():
        worker /= "ASCEND_PROFILER_OUTPUT"
    notes = []
    tables = {}
    counts = {}
    raw_folder = None
    if worker.is_file() or ((worker / "steps.csv").exists() and not (worker / "step_trace_time.csv").exists()):
        if worker.is_file() and worker == (args.out / "report.html").resolve():
            parser.error("Choose a different --out directory to preserve the source HTML.")
        try:
            tables, worker, counts = restore_tables(worker, notes)
        except (OSError, ValueError, csv.Error) as exc:
            parser.error(str(exc))
    elif not (worker / "step_trace_time.csv").is_file():
        parser.error("Provide a worker directory, ASCEND_PROFILER_OUTPUT, analyzer CSV folder, or original report.html")
    else:
        raw_folder = worker
        for name, filename, loader in [
            ("steps", "step_trace_time.csv", steps),
            ("kernels", "kernel_details.csv", lambda p, n: durations(p, "kernel", n)),
            ("hccl", "communication.json", communication),
            ("host_self", "operator_details.csv", lambda p, n: durations(p, "host", n)),
        ]:
            try:
                rows = loader(worker / filename, notes)
                if rows:
                    tables[name] = rows
                else:
                    notes.append(f"{filename}: no usable rows. Check the export schema.")
            except (OSError, ValueError, csv.Error) as exc:
                notes.append(f"{filename}: {exc}")
    if args.log:
        try:
            tables["log_window"] = log_summary(args, notes)
        except (OSError, ValueError) as exc:
            notes.append(f"Training log: {exc}")
    memory = collect_memory(args, raw_folder, notes)
    if memory:
        # When augmenting a previous report, refresh only the sources actually provided.
        def family(row):
            return row["source"].split(" ")[0]
        replaced = {family(row) for row in memory}
        kept = [row for row in tables.get("memory", []) if family(row) not in replaced]
        tables["memory"] = kept + memory
    if not tables:
        parser.error(" ".join(notes))
    args.out.mkdir(exist_ok=True, parents=True)
    try:
        page = visuals(tables, worker, args, notes, counts)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.error(str(error))
    for name, rows in tables.items():
        filename = name + ("_preview" if counts.get(name,0) > len(rows) else "") + ".csv"
        with (args.out / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n{filename} ({len(rows)} rows)")
        print(" | ".join(rows[0]))
        for row in rows[:8]:
            print(" | ".join(display(v) for v in row.values()))
    for note in notes:
        print("Warning:", note, file=sys.stderr)
    if "memory" not in tables:
        print("NPU memory unavailable. Supply --log or --tensorboard, or collect with --profile-with-memory.")
    report = args.out / "report.html"
    report.write_text(page, encoding="utf-8")
    print(f"\nReport: {report.resolve()}")
    if "steps" not in tables:
        raise SystemExit("Step timing unavailable. See warnings above.")


if __name__ == "__main__":
    main()

# python analyze_sciowl.py --compare ../../profiling_dir_1215/dense_*rank-1level2
# python analyze_sciowl.py --run ../../profiling_dir_1215/dense_nn1tp8pp1cp1mbs4gbs128start15end20rank-1level2 --label "SciOWL-8B | TP8 | 1 Node | GBS128" --out ./analysis_dense_tp8_node1
# python analyze_sciowl.py \
#     --compare \
#     ../../profiling_dir_1215/moe_nn2tp1pp1cp1mbs1gbs128start15end20rank-1level2 \
#     ../../profiling_dir_1215/moe_nn2tp2pp1cp1mbs2gbs128start15end20rank-1level2 \
#     --seq 4096 \
#     --experts 128 \
#     --topk 8 \
#     --out ./moe_comparison_2node

# python analyze_sciowl.py \
#     --run ../../profiling_dir_1215/moe_nn2tp1pp1cp1mbs1gbs128start15end20rank-1level2 \
#     --out ./moe_tp1node2gbs128