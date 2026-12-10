#!/usr/bin/env python3
"""Stream-clean TXT papers for language-model pretraining.

The script has two phases:

1. clean: normalize/repair text, remove common PDF artifacts and trailing
   administrative/reference sections, score each document, and write JSONL
   shards plus a rejection log.
2. dedup-exact: partition accepted records by text hash and remove exact
   duplicates without keeping the whole corpus in memory.

Only the Python standard library is required. The rules are intentionally
conservative: a cleaner must not silently change scientific facts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional


SCRIPT_VERSION = "1.0.0"

SECTION_HEADINGS = {
    "abstract", "background", "introduction", "methods", "method",
    "materials and methods", "methods and analysis", "results", "discussion",
    "conclusion", "conclusions", "limitations", "keywords",
}

TAIL_HEADINGS = {
    "authors' contributions", "author contributions", "author contribution",
    "acknowledgements", "acknowledgments", "supplementary material",
    "funding", "funding information", "conflict of interest",
    "conflicts of interest", "competing interests", "data availability",
    "ethics approval", "references", "bibliography",
}

# High-confidence running-header/footer and publishing boilerplate patterns.
BOILERPLATE_PATTERNS = [
    re.compile(r"^downloaded\s+from\b", re.I),
    re.compile(r"^https?://\S+$", re.I),
    re.compile(r"^doi\s*:\s*10\.\S+", re.I),
    re.compile(r"^copyright\s+.{0,120}$", re.I),
    re.compile(r"^(?:©|\(c\))\s*\d{4}\b", re.I),
    re.compile(r"^(?:volume|vol\.)\s*\d+.{0,80}$", re.I),
    re.compile(r"^page\s+\d+\s+of\s+\d+$", re.I),
    re.compile(r"^\d+\s+[A-Z][\w.'-]+(?:\s+et\s+al\.)?$"),
    re.compile(r"^.*\bopen access article distributed under the terms\b.*$", re.I),
    re.compile(r"^.*\bcreative commons attribution\b.*$", re.I),
    re.compile(r"^\W*corresponding author\b.*(?:email|e-mail|tel|fax)\b", re.I),
    re.compile(r"^this paper was (?:guest )?edited by\b", re.I),
    re.compile(r"^in any medium, provided the original work is properly cited\b", re.I),
    re.compile(r"^for commercial re-use, please contact\b", re.I),
    re.compile(r"^[A-Z].*\(\d{4}\).*\d+\s*[–-]\s*\d+.*[A-Z]{3,}.*$"),
]

WORD_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
SENTENCE_END_RE = re.compile(r"[.!?][\]\)\"'’”]*$")
LIST_RE = re.compile(r"^(?:[-•*]|\(?\d+[.)]|[A-Za-z][.)])\s+")
FIG_TABLE_RE = re.compile(r"^(?:figure|fig\.?|table)\s+[A-Za-z0-9]+\b", re.I)

ENGLISH_FUNCTION_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "between", "by",
    "for", "from", "had", "has", "have", "in", "is", "it", "of", "on",
    "or", "that", "the", "their", "these", "this", "to", "was", "were",
    "which", "with", "we", "were", "using", "our", "than", "may",
}

# Preserve frequent genuine line-wrapped compounds when no lexical model exists.
COMMON_HYPHENATED = {
    "long-term", "short-term", "follow-up", "patient-years", "well-known",
    "non-selective", "double-blind", "placebo-controlled", "randomized-controlled",
    "state-of-the-art", "large-scale", "high-quality", "real-world",
}

HYPHEN_PREFIXES = {
    "anti", "co", "cross", "ex", "high", "low", "mid", "multi", "non",
    "pre", "post", "pro", "re", "self", "semi", "short", "long",
}


@dataclass
class CleaningStats:
    raw_chars: int = 0
    cleaned_chars: int = 0
    raw_lines: int = 0
    kept_lines: int = 0
    controls_removed: int = 0
    symbol_lines_removed: int = 0
    boilerplate_lines_removed: int = 0
    short_noise_lines_removed: int = 0
    dehyphenations: int = 0
    front_matter_removed: bool = False
    tail_removed: bool = False


@dataclass
class QualityMetrics:
    quality_score: float
    printable_ratio: float
    alphabetic_ratio: float
    english_function_ratio: float
    unique_word_ratio: float
    suspicious_symbol_ratio: float
    replacement_char_ratio: float
    word_count: int
    paragraph_count: int


def iter_txt_files(root: Path) -> Iterator[Path]:
    if root.is_file():
        if root.suffix.lower() == ".txt":
            yield root
        return
    for directory, names, files in os.walk(root):
        names.sort()
        files.sort()
        for name in files:
            if name.lower().endswith(".txt"):
                yield Path(directory) / name


def normalize_heading(line: str) -> str:
    line = line.replace("’", "'").replace("‘", "'")
    return re.sub(r"[\s:._-]+", " ", line.strip().lower()).strip()


def is_heading(line: str) -> bool:
    value = normalize_heading(line)
    if value in SECTION_HEADINGS or value in TAIL_HEADINGS:
        return True
    words = value.split()
    return 0 < len(words) <= 8 and len(line) <= 100 and (
        line.isupper() or line.istitle()
    )


def is_symbol_line(line: str) -> bool:
    value = re.sub(r"\s+", "", line)
    if not value:
        return False
    if len(value) >= 8 and len(set(value)) <= 3:
        return True
    alnum = sum(ch.isalnum() for ch in value)
    return len(value) >= 20 and alnum / len(value) < 0.08


def remove_controls(text: str) -> tuple[str, int]:
    output = []
    removed = 0
    for char in text:
        category = unicodedata.category(char)
        if category == "Cc" and char not in "\n\r\t\f":
            removed += 1
            continue
        if category == "Cf" and char not in {"\u200c", "\u200d"}:
            removed += 1
            continue
        output.append(char)
    return "".join(output), removed


def normalize_line(line: str) -> str:
    line = line.replace("\u00a0", " ").replace("\u00ad", "")
    line = line.replace("\ufeff", "")
    line = re.sub(r"[ \t]+", " ", line)
    return line.strip()


def strip_trailing_sections(lines: list[str], stats: CleaningStats) -> list[str]:
    if not lines:
        return lines
    minimum_index = int(len(lines) * 0.50)
    for index in range(minimum_index, len(lines)):
        heading = normalize_heading(lines[index])
        if heading in TAIL_HEADINGS:
            stats.tail_removed = True
            return lines[:index]
    return lines


def strip_front_matter(lines: list[str], stats: CleaningStats) -> list[str]:
    """Keep a probable title but discard authors/affiliations before the body."""
    marker = None
    marker_re = re.compile(r"^(?:abstract|background|introduction)\b", re.I)
    for index, line in enumerate(lines[:120]):
        if index >= 3 and marker_re.match(line):
            marker = index
            break
    if marker is None or marker <= 3:
        return lines

    title_lines: list[str] = []
    for line in lines[:min(marker, 10)]:
        if not line:
            if title_lines:
                break
            continue
        author_like = line.count(",") >= 2 and (
            re.search(r"\b[A-Z]\.", line) or re.search(r"[A-Za-z]\d+(?:\*|,|$)", line)
        )
        affiliation_like = re.match(
            r"^\d*(?:department|division|faculty|school|university|institute|centre|center)\b",
            line,
            re.I,
        )
        if author_like or affiliation_like:
            break
        title_lines.append(line)
    if not title_lines:
        return lines
    stats.front_matter_removed = True
    return [" ".join(title_lines), ""] + lines[marker:]


def filter_layout_lines(lines: list[str], stats: CleaningStats) -> list[str]:
    normalized_lines = [normalize_line(line) for line in lines]
    running_keys = Counter()
    for line in normalized_lines:
        if 20 <= len(line) <= 160 and re.search(r"\s+\d{1,4}$", line):
            key = re.sub(r"(?:^\d{1,4}\s+|\s+\d{1,4}$)", "", line)
            running_keys[key] += 1
    cleaned: list[str] = []
    for line in normalized_lines:
        if not line:
            if cleaned and cleaned[-1] != "":
                cleaned.append("")
            continue
        if is_symbol_line(line):
            stats.symbol_lines_removed += 1
            continue
        if any(pattern.match(line) for pattern in BOILERPLATE_PATTERNS):
            stats.boilerplate_lines_removed += 1
            continue
        running_key = re.sub(r"(?:^\d{1,4}\s+|\s+\d{1,4}$)", "", line)
        if running_keys.get(running_key, 0) >= 2:
            stats.boilerplate_lines_removed += 1
            continue
        # Isolated punctuation and page-number fragments are almost always layout.
        if len(line) <= 2 and not line.isalpha():
            stats.short_noise_lines_removed += 1
            continue
        cleaned.append(line)
    while cleaned and cleaned[-1] == "":
        cleaned.pop()
    return cleaned


def should_dehyphenate(left_word: str, right_word: str) -> bool:
    original_left = left_word.rstrip("-")
    left = left_word.lower().rstrip("-")
    right = right_word.lower()
    compound = f"{left}-{right}"
    if (
        compound in COMMON_HYPHENATED
        or left in HYPHEN_PREFIXES
        or (len(original_left) >= 2 and original_left.isupper())
    ):
        return False
    # A token already containing an internal hyphen was almost certainly broken
    # at the final line-end hyphen: non-infe- + riority.
    if "-" in left:
        return True
    # Most other lowercase continuations are typesetting hyphenation. Known
    # genuine compounds and common hyphenating prefixes were preserved above.
    return True


def join_wrapped_lines(lines: list[str], stats: CleaningStats) -> str:
    paragraphs: list[str] = []
    current = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line:
            if current:
                paragraphs.append(current.strip())
                current = ""
            i += 1
            continue

        if is_heading(line) or LIST_RE.match(line) or FIG_TABLE_RE.match(line):
            if current:
                paragraphs.append(current.strip())
                current = ""
            paragraphs.append(line)
            i += 1
            continue

        if not current:
            current = line
        else:
            current += " " + line

        if i + 1 < len(lines) and lines[i + 1]:
            next_line = lines[i + 1]
            left_match = re.search(r"([A-Za-z][A-Za-z-]*)-$", current)
            right_match = re.match(r"([a-z]+)\b", next_line)
            if left_match and right_match:
                if should_dehyphenate(left_match.group(1), right_match.group(1)):
                    current = current[:-1]
                    stats.dehyphenations += 1
                # A line-wrapped word/compound must never acquire a space.
                lines[i + 1] = "\u0000" + next_line

        # A sentinel means the previous line was dehyphenated, so concatenate.
        if current.startswith("\u0000"):
            current = current[1:]

        # End a paragraph only on strong sentence boundary followed by a heading,
        # blank line, list, figure, or table. Ordinary wrapped prose stays together.
        next_value = lines[i + 1] if i + 1 < len(lines) else ""
        next_clean = next_value.lstrip("\u0000")
        if SENTENCE_END_RE.search(current) and (
            not next_value or is_heading(next_clean) or LIST_RE.match(next_clean)
            or FIG_TABLE_RE.match(next_clean)
        ):
            paragraphs.append(current.strip())
            current = ""
        i += 1

        if i < len(lines) and lines[i].startswith("\u0000"):
            continuation = lines[i][1:]
            if current:
                current += continuation
            else:
                current = continuation
            i += 1

    if current:
        paragraphs.append(current.strip())
    return "\n\n".join(p for p in paragraphs if p)


def quality_metrics(text: str) -> QualityMetrics:
    length = max(1, len(text))
    printable = sum(ch.isprintable() or ch in "\n\t" for ch in text) / length
    alphabetic = sum(ch.isalpha() for ch in text) / length
    replacement = text.count("\ufffd") / length
    suspicious = sum(
        ch in "□�¼þ" or (unicodedata.category(ch) == "Co") for ch in text
    ) / length

    words = [word.lower() for word in WORD_RE.findall(text)]
    word_count = len(words)
    if words:
        english_ratio = sum(word in ENGLISH_FUNCTION_WORDS for word in words) / len(words)
        unique_ratio = len(set(words)) / len(words)
    else:
        english_ratio = 0.0
        unique_ratio = 0.0
    paragraphs = [p for p in text.split("\n\n") if p.strip()]

    # Soft scores are deliberately broad for scientific prose.
    length_score = min(1.0, word_count / 500.0)
    printable_score = max(0.0, min(1.0, (printable - 0.94) / 0.06))
    alpha_score = max(0.0, min(1.0, (alphabetic - 0.35) / 0.30))
    english_score = max(0.0, min(1.0, english_ratio / 0.10))
    diversity_score = max(0.0, min(1.0, unique_ratio / 0.20))
    corruption_score = max(0.0, 1.0 - 1000.0 * (replacement + suspicious))
    structure_score = min(1.0, math.log2(len(paragraphs) + 1) / 4.0)

    score = (
        0.15 * length_score
        + 0.15 * printable_score
        + 0.15 * alpha_score
        + 0.15 * english_score
        + 0.10 * diversity_score
        + 0.20 * corruption_score
        + 0.10 * structure_score
    )
    return QualityMetrics(
        quality_score=round(score, 4),
        printable_ratio=round(printable, 6),
        alphabetic_ratio=round(alphabetic, 6),
        english_function_ratio=round(english_ratio, 6),
        unique_word_ratio=round(unique_ratio, 6),
        suspicious_symbol_ratio=round(suspicious, 8),
        replacement_char_ratio=round(replacement, 8),
        word_count=word_count,
        paragraph_count=len(paragraphs),
    )


def reject_reasons(
    metrics: QualityMetrics,
    cleaned_chars: int,
    min_chars: int,
    max_chars: int,
    quality_threshold: float,
    max_suspicious_ratio: float,
) -> list[str]:
    reasons = []
    if cleaned_chars < min_chars:
        reasons.append("too_short")
    if cleaned_chars > max_chars:
        reasons.append("too_long")
    if metrics.printable_ratio < 0.98:
        reasons.append("low_printable_ratio")
    if metrics.alphabetic_ratio < 0.35:
        reasons.append("low_alphabetic_ratio")
    if metrics.replacement_char_ratio > 0.001:
        reasons.append("encoding_corruption")
    if metrics.suspicious_symbol_ratio > max_suspicious_ratio:
        reasons.append("suspicious_pdf_glyphs")
    if metrics.quality_score < quality_threshold:
        reasons.append("low_quality_score")
    return reasons


def clean_text(text: str) -> tuple[str, CleaningStats, QualityMetrics]:
    stats = CleaningStats(raw_chars=len(text), raw_lines=len(text.splitlines()))
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text, stats.controls_removed = remove_controls(text)
    lines = filter_layout_lines(text.split("\n"), stats)
    lines = strip_front_matter(lines, stats)
    lines = strip_trailing_sections(lines, stats)
    stats.kept_lines = len(lines)
    cleaned = join_wrapped_lines(lines, stats)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    stats.cleaned_chars = len(cleaned)
    return cleaned, stats, quality_metrics(cleaned)


_WORKER_CONFIG: dict = {}


def init_worker(config: dict) -> None:
    global _WORKER_CONFIG
    _WORKER_CONFIG = config


def process_path(path_string: str) -> dict:
    path = Path(path_string)
    config = _WORKER_CONFIG
    try:
        size = path.stat().st_size
        if size > config["max_input_bytes"]:
            return {
                "accepted": False,
                "source_path": path_string,
                "reasons": ["input_file_too_large"],
                "input_bytes": size,
            }
        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        cleaned, stats, metrics = clean_text(text)
        reasons = reject_reasons(
            metrics,
            len(cleaned),
            config["min_chars"],
            config["max_chars"],
            config["quality_threshold"],
            config["max_suspicious_ratio"],
        )
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        record = {
            "id": digest,
            "source_path": path_string,
            "text": cleaned,
            "text_hash": digest,
            "quality": asdict(metrics),
            "cleaning": asdict(stats),
            "cleaning_version": SCRIPT_VERSION,
        }
        if reasons:
            return {
                "accepted": False,
                "source_path": path_string,
                "reasons": reasons,
                "text_hash": digest,
                "quality": asdict(metrics),
                "cleaning": asdict(stats),
            }
        return {"accepted": True, "record": record}
    except Exception as exc:  # Keep one malformed file from stopping a large job.
        return {
            "accepted": False,
            "source_path": path_string,
            "reasons": ["processing_error"],
            "error": f"{type(exc).__name__}: {exc}",
        }


class ShardWriter:
    def __init__(self, output: Path, prefix: str, max_bytes: int):
        self.output = output
        self.prefix = prefix
        self.max_bytes = max_bytes
        self.index = 0
        self.size = 0
        self.handle = None

    def _open(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / f"{self.prefix}-{self.index:05d}.jsonl"
        self.handle = path.open("w", encoding="utf-8")
        self.index += 1
        self.size = 0

    def write(self, record: dict) -> None:
        payload = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        payload_size = len(payload.encode("utf-8"))
        if self.handle is None or (self.size and self.size + payload_size > self.max_bytes):
            if self.handle is not None:
                self.handle.close()
            self._open()
        self.handle.write(payload)
        self.size += payload_size

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()


def command_clean(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    accepted_writer = ShardWriter(
        output, "accepted", args.shard_size_mb * 1024 * 1024
    )
    rejected_path = output / "rejected.jsonl"
    config = {
        "min_chars": args.min_chars,
        "max_chars": args.max_chars,
        "max_input_bytes": args.max_input_mb * 1024 * 1024,
        "quality_threshold": args.quality_threshold,
        "max_suspicious_ratio": args.max_suspicious_ratio,
    }
    totals = Counter()
    start = time.time()
    paths = (str(path) for path in iter_txt_files(input_path))
    with rejected_path.open("w", encoding="utf-8") as rejected, mp.Pool(
        processes=args.workers, initializer=init_worker, initargs=(config,)
    ) as pool:
        for result in pool.imap_unordered(process_path, paths, chunksize=args.chunksize):
            totals["files"] += 1
            if result["accepted"]:
                accepted_writer.write(result["record"])
                totals["accepted"] += 1
                totals["accepted_chars"] += len(result["record"]["text"])
            else:
                rejected.write(json.dumps(result, ensure_ascii=False) + "\n")
                totals["rejected"] += 1
                totals.update(f"reason:{r}" for r in result.get("reasons", []))
            if args.log_interval and totals["files"] % args.log_interval == 0:
                elapsed = max(0.001, time.time() - start)
                print(
                    f"processed={totals['files']:,} accepted={totals['accepted']:,} "
                    f"rejected={totals['rejected']:,} rate={totals['files']/elapsed:.1f} files/s",
                    file=sys.stderr,
                    flush=True,
                )
    accepted_writer.close()
    summary = {
        "version": SCRIPT_VERSION,
        "input": str(input_path),
        "output": str(output),
        "elapsed_seconds": round(time.time() - start, 3),
        "parameters": config | {
            "workers": args.workers,
            "shard_size_mb": args.shard_size_mb,
        },
        "totals": dict(totals),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def iter_jsonl_files(root: Path) -> Iterator[Path]:
    if root.is_file():
        yield root
        return
    for directory, names, files in os.walk(root):
        names.sort()
        for name in sorted(files):
            if name.endswith(".jsonl") and name.startswith("accepted-"):
                yield Path(directory) / name


def command_dedup_exact(args: argparse.Namespace) -> int:
    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    temp_root = Path(args.temp_dir).resolve() if args.temp_dir else output / "_hash_buckets"
    if temp_root.exists():
        raise SystemExit(f"temporary directory already exists: {temp_root}")
    temp_root.mkdir(parents=True)
    bucket_count = args.buckets
    if bucket_count < 2 or bucket_count > 4096:
        raise SystemExit("--buckets must be between 2 and 4096")

    handles: dict[int, object] = {}
    partitioned = 0
    try:
        for path in iter_jsonl_files(source):
            with path.open("r", encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    digest = record.get("text_hash") or hashlib.sha256(
                        record["text"].encode("utf-8")
                    ).hexdigest()
                    bucket = int(digest[:8], 16) % bucket_count
                    handle = handles.get(bucket)
                    if handle is None:
                        handle = (temp_root / f"bucket-{bucket:04d}.jsonl").open(
                            "a", encoding="utf-8"
                        )
                        handles[bucket] = handle
                    handle.write(line)
                    partitioned += 1
        for handle in handles.values():
            handle.close()
        handles.clear()

        output.mkdir(parents=True, exist_ok=True)
        writer = ShardWriter(output, "deduplicated", args.shard_size_mb * 1024 * 1024)
        duplicate_log = (output / "exact_duplicates.jsonl").open("w", encoding="utf-8")
        unique = 0
        duplicates = 0
        for bucket in range(bucket_count):
            path = temp_root / f"bucket-{bucket:04d}.jsonl"
            if not path.exists():
                continue
            seen: dict[str, str] = {}
            with path.open("r", encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line)
                    digest = record.get("text_hash") or hashlib.sha256(
                        record["text"].encode("utf-8")
                    ).hexdigest()
                    if digest in seen:
                        duplicate_log.write(json.dumps({
                            "text_hash": digest,
                            "kept_source_path": seen[digest],
                            "duplicate_source_path": record.get("source_path"),
                        }, ensure_ascii=False) + "\n")
                        duplicates += 1
                        continue
                    seen[digest] = record.get("source_path", "")
                    writer.write(record)
                    unique += 1
            path.unlink()
        writer.close()
        duplicate_log.close()
        summary = {
            "partitioned_records": partitioned,
            "unique_records": unique,
            "exact_duplicates": duplicates,
            "buckets": bucket_count,
        }
        (output / "dedup_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))
    finally:
        for handle in handles.values():
            handle.close()
        if temp_root.exists() and not any(temp_root.iterdir()):
            temp_root.rmdir()
        elif args.delete_temp_on_error and temp_root.exists():
            shutil.rmtree(temp_root)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    clean = subparsers.add_parser("clean", help="clean and score TXT papers")
    clean.add_argument("--input", required=True, help="TXT file or directory")
    clean.add_argument("--output", required=True, help="output directory")
    clean.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    clean.add_argument("--chunksize", type=int, default=32)
    clean.add_argument("--min-chars", type=int, default=1000)
    clean.add_argument("--max-chars", type=int, default=2_000_000)
    clean.add_argument("--max-input-mb", type=int, default=32)
    clean.add_argument("--quality-threshold", type=float, default=0.68)
    clean.add_argument("--max-suspicious-ratio", type=float, default=0.0003)
    clean.add_argument("--shard-size-mb", type=int, default=512)
    clean.add_argument("--log-interval", type=int, default=1000)
    clean.set_defaults(func=command_clean)

    dedup = subparsers.add_parser(
        "dedup-exact", help="disk-partitioned exact text deduplication"
    )
    dedup.add_argument("--input", required=True, help="clean output directory")
    dedup.add_argument("--output", required=True, help="deduplicated output directory")
    dedup.add_argument("--temp-dir", default=None, help="fast local temporary disk")
    dedup.add_argument("--buckets", type=int, default=256)
    dedup.add_argument("--shard-size-mb", type=int, default=512)
    dedup.add_argument("--delete-temp-on-error", action="store_true")
    dedup.set_defaults(func=command_dedup_exact)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
