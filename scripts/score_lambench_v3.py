"""Energy answer parsing and regression metrics shared with the energy_v1 benchmark."""
# python score_lambench_v3.py ../logs_lambench/SciOWL-Instruct-DPO-30B-A3B-ep8_iter_1_2026-12-18-16-36-09/
import argparse
import csv
from collections import Counter
from pathlib import Path
import json
import math
import re

import numpy as np

# Parse only the assistant's answer. Never search reasoning fields or consult a reference.
_NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_VALUE = re.compile(rf"({_NUMBER})(?:\s*(?:eV|electron[- ]?volts?))?", re.I)
_LABEL = r"(?:(?:total[ _-]+)?(?:potential[ _-]+)?energy(?:[ _-]*ev|\s*\(ev\)|\s*\[ev\])?|E(?:_?pot|_?total)?)"
_LABELED = re.compile(
    rf"(?:(?:the|my)\s+)?(?:(?:final|predicted|estimated|calculated)\s+)*"
    rf"(?:{_LABEL}|answer|prediction|estimate)\s*(?:is\b|[:=≈])\s*"
    rf"(?:(?:approximately|about)\s+|[~≈]\s*)?(.+)", re.I)
_BAD_UNITS = re.compile(
    r"(?:\b(?:hartrees?|ha\b|kcal|kJ|meV|rydbergs?|ry\b|a\.u\.|per[ _-]+(?:atom|mol(?:ecule)?))"
    r"|eV\s*(?:/|[·*]\s*|[ _-]+)(?:atom|mol|Å|angstrom)|/\s*(?:atom|mol)|\batomic units?\b)", re.I)
_FENCE = re.compile(r"\x60{3}(?:json|text|python)?\s*(.*?)\s*\x60{3}", re.S | re.I)


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate_key")
    return obj


def _number(value):
    if isinstance(value, str):
        match = _VALUE.fullmatch(value.strip().replace("−", "-"))
        if not match:
            raise ValueError("wrong_units" if _BAD_UNITS.search(value) else "invalid_number")
        value = match[1].replace(",", "")
    elif type(value) not in (int, float):
        raise ValueError("invalid_number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("nonfinite")
    return value


def _object(obj, strict=False):
    if not isinstance(obj, dict):
        raise ValueError("invalid_energy_schema")
    if strict and set(obj) == {"energy_eV"} and type(obj["energy_eV"]) in (float, int):
        return _number(obj["energy_eV"]), "strict"
    energies = []
    for key, value in obj.items():
        if re.fullmatch(_LABEL, key.strip(), re.I):
            energies.append(value)
        elif key.lower() in ("unit", "units"):
            if not isinstance(value, str) or value.strip().lower() != "ev":
                raise ValueError("wrong_units")
        else:
            raise ValueError("invalid_energy_schema")
    if len(energies) != 1:
        raise ValueError("ambiguous" if energies else "invalid_energy_schema")
    return _number(energies[0]), "json_variant"


def _check_context(text):
    """Ignore molecule size and method names, but never guess among competing values."""
    if re.search(r"\b(?:example|placeholder|cannot|unable|not|instead|invalid|refuse|dummy|hypothetical)\b", text, re.I):
        raise ValueError("uncertain_context")
    residual = re.sub(r"\b(?:MD22|6-31G(?:\(d\))?|\d+[\s-]+atoms?)\b", "", text, flags=re.I)
    if re.search(r"\d|[\[\]]", residual):
        raise ValueError("ambiguous")


def _parse_text(raw):
    text = raw.strip()
    if not text:
        raise ValueError("empty_content")
    if text.startswith("{") and text.endswith("}"):
        try:
            return _object(json.loads(text, object_pairs_hook=_unique_object), strict=True)
        except json.JSONDecodeError:
            pass
    # Remove complete thinking blocks only. A missing closing tag is unsafe.
    clean = re.sub(r"\A<think>.*?</think>", "", text, count=1, flags=re.S | re.I).strip()
    if re.search(r"</?think\b", clean, re.I) or not clean:
        raise ValueError("no_final_answer")
    wrapped = clean != text
    clean = clean.replace("−", "-").replace("：", ":").strip("\ufeff \t\r\n")
    if _BAD_UNITS.search(clean):
        raise ValueError("wrong_units")
    # Common LaTeX and quoted-key formats in otherwise plain text.
    clean = re.sub(r"\\(?:text|mathrm)\{\s*eV\s*\}", "eV", clean, flags=re.I)
    clean = clean.replace(r"\,", " ").replace(r"\ ", " ")
    if clean.count("{") > 1 or clean.count("}") > 1:
        raise ValueError("ambiguous")
    # Accept one self-contained JSON answer, including Markdown and prose wrappers.
    obj_match = re.search(r"\{[^{}]*\}", clean)
    if obj_match and not re.search(r"\\boxed\s*\{", clean):
        before, after = clean[:obj_match.start()], clean[obj_match.end():]
        _check_context(before + " " + after)
        payload = obj_match[0]
        try:
            obj = json.loads(payload, object_pairs_hook=_unique_object)
        except json.JSONDecodeError:
            # Relax only flat, single-field objects. Never evaluate generated code.
            match = re.fullmatch(
                rf"""\{{\s*(?P<q>['"]?)(?P<key>{_LABEL})(?P=q)\s*:\s*"""
                rf"""(?P<s>['"]?)(?P<val>{_NUMBER}(?:\s*eV)?)(?P=s)\s*,?\s*\}}""",
                payload, re.I)
            if not match:
                raise ValueError("malformed_json")
            obj = {match["key"]:match["val"]}
        energy, method = _object(obj)
        if _FENCE.fullmatch(clean):
            method = "fenced_json"
        elif before or after:
            method = "embedded_json"
        elif wrapped:
            method = "wrapped_json"
        return energy, method

    fence = _FENCE.fullmatch(clean)
    if fence:
        clean = fence[1].strip()
    # Only accept a full scalar or an explicit answer. Never pick a random number
    # from an explanation, a coordinate, a range, or a list of alternatives.
    clean = re.sub(r"(?<!\w)\*\*([^*\n]+)\*\*(?!\w)", r"\1", clean).strip()
    prefix, _, last = clean.rpartition("\n")
    if prefix:
        _check_context(prefix)
    last = last.strip()
    if last.startswith("\x60") and last.endswith("\x60"):
        last = last[1:-1].strip()
    last = re.sub(r"^final answer\s*:\s*(?=[a-z])", "", last, flags=re.I)
    last = re.sub(rf"""^(['"])({_LABEL})\1(?=\s*[:=])""", r"\2", last, flags=re.I)
    label = _LABELED.fullmatch(last)
    if prefix and not label and not last.startswith(r"\boxed{"):
        raise ValueError("non_json")
    scalar = (label[1] if label else last).strip().removesuffix(".").strip()
    if scalar.startswith("$") and scalar.endswith("$") and len(scalar) > 1:
        scalar = scalar[1:-1].strip()
    if scalar.startswith(r"\(") and scalar.endswith(r"\)"):
        scalar = scalar[2:-2].strip()
    boxed = re.fullmatch(r"\\boxed\{([^{}]+)\}(?:\s*eV)?", scalar, re.I)
    if boxed:
        scalar = boxed[1].strip()
    if len(scalar) >= 2 and scalar[0] == scalar[-1] and scalar[0] in "'\"\x60":
        scalar = scalar[1:-1].strip()
    if re.fullmatch(r"[+-]?(?:NaN|inf(?:inity)?)", scalar, re.I):
        raise ValueError("nonfinite")
    if not _VALUE.fullmatch(scalar):
        if len(re.findall(r"[0-9]+", scalar)) > 1:
            raise ValueError("ambiguous")
        raise ValueError("non_json")
    method = ("fenced_text" if fence else "boxed" if boxed else "final_answer" if prefix
              else "labeled" if label else "number")
    return _number(scalar), method


def parse_prediction(text, finished):
    """Reject incomplete generations even if the numeric prefix happens to parse."""
    if not finished:
        return None, "finish_length"
    try:
        return _parse_text(text)
    except (OverflowError, RecursionError, TypeError):
        return None, "invalid_number"
    except ValueError as error:
        return None, str(error) if str(error).isidentifier() else "invalid_number"


def pearson_r(x, y):
    """Pearson correlation, or JSON null if either sample has no variance."""
    if len(x) < 2:
        return None
    vectors = []
    for values in (x, y):
        values = np.asarray(values, dtype=np.float64)
        if np.all(values == values[0]):
            return None
        # Remove a large common energy offset before averaging. Scale first
        # for extreme outputs to avoid overflow in subtraction and norms.
        if np.max(np.abs(values)) > 1e150:
            values = values / np.max(np.abs(values))
        shifted = values - values[0]
        shifted /= np.max(np.abs(shifted))
        centered = shifted - shifted.mean()
        vectors.append(centered / np.linalg.norm(centered))
    return float(np.clip(np.dot(*vectors), -1.0, 1.0))


def summarize(task, records):
    """Measure errors in total eV. Every attempted request counts toward validity."""
    pairs = [(row["reference_eV"], row["prediction_eV"]) for row in records
             if row["prediction_eV"] is not None]
    count = len(records)
    mae = rmse = pcc = None
    if pairs:
        reference, predicted = np.asarray(pairs, dtype=np.float64).T
        errors = np.abs(predicted - reference)
        scale = float(errors.max())
        scaled = errors / scale if scale else errors
        mae = scale * float(scaled.mean())
        rmse = scale * math.sqrt(float(np.mean(scaled ** 2)))
        pcc = pearson_r(reference, predicted)
    return {
        "Task": task,
        "RMSE (eV)": rmse,
        "MAE (eV)": mae,
        "Output Validity (%)": 100 * len(pairs) / count if count else None,
        "PCC": pcc,
        "Valid": len(pairs),
        "Answered": count,
        "Pending": 0,
    }

def structured_answer(text):
    """Prefer a complete energy object over numbers in the explanation."""
    clean = re.sub(r"\A\s*<think>.*?</think>", "", text, flags=re.S | re.I)
    if re.search(r"</?think\b", clean, re.I):
        return None, "no_final_answer"
    # Nested objects, incomplete braces, or extra fields must not leak a number.
    objects = re.findall(r"\{[^{}]*\}", clean)
    if not objects or len(objects) != clean.count("{") or len(objects) != clean.count("}"):
        return None, "invalid_structure"
    outside = re.sub(r"\{[^{}]*\}", " ", clean)
    if re.search(r"\b(?:example|placeholder|dummy|hypothetical|invalid|cannot|unable|instead)\b", outside, re.I):
        return None, "uncertain_context"
    if re.search(r"\b(?:hartrees?|ha|kcal|kj|mev|rydbergs?)\b|eV\s*/\s*(?:atom|mol)", outside, re.I):
        return None, "wrong_units"
    values = []
    for obj in objects:
        val, status = parse_prediction(obj, True)
        if val is None:
            return None, status
        values.append(val)
    # Charge, multiplicity, box lengths and method names are not answer candidates.
    for match in re.finditer(rf"(?<![\w.])({_NUMBER})\s*eV\b", outside.replace("−", "-"), re.I):
        values.append(float(match[1].replace(",", "")))
    for line in outside.splitlines():
        val, _ = parse_prediction(line.strip(), True)
        if val is not None:
            values.append(val)
    if len(set(values)) != 1:
        return None, "ambiguous"
    return values[0], "embedded_energy_json"


def explicit_energy(text):
    """Accept a single scalar in prose or a complete energy_eV display equation."""
    clean = text.strip().replace("−", "-").replace("**", "")
    if _BAD_UNITS.search(clean) or re.search(
            r"(?i)\b(?:not|cannot|uncertain|example|placeholder|invalid|either|or|between|range|per|binding|kinetic|difference|change|refuse|unknown)\b|[<>]", clean):
        return None, "uncertain_context"
    display = re.fullmatch(
        r"(?P<head>[^{}]*?)\\\[\s*\\text\{energy\}_\{\\text\{eV\}\}\s*=\s*"
        rf"(?P<num>{_NUMBER})\s*\\\](?P<tail>[^{{}}]*)", clean, re.I)
    if display:
        context = display["head"] + " " + display["tail"]
        kind = "latex_energy_eV"
        number = display["num"]
    else:
        prose = re.fullmatch(
            r"(?P<head>[^{}\n]*?\benergy\b[^{}\n]*?)\s+(?:is|of|equals|was|=)\s+"
            rf"(?:(?:approximately|about|around)\s+)?(?P<num>{_NUMBER})\s*"
            r"(?:eV|electron[- ]?volts?)\.?", clean, re.I)
        if not prose:
            return None, "non_json"
        context, number, kind = prose["head"], prose["num"], "prose_energy_eV"
    context = re.sub(r"MD22|(?:PBE\/)?6-31G\(d\)|\d+[- ]atoms?", "", context, flags=re.I)
    if re.search(r"\d|[+*/=]", context):
        return None, "ambiguous"
    value = float(number.replace(",", ""))
    return (value, kind) if math.isfinite(value) else (None, "nonfinite")


def extract(text, finish, recover=False, salvage=False):
    if finish == "length":
        # An unfinished scalar can be the prefix of a very different value.
        value, method = parse_prediction(text, True)
        if recover and method == "strict":
            return value, "recovered_length_json"
        if recover:
            # Complete answer surrounded by prose, possibly cut off after JSON.
            value, _ = structured_answer(text)
            if value is not None:
                return value, "recovered_length_json"
            # A comma terminates the scalar before a truncated coordinate array.
            # Only allow numeric coordinate data and no further energy fields.
            partial = re.fullmatch(
                r'(?P<prefix>[^{}]*)\{\s*"energy_eV"\s*:\s*'
                r'(?P<number>-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[Ee][+-]?\d+)?)'
                r'\s*,\s*"coordinates"\s*:\s*\[[\s"0-9eE.,+\[\]\-]*', text)
            if partial:
                completed = partial['prefix'] + '{"energy_eV":' + partial['number'] + '}'
                value, _ = structured_answer(completed)
                if value is not None:
                    return value, "recovered_before_coordinates"
        if salvage:
            # A long constant decimal tail is only a sensitivity estimate.
            match = re.fullmatch(r'[^{}]*\{\s*"energy_eV"\s*:\s*(-?\d+\.\d*?0{32,})\s*', text)
            if match and '<think' not in text.lower():
                val, _ = structured_answer(text.rstrip() + "}")
                if val is not None:
                    return val, "estimated_truncated_decimal"
        return None, "finish_length"
    if finish != "stop":
        return None, "unknown_finish"
    value, method = parse_prediction(text, True)
    if value is not None:
        return value, method
    scalar, kind = explicit_energy(text)
    if scalar is not None:
        return scalar, kind
    if "{" in text:
        return structured_answer(text)
    # Allow emphasis around the key and the number in Markdown answers.
    if "**" in text:
        clean = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", text)
        value, kind = parse_prediction(clean, True)
        if value is not None:
            return value, "markdown_" + kind
    return None, method


def score(path, out, recover, salvage):
    task = path.name.removesuffix("_raw.jsonl")
    records, seen = [], set()
    with path.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            row = json.loads(line)
            if (row["dataset"] != task or row["id"] in seen
                    or not math.isfinite(row["reference_eV"])):
                raise ValueError(f"{path}:{n} invalid task, duplicate ID or invalid reference")
            seen.add(row["id"])
            value, status = extract(row["content"], row["finish_reason"], recover, salvage)
            record = {key: row[key] for key in ("id", "frame", "dataset", "prompt", "natoms",
                                                "reference_eV", "finish_reason")}
            records.append(dict(record, prediction_eV=value, status=status, raw_line=n, error_eV=None if value is None else value - row["reference_eV"]))
    if not records:
        raise ValueError(f"Empty archive: {path}")
    with (out / f"{task}_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    with (out / f"{task}_audit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(task, dict(Counter(r["status"] for r in records)))
    metrics = summarize(task, records)
    metrics["Recovered length"] = sum(r["status"] in ("recovered_length_json", "recovered_before_coordinates") for r in records)
    metrics["Estimated truncated"] = sum(r["status"] == "estimated_truncated_decimal" for r in records)
    print(metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--recover-complete-json", action=argparse.BooleanOptionalAction, default=True,
                        help="Recover complete energy values before truncated prose or coordinates")
    parser.add_argument("--estimate-truncated", action=argparse.BooleanOptionalAction, default=True, help="Exploratory only: accept a single unfinished energy_eV decimal ending in 32+ zeros")
    args = parser.parse_args()
    source = args.directory
    files = [source] if source.is_file() and source.name.endswith("_raw.jsonl") else sorted(source.glob("*_raw.jsonl"))
    if not files:
        parser.error("No *_raw.jsonl files. Old prediction files lack generated text.")
    out = files[0].parent / ("scored" + ("_recovered" if args.recover_complete_json else "") + ("_estimated" if args.estimate_truncated else ""))
    out.mkdir(exist_ok=True)
    metrics = [score(path, out, args.recover_complete_json, args.estimate_truncated) for path in files]
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    print(out / "metrics.csv")


if __name__ == "__main__":
    main()
