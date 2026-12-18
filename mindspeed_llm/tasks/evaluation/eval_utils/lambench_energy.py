"""Energy answer parsing and regression metrics shared with the energy_v1 benchmark."""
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
