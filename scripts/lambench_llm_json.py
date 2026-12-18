#!/usr/bin/env python3
"""Energy-only LLM evaluation on LAMBench molecular datasets. Requires Python 3.9+ and NumPy.
Run from the directory containing AIMD_chig, MD22, ANI. Only run and models contact the API.
  python lambench_llm_json.py inspect llm_runs/demo --provider sciowl --model sciowl
  python lambench_llm_json.py build --root . --out pilot --n 6
  python lambench_llm_json.py run pilot --provider sciowl --model sciowl --thinking-mode template-false --tokens 1024 --preflight --limit 1
  python lambench_llm_json.py run pilot --provider DeepSeek-V4-Pro --model DeepSeek-V4-Pro --thinking-mode thinking-false --tokens 1024 --preflight --retry-invalid --limit 0
  python lambench_llm_json.py score pilot --provider DeepSeek-V4-Pro --model DeepSeek-V4-Pro --format csv
Use --n 0 for all frames, --all-prompts for a paired wording study (6x cost).
Use a new output directory for each different dataset or prompt design.
Score existing energy_v1 responses offline. Use score --format table or --format csv
to pool all prompt variants within each task. Each request ID contributes once.
CSV mode also saves <model>_metrics.csv in the run directory, replacing prior scores.
CSV mode writes pcc/<model>/all_samples.csv with valid pairs. Matplotlib draws
all_samples.png and all_samples.pdf plus one scatterplot per task. No subsampling.
Use --no-plot to skip figures or --plot to add them to table or JSONL scoring.
RMSE and MAE use total energy in eV. PCC is Pearson r over valid pairs only.
Output Validity is 100 * valid / answered. Pending requests are listed separately.
Use --format jsonl for the full task, prompt and combined statistics.
Top-level metrics include safely recovered eV answers. strict_only uses exact JSON.
Both valid rates use answered requests as denominator. The last record per ID wins.
Use run --retry-invalid to replace null or incomplete predictions.
Use --preflight to try the shortest pending prompt once before sending the rest.
Combine it with --limit 1 for a single test. A valid test result counts toward the run.
The custom metrics below do not implement LAMBench's normalized leaderboard score.
usage:
# download lambench and put in --root ./
pdata="llm_runs/demo2"
python lambench_llm_json.py build --root . --out "${pdata}" --n 3 --seed 42

models=(
    "DeepSeek-V4.1-Flash-1017"
    "DeepSeek-V4-Pro"
    "Kimi-K3.1-Pro"
    "Qwen4-35B-A3B"
    "GLM-5.3"
)

failed=0
for model in "${models[@]}"; do
    case "$model" in
        DeepSeek*)
            mode="thinking-false"
            tokens=1024
            workers=2
            timeout=600
            ;;
        sciowl*)
            mode="template-false"
            tokens=4096
            workers=4
            timeout=600
            ;;
        Kimi*)
            mode="thinking-false"
            tokens=2048
            workers=1
            timeout=900
            ;;
        Qwen*)
            mode="template-false"
            tokens=1024
            workers=4
            timeout=300
            ;;
        GLM*)
            mode="low"
            tokens=8192
            workers=4
            timeout=300
            ;;
        *)
            echo "No settings for $model, skipping" >&2
            failed=1
            continue
            ;;
    esac

    echo "Running $model with $mode, tokens=$tokens, workers=$workers, timeout=${timeout}s"

    if ! python -u lambench_llm_json.py run "${pdata}" \
        --provider "$model" \
        --model "$model" \
        --workers "$workers" \
        --tokens "$tokens" \
        --timeout "$timeout" \
        --retries 0 \
        --thinking-mode "$mode" \
        --limit 0 \
        --retry-invalid \
        --preflight
    then
        echo "$model failed, skipping scoring" >&2
        failed=1
        continue
    fi

    if ! python lambench_llm_json.py score "${pdata}" \
        --provider "$model" \
        --model "$model" \
        --format csv
    then
        echo "Scoring failed for $model" >&2
        failed=1
    fi
done
"""


import argparse, csv, hashlib, io, itertools, json, math, random, re, sys, time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from http.client import HTTPException
from pathlib import Path
from urllib import request, error
import numpy as np

# Keep populated keys in a private copy only. Local vLLM and PCL use separate keys.
SCIOWL_BASE_URL = "http://10.1.0.148:8005/v1/"
SCIOWL_API_KEY = "EMPTY"  # Placeholder for a local server started without --api-key.
PCL_BASE_URL = "https://llmapi.pcl.ac.cn/v1/"
PCL_API_KEY=""
PCL_ALIASES = ("DeepSeek-V4.1-Flash-1017", "DeepSeek-V4-Pro", "Qwen4-35B-A3B", "Kimi-K3.1-Pro", "GLM-5.3")

PROVIDERS = {"sciowl": (SCIOWL_BASE_URL, "SCIOWL_API_KEY")}
PROVIDERS.update({name: (PCL_BASE_URL, "PCL_API_KEY") for name in PCL_ALIASES})


def api_key(provider):
    keys = {"SCIOWL_API_KEY": SCIOWL_API_KEY, "PCL_API_KEY": PCL_API_KEY}
    return keys[PROVIDERS[provider][1]].strip()

# All variants have identical targets and share an invariant system instruction.
TASKS = {"AIMD_chig": "Chignolin protein conformation",
         "MD22": "molecular dynamics snapshot",
         "ANI": "small organic molecule"}
PROMPTS = [
    "Estimate the total potential energy of this {system}.",
    "What is the potential energy of the entire {system} at these coordinates?",
    "Give a single-point energy prediction for the following {system}.",
    "For this {system}, report the total energy at the supplied geometry in eV.",
    "Using the XYZ geometry below, predict one potential energy for the whole {system}.",
    "Evaluate this {system} at fixed coordinates. What total potential energy do you obtain?",
]
SYSTEM = """Estimate the PBE/6-31G(d) single-point total potential energy of the entire isolated system in eV. Keep the coordinates fixed. No relaxation, periodic boundaries, per-atom normalization, or thermal corrections. Coordinates are in angstroms. Charge is in elementary charge units. Multiplicity is 2S+1.
Return only a JSON object with exactly one key, "energy_eV", whose value is a finite JSON number. No units in the value, comments, or Markdown."""

def endpoint(base, route):
    return base.strip().rstrip("/") + "/" + route.lstrip("/")

def check_key(provider):
    if not api_key(provider):
        raise SystemExit(f"Set {PROVIDERS[provider][1]} near the top of lambench_llm_json.py.")

def http_message(exc, req, provider, model=None):
    # Keep credentials and raw response bodies out of logs.
    raw = exc.read(8192).decode("utf-8", "replace")
    try:
        obj = json.loads(raw)
        detail = obj.get("error",obj)
        if isinstance(detail,dict):
            detail = detail.get("message") or detail.get("detail") or detail.get("code")
    except (ValueError, AttributeError):
        detail = raw if "<html" not in raw.lower() else None
    text = f"HTTP {exc.code} on {req.get_method()} {req.full_url}"
    if model:
        text += f" (model={model})"
    if isinstance(detail, str) and detail.strip():
        safe = detail.replace(api_key(provider), "[redacted]")
        text += " — " + " ".join(safe.split())[:350]
    if exc.code == 404 and model:
        text += f"\nCheck the chat route and exact deployed model ID. Try: python lambench_llm_json.py models --provider {provider}"
    return text

def models(a):
    check_key(a.provider)
    url = endpoint(PROVIDERS[a.provider][0], "models")
    req = request.Request(url, headers={"Authorization":"Bearer "+api_key(a.provider)})
    try:
        with request.urlopen(req, timeout=30) as resp:
            data = json.load(resp)
        for row in data["data"]:
            print(row["id"])
    except error.HTTPError as exc:
        raise SystemExit(http_message(exc,req,a.provider)) from None
    except (OSError,HTTPException,ValueError,TypeError,KeyError) as exc:
        raise SystemExit(f"Cannot read model list from {url} ({type(exc).__name__}). Check the gateway configuration.") from None

def write_row(f, x):
    f.write(json.dumps(x, allow_nan=False, ensure_ascii=False) + "\n")

def rows(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def load_set(d, ds):
    def load(name):
        return np.load(d/(name+".npy"), mmap_mode="r", allow_pickle=False)
    e = load("energy").reshape(-1)
    n = len(e)
    xyz = load("coord").reshape(n, -1, 3)
    names = np.array((d.parent/"type_map.raw").read_text().split())
    if (d/"real_atom_types.npy").exists():
        types = load("real_atom_types").reshape(n, -1)
    else:
        types = np.broadcast_to(np.loadtxt(d.parent/"type.raw", dtype=int).reshape(-1), xyz.shape[:2])
    if types.shape != xyz.shape[:2] or not np.issubdtype(types.dtype, np.integer):
        raise ValueError(f"Bad type array at {d}")
    if (d/"fparam.npy").exists():
        pars = load("fparam").reshape(n, 2)
        origin = "fparam"
    else:
        # Only for the published LAMBench molecular subsets.
        pars = np.tile([-2 if ds == "AIMD_chig" else 0, 1], (n, 1))
        origin = "paper_default"
        print(f"Missing fparam at {d}. Using published charge and multiplicity {pars[0]}.")
    for i in range(n):
        valid = types[i] != -1
        ids = types[i, valid]
        if not len(ids) or ids.min() < 0 or ids.max() >= len(names):
            raise ValueError(f"Invalid element index at {d} frame {i}")
        pos = xyz[i, valid]
        q, m = map(int, pars[i])
        if not np.array_equal([q,m], pars[i]) or m < 1:
            raise ValueError(f"Invalid charge/multiplicity at {d} frame {i}: {pars[i]}")
        if not all(np.isfinite(v).all() for v in (e[i], pos)):
            raise ValueError(f"Nonfinite data at {d} frame {i}")
        yield i, names[ids], pos, q, m, float(e[i]), origin

def build(a):
    if a.n < 0:
        raise ValueError("--n must be nonnegative")
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out/"requests.jsonl").open("w", encoding="utf8") as req, (a.out/"references.jsonl").open("w", encoding="utf8") as ref:
        for di, (ds, desc) in enumerate(TASKS.items()):
            paths = sorted((a.root/ds).rglob("set.*/coord.npy"))
            if not paths:
                raise FileNotFoundError(f"No set.*/coord.npy under {a.root/ds}")
            # Sample uniformly over frames, even when subdirectories differ in size.
            pool = []
            for file in paths:
                n = np.load(file.parent/"energy.npy", mmap_mode="r").size
                pool.extend((file.parent, i) for i in range(n))
            if not pool:
                raise ValueError(f"Empty dataset {ds}")
            rng = random.Random(a.seed + di)
            rng.shuffle(pool)
            chosen = {item:k for k,item in enumerate(pool[:a.n or None])}
            count = 0
            for file in paths:
                d = file.parent
                if not any(path == d for path, i in chosen):
                    continue
                for i, symbols, xyz, q, m, energy, origin in load_set(d,ds):
                    if (d,i) not in chosen:
                        continue
                    k = chosen[d,i]
                    key = f"{d.relative_to(a.root).as_posix()}/{i}"
                    structure = f"{len(symbols)}\ncharge={q} multiplicity={m} units=angstrom pbc=false\n"
                    structure += "\n".join(f"{s} {x:.8f} {y:.8f} {z:.8f}" for s,(x,y,z) in zip(symbols,xyz))
                    write_row(ref, dict(frame=key, dataset=ds, param_source=origin,
                                        energy_eV=energy))
                    variants = range(len(PROMPTS)) if a.all_prompts else [k%len(PROMPTS)]
                    for t in variants:
                        user = PROMPTS[t].format(system=desc)+"\n\nXYZ\n"+structure
                        msgs = [dict(role="system",content=SYSTEM),dict(role="user",content=user)]
                        write_row(req,dict(task="energy_v1", id=f"{key}/p{t}", frame=key, dataset=ds, prompt=t,
                                           natoms=len(symbols), messages=msgs))
                        count += 1
            print(f"{ds}: {len(chosen)} frames, {count} requests")
    print("Preview requests.jsonl before calling an API. Keep references.jsonl private.")

def target(a):
    base, env = PROVIDERS[a.provider]
    name = a.provider
    tag = hashlib.sha256((base+"|"+a.model).encode()).hexdigest()[:12]
    path = a.out/f"energy-responses-{name}-{tag}.jsonl"
    # The hash includes the endpoint and model, keeping local and PCL runs separate.
    if not path.exists():
        for legacy in ("sciowl", "SCIOWL"):
            candidate = a.out/f"energy-responses-{legacy}-{tag}.jsonl"
            if candidate.exists():
                path = candidate
                break
    return base, env, path

def mode_for(provider, model, requested="auto"):
    """Choose a backend-specific control for the PCL gateway."""
    name = model.lower().split("/")[-1]
    glm53 = name.startswith(("glm-5.3", "glm-53"))
    if glm53 and requested not in ("auto", "low", "default"):
        raise SystemExit("GLM-5.3 requires reasoning. Use --thinking-mode low.")
    if requested != "auto":
        return requested
    if glm53:
        return "low"
    if name.startswith("deepseek"):
        return "disabled"
    if name.startswith("qwen"):
        return "enable-false"
    return "default"

def request_body(r, provider, model, tokens, mode, output_format="prompt"):
    # Apply at inference so that energy_v1 directories need no rebuild.
    messages = [dict(m) for m in r["messages"]]
    instruction = ('Answer directly with exactly one JSON object containing only '
                   'the numeric key "energy_eV". No explanation, steps, analysis, '
                   'thinking tags, or code fences.')
    if messages and messages[0]["role"] == "system":
        messages[0]["content"] += "\n" + instruction
    else:
        messages.insert(0, dict(role="system",content=instruction))
    body = dict(model=model, messages=messages, max_tokens=tokens)
    if output_format == "json_object":
        body["response_format"] = {"type": "json_object"}
    elif output_format == "json_schema":
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "energy_prediction", "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"energy_eV": {"type": "number"}},
                    "required": ["energy_eV"], "additionalProperties": False,
                },
            },
        }
    if mode == "low":
        body["reasoning_effort"] = "low"
    elif mode == "effort-none":
        body["reasoning_effort"] = "none"
    elif mode == "thinking-false":
        body["chat_template_kwargs"] = {"thinking": False}
    elif mode == "disabled":
        body["thinking"] = {"type":"disabled"}
    elif mode in ("enable-false", "enable-true"):
        body["enable_thinking"] = mode == "enable-true"
    elif mode in ("template-false", "template-true"):
        body["chat_template_kwargs"] = {"enable_thinking":mode == "template-true"}
    return body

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
_RECOVERED = {"json_variant", "fenced_json", "fenced_text", "embedded_json",
              "number", "labeled", "boxed", "text_block", "final_answer", "wrapped_json"}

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

def parse_energy(row):
    """Return (energy in eV, parse method) or (None, rejection reason)."""
    finish = row.get("finish", row.get("finish_reason"))
    if finish != "stop":
        return None, "finish_" + str(finish)
    value = row.get("content")
    if value is None:
        status = row.get("status")
        return None, status if isinstance(status, str) and status not in ("", "valid") else "null_content"
    try:
        if isinstance(value, list):
            # Only concatenate visible text parts, never reasoning blocks.
            parts = [p.get("text") for p in value if isinstance(p, dict)
                     and p.get("type") in ("text", "output_text")]
            if not parts or not all(isinstance(v, str) for v in parts):
                return None, "invalid_content"
            energy, _ = _parse_text("\n".join(parts))
            return energy, "text_block"
        if isinstance(value, dict):
            return _object(value)
        if isinstance(value, str):
            energy, method = _parse_text(value)
            # New JSONL logs store normalized JSON. Preserve original compliance.
            saved = row.get("parse_method")
            if method == "strict" and isinstance(saved, str) and saved in _RECOVERED:
                method = saved
            return energy, method
        return _number(value), "number"
    except (OverflowError, RecursionError, TypeError, AttributeError):
        return None, "invalid_number"
    except ValueError as exc:
        return None, str(exc) if str(exc).isidentifier() else "invalid_number"

def validate(ans):
    energy, method = parse_energy(ans)
    if energy is None:
        raise ValueError(method)
    return energy

def valid_answer(ans):
    return parse_energy(ans)[0] is not None

def diagnostic(row):
    energy, method = parse_energy(row)
    return "valid" if energy is not None else method

def format_diagnostic(text):
    """Explain a JSON syntax failure without revealing the rejected message."""
    try:
        json.loads(text)
    except json.JSONDecodeError as exc:
        clean = text.strip()
        if clean.startswith("```"):
            kind = "markdown_fence"
        elif clean.startswith("<"):
            kind = "leading_markup"
        elif exc.msg == "Extra data":
            kind = "extra_text_or_multiple_values"
        elif clean.startswith(("{", "[")):
            kind = "malformed_json"
        elif "{" in clean:
            kind = "prefix_before_object"
        else:
            kind = "other_non_json"
        return dict(kind=kind, error=exc.msg, line=exc.lineno, column=exc.colno)
    return {}

def usage_summary(row):
    usage = row.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens", usage.get("reasoning_tokens", "unreported"))
    return (f'budget={row.get("token_budget","unknown")} '
            f'prompt={usage.get("prompt_tokens","unreported")} '
            f'completion={usage.get("completion_tokens","unreported")} '
            f'reasoning_tokens={reasoning}')

def inspect_run(a):
    from collections import Counter
    _, _, path = target(a)
    print(f"Response file: {path}")
    latest = {r["id"]:r for r in rows(path)} if path.exists() else {}
    counts = Counter()
    summaries = Counter()
    for r in inputs(a.out):
        old = latest.get(r["id"])
        if old is None:
            counts["unanswered"] += 1
            continue
        energy, method = parse_energy(old)
        state = "valid_" + method if energy is not None else method
        counts[state] += 1
        summaries[(state, usage_summary(old))] += 1
    print("Latest per request ID:", dict(counts))
    for (state, summary), n in summaries.most_common(10):
        print(f"{n} x {state} {summary}")
    print("For older logs, unknown budget means that the request limit was not recorded.")
    print("Invalid saved results are skipped unless run includes --retry-invalid.")

def predict(r, provider, model, base, tokens, timeout, retries, mode, output_format):
    """Send one request. The parent saves only a validated answer and metadata."""
    body = request_body(r, provider, model, tokens, mode, output_format)
    req = request.Request(endpoint(base,"chat/completions"), data=json.dumps(body).encode(),
                          headers={"Content-Type":"application/json",
                                   "Authorization":"Bearer "+api_key(provider)})
    started = time.monotonic()
    for attempt in range(retries + 1):
        delay = min(60, 2**(attempt+1)) + random.random()
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                data = json.load(resp)
            c = data["choices"][0]
            result = dict(id=r["id"], model=data.get("model",model),
                          content=c["message"].get("content"), finish=c.get("finish_reason"),
                          usage=data.get("usage") or {}, attempts=attempt+1,
                          thinking_mode=mode, token_budget=tokens)
            msg = c["message"]
            text = msg.get("content")
            energy, method = parse_energy(result)
            result.update(status="valid" if energy is not None else method,
                          elapsed_s=round(time.monotonic()-started,2),
                          content_type=type(text).__name__,
                          content_chars=len(text) if isinstance(text,str) else None,
                          reasoning_field_present=bool(msg.get("reasoning_content") or msg.get("reasoning")))
            result["output_format"] = output_format
            if result["status"] == "non_json" and isinstance(text, str):
                result["json_error"] = format_diagnostic(text)
            # Never write provider reasoning fields, free text, or partial answers.
            if energy is None:
                result["content"] = None
            else:
                result["parse_method"] = method
                result["content"] = json.dumps({"energy_eV": energy}, allow_nan=False)
            return result
        except error.HTTPError as exc:
            reason = f"HTTP {exc.code}"
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(http_message(exc, req, provider, model)) from None
            retry_after = exc.headers.get("Retry-After", "")
            if retry_after.isdigit():
                delay = max(delay, int(retry_after))
        except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            reason = type(exc).__name__
        if attempt < retries:
            print(f'{r["id"]} {reason}, retry {attempt+1}/{retries} in {delay:.1f}s', flush=True)
            time.sleep(delay)
    return dict(id=r["id"], error=reason, attempts=retries+1)

def inputs(folder):
    for r in rows(folder/"requests.jsonl"):
        if r.get("task") != "energy_v1":
            raise SystemExit("Incompatible prompts. Rebuild with 'build' in a new output directory.")
        yield r

def run(a):
    base, env, path = target(a)
    mode = mode_for(a.provider, a.model, a.thinking_mode)
    if a.tokens is None:
        a.tokens = 4096 if mode == "low" or a.model.lower().startswith("kimi-k3") else 256
    if min(a.workers,a.tokens,a.timeout) < 1 or min(a.limit,a.retries) < 0:
        raise SystemExit("Use positive workers, tokens and timeout, and nonnegative limit and retries.")
    print(f"Reading requests and checking cached answers in {path}", flush=True)
    latest = {r["id"]:r for r in rows(path)} if path.exists() else {}
    valid_ids = {key for key, row in latest.items() if valid_answer(row)}
    cached_invalid = len(latest) - len(valid_ids)
    done = valid_ids if a.retry_invalid else latest.keys()
    print(f"Cached IDs: {len(latest)}, invalid: {cached_invalid}, retry-invalid: {a.retry_invalid}",flush=True)
    if cached_invalid and not a.retry_invalid:
        print("Use --retry-invalid to retry previously saved failures. --tokens alone does not retry them.",flush=True)
    by_ds = {ds:[] for ds in TASKS}
    selected = set(a.sample_id or [])
    missing = selected.copy()
    for r in inputs(a.out):
        if selected and r["id"] not in selected:
            continue
        missing.discard(r["id"])
        if r["id"] not in done:
            by_ds[r["dataset"]].append(r)
    if missing:
        raise SystemExit("Unknown sample IDs: " + ", ".join(sorted(missing)))
    pending = [r for group in itertools.zip_longest(*by_ds.values()) for r in group if r]
    if a.retry_invalid:
        pending.sort(key=lambda r: r["id"] not in latest)
    if a.preflight and pending:
        # Keep the original dataset order for the rest of the batch. The first
        # request is a real sample, selected without consulting the references.
        first = min(range(len(pending)), key=lambda i: sum(
            len(m["content"]) for m in pending[i]["messages"]))
        pending.insert(0, pending.pop(first))
    pending = pending[:a.limit or None]
    total = len(pending)
    if not total:
        print("No pending requests.")
        return
    check_key(a.provider)
    print(f"POST {endpoint(base, 'chat/completions')}  model={a.model}", flush=True)
    example = request_body(pending[0], a.provider, a.model, a.tokens, mode, a.output_format)
    print("Requested settings:",json.dumps({k:v for k,v in example.items() if k!="messages"}),flush=True)
    started = time.monotonic()
    workers = min(a.workers, total)
    print(f"{total} pending, {workers} worker processes, output {path}", flush=True)
    checking = a.preflight
    if checking:
        print(f'Preflight {pending[0]["id"]}: one request, timeout={a.timeout}s, no retries. '
              'Remaining requests wait for a valid energy.', flush=True)
    queue = iter(pending)
    invalid = failed = completed = 0
    active = set()
    fatal = None
    with path.open("a",encoding="utf8") as f, ProcessPoolExecutor(max_workers=workers) as pool:
        while True:
            while fatal is None and len(active) < (1 if checking else workers):
                r = next(queue, None)
                if r is None:
                    break
                active.add(pool.submit(predict, r, a.provider, a.model, base,
                                       a.tokens, a.timeout, 0 if checking else a.retries,
                                       mode, a.output_format))
            if not active:
                break
            finished, active = wait(active, timeout=15, return_when=FIRST_COMPLETED)
            if not finished:
                print(f"Waiting for {len(active)} requests, {completed}/{total} completed, "
                      f"{time.monotonic()-started:.0f}s elapsed", flush=True)
            for future in finished:
                try:
                    result = future.result()
                except RuntimeError as exc:
                    fatal = exc
                    continue
                completed += 1
                if "error" in result:
                    failed += 1
                    status = "pending: " + result["error"]
                else:
                    write_row(f, result)
                    f.flush()
                    status = (f'finish={result["finish"]} {usage_summary(result)} '
                              f'content_type={result["content_type"]} content_chars={result["content_chars"]} '
                              f'reasoning_field_present={result["reasoning_field_present"]} '
                              f'elapsed={result["elapsed_s"]}s')
                    if result["content"] is None:
                        invalid += 1
                        status += " INVALID " + result["status"]
                        if "json_error" in result:
                            status += " " + json.dumps(result["json_error"])
                    else:
                        status += " parse=" + result["parse_method"] + " " + result["content"]
                print(f'{completed}/{total} {result["id"]} {status}',flush=True)
                if checking:
                    checking = False
                    if "error" in result or result.get("content") is None:
                        cause = result.get("error") or result["status"]
                        hint = ""
                        if cause == "finish_length":
                            hint = " Check the reasoning control or increase --tokens."
                        elif cause == "TimeoutError":
                            hint = " Check gateway latency and --timeout."
                        fatal = RuntimeError(f"Preflight failed ({cause}). No other requests sent."
                                             + hint + " Retry with --retry-invalid --preflight.")
                    else:
                        print("Preflight passed. Saved one valid energy.", flush=True)
    if invalid:
        print(f"{invalid} invalid answers. Check finish and token usage, then use --retry-invalid.")
    if fatal is not None:
        raise SystemExit(str(fatal))
    if failed:
        raise SystemExit(f"{failed} failed requests. Run again to retry pending IDs.")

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

def energy_metrics(valid):
    """Compute metrics only on accepted answers. Undefined metrics serialize as null."""
    if not valid:
        return dict(energy_MAE_eV=None, energy_MAE_eV_atom=None,
                    energy_RMSE_eV=None, energy_RMSE_eV_atom=None,
                    energy_pearson_r_atom=None, energy_pearson_r=None)
    ref, pred, natoms = np.asarray(valid, dtype=np.float64).T
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.abs(pred - ref)
        epa = e / natoms
        def aggregate(x, rms=False):
            scale = x.max()
            if not np.isfinite(scale):
                return None
            if not scale:
                return 0.0
            normalized = x / scale
            mean = np.sqrt(np.mean(normalized**2)) if rms else np.mean(normalized)
            return float(scale * mean)
        return dict(energy_MAE_eV=aggregate(e), energy_MAE_eV_atom=aggregate(epa),
                    energy_RMSE_eV=aggregate(e, True), energy_RMSE_eV_atom=aggregate(epa, True),
                    energy_pearson_r_atom=pearson_r(ref/natoms, pred/natoms),
                    energy_pearson_r=pearson_r(ref, pred))

def metrics_path(folder, model):
    """Keep simple model IDs intact and prevent paths or collisions for namespaced IDs."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", model).strip(".") or "model"
    if safe != model or len(safe) > 180:
        digest = hashlib.sha256(model.encode()).hexdigest()[:12]
        safe = f"{safe[:180]}-{digest}"
    return folder / f"{safe}_metrics.csv"

def task_summary(results, csv_path=None):
    """Render one pooled row per dataset. Keep CSV numbers at full precision."""
    header = ("Task", "RMSE (eV)", "MAE (eV)", "Output Validity (%)", "PCC",
              "Valid", "Answered", "Pending")
    data = []
    for task in dict.fromkeys([*TASKS, *results]):
        if task not in results:
            continue
        s = results[task]
        pct = 100 * s["valid_rate"] if s["valid_rate"] is not None else None
        data.append((task, s["energy_RMSE_eV"], s["energy_MAE_eV"], pct,
                     s["energy_pearson_r"], s["valid"], s["answered"], s["pending"]))
    if csv_path is not None:
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(data)
        report = buffer.getvalue()
        csv_path.write_text(report, encoding="utf-8")
        print(f"Saved metrics to {csv_path}", file=sys.stderr)
        sys.stdout.write(report)
        return
    specs = ("", ".7g", ".7g", ".2f", ".5f", "d", "d", "d")
    lines = [header] + [tuple("N/A" if value is None else format(value, spec)
                              for value, spec in zip(row, specs)) for row in data]
    widths = [max(map(len, column)) for column in zip(*lines)]
    for line in lines:
        print("  ".join(value.rjust(width) if i else value.ljust(width)
                        for i, (value, width) in enumerate(zip(line, widths))))

def plot_pcc(folder, model, results, points):
    """Plot each accepted request once, using the same pairs as the numerical scores."""
    stem = metrics_path(folder, model).name.removesuffix("_metrics.csv")
    out = folder / "pcc" / stem
    out.mkdir(parents=True, exist_ok=True)
    with (out / "all_samples.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "request_id", "reference_eV", "prediction_eV"))
        writer.writerows(points)
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.ticker import MaxNLocator, ScalarFormatter
    except ImportError:
        print(f"Saved pairs to {out / 'all_samples.csv'}. Install matplotlib and repeat "
              "score to render the scatterplots.", file=sys.stderr)
        return

    ink, muted = "#17334C", "#4C667B"
    styles = {"AIMD_chig": ("#007F79", "o"), "MD22": ("#CF591D", "^"), "ANI": ("#4856AD", "s")}
    tasks = [t for t in TASKS if t in results]
    tasks.extend(t for t in results if t not in tasks)
    by_task = {task: [] for task in tasks}
    for task, _, x, y in points:
        by_task[task].append((x, y))

    def label(value):
        return "N/A" if value is None else f"{value:+.4f}"

    def scatter(selected, name, pooled):
        pairs = [pair for task in selected for pair in by_task[task]]
        n = len(pairs)
        planned = sum(results[t]["planned"] for t in selected)
        r = pearson_r(*zip(*pairs)) if n >= 2 else None
        fig = Figure(figsize=(9.4, 6.6), facecolor="white")
        FigureCanvasAgg(fig)
        title = "All samples" if pooled else selected[0]
        fig.text(.065, .915, title, color=ink, size=19, weight="bold")
        fig.text(.065, .86, model, color=muted, size=11)
        prefix = "Pooled PCC" if pooled else "PCC"
        fig.text(.955, .915, f"{prefix} = {label(r)}", ha="right",
                 color=ink, size=15, weight="bold")
        fig.text(.955, .86, f"{n:,} valid pairs / {planned:,} requests",
                 ha="right", color=muted, size=10)
        if not n:
            fig.text(.5, .48, "No valid prediction pairs", ha="center", color=muted, size=15)
        else:
            ax = fig.add_axes([.14, .162, .813, .56 if pooled else .63])
            ax.set_xlabel("Reference energy (eV)", color=ink, labelpad=10, fontsize=12)
            ax.set_ylabel("Predicted energy (eV)", color=ink, labelpad=10, fontsize=12)
            ax.tick_params(colors=muted, labelsize=10, length=0, pad=7)
            ax.set_axisbelow(True)
            ax.grid(color="#DFE7EC", lw=.8)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(MaxNLocator(nbins=5))
                axis.set_major_formatter(ScalarFormatter(useOffset=False))
            for task in selected:
                arr = np.asarray(by_task[task], dtype=float).reshape(-1, 2)
                color, marker = styles.get(task, (ink, "D"))
                task_r = results[task]["energy_pearson_r"]
                description = f"{task}   n={len(arr)}   r={label(task_r)}"
                ax.scatter(arr[:, 0], arr[:, 1], s=67 if n<100 else 23 if n<1500 else 10,
                           marker=marker, color=color, edgecolors="white" if n<1500 else "none",
                           linewidths=.75 if n<100 else .3, alpha=.85 if n<100 else .55,
                           label=description, rasterized=n>3000, zorder=3)
            # Independent limits preserve the spread even when predictions have a large bias.
            ax.margins(x=.07, y=.12)
            if r is not None:
                # Use the observed data range for the least-squares fit. No jitter or resampling.
                x, y = np.asarray(pairs, dtype=float).T
                dx = x - x.mean()
                dy = y - y.mean()
                dx /= np.max(np.abs(dx))
                scale = np.max(np.abs(dy))
                slope = np.dot(dx, dy/scale) / np.dot(dx, dx)
                line_y = y.mean() + scale * (slope * np.array([dx.min(), dx.max()]))
                ax.plot([x.min(), x.max()], line_y, "--", color=muted, lw=1.4, zorder=1)
                caption = "Dashed line shows the least-squares fit across all plotted pairs."
            elif n == 1:
                caption = "One valid pair. PCC requires at least two."
            else:
                caption = "PCC is undefined because one or both energies are constant."
            if pooled:
                fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.51, .798),
                           ncol=min(3, len(selected)), frameon=False, fontsize=9.5,
                           handletextpad=.2, columnspacing=1.3, labelcolor=ink)
            fig.text(.53, .036, caption, ha="center", color=muted, size=9)
        for extension in ("png", "pdf"):
            fig.savefig(out / f"{name}.{extension}", dpi=260, bbox_inches="tight", pad_inches=.24)
        fig.clear()

    scatter(tasks, "all_samples", True)
    for task in tasks:
        task_name = re.sub(r"[^A-Za-z0-9_-]+", "_", task)
        scatter([task], f"{task_name}_PCC", False)
    print(f"Saved scatterplots and paired values to {out}", file=sys.stderr)


def score(a):
    from collections import Counter, defaultdict
    output_format = getattr(a, "format", "auto")
    if output_format == "auto":
        output_format = "table" if sys.stdout.isatty() else "jsonl"
    detailed = output_format == "jsonl"
    make_plots = getattr(a, "plot", None)
    if make_plots is None:
        make_plots = output_format == "csv"
    _, _, file = target(a)
    refs = {r["frame"]:r for r in rows(a.out/"references.jsonl")}
    preds = {r["id"]:r for r in rows(file)} if file.exists() else {}
    groups = defaultdict(list)
    points = []
    task_names = set()
    for r in inputs(a.out):
        p = preds.get(r["id"])
        energy, method = parse_energy(p) if p is not None else (None, None)
        v = None if energy is None else (refs[r["frame"]]["energy_eV"], energy, r["natoms"])
        if make_plots and v is not None:
            points.append((r["dataset"], r["id"], v[0], v[1]))
        sample = (method, v)
        task_names.add(r["dataset"])
        groups[r["dataset"]].append(sample)
        if detailed:
            groups[r["dataset"] + f'/p{r["prompt"]}'].append(sample)
            groups["overall"].append(sample)
    results = {}
    for tag in sorted(groups, key=lambda name: (name == "overall", name)):
        samples = groups[tag]
        methods = Counter(m for m, v in samples if v is not None)
        reasons = Counter(m for m, v in samples if m is not None and v is None)
        valid = [v for _, v in samples if v is not None]
        strict = [v for m, v in samples if m == "strict" and v is not None]
        n = len(valid) + sum(reasons.values())
        s = dict(group=tag, planned=len(samples), answered=n, pending=len(samples)-n,
                 valid=len(valid), valid_rate=len(valid)/n if n else None,
                 strict_valid=len(strict), strict_valid_rate=len(strict)/n if n else None,
                 recovered=len(valid)-len(strict), invalid=n-len(valid),
                 parse_methods=dict(methods), invalid_reasons=dict(reasons))
        s.update(energy_metrics(valid))
        if detailed:
            s["strict_only"] = energy_metrics(strict)
            print(json.dumps(s, allow_nan=False))
        if tag in task_names:
            results[tag] = s
    if not detailed:
        csv_path = metrics_path(a.out, a.model) if output_format == "csv" else None
        task_summary(results, csv_path)
    if make_plots:
        plot_pcc(a.out, a.model, results, points)

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=parser.add_subparsers(dest="action",required=True)
    listing=sub.add_parser("models",help="List model IDs via GET /models if supported.")
    listing.add_argument("--provider",choices=PROVIDERS,default="sciowl")
    b=sub.add_parser("build")
    b.add_argument("--root",type=Path,default=Path("."))
    b.add_argument("--out",type=Path,required=True)
    b.add_argument("--seed",type=int,default=42)
    b.add_argument("--n",type=int,default=6,help="Frames per dataset. 0 for all.")
    b.add_argument("--all-prompts",action="store_true")
    for name in ("run","score","inspect"):
        p=sub.add_parser(name)
        p.add_argument("out",type=Path)
        p.add_argument("--provider",choices=PROVIDERS,required=True)
        p.add_argument("--model",required=True)
        if name=="score":
            p.add_argument("--plot",action=argparse.BooleanOptionalAction, default=None,
                           help="Plot all paired samples together and per task (PNG, PDF and paired CSV). Enabled by default for csv.")
            p.add_argument("--format", choices=("auto","table","csv","jsonl"), default="auto",
                           help="table or csv pools prompts by task. Output Validity = valid / answered. "
                                "csv also saves <model>_metrics.csv in the run directory. "
                                "jsonl includes per-prompt and combined metrics. "
                                "Default is table in a terminal, jsonl when piped or redirected.")
        if name=="run":
            p.add_argument("--limit",type=int,default=3,help="New requests, 0 for all pending.")
            p.add_argument("--workers",type=int,default=1,help="Concurrent API processes. 1 is sequential.")
            p.add_argument("--tokens",type=int,help="Completion budget including reasoning. Default 4096 for low effort and Kimi K3, otherwise 256.")
            p.add_argument("--thinking-mode",choices=("auto","low","disabled","enable-false","enable-true","template-false","template-true","thinking-false","effort-none","default"),default="auto",
                           help="template-false sets chat_template_kwargs.enable_thinking=false. "
                                "thinking-false sets chat_template_kwargs.thinking=false. "
                                "effort-none sets reasoning_effort=none. low requests low effort.")
            p.add_argument("--preflight",action="store_true",
                           help="Send the shortest pending prompt once, without retries. "
                                "Stop before the rest on an error or invalid answer. Counts toward --limit.")
            p.add_argument("--output-format",choices=("prompt","json_object","json_schema"),default="prompt",
                           help="Gateway response_format. prompt omits the field. json_schema requests one numeric energy_eV.")
            p.add_argument("--sample-id",action="append",help="Restrict to an exact request ID. Repeat to select multiple IDs.")
            p.add_argument("--retry-invalid",action="store_true",help="Include previously invalid and truncated answers. Keep valid predictions.")
            p.add_argument("--timeout",type=int,default=300,help="Socket timeout in seconds.")
            p.add_argument("--retries",type=int,default=3,help="Retries after transient API errors.")
    a=parser.parse_args()
    if a.action == "run":
        print(f"Starting {Path(__file__).resolve()} with {a.out}", flush=True)
    {"build":build,"run":run,"score":score,"models":models,"inspect":inspect_run}[a.action](a)

if __name__=="__main__":
    main()
