#!/usr/bin/env bash
# Run in the activated Ascend/MCore environment, once on each allocated node.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${MS_REPO:?Set MS_REPO to your MindSpeed-LLM checkout}"
: "${TOKENIZER_PATH:?Set TOKENIZER_PATH to the tokenizer for the selected model}"
: "${DATA_ROOT:?Set DATA_ROOT to the Stage 1 indexed datasets directory}"
model=${1:?Usage: run_sciowl.sh dense|moe baseline|quick|comm|memory RUN_ID [options]}
mode=${2:?Missing collection mode}
run_id=${3:?Use the same run ID on every node}
shift 3
blend=(0.58 "$DATA_ROOT/c4_text_document" 0.10 "$DATA_ROOT/wiki_text_document"
       0.10 "$DATA_ROOT/stackexchange_text_document" 0.02 "$DATA_ROOT/bookcorpus_text_document"
       0.10 "$DATA_ROOT/arxiv_text_document" 0.10 "$DATA_ROOT/cc_2019_30_en_head_text_document")
exec python3 "$here/profile.py" run "$model" "$mode" --id "$run_id" \
    --repo "$MS_REPO" --tokenizer "$TOKENIZER_PATH" --data "${blend[@]}" \
    --out "${PROFILE_ROOT:-$PWD/sciowl-runs}" "$@"
