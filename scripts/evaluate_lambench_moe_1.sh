#!/usr/bin/env bash
# Run once per node. Set NODE_RANK=0 on the first node and NODE_RANK=1 on the second.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Use the same Ascend installation as evaluate_common_sense_moe_1.sh when available.
if [[ ${SETUP_ASCEND:-1} == 1 ]]; then
    if [[ -f /dpc-zhouy/zhouy/miniconda3/bin/activate ]]; then
        source /dpc-zhouy/zhouy/miniconda3/bin/activate
        conda activate "${CONDA_ENV_NAME:-py311}"
    fi
    for component in ascend-toolkit cann nnal/atb; do
        setup="${ASCEND_ROOT:-/dpc-zhouy/usr/local/Ascend}/$component/set_env.sh"
        if [[ -f "$setup" ]]; then
            source "$setup"
        fi
    done
fi
set -u
export CUDA_DEVICE_MAX_CONNECTIONS=1
MODEL_NAME=${MODEL_NAME:-SciLLM-base-30B-A3B}
TOKENIZER_PATH=${TOKENIZER_PATH:-/dpc-zhouy/zhouy/ckpts/Qwen3-30B-A3B}
CHECKPOINT=${CHECKPOINT:-/dpc-zhouy/zhouy/ckpts/$MODEL_NAME}
DATA_ROOT=${DATA_ROOT:-evaluate_data}
TASKS=("$@")
if (( ${#TASKS[@]} == 0 )); then
    TASKS=(AIMD_chig MD22 ANI)
fi

NNODES=${NNODES:-2}
NODE_RANK=${NODE_RANK:-0}
NPUS_PER_NODE=${NPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-10.1.0.230}
MASTER_PORT=${MASTER_PORT:-6001}
TP=${TP:-1}
PP=${PP:-1}
EP=${EP:-16}
CP=1
SEQ_LENGTH=${SEQ_LENGTH:-16384}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-128}
BATCH_SIZE=${BATCH_SIZE:-1}
if (( NODE_RANK < 0 || NODE_RANK >= NNODES || EP <= 0 || TP <= 0 || PP <= 0 ||
      NNODES * NPUS_PER_NODE % (TP * PP * EP) != 0 )); then
    echo "Check NODE_RANK and parallel sizes. The default EP=16 needs 16 devices." >&2
    exit 2
fi
if [[ ! -r "$CHECKPOINT/latest_checkpointed_iteration.txt" || ! -d "$TOKENIZER_PATH" ]]; then
    echo "Set CHECKPOINT to a Megatron checkpoint root and TOKENIZER_PATH to the HF tokenizer." >&2
    exit 2
fi
ITERATION=$(tr -d '[:space:]' < "$CHECKPOINT/latest_checkpointed_iteration.txt")
OUTPUT_DIR=${OUTPUT_DIR:-logs/lambench/${MODEL_NAME}_iter_${ITERATION}}
mkdir -p "$OUTPUT_DIR"
LOG_FILE="$OUTPUT_DIR/rank${NODE_RANK}_$(date +%Y%m%d-%H%M%S).log"
EXTRA_ARGS=()
if [[ -n ${MAX_EVAL_SAMPLES:-} ]]; then
    EXTRA_ARGS+=(--max-eval-samples "$MAX_EVAL_SAMPLES")
fi
if [[ ${NO_CHAT_TEMPLATE:-0} == 1 ]]; then
    TASK_ARGS=(--task "${TASKS[@]}" --no-chat-template)
else
    TASK_ARGS=(--task chat --lambench-tasks "${TASKS[@]}")
fi
if [[ ${USE_KV_CACHE:-1} == 1 ]]; then
    EXTRA_ARGS+=(--use-kv-cache)
fi

echo "Tasks: ${TASKS[*]}  Results: $OUTPUT_DIR  Log: $LOG_FILE"
torchrun --nproc_per_node "$NPUS_PER_NODE" --nnodes "$NNODES" \
        --node_rank "$NODE_RANK" --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" \
        evaluation.py \
        --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
        --task-data-path "$DATA_ROOT" \
        "${TASK_ARGS[@]}" \
        --lambench-output-dir "$OUTPUT_DIR" \
        --evaluation-batch-size "$BATCH_SIZE" \
        "${EXTRA_ARGS[@]}" \
        --use-mcore-models \
        --tensor-model-parallel-size "$TP" \
        --expert-tensor-parallel-size 1 \
        --pipeline-model-parallel-size "$PP" \
        --expert-model-parallel-size "$EP" \
        --context-parallel-size "$CP" \
        --context-parallel-algo ulysses_cp_algo \
        --kv-channels 128 \
        --qk-layernorm \
        --norm-topk-prob \
        --tokenizer-name-or-path "$TOKENIZER_PATH" \
        --num-layers 48 \
        --hidden-size 2048 \
        --ffn-hidden-size 6144 \
        --num-attention-heads 32 \
        --tokenizer-type PretrainedFromHF \
        --make-vocab-size-divisible-by 1 \
        --padded-vocab-size 151936 \
        --rotary-base 1000000 \
        --untie-embeddings-and-output-weights \
        --disable-bias-linear \
        --position-embedding-type rope \
        --normalization RMSNorm \
        --norm-epsilon 1e-6 \
        --swiglu \
        --attention-softmax-in-fp32 \
        --no-gradient-accumulation-fusion \
        --group-query-attention \
        --num-query-groups 4 \
        --ckpt-format torch \
        --seq-length "$SEQ_LENGTH" \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        --max-position-embeddings 32768 \
        --load "$CHECKPOINT" \
        --use-fused-rotary-pos-emb \
        --use-rotary-position-embeddings \
        --attention-dropout 0.0 \
        --hidden-dropout 0.0 \
        --tokenizer-not-use-fast \
        --exit-on-missing-checkpoint \
        --no-masked-softmax-fusion \
        --micro-batch-size 1 \
        --no-load-rng \
        --no-load-optim \
        --seed 42 \
        --bf16 \
        --transformer-impl local \
        --num-experts 128 \
        --moe-router-topk 8 \
        --moe-router-load-balancing-type aux_loss \
        --moe-ffn-hidden-size 768 \
        --moe-grouped-gemm \
        --moe-permutation-async-comm \
        --moe-token-dispatcher-type alltoall \
        --moe-layer-freq -1 \
        --first-k-dense-replace -1 \
        --moe-aux-loss-coeff 0.001 \
        2>&1 | tee "$LOG_FILE"
