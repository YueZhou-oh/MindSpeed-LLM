#!/bin/bash
# cd /ai4s-a800/zhouy/MindSpeed-LLM/
# source /ai4s-a800/zhouy/miniconda3/bin/activate
# conda activate sciowl
# source /ai4s-a800/usr/local/Ascend/ascend-toolkit/set_env.sh
# source /ai4s-a800/usr/local/Ascend/cann/set_env.sh
# source /ai4s-a800/usr/local/Ascend/nnal/atb/set_env.sh

# XYZ_PRECISION=3 BATCH_SIZE=8 bash evaluate_lambench_moe.sh ANI

export CUDA_DEVICE_MAX_CONNECTIONS=1
export GLOO_SOCKET_IFNAME=enp66s0f1
MODEL_NAME=${MODEL_NAME:-SciOWL-Instruct-DPO-30B-A3B-ep8}
TOKENIZER_PATH=${TOKENIZER_PATH:-/ai4s-a800/zhouy/ckpts/Qwen3-30B-A3B}
CHECKPOINT=${CHECKPOINT:-/ai4s-a800/zhouy/ckpts/$MODEL_NAME}
DATA_ROOT=${DATA_ROOT:-evaluate_data}
TASKS=("$@")
if (( ${#TASKS[@]} == 0 )); then
    TASKS=(MD22 AIMD_chig ANI)
fi

XYZ_PRECISION=${XYZ_PRECISION:-3}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
NPUS_PER_NODE=${NPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6006}
TP=${TP:-1}
PP=${PP:-1}
EP=${EP:-8}
CP=1
SEQ_LENGTH=${SEQ_LENGTH:-8192}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-512}   
# 1024
BATCH_SIZE=${BATCH_SIZE:-1}
USE_KV_CACHE=${USE_KV_CACHE:-1}

TIMESTAMP=$(date '+%Y-%m-%d-%H-%M-%S')
ITERATION=$(tr -d '[:space:]' < "$CHECKPOINT/latest_checkpointed_iteration.txt")
OUTPUT_DIR=${OUTPUT_DIR:-logs_lambench/${MODEL_NAME}_iter_${ITERATION}_${TIMESTAMP}}
mkdir -p "$OUTPUT_DIR"
LOG_FILE="$OUTPUT_DIR/rank${NODE_RANK}_$(date +%Y%m%d-%H%M%S).log"
EXTRA_ARGS=()
if [[ -n ${MAX_EVAL_SAMPLES:-} ]]; then
    EXTRA_ARGS+=(--max-eval-samples "$MAX_EVAL_SAMPLES")
fi
if [[ ${NO_CHAT_TEMPLATE:-0} == 1 ]]; then
    EXTRA_ARGS+=(--no-chat-template)
fi
if [[ ${USE_KV_CACHE:-1} == 1 ]]; then
    EXTRA_ARGS+=(--use-kv-cache)
fi

echo "Tasks: ${TASKS[*]}  Batch Size:$BATCH_SIZE XYZ_PRECISION:$XYZ_PRECISION Results: $OUTPUT_DIR  Log: $LOG_FILE"
torchrun --nproc_per_node "$NPUS_PER_NODE" --nnodes "$NNODES" \
        --node_rank "$NODE_RANK" --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" \
        evaluation.py \
        --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
        --task-data-path "$DATA_ROOT" \
        --task "${TASKS[@]}" \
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
