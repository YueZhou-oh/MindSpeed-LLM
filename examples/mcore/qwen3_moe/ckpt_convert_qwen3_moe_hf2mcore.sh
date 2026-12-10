# 修改 ascend-toolkit 路径
export CUDA_DEVICE_MAX_CONNECTIONS=1
source /dpc-zhouy/usr/local/Ascend/ascend-toolkit/set_env.sh

python convert_ckpt_v2.py \
    --load-model-type hf \
    --save-model-type mg \
    --target-tensor-parallel-size 2 \
    --target-pipeline-parallel-size 1 \
    --target-expert-parallel-size 16 \
    --expert-tensor-parallel-size 1 \
    --load-dir /ai4s-a800/zhouy/ckpts/hf-ckpts/SciOWL-Instruct-30B-A3B \
    --save-dir /ai4s-a800/zhouy/ckpts/SciOWL-Instruct-30B-A3B-tmp \
    --moe-grouped-gemm \
    --model-type-hf qwen3-moe