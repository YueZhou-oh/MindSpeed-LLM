sleep 7200
python analyze_sciowl.py --compare ../../profiling_dir_1215/moe_*rank-1level2 \
    --seq 4096 \
    --experts 128 \
    --topk 8 \
    --out ./moe_comparison_2n4node
