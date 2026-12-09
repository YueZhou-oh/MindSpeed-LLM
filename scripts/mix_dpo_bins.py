#!/usr/bin/env python3

"""Build an approximately 20B-token final SFT mixture.

`fraction` is the fraction retained from that source, not its weight in the
final mixture. `start` controls where sampling begins:

* an integer is an absolute document index, e.g. ``start=100_000``;
* a float in [0, 1) is a relative point, e.g. ``start=0.25`` starts at 25%.

Each source is sampled as a circular window. If the requested window reaches
the end of a dataset, it continues from document 0. The selected document IDs
are shuffled before all sources are globally interleaved. The same IDs are
always applied to input_ids, attention_mask, and labels.
"""

import math
import os
from dataclasses import dataclass
from typing import Union

import numpy as np
import torch

import sys
sys.path.append("/dpc-zhouy/zhouy/MindSpeed-LLM")
from megatron.core.datasets.indexed_dataset import (
    IndexedDataset,
    IndexedDatasetBuilder,
    get_bin_path,
    get_idx_path,
)


# DATA_ROOT = "/dpc-zhouy/zhouy/instructft_data"
DATA_ROOT = "/ai4s-a800/zhouy/dpo-data/bin_4K"


@dataclass(frozen=True)
class Source:
    name: str
    fraction: float
    start: Union[int, float]
    base: str
    original_tokens: int



# SOURCES = [
#     # FLAN family: 25% of the final mixture. The pre-built 5M FLAN mixture is
#     # deliberately excluded.
#     Source("matterchat_tool",       0.2, 0, f"{DATA_ROOT}/matterchat_train_tool_4k/000_records/train",       606_821_497),
#     Source("nemotron_interactive",       1.000000000, 0, f"{DATA_ROOT}/nemotron_tool_4k/000_interactive_agent/train",       552_952_745),
#     Source("nemotron_tool_calling",    1.0, 0, f"{DATA_ROOT}/nemotron_tool_4k/002_tool_calling/train", 877_228_115),
#     Source("nemotron_chat",   0.6, 0.18, "/dpc-zhouy/zhouy/instructft_data/nemotron_bin_4K/chat/chat",                 53_952_947),
#     Source("nemotron_code",   0.2, 0.58, "/dpc-zhouy/zhouy/instructft_data/nemotron_bin_4K/code/code_v1.1",        1_855_900_337),
#     Source("nemotron_math",   0.1, 0.58, "/dpc-zhouy/zhouy/instructft_data/nemotron_bin_4K/math/math_v1.1",        7_846_816_315),
#     Source("nemotron_science",  0.2, 0.58, "/dpc-zhouy/zhouy/instructft_data/nemotron_bin_4K/science/science",       1_247_599_518),
# ]

SOURCES = [
    Source(name, 1.0, 0, f"{DATA_ROOT}/{name}/train/{name}", 0)
    for name in ("dolci", "helpsteer3", "tulu", "openr1", "orca", "ultrafeedback")
]

# DPO pairs:                623,437
# Chosen input tokens:      444,808,045
# Rejected input tokens:    398,508,806
# Total stored input tokens:    843,316,851
# Mean tokens per pair:     1,352.7

OUTPUT_PREFIX = f"{DATA_ROOT}/mixed_dpo_1209"
TARGET_ESTIMATED_TOKENS = 3_000_000_000
SEED = 42

KEYS = [
    "chosen_input_ids",
    "chosen_labels",
    "rejected_input_ids",
    "rejected_labels",
]

def indexed_prefix(base, key):
    return f"{base}_packed_{key}_document"


def resolve_start(start, available, name):
    """Convert an absolute index or relative point into a document index."""
    if isinstance(start, bool):
        raise TypeError(f"{name}: start must be an int or float, not bool")

    if isinstance(start, int):
        if not 0 <= start < available:
            raise ValueError(
                f"{name}: absolute start {start:,} is outside "
                f"[0, {available - 1:,}]"
            )
        return start

    if isinstance(start, float):
        if not 0.0 <= start < 1.0:
            raise ValueError(f"{name}: relative start must be in [0, 1)")
        return min(int(math.floor(start * available)), available - 1)

    raise TypeError(f"{name}: start must be an int or float")


def circular_indices(available, count, start_index):
    """Select `count` unique indices, wrapping once at the dataset boundary."""
    if not 0 <= count <= available:
        raise ValueError(
            f"count must be in [0, {available:,}], received {count:,}"
        )
    return (start_index + np.arange(count, dtype=np.int64)) % available


def main():
    if not SOURCES:
        raise ValueError("SOURCES cannot be empty")

    names = [source.name for source in SOURCES]
    if len(names) != len(set(names)):
        raise ValueError("Every source name must be unique")

    for source in SOURCES:
        if not 0.0 <= source.fraction <= 1.0:
            raise ValueError(
                f"{source.name}: fraction must be in [0, 1], "
                f"received {source.fraction}"
            )

    os.makedirs(os.path.dirname(OUTPUT_PREFIX), exist_ok=True)

    # Refuse to overwrite an existing mixture.
    for key in KEYS:
        prefix = indexed_prefix(OUTPUT_PREFIX, key)
        if os.path.exists(get_bin_path(prefix)) or os.path.exists(get_idx_path(prefix)):
            raise FileExistsError(f"Output already exists: {prefix}")

    datasets = []
    counts = []
    selected_indices = []
    estimated_tokens = 0.0
    rng = np.random.default_rng(SEED)

    for source in SOURCES:
        group = {
            key: IndexedDataset(indexed_prefix(source.base, key), multimodal=False)
            for key in KEYS
        }

        lengths = {key: len(dataset) for key, dataset in group.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"{source.name}: unaligned datasets: {lengths}")

        available = lengths["chosen_input_ids"]
        if available == 0:
            raise ValueError(f"{source.name}: source dataset is empty")

        count = int(round(available * source.fraction))
        start_index = resolve_start(source.start, available, source.name)
        indices = circular_indices(available, count, start_index)
        rng.shuffle(indices)

        datasets.append(group)
        counts.append(count)
        selected_indices.append(indices)
        estimated_tokens += source.original_tokens * source.fraction

        print(
            f"{source.name:22s} available={available:>11,} "
            f"fraction={source.fraction:>9.6f} "
            f"start={start_index:>11,} selected={count:>10,}"
        )

    total_samples = sum(counts)
    if total_samples == 0:
        raise ValueError("The configured fractions select zero documents")

    print(f"Total selected documents: {total_samples:,}")
    # print(f"Estimated stored tokens: {estimated_tokens:,.0f}")
    # if not math.isclose(
    #     estimated_tokens,
    #     TARGET_ESTIMATED_TOKENS,
    #     rel_tol=1e-4,
    # ):
    #     raise ValueError(
    #         f"Estimated mixture has {estimated_tokens:,.0f} tokens; expected "
    #         f"approximately {TARGET_ESTIMATED_TOKENS:,}"
    #     )

    # Preserve the dtype of each indexed field.
    builders = {}
    for key in KEYS:
        reference_dtype = datasets[0][key].index.dtype

        for source, group in zip(SOURCES, datasets):
            if group[key].index.dtype != reference_dtype:
                raise TypeError(
                    f"{source.name}: inconsistent dtype for {key}: "
                    f"{group[key].index.dtype} != {reference_dtype}"
                )

        output = indexed_prefix(OUTPUT_PREFIX, key)
        builders[key] = IndexedDatasetBuilder(
            get_bin_path(output),
            dtype=reference_dtype,
            multimodal=False,
        )

    # Globally interleave sources. This is important because MindSpeed performs
    # train/validation/test splitting on contiguous document ranges.
    source_dtype = np.min_scalar_type(len(SOURCES) - 1)
    source_schedule = np.concatenate([
        np.full(count, source_id, dtype=source_dtype)
        for source_id, count in enumerate(counts)
        if count > 0
    ])
    rng.shuffle(source_schedule)

    source_positions = np.zeros(len(SOURCES), dtype=np.int64)

    for output_id, source_id_value in enumerate(source_schedule):
        source_id = int(source_id_value)
        position = source_positions[source_id]
        document_id = int(selected_indices[source_id][position])
        source_positions[source_id] += 1

        for key in KEYS:
            item = datasets[source_id][key][document_id]
            tensor = torch.from_numpy(np.asarray(item).copy())
            builders[key].add_item(tensor)
            builders[key].end_document()

        if (output_id + 1) % 100_000 == 0:
            print(f"Written {output_id + 1:,}/{total_samples:,}")

    for key, builder in builders.items():
        output = indexed_prefix(OUTPUT_PREFIX, key)
        builder.finalize(get_idx_path(output))

    print(f"Finished: {OUTPUT_PREFIX}")
    print(f'Training DATA_PATH="{OUTPUT_PREFIX}"')


    chosen = IndexedDataset(f"{OUTPUT_PREFIX}_packed_chosen_input_ids_document", multimodal=False)
    rejected = IndexedDataset(f"{OUTPUT_PREFIX}_packed_rejected_input_ids_document", multimodal=False)

    assert len(chosen) == len(rejected) == 623_437
    chosen_tokens = int(chosen.sequence_lengths.sum(dtype="int64"))
    rejected_tokens = int(rejected.sequence_lengths.sum(dtype="int64"))
    total = chosen_tokens + rejected_tokens

    print(f"DPO pairs:                {len(chosen):,}")
    print(f"Chosen input tokens:      {chosen_tokens:,}")
    print(f"Rejected input tokens:    {rejected_tokens:,}")
    print(f"Total stored input tokens:{total:>15,}")
    print(f"Mean tokens per pair:     {total / len(chosen):,.1f}")


if __name__ == "__main__":
    main()
