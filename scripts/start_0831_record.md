
# pretraining
- only contain english language, with high quality

## preprocess to bin

### Nemotron-Pretraining-Specialized-v1.2
- Distill other Instruct models
INFO:__main__:Language filter meta.language == 'en' or coding language: kept 574041888/574041888 samples (100.00%)
```
python preprocess_data.py \
    --input /dpc-zhouy/zhouy/post-training-data/Nemotron-Pretraining-Specialized-v1.2/Nemotron-Pretraining-Fact-Seeking \
    --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF \
    --handler-name GeneralPretrainHandler \
    --output-prefix /dpc-zhouy/zhouy/pretraining/fact_seeking \
    --json-keys text \
    --cache-dir /dpc-zhouy/cache \
    --n-subs 16 \
    --workers 16 \
    --log-interval 100000
```

INFO:__main__:Language filter meta.language == 'en' or coding language: kept 1506860/1506860 samples (100.00%)
```
python preprocess_data.py \
    --input /dpc-zhouy/zhouy/post-training-data/Nemotron-Pretraining-Specialized-v1.2/Nemotron-Pretraining-Generative \
    --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF \
    --handler-name GeneralPretrainHandler \
    --output-prefix /dpc-zhouy/zhouy/pretraining/generative \
    --json-keys text \
    --cache-dir /dpc-zhouy/cache \
    --n-subs 8 \
    --workers 8 \
    --log-interval 100000
```

INFO:__main__:Language filter meta.language == 'en' or coding language: kept 39016/39016 samples (100.00%)
```
python preprocess_data.py \
    --input /dpc-zhouy/zhouy/post-training-data/Nemotron-Pretraining-Specialized-v1.2/Nemotron-Pretraining-Moral-Scenarios \
    --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF \
    --handler-name GeneralPretrainHandler \
    --output-prefix /dpc-zhouy/zhouy/pretraining/moral \
    --json-keys text \
    --cache-dir /dpc-zhouy/cache \
    --n-subs 8 \
    --workers 8 \
    --log-interval 100000
```

INFO:__main__:Language filter meta.language == 'en' or coding language: kept 23926492/23926492 samples (100.00%)
```
python preprocess_data.py \
    --input /dpc-zhouy/zhouy/post-training-data/Nemotron-Pretraining-Specialized-v1.2/Nemotron-Pretraining-Multiple-Choice \
    --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF \
    --handler-name GeneralPretrainHandler \
    --output-prefix /dpc-zhouy/zhouy/pretraining/multi_choice \
    --json-keys text \
    --cache-dir /dpc-zhouy/cache \
    --n-subs 8 \
    --workers 8 \
    --log-interval 100000
```

### c4
40: memory bound, 700GB+ data in total
INFO:__main__:Language filter meta.language == 'en' or coding language: kept 352041468/352041468 samples (100.00%)
OOM issue
```
python preprocess_data.py \
    --input /dpc-zhouy/zhouy/redpajama/c4 \
    --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF \
    --handler-name GeneralPretrainHandler \
    --output-prefix /dpc-zhouy/zhouy/pretraining/c4 \
    --json-keys text \
    --cache-dir /dpc-zhouy/cache \
    --n-subs 4 \
    --workers 2 \
    --log-interval 100000
```

### github
163
``` shell
Generating train split: 30414 examples [00:01, 25354.13 examples/s]                                                                                                                 | 0/49 [00:00<?, ?files/s]
multiprocess.pool.RemoteTraceback:
"""
Traceback (most recent call last):
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/builder.py", line 1872, in _prepare_split_single
    for key, table in generator:
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/packaged_modules/json/json.py", line 265, in _generate_tables
    self._cast_table(pa_table, json_field_paths=json_field_paths),
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/packaged_modules/json/json.py", line 120, in _cast_table
    pa_table = table_cast(pa_table, self.info.features.arrow_schema)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/table.py", line 2272, in table_cast
    return cast_table_to_schema(table, schema)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/table.py", line 2223, in cast_table_to_schema
    arrays = [
             ^
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/table.py", line 2224, in <listcomp>
    cast_array_to_feature(
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/table.py", line 1795, in wrapper
    return pa.chunked_array([func(chunk, *args, **kwargs) for chunk in array.chunks])
                            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/table.py", line 1795, in <listcomp>
    return pa.chunked_array([func(chunk, *args, **kwargs) for chunk in array.chunks])
                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/table.py", line 2092, in cast_array_to_feature
    raise TypeError(f"Couldn't cast array of type\n{_short_str(array.type)}\nto\n{_short_str(feature)}")
TypeError: Couldn't cast array of type
struct<content_hash: string, timestamp: string, source: string, line_count: int64, max_line_length: int64, avg_line_length: double, alnum_prop: double, repo_name: string, id: string, size: string, binary: bool, copies: string, ref: string, path: string, mode: string, license: string, language: list<item: struct<name: string, bytes: string>>, symlink_target: string>
to
{'content_hash': Value('string'), 'timestamp': Value('string'), 'source': Value('string'), 'line_count': Value('int64'), 'max_line_length': Value('int64'), 'avg_line_length': Value('float64'), 'alnum_prop': Value('float64'), 'repo_name': Value('string'), 'id': Value('string'), 'size': Value('string'), 'binary': Value('bool'), 'copies': Value('string'), 'ref': Value('string'), 'path': Value('string'), 'mode': Value('string'), 'license': Value('string'), 'language': List({'name': Value('string'), 'bytes': Value('string')})}

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/multiprocess/pool.py", line 125, in worker
    result = (True, func(*args, **kwds))
                    ^^^^^^^^^^^^^^^^^^^
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/utils/py_utils.py", line 585, in _write_generator_to_queue
    for i, result in enumerate(func(**kwargs)):
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/builder.py", line 1922, in _prepare_split_single
    raise DatasetGenerationError("An error occurred while generating the dataset") from e
datasets.exceptions.DatasetGenerationError: An error occurred while generating the dataset
"""

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "/dpc-zhouy/zhouy/MindSpeed-LLM/preprocess_data.py", line 461, in <module>
    main()
  File "/dpc-zhouy/zhouy/MindSpeed-LLM/mindspeed_llm/training/utils.py", line 1150, in wrapper
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/dpc-zhouy/zhouy/MindSpeed-LLM/preprocess_data.py", line 401, in main
    raw_data = build_dataset(args)
               ^^^^^^^^^^^^^^^^^^^
  File "/dpc-zhouy/zhouy/MindSpeed-LLM/mindspeed_llm/tasks/preprocess/data_handler.py", line 1097, in build_dataset
    raw_datasets = load_dataset(
                   ^^^^^^^^^^^^^
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/load.py", line 1708, in load_dataset
    builder_instance.download_and_prepare(
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/builder.py", line 884, in download_and_prepare
    self._download_and_prepare(
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/builder.py", line 947, in _download_and_prepare
    self._prepare_split(split_generator, **prepare_split_kwargs)
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/builder.py", line 1776, in _prepare_split
    for job_id, done, content in iflatmap_unordered(
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/utils/py_utils.py", line 624, in iflatmap_unordered
    [async_result.get(timeout=0.05) for async_result in async_results]
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/datasets/utils/py_utils.py", line 624, in <listcomp>
    [async_result.get(timeout=0.05) for async_result in async_results]
     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/dpc-zhouy/zhouy/miniconda3/envs/py311/lib/python3.11/site-packages/multiprocess/pool.py", line 774, in get
    raise self._value
datasets.exceptions.DatasetGenerationError: An error occurred while generating the dataset
[ERROR] 2026-08-31-11:53:15 (PID:1633325, Device:-1, RankID:-1) ERR99999 UNKNOWN applicaiton exception
sys:1: DeprecationWarning: builtin type swigvarlink has no __module__ attribute
```

``` shell
python preprocess_data.py \
    --input /dpc-zhouy/zhouy/redpajama/github \
    --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF \
    --handler-name GeneralPretrainHandler \
    --output-prefix /dpc-zhouy/zhouy/pretraining/github \
    --json-keys text \
    --cache-dir /dpc-zhouy/cache \
    --n-subs 16 \
    --workers 8 \
    --log-interval 100000
```

### arxiv
164
```
head -n 1 arxiv_024de5df-1b7f-447c-8c3a-51407d8d6732.jsonl
python preprocess_data.py \
    --input /dpc-zhouy/zhouy/redpajama/arxiv \
    --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF \
    --handler-name GeneralPretrainHandler \
    --output-prefix /dpc-zhouy/zhouy/pretraining/arxiv \
    --json-keys text \
    --cache-dir /dpc-zhouy/cache \
    --n-subs 16 \
    --workers 8 \
    --log-interval 100000
```

### stackexchange
31
INFO:__main__:Language filter meta.language == 'en' or coding language: kept 29034114/29825086 samples (97.35%)
```
python preprocess_data.py \
    --input /dpc-zhouy/zhouy/redpajama/stackexchange \
    --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF \
    --handler-name GeneralPretrainHandler \
    --output-prefix /dpc-zhouy/zhouy/pretraining/stackexchange \
    --json-keys text \
    --cache-dir /dpc-zhouy/cache \
    --n-subs 128 \
    --workers 2 \
    --log-interval 100000
```

### common_crawl
质量分桶：将所有文档按困惑度得分排序，然后划分为三个等级：
- head（头部）：困惑度最低的文档，意味着它们与维基百科这类高质量语料最相似，质量评估为“高”。
- middle（中部）：困惑度中等的文档，质量评估为“中”。
- tail（尾部）：困惑度最高的文档，通常被认为质量较低或包含较多噪声。

```
mkdir cc_unzip/2019-30
zstd -d -r common_crawl/2019-30/ --output-dir-flat cc_unzip/2019-30

mkdir -p /dpc-zhouy/zhouy/redpajama/cc_unzip/2019-30-en-head
find /dpc-zhouy/zhouy/redpajama/cc_unzip/2019-30 \
    -maxdepth 1 \
    -type f \
    -name 'en_head_*' \
    -exec ln -sf {} /dpc-zhouy/zhouy/redpajama/cc_unzip/2019-30-en-head/ \;

mkdir -p /dpc-zhouy/zhouy/redpajama/cc_unzip/2020-05-en-head
find /dpc-zhouy/zhouy/redpajama/cc_unzip/2020-05 \
    -maxdepth 1 \
    -type f \
    -name 'en_head_*' \
    -exec ln -sf {} /dpc-zhouy/zhouy/redpajama/cc_unzip/2020-05-en-head/ \;

mkdir -p /dpc-zhouy/zhouy/redpajama/cc_unzip/2021-04-en-head
find /dpc-zhouy/zhouy/redpajama/cc_unzip/2021-04 \
    -maxdepth 1 \
    -type f \
    -name 'en_head_*' \
    -exec ln -sf {} /dpc-zhouy/zhouy/redpajama/cc_unzip/2021-04-en-head/ \;

mkdir -p /dpc-zhouy/zhouy/redpajama/cc_unzip/2022-05-en-head
find /dpc-zhouy/zhouy/redpajama/cc_unzip/2022-05 \
    -maxdepth 1 \
    -type f \
    -name 'en_head_*' \
    -exec ln -sf {} /dpc-zhouy/zhouy/redpajama/cc_unzip/2022-05-en-head/ \;

mkdir -p /dpc-zhouy/zhouy/redpajama/cc_unzip/2023-06-en-head
find /dpc-zhouy/zhouy/redpajama/cc_unzip/2023-06 \
    -maxdepth 1 \
    -type f \
    -name 'en_head_*' \
    -exec ln -sf {} /dpc-zhouy/zhouy/redpajama/cc_unzip/2023-06-en-head/ \;

- error with filter, meta is None, why

mkdir -p /dpc-zhouy/zhouy/redpajama/cc_unzip/2019-30-en-middle
find /dpc-zhouy/zhouy/redpajama/cc_unzip/2019-30 \
    -maxdepth 1 \
    -type f \
    -name 'en_middle_*' \
    -exec ln -sf {} /dpc-zhouy/zhouy/redpajama/cc_unzip/2019-30-en-middle/ \;

mkdir -p /dpc-zhouy/zhouy/redpajama/cc_unzip/2020-05-en-middle
find /dpc-zhouy/zhouy/redpajama/cc_unzip/2020-05 \
    -maxdepth 1 \
    -type f \
    -name 'en_middle_*' \
    -exec ln -sf {} /dpc-zhouy/zhouy/redpajama/cc_unzip/2020-05-en-middle/ \;

mkdir -p /dpc-zhouy/zhouy/redpajama/cc_unzip/2021-04-en-middle
find /dpc-zhouy/zhouy/redpajama/cc_unzip/2021-04 \
    -maxdepth 1 \
    -type f \
    -name 'en_middle_*' \
    -exec ln -sf {} /dpc-zhouy/zhouy/redpajama/cc_unzip/2021-04-en-middle/ \;

mkdir -p /dpc-zhouy/zhouy/redpajama/cc_unzip/2022-05-en-middle
find /dpc-zhouy/zhouy/redpajama/cc_unzip/2022-05 \
    -maxdepth 1 \
    -type f \
    -name 'en_middle_*' \
    -exec ln -sf {} /dpc-zhouy/zhouy/redpajama/cc_unzip/2022-05-en-middle/ \;

mkdir -p /dpc-zhouy/zhouy/redpajama/cc_unzip/2023-06-en-middle
find /dpc-zhouy/zhouy/redpajama/cc_unzip/2023-06 \
    -maxdepth 1 \
    -type f \
    -name 'en_middle_*' \
    -exec ln -sf {} /dpc-zhouy/zhouy/redpajama/cc_unzip/2023-06-en-middle/ \;


10.16.201.163
INFO:__main__:Language filter meta.language == 'en' or coding language: kept 38452888/38452888 samples (100.00%)
python preprocess_data.py --input /dpc-zhouy/zhouy/redpajama/cc_unzip/2019-30-en-head --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2019_30_en_head --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys text --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

10.16.201.201
INFO:__main__:Language filter meta.language == 'en' or coding language: kept 41614510/41614510 samples (100.00%)
python preprocess_data.py --input /dpc-zhouy/zhouy/redpajama/cc_unzip/2020-05-en-head --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2020_05_en_head --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys text --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

10.16.201.124
INFO:__main__:Language filter meta.language == 'en' or coding language: kept 41441797/41441797 samples (100.00%)
python preprocess_data.py --input /dpc-zhouy/zhouy/redpajama/cc_unzip/2021-04-en-head --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2021_04_en_head --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys text --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

10.16.201.18
INFO:__main__:Language filter meta.language == 'en' or coding language: kept 43925841/43925841 samples (100.00%)
python preprocess_data.py --input /dpc-zhouy/zhouy/redpajama/cc_unzip/2022-05-en-head --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2022_05_en_head --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys text --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

10.16.201.217
INFO:__main__:Language filter meta.language == 'en' or coding language: kept 53382410/53382410 samples (100.00%)
python preprocess_data.py --input /dpc-zhouy/zhouy/redpajama/cc_unzip/2023-06-en-head --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2023_06_en_head --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys text --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

% middle
10.16.201.163
Generating train split: 42632532 examples [02:50, 249826.09 examples/s]
python preprocess_data.py --input /dpc-zhouy/zhouy/redpajama/cc_unzip/2019-30-en-middle --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2019_30_en_middle --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys text --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

10.16.201.201
Generating train split: 49235982 examples [03:33, 230286.93 examples/s]  
python preprocess_data.py --input /dpc-zhouy/zhouy/redpajama/cc_unzip/2020-05-en-middle --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2020_05_en_middle --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys text --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

10.16.201.124
Generating train split: 26519151 examples [01:51, 237366.99 examples/s]
python preprocess_data.py --input /dpc-zhouy/zhouy/redpajama/cc_unzip/2021-04-en-middle --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2021_04_en_middle --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys text --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

10.16.201.18
Generating train split: 50133027 examples [02:50, 293417.44 examples/s]
python preprocess_data.py --input /dpc-zhouy/zhouy/redpajama/cc_unzip/2022-05-en-middle --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2022_05_en_middle --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys text --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

10.16.201.217
Generating train split: 58020306 examples [03:18, 292904.88 examples/s]
python preprocess_data.py --input /dpc-zhouy/zhouy/redpajama/cc_unzip/2023-06-en-middle --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2023_06_en_middle --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys text --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

10.16.201.193
INFO:__main__:Language filter meta.language == 'en' or coding language: kept 23254005/23254005 samples (100.00%)
python preprocess_data.py --input /dpc-zhouy/zhouy/Ultra-FineWeb/data/ultrafineweb_l1_en_hq/CC-MAIN-2025-30 --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2025-30 --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys content --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

10.16.201.217
INFO:__main__:Language filter meta.language == 'en' or coding language: kept 17945236/17945236 samples (100.00%)
python preprocess_data.py --input /dpc-zhouy/zhouy/Ultra-FineWeb/data/ultrafineweb_l1_en_hq/CC-MAIN-2025-33 --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2025-33 --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys content --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

10.16.201.201
Generating train split: 16399984 examples [00:25, 648476.12 examples/s]
python preprocess_data.py --input /dpc-zhouy/zhouy/Ultra-FineWeb/data/ultrafineweb_l1_en_hq/CC-MAIN-2025-38 --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2025-38 --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys content --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

10.16.201.18
Generating train split: 27456167 examples [00:40, 671977.37 examples/s]
python preprocess_data.py --input /dpc-zhouy/zhouy/Ultra-FineWeb/data/ultrafineweb_l1_en_hq/CC-MAIN-2025-43 --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2025-43 --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys content --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

10.16.201.124
Generating train split: 12253052 examples [00:19, 629991.91 examples/s]
python preprocess_data.py --input /dpc-zhouy/zhouy/Ultra-FineWeb/data/ultrafineweb_l1_en_hq/CC-MAIN-2025-47 --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2025-47 --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys content --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000

10.16.201.40
INFO:__main__:Language filter meta.language == 'en' or coding language: kept 13174237/13174237 samples (100.00%)
python preprocess_data.py --input /dpc-zhouy/zhouy/Ultra-FineWeb/data/ultrafineweb_l1_en_hq/CC-MAIN-2025-51 --output-prefix /dpc-zhouy/zhouy/pretraining/cc_2025-51 --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF --handler-name GeneralPretrainHandler --json-keys content --cache-dir /dpc-zhouy/cache --n-subs 8 --workers 8 --log-interval 100000
```


### wikipedia
20
INFO:__main__:Language filter meta.language == 'en' or coding language: kept 6630651/29834171 samples (22.23%)

```
cd /dpc-zhouy/zhouy/MindSpeed-LLM/
source /dpc-zhouy/zhouy/miniconda3/bin/activate
conda activate py311
source /dpc-zhouy/usr/local/Ascend/ascend-toolkit/set_env.sh
python preprocess_data.py \
    --input /dpc-zhouy/zhouy/redpajama/wikipedia \
    --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF \
    --handler-name GeneralPretrainHandler \
    --output-prefix /dpc-zhouy/zhouy/pretraining/wiki \
    --json-keys text \
    --cache-dir /dpc-zhouy/cache \
    --n-subs 128 \
    --workers 2 \
    --log-interval 100000
```

### bookcorpus
INFO:__main__:Language filter meta.language == 'en' or coding language: kept 38832894/38832894 samples (0.00%)
```
cd /dpc-zhouy/zhouy/MindSpeed-LLM/
source /dpc-zhouy/zhouy/miniconda3/bin/activate
conda activate py311
source /dpc-zhouy/usr/local/Ascend/ascend-toolkit/set_env.sh
python preprocess_data.py \
    --input /dpc-zhouy/zhouy/redpajama/bookcorpus_deduplicated/data \
    --tokenizer-name-or-path /dpc-zhouy/zhouy/ckpts/Qwen3-8B \
    --tokenizer-type PretrainedFromHF \
    --handler-name GeneralPretrainHandler \
    --output-prefix /dpc-zhouy/zhouy/pretraining/bookcorpus \
    --json-keys text \
    --cache-dir /dpc-zhouy/cache \
    --n-subs 2 \
    --workers 8 \
    --log-interval 100000
```

## three-stage training
### Qwen3-8B
- define ipv4 commu: `export GLOO_SOCKET_IFNAME=enp66s0f5`
- change `MASTER_SCRIPT` in `ansible_run_workers.sh`
  - `scillm_8b_pretrain_stage1.sh`
  - `scillm_8b_pretrain_stage2.sh`
  - `scillm_8b_pretrain_stage3.sh`
- make sure `TP` and `PP` are the same in each stage
- edit `worker_ips.txt`
- run `ansible_run_workers.sh`

### Qwen3-30A3B
- remember to source nnal
  ```
  source /dpc-zhouy/usr/local/Ascend/cann/set_env.sh
  source /dpc-zhouy/usr/local/Ascend/nnal/atb/set_env.sh
  ```
- at least two nodes are needed
- `ValueError: num_query_groups (4) must be a multiple of tensor_model_parallel_size (8).`
- MFU is very low, only ~5%

### Qwen3-MoE-80A3B



# Post-training
## Instruction fine-tuning
The instruction loader bypasses BlendedMegatronDatasetBuilder. 
It explicitly says “Only Support Single dataset” and uses only data_prefix[0]. 
Therefore, if you provide multiple weighted prefixes during SFT, only the first prefix will actually be loaded.

- FLAN dataset
    ``` shell
    FLAN_ROOT=/dpc-zhouy/zhouy/post-training-data/FLAN
    OUTPUT_ROOT=/dpc-zhouy/zhouy/instructft_data/FLAN
    TOKENIZER=/dpc-zhouy/zhouy/ckpts/Qwen3-8B

    mkdir -p "${OUTPUT_ROOT}"

    for INPUT_DIR in "${FLAN_ROOT}"/*_data; do
        [ -d "${INPUT_DIR}" ] || continue

        NAME=$(basename "${INPUT_DIR}")

        if [[ "${NAME}" == cot_* ]]; then
            ENABLE_THINKING=true
        else
            ENABLE_THINKING=false
        fi

        python ./preprocess_data.py \
            --input "${INPUT_DIR}" \
            --tokenizer-name-or-path "${TOKENIZER}" \
            --output-prefix "${OUTPUT_ROOT}/${NAME}" \
            --handler-name AlpacaStyleInstructionHandler \
            --map-keys '{"prompt":"inputs","query":null,"response":"targets"}' \
            --tokenizer-type PretrainedFromHF \
            --prompt-type qwen3 \
            --enable-thinking "${ENABLE_THINKING}" \
            --seq-length 8192 \
            --workers 16 \
            --log-interval 1000 \
            --cache-dir /dpc-zhouy/cache 
    done
    ```

## honeybee
- INFO:__main__:Language filter meta.language == 'en' or coding language: kept 2307/2307 samples (100.00%)
```
INPUT_DIR=/dpc-zhouy/zhouy/post-training-data/MatSci-Instruct/honeybee_train_instructions.json
OUTPUT_ROOT=/dpc-zhouy/zhouy/instructft_data/honeybee
TOKENIZER=/dpc-zhouy/zhouy/ckpts/Qwen3-8B
python ./preprocess_data.py \
            --input "${INPUT_DIR}" \
            --tokenizer-name-or-path "${TOKENIZER}" \
            --output-prefix "${OUTPUT_ROOT}" \
            --handler-name AlpacaStyleInstructionHandler \
            --map-keys '{"prompt": "instruction", "query": "input", "response": "output"}' \
            --tokenizer-type PretrainedFromHF \
            --prompt-type qwen3 \
            --enable-thinking false \
            --seq-length 4096 \
            --workers 2 \
            --log-interval 1000 \
            --cache-dir /dpc-zhouy/cache 
```

## ownership
- 
```
INPUT_DIR=/dpc-zhouy/zhouy/post-training-data/ownership_qa/scientific_model_identity_300.jsonl
OUTPUT_ROOT=/dpc-zhouy/zhouy/instructft_data/ownership
TOKENIZER=/dpc-zhouy/zhouy/ckpts/Qwen3-8B
python ./preprocess_data.py \
            --input "${INPUT_DIR}" \
            --tokenizer-name-or-path "${TOKENIZER}" \
            --output-prefix "${OUTPUT_ROOT}" \
            --handler-name AlpacaStyleInstructionHandler \
            --map-keys '{"prompt": "instruction", "query": "input", "response": "output"}' \
            --tokenizer-type PretrainedFromHF \
            --prompt-type qwen3 \
            --enable-thinking false \
            --seq-length 4096 \
            --workers 1 \
            --log-interval 100 \
            --cache-dir /dpc-zhouy/cache 
```



## Nemotron-Science
- `bash preprocess_nemotron_sft.sh`

## Alpaca_cot
- `bash preprocess_alpaca_cot_english_no_flan.sh`


# Evaluation
## MMLU
- `bash evaluate_dense_8b_base.sh`


## Chat
- `bash generate_base_8b.sh`

## boolq
- convert parquet file to jsonl format, avoiding `INFO:__main__:'utf-8' codec can't decode byte 0x8c in position 7: invalid start byte`

```
python - <<'PY'
from pathlib import Path
import pandas as pd

source = "/dpc-zhouy/zhouy/ckpts/evaluate_data/boolq/validation-00000-of-00001.parquet"
output = Path("/dpc-zhouy/zhouy/ckpts/evaluate_data/boolq/dev.jsonl")
output.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(source)
df.to_json(output, orient="records", lines=True, force_ascii=False)
print(f"Saved {len(df)} examples to {output}")
PY
```

## HellaSwag
- HellaSwag 的任务形式是多项选择句子补全。每个问题给出一段描述日常情境的简短上下文，并提供四个可能的后续结尾，模型需要从中选出最合乎逻辑、最合理的一个


# Monitoring
- Monitor AI core usage, HBM usage, Power of each NPU and node
- Running script (see `README.md`)
  ``` shell
    cd /dpc-zhouy/zhouy/npu_monitoring_log
    source /dpc-zhouy/zhouy/miniconda3/bin/activate
    conda activate py311
    ansible all -i ./hosts.ini -m shell -a '
    cd /dpc-zhouy/zhouy/npu_monitoring_log || exit 1
    mkdir -p logs
    IP=$(hostname -I)
    IP=${IP%% *}

    nohup /dpc-zhouy/zhouy/miniconda3/envs/py311/bin/python3 \
        npu_monitor.py \
        --output-root /dpc-zhouy/zhouy/npu_monitoring_log/logs \
        --ip "$IP" \
        --interval 60 \
        > "/dpc-zhouy/zhouy/npu_monitoring_log/logs/${IP}_tmp.log" \
        2>&1 < /dev/null &
    '
  ```