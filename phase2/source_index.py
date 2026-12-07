"""Locate each relevant control boundary in the actual installed wheels without importing a model."""
import csv
import hashlib
import os
from pathlib import Path

source={
'vllm':{
'config/attention.py':['flash_attn_max_num_splits_for_cuda_graph:'],
'v1/attention/backends/flash_attn.py':['self.attention_config.flash_attn_max_num_splits_for_cuda_graph'],
'config/vllm.py':['def max_concurrent_batches','pipeline_parallel_size + 1'],
'v1/worker/gpu/async_utils.py':['def get_output','synchronize()'],
'v1/worker/gpu/model_runner.py':['def execute_model','def prepare_inputs','def sample_tokens'],
'v1/worker/gpu/cudagraph_utils.py':['def run_fullgraph'],
'v1/core/sched/scheduler.py':['def schedule(','def _update_from_kv_xfer_finished'],
'v1/kv_offload/cpu/gpu_worker.py':['def transfer_async','def get_finished'],
'distributed/kv_transfer/kv_connector/v1/offloading/worker.py':['def start_kv_transfers','def get_finished'],
'distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py':['def get_num_new_matched_tokens','budget = self.config.sync_load_budget_bytes'],
'model_executor/layers/fused_moe/fused_moe.py':['def fused_moe_kernel(']},
'sglang':{'srt/managers/scheduler.py':['def event_loop_overlap','def run_batch(','def get_next_batch_to_run(','def process_batch_result('],'srt/model_executor/runner_backend/full_cuda_graph_backend.py':['def replay(']}}
base=Path(os.environ['BASE'])/'local'
raw=Path('phase2/raw/source_index.csv')
rows=[]
for fw,definitions in source.items():
    env=base/('vlatest' if fw=='vllm' else 'sglatest')
    pkg=next((env/'lib').glob('python*/site-packages'))/fw
    for name,patterns in definitions.items():
        p=pkg/name
        if not p.is_file():continue
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        lines=p.read_text().splitlines()
        for pattern in patterns:
            for i,ln in enumerate(lines):
                if pattern in ln:rows.append([fw,name,i+1,pattern,ln.strip(),digest])
if not raw.exists():
    with raw.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['wheel','file','line','pattern','source_line','file_sha256']);w.writerows(rows)
