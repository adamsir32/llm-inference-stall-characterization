"""Capture native decode of a real model, one batch/step after prefill. No instrumented timing."""
import os,sys
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
import torch
from vllm import LLM,SamplingParams
model=os.environ['MODEL'];b=8
llm=LLM(model=model,dtype='bfloat16',max_model_len=2048,max_num_seqs=8,max_num_batched_tokens=4096,gpu_memory_utilization=.62,enable_prefix_caching=False,disable_log_stats=True,enforce_eager=os.environ.get('PROFILE_EAGER')=='1',compilation_config={'cudagraph_capture_sizes':[1,2,4,8]})
e=llm.llm_engine
for j in range(b):e.add_request(str(j),{'prompt_token_ids':[931,472,621,1293]*64+[300+j]},SamplingParams(max_tokens=4,ignore_eos=True,temperature=0))
z=e.step()
assert len(z)==b and all(len(x.outputs[0].token_ids)==1 for x in z),[(x.request_id,len(x.outputs[0].token_ids)) for x in z]
torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
z=e.step();torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStop()
assert len(z)==8 and all(len(x.outputs[0].token_ids)==2 for x in z)
while e.has_unfinished_requests():e.step()
