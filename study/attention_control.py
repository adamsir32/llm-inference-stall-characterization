"""Select a shipped decode implementation without changing logits, KV dtype or batching."""
import json
from pathlib import Path


def configure(arm, options):
    instances=[]
    if arm=='fa3':
        options['attention_config']={'backend':'FLASH_ATTN','flash_attn_version':3}
        return instances
    if arm not in ('fi_tc','fi_simt'):
        raise ValueError(arm)
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper as Wrapper
    original=Wrapper.__init__
    options['attention_config']={'backend':'FLASHINFER','use_trtllm_attention':False}
    def initialize(self,*args,**kwargs):
        kwargs['use_tensor_cores']=arm=='fi_tc'
        # The native wrapper selects between CUDA-core decode and its tensor-core path.
        # Keep its production backend selection, prefill, layout and stream untouched.
        original(self,*args,**kwargs)
        instances.append({'requested_tc':kwargs['use_tensor_cores'],'actual_tc':bool(self.use_tensor_cores),
                          'backend':str(getattr(self,'_backend',None)),'graph':kwargs.get('use_cuda_graph')})
    Wrapper.__init__=initialize
    return instances


def save(path,arm,instances):
    Path(path,'attention_control.json').write_text(json.dumps(dict(arm=arm,decode_wrappers=instances)))
    if arm!='fa3' and not any(r['actual_tc']==(arm=='fi_tc') for r in instances):
        raise ValueError('decode wrapper did not realize requested execution mode')
