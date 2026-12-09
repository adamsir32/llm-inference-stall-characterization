"""CPU fixture for associating one returned sampling tensor with its three GPU event markers."""
from itertools import count
from types import SimpleNamespace
from unittest.mock import patch
import iohooks


def exercise(enabled, positional):
    ticks=count()
    records=[]
    assigned=[]

    class Event:
        def __init__(self,enable_timing):
            assert enable_timing
        def record(self,stream):
            self.tick=next(ticks)
            assigned.append(stream)
        def query(self):
            return hasattr(self,"tick")
        def elapsed_time(self,following):
            return (following.tick-self.tick)/1000

    def around(cls,name,wrapper):
        original=getattr(cls,name)
        setattr(cls,name,lambda self,*args,**kwargs:wrapper(original,self,*args,**kwargs))

    module=SimpleNamespace(async_copy_to_np=lambda tensor:tensor)
    class Output:
        def __init__(self,model_runner_output,sampler_output,num_sampled_tokens,main_stream,copy_stream):
            module.async_copy_to_np(sampler_output.sampled_token_ids)
            module.async_copy_to_np(num_sampled_tokens)
        def get_output(self):return 17

    module.AsyncOutput=Output
    installs={}
    torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event))
    with patch.dict("sys.modules",{"torch":torch,"kvhooks":SimpleNamespace(around=around)}), \
         patch.dict("os.environ",{"PRESSURE_OUTPUT_READY":str(int(enabled))}), \
         patch.object(iohooks,"emit",lambda kind,**kwargs:records.append((kind,kwargs))):
        iohooks.install(installs)
        installs["vllm.v1.worker.gpu.async_utils"](module)
        iohooks.tls.tag="F-d2h-16-4-1"
        def tensor():return SimpleNamespace(numel=lambda:1,element_size=lambda:8)
        sampler=SimpleNamespace(sampled_token_ids=tensor())
        if positional:out=Output(None,sampler,tensor(),"main","copy")
        else:out=Output(model_runner_output=None,sampler_output=sampler,num_sampled_tokens=tensor(),main_stream="main",copy_stream="copy")
        assert out.get_output()==17
    token,aux=[r for k,r in records if k=="output_copy"]
    assert token["field"]=="sampled_token_ids" and aux["field"]=="counts_or_aux"
    marks=[r for k,r in records if k=="output_ready"]
    assert assigned==(["main","copy","copy"] if enabled else [])
    if enabled:
        assert len(marks)==1 and marks[0]["copy_start"]==token["start"]
        assert (marks[0]["main_to_before_us"],marks[0]["before_to_after_us"],marks[0]["main_to_after_us"])==(1,1,2)
    else:assert not marks


if __name__=="__main__":
    for flag in (True,False):
        for positional in (True,False):exercise(flag,positional)
    print("output readiness hook binding and exact tensor identity passed")
