"""CPU contract test for the comparison logic. Fixture rows never enter the experiment archive."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import fixed_control_analysis as analysis

with TemporaryDirectory() as tmp:
    folder=Path(tmp)/"fixture"
    wave=folder/"wave";wave.mkdir(parents=True)
    (folder/"config.json").write_text(json.dumps({"rep":0,"observe":1}))
    (wave/"counter-prime.json").write_text(json.dumps({"ok":True}))
    arms=[];events=[]
    key="vllm:kv_offload_load_bytes_total"
    for b,l in ((1,1024),(1,8192),(2,1024),(8,8192)):
        for trial in range(3):
            for arm in ("restore","resident"):
                tag=f"J-fixture-{b}-{l}-{trial}-{arm}"
                tokens=[7]*8
                requests=[dict(id=tag+f"-slot{i}",tokens=tokens,input_sha=analysis.input_digest(prompt),
                    sha=hashlib.sha256(str(tokens).encode()).hexdigest(),arr=100,end=200,pub=[[1,150]])
                    for i,prompt in enumerate(analysis.inputs(b,l,trial))]
                ids=[q["id"] for q in requests];lengths=[l]+[256]*(b-1)
                amount=l*131072 if arm=="restore" else 0
                for i,(name,length) in enumerate(zip(ids,lengths)):
                    hits=0 if arm=="restore" and i==0 else length
                    if b==8 and trial==1 and arm=="resident" and i==0:hits=0
                    events.append(dict(kind="gpu_hit",rid=name,tokens=hits,prompt=length+1,t=101))
                if amount:
                    job=len(arms)
                    events.extend([dict(kind="load_job",rid=ids[0],job=job,t=102),
                                dict(kind="submit",job=job,h2d=True,sizes={str(amount):1},t=103),
                                dict(kind="event_polled",job=job,ok=True,byte_count=amount,t=104)])
                if b==2 and trial==0 and arm=="resident":ids.reverse();lengths.reverse()
                events.append(dict(kind="model_batch",t=110,rids=ids,real_reqs=b,padded_reqs=b,real_tokens=b,
                    padded_tokens=b,prefill_reqs=0,decode_reqs=b,graph="full",slot_tokens=[1]*b,slot_computed=lengths,slot_prefill=lengths))
                arms.append(dict(tag=tag,B=b,L=l,S=256,trial=trial,arm=arm,rep=0,donors=requests[:1],peers=requests[1:],
                    expected=amount,before={key:200},after={key:200+amount}))
    (wave/"fixed-batches.jsonl").write_text("\n".join(map(json.dumps,arms)))
    (folder/"engine-fixture.jsonl").write_text("\n".join(map(json.dumps,events)))
    with patch.object(analysis,"wave_inventory",return_value=({wave},[])),patch.object(analysis,"save") as output:
        analysis.run()
        results=output.call_args.args[1]
        assert len(results)==12 and sum(r["strict"] for r in results)==10
        assert any(r["same_sequence"] is False and r["worker_prefix_and_bytes"] for r in results)
        assert any(r["same_sequence"] and not r["worker_prefix_and_bytes"] for r in results)
        (folder/"config.json").write_text(json.dumps({"rep":0,"observe":0}))
        (folder/"engine-fixture.jsonl").write_text("")
        analysis.run()
        assert all(r["counters_match"] and r["same_sequence"] is None and not r["strict"] for r in output.call_args.args[1])
print("fixed batch evidence checks passed")
