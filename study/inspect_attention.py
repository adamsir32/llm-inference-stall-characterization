"""Extract verified source landmarks for the installed serving and attention paths."""
import ast
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path


def main():
    site=Path(importlib.metadata.distribution('vllm').locate_file('vllm'))
    fi=Path(importlib.metadata.distribution('flashinfer-python').locate_file('flashinfer'))
    targets=[(site/'v1/attention/backends/flash_attn.py','FlashAttentionMetadataBuilder','build','common_prefix_len'),
             (site/'v1/attention/backends/flashinfer.py','FlashInferMetadataBuilder','__init__','decode_fixed_split_size'),
             (fi/'decode.py','BatchDecodeWithPagedKVCacheWrapper','_plan_impl','fixed_split_size')]
    result=[]
    for file,cls,method,name in targets:
        source=file.read_bytes()
        tree=ast.parse(source)
        body=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name==cls)
        fn=next(node for node in body.body if isinstance(node,ast.FunctionDef) and node.name==method)
        reads=[node.lineno for node in ast.walk(fn) if isinstance(node,ast.Name) and isinstance(node.ctx,ast.Load) and node.id==name]
        occurrences=[(j,line.strip()) for j,line in enumerate(source.decode().splitlines(),1)
                     if fn.lineno<=j<=fn.end_lineno and name in line]
        result.append(dict(file=file.name,sha256=hashlib.sha256(source).hexdigest(),class_name=cls,method=method,
                           start=fn.lineno,end=fn.end_lineno,symbol=name,name_load_lines=sorted(reads),
                           symbol_occurrences=occurrences))
    out=Path(os.environ.get('WORK_INSPECT_OUT','phase2/raw/attention_source.json'))
    out.write_text(json.dumps(dict(vllm=importlib.metadata.version('vllm'),flashinfer=importlib.metadata.version('flashinfer-python'),sources=result),indent=2))


if __name__=='__main__':
    main()
