"""Calibrate a stable per-session reference prefix from the frozen HotpotQA corpus."""
import hashlib
import json
import os
from pathlib import Path
from transformers import AutoTokenizer

class ReferenceContext:
    def __init__(self):
        self.tokenizer=AutoTokenizer.from_pretrained(os.environ["LLAMA"],local_files_only=True)
        self.template=Path(os.environ["CHAT_TEMPLATE"]).read_text()
        rows=json.loads((Path(os.environ["AGENT_SOURCE"])/"agents/tasks.json").read_text())
        self.docs=[" ".join([title,*sentences]) for row in rows for title,sentences in row["context"]]
        self.prefixes={}
    def length(self,messages):
        encoded=self.tokenizer.apply_chat_template(messages,chat_template=self.template,tokenize=True,add_generation_prompt=True)
        return len(encoded["input_ids"] if hasattr(encoded,"keys") else encoded)
    def apply(self,body,slot,target):
        messages=body["messages"];key=(slot,target)
        index=next(i for i,m in enumerate(messages) if m["role"]=="user")
        original=messages[index]["content"]
        def replace(prefix):
            messages[index]["content"]=prefix+original
        if key not in self.prefixes:
            tag=int.from_bytes(hashlib.sha256(slot.encode()).digest()[:4],"big")%len(self.docs)
            docs=self.docs[tag:]+self.docs[:tag]
            ids=self.tokenizer.encode("\n".join(docs),add_special_tokens=False)
            ids=(ids*(target//len(ids)+2))[:target]
            header="Reference documents for session "+slot+".\n"
            footer="\nEnd of reference documents.\n"
            base=self.length(messages)
            count=max(0,target-base-20)
            if count:
                for _ in range(3):
                    prefix=header+self.tokenizer.decode(ids[:count])+footer
                    replace(prefix);error=target-self.length(messages)
                    if abs(error)<=2:break
                    count=max(0,min(len(ids),count+error))
            else:prefix=""
            self.prefixes[key]=prefix
        replace(self.prefixes[key])
        return len(self.prefixes[key])
