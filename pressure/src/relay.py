"""Reuse the streaming observer, attach session identities, add nonrepeating corpus passages on request."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import types

class Passages:
    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(os.environ["LLAMA"], local_files_only=True)
        self.db = sqlite3.connect("file:" + str(Path(os.environ["AGENT_SOURCE"])/"agents/hotpot.sqlite")+"?mode=ro", uri=True)
        self.last = self.db.execute("select max(rowid) from wiki").fetchone()[0]
        self.prefix = {}
    def apply(self, body, slot, target):
        if target <= 1:
            return
        index = next(i for i,m in enumerate(body["messages"]) if m["role"]=="user")
        key = slot,target
        if key not in self.prefix:
            start = 1+int.from_bytes(hashlib.sha256(slot.encode()).digest()[:4],"big") % (self.last-2600)
            docs = self.db.execute("select title,body from wiki where rowid>=? order by rowid limit 2400",(start,))
            tokens = []
            for title, passage in docs:
                tokens.extend(self.tok.encode(title+"\n"+passage+"\n",add_special_tokens=False))
                if len(tokens)>=target: break
            native = self.tok.apply_chat_template(body["messages"],chat_template=Path(os.environ["CHAT_TEMPLATE"]).read_text(), tokenize=True,add_generation_prompt=True)
            n = len(native["input_ids"] if hasattr(native,"keys") else native)
            self.prefix[key] = "Reference collection "+slot+"\n"+self.tok.decode(tokens[:max(0,target-n-12)])+"\nEnd of references.\n"
        body["messages"][index]["content"] = self.prefix[key] + body["messages"][index]["content"]

module=types.ModuleType("context_inputs")
module.ReferenceContext=Passages
sys.modules["context_inputs"]=module
old=Path(os.environ["HISTORY"])/"src/proxy.py"
code=old.read_text().replace('context_target=target,chunks=[]','session=req.headers.get("X-KV-Session"),context_target=target,chunks=[]')
code=code.replace('    data=await req.read()','    ingress=clock()\n    data=await req.read()')
code=code.replace('row=dict(rid=rid,','row=dict(ingress=ingress,rid=rid,')
code=code.replace('web.Application()','web.Application(client_max_size=16*1024**2)')
code=code.replace('    digest=hashlib.sha256()', '''    if body.get("stream") and req.path.endswith("completions"):
        body["return_token_ids"]=True
        body["stream_options"]={**(body.get("stream_options") or {}),"include_usage":True}
        data=json.dumps(body).encode()
    digest=hashlib.sha256()''')
code=code.replace('from aiohttp import ClientSession, web','from aiohttp import ClientSession, ClientTimeout, web').replace('ClientSession(auto_decompress=False)','ClientSession(auto_decompress=False, timeout=ClientTimeout(total=480))')
if os.getenv("PRESSURE_WIDE_RELAY"):
    code=code.replace('ClientSession, ClientTimeout, web','ClientSession, ClientTimeout, TCPConnector, web').replace('auto_decompress=False, timeout=', 'auto_decompress=False, connector=TCPConnector(limit=512), timeout=')
if os.getenv("PRESSURE_SHORT_KEEPALIVE"):
    code=code.replace("TCPConnector(limit=512)","TCPConnector(limit=512, keepalive_timeout=0.75)")
exec(compile(code,str(old),"exec"))
