"""Extract document row IDs and a prefix-tree description. No agent text is stored."""
import argparse
import json
import gzip
import hashlib
from pathlib import Path

def digest(b):
    return hashlib.sha256(b).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("wiki",type=Path)
    p.add_argument("weka",type=Path)
    p.add_argument("--out",type=Path,default=Path("motivation/raw"))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    docs=[dict(id=r["row_idx"],text=r["row"]["text"]) for r in json.loads(a.wiki.read_bytes())["rows"] if len(r["row"]["text"])>=400][:12]
    (a.out/"wiki.json").write_text(json.dumps(docs,ensure_ascii=False),encoding="utf8")
    sessions=[]
    with a.weka.open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            trace=json.loads(line)
            assert trace["block_size"]==64 and trace["hash_id_scope"]=="local"
            # Canonical prefix IDs include the parent, so collisions between different paths are impossible.
            nodes={}
            req=[]
            for r in trace["requests"]:
                if r["type"] == "subagent":
                    continue  # Parent streams only; nested subagents have separate timelines.
                parent=0
                ids=[]
                for block in r["hash_ids"][:r["in"]//64]:
                    key=(parent,block)
                    parent=nodes.setdefault(key,len(nodes)+1)
                    ids.append(parent)
                req.append({"path":ids,"input":r["in"],"output":r["out"]})
            sessions.append({"id":trace["id"],"requests":req})
    with gzip.GzipFile(str(a.out/"agent_paths.json.gz"),"wb",mtime=0) as f:
        f.write(json.dumps(sessions,separators=(",",":")).encode())
    print(json.dumps(dict(wiki_sha256=digest(a.wiki.read_bytes()),weka_prefix_sha256=digest(a.weka.read_bytes()),sessions=len(sessions),requests=sum(len(s["requests"]) for s in sessions),docs=[d["id"] for d in docs])))
if __name__=="__main__":main()
