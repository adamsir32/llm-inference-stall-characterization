"""Validate published observations, coverage, links and comparison invariants."""
import csv,gzip,hashlib,json,re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote
ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
def rows(p):
    op=gzip.open if p.suffix==".gz" else open
    with op(p,"rt",newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def check():
    for doc in ("REPORT.md","REPRODUCE.md"):
        for ref in re.findall(r"\]\(([^)]+)\)",(ROOT/doc).read_text(encoding="utf8")):
            if not ref.startswith(("https://","http://","#")):assert (ROOT/unquote(ref.split("#")[0])).is_file(),(doc,ref)
    faults=rows(RAW/"b_faults.csv")
    assert len(faults)==10752
    assert set(Counter((r["format"],r["side"],r["field"],r["bits"]) for r in faults).values())=={384}
    assert len({(r["format"],r["side"],r["field"],r["bits"],r["trial"]) for r in faults})==len(faults)
    assert len(json.loads((RAW/"b_baseline.json").read_text())["direct_gemm_checks"])==40
    assert len(rows(RAW/"b_pilot96/faults.csv"))==1920 and len(rows(RAW/"b_pilot384/faults.csv"))==7680
    assert len(rows(RAW/"c_correct/hybrid.csv"))==24
    assert all(int(r["top1_match"])==16 for r in rows(RAW/"c_correct/hybrid.csv") if r["arm"]=="all")
    assert len(rows(RAW/"c_device/checks.csv"))==4
    for prefix,filename,expected in (("d_chain","mlp.csv",2520),("d_residency","residency.csv",360)):
        paths=[RAW/prefix/filename,*RAW.glob(prefix+"_repeat_*/"+filename)]
        assert len(paths)==3
        assert all(len(rows(p))==expected for p in paths)
        if prefix=="d_chain":
            for p in paths:
                rs=rows(p);counts=Counter((r["phase"],r["arm"]) for r in rs)
                assert len({r["phase"] for r in rs})==4 and set(counts.values())=={35}
    d_processes=list(RAW.glob("d_engine*/engine.csv"))
    assert len(d_processes)==12 and all(len(rows(p))==48 for p in d_processes)
    assert all(len(rows(RAW/f"c_engine_{a}/engine.csv"))==216 for a in ("aligned","restart"))
    actual=[p for p in RAW.glob("c_*/agent.csv") if len(rows(p))==75]
    assert len(actual)==7
    assert len(rows(ROOT/"tables/agent_pairs.csv"))==75*7
    assert all(len(rows(RAW/f"c_num_{n}/numerics.csv"))==8 for n in (2048,4096))
    assert len(rows(ROOT/"tables/sass.csv"))>4
    isa=rows(ROOT/"tables/sass.csv")
    for precision,expected in (("bf16","HGMMA."),("fp8","QGMMA.")):
        for m in (1,512):assert any(x["run"]==f"d_ncu_{precision}_{m}" and x["opcode"].startswith(expected) and int(x["instructions_executed"])>0 for x in isa)
        s=(RAW/f"d_systems_{precision}/symbols.csv").read_text()
        assert re.search(r"(?m)^100\.0,[\d.]+,3,",s)
    assert all(x["identical_fp8_and_scale"]=="True" for x in rows(RAW/"d_reduction/checks.csv"))
    for p in RAW.glob("c_budget.csv.gz"):
        for r in rows(p):
            assert int(r["hit_tokens"])<=int(r["available_kv_prefix"])<=int(r["known_shared"])
            assert int(r["aux_peak_bytes"])+int(r["retained_kv_bytes"])<=int(r["total_budget_mib"])*2**20
    print("Verified 10,752 primary fault trials, 12 dense-engine processes, 7 complete long-trace arms, 4 native MMA shapes, hybrid state/output comparisons, cache budgets and document links.")
if __name__=="__main__":check()
