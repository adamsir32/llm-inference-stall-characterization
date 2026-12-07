"""Verify raw hashes, accounting invariants, coverage, links and offline HTML figures."""
import base64
import hashlib
import re
from html.parser import HTMLParser
from common import *

def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def main():
    manifest={}
    for line in Path('phase2/SHA256SUMS').read_text().splitlines():
        digest,path=line.split('  ',1);manifest[path]=digest
    files={p.as_posix() for p in R.rglob('*') if p.is_file()}
    require(set(manifest)==files,'raw file inventory differs')
    for name,digest in manifest.items():
        with open(name,'rb') as f:require(hashlib.file_digest(f,'sha256').hexdigest()==digest,name)
    for name in ('control_path_ns.csv.gz','sglang_control_ns.csv.gz'):
        for (run,step),zs in grouped(read(T/name),['run','step']).items():
            require(sum(int(r['ns']) for r in zs)==int(zs[0]['window_ns']),(run,step))
    for r in read(T/'phase1_reaudit.csv'):
        require(abs(sum(float(r[k]) for k in ['before_first_ms','after_last_ms','in_graph_hull_ms','between_activities_outside_hulls_ms'])-float(r['total_blank_ms']))<1e-7,'old window partition')
    for r in read(T/'replays.csv'):
        blank=float(r['blank_us']);inner=float(r['inner_blank_us']);outer=float(r['outer_blank_us'])
        require(abs(blank-inner-outer)<1e-6 and float(r['known_ready_global_blank_us'])<=inner+1e-6,r['run'])
        require(abs(blank-sum(float(r[k]) for k in ['pre_next_submit_us','in_next_api_us','post_next_submit_us','unmatched_us']))<1e-6,r['corr'])
    for r in read(T/'node_readiness.csv.gz'):
        if r['dependency_class']=='default':
            require(int(r['start'])>=max(int(r['predecessor_end']),int(r['submitted_end'])) and float(r['wait_after_witness_us'])>=0,'unsatisfied graph readiness witness')
        else:require(r['wait_after_witness_us']=='','invalid numeric wait on unknown edge')
    for r in read(T/'restore_ids.csv'):
        require(r['requests']==r['cross_policy_equal']==r['paired_resident_equal'],'KV output mismatch')
    for r in read(T/'peer_and_agent_phases.csv'):
        require(abs(float(r['agent_ms'])-sum(float(r[k]) for k in ['donors_ms','donor_to_tool_ms','tool_ms','tool_to_summary_first_ms','summary_decode_ms']))<1e-6,'Agent path does not sum')
    copies=read(T/'physical_copies.csv')
    events=[r for r in read(T/'restore_events.csv') if r['dma_source']=='byte-matched activity']
    identity=['policy','kind','block','B','L','D','phase','arm','rep','rid']
    copies_by_request=grouped(copies,identity)
    for r in events:
        loaded=copies_by_request[tuple(r[k] for k in identity)]
        require(len(loaded)==int(r['jobs']) and all(int(x['expected_bytes'])==int(x['matched_h2d_bytes'])>0 and int(x['matched_copies'])>=1 for x in loaded),'KV copy activity lacks byte coverage')
        require(sum(int(x['matched_h2d_bytes']) for x in loaded)==int(r['bytes']) and max(int(x['activity_end']) for x in loaded)==int(r['physical_marker']),'KV physical completion misattributed')
        if r['first_attention']:require(int(r['first_attention'])>=int(r['physical_marker']),'consumer before physical KV load')
    if (T/'private_summary_pairs.csv').exists():
        for r in read(T/'private_summary_pairs.csv'):
            require(r['same_hashes']=='1','private summary changed decoded IDs')
    for p in R.glob('*_native_probe_*'):
        if not complete(p):continue
        modes=grouped(read(p/'crossover.csv'),['mode'])
        require(set(modes)=={('before',),('on',),('after',)},'missing crossover arm')
        for observations in modes.values():
            require({int(x['rep']) for x in observations}==set(range(16)) and len(observations)==16,'missing replay observations')
    for r in read(T/'fixed.csv'):
        if r['relative_error']:require(float(r['relative_error'])==0,'nonidentical hidden state')
    for r in read(T/'cta.csv'):
        require(float(r['sms'])<=114 and abs(float(r['span_us'])-float(r['longest_cta_us'])-float(r['fixed_body_upper_saving_us']))<.4,'CTA bounds')
    for n in ('granite_native_normal','granite_native_cupti','llama_native_normal','sg_granite_decode','granite_eager_cta','restore_budget_timing'):
        require(all(complete(R/f'{n}_{b}') for b in range(3)),n)
    p=Path('phase2')
    md=(p/'REPORT.md').read_text(encoding='utf8')
    for u in re.findall(r'\]\(([^)]+)\)',md):
        if not u.startswith(('https://','#')):require((p/u).exists(),u)
    class Check(HTMLParser):
        imgs=[]
        def handle_starttag(self,tag,attrs):
            if tag=='img':self.imgs.append(dict(attrs)['src'])
    parse=Check();parse.feed((p/'index.html').read_text(encoding='utf8'))
    require(len(parse.imgs)>=5,'embedded figures')
    for src in parse.imgs:
        require(src.startswith('data:image/png;base64,') and base64.b64decode(src.split(',',1)[1],validate=True).startswith(b'\x89PNG'),'HTML image')
    print(f'{len(files)} raw hashes, {len(parse.imgs)} inline PNGs; all partitions, paths, output checks and coverage verified.')
if __name__=='__main__':main()
