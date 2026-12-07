"""Verify the published payload, accounting identities, figures and local report references."""
import hashlib
import math
import re
from common import *


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    manifest = Path(os.environ.get('WORK_SUMS', P / 'SHA256SUMS'))
    records = {}
    for line in manifest.read_text(encoding='utf8').splitlines():
        sha, relative = line.split('  ', 1)
        name = Path(relative).relative_to('study/raw')
        ensure('..' not in name.parts and name not in records, relative)
        records[name] = sha
    ensure(records and set(records) == {p.relative_to(R) for p in R.rglob('*') if p.is_file()}, 'raw manifest inventory')
    for name, sha in records.items():
        ensure(digest(R/name) == sha, str(name))
    ref = P/'reference/dsa'
    for item in data(ref/'source.json')['files']:
        ensure(digest(ref/item['path'].removeprefix('reuse/')) == item['sha256'], item['path'])
    tokens = read(T/'token_account.csv')
    ensure(tokens and all(int(r['extra']) == 0 for r in tokens), 'request position accounting')
    partitions = group(read(T/'time_partitions.csv'), ['model','block','work','B','L'])
    for key, rows in partitions.items():
        ensure(sum(int(r['ns']) for r in rows) == int(rows[0]['wave_ns']), str(key))
    agent = group(read(T/'agent_partitions.csv'), ['model','block'])
    for key, rows in agent.items():
        ensure(math.isclose(sum(float(r['ms']) for r in rows),float(rows[0]['tct_ms']),abs_tol=1e-6), str(key))
    ensure(len(agent) == 9 and len(partitions) >= 27, 'real CUPTI screen coverage')
    for key, rows in group(read(T/'requests_by_wave.csv'), ['model','policy']).items():
        if key[1]=='time':
            ensure({r['block'] for r in rows} == {'0','1','2'}, str(key))
    for row in read(T/'causal_pairs.csv'):
        ensure(row['equal_input']==row['outputs'], 'unmatched logical input '+str(row))
    for r in read(T/'route_work.csv.gz'):
        ensure(sum(json.loads(r['expert_counts'])) == int(r['T']), 'invalid routing')
        ensure(int(r['grid']) >= int(r['live_ctas']) and int(r['postpad']) >= int(r['T']), 'invalid tile counts')
    for row in read(T/'dsa_correct.csv'):
        ensure(float(row['ref_score_rel']) < .001 and float(row['score_rel']) < .001 and float(row['mla_ref_rel']) < .025, 'DSA numerical verification')
    for r in read(T/'attention_padding.csv'):
        exact=float(r['tile_model_flop'])/float(r['logical_flop'])
        ensure(math.isclose(exact,float(r['query_rounding'])*float(r['context_rounding'])), 'attention tile accounting')
        ensure(math.isclose(float(r['observed_tensor_ops'])/float(r['tile_model_flop']),float(r['observed_to_model'])), 'attention counter ratio')
    for r in read(T/'attention_control_trials.csv'):
        ensure(int(r['same_inputs'])==1 and int(r['equal_outputs'])<=int(r['B']),'backend comparison')
    for r in read(T/'alias_pairs.csv'):
        ensure(int(r['equal_input']) == 1, 'alias input mismatch')
        ensure(0 <= int(r['num_equal_outputs']) <= int(r['B']), 'alias output comparison')
    for r in read(T/'spec_pairs.csv'):
        ensure(float(r['rejected']) == float(r['proposed']) - float(r['accepted']), 'spec proposal accounting')
    import sys
    if '--release' in sys.argv or len(complete()) == 105:
        cells=read(T/'coverage.csv')
        ensure(len(cells)==93 and all(r['usable']=='1' for r in cells), '93 original measurements')
        ensure(len(complete('attn_*'))==12, '12 supplemental measurements')
        hw=read(T/'counter_coverage.csv')
        ensure(len(hw)==51 and all(int(r['timed_rows'])>=1 for r in hw), 'per-kernel and range measurements')
        forwards=read(T/'whole_forward_trials.csv')
        ensure(len(forwards)==27 and len({r['run'] for r in forwards})==27, 'one range per selected forward')
        for key,z in group(forwards,['model','phase']).items():
            ensure({r['block'] for r in z}=={'0','1','2'}, 'forward independent blocks '+str(key))
            for r in z:
                ensure(all(float(r[k])>0 for k in ['duration_ns','dram_read','l2_read_sectors','linear_useful_flop','attn_useful_flop']), r['run'])
        for p in complete('attn_*'):
            conf=data(p/'attention_control.json')
            if conf['arm']!='fa3':
                modes={w['actual_tc'] for w in conf['decode_wrappers']}
                ensure(modes=={conf['arm']=='fi_tc'}, 'wrapper execution mode '+p.name)
        traffic=read(T/'alias_traffic.csv')
        ensure(len(traffic)==3 and all(float(r['aliased_prefix_logical_bytes'])>0 for r in traffic),'alias page footprint')
        ensure(all(float(r['delta_kv_req_bytes_once'])==float(r['delta_scheduled'])==0 for r in traffic), 'alias logical work')
        ensure({r['phase'] for r in read(T/'phase_family.csv')} >= {'prefill','decode'}, 'phase family coverage')
    text = (P/'REPORT.md').read_text(encoding='utf8')
    ensure('{{' not in text, 'unexpanded report fields')
    for link in re.findall(r'\]\(([^)]+)\)', text):
        if not link.startswith(('http:','https:','#')):
            ensure((P/link).exists(), link)
    html = (P/'index.html').read_text(encoding='utf8')
    ensure(html.count('src="data:image/png;base64,') == len(re.findall(r'!\[', text)), 'inline figure count')
    ensure('src="figures/' not in html, 'non-embedded figure')
    print(f'{len(records)} raw files; {len(tokens)} request positions; {len(partitions)} wave partitions; {len(agent)} Agent partitions; {len(complete())} completed jobs')


if __name__=='__main__':
    main()
