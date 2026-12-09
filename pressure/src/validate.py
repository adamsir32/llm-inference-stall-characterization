"""Verify report links, archive hashes, figures, event causality and complete high-load wave denominators."""
from pathlib import Path
import base64
import hashlib
import json
import re
import tarfile
import pandas as pd
from trace_analysis import root,tables

report=(root/"REPORT.md").read_text(encoding="utf8");html=(root/"index.html").read_text(encoding="utf8")
for ref in re.findall(r"\]\(([^)]+)\)",report):
    if not ref.startswith(("https://","#")) and not (root/ref).exists():raise FileNotFoundError(ref)
figs=re.findall(r"!\[[^\]]*\]\(([^)]+)\)",report)
if len(figs)!=html.count("data:image/png;base64,"):raise ValueError("image count")
for path,b64 in zip(figs,re.findall(r'data:image/png;base64,([^"]+)',html)):
    if base64.b64decode(b64)!=(root/path).read_bytes():raise ValueError(path)
waves=pd.read_csv(tables/"waves.csv");req=pd.read_csv(tables/"requests.csv.gz",low_memory=False);sess=pd.read_csv(tables/"sessions.csv.gz")
assert waves.sessions.sum()==len(sess) and waves.calls.sum()==len(req)
assert (waves.final_usage_calls<=waves.valid_calls).all() and waves.final_usage_calls.sum()==req.final_usage.sum()
assert (waves.sessions<=waves.B).all() and (req.end>=req.arr).all()
assert (waves.restored_candidates.fillna(0)<=waves.observed_candidates).all()
reuse_path=tables/"reuse_lifetime.csv.gz"
if reuse_path.exists():
    lifetime=pd.read_csv(reuse_path)
    registered=req[(req.observer==1)&(req.jobs>0)&(req.earlier_same_input==1)]
    keys=["run","B","N","gap","wait","session","rid","prior_same_rid","loaded"]
    matched=registered[keys].merge(lifetime[keys],on=keys,how="outer",indicator=True,validate="one_to_one")
    assert matched["_merge"].eq("both").all()
    assert lifetime.arrival_to_first_query_ms.dropna().ge(0).all()
    assert lifetime.arrival_to_lookup_ms.dropna().ge(0).all()
for row in json.loads((root/"raw/catalog.json").read_text()):
    path=root/"raw/archives"/row["file"]
    if hashlib.file_digest(path.open("rb"),"sha256").hexdigest()!=row["sha256"]:raise ValueError(path)
checks=dict(archives=len(json.loads((root/"raw/catalog.json").read_text())),waves=len(waves),sessions=len(sess),requests=len(req),figures=len(figs))
packages={}
for bundle in (root/"raw/sources").glob("*.tar.gz"):
    files={}
    with tarfile.open(bundle) as archive:
        for member in archive.getmembers():
            name=Path(member.name).name
            assert member.isfile() and member.name=="src/"+name and name not in files
            files[name]=hashlib.sha256(archive.extractfile(member).read()).hexdigest()
    key=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    assert bundle.name==key+".tar.gz",bundle
    packages[key]=files
builds=[json.loads(p.read_text()) for p in (root/"raw/unpacked").glob("*/build.json") if (p.parent/".verified").is_file()]
for build in builds:
    assert packages[build["source_id"]]==build["source_files"]
    if build.get("controller_source_id"):assert build["controller_source_id"] in packages
checks.update(verified_source_bundles=len(packages),attempts_with_source_manifest=len(builds),
              attempts_with_controller_start_manifest=sum(bool(b.get("controller_source_id")) for b in builds))
for w in waves.itertuples():
    directory=root/"raw/unpacked"/w.run/f"wave-{w.B}-{w.N}-{w.gap}-{w.wait}"
    assert all((directory/name).is_file() for name in ("before.json","after.json")),directory
attempts=pd.read_csv(tables/"wave_attempts.csv")
closed=attempts[attempts.before & attempts.after]
assert closed.groupby(["series","config_sha","wave"]).selected.sum().eq(1).all()
assert attempts.loc[attempts.selected,"before"].all() and attempts.loc[attempts.selected,"after"].all()
selected=set(zip(attempts.loc[attempts.selected,"run"],attempts.loc[attempts.selected,"wave"]))
assert len(waves)==len(waves.drop_duplicates(["run","B","N","gap","wait"]))
assert all((w.run,f"wave-{w.B}-{w.N}-{w.gap}-{w.wait}") in selected for w in waves.itertuples())
checks["superseded_complete_wave_copies"]=int((~closed.selected).sum())
if (tables/"revisits.csv.gz").exists():
    revisits=pd.read_csv(tables/"revisits.csv.gz")
    direct=revisits.dropna(subset=["async_alloc_evictions"])
    cross=direct.dropna(subset=["other_session_async_alloc_evictions"])
    assert (revisits.eviction_owner_known<=revisits.matched).all() and (revisits.matched<=revisits.tested).all()
    assert direct.async_alloc_evictions.between(0,direct.eviction_owner_known).all()
    assert cross.other_session_async_alloc_evictions.between(0,cross.async_alloc_evictions).all()
    if "confirmed_job" in revisits:
        linked=revisits.dropna(subset=["confirmed_job"]).rename(columns={"confirmed_job":"job"})
        jobs=pd.read_csv(tables/"transfers.csv.gz")
        paired=linked.merge(jobs[jobs.h2d.eq(1)][["run","rid","job","bytes","polled_bytes","start","polled"]],on=["run","rid","job"],validate="one_to_one")
        assert len(paired)==len(linked) and paired.tested.mul(2**21).eq(paired.confirmed_h2d_bytes).all()
        assert paired.confirmed_h2d_bytes.eq(paired.bytes).all() and paired.bytes.eq(paired.polled_bytes).all()
        assert paired.t.le(paired.start).all() and paired.start.le(paired.polled).all()
        checks["revisit_queries_matched_to_completed_jobs"]=len(linked)
    checks["revisit_queries_with_allocation_call_evidence"]=len(direct)
if "ttl_peak_pages" in waves:
    ttl_waves=waves.dropna(subset=["ttl_peak_pages"])
    assert (ttl_waves.ttl_start_pages+ttl_waves.ttl_granted_pages-ttl_waves.ttl_reclaimed_pages).eq(ttl_waves.ttl_end_pages).all()
    assert ttl_waves.ttl_active_seconds.between(0,ttl_waves.wall_s+1e-8).all()
    assert ttl_waves.ttl_peak_pages.le(ttl_waves.effective_gpu_GiB*512/8).all()
    assert ttl_waves.ttl_page_seconds.le(ttl_waves.ttl_active_seconds*ttl_waves.ttl_peak_pages+1e-7).all()
    checks["complete_waves_with_ttl_occupancy"]=len(ttl_waves)
relay_path=root/"raw/relay-failures.json"
if relay_path.is_file():
    relay=pd.DataFrame(json.loads(relay_path.read_text()))
    if len(relay):
        assert not relay.duplicated(["attempt","wave","slot"]).any()
        for attempt,group in relay.groupby("attempt"):
            folder=root/"raw/unpacked"/("v2-"+str(attempt))
            label=json.loads((folder/".condition.json").read_text())["label"]
            assert (folder/"failure.json").is_file() and group.proxy_sha256.nunique()==1
            with tarfile.open(root/"raw/archives"/(label+"_"+str(attempt)+".tar.gz")) as archive:
                manifest={line[0]:line[2] for line in json.load(archive.extractfile("manifest.json"))}
            for row in group.itertuples():
                wave=folder/row.wave
                assert row.http_status==500 and row.upstream_disconnect_errors>0 and not (wave/"after.json").exists()
                assert json.loads((wave/"exit.json").read_text())[row.slot]==row.exit_code
                assert any(manifest[p.relative_to(folder).as_posix()]==row.result_sha256 for p in (wave/row.slot).glob("raw_traces/*/*/result.json"))
        checks["incomplete_waves_with_upstream_disconnect_and_http500"]=len(relay.drop_duplicates(["attempt","wave"]))
for table,field in (("arb.csv.gz","verified"),("layers.csv","all_logits_equal")):
    if (tables/table).exists():
        ds=pd.read_csv(tables/table);assert ds[field].all();checks[table]=len(ds)
if (tables/"critical_output.csv.gz").exists():
    output=pd.read_csv(tables/"critical_output.csv.gz")
    checks["joined_critical_copies"]=len(output)
    assert not output.duplicated(["run","tag","correlation"]).any()
    verified=output[output.writeback_match]
    assert (verified.writeback_expected_bytes==verified.writeback_activity_bytes).all()
    assert verified.after_return_wait_us.sub((verified.copy_start_ns-verified.api_end_ns).clip(lower=0)/1000).abs().lt(1e-6).all()
    for child,parent in (("writeback_during_wait_us","after_return_wait_us"),("kernels_during_wait_us","after_return_wait_us"),
                         ("writeback_with_kernel_during_wait_us","writeback_during_wait_us"),("writeback_with_kernel_during_wait_us","kernels_during_wait_us")):
        assert verified[child].between(0,verified[parent]+1e-7).all()
    assert verified.loc[verified.direction.isin(["none","h2d"]),"writeback_during_wait_us"].eq(0).all()
    for (run,tag),sample in verified.groupby(["run","tag"]):
        capture=pd.read_csv(root/"raw/unpacked"/run/("cupti-"+tag)/"activities.csv")
        direct=capture[capture.kind.eq("copy") & capture.name.eq("2")].set_index("corr")
        joined=direct.loc[sample.correlation]
        for raw_name,name in (("start","copy_start_ns"),("bytes","bytes"),("stream","stream")):
            assert (joined[raw_name].to_numpy()==sample[name].to_numpy()).all()
    checks["critical_copies_with_verified_writeback_bytes"]=len(verified)
    marks=output.dropna(subset=["main_to_after_us"])
    assert marks.field.eq("sampled_token_ids").all()
    assert marks[["main_to_after_us","before_to_after_us","main_to_before_us"]].ge(0).all().all()
    assert (marks.main_to_before_us+marks.before_to_after_us-marks.main_to_after_us).abs().le(2).all()
    checks["critical_token_copies_with_readiness_events"]=len(marks)
if (tables/"output_interactions.csv").is_file():
    pairs=pd.read_csv(tables/"output_interactions.csv")
    assert pairs.rep.is_unique
    for row in pairs.itertuples():
        arms=("native_none","native_write","priority_none","priority_write")
        slots=[]
        for arm in arms:
            trial=getattr(row,arm+"_run");tag=getattr(row,arm+"_tag")
            cell=marks[marks.run.eq(trial)&marks.tag.eq(tag)&marks.bytes.eq(64)]
            assert len(cell)==getattr(row,arm+"_count")
            if row.matched:
                assert cell.writeback_match.all() and cell.writeback_expected_bytes.eq(getattr(row,arm+"_bytes")).all()
            for metric,column in (("ready","main_to_after_us"),("main","main_to_before_us"),
                                  ("stream","before_to_after_us"),("device","device_us")):
                val=getattr(row,arm+"_"+metric)
                assert abs(cell[column].quantile(.95)-val)<1e-6 if len(cell) else pd.isna(val)
            records=[json.loads(line) for path in (root/"raw/unpacked"/trial).glob("wave-*/foreground.jsonl")
                     for line in path.read_text().splitlines()]
            found=[q for w in records if w["tag"]==tag for q in w["requests"]]
            assert len(found)==8
            slots.append([(q["sha"],tuple(q["tokens"])) for q in found])
        assert sum(len(set(s))==1 for s in zip(*slots))==row.exact_slots
        if row.matched:
            assert row.protocol and row.exact_slots==8 and row.native_write_bytes==row.priority_write_bytes>0
            assert row.native_none_bytes==row.priority_none_bytes==0
        for metric in ("ready","main","stream","device"):
            a,b,c,d=(getattr(row,arm+"_"+metric) for arm in arms)
            diff=(d-c)-(b-a)
            actual=getattr(row,"interaction_"+metric)
            assert abs(diff-actual)<1e-6 if pd.notna(diff) else pd.isna(actual)
    checks["verified_priority_and_writeback_output_quartets"]=int(pairs.matched.sum())
    if (tables/"output_intervals.csv").is_file():
        good=pairs[pairs.matched]
        intervals=pd.read_csv(tables/"output_intervals.csv",dtype={"seeds":str})
        for line in intervals.itertuples():
            vals=good[line.contrast+"_"+line.metric]
            assert vals.size==line.process_pairs and abs(vals.mean()-line.mean_us)<1e-6
            assert pd.notna(line.low_us)==pd.notna(line.high_us)==(vals.size>=3)
if (tables/"host_cupti.csv.gz").exists():
    host=pd.read_csv(tables/"host_cupti.csv.gz")
    assert host.three_way_ms.ge(0).all()
    for field in ("observed_ms","kernel_ms","bulk_ms"):
        assert (host.three_way_ms<=host[field]+1e-8).all()
    assert host.loc[host.direction.eq("none"),"three_way_ms"].eq(0).all()
    checks["host_tool_intervals"]=len(host)
if (tables/"natural_cupti_jobs.csv.gz").exists():
    burst=pd.read_csv(tables/"natural_cupti_jobs.csv.gz")
    windows=pd.read_csv(tables/"natural_cupti_windows.csv")
    assert not burst.duplicated(["run","job"]).any()
    assert len(burst)==windows.byte_matched_jobs.sum()
    assert burst.size_class.eq("long").sum()==windows.matched_longs.sum()
    assert (burst.size_class.eq("long") & burst.no_alternate_h2d_owner).sum()==windows.unambiguous_longs.sum()
    assert (burst.entries.gt(0)&burst.activities.gt(0)&burst.api_correlations.gt(0)).all()
    for col in ("api_before_first_ms","api_own_copy_overlap_ms"):
        assert burst[col].between(0,burst.api_union_ms+1e-6).all()
    assert (burst.api_own_copy_overlap_ms<=burst.copy_union_ms+1e-6).all()
    for col in ("kernel","d2h","other_h2d","other_copy","memset","visible","uncovered"):
        assert burst[col+"_before_first_ms"].between(0,burst.api_before_first_ms+1e-6).all()
    assert (burst.visible_before_first_ms+burst.uncovered_before_first_ms-burst.api_before_first_ms).abs().lt(1e-6).all()
    for col in ("kernel","d2h","other_h2d","other_copy","memset"):
        assert (burst[col+"_before_first_ms"]<=burst.visible_before_first_ms+1e-6).all()
    for event in ("arrival","first_submit"):
        assert windows[event+"_short_in_long"].between(0,windows[event+"_short_stamps"]).all()
    checks["natural_cupti_byte_matched_jobs"]=len(burst)
if (tables/"join_pairs.csv").exists():
    pairs=pd.read_csv(tables/"join_pairs.csv")
    assert pairs.byte_match.eq(pairs.actual.eq(pairs.expected) & pairs.ref_actual.eq(pairs.ref_expected)).all()
    checks["join_pairs_missing_load_counter"]=int(pairs[["actual","ref_actual"]].isna().any(axis=1).sum())
if (tables/"factorial.csv").exists():
    contrasts=pd.read_csv(tables/"factorial.csv")
    measured=contrasts[contrasts.bytes_pass]
    for role,field in (("arm","connector_h2d"),("ref","ref_connector_h2d")):
        assert measured[field].eq(measured.requested_bytes.where(measured[role].eq("restore"),0)).all()
    for run,group in contrasts.groupby("run"):
        prime_files=list((root/"raw/unpacked"/run).glob("wave-*/counter-prime.json"))
        assert len(prime_files)<=1
        label="original"
        if prime_files:
            prime=json.loads(prime_files[0].read_text())
            key="vllm:kv_offload_load_bytes_total"
            actual=(prime["after"][key]-prime["before"].get(key,0)) if key in prime["after"] else None
            assert prime["measured"]==actual and prime["expected"]==16*2**20
            assert prime["ok"]==(actual==prime["expected"] and prime["cold"]["tokens"]==prime["hot"]["tokens"])
            label="primed" if prime["ok"] else "prime_unverified"
        assert group.counter_protocol.eq(label).all()
    checks["factorial_pairs_missing_load_counter"]=int(contrasts[["connector_h2d","ref_connector_h2d"]].isna().any(axis=1).sum())
if (tables/"join_dma_interactions.csv").exists():
    inter=pd.read_csv(tables/"join_dma_interactions.csv")
    joins=pd.read_csv(tables/"joins.csv.gz",low_memory=False)
    assert not inter.duplicated(["run","B","L","S"]).any()
    approved=inter.peer_outputs & inter.joined_outputs & inter.bytes_pass
    if "wave_interaction_ms" in inter:
        assert inter.wave_interaction_ms.notna().eq(approved).all()
    for x in inter[approved].itertuples():
        arms=("resident_dma","resident","pure_dma","peer_only")
        g=joins[joins.run.eq(x.run)&joins.B.eq(x.B)&joins.L.eq(x.L)&joins.S.eq(x.S)&joins.arm.isin(arms)]
        assert g.h2d.eq(0).all() and g.injection_plan_match.eq(True).all()
        assert g.injected.eq(g.expected.where(g.arm.isin(("resident_dma","pure_dma")),0)).all()
        assert g.injected.eq(g.injected_verified).all() and g.injected.eq(g.injected_before_peer_end).all()
        for _,p in g.groupby(["role","id"]):
            assert p.sha.notna().all() and p.sha.nunique()==1
        front=g[g.role.eq("peers")]
        p=front.pivot(index="id",columns="arm",values="tct")
        assert len(p)==x.B and abs(((p.resident_dma-p.resident)-(p.pure_dma-p.peer_only)).median()-x.tct_interaction_ms)<1e-6
        ws=front.groupby("arm").end.max()-front.groupby("arm").start.min()
        assert abs(((ws.resident_dma-ws.resident)-(ws.pure_dma-ws.peer_only))/1e6-x.wave_interaction_ms)<1e-6
    checks["complete_four_arm_dma_interaction_sets"]=int(approved.sum())
    summaries=pd.read_csv(tables/"join_dma_intervals.csv",dtype={"seeds":str})
    for row in summaries.itertuples():
        seeds=set(map(int,row.seeds.split(",")))
        assert row.processes==len(seeds)
        if row.cohort=="followup":assert seeds<=set(range(5,12))
        if row.cohort=="pilot":assert seeds<={1,2,4}
if (tables/"counterfactual_device_windows.csv").exists():
    windows=pd.read_csv(tables/"counterfactual_device_windows.csv")
    assert not windows.duplicated(["run","tag"]).any()
    accepted=windows[windows.device_match]
    assert accepted.marker_stream.notna().all() and accepted.marker_bytes.eq(3217).all()
    assert accepted.content_checked_bytes.eq(accepted.expected_bytes).all()
    assert accepted.stream_h2d_bytes.eq(accepted.expected_bytes+accepted.marker_bytes).all()
    assert accepted.peer_full_gpu_hits.between(0,accepted.peer_count).all()
    assert accepted.donor_full_gpu_hits.between(0,accepted.donor_count).all()
    for larger,smaller in (("copy_union_ms","peer_intersection_ms"),("copy_union_ms","kernel_intersection_ms"),
                           ("peer_intersection_ms","peer_kernel_intersection_ms"),("kernel_intersection_ms","peer_kernel_intersection_ms")):
        assert accepted[smaller].between(0,accepted[larger]+1e-8).all()
    injected=accepted[accepted.expected_bytes.gt(0)]
    if len(injected):
        parts=pd.read_csv(tables/"counterfactual_device_parts.csv")
        for r in injected.itertuples():
            pair=parts[parts.run.eq(r.run)&parts.tag.eq(r.tag)].sort_values("index")
            assert list(pair["index"])==[0,1] and pair.byte_match.all()
            assert list(pair.observed_bytes)==[r.L*131072,r.S*131072]
            assert pair.expected_bytes.eq(pair.observed_bytes).all() and pair.activities.ge(1).all()
    checks["private_stream_counterfactual_windows_with_verified_injected_bytes"]=len(injected)
    marked=windows[windows.device_order_match & windows.expected_bytes.gt(0)]
    for row in marked.itertuples():
        capture=pd.read_csv(root/"raw/unpacked"/row.run/("cupti-counterfactual-"+row.tag)/"activities.csv",
                            usecols=["kind","name","stream","start","end","bytes","corr"])
        copies=capture[capture.kind.eq("copy")]
        marker=copies[copies.name.eq("1") & copies.bytes.eq(3217)]
        assert len(marker)==1
        stream=copies[copies.stream.eq(marker.iloc[0].stream)].sort_values("start")
        assert stream.name.eq("1").all() and list(stream.bytes)==[row.L*131072,row.S*131072,3217]
        assert stream["corr"].is_unique and (stream.end.iloc[:-1].to_numpy()<=stream.start.iloc[1:].to_numpy()).all()
        assert abs(row.marked_copy_ms-(stream.end-stream.start).iloc[:-1].sum()/1e6)<1e-6
        assert 0<=row.marked_copy_kernel_ms<=row.marked_copy_ms
        if row.device_match:
            assert abs(row.marked_copy_ms-row.copy_union_ms)<1e-6
            assert abs(row.marked_copy_kernel_ms-row.kernel_intersection_ms)<1e-6
    checks["counterfactual_injected_windows_verified_on_cupti_clock"]=len(marked)
if (tables/"issuer_pairs.csv").exists():
    issuer=pd.read_csv(tables/"issuer_pairs.csv")
    totals=pd.read_csv(tables/"issuer_intervals.csv")
    assert not issuer.duplicated(["run","frag","dir"]).any()
    assert (issuer.depth_bytes==4*32*issuer.frag).all()
    assert (issuer.finish_delta_us>=issuer.clock_delta_lo_us-1e-6).all()
    assert (issuer.finish_delta_us<=issuer.clock_delta_hi_us+1e-6).all()
    assert (issuer.thread_dispatch_us-issuer.inline_dispatch_us-issuer.dispatch_delta_us).abs().lt(1e-6).all()
    assert (2*issuer.samples_per_arm.sum()==totals.samples.sum() and totals.definitely_in_long.le(totals.samples).all())
    checks["issuer_comparison_samples"]=int(totals.samples.sum())
if (tables/"arb.csv.gz").exists():
    arbitration=pd.read_csv(tables/"arb.csv.gz")
    dual=arbitration[arbitration.short_bytes.gt(0)&arbitration.long_bytes.gt(0)]
    assert dual.short_amp.notna().eq(dual.short_control_samples.gt(0)).all()
    assert dual.long_amp.notna().eq(dual.long_control_samples.gt(0)).all()
    assert dual.jain_normalized.notna().eq(dual.short_amp.gt(0)&dual.long_amp.gt(0)).all()
    checks["arbitration_samples_with_both_reference_arms"]=int(dual.jain_normalized.notna().sum())
if (tables/"controlled_routes.csv").exists():
    routes=pd.read_csv(tables/"controlled_routes.csv")
    stages=pd.read_csv(tables/"controlled_stages.csv.gz")
    assert not routes.duplicated(["run","tag","rid"]).any()
    assert routes.sync_bytes.between(0,routes.submitted_bytes).all()
    assert routes.positive_sync.add(routes.positive_busy).le(routes.positive_policy_decisions).all()
    assert routes.requested_bytes.eq(routes.L.where(routes.role.eq("long"),routes.S)*131072).all()
    staged=stages.groupby(["run","rid"]).bytes.sum().to_dict()
    assert all(x.submitted_bytes==staged.get((x.run,x.rid),0) for x in routes.itertuples())
    for _,group in routes.groupby(["run","tag"]):
        confirmed=group.complete_jobs.all() and group.arm_counter_bytes.eq(group.submitted_bytes.sum()).all()
        assert group.arm_reconciled.eq(confirmed).all()
        if confirmed:assert group.full_request.eq(group.requested_bytes.eq(group.submitted_bytes)).all()
        else:assert group.full_request.isna().all()
    admitted=stages.dropna(subset=["admission"])
    assert admitted.unique_load_job.all() and admitted.first_positive_schedule.eq(admitted.admission).all()
    assert (admitted.admission>=admitted.arr).all()
    checks["controlled_restore_donors_byte_reconciled"]=int(routes.arm_reconciled.sum())
if (tables/"join_model_batches.csv").exists():
    batches=pd.read_csv(tables/"join_model_batches.csv")
    assert batches.observer.eq(1).all() and (batches.seen<=batches.expected).all()
    exclusive=batches[batches.extra.eq(0)]
    assert (exclusive.batches==exclusive.mixed+exclusive.donors_only+exclusive.peers_only).all()
    checks["controlled_arms_with_complete_batch_membership"]=int((exclusive.expected==exclusive.seen).sum())
if (tables/"physical_forward_pairs.csv").exists():
    forward=pd.read_csv(tables/"physical_forward_pairs.csv")
    assert not forward.duplicated(["run","B","L","S","background","arm","ref"]).any()
    fixed=forward[forward.matched_forward_sequence.eq(True)]
    assert (fixed.complete & fixed.slot_work_recorded & fixed.same_ordered_members.eq(True) & fixed.same_geometry.eq(True)).all()
    assert fixed.forwards.eq(fixed.ref_forwards).all()
    different=forward.complete & (forward.same_ordered_members.eq(False) | forward.same_geometry.eq(False))
    assert forward.loc[different,"matched_forward_sequence"].eq(False).all()
    if "restore_resident_verified" in forward:
        subset=forward[forward.restore_resident_verified.eq(True)]
        assert (subset.same_outputs & subset.complete & subset.ref_donors_gpu_resident.eq(True) &
                subset.same_peer_prefix_hits.eq(True) & subset.ref_h2d_bytes.eq(0)).all()
        for x in subset.itertuples():
            donors=routes[routes.run.eq(x.run) & routes.tag.eq(x.tag)]
            assert len(donors) and donors.full_request.eq(True).all() and x.h2d_bytes==donors.submitted_bytes.sum()
        checks["restore_resident_pairs_with_byte_prefix_and_output_proof"]=len(subset)
    checks["forward_sequence_pairs_with_worker_coverage"]=int(forward.complete.sum())
if (tables/"fixed_batch_pairs.csv").exists():
    fixed=pd.read_csv(tables/"fixed_batch_pairs.csv")
    assert not fixed.duplicated(["run","B","L","trial"]).any() and fixed.groupby("run").size().eq(12).all()
    strict=fixed[fixed.strict]
    assert (strict.observer.eq(1) & strict.input_output_match & strict.counters_match & strict.worker_prefix_and_bytes &
            strict.full_slot_data & strict.same_sequence.eq(True)).all()
    assert strict.restore_owner_bytes.eq(strict.L*131072).all() and strict.resident_owner_bytes.eq(0).all()
    assert strict.restore_bytes.eq(strict.restore_owner_bytes).all() and strict.resident_bytes.eq(0).all()
    assert strict.forwards.eq(strict.resident_forwards).all()
    checks["fixed_vllm_forward_sequence_pairs"]=len(strict)
if (tables/"split_ready_steps.csv").exists():
    steps=pd.read_csv(tables/"split_ready_steps.csv")
    assert not steps.duplicated(["run","step"]).any()
    assert (steps.worker_seen<=steps.sent).all()
    assert steps.loc[steps.observer.eq(0),"worker_seen"].eq(0).all()
    checks["engine_split_steps"]=len(steps)
if (tables/"backend_dependency.csv").exists():
    backend=pd.read_csv(tables/"backend_dependency.csv")
    axes=["access_order","dependency","fragment","trial"]
    assert not backend.duplicated(["run",*axes]).any()
    assert backend.groupby("run").size().eq(36).all()
    assert backend.source_sha256.nunique()==1 and backend.verified.all()
    assert backend["bytes"].eq(971*2**21).all()
    assert (backend.entries*backend.fragment==backend["bytes"]).all()
    assert (backend.copy_after_ms>=backend.copy_before_ms).all()
    paired=pd.read_csv(tables/"backend_contrasts.csv")
    assert len(paired)==8 and paired.processes.eq(backend.run.nunique()).all()
    for order,data in backend.groupby("access_order"):
        targets=paired[paired.access_order.eq(order)].set_index("condition")
        for metric in ("thread_ms","wall_ms","copy_after_ms"):
            medians=data.groupby(["run","dependency","fragment"])[metric].median().unstack("fragment")
            per_run=(medians[2**16]-medians[2**21]).unstack("dependency")
            per_run["dependent_minus_independent"]=per_run.dependent-per_run.independent
            assert all(abs(targets.loc[c,metric]-per_run[c].mean())<1e-6 for c in per_run.columns)
    checks["byte_verified_backend_trials"]=len(backend)
if (tables/"protocol_pairs.csv").exists():
    pairs=pd.read_csv(tables/"protocol_pairs.csv")
    strict=pairs[pairs.protocol_pass]
    if len(strict):
        for field in ("args_sha","max_model_len","prior_waves","relay_limit","keepalive"):
            assert strict[field].notna().all() and strict[field].eq(strict["ref_"+field]).all()
        assert strict.matched.between(0,strict.sessions).all()
        ttl=strict[strict["mode"].eq("ttlhigh")]
        assert ttl.ttl_enabled.all() and not ttl.ref_ttl_enabled.any()
        assert ttl.client_read_timeout.eq(ttl.ref_client_read_timeout).all()
        repaired=ttl[ttl.ref_mode.eq("readnativerepair")]
        assert pd.to_numeric(repaired.keepalive).eq(.75).all()
    checks["configuration_matched_pairs"]=len(strict)
    if (tables/"source_slo_sessions.csv.gz").exists():
        source_slo=pd.read_csv(tables/"source_slo_sessions.csv.gz")
        expected=strict[strict["mode"].eq("gpumatched") & strict.ref_mode.eq("native") & strict.N.eq(-4)]
        group_keys=["gpu_run","native_run","B","gap","wait"]
        groups=source_slo.groupby(group_keys)
        assert set(groups.groups)==set(expected[["run","ref_run","B","gap","wait"]].itertuples(index=False,name=None))
        for (gpu_run,native_run,b,gap,wait),g in groups:
            assert len(g)==g.session.nunique()==b
            source=g.sort_values("session").set_index("session")
            tokens=[]
            for label,run_id in (("gpu",gpu_run),("native",native_run)):
                def select_wave(df):
                    return df[df.run.eq(run_id)&df.B.eq(b)&df.N.eq(-4)&df.gap.eq(gap)&df.wait.eq(wait)]
                times=select_wave(sess).set_index("session").loc[source.index]
                calls=select_wave(req).sort_values("arr").groupby("session")
                assert source[label+"_requests"].eq(calls.size().reindex(source.index)).all()
                assert source[label+"_success"].eq(times.success).all()
                assert (source[label+"_tct_ms"]-times.TCT_ms).abs().lt(1e-6).all()
                tokens.append({sid:list(zip(v.input_sha,v.output_sha)) for sid,v in calls
                               if v.final_usage.eq(1).all() and v[["input_sha","output_sha"]].notna().all().all()})
            assert all(bool(exact)==(sid in tokens[0] and tokens[0][sid]==tokens[1].get(sid))
                       for sid,exact in source.exact.items())
        normal=source_slo[source_slo.observer.eq(0)]
        checks["source_slo_normal_session_pairs"]=len(normal)
        checks["source_slo_normal_matched_successes"]=int((normal.exact & normal.gpu_success & normal.native_success).sum())
if (tables/"reservation_interactions.csv").is_file():
    quartets=pd.read_csv(tables/"reservation_interactions.csv")
    modes=("cascadebase","cascadecap","cascadeblock","cascadeblockcap")
    matched_path=tables/"reservation_matched_sessions.csv.gz"
    details=pd.read_csv(matched_path) if matched_path.is_file() else pd.DataFrame()
    expected_details=0
    for group in quartets[quartets.protocol].itertuples():
        runs=[getattr(group,mode) for mode in modes]
        arms=waves[waves.run.isin(runs)].set_index("run",verify_integrity=True).loc[runs]
        assert list(arms["mode"])==list(modes) and arms.rep.eq(group.rep).all() and arms.observer.eq(group.observer).all()
        for metric in ("load_GiB","store_GiB","wall_s","preemptions","goodput180","new_GiB_s","max_new_GiB","evictions"):
            a,b,c,d=arms[metric]
            true=(d-c)-(b-a)
            actual=getattr(group,"interaction_"+metric)
            assert pd.isna(actual) if pd.isna(true) else abs(actual-true)<1e-6
        for mode,trial in zip(modes,runs):
            traced=revisits[revisits.run.eq(trial)].dropna(subset=["confirmed_job","other_session_async_alloc_evictions","async_alloc_evictions"])
            n=getattr(group,mode+"_checked_restore_jobs")
            if traced.empty:
                assert pd.isna(n) and pd.isna(getattr(group,mode+"_cross_session_pages_GiB"))
                continue
            assert len(traced)==traced.confirmed_job.nunique()==n and group.observer==1
            loaded=traced.confirmed_h2d_bytes.sum()/2**30
            own=traced.async_alloc_evictions.sum()/512
            other=traced.other_session_async_alloc_evictions.sum()/512
            assert (loaded,own,other)==tuple(getattr(group,mode+"_"+field) for field in
                ("linked_pages_GiB","allocator_pages_GiB","cross_session_pages_GiB"))
            assert 0<=other<=own<=loaded<=arms.at[trial,"load_GiB"]+1e-8
            readers=set(traced.loc[traced.other_session_async_alloc_evictions.gt(0),"rid"])
            row_ids=req[req.run.eq(trial)].set_index("rid",verify_integrity=True)
            assert len(row_ids)==getattr(group,mode+"_calls")
            assert len(readers)==getattr(group,mode+"_cross_readers")
            assert row_ids.loc[list(readers),"session"].nunique()==getattr(group,mode+"_cross_sessions")
        sequences=[]
        for trial in runs:
            observations={}
            for name,rows in req[req.run.eq(trial)].sort_values("arr").groupby("session"):
                if rows.final_usage.eq(1).all() and rows[["input_sha","output_sha"]].notna().all().all():
                    observations[name]=list(zip(rows.input_sha,rows.output_sha))
            sequences.append(observations)
        common={name for name,seq in sequences[0].items() if all(obs.get(name)==seq for obs in sequences[1:])}
        assert len(common)==group.matched
        expected_details+=len(common)
        matched=details
        for field in ("rep","observer","B","N","gpu","cpu","gap","wait"):
            if len(matched):matched=matched[matched[field].eq(getattr(group,field))]
        assert len(matched)==len(common)
        if len(matched):
            assert set(matched.session)==common and matched.session.is_unique
            for mode,trial in zip(modes,runs):
                original=sess[sess.run.eq(trial)].set_index("session").loc[matched.session,"TCT_ms"]
                assert abs(original.to_numpy()-matched[mode].to_numpy()).max()<1e-6
            diff=(matched.cascadeblockcap-matched.cascadeblock)-(matched.cascadecap-matched.cascadebase)
            assert diff.sub(matched.interaction_ms).abs().lt(1e-6).all()
            assert abs(diff.median()-group.tct_interaction_ms)<1e-6
    assert len(details)==expected_details
    if (tables/"reservation_intervals.csv").is_file():
        intervals=pd.read_csv(tables/"reservation_intervals.csv",dtype={"seeds":str})
        for interval_row in intervals.itertuples():
            measured=quartets[quartets.protocol]
            for field in ("observer","B","N","gpu","cpu","gap","wait"):
                measured=measured[measured[field].eq(getattr(interval_row,field))]
            measured=measured.dropna(subset=[interval_row.metric])
            vals=measured[interval_row.metric]
            assert len(vals)==measured.rep.nunique()==interval_row.processes
            assert interval_row.seeds==",".join(map(str,sorted(measured.rep)))
            assert interval_row.positive==vals.gt(0).sum() and abs(interval_row.mean-vals.mean())<1e-6
            assert pd.notna(interval_row.low)==pd.notna(interval_row.high)==(len(vals)>=3)
    checks["protocol_verified_reservation_quartets"]=int(quartets.protocol.sum())
    checks["four_way_output_matched_sessions"]=expected_details
if (tables/"software_pending_waits.csv").exists():
    pending=pd.read_csv(tables/"software_pending_waits.csv")
    stages=pd.read_csv(tables/"controlled_stages.csv.gz")
    slices=pd.read_csv(tables/"software_slices.csv.gz")
    modules=pd.read_csv(tables/"runtime_modules.csv")
    assert not pending.duplicated(["run","tag"]).any()
    accepted=pending[pending.verified]
    assert accepted.observer.eq(1).all() and accepted.loaded_limits.all()
    assert accepted.measured_bytes.eq(accepted.expected_bytes).all()
    for row in accepted.itertuples():
        module=modules[modules.run.eq(row.run) & modules.name.eq("vllm.v1.kv_offload.cpu.gpu_worker")]
        assert module.sha256.eq(row.worker_sha).any()
        pair=stages[stages.run.eq(row.run) & stages.job.isin([row.long_job,row.short_job])].set_index("job")
        assert len(pair)==2 and not pair.sync.any() and pair.poll_ok.all()
        assert pair.loc[row.short_job,"rid"]==row.short_rid
        assert pair.loc[row.short_job,"start"]==row.first_short_submit
        assert pair.loc[row.long_job,"end"]==row.last_long_submit_end
        assert pair.bytes.sum()==row.expected_bytes and pair.bytes.eq(pair.poll_bytes).all()
        assert abs(row.short_host_wait_ms-max(0,row.first_short_submit-row.short_handoff_end)/1e6)<1e-6
        assert 0<=row.long_backend_union_in_wait_ms<=row.short_host_wait_ms
        assert row.long_slices_with_one_follower<=row.long_slices_in_wait<=row.long_slices
        long=slices[slices.run.eq(row.run) & slices.job.eq(row.long_job)].sort_values("offset")
        assert len(long)==row.long_slices and long.entries.sum()==row.long_entries
        assert long.offset.eq(long.entries.cumsum()-long.entries).all()
    checks["verified_two_job_software_queue_traces"]=len(accepted)
if (tables/"preset_pairs.csv").exists():
    presets=pd.read_csv(tables/"preset_pairs.csv")
    accepted=presets[presets.fixed_length_audited]
    assert presets.audited.eq(presets.fixed_length_audited & presets.same_outputs).all()
    assert accepted[["same_args","same_generator","same_history","full_lengths","loaded_limits"]].all().all()
    assert accepted.worker_sha.notna().all() and accepted.worker_sha.eq(accepted.ref_worker_sha).all()
    assert accepted.actual_bytes.eq(accepted.ref_bytes).all() and accepted.actual_bytes.eq(accepted.expected_bytes).all()
    assert accepted.store_bytes.notna().all() and accepted.store_bytes.eq(accepted.ref_store_bytes).all()
    restores=pd.read_csv(tables/"joins.csv.gz",low_memory=False).query("arm=='restore'")
    for pair in accepted.itertuples():
        arms=restores[restores.B.eq(pair.B)&restores.L.eq(pair.L)&restores.S.eq(pair.S)]
        match=arms[arms.run.eq(pair.run)].merge(arms[arms.run.eq(pair.ref_run)],on=["role","id"],validate="one_to_one")
        changed=match.sha_x.ne(match.sha_y)
        assert len(match)==pair.slots==pair.B+2 and changed.sum()==pair.differing_slots
        assert (changed & match.role.eq("donors")).sum()==pair.differing_donors
        for prefix,side in (("","x"),("ref_","y")):
            for i,role in ((0,"long"),(1,"short")):
                q=match[match.role.eq("donors")&match.id.eq(i)].iloc[0]
                delay=(q["start_"+side]-q["returned_"+side])/1e6+q["ttft_"+side]
                assert abs(delay-getattr(pair,prefix+role+"_ms"))<1e-5
    checks["paired_patch_presets_with_matching_history_and_bytes"]=len(accepted)
    checks["paired_patch_presets_with_identical_outputs"]=int(accepted.same_outputs.sum())
    traced=presets[presets.verified_wait_pair]
    if len(traced):
        waits=pending[pending.verified].set_index(["run","B","L","S"],verify_integrity=True)
        for pair in traced.itertuples():
            values=[waits.loc[(trial,pair.B,pair.L,pair.S),"short_host_wait_ms"] for trial in (pair.run,pair.ref_run)]
            assert pair.observer==1 and pair.full_lengths and pair.same_args and pair.same_history and pair.same_generator
            assert pair.actual_bytes==pair.ref_bytes==pair.expected_bytes
            assert abs(pair.delta_host_wait_ms-(values[0]-values[1]))<1e-6
        summaries=pd.read_csv(tables/"preset_intervals.csv",dtype={"wait_seeds":str})
        for s in summaries[summaries.wait_processes.notna()].itertuples():
            group=traced[traced["mode"].eq(s.mode) & traced.reference.eq(s.reference) & traced.B.eq(s.B)
                         & traced.L.eq(s.L) & traced.S.eq(s.S) & traced.gpu.eq(s.gpu) & traced.cpu.eq(s.cpu)
                         & traced.background.eq(s.background)]
            if s.cohort=="fixed_length":group=group[group.fixed_length_audited]
            elif s.cohort=="identical_tokens":group=group[group.audited]
            else:assert s.cohort=="verified_host_wait"
            assert len(group)==group.rep.nunique()==s.wait_processes
            assert s.wait_seeds==",".join(map(str,sorted(group.rep)))
            assert abs(s.delta_host_wait_ms-group.delta_host_wait_ms.mean())<1e-6
            assert s.wait_increases==group.delta_host_wait_ms.gt(0).sum()
            assert pd.notna(s.host_wait_low)==pd.notna(s.host_wait_high)==(len(group)>=3)
        checks["paired_software_wait_process_conditions"]=len(traced)
if (tables/"layout_runtime.csv").exists():
    layouts=pd.read_csv(tables/"layout_runtime.csv")
    closed=layouts[layouts.completed]
    block=closed[closed["mode"].isin(["blockmajor","blockverify"])]
    if len(block):
        assert block.gpu_layout.eq("BLHNC").all() and block.regions.gt(0).all()
        assert block.group_refs.gt(0).all() and block.region_min_bytes.gt(0).all()
    checks_v=block[block["mode"].eq("blockverify")]
    if len(checks_v):
        assert checks_v.checked_jobs.gt(0).all() and checks_v.checked_jobs.eq(checks_v.digest_matches).all()
        assert checks_v.sample_bytes.gt(0).all()
    assert closed.loc[closed["mode"].eq("gpumatched"),"gpu_layout"].eq("LBHNC").all()
    checks["startup_gpu_layout_records"]=int(closed.gpu_layout.notna().sum())
if (tables/"tail_boundary.csv.gz").exists():
    tail=pd.read_csv(tables/"tail_boundary.csv.gz")
    assert not tail.duplicated(["run","rid"]).any()
    assert tail.prompt.mod(16).eq(0).all() and tail.local.eq(tail.prompt-16).all()
    proof=tail.external.eq(16)&tail.job_count.eq(1)&tail.worker_checked.eq(1)&tail.submitted_bytes.eq(2**21)
    assert tail.verified_page.eq(proof).all()
    cut=tail[tail.local_policy.eq(True)]
    assert cut["mode"].eq("taillocal").all() and cut.external.eq(0).all() and cut.used_cap.eq(0).all()
    checks["aligned_final_pages_with_verified_single_job"]=int(proof.sum())
    checks["aligned_final_page_queries_with_verified_local_policy"]=len(cut)
if (tables/"oracle_prefix_replay.csv.gz").exists():
    from cache_prefix import replay
    prefix=pd.read_csv(tables/"oracle_prefix_replay.csv.gz")
    assert not prefix.duplicated(["run","rid","publication","lookup_clock"]).any()
    assert prefix.gpu_prefix.between(0,prefix.combined_prefix).all()
    assert prefix.combined_prefix.le(prefix.unlimited_prefix).all() and prefix.unlimited_prefix.le(prefix.prompt_pages).all()
    assert prefix.combined_anywhere.between(prefix.combined_prefix,prefix.prompt_pages).all()
    assert prefix.cpu_pages_in_prefix.between(0,prefix.combined_prefix-prefix.gpu_prefix).all()
    assert prefix.loc[prefix.cpu_pages.eq(0),"cpu_pages_in_prefix"].eq(0).all()
    at_entry=prefix[prefix.lookup_clock.eq("engine_arrival")]
    cells=at_entry.pivot(index=["run","rid"],columns="publication",values="unlimited_prefix")
    assert len(cells)==pd.read_csv(tables/"oracle_cache.csv").prompts.sum()
    assert cells.response_end.le(cells.first_or_end).all() and cells.first_or_end.le(cells.first_or_arrival).all()
    assert cells.first_or_arrival.le(cells.arrival).all()
    entry=at_entry[at_entry.publication.eq("response_end")]
    trace=entry.merge(req[["run","rid","final_usage","ttft","end"]],on=["run","rid"])
    assert len(trace)==len(entry) and trace.publisher.eq(trace.final_usage.eq(1)).all()
    assert trace.source_first_ns.notna().eq(trace.publisher & trace.ttft.notna()).all()
    assert trace.loc[trace.publisher,"source_end_ns"].eq(trace.loc[trace.publisher,"end"]).all()
    actual=prefix[prefix.lookup_clock.eq("first_gpu_query_end")].merge(entry,on=["run","rid"],suffixes=("","_entry"),validate="one_to_one")
    assert actual.lookup_ns.ge(actual.lookup_ns_entry).all()
    assert actual.unlimited_prefix.ge(actual.unlimited_prefix_entry).all()
    checks["cache_prefix_trace_queries"]=len(cells)
    checks["cache_prefix_queries_with_gpu_lookup_clock"]=len(actual)
    checks["cache_prefix_requests_with_publication_time_sensitivity"]=int(cells.arrival.gt(cells.response_end).sum())
    # Capacity two keeps only pages 2 and 3; neither extends the leading prompt prefix.
    cases=[(1,"a",[1,2,3]),(2,"b",[1,2,3]),(4,"c",[1,2,3]),(6,"d",[1,2,3])]
    sample={(r["rid"],r["publication"],r["lookup_clock"]):r for r in replay(cases,{"a":(3,6)},1,1,{"d":7})}
    assert sample["b","arrival","engine_arrival"]["unlimited_prefix"]==3
    assert sample["b","first_or_arrival","engine_arrival"]["unlimited_prefix"]==0
    assert sample["c","first_or_end","engine_arrival"]["combined_anywhere"]==2
    assert sample["c","first_or_end","engine_arrival"]["combined_prefix"]==0
    assert sample["d","response_end","engine_arrival"]["unlimited_prefix"]==0
    assert sample["d","response_end","first_gpu_query_end"]["unlimited_prefix"]==3
if (tables/"recompute_calibration.csv").exists():
    calibration=pd.read_csv(tables/"recompute_calibration.csv")
    assert not calibration.duplicated(["run","tokens","trial"]).any()
    offsets=pd.read_csv(tables/"oracle_decisions.csv.gz")
    assert offsets.jobs_with_admission.between(0,offsets.observed_load_jobs).all()
    complete=offsets.observed_load_jobs.eq(offsets.jobs_with_admission)
    priced=offsets.modeled_recompute_ms.notna()
    assert offsets.direct_wait_opportunity_ms.notna().eq(complete & priced).all()
    assert (offsets.loc[priced,"choice_ms"]-offsets.loc[priced,["ideal_dma_ms","modeled_recompute_ms"]].min(axis=1)).abs().lt(1e-6).all()
    residual=offsets[complete & priced]
    assert (residual.direct_wait_opportunity_ms-(residual.own_observed_wait_ms-residual.choice_ms).clip(lower=0)).abs().lt(1e-6).all()
    checked=calibration[calibration.cache_observed]
    if len(checked):
        proof=(checked.cold_queries.eq(checked.tokens+1) & checked.hot_queries.eq(checked.tokens+1) &
               checked.cold_hits.eq(0) & checked.hot_hits.eq(checked.tokens))
        assert checked.cache_verified.eq(proof).all()
    assert not calibration.loc[~calibration.cache_observed,"cache_verified"].any()
    eligible=calibration[calibration.match & calibration.cache_verified & calibration.observer.eq(0)]
    estimates=offsets[offsets.cpu_only_pages.gt(0) & offsets.modeled_recompute_ms.notna()]
    assert offsets.extra_load_ms_to_tie.notna().eq(offsets.cpu_only_pages.gt(0) & priced).all()
    assert (estimates.extra_load_ms_to_tie-(estimates.modeled_recompute_ms-estimates.ideal_dma_ms)).abs().lt(1e-6).all()
    assert offsets.dma_faster_seeds.between(0,offsets.cost_seed_count).all()
    cost_range=estimates[estimates.cost_seed_count.gt(0)]
    assert cost_range.recompute_seed_min_ms.le(cost_range.recompute_seed_max_ms).all()
    assert cost_range.ideal_dma_ms.lt(cost_range.recompute_seed_min_ms).eq(cost_range.dma_faster_seeds.eq(cost_range.cost_seed_count)).all()
    for layout,group in estimates.groupby("gpu_layout",dropna=False):
        seeds=eligible[eligible.gpu_layout.eq(layout)].groupby("tokens").rep.nunique()
        lengths=seeds[seeds>=3].index
        assert len(lengths) and group.cpu_only_pages.mul(16).le(lengths.max()).all()
    checks["gpu_recompute_calibration_processes"]=calibration.loc[calibration.match & calibration.observer.eq(0),"run"].nunique()
    checks["cache_verified_calibration_trials"]=int(eligible.shape[0])
    checks["cache_verified_calibration_processes"]=eligible.run.nunique()
    checks["positive_page_cost_estimates"]=len(estimates)
status=json.loads((root/"raw/campaign-status.json").read_text())
if all("planned_waves" in g for g in status["groups"].values()):
    from trace_analysis import get,raw,wave_inventory
    accepted=set();standalone=set()
    selected,_=wave_inventory(raw)
    for wave_dir in selected:
        config=get(wave_dir.parent/"config.json")
        wave=[v for v in config["waves"] if wave_dir.name=="wave-"+"-".join(map(str,v))]
        assert len(wave)==1
        accepted.add((config["rep"],config["mode"],config["gpu"],config["cpu"],int(config["observe"]),*wave[0]))
    for folder in raw.iterdir():
        if (folder/".verified").is_file() and (folder/"done.json").is_file():
            standalone.add(get(folder/".condition.json")["label"])
    planned=set();standalone_plan=set()
    for g in status["groups"].values():
        requested=set(map(tuple,g["planned_waves"]));programs=set(g["planned_standalone"])
        assert len(requested)==g["waves_planned"] and len(programs)==g["standalone_planned"]
        assert requested-accepted==set(map(tuple,g["missing_waves"]))
        assert programs-standalone==set(g["missing_standalone"])
        assert len(requested & accepted)==g["waves_accepted"] and len(programs & standalone)==g["standalone_accepted"]
        planned.update(requested);standalone_plan.update(programs)
    checks["unique_planned_wave_keys_verified_from_archives"]=len(accepted & planned)
    checks["unique_planned_standalone_keys_verified_from_archives"]=len(standalone & standalone_plan)
    full=planned<=accepted and standalone_plan<=standalone
    assert status["final"]==(status["coordinator_finished"] and full)
    if status["final"]:assert all(g["iteration_finished"] for g in status["groups"].values())
(root/"tables/audit.json").write_text(json.dumps(checks,indent=2)+"\n")
print(checks)
