"""Relate repeated prompt restores to the previous request's actual GPU page release and next lookup."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import accumulate

import pandas as pd
from trace_analysis import jsonl, raw, rid, save, tables


def run():
    requests = pd.read_csv(tables / "requests.csv.gz", low_memory=False)
    selected = requests[(requests.observer == 1) & (requests.jobs > 0)
                        & (requests.earlier_same_input == 1)]
    result = []
    for run_id, group in selected.groupby("run"):
        needed = set(group.rid) | set(group.prior_same_rid)
        events = defaultdict(list)
        batches = []
        for file in (raw / run_id).glob("engine-*.jsonl"):
            for event in jsonl(file):
                kind = event["kind"]
                if kind == "batch":
                    n = event["evicted"]
                    batches.append((event["start"], event["end"], n if isinstance(n, int) else len(n)))
                elif kind in ("release", "release_deferred", "engine_arrival", "lookup", "gpu_hit", "revisit"):
                    key = rid(event["rid"])
                    if key in needed:
                        events[key, kind].append(event)
        batches.sort()
        starts = [b[0] for b in batches]
        ends = [b[1] for b in batches]
        if any(a > b for a, b in zip(ends, starts[1:])):
            raise ValueError("overlapping scheduler steps in a single-rank service")
        evicted = list(accumulate((b[2] for b in batches), initial=0))
        for request in group.itertuples():
            current = request.rid
            previous = request.prior_same_rid
            releases = events[previous, "release"] + events[previous, "release_deferred"]
            release = max(releases, key=lambda e: e["t"], default={})
            arrivals = events[current, "engine_arrival"]
            queries = events[current, "lookup"]
            first_query = min((e["start"] for e in queries),default=None)
            first_gpu = min((e["t"] for e in events[current, "gpu_hit"]),default=None)
            lookup = min((e for e in queries if (e["external_tokens"] or 0) > 0),
                         key=lambda e: e["start"], default={})
            r, a, q = release.get("t"), min((e["t"] for e in arrivals), default=None), lookup.get("start")
            row = {name: getattr(request, name) for name in
                   ("run","rep","mode","gpu","cpu","B","N","gap","wait","session","rid","prior_same_rid",
                    "jobs","loaded","prior_same_gap_ms","prior_same_usage","final_usage","prior_same_output")}
            row.update(previous_releases=len(releases),release_path=release.get("kind"),prior_release_ns=r, arrival_ns=a, lookup_ns=q,
                       positive_on_first_query=(q==first_query) if q is not None else None,
                       arrival_to_first_query_ms=(first_query-a)/1e6 if first_query is not None and a is not None else None,
                       arrival_to_first_gpu_lookup_end_ms=(first_gpu-a)/1e6 if first_gpu is not None and a is not None else None,
                       release_cached=release.get("cached"), release_evictable=release.get("evictable"),
                       gpu_hit_tokens_at_lookup=lookup.get("local_tokens"), cpu_hit_tokens_at_lookup=lookup.get("external_tokens"),
                       release_to_lookup_ms=(q-r)/1e6 if r is not None and q is not None else None,
                       release_to_arrival_ms=(a-r)/1e6 if r is not None and a is not None else None,
                       arrival_to_lookup_ms=(q-a)/1e6 if q is not None and a is not None else None)
            if r is not None and q is not None and q >= r:
                lo = bisect_left(starts, r)
                hi = max(lo, bisect_right(ends, q))
                row.update(whole_schedule_steps=hi-lo, global_evicted_pages=evicted[hi]-evicted[lo])
                # The outer revisit hook emits after the inner lookup returns, in the same scheduler thread.
                revisits = [e for e in events[current, "revisit"] if e.get("lookup_start") is not None
                            and e["lookup_start"] <= q <= e["lookup_end"] and "eviction_time_bins" in e]
                if len(revisits) == 1:
                    event = revisits[0]
                    width = event["bin_ns"]
                    bins = event["eviction_time_bins"]
                    row.update(checked_hashes=event["checked"], observed_evicted_hashes=event["matched"],
                               last_evicted_before_release=sum(n for b,n in bins if (b+1)*width <= r),
                               last_evicted_after_release=sum(n for b,n in bins if b*width >= r),
                               eviction_time_ambiguous=sum(n for b,n in bins if b*width < r < (b+1)*width))
                    if sum(n for _,n in bins) != event["matched"]:
                        raise ValueError("eviction timestamp counts disagree")
            result.append(row)
    save("reuse_lifetime.csv.gz", result)
    print("repeat restores linked to engine events", len(result))


if __name__ == "__main__":
    run()
