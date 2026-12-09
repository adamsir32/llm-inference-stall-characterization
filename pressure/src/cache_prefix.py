"""Replay the arrival and publication of complete prompt pages on fixed request traces."""
from collections import OrderedDict


def prefix_length(pages, available):
    for pos, page in enumerate(pages):
        if page not in available:
            return pos
    return len(pages)


def refresh(cache, capacity, pages):
    if capacity==0:return
    for page in pages:
        if page in cache:
            cache.move_to_end(page)
        else:
            cache[page]=None
            if len(cache)>capacity:cache.popitem(last=False)


def replay(ordered, milestones, gpu_capacity, cpu_capacity, first_gpu_query):
    """No intra-request materialization. A lookup precedes any publication tied at the same timestamp."""
    pages_for={rid:pages for _,rid,pages in ordered}
    schedules=[(strategy,"engine_arrival") for strategy in ("arrival","first_or_arrival","first_or_end","response_end")]
    schedules.append(("response_end","first_gpu_query_end"))
    for strategy,clock in schedules:
        events=[]
        for at,rid,_ in ordered:
            query=at if clock=="engine_arrival" else first_gpu_query.get(rid)
            if query is not None and query>=at and (rid not in milestones or query<=milestones[rid][1]):
                events.append((query,0,rid))
            if rid in milestones:
                first,end=milestones[rid]
                if end<at or (first is not None and not at<=first<=end):raise ValueError("publisher timestamps out of order")
                when={"arrival":at,"first_or_arrival":first if first is not None else at,
                      "first_or_end":first if first is not None else end,"response_end":end}
                events.append((when[strategy],1,rid))
        gpu=OrderedDict();combined=OrderedDict();published=set()
        for at,publication,rid in sorted(events):
            pages=pages_for[rid]
            if publication:
                refresh(gpu,gpu_capacity,pages)
                refresh(combined,gpu_capacity+cpu_capacity,pages)
                published.update(pages)
                continue
            gpu_prefix=prefix_length(pages,gpu)
            combined_prefix=prefix_length(pages,combined)
            unlimited=prefix_length(pages,published)
            cpu_pages=sum(page not in gpu for page in pages[:combined_prefix])
            first,end=milestones.get(rid,(None,None))
            yield dict(rid=rid,publication=strategy,lookup_clock=clock,lookup_ns=at,publisher=rid in milestones,
                       source_first_ns=first,source_end_ns=end,
                       prompt_pages=len(pages),gpu_prefix=gpu_prefix,combined_prefix=combined_prefix,
                       unlimited_prefix=unlimited,cpu_pages_in_prefix=cpu_pages,
                       combined_anywhere=sum(page in combined for page in pages))
