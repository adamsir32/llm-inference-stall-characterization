"""CUDA graph wall-on-device timing. Each repetition averages repeated graph replays."""
import csv
import os
import random
from pathlib import Path
import torch

OUT = Path(os.environ["OUT"])
OUT.mkdir(exist_ok=True, parents=True)

def write(name, rows):
    if not rows:
        raise ValueError(name)
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = fn()
    return graph, result

def measure(arms, reps=35, inner=20):
    graphs = {name: capture(fn) for name, fn in arms.items()}
    for g, _ in graphs.values():
        for _ in range(10):
            g.replay()
    torch.cuda.synchronize()
    schedule = list(graphs)
    rng = random.Random(327)
    rows = []
    for rep in range(reps):
        rng.shuffle(schedule)
        for name in schedule:
            graph = graphs[name][0]
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(inner):
                graph.replay()
            end.record()
            end.synchronize()
            rows.append(dict(arm=name, rep=rep, inner=inner, us=start.elapsed_time(end)*1000/inner))
    return rows
