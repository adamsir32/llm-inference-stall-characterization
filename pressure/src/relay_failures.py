"""Describe incomplete agent waves with both an upstream disconnect and a recorded client HTTP 500."""
import hashlib
import json


def confirmed_disconnects(trial):
    failure=trial/"failure.json"
    proxy=trial/"proxy.log"
    if not failure.exists() or "closed-loop client exit" not in failure.read_text() or not proxy.exists():return []
    log=proxy.read_bytes()
    errors=sum(line.startswith(b"aiohttp.client_exceptions.ServerDisconnectedError:") for line in log.splitlines())
    if not errors:return []
    checksum=hashlib.sha256(log).hexdigest()
    cfg=json.loads((trial/"config.json").read_text())
    rows=[]
    for wave in sorted(trial.glob("wave-*")):
        if (wave/"after.json").exists():continue
        codes=wave/"exit.json"
        exits=json.loads(codes.read_text()) if codes.is_file() else {}
        for result in sorted(wave.glob("*/raw_traces/*/*/result.json")):
            data=result.read_bytes()
            if "500 Internal Server Error" not in str(json.loads(data).get("error","")):continue
            slot=result.relative_to(wave).parts[0]
            rows.append(dict(attempt=trial.name,mode=cfg["mode"],rep=cfg["rep"],observer=int(cfg["observe"]),
                             wave=wave.name,slot=slot,exit_code=exits.get(slot),http_status=500,
                             upstream_disconnect_errors=errors,proxy_sha256=checksum,
                             result_sha256=hashlib.sha256(data).hexdigest()))
    return rows
