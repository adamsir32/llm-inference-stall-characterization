import os
from pathlib import Path
import sys
old=Path(os.environ["HISTORY"])/"src" if os.environ.get("HISTORY") else None
if old:
    sys.path.append(str(old))
    if os.environ.get("KV_EVENT_DIR"):
        from phasehooks import install
        install()
        if os.getenv("PRESSURE_META"):
            import kvhooks
            def metadata(module):
                def record(fn,self,x,out):
                    result,timing=kvhooks.timed(fn,self,x,out)
                    kvhooks.emit("sm_meta",bytes=int(x.nbytes),**timing)
                    return result
                kvhooks.around(module.SmMetadataCopy,"copy",record)
            kvhooks.installers["vllm.v1.worker.gpu.buffer_utils"]=metadata
        if os.getenv("PRESSURE_CASCADE"):
            from cascade import install as track_evictions
            import kvhooks
            track_evictions(kvhooks.installers)
    bootstrap=(old/"sitecustomize.py").read_text()
    # Preserve all requested lightweight interventions when several share an import hook.
    lightweight=("PRESSURE_ADAPTIVE","PRESSURE_TTL","PRESSURE_RESERVED_LIMIT","PRESSURE_IO","PRESSURE_NOTICE",
                 "PRESSURE_COUNTERFACT","PRESSURE_SPLIT_READY","PRESSURE_RUNTIME_PROBE","PRESSURE_LAYOUT_LOG","PRESSURE_TAIL_PAGE")
    if not os.getenv("KV_EVENT_DIR") and any(os.getenv(flag) for flag in lightweight):
        import kvhooks
        kvhooks.installers={}
    if os.getenv("PRESSURE_BURST_LIB"):
        import kvhooks
        from burst_profile import install as observe_natural_restores
        observe_natural_restores(kvhooks.installers)
    if os.getenv("PRESSURE_EARLY_PROBE"):
        import kvhooks
        from readiness import install_probe
        install_probe(kvhooks.installers)
    if os.getenv("PRESSURE_ADAPTIVE"):
        import kvhooks
        from readiness import install_adaptive
        install_adaptive(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_TTL"):
        import kvhooks
        from retention import install as add_retention
        add_retention(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_TTL") or os.getenv("PRESSURE_REUSE_EVICTIONS"):
        import kvhooks
        from deferred_release import install as observe_fenced_returns
        observe_fenced_returns(kvhooks.installers,bool(os.getenv("KV_EVENT_DIR")))
    if os.getenv("PRESSURE_RESERVED_LIMIT"):
        import kvhooks
        from phasehooks import byte_cap
        byte_cap(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_IO"):
        import kvhooks
        from iohooks import install as instrument_outputs
        instrument_outputs(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_NOTICE"):
        import kvhooks
        from early_notify import install as install_notification
        install_notification(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_COUNTERFACT"):
        import kvhooks
        from counterfactual import install as install_control_copy
        install_control_copy(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_SPLIT_READY"):
        import kvhooks
        from split_ready import install as isolate_ready
        isolate_ready(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_RUNTIME_PROBE"):
        import kvhooks
        from runtime_probe import install as record_runtime
        record_runtime(kvhooks.installers,bool(os.getenv("KV_EVENT_DIR")))
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("KV_EVENT_DIR") or os.getenv("PRESSURE_ONLY_NEW"):
        import kvhooks
        from allocations import install as checkout_counter
        checkout_counter(kvhooks.installers,bool(os.getenv("KV_EVENT_DIR")))
    if os.getenv("PRESSURE_LAYOUT_LOG"):
        import kvhooks
        from layout_geometry import install as capture_layout
        capture_layout(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_TAIL_PAGE"):
        import kvhooks
        from tail_page import install as select_tail_page
        select_tail_page(kvhooks.installers,os.environ["PRESSURE_TAIL_PAGE"]=="local",bool(os.getenv("KV_EVENT_DIR")))
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    exec(compile(bootstrap,str(old/"sitecustomize.py"),"exec"))
