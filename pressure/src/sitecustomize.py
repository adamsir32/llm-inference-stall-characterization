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
        if not os.getenv("KV_EVENT_DIR"):kvhooks.installers={}
        install_adaptive(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_TTL"):
        import kvhooks
        from retention import install as add_retention
        if not os.getenv("KV_EVENT_DIR"):kvhooks.installers={}
        add_retention(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_TTL") or os.getenv("PRESSURE_REUSE_EVICTIONS"):
        import kvhooks
        from deferred_release import install as observe_fenced_returns
        observe_fenced_returns(kvhooks.installers,bool(os.getenv("KV_EVENT_DIR")))
    if os.getenv("PRESSURE_RESERVED_LIMIT"):
        import kvhooks
        from phasehooks import byte_cap
        if not os.getenv("KV_EVENT_DIR"):kvhooks.installers={}
        byte_cap(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_IO"):
        import kvhooks
        from iohooks import install as instrument_outputs
        if not os.getenv("KV_EVENT_DIR"):kvhooks.installers={}
        instrument_outputs(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_NOTICE"):
        import kvhooks
        from early_notify import install as install_notification
        if not os.getenv("KV_EVENT_DIR"):kvhooks.installers={}
        install_notification(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_COUNTERFACT"):
        import kvhooks
        from counterfactual import install as install_control_copy
        if not os.getenv("KV_EVENT_DIR"):kvhooks.installers={}
        install_control_copy(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_SPLIT_READY"):
        import kvhooks
        from split_ready import install as isolate_ready
        if not os.getenv("KV_EVENT_DIR"):kvhooks.installers={}
        isolate_ready(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("PRESSURE_RUNTIME_PROBE"):
        import kvhooks
        from runtime_probe import install as record_runtime
        if not os.getenv("KV_EVENT_DIR"):kvhooks.installers={}
        record_runtime(kvhooks.installers,bool(os.getenv("KV_EVENT_DIR")))
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    if os.getenv("KV_EVENT_DIR") or os.getenv("PRESSURE_ONLY_NEW"):
        import kvhooks
        from allocations import install as checkout_counter
        checkout_counter(kvhooks.installers,bool(os.getenv("KV_EVENT_DIR")))
    if os.getenv("PRESSURE_LAYOUT_LOG"):
        import kvhooks
        from layout_geometry import install as capture_layout
        if not os.getenv("KV_EVENT_DIR"):kvhooks.installers={}
        capture_layout(kvhooks.installers)
        bootstrap=bootstrap.replace('if os.getenv("KV_EVENT_DIR"):', 'if True:')
    exec(compile(bootstrap,str(old/"sitecustomize.py"),"exec"))
