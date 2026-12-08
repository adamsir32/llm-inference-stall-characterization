"""Observe or retain request pages only when the native async scheduler drains a satisfied fence."""
from collections import deque
from threading import local
import kvhooks as k


def install(installers, observed):
    thread = local()

    def wrap(name, attach):
        previous = installers.get(name)
        def apply(mod):
            if previous:
                previous(mod)
            attach(mod)
        installers[name] = apply

    def manager(mod):
        def pop(fn, self, request):
            blocks = fn(self, request)
            if blocks:
                if not hasattr(self, "_pressure_pending_returns"):
                    self._pressure_pending_returns = {}
                self._pressure_pending_returns[id(blocks)] = request.request_id
            return blocks
        k.around(mod.KVCacheManager, "pop_blocks_for_free", pop)

    def scheduler(mod):
        def drain(fn, self):
            if not self.deferred_frees or self.deferred_frees[0][0] > self.processed_step_seq:
                return fn(self)
            manager = self.kv_cache_manager
            owners = getattr(manager, "_pressure_pending_returns", {})
            eligible = deque()
            for fence, blocks in self.deferred_frees:
                if fence > self.processed_step_seq:
                    break
                eligible.append((blocks, owners.get(id(blocks)), fence))
            thread.drain = manager, eligible, self.processed_step_seq
            try:
                result = fn(self)
                if eligible:
                    raise RuntimeError("native fence drain did not return its eligible prefix")
                return result
            finally:
                thread.drain = None
        k.around(mod.Scheduler, "_drain_deferred_frees", drain)

    def pool(mod):
        def free(fn, self, ordered_blocks, *args, **kwargs):
            context = getattr(thread, "drain", None)
            if not context or self is not context[0].block_pool:
                return fn(self, ordered_blocks, *args, **kwargs)
            manager, eligible, processed = context
            blocks, owner, fence = eligible.popleft()
            thread.drain = None
            try:
                if not owner:
                    return fn(self, ordered_blocks, *args, **kwargs)
                # Check object identity and order before applying a request-specific lease.
                actual = list(ordered_blocks)
                if len(actual) != len(blocks) or any(a is not b for a,b in zip(actual,reversed(blocks))):
                    raise RuntimeError("native deferred return no longer matches the request's block sequence")
                if hasattr(manager, "pressure_hold_released"):
                    manager.pressure_hold_released(owner,blocks,"deferred")
                result = fn(self, actual, *args, **kwargs)
                del manager._pressure_pending_returns[id(blocks)]
                if observed:
                    cached = [b for b in blocks if not b.is_null and b.block_hash is not None]
                    k.emit("release_deferred",rid=owner,released=len(blocks),cached=len(cached),
                           evictable=sum(b.ref_cnt==0 for b in cached),fence=fence,processed_step=processed)
                return result
            finally:
                thread.drain = context
        k.around(mod.BlockPool, "free_blocks", free)

    wrap("vllm.v1.core.kv_cache_manager", manager)
    wrap("vllm.v1.core.sched.scheduler", scheduler)
    wrap("vllm.v1.core.block_pool", pool)
