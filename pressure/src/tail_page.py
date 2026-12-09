"""Limit one aligned prompt-tail lookup through the installed connector's native token budget."""
def eligible(config,state):
    req=state.req
    page=config.tokens_per_hash
    return (page==16 and len(config.kv_group_configs)==1 and config.kv_group_configs[0].tokens_per_chunk==page
            and req.num_tokens==req.num_prompt_tokens and req.num_tokens>page and req.num_tokens%page==0
            and state.num_locally_computed_tokens==req.num_tokens-page
            and req.get_max_cache_hit_length()==req.num_tokens-1)


def install(installers,local,observe):
    import kvhooks
    name="vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler"
    old=installers.get(name)
    def instrument(module):
        if old:old(module)
        def lookup(fn,self,req_status,max_num_new_tokens=None):
            applies=eligible(self.config,req_status)
            cap=0 if applies and local else max_num_new_tokens
            value=fn(self,req_status,cap)
            if applies and local and value not in (0,None):raise RuntimeError("native zero-token cap returned a hit")
            if applies and observe:
                kvhooks.emit("tail_page_lookup",rid=req_status.req.request_id,prompt=req_status.req.num_prompt_tokens,
                             local_tokens=req_status.num_locally_computed_tokens,selected_local=local,
                             input_cap=max_num_new_tokens,used_cap=cap,external=value)
            return value
        kvhooks.around(module.OffloadingConnectorScheduler,"_lookup",lookup)
    installers[name]=instrument
