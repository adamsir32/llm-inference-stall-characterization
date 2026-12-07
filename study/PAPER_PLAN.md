# Figures for the hardware work survey

| Figure | Comparison | Denominator and source |
|---|---|---|
| Kernel time | Granite, Llama BF16, Llama FP8 across independent prompts and two-stage Agent | Exclusive device or host intervals in the traced request/Agent wall window |
| Executed work and traffic | BF16 and FP8 QKV at prefill and decode, plus native full forward | Useful matrix products, physical tensor ops, HBM and L2 counters |
| Expert routing | B1/8/16/32 distributions, estimated padded tile work, measured end-to-end effect | Exact routed rows and CTA grid for the real expert kernel |
| Prefix and verification | Whole dense wave with physical shared/private pages, independent sparse layer and speculation | Paired wall time with fixed logical inputs; each denominator labeled |
