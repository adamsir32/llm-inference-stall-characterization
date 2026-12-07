# H100 上的 LLM 与 Agent 推理停顿

本分支测量真实推理的计算量、访存量及硬件资源利用，逐项核对工作量与端到端收益。[冗余工作普查](study/REPORT.md) · [独立 HTML](study/index.html) · [复现说明](study/REPRODUCE.md)

**Phase 2 根因分析**跟踪真实 CUDA Graph 的前驱、KV 恢复准入与热点 CTA，包含三批独立测量、反例及适用边界。[中文报告](phase2/REPORT.md) · [独立 HTML](phase2/index.html) · [复现说明](phase2/REPRODUCE.md)

[中文实验报告](REPORT.md) · [独立 HTML](https://adamsir32.github.io/llm-inference-stall-characterization/) · [复现与数据字典](REPRODUCE.md)

在同一张 H100 PCIe 上对 Llama-3.1-8B 与 Granite MoE 1B 运行 vLLM 和 SGLang。原始记录包括真实 HTTP 流、引擎 step、CPU 线程计数、设备活动、KV 恢复与调度通知以及 NCU 计数。REPORT.md 区分请求损失、必要依赖和未知空窗，保留失败的对照。

- [results](results) 保存本轮新采集的时间戳、输出摘要、性能事件和环境。
- [reference](reference) 保存同机历史正对照及其来源、SHA-256。
- [tables](tables) 保存可重算的时间账本、波次和逐请求统计。
- [figures](figures) 提供 PNG 与矢量 PDF。下载仓库根目录的 [index.html](index.html) 可以离线阅读含全部图表的报告。
