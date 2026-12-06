# H100 上的 LLM 与 Agent 推理停顿

[中文实验报告](REPORT.md) · [独立 HTML](https://adamsir32.github.io/llm-inference-stall-characterization/) · [复现与数据字典](REPRODUCE.md)

在同一张 H100 PCIe 上对 Llama-3.1-8B 与 Granite MoE 1B 运行 vLLM 和 SGLang。原始记录包括真实 HTTP 流、引擎 step、CPU 线程计数、设备活动、KV 恢复与调度通知以及 NCU 计数。REPORT.md 区分请求损失、必要依赖和未知空窗，保留失败的对照。

- [results](results) 保存本轮新采集的时间戳、输出摘要、性能事件和环境。
- [reference](reference) 保存同机历史正对照及其来源、SHA-256。
- [tables](tables) 保存可重算的时间账本、波次和逐请求统计。
- [figures](figures) 提供 PNG 与矢量 PDF。下载仓库根目录的 [index.html](index.html) 可以离线阅读含全部图表的报告。
