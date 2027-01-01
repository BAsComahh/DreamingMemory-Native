# Dreaming Memory

**让一次召回带回同一事件的几条线索。**<br>
[原生接口](../docs/native-events.md) · [开发记录](https://github.com/BAsComahh/DreamingMemory-Native/commits/history/native-development/) · [报告问题](https://github.com/BAsComahh/DreamingMemory-Native/issues)

Dreaming 是基于 [LivingMemory](https://github.com/lxfight-s-Astrbot-Plugins/astrbot_plugin_livingmemory) 的非官方实验项目，面向 AstrBot 私聊。它在检索前整理同一个人的同一件事，保留每条事实的来源日期，允许按批次撤销。

> **当前阶段 · 隔离测试**<br>
> 这里维护的是包含 Dreaming 改动的 LivingMemory 源码。插件标识仍与上游相同。请勿覆盖现用插件、接入已有记忆库或与原版并装。尚未发布可供日常使用的安装包。

## 如果只剩一个召回名额

| 来源 | 整理前的合成记录 |
| --- | --- |
| 12 月 2 日，A | 布景从西门领。另借了一本剧本。 |
| 12 月 5 日，B | 布景用完归还到东库。 |

当用户问“布景在哪儿领、用完还到哪儿”时，单独命中 A 或 B 都只能回答一半。

整理后，**“布景从西门领。布景用完归还到东库。”** 有自己的索引，命中它就能在一个名额里带回两条事实。借剧本的记录单独保留。A 和 B 归档，撤销时恢复仍然有效的事实。来源日期记录的是材料来自哪一天，实际发生时间仍以原文为准。

这解决的是证据能否一起出现。检索仍可能排错，模型也可能读错。可以查看[日期、更正与撤销测试](../tests/test_event_dates.py)和[归档近邻占满候选的回归测试](../tests/test_graph_event_retrieval.py)。

## 怎么工作

1. **挑选材料。** 宿主在同一私聊和人格下选取有效事实。一次空闲整理需要至少 11 篇合格来源、3 小时无活动，按本地时间 03:00 至 05:00 的窗口执行。错过窗口可由宿主在启动时显式补查。
2. **只让分组器选原句。** 本地分组器返回片段序号。宿主复核归属、版本和覆盖情况。无关的余片独立保留，没有合适的组就不写入。
3. **先建立索引，再切换。** 新事件就绪后，宿主切换可检索状态并记录回执。需要撤销时，按同一范围从最近一批开始。已过期或遗忘的事实不会因撤销而复活。

宿主需要显式调用 [`dream_preview` 和 `dream_once`](../docs/native-events.md)。仓库没有自动启用的后台服务。相关实现见[空闲整理](../core/dreaming.py)、[事件写入](../core/managers/event_merge.py)和[中断恢复](../core/event_staging.py)。

## 怎么验证

在全新的 [AstrBot v4.30.4 测试宿主](https://github.com/AstrBotDevs/AstrBot/tree/a5fc0afea9277c586f21d366b618a239c438451d) 副本中，将本仓检出到 `data/plugins/astrbot_plugin_livingmemory`。使用 Python 3.12、Node 24，参照[依赖清单与测试步骤](workflows/test.yml)准备环境。测试只用合成数据，隔离用户目录、配置和网络。以下命令在插件目录执行。

~~~bash
python -m pytest -q tests/test_event_dates.py tests/test_graph_event_retrieval.py
python -m pytest -q tests/test_dream_once.py tests/test_event_staging_integrity.py
~~~

[固定候选 aa3c825e](https://github.com/BAsComahh/DreamingMemory-Native/commit/aa3c825e364c2410a4bf22af7cf085ef466806f7) 的 Linux 离线验收包含整个插件的 1,951 项后端测试、237 项前端测试和 2 项单独运行的检索评估。语句覆盖率 87.85%。Windows 另有 9 项定向验证。以上为该版本的历史结果，其中包含上游测试。未验证真实模型的分组质量、线上回复收益或旧库原地迁移。

## 维护与来源

后续开发使用 **`main`**。正式接入前还需核对 [LivingMemory #595](https://github.com/lxfight-s-Astrbot-Plugins/astrbot_plugin_livingmemory/pull/595) 的合入结果和宿主版本。

- [上游基础和提案](https://github.com/BAsComahh/DreamingMemory-Native/compare/bc3d7f07a6f836cf48d1d5e5b793b1a39dd145a8...4f0aa693c36ea96b5d8985b8c28152cb19216c39) 保留 LivingMemory 原作者与贡献者的历史。仓库累计提交数包含这部分工作。
- [原生开发过程](https://github.com/BAsComahh/DreamingMemory-Native/compare/4f0aa693c36ea96b5d8985b8c28152cb19216c39...d3ecacccf6687e1afa2832da1986316fd24e1ef7) 记录了从空闲预览到恢复、隔离与删除保护的五次开发提交。`history/native-development` 仅供追溯。
- [候选相对 #595 的完整改动](https://github.com/BAsComahh/DreamingMemory-Native/compare/4f0aa693c36ea96b5d8985b8c28152cb19216c39...aa3c825e364c2410a4bf22af7cf085ef466806f7) 包含上述工作和后续修复。两条开发线共享同一起点，无需叠加安装。

欢迎提交能用合成材料复现的问题。请勿上传真实聊天、记忆、数据库、账号标识、密钥或原始日志。

本仓保留 [LivingMemory 原始说明](../README.md)、原作者版权和第三方声明，按 [GNU AGPL v3](../LICENSE) 提供源码。Dreaming 对记忆整理、检索与管理界面的修改见 2026 年 12 月 31 日的固定候选及后续 Git 记录。
