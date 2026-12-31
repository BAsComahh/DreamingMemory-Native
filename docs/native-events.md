# 私聊事件离线合并与撤销（实验）

当 A、B 记录同一事件时，可以提前为二者的有效事实建立一份有独立向量的记忆 X。只命中 X 就能在一个名额内取回这组事实。A、B 归档保留，可按批次撤销。若只想在注入时组合本轮已命中的事实，请使用[私聊原子事实分组](./organize-service.md)。

**只在断网、独占的隔离实例上使用，先保留完整的未改动副本。** 这是宿主内部的维护入口，未注册为插件服务、工具、聊天命令或定时任务。`plugin:atom-events` 不授予这个写入能力。

## 运行条件

- 由受信任的宿主绑定单个私聊和人格，将记忆作用域设为 `session`，开启人格过滤、图记忆和原子记忆。停用重排，停止其他读写和自动维护，不在消息回调中执行。宿主负责实例独占和操作者授权。
- 检索事件或已撤销的来源须同时提供原始私聊和对应人格。附加读取范围不能替代原始会话。缺少这一条件时，主动检索和按 ID 查证据也不会返回这些记录。
- 将同一个本地嵌入实例装入主向量库和图向量库，传给 `offline_events`。宿主须确认其只使用本地模型，并由该提供商声明 `livingmemory_offline = True`。这个标志是宿主的承诺，不能代替网络隔离。维护期间拒绝切换提供商。
- **活动批次和待清理批次会阻止整个实例重建索引**，包括启动检查触发的重建。需要重建时，先撤销全部活动批次、完成清理并退出维护。不要用旧版本打开实验库。

## 两条合成记忆

假设 A 有“剧场布景从西门领取”和一条无关的借书记录，B 有“布景归还到东库”。先在隔离实例上预览，核对返回的有效原子、次序与日期。示例的分组固定，实际分组可以来自已核验的模型决定。模型只能选择序号。

```python
manager = plugin.initializer.consolidation_manager
engine = plugin.initializer.memory_engine
scope = dict(origin="host:FriendMessage:alice", persona="tea")
ids = [a, b]
async with manager.offline_events(**scope, local_embedding=local_provider) as events:
    page = await events.preview(ids)
    # 仅在 items 与上述三条原子逐一对应时提交。
    groups = [
        [None, [[a, 0], [b, 0]]],
        ["standalone", [[a, 1]]],
    ]
    result = await events.merge(ids, page["revision"], "fixture-001", groups)
x, loan = result["ids"]
hits = await engine.search_memories(
    "布景在哪里领", k=1, session_id=scope["origin"], persona_id=scope["persona"]
)
# 检查命中 ID 和有效正文，不能假设查询一定会把 x 排在第一。
async with manager.offline_events(**scope, local_embedding=local_provider) as events:
    undo = await events.undo(result["batch"])
assert undo["undone"] and not undo.get("cleanup_pending")
```

一次选择 2–20 篇同一私聊和人格的来源，开启图记忆及原子。只在当前有效事实中分组。每篇只要参与整理，就要有跨篇事件且有效原子完整覆盖一次。无关的连续片段单列，未选文档不动。每批最多 20 个输出，使用宿主的单条注入长度限制。没有外部正文写入或二次摘要。已参与公开分组的来源不混用。

## 本地增量预览

同一独占实例里，可以先让宿主查一次哪些记忆可供整理。此实验只读，未注册系统计划、开机钩子、聊天入口或模型调用。

```python
from datetime import datetime

async def review_once(events, *, startup=False):
    return await events.dream_preview(now=datetime.now().astimezone(), startup=startup)

async def confirm(events, page, reviewed_groups, *, startup=False):
    # 在同一次离线操作中复核，然后按原接口提交人工核准的计划。
    checked = await events.dream_preview(
        now=datetime.now().astimezone(), startup=startup, expected=page["ticket"]
    )
    if checked["status"] != "ready":
        return checked
    ids = [item["id"] for item in checked["items"]]
    return await events.merge(
        ids, checked["revision"], checked["request_id"], reviewed_groups
    )
```

- 当地 03:00 至 05:00 前可查。当天错过窗口，只有宿主显式传入 `startup=True` 才会补查。两种情况都要求同一私聊的会话活动和最近落库消息距今满三小时。没有可信的两个时间值时停止。测试时传入的时钟只模拟准入和日期，原子有效期仍由宿主实时时钟判断。
- 按创建时间和 ID 从早到晚选同一私聊、人格下的 11–20 篇候选。跳过已分组、已合并、已撤销恢复的来源和有单个事实超出注入上限的文档。候选并不保证有适合合并的事件。没有合适的分组就不提交。未选来源和无法拆开的超长原文留在原处。
- 仅 `ready` 返回正文和复核凭据。`outside`、`unknown`、`busy`、`few` 表示时段、活动证据、空闲时长或数量未达要求。`changed` 须丢弃旧计划。`maintenance` 须检查暂存或清理状态。同一范围和当地日期只复用一个请求号，合并成功或随后撤销均返回 `done`，单纯预览不会消耗当天机会。
- 复核凭据只用于发现变化，不能作为写入许可或锁。两次调用之间不可有其他写入。宿主的手动 `merge` 入口不会替调用者检查聊天活动。已落库的时间无法证明在线队列为空，也无法阻止另一进程在复核后写入。

## 本地一次性分组与写入

仅在上述断网独占实例使用。由宿主显式调用一次，未安装计划任务、开机服务或网络客户端。宿主提供可信的本地异步分组器，声明 `livingmemory_offline = True`，该声明不能替代网络隔离。它接收一个 JSON 字符串，包含指令和 `documents` 数组。每篇只含日期标签、有效原句列表以及是否已审阅的 `reviewed` 标记。答复只允许当前页的序号引用，例如 `{"groups":[["1.1","3.2"]]}` 将第一篇首条与第三篇第二条连成事件。未引用的整篇留存，参与合并的来源中其余事实独立保留。

```python
from datetime import datetime

async with manager.offline_events(**scope, local_embedding=local_provider) as events:
    result = await events.dream_once(
        local_planner, clock=lambda: datetime.now().astimezone(), startup=False
    )
    if result["status"] == "merged":
        batch = result["receipt"]["batch"]  # 需要时由宿主在相同范围调用 events.undo(batch)
```

沿用预览的时段、安静时长和 11 篇门槛，数量按同一范围合格且未合并的原文计算。优先选最多 20 篇未看版本。若当前只有 1–10 篇新版本，最多补两篇已看原文作关联线索，不能只合并已看的内容。没有新版本则不调分组器。人工预览与显式合并仍然独立。

- 仅明确的 `{"groups":[]}` 返回 `kept`。它和成功的 `merged` 都会记录这次看过的版本摘要值，原句不会复制进进度表。合并回执与进度在同一事务完成。当天再调用会报告 `done`，有合并记录时附当前回执。同日撤销不自动重做。
- 分组前先按私聊和人格占用当天的一次机会。超时、非法分组、取消、中断或输入变化均不标记已看，原文仍能召回。当天不自动重发，后续报告 `attempted`，次日满足条件才可重试。发生异常先检查本地回执与未完成的暂存，不要更换请求号绕过检查。
- 分组器最多等待 60 秒，等待期间释放宿主维护锁。返回后复核来源和活动，在正式切换时持有同一会话库的写锁并再次检查。它只约束经此实例落库的消息，不能替代真实在线聊天的队列与并发控制。

## 生效和回退

- LM 为事件与独立片段各建自己的文档及索引。待切换的条目先以不可召回的归档状态写入。校验索引、版本、归属及有效期成功后，在同一数据库事务内切换状态、转移原子归属并保存回执。原件保留，原有向量和检索索引也会占用磁盘。活跃条数可能增加。
- 同一请求重用原参数查询结果。更换内容须使用新请求号。只允许按同一范围从后往前撤销。撤销会移回同一批原子，保留其当前状态和有效期，已过期或遗忘的事实不会重新激活。不要用单篇“恢复归档”来撤销。
- 撤销先提交归属和可见性，再核验本批输出的身份、正文、状态与原子归属，清理这些输出的文档向量、全文及图索引。归档文档仍在。若返回 `cleanup_pending=True`，原子已归还，排名可能仍受影响。暂停其他维护，检查隔离副本。故障排除后在同一范围再次调用 `events.undo(batch)`，只会续做清理。若文档标识或正文已变，不手工按数字 ID 删除。
- 命中整理过的文档或撤销后的来源时，日常检索只返回当前有效的事实、来源日期和身份。撤销后仅恢复在有效原句中逐字出现的话题标签。主动检索即使指定 `include_source=True` 也不附旧原文。维护者仍可独立核对原件。保留的 A、B 旧索引仍有机会影响底层候选排名，不能保证每个能召回 A 的问题都能召回 X。
- 撤销后仍会标记已恢复的来源，避免重新分类时让旧事实复活。普通编辑、归档、恢复及语义整合会拒绝或跳过受管文档。撤销还原的是原子归属和日常检索资格，如需还原全部原始文件，请使用操作前的副本。
- 进程中断可能留下不可召回的暂存文档。发现未完成的暂存、来源或产物被修改、缺少原子或索引时，停止操作并保留副本核对。不要另起请求强行覆盖。导入导出、并发编辑和其他外部写入不在此工作流内。
- 仅验证日常自动注入和原生搜索等明确列出的入口。管理员查看原始文档时仍可看到留存文本。不要将实验库交给旧版本打开。
