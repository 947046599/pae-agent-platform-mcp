---
name: "community-daily"
description: "按模型或特性读取社区日报最近的 PR。分析性能且 Profiling 已认出模型时主动查询。PR 编号、标题和链接只能来自 search_community_prs。"
---

# 社区日报最近 PR

用 `search_community_prs` 读取社区日报近期 PR。MCP 直接访问公开上游，自动缓存 10 分钟；上游失败时继续使用最近一次成功数据。用户没指定时间时不要传 `days`，接口默认近 30 天；用户说了具体天数再传 `days`，最长 30。需要立即检查上游更新时调用 `refresh_community_daily`，30 秒内的重复刷新会复用缓存。不要编造编号、标题或链接。Issue 条数和支持标记不在此工具范围内。

- 用户问某个模型或特性最近合入了什么：`model` 用模型 id 或名称，`feature` 用特性 id 或名称。至少给一个。
- 分析性能：当前 Profiling 上下文 `overview.model` 有值时，用这个 id 作为 `model`，并传 `category=performance`。`items` 对应社区日报的「性能」分类：标题或标签里出现性能、perf、optim、吞吐。`relatedFeatures` 是同一窗口里命中特性目录、但没有被标成性能的 PR。图模式、量化、MTP、投机解码、KV 卸载这类特性经常改变耗时，要分开说明；它们的 `categoryName` 以返回值为准，通常仍是「功能」。不要把性能当作特性目录去查，也不要把这些特性 PR 改标成性能。耗时、层和算子仍只来自 profiling-query。社区 PR 只作背景，不要把 PR 说成这次 Profiling 变慢的原因。
- 每条 PR 的 `categoryName` 就是模型页上的词条：修复、功能、性能、其他。文档和提问归在其他。
- 返回 `ambiguous: true` 时，列出 `candidates` 请用户收窄，不要从候选里猜一条 PR。
- 接口失败、没有 `overview.model`，或一个名字对上多个模型时，性能结论照常给出，并说明没能唯一对应到社区日报。
