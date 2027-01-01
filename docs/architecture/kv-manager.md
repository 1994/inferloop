# 第 8 章 KV Cache 与前缀复用

KV 管理分为 scheduler 的逻辑页预算和 backend owner 的物理页 / 私有状态。共享前缀生命周期由 `PrefixCache<V, M>` 管理，`M: PrefixPolicy` 选择匹配与最近使用索引表示，
`PrefixReuse<V>` 实现后端的获取/恢复操作。`KvPages<P>` 在此之上组合 BlockPool，
为共享页提供 lease 适配；CUDA 则提供连续设备快照适配。公共层不调用 CUDA / Metal API。

## 共享前缀生命周期与扩展

```text
PrefixCache<V, M>
  publication / exact-token guards / compatibility / byte & entry budget / LRU / counters
  M: PrefixPolicy
    BlockHash      块指纹身份/查找 + 树形 recency（共享页默认）
    SnapshotScan   实例内 ID / 快照扫描 + 可复用容量的 recency 队列（CUDA）
  PrefixReuse<V>
    PageReuse      clone 快照句柄并原子 retain 共享页
    CUDA Restore   恢复 target/draft/FP8/hidden，settle 设备复制
```

- `PrefixSnapshot<V>` 只包含 tokens、字节报价和后端 payload；`V` 不要求 Clone 或页 lease。
  发布必须已越过设备完成边界。被拒绝、替换或淘汰的 payload 返回给 owner：页适配器 release
  cache 自己的引用，独占设备快照由 CUDA 正常销毁。CUDA 以 32 token 的 KV 块为发布单位：常规每 4096 tokens 发布一次，请求带
  `prefix_boundary` 时，运行时把该处向下取整到页，让一个 prompt chunk 恰好止于此并标记
  `publish_prefix`，后端在那里额外发布快照。槽位常驻（home）序列从槽位按块表导出快照，
  恢复时用 `SlotPool::bind` 散写回自己的槽位；私有序列仍用连续快照，两种快照布局相同、可互相恢复。
- matcher 从只读 `PrefixSearch` 取得候选；公共候选迭代器先检查 maximum、完整 token 前缀相等
  和后端兼容性，再交给策略选择最长候选。CUDA 不需要为了共用生命周期而逐块哈希长 query。
- 复用按“匹配兼容候选 → 后端获取/恢复 → 成功提交 hit/reused_tokens/LRU”执行。
  后端返回错误或没有兼容项时，源快照仍在缓存，预算与 LRU 不改变；lookups 记录实际查询尝试。
  CUDA 的 unknown/poisoned/slot/home/非 logits 状态在查询前排除。
- hook 的成功边界由后端资源协议定义：共享页是获取有效 lease 后返回句柄，Metal 随后在 command
  buffer 编码复制；CUDA 当前同步恢复并 drain 后返回。失败时后端须回滚自己的引用/排队工作，
  或将部分恢复的 destination 标为 poisoned 并 settle 复制，公共层不虚构 GPU fence 完成。
- 不兼容的长快照不阻止选取较短的兼容快照。CUDA 不 take/reinsert，也不在兼容性检查前增加 hit。
  两种策略使用相同 publication、资源 hook、统计和 LRU 语义。`PrefixRecency` 只定制
  最近使用索引的表示，不参与预算、资源释放或 hit 提交；CUDA 的成功查询不新增树节点分配。
  扫描策略发布时按完整 tokens 去重，使用不复用的实例内 ID，不计算长 token 指纹。
  被淘汰 payload 由 `RetiredPrefixes` 返回，单个退休项内联，避免 CUDA 单项替换的临时 Vec 分配。

## 所有权与操作

| 操作 | 合约 |
|---|---|
| `page_growth` / `prepare_append` | O(1) growth 报价；原子预留新增页与共享尾页 COW，返回复制计划 |
| `fork_pages` | 保留共享 lease，不复制完整 KV |
| `attach_prefix` | 匹配 namespace 与最长完整块前缀，原子取得引用 |
| `publish_prefix` | cache 取得独立引用，LRU 淘汰只释放自身所有权 |
| `pin` / `release` | GPU copy / reader 期间保留；最后一个 fence 与引用归零后可回收 |
| `inspect` / `check_owners` | 冷路径核对 unique block、refcount、generation、owner 与 cache |

lease 为 `(OwnerId, index, generation)`，跨池、旧 generation 和重复确认都会被拒绝。pool owner 不可 clone，页表使用设备 `u32` index。逻辑增页是批次事务：物理编码失败时回滚新增 lease 与页表；已发布的设备操作保留其 pin 直到 fence。引用计数校验使用固定 marker，append / COW 使用常驻 lease scratch。分配证据范围见 [CPU 性能测量](../zh/engineering/quality-gates.md)。

## StateRecipe 与预算

加载期从编译图生成 checked `StateRecipe`，分别布局私有 conv / delta、hidden / logits、tokens / page table / probes、host mirror / readback / lease 与共享 KV block。Metal 用 recipe 分配和报价，reset 复用已分配 buffer。

CUDA 为 target 与 MTP draft 各编译一份只含物理张量的 recipe：conv、linear attention 与 sparse raw ring 按实际存储宽度计入，attention KV 按 FP8 或半精度编码取对应宽度，KV 页账本与 admission 读取同一份 `kv_block_bytes()`。验证 lane 的 recurrent 副本由 recipe 区域乘 `1 + verify` 得到，sparse raw ring 不复制；读回、token、page table 与 host mirror 仍由程序报价和 arena 管理，所以 recipe 不带 auxiliary 区域。

准入保留私有状态与最大 token / page descriptor 容量，KV 按实际计算增页。单请求最大计算长度必须能独占页池，tenant 配额按最坏 token / page 数计算；只分配零 KV 的准入不能被当作零状态内存。

```text
available_blocks = free_blocks + unpinned_cache_only_blocks
```

active 与 cache 可以共享同一块，容量按 unique block 统计；pinned cache-only 不可回收。压力下先淘汰 cache-only，再由调度策略选择安全的重算 victim。恢复前缀时先映射 cache 持有的页，只为复制恢复的行增页；在匹配之前按整个 prompt 增页会先回收请求自己要复用的前缀。CUDA 槽位增长缺页时，先把最久未用的快照停放到主机层再收回它的页；分页快照与主机层之间逐个缓存搬运，恢复时直接写入该槽独占的页再发布。没有快照的页在每步开始前归还。固定驻留字节、私有状态、cache snapshot 与 host mirror 分别统计。

CUDA 设备前缀快照（递归状态与未分页的部分）的热预算是状态预算的一个份额，而 slot pool 可以按同一预算占满显存，快照本身不在任何报价里。因此每个发布了快照的步骤结束后，只要空闲显存低于下一步可能在报价之外分配的量（同一步的快照字节加共享 prompt scratch），就把设备快照降级到主机冷层，直到空闲显存够用或没有可降级项。只解码的步骤不发布快照，也不查询显存。

快照的创建、降级、恢复和释放都不等待设备：

- 快照显存来自 CUDA 的流序内存池，分配与释放都排在流上。池中未使用的部分计入可用显存；普通分配在驱动显存不足时先取回它。
- 主机冷层由可复用的 pinned 块组成。冷层上限是加载时主机可用内存的四分之一，与显存大小无关；加载时只预锁其中一部分，其余由单独的线程在就绪块变少时补锁。补锁先备好（大页）内存再登记给驱动：驱动锁页期间任何线程都不能提交 kernel，所以只把登记这一步留在驱动里。降级与恢复的拷贝在独立的流上执行，与下一步的 kernel 重叠，两条流用事件排序：拷出排在写入快照的工作之后，使用恢复内容的工作排在拷入之后，快照显存的释放排在两条流已提交的工作之后。
- 冷层的 KV 按页段共享。同一对话每轮留下一份快照，后一份包含前一份的全部行；停放较长的快照时，先找主机上已有的最长相同前缀，只拷出其后的整页，共同的页段由引用它的快照一起持有，最后一个引用消失时归还。因此冷层占用随对话长度增长，而不是随“长度 × 轮数”增长；上限按实际持有的字节计，超出时从最久未用的快照开始丢弃。
- pinned 块只由这条拷贝流访问，因此归还后立即可以重用。主机需要读取内容的检查点不走冷层，仍同步拷出。

## Metal 布局、COW 与 prefix

- 每层 K/V plane 形状为 `[blocks, block_size, kv_width]`，元素为 F32 或 F16（加载时选定，attention 以 F32 累加），sequence 用持久页表定位块；conv / delta / hidden / logits 为私有设备 buffer。attention 的 KV 写入与读取分 pass。
- 写入共享尾页时用 GPU blit 复制各层 K/V，保留源页 pin，然后原子切换写入方页表。失败时恢复旧页表与新增 lease；host 侧发布顺序不能替代 GPU 复制依赖。
- Prefix namespace 绑定精确 weights、backend、precision、layout 与实例内 token 指纹。只发布完成 GPU 边界的完整块，并保存对应 conv / delta / readout 状态；命中时共享 KV，并在 GPU 内恢复私有状态，普通路径不读回完整张量。最后 prompt token 需要重算以取得最终 logits。
- 缓存受条数 / 字节与 LRU 约束。Full snapshot 可用于 compact Generate，compact snapshot 不支持 Full readout。取消与淘汰独立于活动引用，不能释放仍被 flight 或 CPU reader 使用的状态。

## Checkpoint 与扩展边界

quiescent checkpoint 冷读回实际状态并记录共享页关联；恢复时先校验身份、shape、有限值、容量、generation 与 payload 一致性，再创建新池，同一共享页只分配一次。失败保留现有状态；prefix cache 与 debug history 不作为恢复缓存。

分层 offload（主机内存、本地盘）、异构状态组与远程 PD 传输的方向见[演进方向](../zh/appendix/roadmap.md)。
