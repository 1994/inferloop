# 第 20 章 Responses 状态与存储

[English](../../serving/responses-and-storage.md) | 简体中文

`/v1/responses` 的有状态能力（`store`、`previous_response_id`、后台任务、GET 与 cancel）不写进协议层，而是通过扩展点提供：`infer-agentic` 编排生命周期，frontdoor 只负责线格式，存储由可替换的后端承担。

## 20.1 分层

```text
frontdoor /v1/responses         线格式；ResponseBody 实现 ResponseDocument，TextUpstream 实现 Upstream
  → infer_agentic::Responses      prior / retain / complete / spawn_background / retrieve / cancel
  → ResponseStore                 领域接口（按用途命名）              ── infer-service-spi
  → RecordResponseStore           Responses 语义只写一次              ── infer-storage
  → RecordStore                   存储原语（按访问模式）              ── infer-service-spi
  → memory · SQLite · PostgreSQL  后端只实现原语                       ── infer-storage / infer-storage-sql
```

使用方只依赖领域接口，看不到 URI、SQL 或驱动类型。领域语义在适配层实现一次，所有后端共用，工作量是“领域数 + 后端数”而不是相乘。存储记录里的协议 payload 是不透明字节，只有 frontdoor 知道其 JSON 含义，线格式演进不需要改动存储后端。

第三方有两种扩展方式：只实现 `RecordStore` 并注册 URI scheme（自动获得所有建立在记录原语上的领域），或直接实现 `ResponseStore`（`ResponsesExtensions::with_store`）。两者都跑 `crates/testing/storage/conformance` 的同一套一致性测试。

## 20.2 ResponseStore

```rust
fn capabilities(&self) -> ResponseStoreCapabilities;
fn get(&self, id: &ResponseId) -> ResponseFuture<'_, Option<StoredResponse>>;
fn put(&self, response: StoredResponse, condition: WriteCondition) -> ResponseFuture<'_, ()>;
fn delete(&self, id: &ResponseId) -> ResponseFuture<'_, ()>;
fn transition(&self, id: &ResponseId, allowed: &[ResponseStatus], next: ResponseStatus)
    -> ResponseFuture<'_, StoredResponse>;
fn append_event(&self, id: &ResponseId, event: ResponseEvent) -> ResponseFuture<'_, ()>;
fn events(&self, id: &ResponseId, after: Option<u64>) -> ResponseFuture<'_, Vec<ResponseEvent>>;
```

- future 是 `Pin<Box<dyn Future + Send>>`，SPI 不绑定 runtime；被 drop 时不能留下部分写入。
- 完成、失败与断连清理都用 `WriteCondition::UnlessTerminal`：已写入的终态优先，后到的写是成功的 no-op。
- `transition` 原子地检查 `allowed` 与 `ResponseStatus::can_transition_to`；不存在返回 not-found，冲突返回 conflict。
- `StoredResponse::validate` 只校验类型化元数据（活动状态不能带终态字段、`completed` 需要 `completed_at` 等），payload 由 frontdoor 校验。
- `ResponseId` 写入 store 时带进程实例前缀，持久后端重启后不会复用标识。

状态机：

```text
queued ──→ in_progress ──→ completed | incomplete | failed | cancelled
   └──────────────────────→ failed | cancelled
```

`previous_response_id` 只接受同一模型、状态为 `completed` 或 `incomplete` 的记录。`GET` 用记录元数据覆盖 body 中的 status / completed_at / error / incomplete / usage，因此取消迁移不需要重写 payload。前台请求或 SSE 提前断开时，`StoreLease` 尽力把仍活动的记录写成 failed（取消优先时保持 cancelled），不阻塞断连清理。后台任务从有界 permit 池取许可，池满返回 429。

## 20.3 RecordStore 原语

带版本的记录，加每个 key 一条追加日志。所有领域操作都能落成“一个 key 上的条件写”加“该 key 日志的追加”，所以原语不需要跨 key 事务，能映射到 SQL、Redis、文件与支持条件 PUT 的对象存储。

```rust
pub trait RecordStore: Send + Sync {
    fn capabilities(&self) -> RecordCapabilities;
    fn get<'a>(&'a self, key: &'a RecordKey) -> RecordFuture<'a, Option<Record>>;
    fn put<'a>(&'a self, key: &'a RecordKey, write: RecordWrite<'a>) -> RecordFuture<'a, PutOutcome>;
    fn delete<'a>(&'a self, key: &'a RecordKey) -> RecordFuture<'a, ()>;
    fn append<'a>(&'a self, key: &'a RecordKey, sequence: u64, value: &'a [u8], max_entries: usize)
        -> RecordFuture<'a, ()>;
    fn log<'a>(&'a self, key: &'a RecordKey, after: Option<u64>) -> RecordFuture<'a, Vec<LogRecord>>;
}

pub enum Precondition { Any, Absent, Version(Version), StateNotIn(StateSet) }
pub enum Retention { Pinned, Disposable(Option<UnixMillis>) }
pub enum PutOutcome { Written(Version), Rejected(Option<(Version, RecordState)>) }
```

- **`Version` 在整个 store 内单调递增、从不复用**，删除后重建的记录拿到更新的版本，没有 ABA。
- **`RecordState` 是领域给的小整数标签**，store 不解释。它不能用版本代替：“终态快照不覆盖已取消的记录”需要允许中间发生不改变状态的写入。不支持状态谓词的后端在能力中声明，调用方退化为“读版本 → 按版本写（不存在时用 `Absent`）→ 冲突重试”，一致性测试逐项比较两条路径的结果。
- **`Retention` 统一了 TTL、淘汰与必须保留**：`Disposable(Some(t))` 到期不可见并删除；有界 store 只按最近使用淘汰 `Disposable`；`Pinned` 永不过期、永不淘汰。Responses 把活动记录写成 `Pinned`、终态写成带 TTL 的 `Disposable`，记录存储因此不需要懂 Responses 语义。
- **日志附属于记录**：序号严格递增；替换记录保留日志，删除与过期才连同日志移除。
- **拒绝不是错误**：条件不满足返回 `Rejected` 并带上当前版本与状态。
- **能力声明**：`durable`、`shared`、`evicts_disposable`、`state_predicates`、`max_value_bytes`。部署按领域要求校验，不满足就启动失败。

`RecordResponseStore` 的映射：`put(UnlessTerminal)` → `StateNotIn(终态)`，一次往返；`transition` → 读、检查、按版本写，冲突重读重试。记录编码为 `[格式版本 u16][元数据长度 u32][元数据 JSON][request_input 长度 u32][request_input][response]`，两个 payload 原样拼接，元数据 JSON 便于人工查库。

## 20.4 后端

| 后端 | 要点 |
|---|---|
| memory | 参考实现，单进程、非持久；有界（默认 256 条、64 MiB、单记录 4 MiB、每响应 4096 事件、终态保留 1 小时），只淘汰 disposable 记录 |
| SQLite | 一个 WAL 连接由专用 actor 线程独占，每个操作一个事务；适合单机持久化 |
| PostgreSQL | 连接池加 rustls TLS（默认 `prefer` 并校验证书）；状态谓词与版本条件写各一条语句；迁移在 advisory lock 下执行 |

SQL 家族共用 `SqlRecordStore<D>`，各数据库只提供方言与执行。表结构是通用的 `infer_records(namespace, id, version, state, state_bit, disposable, expires_at, value)` 与 `infer_record_logs`，日志随记录级联删除；`state_bit = 1 << state` 让 `StateNotIn` 成为一个整数掩码参数，语句文本固定可预编译。每个操作只触碰单个 key：写入只清理目标 key 的过期行，全局清扫在独立的短事务里周期性尽力进行。事务被取消时，SQLite 由连接线程回滚，PostgreSQL 直接关闭连接，不让半开事务回到连接池。数据库版本比代码新时拒绝启动。

## 20.5 部署

```text
--storage responses=memory
--storage responses=sqlite:/var/lib/infer/state.db
--storage responses=postgres://infer:…@db.internal/infer
```

- `--storage DOMAIN=LOCATION` 可重复；未知领域、重复领域、未注册的 scheme 都在加载模型前报错。`--enable-response-store` 等同 `responses=memory`。未安装 store 时，`store:true`、`previous_response_id`、`background`、GET 与 cancel 都返回明确错误。
- `StorageLocation` 的 `Display` / `Debug` 隐藏密码，凭据不进入日志、调优准备键或指标标签。存储打开后输出一条 `storage ready` 事件（领域、脱敏位置、`durable`、`shared`）。
- 后端在模型加载之后打开，调优子进程从不打开存储。
- 存储包含 prompt 与输出文本；加密、租户隔离、访问控制与保留策略由部署方负责。

SDK 嵌入方式：

```rust
let store: Arc<dyn ResponseStore> = Arc::new(MyStore::new()?);
let extensions = ResponsesExtensions::new().with_store(store);
extensions.validate()?;
```

## 20.6 存储与执行的边界

记录操作只发生在请求开始、结束、取消与后台任务上，不在 scheduler、device owner 或 Tokio 服务线程上做阻塞 IO。大对象原语（KV 与 recurrent 状态的归档）与它的第一个使用方 `StateArchive` 一起设计，见[演进方向](../appendix/roadmap.md#会话状态分层与归档)。调优表、kernel 身份等机器本地的派生缓存按构建与设备身份失效、可重建，不进入共享存储。
