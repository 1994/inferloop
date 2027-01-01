# 20. Responses state and storage

English | [简体中文](../zh/serving/responses-and-storage.md)

The stateful features of `/v1/responses` (`store`, `previous_response_id`, background tasks, GET and cancel) are not written into the protocol layer. They come through extension points: `infer-agentic` runs the lifecycle, the frontdoor handles only the wire format, and a replaceable backend does the storage.

## 20.1 Layers

```text
frontdoor /v1/responses         wire format; ResponseBody implements ResponseDocument, TextUpstream implements Upstream
  → infer_agentic::Responses      prior / retain / complete / spawn_background / retrieve / cancel
  → ResponseStore                 domain interface, named by purpose            ── infer-service-spi
  → RecordResponseStore           Responses semantics, written once             ── infer-storage
  → RecordStore                   storage primitives, by access pattern         ── infer-service-spi
  → memory · SQLite · PostgreSQL  backends implement only the primitives        ── infer-storage / infer-storage-sql
```

Users of the store depend only on the domain interface and never see URIs, SQL or driver types. Domain semantics are implemented once in the adapter and shared by every backend, so the work is the number of domains plus the number of backends, not their product. The protocol payload in a record is opaque bytes whose JSON meaning only the frontdoor knows, so the wire format can evolve without touching a storage backend.

There are two ways to extend it. Implement only `RecordStore` and register a URI scheme, which gives you every domain built on the record primitives; or implement `ResponseStore` directly (`ResponsesExtensions::with_store`). Both run the same conformance suite in `crates/testing/storage/conformance`.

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

- A future is `Pin<Box<dyn Future + Send>>`, and the SPI is not tied to a runtime. Dropping one must not leave a partial write.
- Completion, failure and disconnect cleanup all write with `WriteCondition::UnlessTerminal`: a terminal state already written wins, and a later write is a successful no-op.
- `transition` checks `allowed` and `ResponseStatus::can_transition_to` atomically. A missing record returns not-found, and a conflict returns conflict.
- `StoredResponse::validate` checks only typed metadata, for example that an active state has no terminal fields and that `completed` has a `completed_at`. The frontdoor validates the payload.
- A `ResponseId` carries a prefix for the process instance when stored, so a durable backend does not reuse an ID after a restart.

States:

```text
queued ──→ in_progress ──→ completed | incomplete | failed | cancelled
   └──────────────────────→ failed | cancelled
```

`previous_response_id` accepts only records of the same model in the state `completed` or `incomplete`. `GET` overrides status, completed_at, error, incomplete and usage in the body with the record's metadata, so a transition to cancelled does not rewrite the payload. When a foreground request or SSE stream disconnects early, `StoreLease` makes a best effort to mark a record that is still active as failed (a cancellation keeps precedence and stays cancelled) without blocking the disconnect cleanup. Background tasks take a permit from a bounded pool, and a full pool returns 429.

## 20.3 RecordStore primitives

The primitives are a versioned record and an append-only log for each key. Every domain operation reduces to a conditional write of one key plus an append to that key's log. No transaction across keys is needed, so the primitives map to SQL, Redis, files and object stores with conditional PUT.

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

- **`Version` increases monotonically across the whole store and is never reused.** A record deleted and created again gets a newer version, so there is no ABA problem.
- **`RecordState` is a small integer tag from the domain** that the store does not interpret. A version cannot replace it: "a terminal snapshot must not overwrite a cancelled record" has to allow writes in between that do not change the state. A backend without state predicates says so in its capabilities, and the caller falls back to reading the version, writing against it (`Absent` if there is none) and retrying on conflict. The conformance suite compares the results of both paths item by item.
- **`Retention` covers TTL, eviction and must-keep.** `Disposable(Some(t))` becomes invisible at its expiry and is deleted. A bounded store evicts only `Disposable` records, least recently used first. `Pinned` never expires and is never evicted. Responses writes active records as `Pinned` and terminal ones as `Disposable` with a TTL, so record storage does not need to know Responses semantics.
- **The log belongs to its record.** Sequence numbers strictly increase. Replacing a record keeps its log; only deletion and expiry remove it.
- **A rejection is not an error.** An unmet condition returns `Rejected` with the current version and state.
- **Declared capabilities** are `durable`, `shared`, `evicts_disposable`, `state_predicates` and `max_value_bytes`. A deployment is checked against what the domain requires, and startup fails if they do not match.

`RecordResponseStore` maps `put(UnlessTerminal)` to `StateNotIn(terminal states)` in one round trip, and `transition` to read, check and write by version, rereading and retrying on conflict. A record is encoded as `[format version u16][metadata length u32][metadata JSON][request_input length u32][request_input][response]`. Both payloads are stored as they are, and the metadata is JSON so that people can inspect the database.

## 20.4 Backends

| Backend | Notes |
|---|---|
| memory | The reference implementation: one process, not durable, and bounded (by default 256 records, 64 MiB, 4 MiB per record, 4096 events per response and one hour for terminal records). Evicts only disposable records |
| SQLite | A dedicated actor thread owns one WAL connection, with one transaction per operation. Suits durable storage on one machine |
| PostgreSQL | A connection pool with rustls TLS (`prefer` by default, and certificates are verified). State predicates and versioned writes take one statement each. Migrations run under an advisory lock |

The SQL family shares `SqlRecordStore<D>`; each database supplies only its dialect and execution. The tables are the generic `infer_records(namespace, id, version, state, state_bit, disposable, expires_at, value)` and `infer_record_logs`, and logs are deleted in cascade with their record. `state_bit = 1 << state` turns `StateNotIn` into an integer mask parameter, so the statement text is fixed and can be prepared. Each operation touches one key: a write clears only expired rows of its own key, and a global sweep runs periodically, as a best effort, in short transactions of its own. When a transaction is cancelled, SQLite's connection thread rolls it back and PostgreSQL closes the connection, so a half-open transaction never returns to the pool. Startup is refused if the database version is newer than the code.

## 20.5 Deployment

```text
--storage responses=memory
--storage responses=sqlite:/var/lib/infer/state.db
--storage responses=postgres://infer:…@db.internal/infer
```

- `--storage DOMAIN=LOCATION` may be repeated. Unknown domains, duplicate domains and unregistered schemes are reported before the model loads. `--enable-response-store` is the same as `responses=memory`. Without a store, `store:true`, `previous_response_id`, `background`, GET and cancel all return an explicit error.
- `Display` and `Debug` of `StorageLocation` hide the password, so credentials do not reach logs, tuning keys or metric labels. Opening the store logs one `storage ready` event with the domain, the redacted location, `durable` and `shared`.
- The backend opens after the model has loaded, and the tuning child process never opens storage.
- Storage holds prompt and output text. Encryption, tenant isolation, access control and retention policy are the deployer's responsibility.

Embedding through the SDK:

```rust
let store: Arc<dyn ResponseStore> = Arc::new(MyStore::new()?);
let extensions = ResponsesExtensions::new().with_store(store);
extensions.validate()?;
```

## 20.6 Storage and execution

Record operations happen only when a request starts, ends or is cancelled, and for background tasks. They never do blocking IO on the scheduler, a device owner or a Tokio service thread. The primitive for large objects (archives of KV and recurrent state) is designed together with its first user, `StateArchive`; see the [roadmap](../appendix/roadmap.md#tiering-and-archiving-session-state). Caches derived on one machine, such as tuning tables and kernel identities, are invalidated by build and device identity, can be rebuilt and do not go into shared storage.
