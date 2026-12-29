# Serving Layer, Frontends & Cluster Router

NInfer serves external inference traffic and orchestrates multi-instance clusters from one pure C++ serving plane (`L5`). The same asynchronous network stack, protocol codecs, zero-DOM SSE emitter, pure-text model-family frontends, and lock-free routing engine power both zero-hop single-instance serving (`ninfer-serve`) and stateless cluster / disaggregated Prefill-Decode (P/D) orchestration (`ninfer-router`).

This document explains NInfer's asynchronous HTTP and multiplexed binary transport, unified protocol and pure-text frontend pipeline, single-instance `ServingRuntime`, lock-free `ReplicaRouter` joint cost model, and `RouterRuntime` failover and high-availability architecture. For the overall five-layer structure and compile-time router wall see [layered-architecture.md](layered-architecture.md). Context arenas and prefix radix caching live in [context-storage.md](context-storage.md); real-time step scheduling lives in [engine-and-scheduling.md](engine-and-scheduling.md); multi-rank transport and P/D data planes live in [distributed-and-pd.md](distributed-and-pd.md); speculative execution lives in [speculative-decoding.md](speculative-decoding.md); expert load balancing lives in [eplb.md](eplb.md); adding a new family frontend lives in [model-onboarding.md](model-onboarding.md); configuration keys live in [../configuration.md](../configuration.md); and operational endpoint references live in [../deployment.md](../deployment.md).

---

## 1. Design Principles

Four principles govern NInfer's serving and orchestration layer:

1. **Single-Stack Zero-Hop Direct Serving & Same-Port Multiplexing**: `ninfer-serve` handles external HTTP/1.1 requests in-process directly against `EngineRuntime` with zero serialization hops, while simultaneously accepting same-port `Upgrade: ninfer-mux` binary sessions from `ninfer-router`. Both binaries share identical tokenization, prefix-key hashing, and SSE formatting.
2. **Pure-CPU Router Isolation (Wall 2)**: `ninfer-router` remains a lightweight, pure-CPU control plane free of GPU runtimes, media decoders, and constrained-grammar compilers. It constructs family-specific `TextFrontend` instances automatically from worker-advertised bootstrap metadata in `MuxHello`.
3. **Non-Blocking I/O & Bounded Memory Under Load**: Network reactor threads never parse large JSON payloads, render chat templates, decode media, compile grammars, or wait on token generation. Global ingress body budgets, bounded frontend queues, and per-stream/global write watermarks prevent slow clients or traffic bursts from exhausting host memory.
4. **Physical Millisecond Cost Routing & Single Capacity Source**: Cluster routing evaluates direct unified execution and disaggregated P/D pairs in common millisecond units using each worker's actual KV block geometry, prefix-delta skip savings, observed transfer bandwidth, and optimistic reservations reconciled against worker acknowledgements—while delegating internal multi-replica selection to each worker's own engine.

---

## 2. Network Plane: Async HTTP/1.1 & 12-Byte Multiplexed Framing

External clients speak standard HTTP/1.1 with chunked Server-Sent Events (SSE), while router-to-worker links upgrade on the same listening port to a symmetric binary multiplex protocol:

```mermaid
flowchart LR
    CLI["External Clients\n(OpenAI / Anthropic HTTP + SSE)"]

    subgraph L5_RTR["ninfer-router (Pure CPU, Optional Cluster Tier)"]
        RHTTP["HttpServer + ResponseStream"]
        RFE["Frontend TaskPool\n(Parse, Template, Tokenize, PrefixKeys)"]
        RDLV["Delivery Loop + ReplicaRouter\n(Lock-Free RCU + 1,024-Shard Prefix Index)"]
        RMUX["MuxClient / MuxPool\n(Persistent 12B Binary Sessions)"]
    end

    subgraph L5_SRV["ninfer-serve (Direct HTTP + Same-Port Mux Worker)"]
        SHTTP["HttpServer + Same-Port Mux Upgrade"]
        SFE["Frontend TaskPool\n(Parse, Media Hook, Async Grammar, P/D Connect)"]
        SDLV["Delivery Loop\n(Zero-DOM SSE / Mux Telemetry & Prefix Deltas)"]
        ENG["L4 EngineRuntime"]
    end

    CLI -->|"Direct Mode"| SHTTP
    CLI -->|"Cluster / P-D Mode"| RHTTP
    RHTTP --> RFE
    RFE --> RDLV
    RDLV <--> RMUX
    RMUX <-->|"Upgrade: ninfer-mux (12B Header)"| SHTTP
    SHTTP --> SFE
    SFE --> ENG
    ENG --> SDLV
    SDLV --> SHTTP
```

- **`HttpServer` & `ResponseStream`**: Socket I/O executes on strand-serialized reactor threads with strict header, URL, and pipelining bounds. Incoming bodies hold RAII leases against a global in-flight body ceiling. Streaming responses enforce per-stream high/low watermarks and a global write-queue cap, exposing non-blocking chunk enqueue with writable wakeups and half-close-safe cancellation (distinguishing read-side half-close from true client disconnects). W3C `TraceContext` propagates end-to-end across HTTP headers and internal Mux frames.
- **`MuxSession`, `MuxClient` & `MuxPool`**: Upgrading a connection switches to a 12-byte fixed-header (`MuxFrameHeader`) multiplexed framing protocol carrying typed `MuxTag` messages across concurrent stream IDs. Each session maintains a priority control send queue ahead of data streams so heartbeats, cancellations, telemetry updates, prefix deltas, P/D handshakes, and lease releases never stall behind token bursts. `MuxPool` maintains persistent parallel connections per peer with heartbeat RTT tracking and rapid dead-session eviction.

---

## 3. Protocol Plane, Zero-DOM SSE & Pure-Text Frontends

All external wire formats converge onto one canonical internal representation before reaching model frontends or the engine:

- **Four Wire APIs, One Emitter**: Request parsers translate OpenAI Chat Completions, OpenAI Completions, OpenAI Responses (backed by a bounded TTL/LRU `InMemoryResponseStore` storing compact UTF-8 records), and Anthropic Messages (including input token counting) into a single `CanonicalRequest` using arena-backed JSON parsing. Both `ServingRuntime` and `RouterRuntime` share one stateful `SseStreamEmitter` that formats streaming chunks and non-streaming responses directly into caller buffers without building intermediate DOM trees.
- **Pure-Text Family Frontends (`FrontendRegistry` & `TextFrontend`)**: Registered model-family frontends render chat templates, tokenize prompts into `PreparedPrompt`, compute semantic turn boundaries, and construct per-request `StreamingOutputDecoder` instances. Decoders enforce strict output fidelity: reasoning tags, plain content, UTF-8-safe stop sequences (`StopStringMatcher`), and structured tool calls (`ToolCallOutputContract`) are separated incrementally without fabricating fallback arguments when a model emits malformed output.
- **Deferred Multimodal Expansion & Worker-Side Grammar**: Pure-CPU frontends never decode images or video; they emit byte-protected literal spans and media placeholders alongside content affinity hashes (`MediaRef`), deferring actual media acquisition and visual token expansion to the worker's multimodal hook. Likewise, constrained decoding (`FrontendGrammarRegistry`) compiles exclusively on workers inside the off-thread preparation pool so `ninfer-router` never links grammar or media libraries.
- **Safe Media Acquisition Boundary**: Worker-side media loading (`MediaAcquirePolicy`) enforces post-DNS socket-level blocking of private and loopback address ranges against SSRF, disables local filesystem reads on serving routes by default, caps redirects and byte payloads, respects request cancellation, and bounds aggregate host vision staging via reference-counted `VisionHostBudget` leases.

---

## 4. Single-Instance Serving (`ServingRuntime`)

`ServingRuntime` hosts one `EngineRuntime` inside a dual-mode actor topology that serves standalone traffic and cluster worker traffic uniformly:

- **Off-Thread Preparation (`TaskPool`)**: Incoming direct HTTP requests and Mux worker requests enter a bounded frontend `TaskPool`. Workers parse payloads, expand multimodal inputs, compile constrained grammars asynchronously, and run 1-RTT P/D transport handshakes completely off both the I/O reactor and the engine's real-time scheduling thread.
- **Delivery and control.** The delivery thread consumes engine token deltas and P/D import events. It decodes incrementally, flushes SSE or Mux output without blocking, sends keep-alives during long prefills and publishes `MuxTelemetryDelta` samples and incremental `PrefixDelta` batches to connected routers.
- **Role-Aware Direct Guard & Operational Surface**: Direct external generation requests execute in-process on `Unified` instances and are rejected cleanly on `PrefillOnly` or `DecodeOnly` pool workers. The same HTTP listener exposes readiness and health probes, model metadata, system boot diagnostics, Prometheus metrics, structured JSON runtime statistics, and administrative drain and weight-refit triggers.

---

## 5. Shared Cluster Router (`ReplicaRouter`) & Joint Cost Model

`ReplicaRouter` provides the lock-free placement core shared across multi-instance clusters:

- **Lock-Free Read Path & Reconciled Reservations**: Topology and telemetry updates publish atomic RCU `ClusterSnapshot` objects while per-slot dispatch reservations live in cache-line-aligned atomic counters—eliminating per-request locks and snapshot copies. Tagged `PrefillDispatch` and export sequence acknowledgements carried in worker telemetry automatically reconcile optimistic router reservations against actual worker state without double-counting.
- **1,024-Shard Contiguous Prefix Index (`ShardedPrefixIndex`)**: Incremental `PrefixDelta` updates maintain a 1,024-shard concurrent atomic bitmap tracking device- and host-resident KV blocks (plus multimodal hashes) across cluster slots. Scoring evaluates strict contiguous prefix hits with early exit as soon as active candidate slots miss.
- **Unified Millisecond Cost Model (`RouteRequest` → `RouteDecision`)**: Every routing call evaluates feasible `DirectUnified` candidates alongside locality-pruned Top-K `DisaggregatedPd` pairs in comparable millisecond units:
  - *Per-Endpoint KV Geometry & Prefix-Delta Gating*: Each worker advertises its actual per-block KV and recurrent-state byte geometry in `MuxHello`. Prefill and Decode feasibility gates honor each worker's own stage-local block size (remaining physically accurate across heterogeneous pipeline-parallel Prefill and data-parallel Decode pools), while P/D transfer cost deducts locally cached Decode prefix blocks.
  - *Adaptive Bandwidth & Workload Shaping*: Warming-key deduplication steers concurrent identical prefixes toward the warming Prefill peer; a lock-free pairwise EWMA bandwidth table learns real interconnect speeds from completed imports; and coupled-domain skew penalties plus Decode ITL SLO checks prevent direct unified traffic from starving active Decode batches.
  - *Clean Layer Separation for Internal Multi-Replica Placement*: Because `ReplicaRouter` tracks instances rather than internal DP shards, `RouterRuntime` leaves per-replica pinning unset on multi-replica workers so each worker's own engine selects the optimal internal replica using exact per-replica Radix prefix hits and non-evictable KV pressure.

---

## 6. Stateless Cluster Orchestration (`RouterRuntime`), Failover & HA

`RouterRuntime` coordinates dynamic worker fleets and end-to-end request lifecycles on a single-owner asynchronous delivery loop:

```mermaid
sequenceDiagram
    participant C as Client
    participant R as RouterRuntime
    participant P as Prefill Worker
    participant D1 as Decode Worker 1
    participant D2 as Decode Worker 2

    C->>R: HTTP Inference Request
    R->>P: PrefillRequest (Phase 1)
    P-->>R: PrefillManifest + First Token + Export Lease
    Note over R: Late-Bind Decode on Freshest RCU Snapshot
    R->>P: BindLeasePeer (D1)
    R->>D1: DecodeImportRequest (Manifest + Layout)
    D1-->>R: Error (503 decode_import_busy)
    Note over R: Reuse Same Export Lease (Zero Prefill Recompute)
    R->>P: BindLeasePeer (D2)
    R->>D2: DecodeImportRequest (Manifest + Layout)
    D2-->>R: Imported (AfterImport Barrier Cleared)
    R-->>C: Stream First Token (Committed)
    R->>P: ReleaseLease
    D2-->>R: TokenChunk / StreamEnd
    R-->>C: Stream Remaining Tokens
```

- **Dynamic Discovery & Automatic Frontend Bootstrap**: Workers join via static configuration or a pluggable `DiscoveryProvider` (such as `StaticDiscoveryProvider`). Upon receiving `MuxHello`, `RouterRuntime` verifies replica contract consistency (tokenizer, template, vocabulary, block size, and sampling defaults), instantiates the matching pure-text frontend automatically, and maintains active prefix ABI sets pruned whenever peers retire so rolling upgrades never crowd out live prefix routing.
- **Bounded Admission Queue & Multi-Stage Failover**: Under transient worker saturation, requests wait in a bounded FIFO admission queue woken on worker telemetry updates rather than failing immediately. Pre-output Prefill errors retry cleanly on alternate Prefill workers; pre-import Decode overload rejections late-bind to an alternate Decode worker reusing the same Prefill export lease with zero Prefill recomputation.
- **Lease Safety on Cancellation & Worker Loss**: If a client cancels while a P/D import is in flight, `RouterRuntime` detaches and tracks the export lease until Decode confirms termination or the lease expires, preventing premature unpinning on Prefill. When a worker disconnects, the router removes it from traffic, broadcasts `DisconnectPeer` with affected lease IDs to peers for safe quarantine and drain, and runs exponential-backoff background reconnection so restarted workers rejoin automatically under their new incarnation epoch.
- **Active-Standby High Availability (`RouterHaRole`)**: Standby routers stay connected to all workers—keeping their `ShardedPrefixIndex` and `ClusterSnapshot` continuously warm—while reporting unready to external load balancers until promoted through administrative failover controls.

### Request accounting and worker observations

Both services use the CPU-only [`ninfer/obs`](../../include/ninfer/obs/) collectors and JSON, Prometheus and log projections. `RequestLedger` tracks active metadata and a bounded history of finished requests. Serve separates direct, unified Mux, prefill and decode ingress. Router counts each client request once by terminal outcome. `ReplicaRouter` route counters count **route evaluations**, including admission probes, late binding and retries. A single successful client request can cause several evaluations.

`MuxHello::static_info` supplies the router’s worker inventory. `MuxTelemetryDelta::rollup` carries cumulative token and step counts, context gauges, graph counts and EPLB statistics. The router accumulates counter increments by worker incarnation, sums current memory gauges from connected workers and publishes worker summaries in `/obs/snapshot`. `MuxPrefillManifest` and `MuxStreamEnd` carry execution statistics for the final `RequestRecord`. Router measures transfer time from Decode import dispatch to the `Imported` frame and publishes learned link estimates in `pd_bandwidth_matrix`.

`EventHub` retains 512 operational events and serves up to eight SSE subscribers. Slow readers that exceed 64 frames or 64 KiB of backlog are disconnected. For [worker queries and timing control](../deployment.md#3-http-api--operational-control-plane), the router sends `ObsQueryReq` or `SetStepTiming` over a persistent `MuxPool` session. An `ObsQueryResp` correlates each reply by query ID and carries the worker’s HTTP status and JSON.
