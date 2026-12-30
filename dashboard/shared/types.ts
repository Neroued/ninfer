// The wire contract follows the observability JSON codec. Compact snapshots omit
// shard details, batch breakdowns and the bandwidth matrix.
export type Service = 'serve' | 'router';
export interface Envelope {
  service: Service;
  version: string;
  monotonic_ns: number;
  timestamp_unix_ms: number;
}

export interface Locality {
  node_id: number;
  domain_id: number;
  clique_id: number;
  numa_node: number;
}

export interface RankCoordinates {
  dp: number;
  pp: number;
  pcp: number;
  tp: number;
  dcp: number;
  kv_cp: number;
  sp: number;
  ep: number;
  etp: number;
  vocab_tp: number;
}

export interface TopologyInventory extends RankCoordinates {
  world_size: number;
  coupled_ep_domain_id: number;
}

export interface RankInventory {
  rank: number;
  local_rank: number;
  node_id: number;
  hostname: string;
  device_id: number;
  device_name: string;
  compute_capability: string;
  pci_bus_id: string;
  numa_node: number;
  unified_memory: boolean;
  rdma_hca_count: number;
  comm_backend: string;
  coords: RankCoordinates;
  memory: {
    device_total_bytes: number;
    device_ceiling_bytes: number;
    device_weights_bytes: number;
    device_expert_cache_bytes: number;
    device_workspace_bytes: number;
    device_aux_bytes: number;
    device_vision_pool_bytes: number;
    device_comm_retained_bytes: number;
    device_arena_bytes: number;
    device_warmup_growth_bytes: number;
    device_free_post_boot_bytes: number;
    host_total_bytes: number;
    host_arena_bytes: number;
    host_pinned_bytes: number;
    host_free_post_boot_bytes: number;
  };
  warmup_graphs_captured: number;
  model_load_ms: number;
  warmup_total_ms: number;
}

interface ServiceInfo extends Envelope {
  binary: string;
  listen_host: string;
  listen_port: number;
  started_unix_ms: number;
}

export interface ServeInfo extends ServiceInfo {
  service: 'serve';
  instance_id: string;
  numeric_instance_id: number;
  incarnation_epoch: number;
  role: string;
  locality: Locality;
  topology: TopologyInventory;
  model: {
    model_id: string;
    architecture: string;
    frontend_family: string;
    artifact_path: string;
    artifact_bytes: number;
    kv_quant: string;
    index_cache_quant: string;
    linear_state_dtype: string;
    ngram: { placement: string; format: string; artifact_path: string; table_bytes: number };
    speculative: { mode: string; draft_tokens: number; proposal_head: string; adaptive: boolean };
    graph: { enabled: boolean; buckets: number[] };
    features: {
      overlap: boolean;
      prefix_cache: boolean;
      vision: boolean;
      offload_moe: boolean;
      eplb: boolean;
      eplb_extra_slots: number;
    };
    limits: {
      max_batch_size_per_replica: number;
      max_batch_size_total: number;
      max_context_tokens: number;
      prefill_chunk_tokens: number;
    };
  };
  pd: {
    enabled: boolean;
    pool_role: string;
    handoff_mode: string;
    transfer_backends: string[];
    data_bind_host: string;
    advertised_host: string;
    staging_ring_mb: number;
  };
  capacity: {
    kv_tokens_per_replica_peak: number;
    kv_tokens_per_replica_at_max_batch: number;
    kv_tokens_total_peak: number;
    kv_tokens_total_at_max_batch: number;
    max_state_slots_per_replica_peak: number;
    block_tokens: number;
    kv_bytes_per_block: number;
    state_slot_bytes: number;
  };
  startup_timings_ms: {
    fabric_probe: number;
    model_load_rank0: number;
    warmup_total_rank0: number;
    warmup_prefill_rank0: number;
    warmup_graphs_rank0: number;
    warmup_vision_rank0: number;
    total_boot: number;
  };
  ranks: RankInventory[];
}

interface WorkerIdentity {
  instance_id: string;
  host: string;
  port: number;
  role: string;
  model_id: string;
}

export interface WorkerInfo extends WorkerIdentity {
  numeric_instance_id: number;
  incarnation_epoch: number;
  connected: boolean;
  hello_received: boolean;
  locality: Locality;
  version: string;
  architecture: string;
  topology: TopologyInventory;
  hardware: { device_name: string; device_total_bytes: number; unified_memory: boolean };
  memory: {
    device_arena_bytes: number;
    host_arena_bytes: number;
    kv_tokens_total_peak: number;
    kv_tokens_total_at_max_batch: number;
  };
  features: {
    kv_quant: string;
    speculative_mode: string;
    draft_tokens: number;
    graph_enabled: boolean;
    prefix_cache: boolean;
    vision: boolean;
    eplb: boolean;
    pd_enabled: boolean;
  };
}

export interface RouterInfo extends ServiceInfo {
  service: 'router';
  ha_role: string;
  configured_model_id: string;
  models: { id: string; max_context_tokens: number; frontend_family: string }[];
  config: {
    frontend_threads: number;
    mux_connections_per_peer: number;
    max_pending_admissions: number;
    admission_queue_timeout_ms: number;
    prefill_timeout_ms: number;
    import_timeout_ms: number;
    inter_token_timeout_ms: number;
  };
  workers: WorkerInfo[];
}

export type Info = ServeInfo | RouterInfo;

export interface ContextTierSnapshot {
  total_bytes: number;
  usable_bytes: number;
  shared_free_chunk_bytes: number;
  allocated_slab_bytes: number;
  slab_free_bytes: number;
  live_bytes: number;
  pinned_bytes: number;
  evictable_bytes: number;
  retiring_bytes: number;
  quarantined_bytes: number;
  avail_bytes: number;
  avail_tokens: number;
  waterline_gap_bytes: number;
  host_direct_avail_bytes: number;
  lifetime_max_pressure_ratio: number;
  bottleneck_replica_id: number;
  min_avail_tokens: number;
  pressure_ratio: number;
  occupancy_ratio: number;
}

export interface ContextTrackSnapshot {
  track_id: number;
  residency: 'host_direct' | 'device_resident';
  live_pages: number;
  free_pages: number;
  evictable_pages: number;
  retiring_pages: number;
  quarantined_pages: number;
  allocated_slab_bytes: number;
}

export interface ContextStatePoolSnapshot {
  live_slots: number;
  free_slots: number;
  evictable_slots: number;
  retiring_slots: number;
  quarantined_slots: number;
  allocated_bytes: number;
}

export interface ContextShardTier extends ContextTierSnapshot {
  tracks: ContextTrackSnapshot[];
  state: ContextStatePoolSnapshot;
}

export interface ContextShardSnapshot {
  replica_id: number;
  cp_rank: number;
  shared_physical_memory: boolean;
  device: ContextShardTier;
  host: ContextShardTier;
}

export interface ContextSnapshot {
  device: ContextTierSnapshot;
  host: ContextTierSnapshot;
  shards?: ContextShardSnapshot[];
}

export interface StepBucket {
  steps: number;
  rows: number;
  prefill_rows: number;
  decode_rows: number;
  spec_rows: number;
  input_tokens: number;
  committed_tokens: number;
  drafted_tokens: number;
  accepted_tokens: number;
  busy_cadence_ns: number;
  total_latency_ns: number;
  cadence_ms: number;
  latency_mean_ms: number;
  latency_min_ms: number;
  latency_max_ms: number;
}

export interface SteadyStepBucket extends StepBucket {
  steady_steps: number;
  steady_tokens: number;
  steady_ns: number;
  steady_cadence_ms: number;
  steady_decode_tokens_per_second: number;
}

export interface StepMetricsSnapshot {
  prefill: StepBucket;
  decode: SteadyStepBucket;
  speculative_verify: SteadyStepBucket;
  mixed: StepBucket;
  decode_by_batch?: (SteadyStepBucket & { batch: number })[];
}

export interface TimingMetricStats {
  mean_ms: number;
  p50_ms: number;
  p95_ms: number;
}
export interface StepTimingSummary {
  enabled: boolean;
  window_capacity: number;
  samples: number;
  gpu_utilization_pct: number;
  cadence: TimingMetricStats;
  gpu_active: TimingMetricStats;
  gpu_skew: TimingMetricStats;
  host_bubble: TimingMetricStats;
  poll_commit: TimingMetricStats;
  schedule_prep: TimingMetricStats;
  control_wire: TimingMetricStats;
  stage_launch: TimingMetricStats;
}

export interface StepTimingResponse {
  step_timing_enabled: boolean;
}

export type ServeIngress = 'direct' | 'mux_prefill' | 'mux_decode' | 'mux_unified';
export type Ingress = ServeIngress | 'router';

export interface IngressCounters {
  active: number;
  total: number;
  completed: number;
  cancelled: number;
  failed: number;
  rejected: number;
}

interface RequestCounts extends IngressCounters {
  queued: number;
  promoting: number;
  queued_prefill_tokens: number;
}

export interface ServeRequestCounts extends RequestCounts {
  prefilling: number;
  decoding: number;
  by_ingress: Record<ServeIngress, IngressCounters>;
}

export interface RouterRequestCounts extends RequestCounts {
  waiting_prefill: number;
  waiting_import: number;
  streaming_decode: number;
  mux_errors: number;
}

export interface WindowRates {
  window_seconds: number;
  prefill_tokens_per_second: number;
  decode_tokens_per_second: number;
  average_decode_batch: number;
  step_cadence_ms: number;
  speculative_acceptance_rate: number;
  tokens_per_round: number;
  prefix_cache_hit_ratio: number;
}

interface SnapshotBase extends Envelope {
  uptime_seconds: number;
  latest_event_seq: number;
  window_10s: WindowRates;
}

export interface ServeSnapshot extends SnapshotBase {
  service: 'serve';
  instance: {
    id: string;
    model: string;
    role: string;
    pending_role: string | null;
    healthy: boolean;
    fatal_error: string;
    draining: boolean;
    paused: boolean;
    weight_epoch: number;
    step_timing_enabled: boolean;
  };
  tokens: {
    computed_prefill: number;
    reused_prompt: number;
    committed_decode: number;
    generated_total: number;
    prefix_cache_hit_ratio: number;
  };
  scheduling: {
    decode_steps: number;
    decode_row_rounds: number;
    preemptions: number;
    optimistic_rollbacks: number;
    hybrid_domain_steps: number;
    zero_source_commands: number;
    average_decode_batch: number;
  };
  speculative: {
    drafts_proposed: number;
    drafts_accepted: number;
    spec_row_rounds: number;
    fallback_steps: number;
    per_position: {
      position: number;
      attempted: number;
      accepted: number;
      acceptance_rate: number;
    }[];
    acceptance_rate: number;
    tokens_per_round: number;
  };
  graph: {
    enabled: boolean;
    captured: number;
    body_hits: number;
    body_misses: number;
    hit_rate: number;
  };
  host_cache: {
    demotions_started: number;
    demotions_completed: number;
    promotions_started: number;
    promotions_completed: number;
    promotions_coalesced: number;
    promotions_skipped_cost: number;
    pacer: { enabled: boolean; in_flight_bytes: number; yielded: number; throttled: number };
  };
  pd: {
    active_export_leases: number;
    expired_export_leases: number;
    export_leases_released: number;
    quarantined_peers: number;
    active_imports: number;
    imports_started: number;
    imports_completed: number;
    imports_failed: number;
    release_retry_attempts: number;
    release_retry_exhausted: number;
    bytes_imported: number;
    pull_duration_ms_total: number;
  };
  eplb: {
    enabled: boolean;
    steps_observed: number;
    slow_windows: number;
    fast_drifts: number;
    plans_proposed: number;
    plans_committed: number;
    plans_aborted: number;
    slots_transferred: number;
    primary_swaps: number;
    replicas_created: number;
    replicas_evicted: number;
    calib_cache_hits: number;
    calib_cache_misses: number;
    last_drift_cosine: number;
    calibrated_slot_tax_us: number;
  };
  requests: ServeRequestCounts;
  steps: StepMetricsSnapshot;
  step_timing: StepTimingSummary;
  context: ContextSnapshot;
}

export interface WorkerLiveSummary extends WorkerIdentity {
  healthy: boolean;
  draining: boolean;
  mux_sessions_alive: number;
  mux_rtt_us: number;
  active_requests: number;
  prefilling_requests: number;
  decoding_requests: number;
  queued_requests: number;
  queued_prefill_tokens: number;
  importing_count: number;
  active_export_leases: number;
  pressure_ratio: number;
  occupancy_ratio: number;
  device_avail_bytes: number;
  device_evictable_bytes: number;
  host_avail_bytes: number;
  decode_step_ms: number;
  prefill_ms_per_token: number;
  graph_hit_rate: number;
  eplb_plans_committed: number;
  eplb_last_drift_cosine: number;
  router_prefill_active: number;
  router_decode_active: number;
  router_leases: number;
}

export interface PdBandwidthEntry {
  src_instance_id: string;
  dst_instance_id: string;
  ewma_gbps: number;
}

export interface RouterSnapshot extends SnapshotBase {
  service: 'router';
  instance: { ha_role: string; ready: boolean; draining: boolean; models: string[] };
  routing: {
    direct_unified_total: number;
    disaggregated_pd_total: number;
    rejected_overload_total: number;
    rejected_capability_total: number;
    prefill_retries_total: number;
    decode_retries_total: number;
    failovers_total: number;
    admission_queue_timeouts_total: number;
    prefix_index_entries: number;
    prefix_index_approx_entries: number;
    prefix_route_hits_total: number;
    prefix_route_misses_total: number;
  };
  cluster_totals: {
    computed_prefill_tokens: number;
    reused_prompt_tokens: number;
    committed_decode_tokens: number;
    decode_steps: number;
    decode_row_rounds: number;
    decode_busy_ns: number;
    spec_drafts_proposed: number;
    spec_drafts_accepted: number;
    spec_row_rounds: number;
    preemptions: number;
    device_usable_bytes: number;
    device_live_bytes: number;
    device_avail_bytes: number;
    peak_pressure_ratio: number;
  };
  workers: WorkerLiveSummary[];
  requests: RouterRequestCounts;
  pd_bandwidth_matrix?: PdBandwidthEntry[];
}

export type Snapshot = ServeSnapshot | RouterSnapshot;

export interface RequestRecord {
  request_id: number;
  client_request_id: string;
  trace_id: string;
  api: string;
  ingress: Ingress;
  model: string;
  stream: boolean;
  route_mode: string;
  prefill_instance_id: string;
  decode_instance_id: string;
  replica_id: number;
  phase: string;
  http_status: number;
  finish_reason: string;
  error_code: string;
  error_message: string;
  started_unix_ms: number;
  elapsed_ms: number;
  prompt_tokens: number;
  cached_prompt_tokens: number;
  computed_prefill_tokens: number;
  completion_tokens: number;
  reasoning_tokens: number;
  committed_decode_tokens: number;
  decode_rounds: number;
  speculative_rounds: number;
  drafted_tokens: number;
  accepted_tokens: number;
  fallback_steps: number;
  preemptions: number;
  host_restores: number;
  prefill_retries: number;
  decode_retries: number;
  acceptance_rate: number;
  tokens_per_round: number;
  timings_ms: {
    preprocess: number;
    queue: number;
    prefill: number;
    pd_transfer: number;
    ttft: number;
    decode: number;
    e2e: number;
    tpot: number;
  };
}

export interface RequestLedgerResponse extends Envelope {
  active: RequestRecord[];
  recent: RequestRecord[];
}

export interface ObsEvent {
  seq: number;
  timestamp_unix_ms: number;
  monotonic_ns: number;
  level: string;
  component: string;
  event: string;
  message: string;
  fields: Record<string, unknown>;
  trace_id: string;
  request_id: number;
}

export interface EventsRecentResponse extends Envelope {
  latest_seq: number;
  events: ObsEvent[];
}

// Dashboard contract. All timestamps are Unix milliseconds and all latency
// distributions use milliseconds, including their finite upper bounds.
export const themeColors = [
  'bg',
  'surface',
  'plot',
  'ink',
  'secondary',
  'muted',
  'faint',
  'rule',
  'grid',
  'decode',
  'decode-fill',
  'prefill',
  'prefill-fill',
  'transfer',
  'transfer-fill',
  'ok',
  'alert',
  'hover',
] as const;
export interface ThemeDefinition {
  id: string;
  name: string;
  scheme: 'light' | 'dark';
  colors: Record<(typeof themeColors)[number], string>;
}

export type RequestHistoryMode = 'all' | 'errors_and_slow' | 'off';

export interface TargetDescriptor {
  id: string;
  name: string;
  samplingIntervalMs: number;
  requestPollIntervalMs: number;
  requestHistoryMode: RequestHistoryMode;
  slowRequestMs: number;
  connected: boolean;
  eventsConnected: boolean;
  service: Service | null;
  sessionId: string | null;
  lastSampleAt: number | null;
  error: string | null;
  storageError: string | null;
}

export interface DashboardConfigResponse {
  defaultTheme: string;
  themes: ThemeDefinition[];
  targets: TargetDescriptor[];
  samplingIntervalMs: number;
  fineHistoryHours: number;
  historyDays: number;
}

export const latencyFamilies = ['ttft', 'tpot', 'e2e', 'queue', 'pdTransfer'] as const;
export type LatencyFamily = (typeof latencyFamilies)[number];
export type HistogramBounds = Partial<Record<LatencyFamily, number[]>>;
export interface HistogramDelta {
  bins: number[];
  sumMs: number;
}
export type GaugeTuple = [
  integral: number,
  durationMs: number,
  min: number,
  max: number,
  last: number,
];
export interface Bucket {
  start: number;
  end: number;
  coveredMs: number;
  counters: Record<string, number>;
  gauges: Record<string, GaugeTuple>;
  histograms: Partial<Record<LatencyFamily, HistogramDelta>>;
}

export interface Distribution {
  count: number;
  mean: number | null;
  p50: number | null;
  p90: number | null;
  p95: number | null;
  p99: number | null;
  bounds: number[];
  // Disjoint counts. The final bin is the overflow above the last finite bound.
  bins: number[];
}

export type Distributions = Record<LatencyFamily, Distribution>;
export interface Summary extends Distributions {
  coveredMs: number;
  decodeTps: number | null;
  prefillTps: number | null;
  avgDecodeBatch: number | null;
  stepCadenceMs: number | null;
  specAcceptanceRate: number | null;
  tokensPerRound: number | null;
  prefixHitRatio: number | null;
  graphHitRate: number | null;
  pdTransferGbps: number | null;
  prefixRouteHitRatio: number | null;
  counters: Bucket['counters'];
  gauges: Bucket['gauges'];
}

export interface TargetLiveState extends TargetDescriptor {
  info: Info | null;
  snapshot: Snapshot | null;
  activeRequests: RequestRecord[];
  recentRequests: RequestRecord[];
  events: ObsEvent[];
  summary5s: Summary;
  window10s: WindowRates | null;
  histograms: Distributions;
  histogramCoveredMs: number;
  requestsError: string | null;
  eventsError: string | null;
}

export interface WorkerDrilldownLive {
  workerId: string;
  info: ServeInfo;
  snapshot: ServeSnapshot;
  requests: RequestLedgerResponse;
  events: EventsRecentResponse;
}

export const chartSeries = {
  decode: 'decode_tps',
  prefill: 'prefill_tps',
  stepMs: 'step_cadence_ms',
  devicePressure: 'device_pressure',
  peakPressure: 'peak_pressure_ratio',
  deviceOccupancy: 'device_occupancy',
  hostPressure: 'host_pressure',
  hostOccupancy: 'host_occupancy',
  active: 'active_requests',
  queued: 'queued_requests',
  prefilling: 'prefilling_requests',
  decoding: 'decoding_requests',
  importing: 'importing_requests',
  pdBandwidthGbps: 'pd_bandwidth_mean_gbps',
  gpuActiveMs: 'gpu_active_ms',
  gpuSkewMs: 'gpu_skew_ms',
  hostBubbleMs: 'host_bubble_ms',
  eplbDriftCosine: 'eplb_drift_cosine',
} as const;
export type ChartSeries = keyof typeof chartSeries;
export type ChartPoint = {
  start: number;
  at: number;
  coveredMs: number;
} & Record<ChartSeries | `${ChartSeries}Min` | `${ChartSeries}Max`, number | null>;

export interface HistoryResult {
  targetId: string;
  sessionId: string;
  from: number;
  to: number;
  resolutionMs: number;
  aggregationMs: number;
  points: ChartPoint[];
  // With include_buckets=1, full aggregated metric data for custom series.
  buckets?: Bucket[];
  summary: Summary;
  info: Info;
}

export interface SessionListEntry {
  targetId: string;
  sessionId: string;
  service: Service;
  version: string;
  modelLabel: string;
  firstSeen: number;
  lastSeen: number;
}

export interface Page<T> {
  items: T[];
  next: string | null;
}
