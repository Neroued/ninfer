import type {
  EventsRecentResponse,
  Info,
  Ingress,
  RequestLedgerResponse,
  RouterSnapshot,
  ServeInfo,
  ServeSnapshot,
  Snapshot,
  StepTimingResponse,
  StepBucket,
  HistogramBounds,
  HistogramDelta,
  LatencyFamily,
} from '../shared/types.js';
import { latencyFamilies } from '../shared/types.js';
import { parseHistograms, type Histograms } from './prometheus.js';
import { parseInventory } from './obs_json.js';

export class UpstreamError extends Error {
  constructor(
    readonly status: number,
    path: string,
  ) {
    super(`${path} returned HTTP ${status}`);
  }
}

export function validWorkerId(id: string): boolean {
  return /^[A-Za-z0-9._:-]+$/.test(id) && id !== '.' && id !== '..';
}

function workerPath(id: string, endpoint: string): string {
  if (!validWorkerId(id)) throw new Error('Invalid worker id');
  // The router looks up the literal segment, including any colons.
  return `/workers/${id}/${endpoint}`;
}

export interface RequestParams {
  state?: 'active' | 'recent' | 'failed' | 'all';
  limit?: number;
  ingress?: Ingress;
}

function query(params: RequestParams | { limit?: number; since_seq?: number }): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params))
    if (value !== undefined) search.set(key, String(value));
  return search.size ? '?' + search : '';
}

async function upstream(
  baseUrl: string,
  path: string,
  signal: AbortSignal,
  init: RequestInit = {},
) {
  const response = await fetch(baseUrl + path, { ...init, signal, redirect: 'error' });
  if (!response.ok) {
    await response.body?.cancel();
    throw new UpstreamError(response.status, path);
  }
  return response;
}

async function read<T>(url: string, path: string, signal: AbortSignal): Promise<T> {
  return (await upstream(url, '/obs' + path, signal)).json() as Promise<T>;
}

async function toggle(
  url: string,
  path: string,
  enabled: boolean,
  signal: AbortSignal,
): Promise<StepTimingResponse> {
  const response = await upstream(url, '/admin' + path, signal, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled }),
  });
  return response.json() as Promise<StepTimingResponse>;
}

const detail = (compact: boolean) => (compact ? '?detail=compact' : '');

export async function getInfo(baseUrl: string, signal: AbortSignal) {
  const response = await upstream(baseUrl, '/obs/info', signal);
  return parseInventory<Info>(await response.text());
}
export function getSnapshot(baseUrl: string, signal: AbortSignal, compact = false) {
  return read<Snapshot>(baseUrl, '/snapshot' + detail(compact), signal);
}
export function getRequests(baseUrl: string, signal: AbortSignal, params: RequestParams = {}) {
  return read<RequestLedgerResponse>(baseUrl, '/requests' + query(params), signal);
}
export function getEventsRecent(
  baseUrl: string,
  signal: AbortSignal,
  limit?: number,
  sinceSeq?: number,
) {
  return read<EventsRecentResponse>(
    baseUrl,
    '/events/recent' + query({ limit, since_seq: sinceSeq }),
    signal,
  );
}
export async function getMetricsHistograms(baseUrl: string, signal: AbortSignal) {
  return parseHistograms(await (await upstream(baseUrl, '/metrics', signal)).text());
}
export function openEvents(baseUrl: string, signal: AbortSignal, since: number) {
  return upstream(baseUrl, '/obs/events', signal, {
    headers: { Accept: 'text/event-stream', 'Last-Event-ID': String(since) },
  });
}
export function setStepTiming(baseUrl: string, enabled: boolean, signal: AbortSignal) {
  return toggle(baseUrl, '/step-timing', enabled, signal);
}

export function getWorkerInfo(baseUrl: string, workerId: string, signal: AbortSignal) {
  return upstream(baseUrl, '/obs' + workerPath(workerId, 'info'), signal).then(async (response) =>
    parseInventory<ServeInfo>(await response.text()),
  );
}
export function getWorkerSnapshot(
  baseUrl: string,
  workerId: string,
  signal: AbortSignal,
  compact = false,
) {
  return read<ServeSnapshot>(baseUrl, workerPath(workerId, 'snapshot') + detail(compact), signal);
}
export function getWorkerRequests(
  baseUrl: string,
  workerId: string,
  signal: AbortSignal,
  params: RequestParams = {},
) {
  return read<RequestLedgerResponse>(
    baseUrl,
    workerPath(workerId, 'requests') + query(params),
    signal,
  );
}
export function getWorkerEventsRecent(
  baseUrl: string,
  workerId: string,
  signal: AbortSignal,
  limit?: number,
  sinceSeq?: number,
) {
  return read<EventsRecentResponse>(
    baseUrl,
    workerPath(workerId, 'events/recent') + query({ limit, since_seq: sinceSeq }),
    signal,
  );
}
export function setWorkerStepTiming(
  baseUrl: string,
  workerId: string,
  enabled: boolean,
  signal: AbortSignal,
) {
  return toggle(baseUrl, workerPath(workerId, 'step-timing'), enabled, signal);
}

export interface SampleFrame {
  sessionId: string;
  connectedWorkers?: string[];
  at: number;
  monotonicNs: number;
  counters: Record<string, number>;
  gauges: Record<string, number>;
  bounds: HistogramBounds;
  histograms: Partial<Record<LatencyFamily, HistogramDelta>>;
}

function baseFrame(s: Snapshot, sessionId: string, metrics: Histograms): SampleFrame {
  const r = s.requests;
  const frame: SampleFrame = {
    sessionId,
    at: s.timestamp_unix_ms,
    monotonicNs: s.monotonic_ns,
    counters: {
      requests_total: r.total,
      requests_completed: r.completed,
      requests_cancelled: r.cancelled,
      requests_failed: r.failed,
      requests_rejected: r.rejected,
    },
    gauges: {
      active_requests: r.active,
      queued_requests: r.queued,
      promoting_requests: r.promoting,
      queued_prefill_tokens: r.queued_prefill_tokens,
    },
    bounds: {},
    histograms: {},
  };
  for (const key of latencyFamilies) {
    const h = metrics[key];
    if (!h) continue;
    frame.bounds[key] = h.bounds.map((seconds) => seconds * 1000);
    frame.histograms[key] = { bins: h.bins, sumMs: h.sum * 1000 };
  }
  return frame;
}

// Keep dimensions in the metric key so sparse batches, positions, workers and
// shards can join a running session without allocating columns or empty series.
function numericFields(target: Record<string, number>, prefix: string, fields: object) {
  for (const [key, value] of Object.entries(fields)) {
    if (typeof value === 'number' || typeof value === 'boolean')
      target[prefix + key] = Number(value);
  }
}

function stepMetrics(frame: SampleFrame, prefix: string, bucket: StepBucket) {
  for (const [key, value] of Object.entries(bucket)) {
    if (key === 'batch') continue;
    const target =
      key.endsWith('_ms') || key.endsWith('_per_second') ? frame.gauges : frame.counters;
    target[prefix + '.' + key] = value;
  }
}

export function extractServeFrame(
  s: ServeSnapshot,
  sessionId: string,
  metrics: Histograms = {},
): SampleFrame {
  const frame = baseFrame(s, sessionId, metrics);
  const { counters: c, gauges: g } = frame;
  const { tokens, speculative, graph, pd, host_cache: cache, eplb, steps, step_timing: timing } = s;
  const { average_decode_batch, ...scheduling } = s.scheduling;
  const { active_export_leases, active_imports, ...pulls } = pd;
  const { enabled, last_drift_cosine, calibrated_slot_tax_us, ...plans } = eplb;
  Object.assign(c, scheduling, {
    computed_prefill: tokens.computed_prefill,
    reused_prompt: tokens.reused_prompt,
    committed_decode: tokens.committed_decode,
    generated_total: tokens.generated_total,
    decode_busy_ns:
      steps.decode.busy_cadence_ns +
      steps.speculative_verify.busy_cadence_ns +
      steps.mixed.busy_cadence_ns,
    spec_drafts_proposed: speculative.drafts_proposed,
    spec_drafts_accepted: speculative.drafts_accepted,
    spec_row_rounds: speculative.spec_row_rounds,
    spec_fallback_steps: speculative.fallback_steps,
    graph_body_hits: graph.body_hits,
    graph_body_misses: graph.body_misses,
    host_demotions: cache.demotions_completed,
    host_promotions: cache.promotions_completed,
    host_demotions_started: cache.demotions_started,
    host_promotions_started: cache.promotions_started,
    host_promotions_coalesced: cache.promotions_coalesced,
    host_promotions_skipped_cost: cache.promotions_skipped_cost,
    host_pacer_yielded: cache.pacer.yielded,
    host_pacer_throttled: cache.pacer.throttled,
  });
  numericFields(c, 'pd_', pulls);
  numericFields(c, 'eplb_', plans);
  for (const { position, attempted, accepted } of speculative.per_position) {
    c[`spec.${position}.attempted`] = attempted;
    c[`spec.${position}.accepted`] = accepted;
  }
  for (const [name, { active, ...outcomes }] of Object.entries(s.requests.by_ingress)) {
    g[`ingress.${name}.active`] = active;
    numericFields(c, `ingress.${name}.`, outcomes);
  }
  for (const kind of ['prefill', 'decode', 'speculative_verify', 'mixed'] as const)
    stepMetrics(frame, 'steps.' + kind, steps[kind]);
  for (const entry of steps.decode_by_batch ?? [])
    stepMetrics(frame, `batch.${entry.batch}`, entry);

  Object.assign(g, {
    prefilling_requests: s.requests.prefilling,
    decoding_requests: s.requests.decoding,
    importing_requests: active_imports,
    pd_active_export_leases: active_export_leases,
    host_pacer_in_flight_bytes: cache.pacer.in_flight_bytes,
    graph_captured: graph.captured,
    eplb_enabled: Number(enabled),
    eplb_drift_cosine: last_drift_cosine,
    eplb_calibrated_slot_tax_us: calibrated_slot_tax_us,
    average_decode_batch,
  });
  numericFields(g, 'instance.', s.instance);
  for (const tier of ['device', 'host'] as const) {
    const { pressure_ratio, occupancy_ratio, ...bytes } = s.context[tier];
    g[tier + '_pressure'] = pressure_ratio;
    g[tier + '_occupancy'] = occupancy_ratio;
    numericFields(g, tier + '_', bytes);
    for (const shard of s.context.shards ?? []) {
      const prefix = `shard.${shard.replica_id}.${shard.cp_rank}.${tier}.`;
      numericFields(g, prefix, shard[tier]);
      numericFields(g, prefix + 'state.', shard[tier].state);
      for (const track of shard[tier].tracks)
        numericFields(g, prefix + `track.${track.track_id}.`, track);
    }
  }
  if (timing.enabled && timing.samples) {
    g.gpu_utilization_pct = timing.gpu_utilization_pct;
    g.timing_samples = timing.samples;
    for (const key of [
      'cadence',
      'gpu_active',
      'gpu_skew',
      'host_bubble',
      'poll_commit',
      'schedule_prep',
      'control_wire',
      'stage_launch',
    ] as const) {
      g[key + '_ms'] = timing[key].mean_ms;
      g[key + '_p50_ms'] = timing[key].p50_ms;
      g[key + '_p95_ms'] = timing[key].p95_ms;
    }
  }
  return frame;
}

export function extractRouterFrame(
  s: RouterSnapshot,
  sessionId: string,
  metrics: Histograms = {},
): SampleFrame {
  const frame = baseFrame(s, sessionId, metrics);
  frame.connectedWorkers = s.workers
    .filter((w) => w.healthy || w.mux_sessions_alive > 0)
    .map((w) => w.instance_id)
    .sort();
  const { counters: c, gauges: g } = frame;
  const {
    computed_prefill_tokens,
    reused_prompt_tokens,
    committed_decode_tokens,
    device_usable_bytes,
    device_live_bytes,
    device_avail_bytes,
    peak_pressure_ratio,
    ...totals
  } = s.cluster_totals;
  Object.assign(c, totals, {
    computed_prefill: computed_prefill_tokens,
    reused_prompt: reused_prompt_tokens,
    committed_decode: committed_decode_tokens,
    mux_errors: s.requests.mux_errors,
  });
  for (const [key, value] of Object.entries(s.routing))
    (key.endsWith('_total') ? c : g)['routing.' + key] = value;
  Object.assign(g, {
    device_usable_bytes,
    device_live_bytes,
    device_avail_bytes,
    peak_pressure_ratio,
    prefilling_requests: s.requests.waiting_prefill,
    decoding_requests: s.requests.streaming_decode,
    importing_requests: s.requests.waiting_import,
  });
  if (device_usable_bytes) {
    g.device_pressure = Math.max(0, device_usable_bytes - device_avail_bytes) / device_usable_bytes;
    g.device_occupancy = device_live_bytes / device_usable_bytes;
  }
  numericFields(g, 'instance.', s.instance);
  for (const worker of s.workers) numericFields(g, `worker.${worker.instance_id}.`, worker);
  const links = s.pd_bandwidth_matrix ?? [];
  if (links.length) {
    g.pd_bandwidth_mean_gbps = links.reduce((sum, link) => sum + link.ewma_gbps, 0) / links.length;
    for (const link of links) {
      g[`pd.link.${link.src_instance_id}>${link.dst_instance_id}`] = link.ewma_gbps;
    }
  }
  return frame;
}
