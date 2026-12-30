import type {
  ContextTierSnapshot,
  Summary,
  WorkerInfo,
  WorkerLiveSummary,
} from '../shared/types.js';
import type { DashboardStore } from './state/store.js';
import {
  formatBytes,
  formatInt,
  formatMs,
  formatPct,
  formatRatio,
  formatTokens,
  formatWindow,
  number,
  onOff,
  pressureTone,
  type Tone,
} from './format.js';

export type Metric = [label: string, value: string, tone?: Tone];
export interface HeroMetric {
  label: string;
  value: string;
  unit?: string;
  caption: string;
  tone?: Tone;
}
export interface Worker {
  id: string;
  role: string;
  model: string;
  info?: WorkerInfo;
  live?: Partial<WorkerLiveSummary>;
  connected: boolean;
  healthy: boolean;
  draining: boolean;
}
export const pools = ['prefill', 'unified', 'decode'] as const;
export function workers(d: DashboardStore): Worker[] {
  const info = new Map(d.routerInfo?.workers.map((w) => [w.instance_id, w]));
  const samples = new Map(d.router?.workers.map((w) => [w.instance_id, w]));
  return [...new Set([...info.keys(), ...samples.keys()])].map((id) => {
    const inventory = info.get(id);
    const prefix = 'worker.' + id + '.';
    const reading = (name: keyof WorkerLiveSummary) => last(d.summary, prefix + name);
    const live: Partial<WorkerLiveSummary> | undefined = d.inHistory
      ? {
          mux_sessions_alive: reading('mux_sessions_alive'),
          mux_rtt_us: reading('mux_rtt_us'),
          active_requests: reading('active_requests'),
          queued_requests: reading('queued_requests'),
          prefilling_requests: reading('prefilling_requests'),
          decoding_requests: reading('decoding_requests'),
          pressure_ratio: reading('pressure_ratio'),
          occupancy_ratio: reading('occupancy_ratio'),
          decode_step_ms: reading('decode_step_ms'),
          graph_hit_rate: reading('graph_hit_rate'),
        }
      : samples.get(id);
    return {
      id,
      info: inventory,
      live,
      role: live?.role ?? inventory!.role,
      model: live?.model_id ?? inventory!.model_id,
      connected:
        live?.mux_sessions_alive != null
          ? live.mux_sessions_alive > 0
          : !d.inHistory && !!inventory?.connected,
      healthy: live?.healthy ?? !!last(d.summary, prefix + 'healthy'),
      draining: live?.draining ?? !!last(d.summary, prefix + 'draining'),
    };
  });
}
export const workerStatus = (w: Worker) =>
  !w.connected ? 'Offline' : w.draining ? 'Draining' : w.healthy ? 'Healthy' : 'Unhealthy';
export const workerOk = (w: Worker) => w.connected && w.healthy && !w.draining;

type WindowSummary = Summary | null | undefined;
export const last = (summary: WindowSummary, name: string) => summary?.gauges[name]?.[4];
export const total = (summary: WindowSummary, name: string) => summary?.counters[name];
export function memoryTier(d: DashboardStore, name: 'device' | 'host'): ContextTierSnapshot | null {
  if (d.serve) return d.serve.context[name];
  if (!d.inHistory || last(d.summary, name + '_usable_bytes') == null) return null;
  const tier = Object.fromEntries(
    Object.entries(d.summary!.gauges)
      .filter(([key]) => key.startsWith(name + '_'))
      .map(([key, gauge]) => [key.slice(name.length + 1), gauge[4]]),
  );
  return {
    ...tier,
    pressure_ratio: tier.pressure,
    occupancy_ratio: tier.occupancy,
  } as ContextTierSnapshot;
}
export function features(d: DashboardStore) {
  const info = d.serveInfo,
    s = d.serve,
    h = d.summary,
    cache = s?.host_cache;
  const host = memoryTier(d, 'host');
  return {
    host: !!(
      host?.total_bytes ||
      cache?.demotions_started ||
      cache?.promotions_started ||
      cache?.promotions_skipped_cost ||
      cache?.pacer.enabled ||
      cache?.pacer.in_flight_bytes ||
      cache?.pacer.yielded ||
      cache?.pacer.throttled ||
      total(h, 'host_demotions_started') ||
      total(h, 'host_promotions_started') ||
      last(h, 'host_pacer_in_flight_bytes')
    ),
    spec: !!(
      (info && !['off', 'none'].includes(info.model.speculative.mode)) ||
      s?.speculative.drafts_proposed ||
      total(h, 'spec_drafts_proposed')
    ),
    eplb: !!(info?.model.features.eplb || s?.eplb.enabled || last(h, 'eplb_enabled')),
    graph: !!(
      info?.model.graph.enabled ||
      s?.graph.enabled ||
      s?.graph.captured ||
      last(h, 'graph_captured')
    ),
    prefix: !!(
      info?.model.features.prefix_cache ||
      s?.tokens.reused_prompt ||
      total(h, 'reused_prompt')
    ),
    pd: !!(
      info?.pd.enabled ||
      s?.pd.imports_started ||
      s?.pd.active_export_leases ||
      total(h, 'pd_imports_started') ||
      d.routerInfo?.workers.some(
        (w) => w.features.pd_enabled || w.role === 'prefill' || w.role === 'decode',
      ) ||
      d.router?.pd_bandwidth_matrix?.length ||
      d.router?.routing.disaggregated_pd_total ||
      total(h, 'routing.disaggregated_pd_total') ||
      d.points.some((p) => p.pdBandwidthGbps != null)
    ),
  };
}
export function heroMetrics(d: DashboardStore): HeroMetric[] {
  const h = d.summary,
    s = d.snapshot,
    w = h?.coveredMs ? null : s?.window_10s,
    coveredMs = w ? w.window_seconds * 1000 : h?.coveredMs,
    isRouter = d.activeScope === 'router';
  const span = d.inHistory
    ? 'Selected range'
    : coveredMs
      ? formatWindow(coveredMs) + ' average'
      : 'Awaiting samples';
  const average = h?.avgDecodeBatch ?? w?.average_decode_batch;
  const prefix = h?.prefixHitRatio ?? w?.prefix_cache_hit_ratio;
  const throughput: HeroMetric[] = [
    {
      label: isRouter ? 'Cluster decode' : 'Decode',
      value: number(h?.decodeTps ?? w?.decode_tokens_per_second, 1),
      unit: 'tok/s',
      tone: 'decode',
      caption: span + ' · Batch ' + number(average, 1),
    },
    {
      label: isRouter ? 'Cluster prefill' : 'Prefill',
      value: number(h?.prefillTps ?? w?.prefill_tokens_per_second, 1),
      unit: 'tok/s',
      tone: 'prefill',
      caption: span + ' · ' + formatPct(prefix) + ' reused',
    },
  ];
  const active = s?.requests.active ?? last(h, 'active_requests');
  const queued = s?.requests.queued ?? last(h, 'queued_requests');
  const requests: HeroMetric = {
    label: 'Requests',
    value: formatInt(active),
    unit: 'active',
    caption:
      formatInt(queued) +
      ' waiting · ' +
      formatInt(s?.requests.completed ?? total(h, 'requests_completed')) +
      ' completed',
  };
  if (isRouter) {
    const list = workers(d),
      healthy = list.filter(workerOk),
      cluster = d.router?.cluster_totals;
    const peak = d.inHistory ? h?.gauges.peak_pressure_ratio?.[3] : cluster?.peak_pressure_ratio;
    return [
      ...throughput,
      {
        label: 'Healthy workers',
        value: formatInt(healthy.length),
        unit: 'of ' + list.length,
        tone: healthy.length === list.length ? 'ok' : 'alert',
        caption: pools
          .map(
            (role) => role[0].toUpperCase() + ' ' + healthy.filter((w) => w.role === role).length,
          )
          .join('  ·  '),
      },
      {
        label: 'Peak pressure',
        value: formatPct(peak),
        tone: pressureTone(peak),
        caption:
          formatBytes(cluster?.device_live_bytes ?? last(h, 'device_live_bytes')) +
          ' live on device',
      },
      requests,
    ];
  }
  const device = memoryTier(d, 'device');
  return [
    ...throughput,
    {
      label: 'Step cadence',
      value: number(h?.stepCadenceMs ?? w?.step_cadence_ms, 2),
      unit: 'ms',
      caption:
        formatInt(d.serve?.scheduling.decode_steps ?? total(h, 'decode_steps')) + ' decode steps',
    },
    {
      label: 'Device pressure',
      value: formatPct(device?.pressure_ratio),
      tone: pressureTone(device?.pressure_ratio),
      caption:
        formatPct(device?.occupancy_ratio) +
        ' occupied · ' +
        formatBytes(device?.avail_bytes) +
        ' available',
    },
    requests,
  ];
}

export function hostMetrics(d: DashboardStore): Metric[] {
  const c = d.serve?.host_cache,
    h = d.summary;
  return [
    ['Demotions', formatInt(c?.demotions_completed ?? total(h, 'host_demotions'))],
    ['Promotions', formatInt(c?.promotions_completed ?? total(h, 'host_promotions'))],
    ['Coalesced', formatInt(c?.promotions_coalesced ?? total(h, 'host_promotions_coalesced'))],
    [
      'Cost skips',
      formatInt(c?.promotions_skipped_cost ?? total(h, 'host_promotions_skipped_cost')),
    ],
    ['Pacer', onOff(c?.pacer.enabled)],
    [
      'In flight',
      formatBytes(c?.pacer.in_flight_bytes ?? last(h, 'host_pacer_in_flight_bytes')),
      'transfer',
    ],
    ['Yielded', formatInt(c?.pacer.yielded ?? total(h, 'host_pacer_yielded'))],
    ['Throttled', formatInt(c?.pacer.throttled ?? total(h, 'host_pacer_throttled'))],
  ];
}

export function routingMetrics(d: DashboardStore): Metric[] {
  const r = d.router?.routing,
    h = d.summary;
  const c = (key: keyof NonNullable<typeof r>) => r?.[key] ?? total(h, 'routing.' + key);
  const hits = c('prefix_route_hits_total'),
    misses = c('prefix_route_misses_total');
  const ratio = hits != null && misses != null && hits + misses ? hits / (hits + misses) : null;
  const pair = (a: number | undefined, b: number | undefined) =>
    a != null && b != null ? a + b : null;
  return [
    ['Direct unified', formatInt(c('direct_unified_total'))],
    ['Disaggregated P/D', formatInt(c('disaggregated_pd_total')), 'transfer'],
    ['Prefix route hits', formatPct(ratio), 'ok'],
    ['Failovers', formatInt(c('failovers_total'))],
    ['Retries', formatInt(pair(c('prefill_retries_total'), c('decode_retries_total')))],
    ['Rejections', formatInt(pair(c('rejected_overload_total'), c('rejected_capability_total')))],
    ['Prefix hits', formatInt(hits)],
    ['Prefix misses', formatInt(misses)],
    [
      'Index entries',
      formatInt(r?.prefix_index_entries ?? last(h, 'routing.prefix_index_entries')),
    ],
    [
      'Approx. entries',
      formatInt(r?.prefix_index_approx_entries ?? last(h, 'routing.prefix_index_approx_entries')),
    ],
    ['Prefill retries', formatInt(c('prefill_retries_total'))],
    ['Decode retries', formatInt(c('decode_retries_total'))],
    ['Overload rejects', formatInt(c('rejected_overload_total'))],
    ['Capability rejects', formatInt(c('rejected_capability_total'))],
    ['Queue timeouts', formatInt(c('admission_queue_timeouts_total'))],
    ['Mux errors', formatInt(d.router?.requests.mux_errors ?? total(h, 'mux_errors'))],
  ];
}

export function railGroups(d: DashboardStore) {
  const f = features(d),
    s = d.serve,
    h = d.summary,
    t = d.router?.cluster_totals;
  const groups: { title: string; rows: Metric[] }[] = [];
  const add = (title: string, rows: Metric[]) => groups.push({ title, rows });
  if (d.activeScope === 'router') {
    add('Routing & prefix index', routingMetrics(d).slice(0, 6));
    add('Cluster memory', [
      ['Usable', formatBytes(t?.device_usable_bytes ?? last(h, 'device_usable_bytes'))],
      ['Live', formatBytes(t?.device_live_bytes ?? last(h, 'device_live_bytes'))],
      ['Available', formatBytes(t?.device_avail_bytes ?? last(h, 'device_avail_bytes'))],
      ['Peak pressure', formatPct(t?.peak_pressure_ratio ?? h?.gauges.peak_pressure_ratio?.[3])],
    ]);
    return groups;
  }
  if (f.spec)
    add('Speculative', [
      ['Accepted', formatPct(s?.speculative.acceptance_rate ?? h?.specAcceptanceRate), 'ok'],
      ['Tokens / round', number(s?.speculative.tokens_per_round ?? h?.tokensPerRound)],
    ]);
  if (f.graph)
    add('CUDA Graph', [
      ['Hit rate', formatPct(s?.graph.hit_rate ?? h?.graphHitRate), 'ok'],
      ['Captured', formatInt(s?.graph.captured ?? last(h, 'graph_captured'))],
    ]);
  if (f.prefix)
    add('Prefix cache', [
      ['Hit rate', formatPct(s?.tokens.prefix_cache_hit_ratio ?? h?.prefixHitRatio), 'ok'],
      ['Reused', formatTokens(s?.tokens.reused_prompt ?? total(h, 'reused_prompt'))],
    ]);
  if (f.host)
    add(
      'Host cache & pacer',
      hostMetrics(d).filter((_, i) => [0, 1, 5, 7].includes(i)),
    );
  if (f.pd)
    add('P/D leases & imports', [
      [
        'Active leases',
        formatInt(s?.pd.active_export_leases ?? last(h, 'pd_active_export_leases')),
      ],
      ['Active imports', formatInt(s?.pd.active_imports ?? last(h, 'importing_requests'))],
      [
        'Bytes imported',
        formatBytes(s?.pd.bytes_imported ?? total(h, 'pd_bytes_imported')),
        'transfer',
      ],
      [
        'Pull time',
        formatMs(s?.pd.pull_duration_ms_total ?? total(h, 'pd_pull_duration_ms_total')),
      ],
    ]);
  if (f.eplb)
    add('EPLB', [
      ['Plans committed', formatInt(s?.eplb.plans_committed ?? total(h, 'eplb_plans_committed'))],
      ['Drift cosine', formatRatio(s?.eplb.last_drift_cosine ?? last(h, 'eplb_drift_cosine'))],
    ]);
  return groups;
}
