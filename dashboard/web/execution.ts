import type { ServeIngress, ServeSnapshot, StepTimingSummary } from '../shared/types.js';
import type { DashboardStore } from './state/store.js';
import { formatInt, formatPct, formatRatio, measure, onOff } from './format.js';
import { last, total, type Metric } from './metrics.js';

export const stages = {
  cadence: 'Cadence',
  gpu_active: 'GPU active',
  gpu_skew: 'GPU skew',
  host_bubble: 'Host bubble',
  poll_commit: 'Poll & commit',
  schedule_prep: 'Schedule prep',
  control_wire: 'Control wire',
  stage_launch: 'Stage launch',
};
export function timingStats(d: DashboardStore) {
  const keys = Object.keys(stages) as (keyof typeof stages)[];
  return keys.map((k) => {
    const latest = d.serve?.step_timing[k];
    return {
      label: stages[k],
      values: [
        latest?.mean_ms ?? last(d.summary, k + '_ms'),
        latest?.p50_ms ?? last(d.summary, k + '_p50_ms'),
        latest?.p95_ms ?? last(d.summary, k + '_p95_ms'),
      ],
    };
  });
}
export const timingCapacity = (timing?: StepTimingSummary) =>
  timing ? formatInt(timing.samples) + ' / ' + formatInt(timing.window_capacity) : '—';

function indices(d: DashboardStore, pattern: RegExp) {
  return Object.keys(d.summary?.counters ?? {})
    .flatMap((key) => {
      const match = pattern.exec(key);
      return match ? [Number(match[1])] : [];
    })
    .sort((a, b) => a - b);
}

export function batches(d: DashboardStore) {
  if (!d.inHistory) return d.serve?.steps.decode_by_batch ?? [];
  return indices(d, /^batch\.(\d+)\.steps$/).map((batch) => {
    const prefix = 'batch.' + batch + '.';
    const c = (key: string) => total(d.summary, prefix + key) ?? 0;
    const steady_steps = c('steady_steps'),
      ns = c('steady_ns'),
      steps = c('steps');
    return {
      batch,
      steps,
      steady_steps,
      steady_cadence_ms: steady_steps ? ns / 1e6 / steady_steps : null,
      steady_decode_tokens_per_second: ns ? (c('steady_tokens') * 1e9) / ns : null,
      latency_mean_ms: steps ? c('total_latency_ns') / 1e6 / steps : null,
      // Only lifetime extrema are exported. They cannot describe an arbitrary interval.
      latency_min_ms: null,
      latency_max_ms: null,
    };
  });
}
export function speculative(d: DashboardStore) {
  const h = d.summary;
  return (
    d.serve?.speculative ?? {
      drafts_proposed: total(h, 'spec_drafts_proposed'),
      drafts_accepted: total(h, 'spec_drafts_accepted'),
      fallback_steps: total(h, 'spec_fallback_steps'),
      acceptance_rate: h?.specAcceptanceRate,
      tokens_per_round: h?.tokensPerRound,
      per_position: indices(d, /^spec\.(\d+)\.attempted$/).map((position) => {
        const attempted = total(h, 'spec.' + position + '.attempted')!,
          accepted = total(h, 'spec.' + position + '.accepted') ?? 0;
        return {
          position,
          attempted,
          accepted,
          acceptance_rate: attempted ? accepted / attempted : 0,
        };
      }),
    }
  );
}
export function ingressRows(d: DashboardStore) {
  const keys: ServeIngress[] = ['direct', 'mux_prefill', 'mux_decode', 'mux_unified'];
  return keys.map((key) => {
    const row = d.serve?.requests.by_ingress[key];
    const prefix = 'ingress.' + key + '.';
    const counters = ['total', 'completed', 'cancelled', 'failed', 'rejected'] as const;
    return {
      key,
      values: [
        row?.active ?? last(d.summary, prefix + 'active'),
        ...counters.map((k) => row?.[k] ?? total(d.summary, prefix + k)),
      ],
    };
  });
}

export function graphMetrics(d: DashboardStore): Metric[] {
  const g = d.serve?.graph,
    h = d.summary,
    model = d.serveInfo?.model.graph;
  return [
    ['Enabled', onOff(g?.enabled ?? model?.enabled)],
    ['Captured', formatInt(g?.captured ?? last(h, 'graph_captured'))],
    ['Hit rate', formatPct(g?.hit_rate ?? h?.graphHitRate), 'ok'],
    ['Body hits', formatInt(g?.body_hits ?? total(h, 'graph_body_hits'))],
    ['Body misses', formatInt(g?.body_misses ?? total(h, 'graph_body_misses'))],
    ['Buckets', model?.buckets.join(', ') || '—'],
  ];
}
export function scheduleMetrics(d: DashboardStore): Metric[] {
  const s = d.serve?.scheduling,
    h = d.summary;
  return [
    ['Preemptions', formatInt(s?.preemptions ?? total(h, 'preemptions'))],
    [
      'Optimistic rollbacks',
      formatInt(s?.optimistic_rollbacks ?? total(h, 'optimistic_rollbacks')),
    ],
    ['Hybrid domain steps', formatInt(s?.hybrid_domain_steps ?? total(h, 'hybrid_domain_steps'))],
    [
      'Zero-source commands',
      formatInt(s?.zero_source_commands ?? total(h, 'zero_source_commands')),
    ],
  ];
}
export function eplbMetrics(d: DashboardStore): Metric[] {
  const e = d.serve?.eplb,
    h = d.summary;
  const keys: Partial<Record<keyof ServeSnapshot['eplb'], string>> = {
    steps_observed: 'Observed steps',
    slow_windows: 'Slow windows',
    fast_drifts: 'Fast drifts',
    plans_proposed: 'Plans proposed',
    plans_committed: 'Plans committed',
    plans_aborted: 'Plans aborted',
    slots_transferred: 'Slots transferred',
    primary_swaps: 'Primary swaps',
    replicas_created: 'Replicas created',
    replicas_evicted: 'Replicas evicted',
    calib_cache_hits: 'Calibration hits',
    calib_cache_misses: 'Calibration misses',
  };
  return [
    ['Drift cosine', formatRatio(e?.last_drift_cosine ?? last(h, 'eplb_drift_cosine'))],
    [
      'Slot cost',
      measure(e?.calibrated_slot_tax_us ?? last(h, 'eplb_calibrated_slot_tax_us'), 'µs'),
    ],
    ...Object.entries(keys).map(([k, name]): Metric => [
      name,
      formatInt(Number(e?.[k as keyof typeof e] ?? total(h, 'eplb_' + k))),
    ]),
  ];
}
