import {
  chartSeries,
  latencyFamilies,
  type Bucket,
  type ChartPoint,
  type ChartSeries,
  type Distribution,
  type Distributions,
  type GaugeTuple,
  type HistogramBounds,
  type HistogramDelta,
  type Summary,
} from '../shared/types.js';
import { emptyBucket } from '../shared/timeline.js';
import type { SampleFrame } from './ninfer_client.js';
export { emptyBucket, mergeBucket } from '../shared/timeline.js';

function ratio(numerator = 0, denominator = 0): number | null {
  return denominator > 0 ? numerator / denominator : null;
}

function bandwidth(c: Bucket['counters']): number | null {
  return ratio(c.pd_bytes_imported * 8, c.pd_pull_duration_ms_total * 1e6);
}

export function computeInterval(before: SampleFrame, after: SampleFrame): Bucket | null {
  const ms = (after.monotonicNs - before.monotonicNs) / 1e6;
  if (before.sessionId !== after.sessionId || !(ms > 0) || !(after.at > before.at)) return null;
  // Router totals include a joining worker's lifetime counters on its first rollup.
  if (after.connectedWorkers) {
    const prior = new Set(before.connectedWorkers);
    if (after.connectedWorkers.some((id) => !prior.has(id))) return null;
  }
  const bucket = emptyBucket(before.at);
  bucket.end = after.at;
  bucket.coveredMs = ms;
  const c = bucket.counters;
  for (const [key, value] of Object.entries(after.counters)) {
    // The codec omits a position or batch until its first observation.
    const delta = value - (before.counters[key] ?? 0);
    if (!(delta >= 0)) return null;
    if (delta || !(key.startsWith('batch.') || key.startsWith('spec.'))) c[key] = delta;
  }
  for (const name of latencyFamilies) {
    const a = before.histograms[name],
      b = after.histograms[name];
    if (!a || !b) continue;
    const edges = before.bounds[name];
    if (
      a.bins.length !== b.bins.length ||
      !edges ||
      edges.some((v, i) => v !== after.bounds[name]?.[i])
    )
      return null;
    const bins = b.bins.map((count, index) => count - a.bins[index]);
    const sumMs = b.sumMs - a.sumMs;
    if (sumMs < 0 || bins.some((n) => n < 0)) return null;
    bucket.histograms[name] = { bins, sumMs };
  }
  function gauge(name: string, value: number | null) {
    if (value !== null) bucket.gauges[name] = [value * ms, ms, value, value, value];
  }
  for (const [name, value] of Object.entries(after.gauges)) gauge(name, value);
  gauge('decode_tps', (c.committed_decode * 1000) / ms);
  gauge('prefill_tps', (c.computed_prefill * 1000) / ms);
  gauge('step_cadence_ms', ratio(c.decode_busy_ns / 1e6, c.decode_steps));
  if (c.pd_pull_duration_ms_total > 0) gauge('pd_bandwidth_mean_gbps', bandwidth(c));
  return bucket;
}

export function gaugeMean(gauge?: GaugeTuple): number | null {
  return gauge ? ratio(gauge[0], gauge[1]) : null;
}

function distribution(bounds: number[] = [], histogram?: HistogramDelta): Distribution {
  const bins = histogram?.bins ?? new Array<number>(bounds.length + 1).fill(0);
  const count = bins.reduce((a, b) => a + b, 0);
  // Linear interpolation within a finite bin. No finite estimate is
  // available for observations in the open-ended overflow bin.
  function quantile(q: number) {
    const rank = q * count;
    let below = 0;
    for (let i = 0; i < bounds.length; i++) {
      if (bins[i] && below + bins[i] >= rank) {
        const low = i ? bounds[i - 1] : 0;
        return low + ((bounds[i] - low) * (rank - below)) / bins[i];
      }
      below += bins[i];
    }
    return null;
  }
  return {
    count,
    mean: ratio(histogram?.sumMs, count),
    p50: quantile(0.5),
    p90: quantile(0.9),
    p95: quantile(0.95),
    p99: quantile(0.99),
    bounds,
    bins,
  };
}

export function summarizeHistograms(bucket: Bucket, bounds: HistogramBounds): Distributions {
  const result = {} as Distributions;
  for (const key of latencyFamilies)
    result[key] = distribution(bounds[key], bucket.histograms[key]);
  return result;
}

export function summarizeBucket(bucket: Bucket, bounds: HistogramBounds): Summary {
  const { counters: c, gauges, coveredMs } = bucket;
  const hits = c['routing.prefix_route_hits_total'],
    misses = c['routing.prefix_route_misses_total'];
  return {
    coveredMs,
    counters: c,
    gauges,
    decodeTps: ratio(c.committed_decode, coveredMs / 1000),
    prefillTps: ratio(c.computed_prefill, coveredMs / 1000),
    avgDecodeBatch: ratio(c.decode_row_rounds, c.decode_steps),
    stepCadenceMs: ratio(c.decode_busy_ns / 1e6, c.decode_steps),
    specAcceptanceRate: ratio(c.spec_drafts_accepted, c.spec_drafts_proposed),
    tokensPerRound: c.spec_row_rounds
      ? 1 + c.spec_drafts_accepted / c.spec_row_rounds
      : ratio(c.committed_decode, c.decode_row_rounds),
    prefixHitRatio: ratio(c.reused_prompt, c.computed_prefill + c.reused_prompt),
    graphHitRate: ratio(c.graph_body_hits, c.graph_body_hits + c.graph_body_misses),
    pdTransferGbps: bandwidth(c) ?? gaugeMean(gauges.pd_bandwidth_mean_gbps),
    prefixRouteHitRatio: ratio(hits, hits + misses),
    ...summarizeHistograms(bucket, bounds),
  };
}

export function toChartPoint(bucket: Bucket): ChartPoint {
  const point = { start: bucket.start, at: bucket.end, coveredMs: bucket.coveredMs } as ChartPoint;
  for (const key of Object.keys(chartSeries) as ChartSeries[]) {
    const gauge = bucket.gauges[chartSeries[key]];
    point[key] = gaugeMean(gauge);
    point[`${key}Min`] = gauge?.[2] ?? null;
    point[`${key}Max`] = gauge?.[3] ?? null;
  }
  // Merged means use the total steps and pull duration. Gauges retain the envelope.
  const c = bucket.counters;
  point.stepMs = ratio(c.decode_busy_ns / 1e6, c.decode_steps) ?? point.stepMs;
  point.pdBandwidthGbps = bandwidth(c) ?? point.pdBandwidthGbps;
  return point;
}
