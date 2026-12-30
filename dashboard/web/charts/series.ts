import {
  chartSeries,
  type ChartPoint,
  type ChartSeries,
  type ServeSnapshot,
  type ThemeDefinition,
} from '../../shared/types.js';
import {
  formatRate,
  formatMs,
  formatInt,
  formatPct,
  formatRatio,
  formatGbps,
  type Reading,
} from '../format.js';

type Color = keyof ThemeDefinition['colors'];
interface Series {
  label: string;
  unit: string;
  format: (value: Reading) => string;
  stroke: Color;
  fill?: Color;
  envelope?: boolean;
  domain?: [number, number];
  dashed?: boolean;
}
const pressure = { unit: '%', format: formatPct, domain: [0, 1] as [number, number] };
const rate = { unit: 'tok/s', format: formatRate, envelope: true };
const ms = { unit: 'ms', format: formatMs, envelope: true };
const count = { unit: 'requests', format: formatInt };
export const series: Record<ChartSeries, Series> = {
  decode: { ...rate, label: 'Decode', stroke: 'decode', fill: 'decode-fill' },
  prefill: { ...rate, label: 'Prefill', stroke: 'prefill', fill: 'prefill-fill' },
  stepMs: { ...ms, label: 'Cadence', stroke: 'decode', fill: 'decode-fill' },
  devicePressure: {
    ...pressure,
    label: 'Pressure',
    stroke: 'decode',
    fill: 'decode-fill',
    envelope: true,
  },
  peakPressure: {
    ...pressure,
    label: 'Peak pressure',
    stroke: 'decode',
    fill: 'decode-fill',
    envelope: true,
  },
  deviceOccupancy: { ...pressure, label: 'Occupancy', stroke: 'decode', dashed: true },
  hostPressure: {
    ...pressure,
    label: 'Host',
    stroke: 'transfer',
    fill: 'transfer-fill',
    envelope: true,
  },
  hostOccupancy: { ...pressure, label: 'Host occ.', stroke: 'transfer', dashed: true },
  active: { ...count, label: 'Active', stroke: 'ink' },
  queued: { ...count, label: 'Queued', stroke: 'muted', dashed: true },
  prefilling: { ...count, label: 'Prefill', stroke: 'prefill' },
  decoding: { ...count, label: 'Decode', stroke: 'decode' },
  importing: { ...count, label: 'Import', stroke: 'transfer' },
  pdBandwidthGbps: {
    label: 'P/D',
    unit: 'Gbit/s',
    format: formatGbps,
    stroke: 'transfer',
    fill: 'transfer-fill',
    envelope: true,
  },
  gpuActiveMs: { ...ms, label: 'GPU active', stroke: 'decode', fill: 'decode-fill' },
  gpuSkewMs: { ...ms, label: 'GPU skew', stroke: 'prefill', fill: 'prefill-fill' },
  hostBubbleMs: { ...ms, label: 'Host bubble', stroke: 'transfer', fill: 'transfer-fill' },
  eplbDriftCosine: {
    label: 'Cosine',
    unit: 'cosine',
    format: formatRatio,
    stroke: 'transfer',
    fill: 'transfer-fill',
    envelope: true,
    domain: [-1, 1],
  },
};

export interface Panel {
  title: string;
  keys: ChartSeries[];
}
export const panels = {
  throughput: { title: 'Throughput', keys: ['decode', 'prefill'] },
  clusterThroughput: { title: 'Cluster throughput', keys: ['decode', 'prefill'] },
  cadence: { title: 'Step cadence', keys: ['stepMs'] },
  device: { title: 'Device memory', keys: ['devicePressure', 'deviceOccupancy'] },
  memory: {
    title: 'Context memory',
    keys: ['devicePressure', 'deviceOccupancy', 'hostPressure', 'hostOccupancy'],
  },
  concurrency: { title: 'Concurrency', keys: ['active', 'queued', 'prefilling', 'decoding'] },
  clusterConcurrency: { title: 'Concurrency', keys: ['active', 'queued', 'importing'] },
  peak: { title: 'Peak device pressure', keys: ['peakPressure'] },
  transfer: { title: 'P/D transfer', keys: ['pdBandwidthGbps'] },
  timing: { title: 'Step timing', keys: ['gpuActiveMs', 'gpuSkewMs', 'hostBubbleMs'] },
  drift: { title: 'EPLB drift', keys: ['eplbDriftCosine'] },
} satisfies Record<string, Panel>;
export type PanelId = keyof typeof panels;

// uPlot column order: Unix milliseconds, visible means, then each high/low pair.
export const envelopes = (keys: ChartSeries[]) => keys.filter((k) => series[k].envelope);
type Values = (number | null)[];
export type PlotData = [number[], ...Values[]];
export function buildUPlotData(
  points: ChartPoint[],
  keys: ChartSeries[],
  gapThreshold = 0,
): PlotData {
  const columns: (ChartSeries | `${ChartSeries}Max` | `${ChartSeries}Min`)[] = [
    ...keys,
    ...envelopes(keys).flatMap((k) => [`${k}Max`, `${k}Min`] as const),
  ];
  const x: number[] = [],
    y = columns.map((): Values => []);
  for (const p of points) {
    const previous = x.at(-1);
    if (previous != null && p.start > previous + gapThreshold) {
      x.push((previous + p.start) / 2);
      for (const col of y) col.push(null);
    }
    x.push(p.at);
    columns.forEach((key, i) => y[i].push(p[key] ?? null));
  }
  return [x, ...y];
}

function busyNs(s: ServeSnapshot) {
  return (
    s.steps.decode.busy_cadence_ns +
    s.steps.speculative_verify.busy_cadence_ns +
    s.steps.mixed.busy_cadence_ns
  );
}

// Match the collector's monotonic denominator. Wall time only locates the sample.
export function pushWorkerRingPoint(
  ring: ChartPoint[],
  before: ServeSnapshot | null,
  s: ServeSnapshot,
  maxPoints = 120,
) {
  if (!before) return ring;
  const start = before.timestamp_unix_ms,
    at = s.timestamp_unix_ms;
  const coveredMs = (s.monotonic_ns - before.monotonic_ns) / 1e6;
  const decode = s.tokens.committed_decode - before.tokens.committed_decode;
  const prefill = s.tokens.computed_prefill - before.tokens.computed_prefill;
  const steps = s.scheduling.decode_steps - before.scheduling.decode_steps;
  const busy = busyNs(s) - busyNs(before);
  const bytes = s.pd.bytes_imported - before.pd.bytes_imported;
  const pull = s.pd.pull_duration_ms_total - before.pd.pull_duration_ms_total;
  if (
    before.instance.id !== s.instance.id ||
    s.uptime_seconds < before.uptime_seconds ||
    Math.min(decode, prefill, steps, busy, bytes, pull) < 0
  ) {
    ring.length = 0;
    return ring;
  }
  if (at <= start || coveredMs <= 0 || (ring.at(-1)?.at ?? -Infinity) >= at) return ring;
  const timing = s.step_timing.enabled && s.step_timing.samples ? s.step_timing : null;
  const values: Record<ChartSeries, number | null> = {
    decode: (decode * 1000) / coveredMs,
    prefill: (prefill * 1000) / coveredMs,
    stepMs: steps ? busy / 1e6 / steps : null,
    devicePressure: s.context.device.pressure_ratio,
    peakPressure: null,
    deviceOccupancy: s.context.device.occupancy_ratio,
    hostPressure: s.context.host.pressure_ratio,
    hostOccupancy: s.context.host.occupancy_ratio,
    active: s.requests.active,
    queued: s.requests.queued,
    prefilling: s.requests.prefilling,
    decoding: s.requests.decoding,
    importing: s.pd.active_imports,
    pdBandwidthGbps: pull ? (bytes * 8) / (pull * 1e6) : null,
    gpuActiveMs: timing?.gpu_active.mean_ms ?? null,
    gpuSkewMs: timing?.gpu_skew.mean_ms ?? null,
    hostBubbleMs: timing?.host_bubble.mean_ms ?? null,
    eplbDriftCosine: s.eplb.enabled ? s.eplb.last_drift_cosine : null,
  };
  const point = { start, at, coveredMs, ...values } as ChartPoint;
  for (const key of Object.keys(chartSeries) as ChartSeries[])
    point[`${key}Min`] = point[`${key}Max`] = values[key];
  ring.push(point);
  if (ring.length > maxPoints) ring.splice(0, ring.length - maxPoints);
  return ring;
}
