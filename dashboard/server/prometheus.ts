import { latencyFamilies, type LatencyFamily } from '../shared/types.js';

// Names and units are those of Exposition::common in the metrics exporter.
const families: Record<LatencyFamily, string> = {
  ttft: 'ninfer_request_ttft_seconds',
  tpot: 'ninfer_request_tpot_seconds',
  e2e: 'ninfer_request_e2e_seconds',
  queue: 'ninfer_request_queue_seconds',
  pdTransfer: 'ninfer_pd_transfer_seconds',
};

export interface Histogram {
  bounds: number[]; // Finite upper bounds in seconds.
  cumulativeCounts: number[]; // Includes +Inf.
  bins: number[];
  count: number;
  sum: number; // Seconds.
}

export type Histograms = Partial<Record<LatencyFamily, Histogram>>;
const samples = new Map<string, [LatencyFamily, 'bucket' | 'sum' | 'count']>();
for (const key of latencyFamilies) {
  for (const suffix of ['bucket', 'sum', 'count'] as const) {
    samples.set(`${families[key]}_${suffix}`, [key, suffix]);
  }
}

function upperBound(labels: string): number {
  // Consume whole quoted values, including escaped quotes and commas.
  for (const [, key, value] of labels.matchAll(/(\w+)\s*=\s*"((?:[^"\\]|\\.)*)"/g)) {
    if (key === 'le') return value === '+Inf' ? Infinity : Number(value);
  }
  return NaN;
}

export function parseHistograms(text: string): Histograms {
  const output: Histograms = {};
  for (const line of text.split('\n')) {
    if (!line.startsWith('ninfer_')) continue;
    const split = line.search(/[{\s]/);
    const sample = samples.get(line.slice(0, split));
    if (!sample) continue;
    const [key, kind] = sample;
    const end = line[split] === '{' ? line.lastIndexOf('}') + 1 : split;
    const value = Number(line.slice(end).trim().split(/\s+/, 1)[0]);
    const h = (output[key] ??= {
      bounds: [],
      cumulativeCounts: [],
      bins: [],
      count: NaN,
      sum: NaN,
    } as Histogram);
    if (!Number.isFinite(value) || value < 0 || (kind !== 'sum' && !Number.isSafeInteger(value)))
      throw new Error(`Invalid ${key} ${kind}`);
    if (kind === 'bucket') {
      const bound = upperBound(line.slice(split, end));
      const previous = h.cumulativeCounts.at(-1) ?? 0;
      if (
        !(bound > (h.bounds.at(-1) ?? -1)) ||
        value < previous ||
        h.bounds.length !== h.bins.length
      )
        throw new Error(`Invalid ${key} histogram bucket`);
      if (bound !== Infinity) h.bounds.push(bound);
      h.cumulativeCounts.push(value);
      h.bins.push(value - previous);
    } else h[kind] = value;
  }
  for (const [key, h] of Object.entries(output)) {
    if (
      h.bins.length !== h.bounds.length + 1 ||
      h.count !== h.cumulativeCounts.at(-1) ||
      !Number.isFinite(h.sum)
    )
      throw new Error(`Incomplete ${key} histogram`);
  }
  return output;
}
