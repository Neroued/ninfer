import { latencyFamilies, type Bucket } from './types.js';

export function emptyBucket(start = 0): Bucket {
  return { start, end: start, coveredMs: 0, counters: {}, gauges: {}, histograms: {} };
}

export function chartInterval(rangeMs: number, sourceMs: number, maxPoints: number): number {
  return Math.max(1, Math.ceil(rangeMs / maxPoints / sourceMs)) * sourceMs;
}

// Merge chronological, non-overlapping samples. A gauge may be absent for
// part of a window, so each gauge carries its own duration.
export function mergeBucket(target: Bucket, source: Bucket): void {
  if (!source.coveredMs) return;
  if (!target.coveredMs) target.start = source.start;
  target.end = source.end;
  target.coveredMs += source.coveredMs;
  for (const [name, value] of Object.entries(source.counters)) {
    target.counters[name] = (target.counters[name] ?? 0) + value;
  }
  for (const [name, next] of Object.entries(source.gauges)) {
    const prior = target.gauges[name];
    if (!prior) target.gauges[name] = [...next];
    else {
      prior[0] += next[0];
      prior[1] += next[1];
      prior[2] = Math.min(prior[2], next[2]);
      prior[3] = Math.max(prior[3], next[3]);
      prior[4] = next[4];
    }
  }
  for (const name of latencyFamilies) {
    const next = source.histograms[name];
    if (!next) continue;
    const prior = target.histograms[name];
    if (!prior) target.histograms[name] = { sumMs: next.sumMs, bins: [...next.bins] };
    else {
      if (prior.bins.length !== next.bins.length) throw new Error('Histogram layout changed');
      prior.sumMs += next.sumMs;
      for (let i = 0; i < prior.bins.length; i++) prior.bins[i] += next.bins[i];
    }
  }
}

// Assign whole samples by end time. A gap starts a new line segment even
// when both observations would fit in the same display interval.
export function appendBucket(
  groups: Bucket[],
  sample: Bucket,
  intervalMs: number,
  origin = 0,
): void {
  const last = groups.at(-1);
  if (last && sample.end <= last.end) return;
  const index = (time: number) => Math.ceil((time - origin) / intervalMs);
  if (!last || sample.start > last.end || index(sample.end) !== index(last.end)) {
    groups.push(emptyBucket(sample.start));
  }
  mergeBucket(groups[groups.length - 1], sample);
}

export function downsample(samples: readonly Bucket[], intervalMs: number, origin = 0): Bucket[] {
  const groups: Bucket[] = [];
  for (const sample of samples) appendBucket(groups, sample, intervalMs, origin);
  return groups;
}
