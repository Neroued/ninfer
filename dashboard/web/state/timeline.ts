import type { ChartPoint, HistoryResult } from '../../shared/types.js';
import { api, type WindowQuery } from './api.js';

export interface Timeline extends Omit<HistoryResult, 'buckets'> {
  peaks: ChartPoint[];
  spanMs: number;
}

// Router devicePressure is a cluster aggregate. The distinct peak gauge
// describes the most pressured worker, including spikes within each bucket.
export function appendPeaks(
  peaks: ChartPoint[],
  result: Pick<HistoryResult, 'buckets' | 'points'>,
  intervalMs: number,
) {
  for (const [i, bucket] of (result.buckets ?? []).entries()) {
    const gauge = bucket.gauges.peak_pressure_ratio;
    const point = result.points[i];
    const last = peaks.at(-1);
    if (last && last.at >= point.at) continue;
    const next = {
      ...point,
      devicePressure: gauge?.[3] ?? null,
      devicePressureMax: gauge?.[3] ?? null,
      devicePressureMin: gauge?.[2] ?? null,
    };
    if (
      last &&
      gauge &&
      last.devicePressureMin != null &&
      last.devicePressureMax != null &&
      last.at === point.start &&
      Math.ceil(last.at / intervalMs) === Math.ceil(point.at / intervalMs)
    ) {
      next.start = last.start;
      next.coveredMs += last.coveredMs;
      next.devicePressure = next.devicePressureMax = Math.max(last.devicePressureMax, gauge[3]);
      next.devicePressureMin = Math.min(last.devicePressureMin, gauge[2]);
      peaks.pop();
    }
    peaks.push(next);
  }
}

export async function readTimeline(
  id: string,
  range: WindowQuery,
  router: boolean,
  previous: Timeline | null,
  signal: AbortSignal,
): Promise<Timeline> {
  // Full buckets contain every worker's gauges. Fetch them once for the
  // selected range, then only for the new tail. Retain just the peak series.
  const spanMs = range.to - range.from;
  const cursor = previous?.peaks.at(-1)?.at;
  const extend =
    router &&
    previous?.sessionId === range.session &&
    previous.targetId === id &&
    previous.spanMs === spanMs &&
    cursor != null &&
    cursor > range.from &&
    range.to >= previous.to;
  const { buckets, ...window } = await api.history(
    id,
    { ...range, points: 480, include_buckets: router && !extend ? 1 : undefined },
    signal,
  );
  signal.throwIfAborted();
  const peaks = extend ? previous.peaks.filter((p) => p.at > window.from) : [];
  const end = window.points.at(-1)?.at;
  if (buckets) appendPeaks(peaks, { points: window.points, buckets }, window.aggregationMs);
  else if (extend && end != null && end > cursor) {
    const tail = await api.history(
      id,
      { session: range.session, from: cursor, to: end, points: 480, include_buckets: 1 },
      signal,
    );
    signal.throwIfAborted();
    appendPeaks(peaks, tail, window.aggregationMs);
  }
  return { ...window, peaks, spanMs };
}
