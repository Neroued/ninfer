import assert from 'node:assert/strict';
import test from 'node:test';
import { latencyFamilies } from '../shared/types.js';
import { downsample } from '../shared/timeline.js';
import { extractServeFrame, extractRouterFrame } from '../server/ninfer_client.js';
import { parseHistograms } from '../server/prometheus.js';
import {
  computeInterval,
  emptyBucket,
  mergeBucket,
  summarizeBucket,
  toChartPoint,
} from '../server/statistics.js';
import { metrics, routerSnapshot, serveSnapshot } from './fixtures.js';

function frame(n: number, at = n * 1000) {
  return extractServeFrame(serveSnapshot(n, at), 'one', parseHistograms(metrics('serve', n)));
}

test('Serve deltas include first-seen positions and batches, busy cadence and pull bandwidth', () => {
  const first = frame(0),
    last = frame(2);
  const bucket = computeInterval(first, last)!;
  const s = summarizeBucket(bucket, last.bounds);
  assert.equal(s.coveredMs, 2000);
  assert.equal(s.decodeTps, 10);
  assert.equal(s.prefillTps, 40);
  assert.equal(s.avgDecodeBatch, 2);
  assert.equal(s.stepCadenceMs, 3);
  assert.equal(s.specAcceptanceRate, 0.5);
  assert.equal(s.tokensPerRound, 1.5);
  assert.equal(s.prefixHitRatio, 0.2);
  assert.equal(s.graphHitRate, 0.75);
  assert.equal(s.pdTransferGbps, 4);
  assert.equal(s.prefixRouteHitRatio, null);
  assert.equal(s.counters['batch.2.steady_ns'], 8e6);
  assert.equal(s.counters['spec.0.accepted'], 4);
  assert.equal(s.counters['ingress.direct.completed'], 2);
  assert.equal(s.counters.eplb_plans_proposed, 2);
  for (const key of [
    'preemptions',
    'optimistic_rollbacks',
    'spec_fallback_steps',
    'host_demotions',
    'host_promotions',
    'pd_imports_completed',
    'requests_completed',
  ])
    assert.equal(s.counters[key], 2, key);
  for (const name of latencyFamilies) {
    assert.equal(s[name].count, 2);
    assert.equal(s[name].mean, 10);
  }
  const point = toChartPoint(bucket);
  assert.equal(point.deviceOccupancy, 0.7);
  assert.equal(point.hostPressureMin, 0.5);
  assert.equal(point.active, 4);
  assert.equal(point.gpuActiveMsMax, 1);
  assert.equal(point.gpuSkewMs, 1);
  assert.equal(point.hostBubbleMs, 1);
  assert.equal(point.prefilling, 1);
  assert.equal(point.decoding, 2);
  assert.equal(point.importing, 1);
});

test('Router routing counters, cluster byte ratios, instantaneous gauges and link bandwidth', () => {
  const start = routerSnapshot(1),
    end = routerSnapshot(3);
  end.routing.prefix_index_entries = 0;
  end.cluster_totals.spec_row_rounds = start.cluster_totals.spec_row_rounds;
  const a = extractRouterFrame(start, 'cluster'),
    b = extractRouterFrame(end, 'cluster');
  const bucket = computeInterval(a, b)!;
  const s = summarizeBucket(bucket, {});
  assert.equal(s.decodeTps, 10);
  assert.equal(s.stepCadenceMs, 3);
  assert.equal(s.avgDecodeBatch, 2);
  assert.equal(s.tokensPerRound, 1.25);
  assert.equal(s.graphHitRate, null);
  assert.equal(s.pdTransferGbps, 15);
  assert.equal(s.prefixRouteHitRatio, 0.75);
  assert.equal(s.counters['routing.disaggregated_pd_total'], 2);
  assert.equal(s.counters['routing.direct_unified_total'], 4);
  assert.equal(s.counters['routing.failovers_total'], 2);
  assert.equal(s.counters.mux_errors, 2);
  assert.equal(s.gauges['routing.prefix_index_entries'][4], 0);
  const point = toChartPoint(bucket);
  assert.equal(point.pdBandwidthGbps, 15);
  assert.equal(point.pdBandwidthGbpsMax, 15);
  assert.equal(point.devicePressure, 0.5);
  assert.equal(point.deviceOccupancy, 0.7);
  assert.equal(point.hostPressure, null);
  assert.equal(point.importing, 1);
  assert.equal(point.gpuActiveMs, null);
});

test('router rebaselines a warm join or reconnect and accepts departures and reordered workers', () => {
  const frame = (n: number, online: boolean, lifetime: number) => {
    const s = routerSnapshot(n);
    s.workers.push({
      ...s.workers[0],
      instance_id: 'new',
      healthy: false,
      mux_sessions_alive: online ? 1 : 0,
    });
    if (n % 2) s.workers.reverse();
    s.cluster_totals.committed_decode_tokens += lifetime;
    return extractRouterFrame(s, 'cluster');
  };
  const initial = frame(1, false, 0),
    joined = frame(2, true, 50_000),
    steady = frame(3, true, 50_000),
    left = frame(4, false, 50_000);
  assert.equal(computeInterval(initial, joined), null);
  const next = toChartPoint(computeInterval(joined, steady)!);
  assert.equal(next.decode, 10);
  assert.equal(next.peakPressure, 0.8);
  assert.equal(toChartPoint(computeInterval(steady, left)!).decode, 10);
  assert.equal(computeInterval(left, frame(5, true, 100_000)), null);
});

test('merged cadence and pull bandwidth use total steps and duration, retaining sample extrema', () => {
  const a = frame(0),
    b = frame(1),
    c = frame(2);
  Object.assign(b.counters, {
    decode_steps: 100,
    decode_busy_ns: 1e9,
    pd_pull_duration_ms_total: 1,
  });
  Object.assign(c.counters, {
    decode_steps: 101,
    decode_busy_ns: 1.1e9,
    pd_pull_duration_ms_total: 10,
  });
  const merged = emptyBucket();
  mergeBucket(merged, computeInterval(a, b)!);
  mergeBucket(merged, computeInterval(b, c)!);
  const point = toChartPoint(merged);
  assert.ok(Math.abs(point.stepMs! - 1100 / 101) < 1e-9);
  assert.deepEqual([point.stepMsMin, point.stepMsMax], [10, 100]);
  // Two 1 MB pulls took 1 ms and 9 ms respectively.
  assert.ok(Math.abs(point.pdBandwidthGbps! - 1.6) < 1e-9);
  assert.ok(Math.abs(point.pdBandwidthGbpsMin! - 8 / 9) < 1e-9);
  assert.equal(point.pdBandwidthGbpsMax, 8);
});

test('reject restarts, clock reversals, regressing counters and incompatible histograms', () => {
  const a = frame(2),
    b = frame(3);
  for (const patch of [
    { sessionId: 'other' },
    { monotonicNs: a.monotonicNs },
    { at: a.at - 1 },
    { counters: { ...b.counters, preemptions: 1 } },
    { bounds: { ...b.bounds, ttft: [2] } },
  ])
    assert.equal(computeInterval(a, { ...b, ...patch }), null);
  const x = extractRouterFrame(routerSnapshot(2), 'cluster'),
    y = extractRouterFrame(routerSnapshot(3), 'cluster');
  y.counters['routing.prefix_route_hits_total'] = 0;
  assert.equal(computeInterval(x, y), null);
});

test('hierarchical rollups preserve coverage, sparse timing, extrema, histograms and window rates', () => {
  const a = frame(0),
    b = frame(2, 500),
    c = frame(3, 2000);
  c.gauges.device_pressure = 0.9;
  delete c.gauges.gpu_active_ms;
  c.counters.decode_busy_ns += 12e6;
  const first = computeInterval(a, b)!,
    second = computeInterval(b, c)!;
  const minute = emptyBucket(),
    hour = emptyBucket();
  mergeBucket(minute, first);
  mergeBucket(minute, second);
  mergeBucket(hour, minute);
  assert.deepEqual(hour.gauges.device_pressure, [1600, 2000, 0.5, 0.9, 0.9]);
  assert.deepEqual(hour.gauges.gpu_active_ms, [500, 500, 1, 1, 1]);
  const summary = summarizeBucket(hour, c.bounds);
  assert.equal(summary.decodeTps, 15);
  assert.equal(summary.stepCadenceMs, 4);
  assert.equal(summary.ttft.count, 3);
  assert.equal(summary.tpot.mean, 10);
  const p = toChartPoint(hour);
  assert.equal(p.devicePressure, 0.8);
  assert.equal(p.decodeMin, 10 / 1.5);
  assert.equal(p.decodeMax, 40);
  assert.equal(p.prefill, 60);
  assert.equal(p.stepMs, summary.stepCadenceMs);
  assert.equal(p.stepMsMin, 3);
  assert.equal(p.stepMsMax, 6);
  assert.deepEqual(downsample([first, second], 2000), [hour]);
  assert.equal(downsample([first, { ...second, start: 700 }], 2000).length, 2);
  assert.equal(first.histograms.ttft!.bins[1], 2);
});
