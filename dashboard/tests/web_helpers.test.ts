import assert from 'node:assert/strict';
import test from 'node:test';
import { ref, shallowRef } from 'vue';
import { defaultThemes } from '../shared/default_themes.js';
import { emptyBucket } from '../shared/timeline.js';
import { summarizeBucket } from '../server/statistics.js';
import type { ChartPoint } from '../shared/types.js';
import { buildUPlotData, panels, pushWorkerRingPoint } from '../web/charts/series.js';
import {
  formatAge,
  formatBytes,
  formatClock,
  formatDateTimeLocal,
  formatDuration,
  formatGbps,
  formatInt,
  formatMs,
  formatPct,
  formatRate,
  formatRatio,
  formatTokens,
  formatTopology,
  formatWindow,
} from '../web/format.js';
import { workerLatencies } from '../web/latency.js';
import { heroMetrics } from '../web/metrics.js';
import { api } from '../web/state/api.js';
import { filterEvents, filterRequests, useLedger } from '../web/state/ledger.js';
import type { DashboardStore } from '../web/state/store.js';
import { tabs, coerceTab } from '../web/tabs.js';
import { resolveTheme } from '../web/theme.js';
import { event, request, serveInfo, serveSnapshot } from './fixtures.js';

test('formatters distinguish binary storage, decimal network rates and ratios', () => {
  assert.equal(formatBytes(0), '0 B');
  assert.equal(formatBytes(1536), '1.5 KiB');
  assert.equal(formatBytes(3 * 1024 ** 3), '3 GiB');
  assert.equal(formatRate(1234.56), '1,234.6 tok/s');
  assert.equal(formatTokens(4200), '4,200 tok');
  assert.equal(formatMs(0.125), '0.125 ms');
  assert.equal(formatGbps(10.25), '10.25 Gbit/s');
  assert.equal(formatPct(0.125), '12.5%');
  assert.equal(formatRatio(-0.5678), '-0.568');
  assert.equal(formatDuration(3725), '1h 2m');
  assert.equal(formatWindow(500), '0.5s');
  assert.equal(formatWindow(30_001), '30s');
  assert.equal(formatAge(1250, 5000), '3s ago');
  const at = new Date(2026, 5, 21, 9, 8, 7, 9).getTime();
  assert.equal(formatClock(at, true), '09:08:07.009');
  assert.equal(formatDateTimeLocal(at), '2026-06-21T09:08:07');
  for (const f of [
    formatBytes,
    formatMs,
    formatTokens,
    formatRate,
    formatGbps,
    formatPct,
    formatRatio,
    formatInt,
    formatDuration,
    formatWindow,
    formatAge,
    formatClock,
    formatDateTimeLocal,
  ]) {
    for (const value of [null, undefined, NaN, Infinity]) assert.equal(f(value), '—');
  }
});
test('throughput labels distinguish actual sample coverage and the upstream rate window', () => {
  const snapshot = serveSnapshot(1);
  const caption = (coveredMs: number) => {
    const summary = summarizeBucket({ ...emptyBucket(), coveredMs }, {});
    return heroMetrics({
      activeScope: 'serve',
      snapshot,
      serve: snapshot,
      summary,
    } as DashboardStore)[0].caption;
  };
  assert.match(caption(0), /^10s average/);
  assert.match(caption(5000), /^5s average/);
  assert.match(caption(15_000), /^15s average/);
});
test('topology omits unit axes and the derived KV axis', () => {
  const t = serveInfo().topology;
  assert.equal(formatTopology(null), '—');
  assert.equal(formatTopology(t), '1 GPU');
  assert.equal(formatTopology({ ...t, world_size: 2, tp: 2, dcp: 2, kv_cp: 2 }), 'TP2·DCP2');
  assert.equal(formatTopology({ ...t, world_size: 8, dp: 8, ep: 8, vocab_tp: 8 }), 'DP8·EP8·VTP8');
});
test('theme preference, configured default, and built-in fallback resolve in order', () => {
  const custom = { ...defaultThemes[1], id: 'custom', name: 'Custom' };
  const themes = [...defaultThemes, custom];
  assert.equal(resolveTheme().id, 'paper');
  assert.equal(resolveTheme('ember').scheme, 'dark');
  assert.equal(resolveTheme('custom', themes, 'ember'), custom);
  assert.equal(resolveTheme(undefined, themes, 'custom'), custom);
  assert.equal(resolveTheme('removed', themes, 'ember').id, 'ember');
  assert.equal(resolveTheme('invalid', themes, 'removed').id, 'paper');
  assert.equal(resolveTheme('invalid', []).id, 'paper');
});
test('Serve and Router navigation retains only tabs supported in the destination', () => {
  assert.deepEqual(tabs.serve, ['overview', 'execution', 'memory', 'requests', 'events']);
  assert.deepEqual(tabs.router, ['overview', 'topology', 'requests', 'events']);
  assert.equal(coerceTab('router', 'memory'), 'overview');
  assert.equal(coerceTab('serve', 'topology'), 'overview');
  assert.equal(coerceTab('router', 'requests'), 'requests');
  assert.equal(coerceTab('serve', 'events'), 'events');
  assert.equal(coerceTab('unknown', 'invalid'), 'overview');
});
test('a disconnected interval separates every mean and envelope with an aligned null', () => {
  const points: ChartPoint[] = [];
  for (const i of [1, 2, 5]) pushWorkerRingPoint(points, serveSnapshot(i - 1), serveSnapshot(i));
  Object.assign(points[0], { decodeMin: 2, decodeMax: 19 });
  points[1].active = null;
  const [x, active, decode, high, low] = buildUPlotData(points, ['active', 'decode']);
  assert.equal(x.length, 4);
  assert.ok(x[2] > 2000 && x[2] < 4000);
  assert.deepEqual(active, [4, null, null, 4]);
  assert.deepEqual(decode, [10, 10, null, 10]);
  assert.deepEqual(high, [19, 10, null, 10]);
  assert.deepEqual(low, [2, 10, null, 10]);
  assert.deepEqual(buildUPlotData([], ['active']), [[], []]);
  assert.deepEqual(buildUPlotData(points, ['active'], 2000)[0], [1000, 2000, 5000]);
});
test('worker rates use monotonic time, all decode-bearing steps, and latest gauges', () => {
  const before = serveSnapshot(4, 8000),
    s = serveSnapshot(5, 9600);
  s.monotonic_ns = before.monotonic_ns + 500_000_000;
  s.context.device.pressure_ratio = 0.61;
  s.context.device.occupancy_ratio = 0.91;
  s.context.host.pressure_ratio = 0.24;
  s.step_timing.enabled = false;
  const ring: ChartPoint[] = [];
  pushWorkerRingPoint(ring, null, before);
  assert.equal(ring.length, 0);
  pushWorkerRingPoint(ring, before, s);
  const [p] = ring;
  assert.equal(p.at, 9600);
  assert.equal(p.coveredMs, 500);
  assert.equal(p.decode, 20);
  assert.equal(p.prefill, 80);
  assert.equal(p.stepMs, 3);
  assert.equal(p.devicePressure, 0.61);
  assert.equal(p.deviceOccupancy, 0.91);
  assert.equal(p.hostPressure, 0.24);
  assert.equal(p.gpuActiveMs, null);
  assert.equal(p.pdBandwidthGbps, 4);
  const idle = serveSnapshot(5, 10600);
  pushWorkerRingPoint(ring, s, idle);
  assert.equal(ring[1].decode, 0);
  assert.equal(ring[1].stepMs, null);
  assert.equal(ring[1].pdBandwidthGbps, null);
  assert.equal(ring[1].gpuActiveMs, 1);
});
test('worker chart memory stays bounded and counter resets do not draw negative spikes', () => {
  const ring: ChartPoint[] = [];
  for (let i = 1; i <= 155; i++) pushWorkerRingPoint(ring, serveSnapshot(i - 1), serveSnapshot(i));
  assert.equal(ring.length, 120);
  assert.equal(ring[0].at, 36000);
  assert.equal(ring[119].at, 155000);
  pushWorkerRingPoint(ring, serveSnapshot(155), serveSnapshot(155));
  assert.equal(ring.length, 120);
  pushWorkerRingPoint(ring, serveSnapshot(155), serveSnapshot(156), 3);
  assert.deepEqual(
    ring.map((p) => p.at),
    [154000, 155000, 156000],
  );
  pushWorkerRingPoint(ring, serveSnapshot(156), serveSnapshot(1, 157000));
  assert.equal(ring.length, 0);
});
test('live filters preserve ledger membership and correlate request and trace identifiers', () => {
  const active = [request(1, 1, 'decoding')],
    recent = [request(2, 2, 'failed')];
  const filters = {
    state: 'active',
    q: '',
    api: '',
    model: '',
    ingress: '',
    route_mode: '',
    worker: '',
  };
  assert.deepEqual(filterRequests(active, recent, filters), active);
  assert.deepEqual(
    filterRequests(active, recent, { ...filters, state: 'failed', worker: 'b', q: 'SPAN-2' }),
    recent,
  );
  assert.deepEqual(
    filterRequests(active, recent, { ...filters, state: 'recent', worker: 'c' }),
    [],
  );
  const events = [event(1, 1), event(2, 2)];
  assert.deepEqual(
    filterEvents(events, { level: 'info', component: 'engine', request_id: '2', q: 'SPAN' }),
    events.slice(1),
  );
});
test('worker distributions count completed requests and preserve the overflow bin', () => {
  const a = request(1, 1000),
    b = request(2, 2000);
  a.timings_ms.e2e = 120_000;
  b.timings_ms.pd_transfer = 15;
  b.timings_ms.queue = 0;
  const result = workerLatencies([a, b, request(3, 3000, 'failed')]);
  assert.equal(result.e2e.count, 2);
  assert.equal(result.e2e.p50, 100);
  assert.equal(result.e2e.p99, 120_000);
  assert.equal(result.e2e.bins.at(-1), 1);
  assert.equal(result.pdTransfer.count, 1);
  assert.equal(result.queue.count, 2);
  assert.equal(workerLatencies([]).ttft.p50, null);
});
test('peak panel plots cluster peak pressure with its own envelope and gaps', () => {
  const points: ChartPoint[] = [];
  for (const i of [1, 3]) pushWorkerRingPoint(points, serveSnapshot(i - 1), serveSnapshot(i));
  for (const p of points)
    Object.assign(p, { peakPressure: 0.8, peakPressureMax: 0.99, peakPressureMin: 0.7 });
  const [, mean, high, low] = buildUPlotData(points, panels.peak.keys);
  assert.deepEqual(mean, [0.8, null, 0.8]);
  assert.deepEqual(high, [0.99, null, 0.99]);
  assert.deepEqual(low, [0.7, null, 0.7]);
});
test('an open request follows live phases across filters and rotation, preserving historical rows', async (t) => {
  t.mock.method(api, 'events', async () => ({ items: [], next: null }));
  const queued = request(1, 1000, 'queued');
  const active = shallowRef([queued]),
    recent = shallowRef([request(2, 2000)]),
    inHistory = ref(false);
  const ledger = useLedger({
    targetId: ref('local'),
    workerId: ref(null),
    tab: ref('requests'),
    session: ref('s'),
    history: ref(null),
    inHistory,
    active,
    recent,
    events: shallowRef([]),
  });
  ledger.requestFilters.state = 'active';
  await ledger.openRequest(queued);
  assert.equal(ledger.selectedRequest.value?.phase, 'queued');
  active.value = [request(1, 1000, 'decoding')];
  assert.equal(ledger.selectedRequest.value?.phase, 'decoding');
  active.value = [];
  recent.value = [request(2, 2000), request(1, 1000)];
  assert.equal(ledger.selectedRequest.value?.phase, 'completed');
  recent.value = [];
  assert.equal(ledger.selectedRequest.value, queued);
  ledger.closeRequest();
  assert.equal(ledger.selectedRequest.value, null);
  inHistory.value = true;
  recent.value = [request(1, 1000)];
  await ledger.openRequest(queued);
  assert.equal(ledger.selectedRequest.value, queued);
});
