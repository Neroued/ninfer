import assert from 'node:assert/strict';
import test from 'node:test';
import { latencyFamilies } from '../shared/types.js';
import { extractServeFrame } from '../server/ninfer_client.js';
import { parseHistograms } from '../server/prometheus.js';
import { computeInterval, summarizeBucket } from '../server/statistics.js';
import { metrics, serveSnapshot } from './fixtures.js';

for (const service of ['serve', 'router'] as const) {
  test(`${service} exposition preserves all five histogram families and overflow counts`, () => {
    const parsed = parseHistograms(metrics(service, 7));
    assert.deepEqual(Object.keys(parsed), latencyFamilies);
    assert.deepEqual(
      latencyFamilies.map((key) => parsed[key]?.bounds.length),
      [13, 12, 14, 11, 12],
    );
    for (const key of latencyFamilies) {
      const h = parsed[key]!;
      assert.equal(h.count, 7);
      assert.equal(h.sum, 0.07);
      assert.equal(h.cumulativeCounts.at(-1), 7);
      assert.equal(h.bins.at(-1), 0);
      assert.equal(h.bins[h.bounds.findIndex((edge) => edge >= 0.01)], 7);
    }
  });
}

function scrape(a: number, b: number, total: number, sum: number) {
  return parseHistograms(String.raw`# TYPE ninfer_request_ttft_seconds histogram
ninfer_request_ttft_seconds_bucket{label="a,le=\"no\"}\n\\",le="1e-2"} ${a}
ninfer_request_ttft_seconds_bucket{le="2.0E-2"} ${b}
ninfer_request_ttft_seconds_bucket{le="+Inf"} ${total}
ninfer_request_ttft_seconds_sum ${sum.toExponential()}
ninfer_request_ttft_seconds_count ${total}
ninfer_requests_total{outcome="completed"} 3
`);
}

test('escaped labels, scientific values, missing families and interval quantiles', () => {
  const first = scrape(10, 20, 22, 0.4);
  assert.deepEqual(first, {
    ttft: {
      bounds: [0.01, 0.02],
      cumulativeCounts: [10, 20, 22],
      bins: [10, 10, 2],
      count: 22,
      sum: 0.4,
    },
  });
  const before = extractServeFrame(serveSnapshot(1), 's', first);
  const after = extractServeFrame(serveSnapshot(2), 's', scrape(60, 120, 122, 1.4));
  const result = summarizeBucket(computeInterval(before, after)!, after.bounds);
  assert.deepEqual(result.ttft, {
    bounds: [10, 20],
    bins: [50, 50, 0],
    count: 100,
    mean: 10,
    p50: 10,
    p90: 18,
    p95: 19,
    p99: 19.8,
  });
  assert.equal(result.queue.count, 0);
  assert.equal(result.queue.p95, null);
  assert.equal(result.queue.mean, null);
  assert.deepEqual(parseHistograms('# empty\n'), {});
});

test('overflow stays unbounded and decreasing disjoint counts invalidate an interval', () => {
  const a = extractServeFrame(serveSnapshot(1), 's', scrape(1, 4, 4, 0.05));
  const b = extractServeFrame(serveSnapshot(2), 's', scrape(1, 4, 6, 0.25));
  const summary = summarizeBucket(computeInterval(a, b)!, a.bounds);
  assert.deepEqual(summary.ttft.bins, [0, 0, 2]);
  assert.equal(summary.ttft.p50, null);
  assert.equal(summary.ttft.mean, 100);
  const c = extractServeFrame(serveSnapshot(3), 's', scrape(3, 5, 9, 0.4));
  assert.equal(computeInterval(b, c), null);
  assert.equal(
    computeInterval(a, extractServeFrame(serveSnapshot(2), 's', scrape(1, 4, 4, 0.04))),
    null,
  );
  assert.throws(() => scrape(2, 1, 2, 1));
  assert.throws(() => parseHistograms('ninfer_request_ttft_seconds_count 2'));
});
