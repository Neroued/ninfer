import type { Distribution, Distributions, RequestRecord } from '../shared/types.js';

// Workers expose the recent ledger, without target-level Prometheus histograms.
// Compute nearest-rank quantiles directly over the visible completion sample.
export function workerLatencies(recent: RequestRecord[]): Distributions {
  const completed = recent.filter((r) => r.phase === 'completed');
  function distribution(key: keyof RequestRecord['timings_ms']): Distribution {
    const values = completed
      .map((r) => r.timings_ms[key])
      .filter((ms) => ms > 0 || (key === 'queue' && ms === 0))
      .sort((a, b) => a - b);
    const count = values.length;
    const quantile = (q: number) => (count ? values[Math.ceil(q * count) - 1] : null);
    const bounds = [
      0.5, 1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10_000, 30_000, 60_000,
    ];
    const bins = new Array<number>(bounds.length + 1).fill(0);
    let i = 0;
    for (const ms of values) {
      while (i < bounds.length && ms > bounds[i]) i++;
      bins[i]++;
    }
    return {
      count,
      bounds,
      bins,
      mean: count ? values.reduce((sum, n) => sum + n, 0) / count : null,
      p50: quantile(0.5),
      p90: quantile(0.9),
      p95: quantile(0.95),
      p99: quantile(0.99),
    };
  }
  return {
    ttft: distribution('ttft'),
    tpot: distribution('tpot'),
    e2e: distribution('e2e'),
    queue: distribution('queue'),
    pdTransfer: distribution('pd_transfer'),
  };
}
