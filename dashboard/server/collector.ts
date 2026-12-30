import timers from 'node:timers/promises';
import { createParser } from 'eventsource-parser';
import type {
  Bucket,
  HistogramBounds,
  Info,
  ObsEvent,
  RequestRecord,
  Snapshot,
  TargetDescriptor,
  TargetLiveState,
} from '../shared/types.js';
import type { DashboardConfig, TargetConfig } from './config.js';
import type { History } from './history.js';
import {
  extractRouterFrame,
  extractServeFrame,
  getEventsRecent,
  getInfo,
  getMetricsHistograms,
  getRequests,
  getSnapshot,
  openEvents,
  type SampleFrame,
} from './ninfer_client.js';
import {
  computeInterval,
  emptyBucket,
  mergeBucket,
  summarizeBucket,
  summarizeHistograms,
} from './statistics.js';

function identity(info: Info): string {
  if (
    !Number.isSafeInteger(info.started_unix_ms) ||
    (info.service !== 'serve' && info.service !== 'router')
  )
    throw new Error('Invalid service identity');
  return info.service === 'serve'
    ? `serve:${info.started_unix_ms}:${info.instance_id}`
    : `router:${info.started_unix_ms}`;
}

function bootTime(s: Snapshot): number {
  return s.monotonic_ns / 1e6 - s.uptime_seconds * 1000;
}

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));
const timeout = (stop: AbortSignal) => AbortSignal.any([stop, AbortSignal.timeout(6000)]);

async function periodically(
  signal: AbortSignal,
  interval: number,
  poll: () => Promise<void>,
  failed: (error: unknown) => void,
) {
  let backoff = 0;
  while (!signal.aborted) {
    const start = performance.now();
    try {
      await poll();
      backoff = 0;
    } catch (error) {
      if (signal.aborted) break;
      failed(error);
      backoff = Math.min(30_000, backoff ? backoff * 2 : 1000);
    }
    const wait = Math.max(1, backoff, interval - (performance.now() - start));
    await timers.setTimeout(wait, undefined, { signal }).catch(() => {});
  }
}

const terminal = new Set(['completed', 'cancelled', 'failed', 'rejected']);
function shouldKeep(r: RequestRecord, config: TargetConfig) {
  if (!terminal.has(r.phase) || config.requestHistoryMode === 'off') return false;
  return (
    config.requestHistoryMode === 'all' ||
    r.phase !== 'completed' ||
    r.http_status >= 400 ||
    r.timings_ms.ttft >= config.slowRequestMs ||
    r.timings_ms.e2e >= config.slowRequestMs
  );
}

export class TargetCollector {
  private readonly shutdown = new AbortController();
  private sampling?: Promise<void>;
  private session?: AbortController;
  private readers: Promise<void>[] = [];
  private previous: SampleFrame | null = null;
  private refreshInfo = false;
  private buckets: Bucket[] = [];
  private bounds: HistogramBounds = {};
  private readonly persisted = new Set<number>();
  private readonly storageErrors = new Map<string, string>();
  private info: Info | null = null;
  private snapshot: Snapshot | null = null;
  private sessionId: string | null = null;
  private connected = false;
  private eventsConnected = false;
  private error: string | null = null;
  private requestsError: string | null = null;
  private eventsError: string | null = null;
  private active: RequestRecord[] = [];
  private recent: RequestRecord[] = [];
  private events: ObsEvent[] = [];
  private seq = 0;

  constructor(
    readonly config: TargetConfig,
    private readonly history: History,
  ) {}

  start() {
    this.sampling ??= periodically(
      this.shutdown.signal,
      this.config.samplingIntervalMs,
      () => this.sample(),
      (error) => {
        this.connected = false;
        this.error = message(error);
        this.previous = null;
        this.buckets = [];
      },
    );
  }

  async stop() {
    this.shutdown.abort();
    this.session?.abort();
    await this.sampling;
    await Promise.allSettled(this.readers);
    this.connected = false;
  }

  private persist(source: string, write: () => void) {
    try {
      write();
      this.storageErrors.delete(source);
      return true;
    } catch (error) {
      this.storageErrors.set(source, message(error));
      return false;
    }
  }

  private async selectSession(id: string) {
    this.session?.abort();
    await Promise.allSettled(this.readers);
    this.shutdown.signal.throwIfAborted();
    this.sessionId = id;
    this.previous = null;
    this.bounds = {};
    this.buckets = [];
    this.active = [];
    this.recent = [];
    this.events = [];
    this.persisted.clear();
    this.seq = 0;
    this.requestsError = this.eventsError = null;
    this.storageErrors.clear();
    this.persist('events', () => {
      this.seq = this.history.latestSequence(this.config.id, id);
      if (this.seq) {
        this.events = this.history.eventPage(this.config.id, id, {
          from: 0,
          to: Number.MAX_SAFE_INTEGER,
          limit: 100,
        }).items;
      }
    });
    this.session = new AbortController();
  }

  private async sample() {
    const { url, id, samplingIntervalMs } = this.config;
    const signal = timeout(this.shutdown.signal);
    const [s, metrics] = await Promise.all([
      getSnapshot(url, signal),
      getMetricsHistograms(url, signal),
    ]);
    // Snapshots have no explicit start identifier. Compare the monotonic
    // origin, immune to clock corrections, and resolve it through /obs/info.
    const changed =
      this.refreshInfo ||
      !this.previous ||
      !this.snapshot ||
      s.service !== this.snapshot.service ||
      s.version !== this.snapshot.version ||
      s.latest_event_seq < this.snapshot.latest_event_seq ||
      Math.abs(bootTime(s) - bootTime(this.snapshot)) > 1 ||
      (s.service === 'serve' &&
        this.info?.service === 'serve' &&
        s.instance.id !== this.info.instance_id);
    const info = changed || !this.info ? await getInfo(url, signal) : this.info;
    if (
      s.service !== info.service ||
      (s.service === 'serve' && info.service === 'serve' && s.instance.id !== info.instance_id)
    )
      throw new Error('Service changed during sample');
    const sessionId = identity(info);
    signal.throwIfAborted();
    const frame =
      s.service === 'serve'
        ? extractServeFrame(s, sessionId, metrics)
        : extractRouterFrame(s, sessionId, metrics);
    const startReaders = sessionId !== this.sessionId;
    if (startReaders) await this.selectSession(sessionId);
    this.refreshInfo = false;
    let bucket = this.previous && computeInterval(this.previous, frame);
    if (!bucket || bucket.coveredMs > Math.max(5000, samplingIntervalMs * 3)) {
      this.buckets = [];
      bucket = null;
    } else {
      this.buckets.push(bucket);
      const cutoff = frame.at - Math.max(10_000, samplingIntervalMs * 2);
      this.buckets = this.buckets.filter((b) => b.end > cutoff);
    }
    Object.assign(this.bounds, frame.bounds);
    this.info = info;
    this.snapshot = s;
    this.previous = frame;
    this.error = null;
    this.connected = true;
    this.persist('metrics', () =>
      this.history.saveTick({
        targetId: id,
        sessionId,
        at: frame.at,
        info,
        bounds: this.bounds,
        bucket,
      }),
    );
    if (startReaders) {
      const stop = this.session!.signal;
      this.readers = [
        periodically(
          stop,
          this.config.requestPollIntervalMs,
          () => this.requests(sessionId, stop),
          (error) => {
            this.requestsError = message(error);
          },
        ),
        this.stream(sessionId, stop),
      ];
    }
  }

  private async requests(sessionId: string, stop: AbortSignal) {
    const { url, id } = this.config;
    const signal = timeout(stop);
    const ledger = await getRequests(url, signal, { state: 'all', limit: 512 });
    // The ledger carries no instance id. Confirm its owner independently
    // of the metrics loop, which can be on a different polling schedule.
    const info = await getInfo(url, signal);
    signal.throwIfAborted();
    if (identity(info) !== sessionId || ledger.service !== info.service) {
      this.refreshInfo = true;
      throw new Error('Service changed during request poll');
    }
    this.info = info;
    this.active = ledger.active;
    this.recent = ledger.recent;
    this.requestsError = null;
    const fresh = ledger.recent.filter(
      (row) => !this.persisted.has(row.request_id) && shouldKeep(row, this.config),
    );
    if (!fresh.length) return;
    if (!this.persist('requests', () => this.history.saveRequests(id, sessionId, fresh))) return;
    // The ledger is newest first. Evict oldest first, and only remember
    // rows after their transaction has committed.
    for (const row of fresh.reverse()) this.persisted.add(row.request_id);
    while (this.persisted.size > 1024) this.persisted.delete(this.persisted.values().next().value!);
  }

  private record(sessionId: string, rows: ObsEvent[]) {
    const next: ObsEvent[] = [];
    let last = this.seq;
    for (const row of rows) {
      if (!Number.isSafeInteger(row.seq) || row.seq <= last) continue;
      next.push(row);
      last = row.seq;
    }
    if (!next.length) return;
    if (!this.persist('events', () => this.history.saveEvents(this.config.id, sessionId, next)))
      throw new Error('Event storage unavailable');
    this.seq = last;
    this.events = next.reverse().concat(this.events).slice(0, 100);
  }

  private async stream(sessionId: string, stop: AbortSignal) {
    let retry = 500;
    while (!stop.aborted) {
      const attempt = new AbortController();
      const signal = AbortSignal.any([stop, attempt.signal]);
      const opening = setTimeout(() => attempt.abort(), 6000);
      try {
        const { url } = this.config;
        const response = await openEvents(url, signal, this.seq);
        clearTimeout(opening);
        if (
          !response.body ||
          !response.headers.get('content-type')?.startsWith('text/event-stream')
        )
          throw new Error('Expected an event stream');
        // Subscribe first. Frames arriving while the larger journal replay
        // is fetched stay queued in the stream and are deduplicated by seq.
        const recent = await getEventsRecent(url, timeout(signal), 512, this.seq);
        const info = await getInfo(url, timeout(signal));
        signal.throwIfAborted();
        if (identity(info) !== sessionId || recent.service !== info.service) {
          this.refreshInfo = true;
          throw new Error('Service changed during event replay');
        }
        this.record(sessionId, recent.events);
        this.eventsConnected = true;
        this.eventsError = null;
        const pending: ObsEvent[] = [];
        const parser = createParser({
          onEvent: (frame) => {
            if (frame.event !== 'snapshot') pending.push(JSON.parse(frame.data) as ObsEvent);
          },
        });
        const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
        // Both services send keepalives. Recover half-open connections too.
        const idle = setTimeout(() => attempt.abort(), 45_000);
        try {
          while (!signal.aborted) {
            const { done, value } = await reader.read();
            if (done) break;
            idle.refresh();
            parser.feed(value);
            this.record(sessionId, pending);
            pending.length = 0;
            retry = 500;
          }
        } finally {
          clearTimeout(idle);
          await reader.cancel().catch(() => {});
        }
        this.eventsError = 'Event stream ended';
      } catch (error) {
        if (!stop.aborted) this.eventsError = message(error);
      } finally {
        clearTimeout(opening);
        attempt.abort();
        this.eventsConnected = false;
      }
      if (!stop.aborted)
        await timers.setTimeout(retry, undefined, { signal: stop }).catch(() => {});
      retry = Math.min(15_000, retry * 2);
    }
  }

  descriptor(): TargetDescriptor {
    const {
      id,
      name,
      samplingIntervalMs,
      requestPollIntervalMs,
      requestHistoryMode,
      slowRequestMs,
    } = this.config;
    return {
      id,
      name,
      samplingIntervalMs,
      requestPollIntervalMs,
      requestHistoryMode,
      slowRequestMs,
      connected: this.connected,
      eventsConnected: this.eventsConnected,
      service: this.info?.service ?? null,
      sessionId: this.sessionId,
      lastSampleAt: this.snapshot?.timestamp_unix_ms ?? null,
      error: this.error,
      storageError: [...this.storageErrors.values()].join(', ') || null,
    };
  }

  activeRequests(session: string): RequestRecord[] {
    return session === this.sessionId ? this.active : [];
  }

  live(): TargetLiveState {
    const at = this.snapshot?.timestamp_unix_ms ?? 0;
    const cutoff = at - Math.max(5000, this.config.samplingIntervalMs);
    const summary = emptyBucket(at),
      histogram = emptyBucket(at);
    for (const bucket of this.buckets) {
      if (bucket.end > cutoff) mergeBucket(summary, bucket);
      mergeBucket(histogram, bucket);
    }
    return {
      ...this.descriptor(),
      info: this.info,
      snapshot: this.snapshot,
      activeRequests: this.active,
      recentRequests: this.recent,
      events: this.events,
      summary5s: summarizeBucket(summary, this.bounds),
      window10s: this.snapshot?.window_10s ?? null,
      histograms: summarizeHistograms(histogram, this.bounds),
      histogramCoveredMs: histogram.coveredMs,
      eventsError: this.eventsError,
      requestsError: this.requestsError,
    };
  }
}

export class CollectorManager {
  private readonly targets = new Map<string, TargetCollector>();
  private readonly shutdown = new AbortController();
  private pruning?: Promise<void>;

  constructor(
    readonly config: DashboardConfig,
    readonly history: History,
  ) {
    for (const target of config.targets)
      this.targets.set(target.id, new TargetCollector(target, history));
  }

  get(id: string) {
    return this.targets.get(id);
  }
  list() {
    return Array.from(this.targets.values(), (target) => target.descriptor());
  }

  start() {
    for (const target of this.targets.values()) target.start();
    this.pruning ??= periodically(
      this.shutdown.signal,
      600_000,
      async () => {
        while (!this.shutdown.signal.aborted && this.history.prune()) await timers.setImmediate();
      },
      (error) => console.error('History retention failed', message(error)),
    );
  }

  async stop() {
    this.shutdown.abort();
    await Promise.all([
      this.pruning,
      ...Array.from(this.targets.values(), (target) => target.stop()),
    ]);
  }
}
