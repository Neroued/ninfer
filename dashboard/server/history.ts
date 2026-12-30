import Database from 'better-sqlite3';
import { mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { setImmediate } from 'node:timers/promises';
import { deflateRawSync, inflateRawSync } from 'node:zlib';
import type {
  Bucket,
  ChartPoint,
  HistogramBounds,
  HistoryResult,
  Info,
  ObsEvent,
  Page,
  RequestRecord,
  SessionListEntry,
} from '../shared/types.js';
import { appendBucket, chartInterval, emptyBucket, mergeBucket } from '../shared/timeline.js';
import { summarizeBucket, toChartPoint } from './statistics.js';
import { parseInventory } from './obs_json.js';

const SECOND = 1000,
  MINUTE = 60_000,
  HOUR = 3_600_000;
const chunk = 2000;
const schema = `
CREATE TABLE IF NOT EXISTS sessions (
  target_id TEXT NOT NULL, session_id TEXT NOT NULL, service TEXT NOT NULL, version TEXT NOT NULL,
  model_label TEXT NOT NULL, first_seen INTEGER NOT NULL, last_seen INTEGER NOT NULL,
  info_json TEXT NOT NULL, bounds_json TEXT NOT NULL, PRIMARY KEY (target_id,session_id)
);
CREATE INDEX IF NOT EXISTS session_time ON sessions(target_id,last_seen);
CREATE TABLE IF NOT EXISTS session_inventories (
  target_id TEXT NOT NULL, session_id TEXT NOT NULL, effective_ms INTEGER NOT NULL,
  info_json TEXT NOT NULL, PRIMARY KEY (target_id,session_id,effective_ms),
  FOREIGN KEY (target_id,session_id) REFERENCES sessions(target_id,session_id) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS metrics (
  target_id TEXT NOT NULL, session_id TEXT NOT NULL, resolution INTEGER NOT NULL,
  end_ms INTEGER NOT NULL, data BLOB NOT NULL, PRIMARY KEY (target_id,session_id,resolution,end_ms)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS metric_expiry ON metrics(resolution,end_ms);
CREATE TABLE IF NOT EXISTS requests (
  target_id TEXT NOT NULL, session_id TEXT NOT NULL, request_id INTEGER NOT NULL,
  started_ms INTEGER NOT NULL, updated_ms INTEGER NOT NULL, terminal INTEGER NOT NULL,
  phase TEXT NOT NULL, ingress TEXT NOT NULL, route_mode TEXT NOT NULL, model TEXT NOT NULL,
  api TEXT NOT NULL, data_json TEXT NOT NULL, PRIMARY KEY (target_id,session_id,request_id)
);
CREATE INDEX IF NOT EXISTS request_time ON requests(target_id,session_id,started_ms,request_id);
CREATE INDEX IF NOT EXISTS request_phase ON requests(target_id,session_id,phase,started_ms,request_id);
CREATE INDEX IF NOT EXISTS request_ingress ON requests(target_id,session_id,ingress,started_ms,request_id);
CREATE INDEX IF NOT EXISTS request_route ON requests(target_id,session_id,route_mode,started_ms,request_id);
CREATE INDEX IF NOT EXISTS request_expiry ON requests(target_id,updated_ms) WHERE terminal=1;
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY, target_id TEXT NOT NULL, session_id TEXT NOT NULL, seq INTEGER NOT NULL,
  at_ms INTEGER NOT NULL, level TEXT NOT NULL, component TEXT NOT NULL, event_name TEXT NOT NULL,
  request_id INTEGER NOT NULL, trace_id TEXT NOT NULL, data_json TEXT NOT NULL,
  UNIQUE (target_id,session_id,seq)
);
CREATE INDEX IF NOT EXISTS event_time ON events(target_id,session_id,at_ms,seq);
CREATE INDEX IF NOT EXISTS event_level ON events(target_id,session_id,level,at_ms,seq);
CREATE INDEX IF NOT EXISTS event_component ON events(target_id,session_id,component,at_ms,seq);
CREATE INDEX IF NOT EXISTS event_request ON events(target_id,session_id,request_id,at_ms,seq);
CREATE INDEX IF NOT EXISTS event_expiry ON events(target_id,at_ms);
`;

interface MetricRow {
  end_ms: number;
  data: Buffer;
}
interface SessionData {
  info_json: string;
  bounds_json: string;
}
interface PageRow {
  time: number;
  key: number;
  data_json: string;
}
interface PageOptions {
  from: number;
  to: number;
  limit: number;
  cursor?: string;
  q?: string;
}
export interface RequestOptions extends PageOptions {
  state?: string;
  ingress?: string;
  route_mode?: string;
  model?: string;
  api?: string;
  worker?: string;
}
export interface EventOptions extends PageOptions {
  level?: string;
  component?: string;
  request_id?: number;
}
export interface Tick {
  targetId: string;
  sessionId: string;
  at: number;
  info: Info;
  bounds: HistogramBounds;
  bucket: Bucket | null;
}

export class InvalidCursor extends Error {}
function decodeCursor(cursor: string): [number, number] {
  if (/^[A-Za-z0-9_-]{1,64}$/.test(cursor)) {
    const pair = Buffer.from(cursor, 'base64url').toString();
    if (/^\d+,\d+$/.test(pair)) {
      const [time, key] = pair.split(',').map(Number);
      if (Number.isSafeInteger(time) && Number.isSafeInteger(key)) return [time, key];
    }
  }
  throw new InvalidCursor('Invalid pagination cursor');
}

function page<T>(rows: PageRow[], limit: number): Page<T> {
  const last = rows[limit - 1];
  const next =
    rows.length > limit ? Buffer.from(`${last.time},${last.key}`).toString('base64url') : null;
  return { items: rows.slice(0, limit).map((row) => JSON.parse(row.data_json) as T), next };
}

const pack = (bucket: Bucket) => deflateRawSync(JSON.stringify(bucket), { level: 1 });
const unpack = (row: MetricRow): Bucket => JSON.parse(inflateRawSync(row.data).toString('utf8'));

export class History {
  private readonly db: Database.Database;
  readonly saveTick: (tick: Tick) => void;
  readonly saveRequests: (targetId: string, sessionId: string, rows: RequestRecord[]) => number;
  readonly saveEvents: (targetId: string, sessionId: string, rows: ObsEvent[]) => void;

  constructor(
    path: string,
    readonly fineHistoryHours = 24,
    readonly historyDays = 30,
  ) {
    if (path !== ':memory:') mkdirSync(dirname(path), { recursive: true });
    const db = (this.db = new Database(path));
    db.pragma('journal_mode = WAL');
    db.pragma('foreign_keys = ON');
    db.exec(schema);
    db.exec(`UPDATE requests SET terminal=1, phase='interrupted',
      data_json=json_set(data_json,'$.phase','interrupted') WHERE terminal=0`);

    const session = db.prepare(`INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?,?)
      ON CONFLICT(target_id,session_id) DO UPDATE SET last_seen=excluded.last_seen,
      info_json=excluded.info_json, bounds_json=json_patch(sessions.bounds_json,excluded.bounds_json),
      model_label=excluded.model_label, version=excluded.version`);
    // /obs/info stamps every read. Compare the inventory without its observation
    // clocks, retaining the original wire values in the first sample of each version.
    const inventory = db.prepare(`INSERT OR REPLACE INTO session_inventories
      SELECT @targetId,@sessionId,@at,@infoJson
      WHERE json_remove(@infoJson,'$.monotonic_ns','$.timestamp_unix_ms') IS NOT (
        SELECT json_remove(info_json,'$.monotonic_ns','$.timestamp_unix_ms')
        FROM session_inventories WHERE target_id=@targetId AND session_id=@sessionId
        ORDER BY effective_ms DESC LIMIT 1)`);
    const fine = db.prepare('INSERT OR IGNORE INTO metrics VALUES (?,?,?,?,?)');
    const rollup = db.prepare('INSERT OR REPLACE INTO metrics VALUES (?,?,?,?,?)');
    const prior = db.prepare<unknown[], MetricRow>(`SELECT end_ms,data FROM metrics
      WHERE target_id=? AND session_id=? AND resolution=? AND end_ms=?`);
    this.saveTick = db.transaction(({ targetId, sessionId, at, info, bounds, bucket }: Tick) => {
      const model =
        info.service === 'serve'
          ? info.model.model_id
          : info.configured_model_id || info.models.map((m) => m.id).join(', ');
      const infoJson = JSON.stringify(info);
      session.run(
        targetId,
        sessionId,
        info.service,
        info.version,
        model,
        at,
        at,
        infoJson,
        JSON.stringify(bounds),
      );
      inventory.run({ targetId, sessionId, at, infoJson });
      if (!bucket) return;
      // Fine keys retain the exact end even for subsecond sampling. Only a
      // newly inserted observation contributes to the two parent buckets.
      if (!fine.run(targetId, sessionId, SECOND, bucket.end, pack(bucket)).changes) return;
      for (const resolution of [MINUTE, HOUR]) {
        const end = Math.ceil(bucket.end / resolution) * resolution;
        const key = [targetId, sessionId, resolution, end];
        const row = prior.get(...key);
        const aggregate = row ? unpack(row) : emptyBucket();
        mergeBucket(aggregate, bucket);
        rollup.run(...key, pack(aggregate));
      }
    });

    const request = db.prepare(`INSERT INTO requests VALUES (?,?,?,?,?,1,?,?,?,?,?,?)
      ON CONFLICT(target_id,session_id,request_id) DO UPDATE SET
        updated_ms=excluded.updated_ms, terminal=1, phase=excluded.phase, ingress=excluded.ingress,
        route_mode=excluded.route_mode, model=excluded.model, api=excluded.api, data_json=excluded.data_json
      WHERE requests.phase='interrupted'`);
    this.saveRequests = db.transaction(
      (targetId: string, sessionId: string, rows: RequestRecord[]) => {
        let inserted = 0;
        for (const r of rows) {
          inserted += request.run(
            targetId,
            sessionId,
            r.request_id,
            r.started_unix_ms,
            r.started_unix_ms + Math.ceil(r.elapsed_ms),
            r.phase,
            r.ingress,
            r.route_mode,
            r.model,
            r.api,
            JSON.stringify(r),
          ).changes;
        }
        return inserted;
      },
    );
    const event = db.prepare(`INSERT INTO events
      (target_id,session_id,seq,at_ms,level,component,event_name,request_id,trace_id,data_json)
      VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(target_id,session_id,seq) DO NOTHING`);
    this.saveEvents = db.transaction((targetId: string, sessionId: string, rows: ObsEvent[]) => {
      for (const e of rows)
        event.run(
          targetId,
          sessionId,
          e.seq,
          e.timestamp_unix_ms,
          e.level,
          e.component,
          e.event,
          e.request_id,
          e.trace_id,
          JSON.stringify(e),
        );
    });
  }

  healthy(): boolean {
    return this.db.open && this.db.prepare('SELECT 1').pluck().get() === 1;
  }

  sessions(target: string): SessionListEntry[] {
    return this.db
      .prepare<[string], SessionListEntry>(
        `SELECT target_id AS targetId,session_id AS sessionId,
      service,version,model_label AS modelLabel,first_seen AS firstSeen,last_seen AS lastSeen
      FROM sessions WHERE target_id=? ORDER BY last_seen DESC,session_id DESC`,
      )
      .all(target);
  }

  latestSequence(target: string, session: string): number {
    return this.db
      .prepare('SELECT COALESCE(MAX(seq),0) FROM events WHERE target_id=? AND session_id=?')
      .pluck()
      .get(target, session) as number;
  }

  async query(
    targetId: string,
    sessionId: string,
    from: number,
    to: number,
    maxPoints: number,
    signal?: AbortSignal,
    includeBuckets = false,
  ): Promise<HistoryResult | null> {
    const session = this.db
      .prepare<[number, string, string], SessionData>(
        `SELECT COALESCE(
          (SELECT info_json FROM session_inventories
           WHERE target_id=s.target_id AND session_id=s.session_id AND effective_ms<=?
           ORDER BY effective_ms DESC LIMIT 1),
          (SELECT info_json FROM session_inventories
           WHERE target_id=s.target_id AND session_id=s.session_id ORDER BY effective_ms LIMIT 1),
          s.info_json) AS info_json,s.bounds_json
        FROM sessions s WHERE target_id=? AND session_id=?`,
      )
      .get(to, targetId, sessionId);
    if (!session) return null;
    // Old partial minutes cannot be split after fine retention expires.
    // Return the effective range, rounded outward only on those edges.
    const fineStart = Math.ceil((Date.now() - this.fineHistoryHours * HOUR) / MINUTE) * MINUTE;
    if (from < fineStart) from = Math.floor(from / MINUTE) * MINUTE;
    if (to < fineStart) to = Math.ceil(to / MINUTE) * MINUTE;
    const span = to - from;
    const resolutionMs =
      span >= HOUR * maxPoints || span >= 48 * HOUR
        ? HOUR
        : from < fineStart || span >= HOUR
          ? MINUTE
          : SECOND;
    const aggregationMs = chartInterval(span, resolutionMs, maxPoints);
    const summary = emptyBucket(from);
    const groups: Bucket[] = [];
    const points: ChartPoint[] = [];
    const buckets = includeBuckets ? ([] as Bucket[]) : undefined;
    function emit(group: Bucket) {
      points.push(toChartPoint(group));
      buckets?.push(group);
    }
    const select = this.db.prepare<unknown[], MetricRow>(`SELECT end_ms,data FROM metrics
      WHERE target_id=? AND session_id=? AND resolution=? AND end_ms>? AND end_ms<=?
      ORDER BY end_ms LIMIT 128`);
    async function scan(start: number, end: number, step: number) {
      if (start >= end) return;
      if (step > SECOND) {
        const finer = step === HOUR ? MINUTE : SECOND;
        const first = Math.ceil(start / step) * step,
          last = Math.floor(end / step) * step;
        if (first >= last) return scan(start, end, finer);
        await scan(start, first, finer);
        await read(first, last, step);
        await scan(last, end, finer);
      } else await read(start, end, step);
    }
    async function read(start: number, end: number, step: number) {
      let cursor = start;
      while (cursor < end) {
        signal?.throwIfAborted();
        const rows = select.all(targetId, sessionId, step, cursor, end);
        for (const row of rows) {
          const bucket = unpack(row);
          mergeBucket(summary, bucket);
          appendBucket(groups, bucket, aggregationMs, from);
          // Release high-cardinality shard and batch metrics as soon as
          // their display interval is complete on ordinary chart reads.
          if (groups.length > 1) emit(groups.shift()!);
          cursor = row.end_ms;
        }
        if (rows.length < 128) break;
        await setImmediate();
      }
    }
    await scan(from, to, resolutionMs);
    if (groups.length) emit(groups[0]);
    return {
      targetId,
      sessionId,
      from,
      to,
      resolutionMs,
      aggregationMs,
      points,
      buckets,
      info: parseInventory(session.info_json),
      summary: summarizeBucket(summary, JSON.parse(session.bounds_json)),
    };
  }

  requestPage(
    target: string,
    session: string,
    options: RequestOptions,
    active: RequestRecord[] = [],
  ): Page<RequestRecord> {
    const { from, to, limit, cursor, state, q, worker } = options;
    const clauses = ['started_ms<=?', 'updated_ms>=?'];
    const args: (string | number)[] = [to, from];
    if (cursor) {
      clauses.push('(started_ms,request_id)<(?,?)');
      args.push(...decodeCursor(cursor));
    }
    if (state && !['all', 'active', 'recent', 'terminal'].includes(state)) {
      clauses.push('phase=?');
      args.push(state);
    }
    for (const key of ['ingress', 'route_mode', 'api', 'model'] as const) {
      const value = options[key];
      if (value && value !== 'all') {
        clauses.push(key + '=?');
        args.push(value);
      }
    }
    if (worker) {
      clauses.push(
        `(? IN (json_extract(data_json,'$.prefill_instance_id'), json_extract(data_json,'$.decode_instance_id')))`,
      );
      args.push(worker);
    }
    if (q) {
      clauses.push('instr(lower(data_json),lower(?))>0');
      args.push(q);
    }
    const where = clauses.join(' AND ');
    const queries: string[] = [];
    const params: (string | number)[] = [];
    if (state !== 'active') {
      queries.push(`SELECT started_ms AS time,request_id AS key,data_json FROM requests
        WHERE target_id=? AND session_id=? AND ${where}`);
      params.push(target, session, ...args);
    }
    // The active ledger participates in the same ordered page without being
    // stored. Only API reads pay for projecting this bounded in-memory list.
    if (active.length && state !== 'recent' && state !== 'terminal') {
      queries.push(`SELECT started_ms AS time,request_id AS key,data_json FROM (
        SELECT value AS data_json, value->>'started_unix_ms' AS started_ms,
        (value->>'started_unix_ms') + (value->>'elapsed_ms') AS updated_ms,
        value->>'request_id' AS request_id, value->>'phase' AS phase,
        value->>'ingress' AS ingress, value->>'route_mode' AS route_mode,
        value->>'api' AS api, value->>'model' AS model FROM json_each(?)
      ) WHERE ${where}`);
      params.push(JSON.stringify(active), ...args);
    }
    if (!queries.length) return { items: [], next: null };
    const sql = queries.join(' UNION ALL ') + ' ORDER BY time DESC,key DESC LIMIT ?';
    return page(this.db.prepare<unknown[], PageRow>(sql).all(...params, limit + 1), limit);
  }

  eventPage(target: string, session: string, options: EventOptions): Page<ObsEvent> {
    const { from, to, cursor, q, limit } = options;
    const clauses = ['target_id=?', 'session_id=?', 'at_ms BETWEEN ? AND ?'];
    const args: (string | number)[] = [target, session, from, to];
    if (cursor) {
      clauses.push('(at_ms,seq)<(?,?)');
      args.push(...decodeCursor(cursor));
    }
    for (const key of ['level', 'component', 'request_id'] as const) {
      const value = options[key];
      if (value !== undefined && value !== 'all') {
        clauses.push(key + '=?');
        args.push(value);
      }
    }
    if (q) {
      clauses.push('instr(lower(data_json),lower(?))>0');
      args.push(q);
    }
    const sql = `SELECT at_ms AS time,seq AS key,data_json FROM events WHERE ${clauses.join(' AND ')}
      ORDER BY at_ms DESC,seq DESC LIMIT ?`;
    return page(this.db.prepare<unknown[], PageRow>(sql).all(...args, limit + 1), limit);
  }

  // Each pass bounds the write transaction. The manager yields between
  // passes so a retention change cannot monopolize the event loop.
  prune(now = Date.now()): boolean {
    const cutoff = now - this.historyDays * 24 * HOUR;
    const db = this.db;
    return db.transaction(() => {
      let remaining = chunk;
      const metrics =
        db.prepare(`DELETE FROM metrics WHERE (target_id,session_id,resolution,end_ms) IN
        (SELECT target_id,session_id,resolution,end_ms FROM metrics WHERE resolution=? AND end_ms<? LIMIT ?)`);
      for (const resolution of [SECOND, MINUTE, HOUR]) {
        const expiry =
          resolution === SECOND ? Math.max(cutoff, now - this.fineHistoryHours * HOUR) : cutoff;
        remaining -= metrics.run(resolution, expiry, remaining).changes;
        if (!remaining) return true;
      }
      const targets = db
        .prepare<[], { target_id: string }>('SELECT DISTINCT target_id FROM sessions')
        .all();
      for (const { target_id } of targets) {
        for (const [table, column, cap] of [
          ['requests', 'updated_ms', 100_000],
          ['events', 'at_ms', 500_000],
        ] as const) {
          const where = table === 'requests' ? 'target_id=? AND terminal=1' : 'target_id=?';
          const expired = db.prepare(`DELETE FROM ${table} WHERE rowid IN
            (SELECT rowid FROM ${table} WHERE ${where} AND ${column}<? LIMIT ?)`);
          remaining -= expired.run(target_id, cutoff, remaining).changes;
          if (!remaining) return true;
          const overflow = db.prepare(`DELETE FROM ${table} WHERE rowid IN
            (SELECT rowid FROM ${table} WHERE ${where} ORDER BY ${column} DESC,rowid DESC LIMIT ? OFFSET ?)`);
          remaining -= overflow.run(target_id, remaining, cap).changes;
          if (!remaining) return true;
        }
      }
      return (
        db
          .prepare(
            `DELETE FROM sessions WHERE rowid IN
        (SELECT s.rowid FROM sessions s WHERE last_seen<?
        AND NOT EXISTS (SELECT 1 FROM metrics WHERE target_id=s.target_id AND session_id=s.session_id)
        AND NOT EXISTS (SELECT 1 FROM requests WHERE target_id=s.target_id AND session_id=s.session_id)
        AND NOT EXISTS (SELECT 1 FROM events WHERE target_id=s.target_id AND session_id=s.session_id)
        LIMIT ?)`,
          )
          .run(cutoff, remaining).changes === remaining
      );
    })();
  }

  close(): void {
    this.db.close();
  }
}
