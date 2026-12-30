import type {
  DashboardConfigResponse,
  EventsRecentResponse,
  HistoryResult,
  ObsEvent,
  Page,
  RequestLedgerResponse,
  RequestRecord,
  ServeInfo,
  ServeSnapshot,
  SessionListEntry,
  StepTimingResponse,
  TargetDescriptor,
  TargetLiveState,
} from '../../shared/types.js';

export interface TimeRange {
  from: number;
  to: number;
}
export interface WindowQuery extends TimeRange {
  session: string;
}
export type RequestFilters = Record<
  'state' | 'ingress' | 'route_mode' | 'model' | 'api' | 'worker' | 'q',
  string
>;
export type EventFilters = Record<'level' | 'component' | 'request_id' | 'q', string>;
type PageQuery<T> = Partial<WindowQuery & T> & { limit: number; cursor?: string };
type WorkerQuery = {
  state?: 'all' | 'active' | 'recent' | 'failed';
  ingress?: string;
  limit?: number;
};
const target = (id: string) => '/api/targets/' + encodeURIComponent(id);
const worker = (id: string, wid: string) => target(id) + '/workers/' + encodeURIComponent(wid);
function query(params: object) {
  const search = new URLSearchParams();
  for (const [k, v] of Object.entries(params))
    if (v !== undefined && v !== '') search.set(k, String(v));
  return search.size ? '?' + search : '';
}

async function read<T>(path: string, signal?: AbortSignal, options?: RequestInit): Promise<T> {
  const response = await fetch(path, { ...options, signal });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body?.error || 'Dashboard returned HTTP ' + response.status);
  }
  return response.json();
}

function toggle(path: string, enabled: boolean, signal?: AbortSignal) {
  return read<StepTimingResponse>(path + '/step-timing', signal, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled }),
  });
}

export const api = {
  health: (signal?: AbortSignal) => read<{ ok: boolean }>('/api/health', signal),
  config: (signal?: AbortSignal) => read<DashboardConfigResponse>('/api/config', signal),
  targets: (signal?: AbortSignal) => read<TargetDescriptor[]>('/api/targets', signal),
  live: (id: string, signal?: AbortSignal) => read<TargetLiveState>(target(id) + '/live', signal),
  sessions: (id: string, signal?: AbortSignal) =>
    read<SessionListEntry[]>(target(id) + '/sessions', signal),
  history: (
    id: string,
    params: WindowQuery & { points: number; include_buckets?: 0 | 1 },
    signal?: AbortSignal,
  ) => read<HistoryResult>(target(id) + '/history' + query(params), signal),
  requests: (id: string, params: PageQuery<RequestFilters>, signal?: AbortSignal) =>
    read<Page<RequestRecord>>(target(id) + '/requests' + query(params), signal),
  events: (id: string, params: PageQuery<EventFilters>, signal?: AbortSignal) =>
    read<Page<ObsEvent>>(target(id) + '/events' + query(params), signal),
  stepTiming: (id: string, enabled: boolean, signal?: AbortSignal) =>
    toggle(target(id), enabled, signal),
  workerInfo: (id: string, wid: string, signal?: AbortSignal) =>
    read<ServeInfo>(worker(id, wid) + '/info', signal),
  workerSnapshot: (
    id: string,
    wid: string,
    signal?: AbortSignal,
    detail: 'compact' | 'full' = 'full',
  ) => read<ServeSnapshot>(worker(id, wid) + '/snapshot' + query({ detail }), signal),
  workerRequests: (
    id: string,
    wid: string,
    signal?: AbortSignal,
    params: WorkerQuery = { limit: 512 },
  ) => read<RequestLedgerResponse>(worker(id, wid) + '/requests' + query(params), signal),
  workerEvents: (
    id: string,
    wid: string,
    signal?: AbortSignal,
    params: { limit?: number; since_seq?: number } = { limit: 100 },
  ) => read<EventsRecentResponse>(worker(id, wid) + '/events/recent' + query(params), signal),
  workerStepTiming: (id: string, wid: string, enabled: boolean, signal?: AbortSignal) =>
    toggle(worker(id, wid), enabled, signal),
};
export const errorMessage = (e: unknown) => (e instanceof Error ? e.message : String(e));
