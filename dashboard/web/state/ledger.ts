import { computed, reactive, ref, shallowRef, watch, type Ref } from 'vue';
import type { ObsEvent, Page, RequestRecord } from '../../shared/types.js';
import type { Tab } from '../tabs.js';
import {
  api,
  errorMessage,
  type EventFilters,
  type RequestFilters,
  type WindowQuery,
} from './api.js';

const emptyRequests: RequestFilters = {
  state: '',
  ingress: '',
  route_mode: '',
  model: '',
  api: '',
  worker: '',
  q: '',
};
const emptyEvents: EventFilters = { level: '', component: '', request_id: '', q: '' };
const matches = (row: object, q: string) =>
  !q || JSON.stringify(row).toLowerCase().includes(q.toLowerCase());

export function filterRequests(
  active: RequestRecord[],
  recent: RequestRecord[],
  filters: RequestFilters,
) {
  const { state, worker, q } = filters;
  const list = state === 'active' ? active : state === 'recent' ? recent : [...active, ...recent];
  return list.filter(
    (r) =>
      (!state || state === 'recent' || state === 'active' || r.phase === state) &&
      (!worker || worker === r.prefill_instance_id || worker === r.decode_instance_id) &&
      (['ingress', 'route_mode', 'api', 'model'] as const).every(
        (k) => !filters[k] || r[k] === filters[k],
      ) &&
      matches(r, q),
  );
}
export function filterEvents(rows: ObsEvent[], { level, component, request_id, q }: EventFilters) {
  return rows.filter(
    (e) =>
      (!level || level === e.level) &&
      (!component || component === e.component) &&
      (!request_id || request_id === String(e.request_id)) &&
      matches(e, q),
  );
}

function usePage<T, F extends object>(
  target: Ref<string>,
  range: Ref<WindowQuery | null>,
  filters: Ref<F | null>,
  fetchPage: (
    id: string,
    params: WindowQuery & F & { limit: number; cursor?: string },
    signal: AbortSignal,
  ) => Promise<Page<T>>,
) {
  const rows = shallowRef<T[]>([]),
    next = ref<string | null>(null),
    loading = ref(false),
    error = ref('');
  let controller: AbortController | undefined;
  async function load() {
    if (!range.value || !filters.value || controller) return;
    controller = new AbortController();
    const { signal } = controller;
    loading.value = true;
    error.value = '';
    try {
      const page = await fetchPage(
        target.value,
        { ...range.value, ...filters.value, limit: 100, cursor: next.value ?? undefined },
        signal,
      );
      if (signal.aborted) return;
      rows.value = next.value ? [...rows.value, ...page.items] : page.items;
      next.value = page.next;
    } catch (e) {
      if (!signal.aborted) error.value = errorMessage(e);
    } finally {
      if (!signal.aborted) {
        loading.value = false;
        controller = undefined;
      }
    }
  }

  watch([target, range, filters], (_, __, cleanup) => {
    rows.value = [];
    next.value = null;
    error.value = '';
    if (!range.value || !filters.value) return;
    loading.value = true;
    const timer = setTimeout(load, 150);
    cleanup(() => {
      clearTimeout(timer);
      controller?.abort();
      controller = undefined;
      loading.value = false;
    });
  });
  return reactive({ rows, loading, error, next, load });
}

interface LedgerSource {
  targetId: Ref<string>;
  workerId: Ref<string | null>;
  tab: Ref<Tab>;
  session: Ref<string | null>;
  history: Ref<WindowQuery | null>;
  inHistory: Ref<boolean>;
  active: Ref<RequestRecord[]>;
  recent: Ref<RequestRecord[]>;
  events: Ref<ObsEvent[]>;
}
export function useLedger(source: LedgerSource) {
  const { targetId, workerId, tab, session, history, inHistory, active, recent, events } = source;
  const requestFilters = reactive({ ...emptyRequests });
  const eventFilters = reactive({ ...emptyEvents });
  const clearRequests = () => Object.assign(requestFilters, emptyRequests);
  const clearEvents = () => Object.assign(eventFilters, emptyEvents);
  // The overview preview always shows unfiltered records.
  const requestPage = usePage<RequestRecord, RequestFilters>(
    targetId,
    history,
    computed(() =>
      tab.value === 'requests'
        ? { ...requestFilters }
        : tab.value === 'overview'
          ? emptyRequests
          : null,
    ),
    api.requests,
  );
  const eventPage = usePage<ObsEvent, EventFilters>(
    targetId,
    history,
    computed(() =>
      tab.value === 'events' ? { ...eventFilters } : tab.value === 'overview' ? emptyEvents : null,
    ),
    api.events,
  );
  const requests = computed(() =>
    inHistory.value
      ? requestPage.rows
      : tab.value === 'requests'
        ? filterRequests(active.value, recent.value, requestFilters)
        : [...active.value, ...recent.value],
  );
  const eventRows = computed(() =>
    inHistory.value
      ? eventPage.rows
      : tab.value === 'events'
        ? filterEvents(events.value, eventFilters)
        : events.value,
  );

  const selection = shallowRef<RequestRecord | null>(null);
  const selectedRequest = computed(() => {
    const fallback = selection.value;
    if (!fallback || inHistory.value) return fallback;
    const sameId = (row: RequestRecord) => row.request_id === fallback.request_id;
    return active.value.find(sameId) ?? recent.value.find(sameId) ?? fallback;
  });
  const related = shallowRef<ObsEvent[]>([]),
    relatedError = ref(''),
    relatedLoading = ref(false);
  let lookup: AbortController | undefined;
  function closeRequest() {
    lookup?.abort();
    selection.value = null;
    related.value = [];
    relatedError.value = '';
    relatedLoading.value = false;
  }
  async function openRequest(r: RequestRecord) {
    closeRequest();
    selection.value = r;
    if (workerId.value) return;
    lookup = new AbortController();
    const { signal } = lookup;
    relatedLoading.value = true;
    try {
      const page = await api.events(
        targetId.value,
        { session: session.value ?? undefined, request_id: String(r.request_id), limit: 100 },
        signal,
      );
      if (!signal.aborted) related.value = page.items;
    } catch (e) {
      if (!signal.aborted) relatedError.value = errorMessage(e);
    } finally {
      if (!signal.aborted) relatedLoading.value = false;
    }
  }
  const relatedEvents = computed(() =>
    workerId.value
      ? events.value.filter((e) => e.request_id === selectedRequest.value?.request_id)
      : related.value,
  );
  function findEvents(key: 'request_id' | 'q', value: string) {
    closeRequest();
    clearEvents();
    eventFilters[key] = value;
    tab.value = 'events';
  }
  watch([targetId, workerId], () => {
    clearEvents();
    clearRequests();
  });
  watch([targetId, workerId, session, history], closeRequest);
  return {
    requestFilters,
    eventFilters,
    clearRequests,
    clearEvents,
    requestPage,
    eventPage,
    requests,
    eventRows,
    openRequest,
    closeRequest,
    selectedRequest,
    relatedEvents,
    relatedLoading,
    relatedError,
    findEvents,
  };
}
