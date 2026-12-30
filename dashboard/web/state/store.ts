import {
  computed,
  inject,
  onMounted,
  onUnmounted,
  provide,
  reactive,
  ref,
  shallowRef,
  watch,
  type InjectionKey,
} from 'vue';
import type {
  ChartPoint,
  Info,
  ObsEvent,
  RequestRecord,
  ServeInfo,
  ServeSnapshot,
  SessionListEntry,
  Snapshot,
  TargetDescriptor,
  TargetLiveState,
} from '../../shared/types.js';
import { pushWorkerRingPoint } from '../charts/series.js';
import { coerceTab, type Scope, type Tab } from '../tabs.js';
import { levelTone } from '../format.js';
import { workerLatencies } from '../latency.js';
import { hydrateThemes } from '../theme.js';
import { api, errorMessage, type WindowQuery, type TimeRange } from './api.js';
import { readTimeline, type Timeline } from './timeline.js';
import { useLedger } from './ledger.js';

export const ranges = {
  '1m': 60_000,
  '5m': 300_000,
  '15m': 900_000,
  '1h': 3600_000,
  '6h': 21600_000,
  '24h': 86400_000,
  '7d': 604800_000,
  '30d': 2592000_000,
};
export type Preset = keyof typeof ranges;
export type Mode = 'live' | 'paused' | 'history';

function poller(
  run: (signal: AbortSignal) => Promise<void>,
  delay: () => number,
  failed: (error: string) => void,
) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  let controller: AbortController | undefined;
  function stop() {
    clearTimeout(timer);
    controller?.abort();
  }
  async function tick() {
    controller = new AbortController();
    const { signal } = controller;
    try {
      await run(signal);
    } catch (e) {
      if (!signal.aborted) failed(errorMessage(e));
    }
    if (!signal.aborted) timer = setTimeout(tick, delay());
  }
  return {
    stop,
    start() {
      stop();
      void tick();
    },
  };
}

function createStore() {
  const targets = shallowRef<TargetDescriptor[]>([]),
    targetId = ref('');
  const target = computed(() => targets.value.find((t) => t.id === targetId.value));
  const showTargetSwitcher = computed(() => targets.value.length > 1);
  const live = shallowRef<TargetLiveState | null>(null);
  const drilledWorkerId = ref<string | null>(null);
  const workerInfo = shallowRef<ServeInfo | null>(null),
    workerSnapshot = shallowRef<ServeSnapshot | null>(null);
  const workerActive = shallowRef<RequestRecord[]>([]),
    workerRecent = shallowRef<RequestRecord[]>([]),
    workerEvents = shallowRef<ObsEvent[]>([]);
  const ring = shallowRef<ChartPoint[]>([]);
  let previous: ServeSnapshot | null = null;
  const mode = ref<Mode>('live'),
    tab = ref<Tab>('overview'),
    preset = ref<Preset>('5m');
  const inHistory = computed(() => mode.value === 'history');
  const sessions = shallowRef<SessionListEntry[]>([]);
  const history = shallowRef<WindowQuery | null>(null);
  const timeline = shallowRef<Timeline | null>(null);
  const session = computed(() =>
    inHistory.value
      ? (history.value?.session ?? null)
      : (live.value?.sessionId ?? target.value?.sessionId ?? null),
  );
  const selectedSession = computed(() => sessions.value.find((s) => s.sessionId === session.value));
  const info = computed<Info | null>(() =>
    drilledWorkerId.value
      ? workerInfo.value
      : inHistory.value
        ? (timeline.value?.info ?? null)
        : (live.value?.info ?? null),
  );
  const snapshot = computed<Snapshot | null>(() =>
    drilledWorkerId.value
      ? workerSnapshot.value
      : inHistory.value
        ? null
        : (live.value?.snapshot ?? null),
  );
  const serveInfo = computed(() => (info.value?.service === 'serve' ? info.value : null));
  const routerInfo = computed(() => (info.value?.service === 'router' ? info.value : null));
  const serve = computed(() => (snapshot.value?.service === 'serve' ? snapshot.value : null));
  const router = computed(() => (snapshot.value?.service === 'router' ? snapshot.value : null));
  const activeScope = computed<Scope>(() =>
    drilledWorkerId.value
      ? 'serve'
      : (info.value?.service ??
        selectedSession.value?.service ??
        target.value?.service ??
        'unknown'),
  );
  const summary = computed(() =>
    drilledWorkerId.value
      ? null
      : inHistory.value
        ? timeline.value?.summary
        : live.value?.summary5s,
  );
  const histograms = computed(() =>
    drilledWorkerId.value
      ? workerLatencies(workerRecent.value)
      : inHistory.value
        ? timeline.value?.summary
        : live.value?.histograms,
  );
  const points = computed(() =>
    drilledWorkerId.value ? ring.value : (timeline.value?.points ?? []),
  );
  const peakPoints = computed(() => timeline.value?.peaks ?? []);
  const active = computed(() =>
    drilledWorkerId.value ? workerActive.value : (live.value?.activeRequests ?? []),
  );
  const recent = computed(() =>
    drilledWorkerId.value ? workerRecent.value : (live.value?.recentRequests ?? []),
  );
  const events = computed(() =>
    drilledWorkerId.value ? workerEvents.value : (live.value?.events ?? []),
  );
  const warningCount = computed(
    () => events.value.filter((e) => levelTone(e.level) === 'alert').length,
  );
  // Older windows can be rounded outward to the retained chart resolution.
  const effectiveWindow = computed(() => {
    const result = timeline.value,
      query = history.value;
    if (!query || !result || (query.from === result.from && query.to === result.to)) return query;
    return { session: query.session, from: result.from, to: result.to };
  });
  const ledger = useLedger({
    targetId,
    workerId: drilledWorkerId,
    tab,
    history: effectiveWindow,
    session,
    inHistory,
    active,
    recent,
    events,
  });

  const loading = ref(true),
    bootError = ref(''),
    pollError = ref(''),
    historyError = ref(''),
    sessionError = ref('');
  const historyLoading = ref(false),
    custom = ref(false);
  const timingPending = ref(false),
    timingError = ref('');
  const timingChange = shallowRef<{ at: number; enabled: boolean } | null>(null);
  const timingEnabled = computed(
    () => timingChange.value?.enabled ?? serve.value?.instance.step_timing_enabled ?? false,
  );
  let toggle: AbortController | undefined;
  let boot: AbortController | undefined;
  let sessionController: AbortController | undefined;
  let historyController: AbortController | undefined;
  let lastChartRead = 0;
  const interval = () => Math.max(500, target.value?.samplingIntervalMs ?? 1000);

  async function refreshTimeline(query: WindowQuery, signal: AbortSignal) {
    const id = targetId.value;
    lastChartRead = Date.now();
    try {
      const result = await readTimeline(
        id,
        query,
        activeScope.value === 'router',
        timeline.value,
        signal,
      );
      if (signal.aborted) return;
      timeline.value = result;
      historyError.value = '';
    } catch (e) {
      if (!signal.aborted) historyError.value = errorMessage(e);
    }
  }
  async function readSessions() {
    sessionController?.abort();
    sessionController = new AbortController();
    const { signal } = sessionController;
    try {
      const rows = await api.sessions(targetId.value, signal);
      if (signal.aborted) return;
      sessions.value = rows;
      sessionError.value = '';
    } catch (e) {
      if (!signal.aborted) sessionError.value = errorMessage(e);
    }
  }

  async function readWorker(id: string, wid: string, signal: AbortSignal) {
    const [inventory, sample, requests, journal] = await Promise.allSettled([
      api.workerInfo(id, wid, signal),
      api.workerSnapshot(id, wid, signal),
      api.workerRequests(id, wid, signal),
      api.workerEvents(id, wid, signal),
    ]);
    if (signal.aborted) return;
    const failures = [inventory, sample, requests, journal].flatMap((r) =>
      r.status === 'rejected' ? [errorMessage(r.reason)] : [],
    );
    pollError.value = [...new Set(failures)].join(' · ');
    if (inventory.status === 'fulfilled') {
      if (workerInfo.value && workerInfo.value.started_unix_ms !== inventory.value.started_unix_ms)
        resetWorker();
      workerInfo.value = inventory.value;
    }
    if (sample.status === 'fulfilled') {
      const next = sample.value;
      if (
        previous &&
        next.timestamp_unix_ms - previous.timestamp_unix_ms > Math.max(5000, interval() * 3)
      )
        previous = null;
      ring.value = pushWorkerRingPoint([...ring.value], previous, next);
      workerSnapshot.value = previous = next;
    } else previous = null;
    if (requests.status === 'fulfilled') {
      workerActive.value = requests.value.active;
      workerRecent.value = requests.value.recent;
    }
    if (journal.status === 'fulfilled') workerEvents.value = journal.value.events.slice().reverse();
  }

  const polling = poller(
    async (signal) => {
      const id = targetId.value,
        wid = drilledWorkerId.value;
      if (wid) await readWorker(id, wid, signal);
      else {
        const next = await api.live(id, signal);
        if (signal.aborted) return;
        const changed = live.value?.sessionId !== next.sessionId;
        live.value = next;
        targets.value = targets.value.map((t) => (t.id === id ? next : t));
        pollError.value = '';
        if (changed) {
          timeline.value = null;
          timingChange.value = null;
          if (next.sessionId) void readSessions();
        }
        if (pendingRoute && next.service) {
          restoreRoute();
          if (signal.aborted) return;
        }
        const span = ranges[preset.value];
        if (
          next.sessionId &&
          (changed || span < ranges['1h'] || Date.now() - lastChartRead >= 2000)
        ) {
          const to = Date.now();
          await refreshTimeline({ session: next.sessionId, from: to - span, to }, signal);
        }
      }
      if (
        !signal.aborted &&
        timingChange.value &&
        serve.value &&
        serve.value.timestamp_unix_ms > timingChange.value.at
      )
        timingChange.value = null;
    },
    interval,
    (error) => {
      pollError.value = error;
      previous = null;
    },
  );

  const statusError = ref('');
  const statuses = poller(
    async (signal) => {
      const list = await api.targets(signal);
      if (!signal.aborted) {
        // A slow directory response must not roll back the active live descriptor.
        targets.value = list.map((t) =>
          t.id === targetId.value && mode.value === 'live' && !drilledWorkerId.value && live.value
            ? live.value
            : t,
        );
        statusError.value = '';
      }
    },
    () => 5000,
    (error) => (statusError.value = error),
  );

  function stopReads() {
    polling.stop();
    historyController?.abort();
    historyLoading.value = false;
    previous = null;
  }
  function cancelToggle() {
    toggle?.abort();
    timingPending.value = false;
    timingError.value = '';
    timingChange.value = null;
  }
  function resetWorker() {
    workerSnapshot.value = null;
    workerInfo.value = null;
    previous = null;
    workerActive.value = [];
    workerRecent.value = [];
    workerEvents.value = [];
    ring.value = [];
  }
  function startLive() {
    stopReads();
    mode.value = 'live';
    history.value = null;
    custom.value = false;
    pollError.value = historyError.value = '';
    lastChartRead = 0;
    polling.start();
  }
  function selectTarget(id: string) {
    if (!targets.value.some((t) => t.id === id)) return;
    pendingRoute = null;
    cancelToggle();
    resetWorker();
    drilledWorkerId.value = null;
    live.value = null;
    timeline.value = null;
    sessions.value = [];
    targetId.value = id;
    tab.value = coerceTab(target.value?.service ?? 'unknown', tab.value);
    sessionController?.abort();
    sessionError.value = '';
    if (!target.value?.sessionId) void readSessions();
    startLive();
  }
  let returnTab: Tab = 'overview';
  function enterWorker(id: string, initial: Tab = 'overview') {
    if (target.value?.service !== 'router' || inHistory.value || !id || id === '.' || id === '..')
      return;
    returnTab = tab.value;
    cancelToggle();
    resetWorker();
    drilledWorkerId.value = id;
    tab.value = coerceTab('serve', initial);
    startLive();
  }
  function exitWorker() {
    cancelToggle();
    resetWorker();
    drilledWorkerId.value = null;
    tab.value = coerceTab('router', returnTab);
    startLive();
  }

  function applyWindow(query: WindowQuery, isCustom: boolean) {
    stopReads();
    cancelToggle();
    pollError.value = historyError.value = '';
    mode.value = 'history';
    history.value = query;
    timeline.value = null;
    custom.value = isCustom;
    historyController = new AbortController();
    const { signal } = historyController;
    historyLoading.value = true;
    void refreshTimeline(query, signal).finally(() => {
      if (!signal.aborted) historyLoading.value = false;
    });
  }
  function selectSession(id: string) {
    const choice = sessions.value.find((s) => s.sessionId === id);
    if (!choice || drilledWorkerId.value) return;
    const to = choice.lastSeen;
    applyWindow({ session: id, from: Math.max(0, to - ranges[preset.value]), to }, false);
  }
  function zoom(from: number, to: number) {
    if (drilledWorkerId.value || !session.value || !(to > from && from >= 0)) return;
    applyWindow({ session: session.value, from: Math.floor(from), to: Math.ceil(to) }, true);
  }
  function setMode(next: Mode) {
    if (next === mode.value) return;
    if (next === 'live') {
      if (inHistory.value) timeline.value = null;
      startLive();
    } else if (next === 'paused' && !inHistory.value) {
      stopReads();
      mode.value = 'paused';
    } else if (next === 'history' && !drilledWorkerId.value) {
      const id = session.value ?? sessions.value[0]?.sessionId;
      if (!id) return;
      const to =
        live.value?.lastSampleAt ??
        sessions.value.find((s) => s.sessionId === id)?.lastSeen ??
        Date.now();
      applyWindow({ session: id, from: Math.max(0, to - ranges[preset.value]), to }, false);
      void readSessions();
    }
  }
  function setPreset(value: Preset) {
    preset.value = value;
    if (inHistory.value && history.value) {
      const { to, session } = history.value;
      applyWindow({ session, from: Math.max(0, to - ranges[value]), to }, false);
    } else if (mode.value === 'live') {
      lastChartRead = 0;
      polling.start();
    }
  }
  async function toggleStepTiming(enabled: boolean) {
    if (mode.value !== 'live' || !serve.value || timingPending.value) return;
    const id = targetId.value,
      wid = drilledWorkerId.value;
    toggle = new AbortController();
    const { signal } = toggle;
    timingPending.value = true;
    timingError.value = '';
    try {
      const result = await (wid
        ? api.workerStepTiming(id, wid, enabled, signal)
        : api.stepTiming(id, enabled, signal));
      if (signal.aborted) return;
      timingChange.value = {
        at: serve.value.timestamp_unix_ms,
        enabled: result.step_timing_enabled,
      };
      if (mode.value === 'live') polling.start();
    } catch (e) {
      if (!signal.aborted) timingError.value = errorMessage(e);
    } finally {
      if (!signal.aborted) timingPending.value = false;
    }
  }
  let pendingRoute: URLSearchParams | null = null;
  function restoreRoute() {
    if (!pendingRoute || !target.value?.service) return;
    const worker = pendingRoute.get('worker'),
      initial = pendingRoute.get('tab');
    pendingRoute = null;
    if (worker && target.value.service === 'router')
      enterWorker(worker, coerceTab('serve', initial));
    else tab.value = coerceTab(target.value.service, initial);
  }
  watch(activeScope, (scope) => {
    tab.value = coerceTab(scope, tab.value);
  });
  watch([targetId, tab, drilledWorkerId, activeScope], () => {
    if (pendingRoute || !targetId.value || location.pathname !== '/') return;
    const url = new URL(location.href);
    url.searchParams.set('target', targetId.value);
    url.searchParams.set('tab', tab.value);
    if (drilledWorkerId.value) url.searchParams.set('worker', drilledWorkerId.value);
    else url.searchParams.delete('worker');
    window.history.replaceState(null, '', url);
  });
  async function start() {
    boot?.abort();
    boot = new AbortController();
    const { signal } = boot;
    loading.value = true;
    bootError.value = '';
    try {
      const config = await api.config(signal);
      if (signal.aborted) return;
      hydrateThemes(config.themes, config.defaultTheme);
      targets.value = config.targets;
      pendingRoute = new URLSearchParams(location.search);
      targetId.value =
        config.targets.find((t) => t.id === pendingRoute?.get('target'))?.id ??
        config.targets[0].id;
      restoreRoute();
      if (!drilledWorkerId.value) {
        if (!target.value?.sessionId) void readSessions();
        startLive();
      }
      if (showTargetSwitcher.value) statuses.start();
    } catch (e) {
      if (!signal.aborted) bootError.value = errorMessage(e);
    } finally {
      if (!signal.aborted) loading.value = false;
    }
  }
  onMounted(start);
  onUnmounted(() => {
    stopReads();
    cancelToggle();
    statuses.stop();
    ledger.closeRequest();
    sessionController?.abort();
    boot?.abort();
  });
  const warnings = computed(() => {
    const t = target.value;
    if (!t) return [];
    return [
      ...new Set(
        [
          !t.connected && 'Disconnected · ' + (t.error || 'Waiting for a sample'),
          t.storageError && 'Storage · ' + t.storageError,
          serve.value?.instance.fatal_error,
          !inHistory.value && !drilledWorkerId.value && live.value?.requestsError,
          !inHistory.value && !drilledWorkerId.value && live.value?.eventsError,
          pollError.value,
          statusError.value,
          historyError.value,
          sessionError.value,
          ledger.requestPage.error,
          ledger.eventPage.error,
        ].filter((w): w is string => !!w),
      ),
    ];
  });
  const range = computed<TimeRange | null>(() =>
    timeline.value ? { from: timeline.value.from, to: timeline.value.to } : history.value,
  );
  return reactive({
    targets,
    targetId,
    target,
    showTargetSwitcher,
    activeScope,
    tab,
    mode,
    inHistory,
    drilledWorkerId,
    points,
    peakPoints,
    info,
    snapshot,
    serveInfo,
    serve,
    routerInfo,
    router,
    summary,
    histograms,
    sessions,
    session,
    preset,
    range,
    custom,
    historyLoading,
    start,
    bootError,
    loading,
    warnings,
    warningCount,
    selectTarget,
    selectSession,
    setMode,
    setPreset,
    enterWorker,
    exitWorker,
    zoom,
    toggleStepTiming,
    timingEnabled,
    timingPending,
    timingError,
    ...ledger,
  });
}
export type DashboardStore = ReturnType<typeof createStore>;
const key: InjectionKey<DashboardStore> = Symbol('dashboard');
export function provideDashboardStore() {
  const store = createStore();
  provide(key, store);
  return store;
}
export function useDashboardStore() {
  return inject(key)!;
}
