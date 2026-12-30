<script setup lang="ts">
import { computed, onMounted, ref } from 'vue';
import { useDashboardStore } from '../state/store.js';
import { formatInt, formatMs, formatPct, label, number, phaseTone, timestamp } from '../format.js';
import type { Metric } from '../metrics.js';
import MetricList from './MetricList.vue';
import EventStream from './EventStream.vue';
const d = useDashboardStore();
const r = computed(() => d.selectedRequest!);
const dialog = ref<HTMLDialogElement>();
onMounted(() => dialog.value?.showModal());
const timingLabels = {
  preprocess: 'Preprocess',
  queue: 'Queue',
  prefill: 'Prefill',
  pd_transfer: 'P/D transfer',
  ttft: 'TTFT',
  decode: 'Decode',
  e2e: 'E2E',
  tpot: 'TPOT',
};
const timings = computed<Metric[]>(() =>
  Object.entries(timingLabels).map(([k, name]) => [
    name,
    formatMs(r.value.timings_ms[k as keyof typeof timingLabels]),
  ]),
);
const identity = computed<Metric[]>(() => {
  const a = r.value;
  return [
    ['Client ID', a.client_request_id || '—'],
    ['Trace ID', a.trace_id || '—'],
    ['Started', timestamp(a.started_unix_ms)],
    ['Elapsed', formatMs(a.elapsed_ms)],
    ['Model', a.model],
    ['API', a.api],
    ['Ingress', a.ingress],
    ['Route', a.route_mode || '—'],
    ['Prefill instance', a.prefill_instance_id || '—'],
    ['Decode instance', a.decode_instance_id || '—'],
    ['Replica', formatInt(a.replica_id)],
    ['Streaming', a.stream ? 'Yes' : 'No'],
    ['HTTP status', a.http_status ? String(a.http_status) : '—'],
    ['Finish reason', a.finish_reason || '—'],
  ];
});
const counts = computed<Metric[]>(() => {
  const a = r.value;
  return [
    ['Prompt tokens', formatInt(a.prompt_tokens)],
    ['Cached prompt', formatInt(a.cached_prompt_tokens)],
    ['Computed prefill', formatInt(a.computed_prefill_tokens)],
    ['Completion tokens', formatInt(a.completion_tokens)],
    ['Reasoning tokens', formatInt(a.reasoning_tokens)],
    ['Committed decode', formatInt(a.committed_decode_tokens)],
    ['Decode rounds', formatInt(a.decode_rounds)],
    ['Speculative rounds', formatInt(a.speculative_rounds)],
    ['Drafted', formatInt(a.drafted_tokens)],
    ['Accepted', formatInt(a.accepted_tokens)],
    ['Acceptance', formatPct(a.acceptance_rate)],
    ['Tokens / round', number(a.tokens_per_round)],
    ['Fallback steps', formatInt(a.fallback_steps)],
    ['Preemptions', formatInt(a.preemptions)],
    ['Host restores', formatInt(a.host_restores)],
    ['Prefill retries', formatInt(a.prefill_retries)],
    ['Decode retries', formatInt(a.decode_retries)],
  ];
});
</script>
<template>
  <dialog
    ref="dialog"
    class="drawer"
    aria-labelledby="drawer-title"
    @close="d.closeRequest()"
    @click.self="dialog?.close()"
  >
    <div>
      <header class="panel-heading">
        <h2 id="drawer-title">Request #{{ r.request_id }}</h2>
        <span class="pill" :class="phaseTone(r.phase)">{{ label(r.phase) }}</span>
        <button aria-label="Close request" @click="dialog?.close()">Close ×</button>
      </header>
      <div
        v-if="r.error_message || r.error_code || r.phase === 'failed' || r.http_status >= 400"
        class="notice alert"
      >
        {{ r.error_code || 'Request failed' }} {{ r.error_message }}
      </div>
      <section>
        <h3>Identity</h3>
        <MetricList :rows="identity" />
      </section>
      <section>
        <h3>Timings</h3>
        <MetricList :rows="timings" />
      </section>
      <section>
        <h3>Tokens & execution</h3>
        <MetricList :rows="counts" />
      </section>
      <section v-if="d.relatedLoading || d.relatedError || d.relatedEvents.length">
        <h3>Correlated events</h3>
        <p v-if="d.relatedError" class="alert">{{ d.relatedError }}</p>
        <EventStream
          v-else
          :rows="d.relatedEvents"
          :loading="d.relatedLoading"
          dates
          @filter="d.findEvents"
        />
      </section>
    </div>
  </dialog>
</template>
