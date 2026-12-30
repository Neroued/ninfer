<script setup lang="ts">
import { computed } from 'vue';
import { workerStatus, workerOk, type Metric, type Worker } from '../metrics.js';
import {
  formatInt,
  formatMs,
  formatPct,
  formatTopology,
  measure,
  widthPct,
  pressureTone,
} from '../format.js';
import MetricList from './MetricList.vue';
const props = defineProps<{ worker: Worker; inspectable: boolean }>();
defineEmits<{ inspect: [id: string] }>();
const stats = computed<Metric[]>(() => {
  const w = props.worker.live;
  return [
    ['Active', formatInt(w?.active_requests)],
    ['Queued', formatInt(w?.queued_requests)],
    ['Prefill', formatInt(w?.prefilling_requests), 'prefill'],
    ['Decode', formatInt(w?.decoding_requests), 'decode'],
    ['Decode step', formatMs(w?.decode_step_ms)],
    ['Mux RTT', measure(w?.mux_rtt_us, 'µs'), 'transfer'],
    ['Graph hit rate', formatPct(w?.graph_hit_rate)],
  ];
});
</script>
<template>
  <article
    class="card worker"
    :class="{ inspectable }"
    @click="inspectable && $emit('inspect', worker.id)"
  >
    <div class="panel-heading">
      <span
        class="pill"
        :class="
          worker.role === 'prefill' ? 'prefill' : worker.role === 'decode' ? 'decode' : 'secondary'
        "
        >{{ worker.role[0]?.toUpperCase() }}</span
      >
      <h3>{{ worker.id }}</h3>
      <small
        ><i class="dot" :class="workerOk(worker) ? 'ok' : 'alert'" />
        {{ workerStatus(worker) }}</small
      >
    </div>
    <p class="hint">
      {{ worker.info?.hardware.device_name || 'Device unavailable' }} ·
      {{ formatTopology(worker.info?.topology) }}
    </p>
    <MetricList :rows="stats" />
    <div class="ratio-row">
      <span
        >Pressure
        <b :class="pressureTone(worker.live?.pressure_ratio)">{{
          formatPct(worker.live?.pressure_ratio)
        }}</b></span
      >
      <span
        >Occupancy <b>{{ formatPct(worker.live?.occupancy_ratio) }}</b></span
      >
    </div>
    <div class="track">
      <i
        :class="pressureTone(worker.live?.pressure_ratio)"
        :style="{ width: widthPct(worker.live?.pressure_ratio ?? 0) }"
      />
    </div>
    <div class="track">
      <i class="muted" :style="{ width: widthPct(worker.live?.occupancy_ratio ?? 0) }" />
    </div>
    <button v-if="inspectable" class="link" @click.stop="$emit('inspect', worker.id)">
      Inspect →
    </button>
  </article>
</template>
