<script setup lang="ts">
import { computed } from 'vue';
import { useDashboardStore } from '../state/store.js';
import { measure, number, widthPct, formatInt } from '../format.js';
import { last } from '../metrics.js';
import { timingCapacity, timingStats } from '../execution.js';

const d = useDashboardStore();
const timing = computed(() => d.serve?.step_timing);
const rows = computed(() => timingStats(d));
const max = computed(() => Math.max(0, ...rows.value.flatMap((r) => r.values.map((v) => v ?? 0))));
const samples = computed(() => timing.value?.samples ?? last(d.summary, 'timing_samples'));
</script>
<template>
  <section class="card">
    <div class="panel-heading">
      <h2>Step Timing</h2>
      <span v-if="d.inHistory" class="pill">Last recorded sample</span>
      <button
        v-else
        role="switch"
        aria-label="Step Timing"
        :aria-checked="d.timingEnabled"
        :disabled="d.timingPending || d.mode !== 'live' || !d.serve || !d.target?.connected"
        @click="d.toggleStepTiming(!d.timingEnabled)"
      >
        <i />{{ d.timingPending ? 'Updating…' : d.timingEnabled ? 'On' : 'Off' }}
      </button>
    </div>
    <p class="hint">On-demand GPU/host step profiling — slight capture overhead when enabled</p>
    <p v-if="d.timingError" role="alert" class="notice alert">{{ d.timingError }}</p>
    <template v-if="(d.inHistory || d.timingEnabled) && samples">
      <div class="ratio-row">
        <span
          >GPU utilization
          <b class="decode">{{
            measure(timing?.gpu_utilization_pct ?? last(d.summary, 'gpu_utilization_pct'), '%')
          }}</b></span
        >
        <span
          >Samples <b>{{ d.inHistory ? formatInt(samples) : timingCapacity(timing) }}</b></span
        >
      </div>
      <div class="table-wrap">
        <table class="timing">
          <thead>
            <tr>
              <th>Stage · ms</th>
              <th>Mean</th>
              <th>p50</th>
              <th>p95</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in rows" :key="row.label">
              <td>{{ row.label }}</td>
              <td v-for="(v, i) in row.values" :key="i">
                <i class="bar" :style="{ width: widthPct(v ?? 0, max) }" /><span>{{
                  number(v, 3)
                }}</span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </template>
    <p v-else class="empty">
      {{
        d.inHistory
          ? 'No profiling samples in range'
          : d.timingEnabled
            ? 'Waiting for timing samples…'
            : 'Profiling is off'
      }}
    </p>
  </section>
</template>
