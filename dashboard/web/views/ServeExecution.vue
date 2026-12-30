<script setup lang="ts">
import { computed } from 'vue';
import { useDashboardStore } from '../state/store.js';
import { features } from '../metrics.js';
import {
  batches,
  eplbMetrics,
  graphMetrics,
  ingressRows,
  scheduleMetrics,
  speculative,
} from '../execution.js';
import { formatInt, number, widthPct } from '../format.js';
import MetricList from '../components/MetricList.vue';
import Timeline from '../components/Timeline.vue';
import SpecPositionBars from '../components/SpecPositionBars.vue';
import StepTimingPanel from '../components/StepTimingPanel.vue';
const d = useDashboardStore();
const batchRows = computed(() => batches(d));
const fastest = computed(() =>
  Math.max(0, ...batchRows.value.map((r) => r.steady_decode_tokens_per_second ?? 0)),
);
const flags = computed(() => features(d));
</script>
<template>
  <div class="stack">
    <section class="card flush">
      <div class="panel-heading">
        <h2>Decode by batch</h2>
        <small>{{
          d.inHistory
            ? 'Selected range · lifetime extrema omitted'
            : 'Steady decode · process lifetime'
        }}</small>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Batch</th>
              <th>Steps</th>
              <th>Steady steps</th>
              <th>Steady cadence · ms</th>
              <th>Steady decode · tok/s</th>
              <th>Mean · ms</th>
              <th>Min · ms</th>
              <th>Max · ms</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="b in batchRows" :key="b.batch">
              <td>{{ b.batch }}</td>
              <td>{{ formatInt(b.steps) }}</td>
              <td>{{ formatInt(b.steady_steps) }}</td>
              <td>{{ number(b.steady_cadence_ms, 3) }}</td>
              <td>
                <i
                  class="bar"
                  :style="{ width: widthPct(b.steady_decode_tokens_per_second ?? 0, fastest) }"
                /><span>{{ number(b.steady_decode_tokens_per_second, 1) }}</span>
              </td>
              <td>{{ number(b.latency_mean_ms, 3) }}</td>
              <td>{{ number(b.latency_min_ms, 3) }}</td>
              <td>{{ number(b.latency_max_ms, 3) }}</td>
            </tr>
          </tbody>
        </table>
        <p v-if="!batchRows.length" class="empty">No decode batches recorded</p>
      </div>
    </section>
    <div class="pair">
      <StepTimingPanel />
      <div class="stack">
        <SpecPositionBars v-if="flags.spec" :stats="speculative(d)" />
        <section class="card">
          <h2>CUDA Graph</h2>
          <MetricList :rows="graphMetrics(d)" />
        </section>
      </div>
    </div>
    <Timeline
      v-if="
        d.points.some((p) => p.gpuActiveMs != null || p.gpuSkewMs != null || p.hostBubbleMs != null)
      "
      :ids="['timing']"
    />
    <section class="card">
      <h2>Scheduling & ingress</h2>
      <MetricList :rows="scheduleMetrics(d)" />
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Ingress</th>
              <th>Active</th>
              <th>Total</th>
              <th>Completed</th>
              <th>Cancelled</th>
              <th>Failed</th>
              <th>Rejected</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in ingressRows(d)" :key="row.key">
              <td>{{ row.key }}</td>
              <td v-for="(v, i) in row.values" :key="i">{{ formatInt(v) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
    <template v-if="flags.eplb">
      <section class="card">
        <h2>EPLB</h2>
        <MetricList :rows="eplbMetrics(d)" />
      </section>
      <Timeline v-if="d.points.some((p) => p.eplbDriftCosine != null)" :ids="['drift']" />
    </template>
  </div>
</template>
