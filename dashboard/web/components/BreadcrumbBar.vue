<script setup lang="ts">
import { useDashboardStore } from '../state/store.js';
import { formatTopology, onOff } from '../format.js';
const d = useDashboardStore();
</script>
<template>
  <nav class="breadcrumb row" aria-label="Worker">
    <button class="link" @click="d.exitWorker()">← Back to Cluster ({{ d.target?.name }})</button>
    <span class="muted">/</span><b class="mono">{{ d.drilledWorkerId }}</b>
    <template v-if="d.serveInfo"
      >· {{ d.serveInfo.role }} · {{ formatTopology(d.serveInfo.topology) }}</template
    >
    <template v-if="d.serve">
      <span
        class="pill"
        :class="d.serve.instance.healthy && !d.serve.instance.draining ? 'ok' : 'alert'"
      >
        {{
          d.serve.instance.draining
            ? 'Draining'
            : d.serve.instance.healthy
              ? 'Healthy'
              : 'Unhealthy'
        }}
      </span>
      <span class="pill">Step Timing {{ onOff(d.timingEnabled) }}</span>
    </template>
  </nav>
</template>
