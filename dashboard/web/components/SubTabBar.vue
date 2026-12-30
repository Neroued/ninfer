<script setup lang="ts">
import { tabs, tabNames } from '../tabs.js';
import { useDashboardStore } from '../state/store.js';
import { formatClock, timestamp } from '../format.js';
const d = useDashboardStore();
</script>
<template>
  <nav class="subtabs" aria-label="Dashboard views">
    <button
      v-for="id in tabs[d.activeScope]"
      :key="id"
      :aria-current="d.tab === id ? 'page' : undefined"
      @click="d.tab = id"
    >
      {{ tabNames[id] }}
      <span v-if="id === 'requests' && d.snapshot" class="count">{{
        d.snapshot.requests.active
      }}</span>
      <span v-if="id === 'events' && !d.inHistory && d.warningCount" class="count alert">{{
        d.warningCount
      }}</span>
    </button>
    <span class="substatus mono">
      <template v-if="d.inHistory && d.range"
        >{{ timestamp(d.range.from) }} – {{ timestamp(d.range.to) }}</template
      >
      <template v-else-if="d.snapshot"
        >{{
          d.drilledWorkerId
            ? 'Worker · last 120 samples'
            : d.mode === 'paused'
              ? 'Paused'
              : 'Sampled'
        }}
        · {{ formatClock(d.snapshot.timestamp_unix_ms) }}</template
      >
    </span>
  </nav>
</template>
