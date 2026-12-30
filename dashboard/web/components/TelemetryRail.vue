<script setup lang="ts">
import { computed } from 'vue';
import { useDashboardStore } from '../state/store.js';
import { features, memoryTier, railGroups } from '../metrics.js';
import { formatClock, formatWindow, levelTone } from '../format.js';
import MetricList from './MetricList.vue';
import LatencyDistribution from './LatencyDistribution.vue';
import StackedMeter from './StackedMeter.vue';

const d = useDashboardStore();
const groups = computed(() => railGroups(d));
const device = computed(() => memoryTier(d, 'device'));
const host = computed(() => memoryTier(d, 'host'));
const flags = computed(() => features(d));
const latencyWindow = computed(() => {
  if (d.drilledWorkerId) return 'Recent completions';
  if (d.inHistory) return 'Selected range';
  return d.histogramCoveredMs ? formatWindow(d.histogramCoveredMs) + ' window' : 'Awaiting samples';
});
</script>
<template>
  <aside class="rail stack" aria-label="Telemetry">
    <LatencyDistribution
      v-if="d.histograms"
      :data="d.histograms"
      :pd="flags.pd"
      :window="latencyWindow"
    />
    <section v-if="d.activeScope === 'serve' && device" class="card">
      <div class="panel-heading">
        <h2>Context memory</h2>
        <button class="link" @click="d.tab = 'memory'">Details →</button>
      </div>
      <StackedMeter name="Device" :tier="device" compact />
      <StackedMeter v-if="host && flags.host" name="Host" :tier="host" compact />
    </section>
    <section v-if="groups.length" class="card rail-groups">
      <div v-for="group in groups" :key="group.title">
        <h3>{{ group.title }}</h3>
        <MetricList :rows="group.rows" />
      </div>
    </section>
    <section class="card">
      <div class="panel-heading">
        <h2>{{ d.inHistory ? 'Events' : 'Recent events' }}</h2>
        <button class="link" @click="d.tab = 'events'">View all →</button>
      </div>
      <div v-for="e in d.eventRows.slice(0, 5)" :key="e.seq" class="event-preview">
        <time>{{ formatClock(e.timestamp_unix_ms) }}</time>
        <b :class="levelTone(e.level)">{{ e.level }}</b>
        <span :title="e.message">{{ e.event }}</span>
      </div>
      <p v-if="!d.eventRows.length" class="empty">
        {{ d.eventPage.loading ? 'Loading events…' : 'No events recorded' }}
      </p>
    </section>
  </aside>
</template>
