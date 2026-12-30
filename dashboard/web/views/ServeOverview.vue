<script setup lang="ts">
import { useDashboardStore } from '../state/store.js';
import { features, heroMetrics } from '../metrics.js';
import HeroStrip from '../components/HeroStrip.vue';
import Timeline from '../components/Timeline.vue';
import RequestPreview from '../components/RequestPreview.vue';
import TelemetryRail from '../components/TelemetryRail.vue';
const d = useDashboardStore();
</script>
<template>
  <HeroStrip :items="heroMetrics(d)" />
  <div class="split">
    <div class="stack">
      <Timeline
        :ids="['throughput', 'cadence', features(d).host ? 'memory' : 'device', 'concurrency']"
      />
      <RequestPreview />
    </div>
    <TelemetryRail />
  </div>
</template>
