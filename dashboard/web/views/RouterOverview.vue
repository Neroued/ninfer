<script setup lang="ts">
import { computed } from 'vue';
import { useDashboardStore } from '../state/store.js';
import { features, heroMetrics, pools, workerOk, workerStatus, workers } from '../metrics.js';
import { label } from '../format.js';
import HeroStrip from '../components/HeroStrip.vue';
import Timeline from '../components/Timeline.vue';
import TelemetryRail from '../components/TelemetryRail.vue';
import RequestPreview from '../components/RequestPreview.vue';
const d = useDashboardStore();
const groups = computed(() => {
  const list = workers(d);
  return pools
    .map((role) => ({ role, items: list.filter((w) => w.role === role) }))
    .filter((g) => g.items.length);
});
</script>
<template>
  <HeroStrip :items="heroMetrics(d)" />
  <div class="split">
    <div class="stack">
      <Timeline
        :ids="
          features(d).pd
            ? ['clusterThroughput', 'clusterConcurrency', 'peak', 'transfer']
            : ['clusterThroughput', 'clusterConcurrency', 'peak']
        "
      />
      <section class="card">
        <div class="panel-heading">
          <h2>Worker pools</h2>
          <button class="link" @click="d.tab = 'topology'">Topology →</button>
        </div>
        <div class="pool row" v-for="group in groups" :key="group.role">
          <b>{{ label(group.role) }} · {{ group.items.length }}</b>
          <button
            v-for="w in group.items.slice(0, 8)"
            :key="w.id"
            :title="workerStatus(w)"
            class="chip mono"
            :disabled="!w.connected || d.inHistory"
            @click="d.enterWorker(w.id)"
          >
            <i class="dot" :class="workerOk(w) ? 'ok' : 'alert'" />{{ w.id }}
          </button>
          <button v-if="group.items.length > 8" class="link" @click="d.tab = 'topology'">
            +{{ group.items.length - 8 }} more
          </button>
        </div>
        <p v-if="!groups.length" class="empty">No workers configured</p>
      </section>
      <RequestPreview />
    </div>
    <TelemetryRail />
  </div>
</template>
