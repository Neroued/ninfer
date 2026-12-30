<script setup lang="ts">
import { computed } from 'vue';
import { provideDashboardStore } from './state/store.js';
import TopBar from './components/TopBar.vue';
import BreadcrumbBar from './components/BreadcrumbBar.vue';
import SubTabBar from './components/SubTabBar.vue';
import RequestDrawer from './components/RequestDrawer.vue';
import ServeOverview from './views/ServeOverview.vue';
import ServeExecution from './views/ServeExecution.vue';
import ServeMemory from './views/ServeMemory.vue';
import RouterOverview from './views/RouterOverview.vue';
import RouterTopology from './views/RouterTopology.vue';
import RequestsView from './views/RequestsView.vue';
import EventsView from './views/EventsView.vue';

const d = provideDashboardStore();
const views = {
  execution: ServeExecution,
  memory: ServeMemory,
  topology: RouterTopology,
  requests: RequestsView,
  events: EventsView,
};
const view = computed(() =>
  d.tab === 'overview'
    ? d.activeScope === 'router'
      ? RouterOverview
      : ServeOverview
    : views[d.tab],
);
const available = computed(
  () => d.tab === 'requests' || d.tab === 'events' || d.info || d.snapshot,
);
</script>
<template>
  <TopBar />
  <div v-if="d.loading" class="empty" role="status">Loading dashboard…</div>
  <div v-else-if="d.bootError" class="empty" role="alert">
    {{ d.bootError }} <button @click="d.start">Retry</button>
  </div>
  <template v-else>
    <div v-if="d.warnings.length" class="banner alert" role="status">
      <div v-for="warning in d.warnings" :key="warning">{{ warning }}</div>
    </div>
    <BreadcrumbBar v-if="d.drilledWorkerId" />
    <SubTabBar />
    <main>
      <div v-if="d.historyLoading" class="empty card" role="status">Loading history…</div>
      <template v-else-if="available">
        <p class="notice" v-if="d.inHistory && !d.summary?.coveredMs">
          No metric samples in this range. Choose a different range or session.
        </p>
        <component :is="view" :key="d.targetId" />
      </template>
      <section v-else class="card empty" role="status">
        <h2>
          {{
            d.inHistory
              ? 'History unavailable'
              : d.mode === 'paused'
                ? 'Sampling paused'
                : 'Waiting for telemetry'
          }}
        </h2>
        <p v-if="!d.inHistory">
          No samples received for {{ d.drilledWorkerId || d.target?.name }} yet.
        </p>
        <button v-if="d.inHistory || d.mode === 'paused'" @click="d.setMode('live')">
          Resume live
        </button>
        <button v-else-if="!d.drilledWorkerId && d.sessions.length" @click="d.setMode('history')">
          Browse history
        </button>
      </section>
    </main>
    <RequestDrawer v-if="d.selectedRequest" />
  </template>
</template>
