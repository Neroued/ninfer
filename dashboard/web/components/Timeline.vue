<script setup lang="ts">
import TimeSeries from './TimeSeries.vue';
import { useDashboardStore } from '../state/store.js';
import { panels, type PanelId } from '../charts/series.js';
defineProps<{ ids: PanelId[] }>();
const d = useDashboardStore();
</script>
<template>
  <section class="timeline" aria-label="Timeline">
    <div class="section-heading">
      <h2>Timeline</h2>
      <small>{{
        d.drilledWorkerId
          ? 'Rolling window · up to 120 samples'
          : 'Drag across a plot to inspect history'
      }}</small>
    </div>
    <div class="chart-grid">
      <TimeSeries
        v-for="id in ids"
        :key="id"
        :panel="panels[id]"
        :points="id === 'peak' ? d.peakPoints : d.points"
        :zoomable="!d.drilledWorkerId"
        :range="d.drilledWorkerId ? null : d.range"
        @zoom="d.zoom"
      />
    </div>
  </section>
</template>
