<script setup lang="ts">
import { computed } from 'vue';
import type { speculative } from '../execution.js';
import type { Metric } from '../metrics.js';
import { formatInt, formatPct, number, widthPct } from '../format.js';
import MetricList from './MetricList.vue';
const props = defineProps<{ stats: ReturnType<typeof speculative> }>();
const rows = computed<Metric[]>(() => [
  ['Acceptance', formatPct(props.stats.acceptance_rate), 'ok'],
  ['Tokens / round', number(props.stats.tokens_per_round)],
  ['Drafts proposed', formatInt(props.stats.drafts_proposed)],
  ['Drafts accepted', formatInt(props.stats.drafts_accepted)],
  ['Fallback steps', formatInt(props.stats.fallback_steps)],
]);
</script>
<template>
  <section class="card">
    <h2>Speculative decoding</h2>
    <MetricList :rows="rows" />
    <div v-for="p in stats.per_position" :key="p.position" class="position">
      <span>Pos {{ p.position }}</span>
      <div class="track"><i :style="{ width: widthPct(p.acceptance_rate) }" /></div>
      <b>{{ formatPct(p.acceptance_rate) }}</b>
      <span>{{ formatInt(p.accepted) }} / {{ formatInt(p.attempted) }}</span>
    </div>
  </section>
</template>
