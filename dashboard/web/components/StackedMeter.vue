<script setup lang="ts">
import { computed } from 'vue';
import type { ContextTierSnapshot } from '../../shared/types.js';
import {
  formatBytes,
  formatInt,
  formatPct,
  formatTokens,
  pressureTone,
  widthPct,
} from '../format.js';
import type { Metric } from '../metrics.js';
import MetricList from './MetricList.vue';

const props = defineProps<{ name: string; tier: ContextTierSnapshot; compact?: boolean }>();
const parts = computed(() => {
  const t = props.tier;
  // Live already includes pinned, evictable and quarantined payloads.
  const active = Math.max(
    0,
    t.live_bytes - t.pinned_bytes - t.evictable_bytes - t.quarantined_bytes,
  );
  return [
    { label: 'Pinned', bytes: t.pinned_bytes, tone: props.name === 'Host' ? 'transfer' : 'decode' },
    { label: 'Active', bytes: active, tone: 'ink' },
    { label: 'Evictable', bytes: t.evictable_bytes, tone: 'ok' },
    { label: 'Retiring', bytes: t.retiring_bytes, tone: 'prefill' },
    { label: 'Quarantined', bytes: t.quarantined_bytes, tone: 'alert' },
    {
      label: 'Free',
      bytes: Math.max(0, t.usable_bytes - t.live_bytes - t.retiring_bytes),
      tone: 'grid',
    },
  ];
});
const rows = computed<Metric[]>(() => {
  const t = props.tier;
  return [
    ['Usable', formatBytes(t.usable_bytes)],
    ['Live', formatBytes(t.live_bytes)],
    ...parts.value.map(({ label, bytes }): Metric => [label, formatBytes(bytes)]),
    ['Available', formatBytes(t.avail_bytes)],
    ['Available tokens', formatTokens(t.avail_tokens)],
    ['Waterline gap', formatBytes(t.waterline_gap_bytes)],
    ['Bottleneck replica', formatInt(t.bottleneck_replica_id)],
    ['Lifetime peak pressure', formatPct(t.lifetime_max_pressure_ratio)],
    ['Total', formatBytes(t.total_bytes)],
  ];
});
</script>
<template>
  <section class="meter" :class="{ compact }">
    <div class="panel-heading">
      <h3>{{ name }}</h3>
      <span class="mono"
        >{{ formatBytes(tier.live_bytes) }} / {{ formatBytes(tier.usable_bytes) }}</span
      >
    </div>
    <div class="ratio-row">
      <span title="Non-evictable pressure against usable capacity"
        >{{ compact ? 'Pressure' : 'Pressure ratio' }}
        <b :class="pressureTone(tier.pressure_ratio)">{{ formatPct(tier.pressure_ratio) }}</b></span
      >
      <span title="Resident live bytes against usable capacity"
        >{{ compact ? 'Occupancy' : 'Occupancy ratio' }}
        <b>{{ formatPct(tier.occupancy_ratio) }}</b></span
      >
    </div>
    <div class="meter-track">
      <span
        v-for="part in parts"
        :key="part.label"
        :title="part.label + ' · ' + formatBytes(part.bytes)"
        :style="{
          width: widthPct(part.bytes, tier.usable_bytes),
          background: 'var(--' + part.tone + ')',
        }"
      />
      <i
        class="marker"
        :title="'Lifetime peak pressure · ' + formatPct(tier.lifetime_max_pressure_ratio)"
        :style="{ left: widthPct(tier.lifetime_max_pressure_ratio) }"
      />
    </div>
    <template v-if="!compact">
      <div class="swatches">
        <span v-for="part in parts" :key="part.label"
          ><i :style="{ background: 'var(--' + part.tone + ')' }" />{{ part.label }}</span
        >
      </div>
      <MetricList :rows="rows" />
    </template>
  </section>
</template>
