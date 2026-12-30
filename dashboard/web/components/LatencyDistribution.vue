<script setup lang="ts">
import { computed } from 'vue';
import { latencyFamilies, type Distributions, type LatencyFamily } from '../../shared/types.js';
import { formatInt, formatMs, number } from '../format.js';
const props = defineProps<{ data: Distributions; pd: boolean; window: string }>();
const families: Record<LatencyFamily, string> = {
  ttft: 'TTFT',
  tpot: 'TPOT',
  e2e: 'E2E',
  queue: 'Queue',
  pdTransfer: 'P/D transfer',
};
const columns = ['p50', 'p90', 'p95', 'p99', 'mean'] as const;
const rows = computed(() =>
  latencyFamilies
    .filter((k) => k !== 'pdTransfer' || props.pd || props.data[k].count > 0)
    .map((k) => {
      const row = props.data[k],
        peak = Math.max(1, ...row.bins);
      const bars = row.bins.map((bin, i) => ({
        height: Math.round((bin / peak) * 20),
        count: bin,
        title:
          (i === row.bounds.length
            ? '> ' + formatMs(row.bounds[i - 1])
            : formatMs(row.bounds[i - 1] ?? 0) + ' – ' + formatMs(row.bounds[i])) +
          ' · ' +
          formatInt(bin),
      }));
      return { key: k, row, bars };
    }),
);
</script>
<template>
  <section class="card latency">
    <div class="panel-heading">
      <h2>Latency</h2>
      <small>{{ window }} · ms</small>
    </div>
    <div v-for="{ key, row, bars } in rows" :key="key" class="distribution">
      <div class="row">
        <h3>{{ families[key] }}</h3>
        <svg
          :class="key === 'pdTransfer' ? 'transfer' : key === 'ttft' ? 'prefill' : 'decode'"
          :viewBox="'0 0 ' + bars.length * 7 + ' 21'"
          preserveAspectRatio="none"
          role="img"
          :aria-label="families[key] + ' histogram'"
        >
          <g v-for="(b, i) in bars" :key="i">
            <title>{{ b.title }}</title>
            <rect :x="i * 7" y="0" width="6" height="21" fill="transparent" />
            <rect
              :x="i * 7"
              :y="21 - (b.height || 1)"
              width="6"
              :height="b.height || 1"
              :fill="b.count ? 'currentColor' : 'var(--rule)'"
            />
          </g>
        </svg>
        <small class="mono">n {{ formatInt(row.count) }}</small>
      </div>
      <dl class="quantiles">
        <div v-for="key in columns" :key="key">
          <dt>{{ key }}</dt>
          <dd :title="formatMs(row[key])">
            {{ number(row[key], (row[key] ?? 0) >= 1000 ? 0 : 2) }}
          </dd>
        </div>
      </dl>
    </div>
  </section>
</template>
