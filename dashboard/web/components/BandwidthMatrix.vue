<script setup lang="ts">
import { computed } from 'vue';
import type { PdBandwidthEntry } from '../../shared/types.js';
import { number } from '../format.js';
const props = defineProps<{ links: PdBandwidthEntry[] }>();
const matrix = computed(() => {
  const sources = new Set<string>(),
    destinations = new Set<string>();
  const values = new Map<string, number>();
  let max = 0;
  for (const link of props.links) {
    const { src_instance_id: from, dst_instance_id: to, ewma_gbps: rate } = link;
    sources.add(from);
    destinations.add(to);
    values.set(from + '>' + to, rate);
    max = Math.max(rate, max);
  }
  const rows = [...sources].map((from) => ({
    from,
    cells: [...destinations].map((to) => {
      const value = values.get(from + '>' + to);
      const shade = value && max ? Math.round((20 * value) / max) : 0;
      return {
        to,
        value,
        background: 'color-mix(in srgb, var(--transfer) ' + shade + '%, var(--surface))',
      };
    }),
  }));
  return { destinations: [...destinations], rows };
});
</script>
<template>
  <section class="card flush">
    <div class="panel-heading">
      <h2>P/D bandwidth</h2>
      <small>EWMA · Gbit/s</small>
    </div>
    <div v-if="links.length" class="table-wrap">
      <table class="inventory">
        <thead>
          <tr>
            <th>Source ↓ / Destination →</th>
            <th v-for="to in matrix.destinations" :key="to">{{ to }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in matrix.rows" :key="row.from">
            <td>{{ row.from }}</td>
            <td v-for="c in row.cells" :key="c.to" :style="{ background: c.background }">
              {{ number(c.value, 3) }}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <p v-else class="empty">No transfer measurements</p>
  </section>
</template>
