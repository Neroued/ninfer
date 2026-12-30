<script setup lang="ts">
import { computed } from 'vue';
import type { ServeInfo, RankInventory, RankCoordinates } from '../../shared/types.js';
import { formatBytes, formatMs, widthPct } from '../format.js';
const props = defineProps<{ info: ServeInfo }>();
const memory: Record<keyof RankInventory['memory'], string> = {
  device_total_bytes: 'Device total',
  device_ceiling_bytes: 'Ceiling',
  device_weights_bytes: 'Weights',
  device_expert_cache_bytes: 'Expert cache',
  device_workspace_bytes: 'Workspace',
  device_aux_bytes: 'Auxiliary',
  device_vision_pool_bytes: 'Vision pool',
  device_comm_retained_bytes: 'Comm retained',
  device_arena_bytes: 'Device arena',
  device_warmup_growth_bytes: 'Warmup growth',
  device_free_post_boot_bytes: 'Device free',
  host_total_bytes: 'Host total',
  host_arena_bytes: 'Host arena',
  host_pinned_bytes: 'Host pinned',
  host_free_post_boot_bytes: 'Host free',
};
function coordinates(coords: RankCoordinates) {
  return Object.entries(coords)
    .map(([key, value]) => key + ' ' + value)
    .join(' · ');
}
const waterfall = computed(() => {
  const t = props.info.startup_timings_ms;
  const warm = t.fabric_probe + t.model_load_rank0;
  return [
    { name: 'Fabric probe', at: 0, value: t.fabric_probe },
    { name: 'Model load', at: t.fabric_probe, value: t.model_load_rank0 },
    { name: 'Warmup', at: warm, value: t.warmup_total_rank0 },
    { name: 'Prefill', at: warm, value: t.warmup_prefill_rank0, child: true },
    {
      name: 'Graphs',
      at: warm + t.warmup_prefill_rank0,
      value: t.warmup_graphs_rank0,
      child: true,
    },
    {
      name: 'Vision',
      at: warm + t.warmup_prefill_rank0 + t.warmup_graphs_rank0,
      value: t.warmup_vision_rank0,
      child: true,
    },
  ];
});
</script>
<template>
  <section class="card flush">
    <div class="panel-heading">
      <h2>Startup inventory</h2>
      <small>All ranks · {{ info.ranks.length }}</small>
    </div>
    <div class="table-wrap">
      <table class="inventory">
        <thead>
          <tr>
            <th>Rank</th>
            <th>Local rank</th>
            <th>Node</th>
            <th>Host</th>
            <th>GPU</th>
            <th>Compute capability</th>
            <th>PCIe</th>
            <th>NUMA</th>
            <th>Unified memory</th>
            <th>RDMA HCAs</th>
            <th>Comm backend</th>
            <th>Coordinates</th>
            <th v-for="title in memory" :key="title">{{ title }}</th>
            <th>Graphs</th>
            <th>Model load</th>
            <th>Warmup</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in info.ranks" :key="r.rank">
            <td>{{ r.rank }}</td>
            <td>{{ r.local_rank }}</td>
            <td>{{ r.node_id }}</td>
            <td>{{ r.hostname }}</td>
            <td>{{ r.device_id }} · {{ r.device_name }}</td>
            <td>{{ r.compute_capability || '—' }}</td>
            <td>{{ r.pci_bus_id || '—' }}</td>
            <td>{{ r.numa_node }}</td>
            <td>{{ r.unified_memory ? 'Yes' : 'No' }}</td>
            <td>{{ r.rdma_hca_count }}</td>
            <td>{{ r.comm_backend || '—' }}</td>
            <td>{{ coordinates(r.coords) }}</td>
            <td v-for="(_, k) in memory" :key="k">{{ formatBytes(r.memory[k]) }}</td>
            <td>{{ r.warmup_graphs_captured }}</td>
            <td>{{ formatMs(r.model_load_ms) }}</td>
            <td>{{ formatMs(r.warmup_total_ms) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
  <section class="card">
    <div class="panel-heading">
      <h2>Startup timings</h2>
      <span class="mono">Total boot · {{ formatMs(info.startup_timings_ms.total_boot) }}</span>
    </div>
    <p class="hint">Rank 0 durations · stages stacked in sequence, with warmup details below</p>
    <div
      v-for="step in waterfall"
      :key="step.name"
      class="boot-step"
      :class="{ child: step.child }"
    >
      <span>{{ step.name }}</span>
      <div class="track">
        <i
          :style="{
            marginLeft: widthPct(step.at, info.startup_timings_ms.total_boot),
            width: widthPct(step.value, info.startup_timings_ms.total_boot),
          }"
        />
      </div>
      <b>{{ formatMs(step.value) }}</b>
    </div>
  </section>
</template>
