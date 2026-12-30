<script setup lang="ts">
import { computed } from 'vue';
import { useDashboardStore } from '../state/store.js';
import { features, hostMetrics, memoryTier } from '../metrics.js';
import StackedMeter from '../components/StackedMeter.vue';
import MetricList from '../components/MetricList.vue';
import ShardMatrix from '../components/ShardMatrix.vue';
import StartupInventory from '../components/StartupInventory.vue';
import Timeline from '../components/Timeline.vue';
const d = useDashboardStore();
const device = computed(() => memoryTier(d, 'device'));
const host = computed(() => memoryTier(d, 'host'));
const flags = computed(() => features(d));
</script>
<template>
  <div class="stack">
    <div class="pair">
      <StackedMeter v-if="device" class="card" name="Device" :tier="device" />
      <StackedMeter v-if="host" class="card" name="Host" :tier="host" />
    </div>
    <Timeline :ids="[flags.host ? 'memory' : 'device']" />
    <ShardMatrix v-if="d.serve?.context.shards?.length" :shards="d.serve.context.shards" />
    <p v-else class="hint">
      {{
        d.inHistory
          ? 'Track residency is available in live snapshots.'
          : 'No shard inventory reported.'
      }}
    </p>
    <section v-if="flags.host" class="card">
      <h2>Host cache & pacer</h2>
      <MetricList :rows="hostMetrics(d)" />
    </section>
    <StartupInventory v-if="d.serveInfo" :info="d.serveInfo" />
  </div>
</template>
