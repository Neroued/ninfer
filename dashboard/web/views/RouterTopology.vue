<script setup lang="ts">
import { computed, ref } from 'vue';
import { useDashboardStore } from '../state/store.js';
import {
  pools,
  workers,
  workerStatus,
  workerOk,
  routingMetrics,
  features,
  type Metric,
} from '../metrics.js';
import { formatInt, formatMs, formatPct, formatTopology, label, measure } from '../format.js';
import MetricList from '../components/MetricList.vue';
import WorkerCard from '../components/WorkerCard.vue';
import BandwidthMatrix from '../components/BandwidthMatrix.vue';
const d = useDashboardStore();
const query = ref(''),
  role = ref('');
const preference = ref<'cards' | 'table'>();
const list = computed(() => workers(d));
const view = computed(() => preference.value ?? (list.value.length > 12 ? 'table' : 'cards'));
const groups = computed(() => {
  const match = list.value.filter(
    (w) =>
      (!role.value || w.role === role.value) &&
      [w.id, w.model, w.info?.hardware.device_name, w.info?.host]
        .join(' ')
        .toLowerCase()
        .includes(query.value.toLowerCase()),
  );
  return [...pools, 'offline']
    .map((group) => ({
      name: group === 'offline' ? 'Offline / disconnected' : label(group),
      items: match.filter((w) => (w.connected ? w.role : 'offline') === group),
    }))
    .filter((g) => g.items.length);
});
const links = computed(() => {
  if (!d.inHistory) return d.router?.pd_bandwidth_matrix ?? [];
  return Object.entries(d.summary?.gauges ?? {})
    .filter(([key]) => key.startsWith('pd.link.'))
    .map(([key, gauge]) => {
      const [src_instance_id, dst_instance_id] = key.slice('pd.link.'.length).split('>');
      return { src_instance_id, dst_instance_id, ewma_gbps: gauge[4] };
    });
});
const config = computed<Metric[]>(() => {
  const c = d.routerInfo?.config;
  return [
    ['Frontend threads', formatInt(c?.frontend_threads)],
    ['Mux connections / peer', formatInt(c?.mux_connections_per_peer)],
    ['Max pending admissions', formatInt(c?.max_pending_admissions)],
    ['Admission timeout', formatMs(c?.admission_queue_timeout_ms)],
    ['Prefill timeout', formatMs(c?.prefill_timeout_ms)],
    ['Import timeout', formatMs(c?.import_timeout_ms)],
    ['Inter-token timeout', formatMs(c?.inter_token_timeout_ms)],
  ];
});
</script>
<template>
  <div class="stack">
    <div class="section-heading">
      <h2>
        Workers <small>{{ list.length }} total</small>
      </h2>
      <div class="row">
        <input
          v-model.trim="query"
          type="search"
          placeholder="Search workers"
          aria-label="Search workers"
        />
        <select aria-label="Pool role" v-model="role">
          <option value="">All roles</option>
          <option v-for="p in pools" :key="p" :value="p">{{ label(p) }}</option>
        </select>
        <div class="segmented">
          <button :aria-pressed="view === 'cards'" @click="preference = 'cards'">Cards</button>
          <button :aria-pressed="view === 'table'" @click="preference = 'table'">Table</button>
        </div>
      </div>
    </div>
    <p v-if="d.inHistory" class="hint">
      Last recorded worker readings · resume Live to inspect a worker
    </p>
    <p v-if="!groups.length" class="empty">No matching workers</p>
    <section v-for="group in groups" :key="group.name" class="pool-group">
      <h3 class="eyebrow">{{ group.name }} · {{ group.items.length }}</h3>
      <div v-if="view === 'cards'" class="worker-grid">
        <WorkerCard
          v-for="w in group.items"
          :key="w.id"
          :worker="w"
          :inspectable="w.connected && !d.inHistory"
          @inspect="d.enterWorker"
        />
      </div>
      <div v-else class="table-wrap card flush">
        <table>
          <thead>
            <tr>
              <th>Worker</th>
              <th>Role</th>
              <th>Status</th>
              <th>Hardware</th>
              <th>Topology</th>
              <th>Active</th>
              <th>Queued</th>
              <th>Prefill</th>
              <th>Decode</th>
              <th>Step</th>
              <th>Mux RTT</th>
              <th>Graph hit</th>
              <th>Pressure</th>
              <th>Occupancy</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="w in group.items"
              :key="w.id"
              :class="{ 'action-row': w.connected && !d.inHistory }"
              @click="w.connected && !d.inHistory && d.enterWorker(w.id)"
            >
              <td>
                <button
                  class="link"
                  :disabled="!w.connected || d.inHistory"
                  @click.stop="d.enterWorker(w.id)"
                >
                  {{ w.id }}
                </button>
              </td>
              <td>{{ w.role }}</td>
              <td :class="workerOk(w) ? 'ok' : 'alert'">{{ workerStatus(w) }}</td>
              <td>{{ w.info?.hardware.device_name || '—' }}</td>
              <td>{{ formatTopology(w.info?.topology) }}</td>
              <td>{{ formatInt(w.live?.active_requests) }}</td>
              <td>{{ formatInt(w.live?.queued_requests) }}</td>
              <td>{{ formatInt(w.live?.prefilling_requests) }}</td>
              <td>{{ formatInt(w.live?.decoding_requests) }}</td>
              <td>{{ formatMs(w.live?.decode_step_ms) }}</td>
              <td>{{ measure(w.live?.mux_rtt_us, 'µs') }}</td>
              <td>{{ formatPct(w.live?.graph_hit_rate) }}</td>
              <td>{{ formatPct(w.live?.pressure_ratio) }}</td>
              <td>{{ formatPct(w.live?.occupancy_ratio) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
    <BandwidthMatrix v-if="links.length || features(d).pd" :links="links" />
    <div class="pair">
      <section class="card">
        <h2>Routing & prefix index</h2>
        <MetricList :rows="routingMetrics(d)" />
      </section>
      <section class="card">
        <h2>Router configuration</h2>
        <MetricList :rows="config" />
      </section>
    </div>
  </div>
</template>
