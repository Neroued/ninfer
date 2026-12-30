<script setup lang="ts">
import { useDashboardStore } from '../state/store.js';
import { label } from '../format.js';
import RequestTable from '../components/RequestTable.vue';
const d = useDashboardStore();
const f = d.requestFilters;
const states = [
  'active',
  'recent',
  'queued',
  'promoting',
  'preparing_vision',
  'prefilling',
  'waiting_import',
  'decoding',
  'completed',
  'cancelled',
  'rejected',
  'failed',
];
</script>
<template>
  <section class="card flush">
    <div class="panel-heading">
      <h2>
        Requests <small>{{ d.requests.length }} shown</small>
      </h2>
      <span class="pill" v-if="d.target?.requestHistoryMode === 'errors_and_slow'"
        >History mode: errors &amp; slow ≥ {{ d.target.slowRequestMs }} ms</span
      >
      <span class="pill" v-if="d.target?.requestHistoryMode === 'off'"
        >History disabled — live view only</span
      >
    </div>
    <div class="filters">
      <select v-model="f.state" aria-label="Request state">
        <option value="">All states</option>
        <option v-for="state in states" :key="state" :value="state">{{ label(state) }}</option>
      </select>
      <select v-model="f.ingress" aria-label="Ingress">
        <option value="">All ingress</option>
        <option
          v-for="ingress in ['direct', 'mux_prefill', 'mux_decode', 'mux_unified', 'router']"
          :key="ingress"
        >
          {{ ingress }}
        </option>
      </select>
      <input
        v-model.trim="f.route_mode"
        placeholder="Route mode"
        aria-label="Route mode"
        list="routes"
      />
      <datalist id="routes">
        <option value="direct" />
        <option value="pd" />
        <option value="local" />
      </datalist>
      <input v-model.trim="f.model" placeholder="Model" aria-label="Model" />
      <input v-model.trim="f.api" placeholder="API" aria-label="API" />
      <template v-if="d.activeScope === 'router'">
        <input v-model.trim="f.worker" placeholder="Worker" aria-label="Worker" list="workers" />
        <datalist id="workers">
          <option v-for="w in d.routerInfo?.workers" :key="w.instance_id">
            {{ w.instance_id }}
          </option>
        </datalist>
      </template>
      <input
        v-model.trim="f.q"
        type="search"
        placeholder="Search requests"
        aria-label="Search requests"
      />
      <button @click="d.clearRequests">Clear</button>
    </div>
    <RequestTable :rows="d.requests" :loading="d.requestPage.loading" @select="d.openRequest" />
    <div class="more" v-if="d.inHistory && (d.requestPage.next || d.requestPage.error)">
      <button @click="d.requestPage.load" :disabled="d.requestPage.loading">
        {{ d.requestPage.error ? 'Retry' : 'Load more' }}
      </button>
    </div>
  </section>
</template>
