<script setup lang="ts">
import { useDashboardStore } from '../state/store.js';
import { label } from '../format.js';
import EventStream from '../components/EventStream.vue';
const d = useDashboardStore();
const f = d.eventFilters;
</script>
<template>
  <section class="card flush">
    <div class="panel-heading">
      <h2>
        Events <small>{{ d.eventRows.length }} shown</small>
      </h2>
      <span class="pill">{{ label(d.mode) }}</span>
    </div>
    <div class="filters">
      <select v-model="f.level" aria-label="Level">
        <option value="">All levels</option>
        <option v-for="level in ['error', 'warn', 'info', 'debug']" :key="level">
          {{ level }}
        </option>
      </select>
      <input v-model.trim="f.component" placeholder="Component" aria-label="Component" />
      <input
        :value="f.request_id"
        inputmode="numeric"
        placeholder="Request ID"
        aria-label="Request ID"
        @input="f.request_id = ($event.target as HTMLInputElement).value.replace(/\D/g, '')"
      />
      <input
        v-model.trim="f.q"
        type="search"
        placeholder="Search events"
        aria-label="Search events"
      />
      <button @click="d.clearEvents">Clear</button>
    </div>
    <EventStream
      :rows="d.eventRows"
      :dates="d.inHistory"
      :loading="d.eventPage.loading"
      @filter="d.findEvents"
    />
    <div class="more" v-if="d.inHistory && (d.eventPage.next || d.eventPage.error)">
      <button @click="d.eventPage.load" :disabled="d.eventPage.loading">
        {{ d.eventPage.error ? 'Retry' : 'Load more' }}
      </button>
    </div>
  </section>
</template>
