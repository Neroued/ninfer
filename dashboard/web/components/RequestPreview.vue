<script setup lang="ts">
import { useDashboardStore } from '../state/store.js';
import RequestTable from './RequestTable.vue';
const d = useDashboardStore();
</script>
<template>
  <section class="card flush">
    <div class="panel-heading">
      <h2>{{ d.inHistory ? 'Requests in range' : 'Active & recent requests' }}</h2>
      <button class="link" @click="d.tab = 'requests'">View all →</button>
    </div>
    <RequestTable
      :rows="d.requests.slice(0, 10)"
      :loading="d.requestPage.loading"
      compact
      @select="d.openRequest"
    />
  </section>
</template>
