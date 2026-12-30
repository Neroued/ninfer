<script setup lang="ts">
import type { Metric } from '../metrics.js';
defineProps<{ rows: Metric[] }>();
</script>
<template>
  <dl class="metrics">
    <div v-for="[name, value, tone] in rows" :key="name">
      <dt>{{ name }}</dt>
      <dd :class="tone">{{ value }}</dd>
    </div>
  </dl>
</template>
