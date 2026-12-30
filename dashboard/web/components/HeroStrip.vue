<script setup lang="ts">
import type { HeroMetric } from '../metrics.js';
defineProps<{ items: HeroMetric[] }>();
</script>
<template>
  <section class="hero" aria-label="Headline metrics">
    <div v-for="m in items" :key="m.label">
      <h2 class="eyebrow">{{ m.label }}</h2>
      <div class="reading" :class="m.tone">
        {{ m.value }} <small v-if="m.unit">{{ m.unit }}</small>
      </div>
      <p>{{ m.caption }}</p>
    </div>
  </section>
</template>
