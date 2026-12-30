<script setup lang="ts">
import type { ObsEvent } from '../../shared/types.js';
import { formatClock, levelTone, timestamp, truncateId } from '../format.js';
defineProps<{ rows: ObsEvent[]; loading?: boolean; dates?: boolean }>();
defineEmits<{ filter: [key: 'request_id' | 'q', value: string] }>();
</script>
<template>
  <div class="events">
    <article v-for="e in rows" :key="e.seq">
      <div class="row">
        <time :title="timestamp(e.timestamp_unix_ms)">{{
          dates ? timestamp(e.timestamp_unix_ms) : formatClock(e.timestamp_unix_ms, true)
        }}</time>
        <span class="pill" :class="levelTone(e.level)">{{ e.level }}</span>
        <span class="muted">{{ e.component }}</span><b>{{ e.event }}</b>
        <button
          v-if="e.request_id"
          class="chip mono"
          @click="$emit('filter', 'request_id', String(e.request_id))"
        >
          #{{ e.request_id }}
        </button>
        <button
          v-if="e.trace_id"
          class="chip mono"
          :title="e.trace_id"
          @click="$emit('filter', 'q', e.trace_id)"
        >
          Trace {{ truncateId(e.trace_id) }}
        </button>
      </div>
      <p>{{ e.message }}</p>
      <details v-if="e.fields && Object.keys(e.fields).length">
        <summary>Fields · {{ Object.keys(e.fields).length }}</summary>
        <pre>{{ JSON.stringify(e.fields, null, 2) }}</pre>
      </details>
    </article>
    <div v-if="!rows.length" class="empty">
      {{ loading ? 'Loading events…' : 'No matching events' }}
    </div>
  </div>
</template>
