<script setup lang="ts">
import type { RequestRecord } from '../../shared/types.js';
import {
  formatClock,
  formatInt,
  formatMs,
  label,
  number,
  phaseTone,
  timestamp,
  truncateId,
} from '../format.js';
defineProps<{ rows: RequestRecord[]; compact?: boolean; loading?: boolean }>();
defineEmits<{ select: [request: RequestRecord] }>();
const phases = ['queue', 'prefill', 'pd_transfer', 'decode'] as const;
const tone = { queue: 'muted', prefill: 'prefill', pd_transfer: 'transfer', decode: 'decode' };
</script>
<template>
  <div class="table-wrap">
    <table class="request-table" :class="{ compact }">
      <thead>
        <tr>
          <th>Request</th>
          <th>Phase</th>
          <th v-if="!compact">Model · API</th>
          <th>Ingress / route</th>
          <th>Prompt<small>cached / computed</small></th>
          <th>Output<small>incl. reasoning</small></th>
          <th>TTFT <small>ms</small></th>
          <th>TPOT <small>ms</small></th>
          <th>E2E <small>ms</small></th>
          <th class="waterfall-cell">Phases</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="r in rows" :key="r.request_id" class="action-row" @click="$emit('select', r)">
          <td>
            <button class="link mono" @click.stop="$emit('select', r)">#{{ r.request_id }}</button
            ><small :title="timestamp(r.started_unix_ms)">{{
              formatClock(r.started_unix_ms)
            }}</small>
          </td>
          <td>
            <span class="pill" :class="phaseTone(r.phase)">{{ label(r.phase) }}</span>
          </td>
          <td v-if="!compact" :title="r.model">
            {{ truncateId(r.model) }}<small>{{ r.api }}</small>
          </td>
          <td>
            {{ r.ingress }}<small>{{ r.route_mode || '—' }}</small>
          </td>
          <td>
            {{ formatInt(r.prompt_tokens)
            }}<small
              >{{ formatInt(r.cached_prompt_tokens) }} /
              {{ formatInt(r.computed_prefill_tokens) }}</small
            >
          </td>
          <td>
            {{ formatInt(r.completion_tokens) }}
            <small>{{ r.reasoning_tokens ? 'incl. ' + formatInt(r.reasoning_tokens) : '—' }}</small>
          </td>
          <td>{{ number(r.timings_ms.ttft) }}</td>
          <td>{{ number(r.timings_ms.tpot) }}</td>
          <td>{{ number(r.timings_ms.e2e) }}</td>
          <td>
            <div class="waterfall">
              <span
                v-for="key in phases"
                :key="key"
                :title="label(key) + ' · ' + formatMs(r.timings_ms[key])"
                :style="{ flexGrow: r.timings_ms[key], background: 'var(--' + tone[key] + ')' }"
              />
            </div>
          </td>
        </tr>
      </tbody>
    </table>
    <div v-if="!rows.length" class="empty">
      {{ loading ? 'Loading requests…' : 'No matching requests' }}
    </div>
  </div>
  <div class="swatches table-key">
    <span v-for="key in phases" :key="key"
      ><i :class="tone[key]" />{{ key === 'pd_transfer' ? 'P/D transfer' : label(key) }}</span
    >
  </div>
</template>
