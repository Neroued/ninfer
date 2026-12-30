<script setup lang="ts">
import { computed, ref } from 'vue';
import { useTheme } from '../theme.js';
import { useDashboardStore, ranges, type Mode } from '../state/store.js';
import { formatDateTimeLocal, formatTopology, label, timestamp, truncateId } from '../format.js';

const d = useDashboardStore();
const { themes, selected, chooseTheme } = useTheme();
const modes: Mode[] = ['live', 'paused', 'history'];
const value = (e: Event) => (e.target as HTMLSelectElement).value;
const model = computed(
  () =>
    d.serveInfo?.model.model_id ||
    d.routerInfo?.configured_model_id ||
    d.routerInfo?.models.map((m) => m.id).join(', '),
);
const healthy = computed(
  () => d.target?.connected && (d.serve?.instance.healthy ?? d.router?.instance.ready ?? true),
);
const rangePicker = ref<HTMLDialogElement>();
const from = ref(''),
  to = ref('');
function openRange() {
  from.value = formatDateTimeLocal(d.range?.from ?? Date.now() - ranges[d.preset]);
  to.value = formatDateTimeLocal(d.range?.to ?? Date.now());
  rangePicker.value?.showModal();
}
function applyRange() {
  d.zoom(Date.parse(from.value), Date.parse(to.value));
  rangePicker.value?.close();
}
</script>
<template>
  <header class="topbar">
    <div class="identity">
      <div class="brand">
        <svg width="29" height="26" viewBox="0 0 29 26" fill="none" aria-hidden="true">
          <path stroke="var(--decode)" stroke-width="3.2" d="M2 22V5l12 16V4M20 4v18M26 4v11" />
          <path stroke="var(--prefill)" stroke-width="3.2" d="M26 18v4" />
        </svg>
        NInfer
      </div>
      <template v-if="d.target">
        <select
          v-if="d.showTargetSwitcher"
          aria-label="Target"
          :value="d.targetId"
          @change="d.selectTarget(value($event))"
        >
          <option v-for="target in d.targets" :key="target.id" :value="target.id">
            {{ target.connected ? '●' : '○' }} {{ target.name }}
          </option>
        </select>
        <span class="service pill" :title="healthy ? 'Connected' : 'Unavailable'"
          ><i class="dot" :class="healthy ? 'ok' : 'alert'" />{{ label(d.activeScope) }}</span
        >
        <span v-if="model" class="model" :title="model">{{ truncateId(model, 36) }}</span>
        <span v-if="d.serveInfo" class="topology mono">{{
          formatTopology(d.serveInfo.topology)
        }}</span>
        <span v-else-if="d.routerInfo" class="topology mono"
          >{{ d.routerInfo.workers.length }} workers</span
        >
      </template>
    </div>
    <div class="controls">
      <div v-if="d.target" class="segmented" aria-label="Mode">
        <button
          v-for="m in modes"
          :key="m"
          :aria-pressed="d.mode === m"
          :disabled="
            (m === 'history' && (!!d.drilledWorkerId || (!d.session && !d.sessions.length))) ||
            (m === 'paused' && d.inHistory)
          "
          @click="d.setMode(m)"
        >
          <i v-if="m === 'live'" class="dot" :class="{ ok: d.mode === 'live' }" />{{ label(m) }}
        </button>
      </div>
      <template v-if="!d.drilledWorkerId && d.target">
        <select
          v-if="d.sessions.length > 1 || d.inHistory"
          aria-label="Session"
          class="session-select"
          :value="d.session"
          @change="d.selectSession(value($event))"
        >
          <option v-for="s in d.sessions" :key="s.sessionId" :value="s.sessionId">
            {{ timestamp(s.firstSeen) }} · {{ s.modelLabel || s.service }}
          </option>
        </select>
        <div class="segmented range">
          <button
            v-for="(_, id) in ranges"
            :key="id"
            :disabled="d.mode === 'paused'"
            :aria-pressed="!d.custom && d.preset === id"
            @click="d.setPreset(id)"
          >
            {{ id }}
          </button>
          <button
            title="Custom date and time range"
            aria-label="Custom range"
            :aria-pressed="d.custom"
            :disabled="!d.session"
            @click="openRange"
          >
            <svg
              width="14"
              height="14"
              viewBox="0 0 16 16"
              fill="none"
              stroke="currentColor"
              aria-hidden="true"
            >
              <rect x="1.5" y="3" width="13" height="11" rx="1" />
              <path d="M1 6h14M5 1v4M11 1v4M5 9h2M9 9h2M5 11h2" />
            </svg>
          </button>
        </div>
      </template>
      <label class="theme-select">
        <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
          <circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" />
          <path d="M8 1.5a6.5 6.5 0 0 1 0 13Z" fill="currentColor" />
        </svg>
        <select aria-label="Theme" :value="selected" @change="chooseTheme(value($event))">
          <option v-for="theme in themes" :key="theme.id" :value="theme.id">
            {{ theme.name }}
          </option>
        </select>
      </label>
    </div>
    <dialog ref="rangePicker" class="range-dialog">
      <form @submit.prevent="applyRange" class="stack">
        <h2>Custom range · local time</h2>
        <label>From <input type="datetime-local" step="1" required v-model="from" /></label>
        <label>To <input type="datetime-local" step="1" required v-model="to" /></label>
        <div class="row end">
          <button type="button" @click="rangePicker?.close()">Cancel</button>
          <button
            class="primary"
            :disabled="!(Date.parse(to) > Date.parse(from) && Date.parse(from) >= 0)"
          >
            Show history
          </button>
        </div>
      </form>
    </dialog>
  </header>
</template>
