<script setup lang="ts">
import { reactive } from 'vue';
import type { ContextShardSnapshot } from '../../shared/types.js';
import { formatBytes, formatPct, formatInt, label } from '../format.js';
defineProps<{ shards: ContextShardSnapshot[] }>();
const key = (s: ContextShardSnapshot) => s.replica_id + '-' + s.cp_rank;
const expanded = reactive(new Set<string>());
function toggle(id: string) {
  if (expanded.has(id)) expanded.delete(id);
  else expanded.add(id);
}
const tiers = ['device', 'host'] as const;
</script>
<template>
  <section class="card flush">
    <div class="panel-heading">
      <h2>Replica × CP shards</h2>
      <small>Expand a shard to inspect tracks and state slots</small>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Replica</th>
            <th>CP rank</th>
            <th>Physical memory</th>
            <th>Device pressure</th>
            <th>Occupancy</th>
            <th>Available</th>
            <th>Host pressure</th>
            <th>Occupancy</th>
            <th>Available</th>
          </tr>
        </thead>
        <tbody v-for="s in shards" :key="key(s)">
          <tr class="action-row" @click="toggle(key(s))">
            <td>
              <button
                class="link"
                :aria-expanded="expanded.has(key(s))"
                @click.stop="toggle(key(s))"
              >
                {{ expanded.has(key(s)) ? '−' : '+' }} Replica {{ s.replica_id }}
              </button>
            </td>
            <td>{{ s.cp_rank }}</td>
            <td>{{ s.shared_physical_memory ? 'Shared' : 'Separate' }}</td>
            <template v-for="tier in tiers" :key="tier">
              <td>{{ formatPct(s[tier].pressure_ratio) }}</td>
              <td>{{ formatPct(s[tier].occupancy_ratio) }}</td>
              <td>{{ formatBytes(s[tier].avail_bytes) }}</td>
            </template>
          </tr>
          <tr v-if="expanded.has(key(s))">
            <td colspan="9" class="nested">
              <table>
                <thead>
                  <tr>
                    <th>Tier</th>
                    <th>Pool</th>
                    <th>Residency</th>
                    <th>Live</th>
                    <th>Free</th>
                    <th>Evictable</th>
                    <th>Retiring</th>
                    <th>Quarantined</th>
                    <th>Allocated</th>
                  </tr>
                </thead>
                <tbody v-for="tier in tiers" :key="tier">
                  <tr v-for="track in s[tier].tracks" :key="track.track_id">
                    <td>{{ label(tier) }}</td>
                    <td>Track {{ track.track_id }} · pages</td>
                    <td>{{ track.residency }}</td>
                    <td>{{ formatInt(track.live_pages) }}</td>
                    <td>{{ formatInt(track.free_pages) }}</td>
                    <td>{{ formatInt(track.evictable_pages) }}</td>
                    <td>{{ formatInt(track.retiring_pages) }}</td>
                    <td>{{ formatInt(track.quarantined_pages) }}</td>
                    <td>{{ formatBytes(track.allocated_slab_bytes) }}</td>
                  </tr>
                  <tr>
                    <td>{{ label(tier) }}</td>
                    <td>State · slots</td>
                    <td>—</td>
                    <td>{{ formatInt(s[tier].state.live_slots) }}</td>
                    <td>{{ formatInt(s[tier].state.free_slots) }}</td>
                    <td>{{ formatInt(s[tier].state.evictable_slots) }}</td>
                    <td>{{ formatInt(s[tier].state.retiring_slots) }}</td>
                    <td>{{ formatInt(s[tier].state.quarantined_slots) }}</td>
                    <td>{{ formatBytes(s[tier].state.allocated_bytes) }}</td>
                  </tr>
                </tbody>
              </table>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
