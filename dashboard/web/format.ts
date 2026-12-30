import type { TopologyInventory } from '../shared/types.js';

export type Reading = number | null | undefined;
export const missing = '—';
const valid = (value: Reading): value is number => value != null && Number.isFinite(value);
const decimals = [0, 1, 2, 3].map(
  (maximumFractionDigits) => new Intl.NumberFormat('en-US', { maximumFractionDigits }),
);

export function number(value: Reading, precision = 2) {
  return valid(value) ? decimals[precision].format(value) : missing;
}
export function measure(value: Reading, unit: string, precision = 2) {
  return valid(value) ? number(value, precision) + ' ' + unit : missing;
}
export const formatInt = (value: Reading) => number(value, 0);
export const formatRate = (value: Reading) => measure(value, 'tok/s', 1);
export const formatTokens = (value: Reading) => measure(value, 'tok', 0);
export const formatMs = (value: Reading) => measure(value, 'ms', 3);
export const formatWindow = (ms: Reading) =>
  valid(ms) && ms >= 0 ? number(ms / 1000, 1) + 's' : missing;
export const formatGbps = (value: Reading) => measure(value, 'Gbit/s', 3);
export const formatPct = (value: Reading) =>
  valid(value) ? number(value * 100, 1) + '%' : missing;
export const formatRatio = (value: Reading) => number(value, 3);

const binaryUnits = ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'];
export function formatBytes(value: Reading) {
  if (!valid(value)) return missing;
  let scale = 0;
  while (Math.abs(value) >= 1024 && scale < binaryUnits.length - 1) {
    value /= 1024;
    scale++;
  }
  return measure(value, binaryUnits[scale], scale ? 2 : 0);
}

export function formatDuration(seconds: Reading) {
  if (!valid(seconds) || seconds < 0) return missing;
  const n = Math.floor(seconds);
  if (n < 60) return n + 's';
  if (n < 3600) return Math.floor(n / 60) + 'm ' + (n % 60) + 's';
  if (n < 86400) return Math.floor(n / 3600) + 'h ' + (Math.floor(n / 60) % 60) + 'm';
  return Math.floor(n / 86400) + 'd ' + (Math.floor(n / 3600) % 24) + 'h';
}
export function formatAge(at: Reading, now = Date.now()) {
  return valid(at) && valid(now) ? formatDuration(Math.max(0, now - at) / 1000) + ' ago' : missing;
}
const pad = (n: number) => String(n).padStart(2, '0');
export function formatClock(at: Reading, milliseconds = false) {
  if (!valid(at)) return missing;
  const date = new Date(at);
  if (!valid(date.getTime())) return missing;
  const time = [date.getHours(), date.getMinutes(), date.getSeconds()].map(pad).join(':');
  return milliseconds ? time + '.' + String(date.getMilliseconds()).padStart(3, '0') : time;
}
export function formatDateTimeLocal(at: Reading) {
  if (!valid(at)) return missing;
  const date = new Date(at);
  if (!valid(date.getTime())) return missing;
  return (
    [date.getFullYear(), pad(date.getMonth() + 1), pad(date.getDate())].join('-') +
    'T' +
    formatClock(at)
  );
}
export const timestamp = (at: Reading) => formatDateTimeLocal(at).replace('T', ' ');

const axes = ['dp', 'pp', 'pcp', 'tp', 'dcp', 'sp', 'ep', 'etp', 'vocab_tp'] as const;
export function formatTopology(topology?: TopologyInventory | null) {
  if (!topology || !valid(topology.world_size)) return missing;
  if (topology.world_size <= 1) return '1 GPU';
  return (
    axes
      .filter((k) => topology[k] > 1)
      .map((k) => (k === 'vocab_tp' ? 'VTP' : k.toUpperCase()) + topology[k])
      .join('·') || topology.world_size + ' GPUs'
  );
}

export type Tone = 'decode' | 'prefill' | 'transfer' | 'ok' | 'alert' | 'muted' | 'secondary';
export function levelTone(level?: string): Tone {
  switch (level?.toLowerCase()) {
    case 'fatal':
    case 'error':
    case 'warn':
    case 'warning':
      return 'alert';
    case 'info':
      return 'decode';
    default:
      return 'muted';
  }
}
export function phaseTone(phase?: string): Tone {
  switch (phase) {
    case 'completed':
      return 'ok';
    case 'failed':
    case 'rejected':
      return 'alert';
    case 'decoding':
      return 'decode';
    case 'prefilling':
    case 'preparing_vision':
      return 'prefill';
    case 'promoting':
    case 'waiting_import':
      return 'transfer';
    default:
      return 'muted';
  }
}
export function truncateId(id: string | number | null | undefined, length = 20) {
  if (id == null || id === '' || (typeof id === 'number' && !valid(id))) return missing;
  const value = String(id);
  return value.length <= length ? value : value.slice(0, length - 6) + '…' + value.slice(-5);
}
export function label(key: string) {
  return key.charAt(0).toUpperCase() + key.slice(1).replaceAll('_', ' ');
}
export const onOff = (enabled: boolean | undefined) =>
  enabled == null ? missing : enabled ? 'On' : 'Off';
export const pressureTone = (ratio: Reading): Tone =>
  valid(ratio) && ratio >= 0.9 ? 'alert' : 'decode';
export const widthPct = (n: number, max = 1) =>
  (max > 0 ? Math.min(1, Math.max(0, n / max)) * 100 : 0) + '%';
