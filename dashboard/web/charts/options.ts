import type uPlot from 'uplot';
import { formatClock, formatPct, number } from '../format.js';
import { readThemeColors } from '../theme.js';
import { envelopes, series, type Panel } from './series.js';

function shortNumber(n: number) {
  if (Math.abs(n) >= 1e6) return number(n / 1e6, 1) + 'M';
  if (Math.abs(n) >= 1000) return number(n / 1000, 1) + 'k';
  return number(n, 3);
}
// Include 2-minute ticks so a five-minute window has several labels even on a narrow plot.
const timeSteps = [
  1,
  2,
  5,
  10,
  20,
  50,
  100,
  200,
  500,
  ...[1, 2, 5, 10, 15, 30].map((s) => s * 1000),
  ...[1, 2, 5, 10, 15, 30].map((m) => m * 60_000),
  ...[1, 2, 3, 4, 6, 8, 12].map((h) => h * 3600_000),
  ...[1, 2, 3, 5, 7, 10, 14, 30, 60, 90, 180, 365].map((d) => d * 86400_000),
];
function tick(ms: number, span: number, step: number) {
  if (step < 1000) return formatClock(ms, true);
  if (step < 60_000) return formatClock(ms);
  if (span < 86_400_000) return formatClock(ms).slice(0, 5);
  const date = new Date(ms);
  return (
    date.getMonth() +
    1 +
    '/' +
    date.getDate() +
    (step < 86_400_000 ? ' ' + formatClock(ms).slice(0, 5) : '')
  );
}

export function options(
  panel: Panel,
  width: number,
  height: number,
  zoomable: boolean,
  hooks: uPlot.Hooks.Arrays,
): uPlot.Options {
  const colors = readThemeColors(),
    css = getComputedStyle(document.documentElement);
  const axis = {
    stroke: colors.muted,
    font: css.getPropertyValue('--axis-font').trim(),
    ticks: { show: false },
    grid: { stroke: colors.grid, width: 1 },
    gap: 8,
  };
  const primary = series[panel.keys[0]];
  const lines: uPlot.Series[] = panel.keys.map((key) => {
    const meta = series[key];
    return {
      label: meta.label,
      stroke: colors[meta.stroke],
      width: 1.75,
      fill: meta.fill ? colors[meta.fill] : undefined,
      dash: meta.dashed ? [5, 4] : undefined,
      spanGaps: false,
      points: { size: 4 },
    };
  });
  const bands: uPlot.Band[] = [];
  for (const key of envelopes(panel.keys)) {
    const index = lines.length + 1;
    const edge = { width: 0, points: { show: false }, spanGaps: false };
    lines.push({ ...edge }, { ...edge });
    bands.push({ series: [index, index + 1], fill: colors[series[key].fill!] });
  }
  return {
    width,
    height,
    ms: 1,
    padding: [10, 30, 0, 0],
    series: [{}, ...lines],
    bands,
    legend: { show: false },
    cursor: {
      y: false,
      drag: { x: zoomable, y: false, setScale: false, dist: 6 },
      points: { size: (_, idx) => (idx <= panel.keys.length ? 7 : 0), width: 0 },
    },
    scales: {
      y: { range: primary.domain ?? ((_, _min, max) => [0, max > 0 ? max * 1.1 : 1]) },
    },
    axes: [
      {
        ...axis,
        space: (_, __, min, max) => (max - min < 10_000 || max - min >= 86400_000 ? 94 : 68),
        incrs: timeSteps,
        size: 28,
        grid: { show: false },
        values: (u, ticks, _, __, step) =>
          ticks.map((v) => tick(v, u.scales.x.max! - u.scales.x.min!, step)),
      },
      {
        ...axis,
        space: 32,
        size: 54,
        values: (_, ticks) =>
          ticks.map((v) => (primary.unit === '%' ? formatPct(v) : shortNumber(v))),
      },
    ],
    hooks,
  };
}
