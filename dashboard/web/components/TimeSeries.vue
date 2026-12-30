<script setup lang="ts">
import uPlot from 'uplot';
import { computed, onMounted, onUnmounted, ref, watch } from 'vue';
import type { ChartPoint } from '../../shared/types.js';
import type { TimeRange } from '../state/api.js';
import { buildUPlotData, series, type Panel } from '../charts/series.js';
import { options } from '../charts/options.js';
import { formatClock, timestamp } from '../format.js';
import { useTheme } from '../theme.js';

const props = defineProps<{
  panel: Panel;
  points: ChartPoint[];
  range?: TimeRange | null;
  zoomable: boolean;
}>();
const emit = defineEmits<{ zoom: [from: number, to: number] }>();
const { themeRevision } = useTheme();
const host = ref<HTMLDivElement>(),
  hover = ref<number | null>(null);
const data = computed(() => buildUPlotData(props.points, props.panel.keys));
const index = computed(() => hover.value ?? data.value[0].length - 1);
const at = computed(() => data.value[0][index.value]);
const empty = computed(
  () => !props.points.some((point) => props.panel.keys.some((k) => point[k] != null)),
);
let plot: uPlot | undefined, observer: ResizeObserver | undefined;
function update() {
  if (!plot) return;
  plot.setData(data.value);
  if (props.range && props.range.to > props.range.from)
    plot.setScale('x', { min: props.range.from, max: props.range.to });
}
function render() {
  plot?.destroy();
  hover.value = null;
  const el = host.value;
  if (!el || !el.clientWidth) return;
  plot = new uPlot(
    options(props.panel, el.clientWidth, el.clientHeight, props.zoomable, {
      setCursor: [
        (u) => {
          hover.value = (u.cursor.left ?? -1) < 0 ? null : (u.cursor.idx ?? null);
        },
      ],
      setSelect: [
        (u) => {
          if (!props.zoomable || !u.select.width) return;
          const { left, width } = u.select;
          u.setSelect({ left: 0, top: 0, width: 0, height: 0 }, false);
          emit('zoom', u.posToVal(left, 'x'), u.posToVal(left + width, 'x'));
        },
      ],
    }),
    data.value,
    el,
  );
  update();
}
onMounted(() => {
  render();
  observer = new ResizeObserver(() => {
    const el = host.value;
    if (!el?.clientWidth) return;
    if (!plot) render();
    else plot.setSize({ width: el.clientWidth, height: el.clientHeight });
  });
  observer.observe(host.value!);
});
watch([themeRevision, () => props.panel, () => props.zoomable], render);
watch([data, () => props.range], update);
onUnmounted(() => {
  observer?.disconnect();
  plot?.destroy();
});
</script>
<template>
  <section class="card chart">
    <div class="panel-heading">
      <h3>{{ panel.title }}</h3>
      <time v-if="hover != null && at != null" class="mono">{{
        range && range.to - range.from > 86400000 ? timestamp(at) : formatClock(at, true)
      }}</time>
      <small v-else>{{ series[panel.keys[0]].unit }}</small>
    </div>
    <div class="chart-legend">
      <span v-for="(key, i) in panel.keys" :key="key">
        <i
          :class="{ dashed: series[key].dashed }"
          :style="{ color: 'var(--' + series[key].stroke + ')' }"
        />
        {{ series[key].label }} <b>{{ series[key].format(data[i + 1][index]) }}</b>
      </span>
    </div>
    <div class="chart-frame">
      <div ref="host" class="plot" :class="{ zoomable }" />
      <span v-if="empty" class="plot-empty">No samples in this range</span>
    </div>
  </section>
</template>
