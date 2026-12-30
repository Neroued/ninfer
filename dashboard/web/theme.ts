import { ref, shallowRef } from 'vue';
import { defaultThemes } from '../shared/default_themes.js';
import { themeColors, type ThemeDefinition } from '../shared/types.js';

const key = 'ninfer.dashboard.theme';
const themes = shallowRef(defaultThemes);
const selected = ref(defaultThemes[0].id);
const themeRevision = ref(0);

export function resolveTheme(id?: string | null, registry = defaultThemes, defaultId = 'paper') {
  return (
    registry.find((t) => t.id === id) ??
    registry.find((t) => t.id === defaultId) ??
    registry[0] ??
    defaultThemes[0]
  );
}

export function applyTheme(theme: ThemeDefinition) {
  const root = document.documentElement;
  for (const name of themeColors) root.style.setProperty('--' + name, theme.colors[name]);
  root.style.colorScheme = theme.scheme;
  selected.value = theme.id;
  themeRevision.value++;
}

export function readThemeColors() {
  const css = getComputedStyle(document.documentElement);
  return Object.fromEntries(
    themeColors.map((k) => [k, css.getPropertyValue('--' + k).trim()]),
  ) as ThemeDefinition['colors'];
}

// The boot fallback must leave a stored custom ID intact until config arrives.
export function hydrateThemes(registry = defaultThemes, defaultId = 'paper') {
  themes.value = registry.length ? registry : defaultThemes;
  let saved: string | null = null;
  try {
    saved = localStorage.getItem(key);
  } catch {
    /* Storage may be disabled. */
  }
  applyTheme(resolveTheme(saved, themes.value, defaultId));
}

function chooseTheme(id: string) {
  const theme = resolveTheme(id, themes.value);
  applyTheme(theme);
  try {
    localStorage.setItem(key, theme.id);
  } catch {
    /* Keep the selection in memory. */
  }
}
export function useTheme() {
  return { themes, selected, themeRevision, chooseTheme };
}
