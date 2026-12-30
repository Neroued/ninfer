import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { defaultThemes } from '../shared/default_themes.js';
import { themeColors, type RequestHistoryMode, type ThemeDefinition } from '../shared/types.js';

interface Sampling {
  samplingIntervalMs: number;
  requestPollIntervalMs: number;
  requestHistoryMode: RequestHistoryMode;
  slowRequestMs: number;
}

export interface TargetConfig extends Sampling {
  id: string;
  name: string;
  url: string;
}

export interface DashboardConfig extends Sampling {
  host: string;
  port: number;
  database: string;
  fineHistoryHours: number;
  historyDays: number;
  defaultTheme: string;
  themes: ThemeDefinition[];
  themesDir?: string;
  targets: TargetConfig[];
}

type Input = Record<string, unknown>;
const identifier = /^[A-Za-z0-9._-]+$/;

function object(value: unknown, label: string): Input {
  if (!value || typeof value !== 'object' || Array.isArray(value))
    throw new Error(`Invalid ${label}`);
  return value as Input;
}

function string(value: unknown, label: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new Error(`Invalid ${label}`);
  return value.trim();
}

function integer(
  input: Input,
  key: string,
  fallback: number,
  min: number,
  max = 2147483647,
): number {
  const value = input[key] === undefined ? fallback : input[key];
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min || value > max)
    throw new Error(`${key} must be an integer from ${min} to ${max}`);
  return value;
}

function sampling(input: Input, defaults?: Sampling, inheritPoll = true): Sampling {
  const samplingIntervalMs = integer(
    input,
    'sampling_interval_ms',
    defaults?.samplingIntervalMs ?? 1000,
    500,
  );
  const requestHistoryMode =
    input.request_history_mode === undefined
      ? (defaults?.requestHistoryMode ?? 'all')
      : input.request_history_mode;
  if (
    requestHistoryMode !== 'all' &&
    requestHistoryMode !== 'errors_and_slow' &&
    requestHistoryMode !== 'off'
  )
    throw new Error('Invalid request_history_mode');
  return {
    samplingIntervalMs,
    requestHistoryMode,
    requestPollIntervalMs: integer(
      input,
      'request_poll_interval_ms',
      inheritPoll && defaults ? defaults.requestPollIntervalMs : samplingIntervalMs,
      500,
    ),
    slowRequestMs: integer(input, 'slow_request_ms', defaults?.slowRequestMs ?? 2000, 0),
  };
}

function readTargets(input: Input, defaults: Sampling): TargetConfig[] {
  const shorthand = [input.target_url, input.engine_url].filter((v) => v !== undefined);
  if (shorthand.length > 1 || (input.targets !== undefined && shorthand.length))
    throw new Error('Configure only one of targets, target_url or engine_url');
  const entries = shorthand.length
    ? [{ id: 'local', name: 'Local Engine', url: shorthand[0] }]
    : input.targets;
  if (!Array.isArray(entries) || !entries.length)
    throw new Error('At least one target is required');
  const ids = new Set<string>();
  return entries.map((entry) => {
    const target = object(entry, 'target');
    const id = string(target.id, 'target id');
    if (id !== target.id || !identifier.test(id) || id === '.' || id === '..' || ids.has(id))
      throw new Error(`Invalid or duplicate target id: ${id}`);
    ids.add(id);
    const address = string(target.url, 'target URL');
    const url = new URL(address);
    if (
      !/^https?:\/\/[^/]/i.test(address) ||
      /[?#\\]/.test(address) ||
      url.username ||
      url.password
    )
      throw new Error('Expected an HTTP(S) target URL without credentials, query or fragment');
    return {
      id,
      name: string(target.name ?? id, 'target name'),
      url: url.href.replace(/\/+$/, ''),
      ...sampling(target, defaults, input.request_poll_interval_ms !== undefined),
    };
  });
}

function parseTheme(value: unknown): ThemeDefinition {
  const theme = object(value, 'theme');
  const id = string(theme.id, 'theme id');
  const { scheme } = theme;
  if (!identifier.test(id) || (scheme !== 'light' && scheme !== 'dark'))
    throw new Error('Invalid theme id or scheme');
  const palette = object(theme.colors, 'theme colors');
  const colors = {} as ThemeDefinition['colors'];
  for (const key of themeColors) {
    const color = string(palette[key], key);
    if (
      !/^(?:#(?:[\da-f]{3,4}|[\da-f]{6}|[\da-f]{8})|[a-z]+|(?:rgba?|hsla?|oklch|oklab)\([\d.,% /+-]+\))$/i.test(
        color,
      )
    )
      throw new Error(`Invalid color ${key}`);
    colors[key] = color;
  }
  return { id, name: string(theme.name, 'theme name'), scheme, colors };
}

function loadThemes(dir: string | undefined, inline: unknown, warn: (message: string) => void) {
  const result = new Map(defaultThemes.map((theme) => [theme.id, theme]));
  function add(label: string, read: () => unknown) {
    try {
      const theme = parseTheme(read());
      result.set(theme.id, theme);
    } catch (error) {
      warn(`Ignoring theme ${label}: ${error}`);
    }
  }
  if (dir && existsSync(dir)) {
    try {
      for (const file of readdirSync(dir).sort()) {
        if (file.endsWith('.json'))
          add(file, () => JSON.parse(readFileSync(resolve(dir, file), 'utf8')));
      }
    } catch (error) {
      warn(`Cannot load themes: ${error}`);
    }
  }
  if (inline !== undefined) {
    if (!Array.isArray(inline)) throw new Error('Expected a themes array');
    inline.forEach((value, index) => add(`themes[${index}]`, () => value));
  }
  return [...result.values()];
}

export function parseConfig(
  value: unknown,
  directory = process.cwd(),
  warn = console.warn,
): DashboardConfig {
  const input = object(value, 'configuration');
  const defaults = sampling(input);
  const themesDir =
    input.themes_dir === undefined
      ? undefined
      : resolve(directory, string(input.themes_dir, 'themes_dir'));
  const themes = loadThemes(themesDir, input.themes, warn);
  const defaultTheme = string(input.default_theme ?? 'paper', 'default_theme');
  if (!themes.some((t) => t.id === defaultTheme))
    warn(`Unknown theme ${defaultTheme}, using paper`);
  const database = string(input.database ?? './data/monitor.sqlite', 'database');
  return {
    ...defaults,
    host: string(input.host ?? 'localhost', 'host'),
    port: integer(input, 'port', 8899, 1, 65535),
    database: database === ':memory:' ? database : resolve(directory, database),
    fineHistoryHours: integer(
      input,
      'fine_history_hours',
      24,
      1,
      Math.floor(Number.MAX_SAFE_INTEGER / 3600000),
    ),
    historyDays: integer(
      input,
      'history_days',
      30,
      1,
      Math.floor(Number.MAX_SAFE_INTEGER / 86400000),
    ),
    themesDir,
    themes,
    defaultTheme: themes.some((t) => t.id === defaultTheme) ? defaultTheme : 'paper',
    targets: readTargets(input, defaults),
  };
}

export function loadConfig(args = process.argv.slice(2), env = process.env): DashboardConfig {
  if (args.length && (args.length !== 2 || args[0] !== '--config' || !args[1]))
    throw new Error('Usage: --config <path>');
  const path = args[1] ?? env.NINFER_DASHBOARD_CONFIG ?? 'config.local.json';
  if (!args.length && !env.NINFER_DASHBOARD_CONFIG && !existsSync(path))
    return parseConfig({ target_url: 'http://localhost:8000' });
  return parseConfig(JSON.parse(readFileSync(path, 'utf8')), dirname(resolve(path)));
}
