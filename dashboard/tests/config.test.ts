import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { loadConfig, parseConfig } from '../server/config.js';
import { defaultThemes } from '../shared/default_themes.js';

const url = 'http://localhost:8000';
test('single-target spellings normalize identically with valid defaults', () => {
  const a = parseConfig({ target_url: url + '/' });
  assert.deepEqual(a, parseConfig({ engine_url: url }));
  assert.equal(a.targets.length, 1);
  assert.deepEqual(a.targets[0], {
    id: 'local',
    name: 'Local Engine',
    url,
    samplingIntervalMs: 1000,
    requestPollIntervalMs: 1000,
    requestHistoryMode: 'all',
    slowRequestMs: 2000,
  });
  assert.equal(a.defaultTheme, 'paper');
  assert.equal(a.fineHistoryHours, 24);
  assert.equal(a.historyDays, 30);
  assert.equal(a.port, 8899);
});

test('per-target overrides and request sampling inheritance', () => {
  const targets = [
    { id: 'x', name: 'X', url: 'https://example.org/prefix/', sampling_interval_ms: 500 },
    {
      id: 'y-2.z',
      url,
      request_history_mode: 'off',
      request_poll_interval_ms: 7500,
      slow_request_ms: 500,
    },
  ];
  const config = parseConfig({
    targets,
    request_history_mode: 'errors_and_slow',
    slow_request_ms: 800,
  });
  assert.equal(config.targets[0].url, 'https://example.org/prefix');
  assert.equal(config.targets[0].requestPollIntervalMs, 500);
  assert.equal(config.targets[0].requestHistoryMode, 'errors_and_slow');
  assert.equal(config.targets[0].slowRequestMs, 800);
  assert.equal(config.targets[1].requestHistoryMode, 'off');
  assert.equal(config.targets[1].slowRequestMs, 500);
  assert.deepEqual(
    parseConfig({ targets, request_poll_interval_ms: 3000 }).targets.map(
      (t) => t.requestPollIntervalMs,
    ),
    [3000, 7500],
  );
});

test('reject ambiguous target identities, invalid upstream URLs and invalid numeric bounds', () => {
  const good = { id: 'x', url };
  for (const entry of [
    { id: '' },
    { id: '..' },
    { id: 'a/b' },
    { id: 'a:b' },
    { url: 'file:///sample' },
    { url: 'http:localhost' },
    { url: 'http://bad host' },
    { url: url + '?q=true' },
    { url: 'http://user@localhost' },
    { sampling_interval_ms: 499 },
    { request_poll_interval_ms: 100 },
    { request_history_mode: 'unknown' },
    { slow_request_ms: -1 },
  ])
    assert.throws(() => parseConfig({ targets: [{ ...good, ...entry }] }));
  for (const patch of [
    { targets: [] },
    { targets: [good, good] },
    { target_url: url },
    { sampling_interval_ms: -1 },
    { port: 65536 },
    { port: '8000' },
    { history_days: 0 },
    { fine_history_hours: 0.5 },
    { request_history_mode: 'invalid' },
  ])
    assert.throws(() => parseConfig({ targets: [good], ...patch }));
  assert.throws(() => loadConfig(['--config']));
});

test('config-relative theme files, overrides, warnings and CLI precedence', (t) => {
  mkdirSync('.agent-tmp', { recursive: true });
  const dir = mkdtempSync(resolve('.agent-tmp/config-'));
  t.after(() => rmSync(dir, { force: true, recursive: true }));
  const themeDir = resolve(dir, 'colors');
  mkdirSync(themeDir);
  const fileTheme = { ...defaultThemes[1], id: 'night', name: 'Night' };
  writeFileSync(resolve(themeDir, 'night.json'), JSON.stringify(fileTheme));
  writeFileSync(
    resolve(themeDir, 'paper.json'),
    JSON.stringify({ ...defaultThemes[0], name: 'File' }),
  );
  const file = resolve(dir, 'dash.json');
  const value = {
    target_url: url,
    database: 'history.sqlite',
    default_theme: 'night',
    themes_dir: 'colors',
    themes: [{ ...defaultThemes[0], name: 'Inline' }],
  };
  writeFileSync(file, JSON.stringify(value));
  const config = loadConfig(['--config', file], { NINFER_DASHBOARD_CONFIG: 'unused.json' });
  assert.deepEqual(config, loadConfig([], { NINFER_DASHBOARD_CONFIG: file }));
  assert.equal(config.database, resolve(dir, 'history.sqlite'));
  assert.equal(config.themesDir, themeDir);
  assert.deepEqual(
    config.themes.map((t) => t.name),
    ['Inline', 'Ember', 'Night'],
  );
  assert.equal(config.defaultTheme, 'night');
  assert.equal(defaultThemes[0].name, 'Paper');
  writeFileSync(resolve(themeDir, 'broken.json'), '{');
  writeFileSync(resolve(themeDir, 'invalid.json'), JSON.stringify({ ...fileTheme, colors: {} }));
  const warnings: string[] = [];
  const partial = parseConfig({ ...value, themes: [{ id: 'paper' }] }, dir, (msg) =>
    warnings.push(msg),
  );
  assert.equal(warnings.length, 3);
  assert.equal(partial.themes[0].name, 'File');
  assert.deepEqual(partial.themes[2], fileTheme);
});
