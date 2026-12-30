import assert from 'node:assert/strict';
import test, { after, before } from 'node:test';
import { createServer, type ViteDevServer } from 'vite';
import { createSSRApp, h } from 'vue';
import { renderToString } from 'vue/server-renderer';
import { event, request, serveSnapshot } from './fixtures.js';

let vite: ViteDevServer;
before(async () => {
  vite = await createServer({
    server: { middlewareMode: true, watch: null, hmr: false },
    optimizeDeps: { noDiscovery: true },
  });
});
after(() => vite.close());
const component = async (name: string) =>
  (await vite.ssrLoadModule('/web/components/' + name + '.vue')).default;
const text = (html: string) => html.replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ');

test('context memory shows the five byte zones with retiring bytes excluded from free', async () => {
  const tier = {
    ...serveSnapshot(1).context.device,
    pinned_bytes: 490,
    quarantined_bytes: 10,
    retiring_bytes: 50,
  };
  const meter = text(
    await renderToString(h(await component('StackedMeter'), { name: 'Device', tier })),
  );
  assert.doesNotMatch(meter, /\bActive\b/);
  assert.match(meter, /Pinned 490 B Evictable 200 B Retiring 50 B Quarantined 10 B Free 250 B/);
});

test('request output includes reasoning and omits a zero breakdown', async () => {
  const rows = [{ ...request(1, 1), completion_tokens: 42, reasoning_tokens: 7 }, request(2, 2)];
  const table = text(await renderToString(h(await component('RequestTable'), { rows })));
  assert.match(table, /Output incl\. reasoning/);
  assert.match(table, /42 incl\. 7/);
  assert.match(table, /2 —/);
});

test('the drawer hides an empty event lookup and shows matches or errors', async (t) => {
  const drawer = await component('RequestDrawer');
  const { provideDashboardStore } = await vite.ssrLoadModule('/web/state/store.ts');
  const { api } = await vite.ssrLoadModule('/web/state/api.ts');
  t.mock.method(api, 'events', async (_id: string, { request_id }: { request_id: string }) => {
    if (request_id === '3') throw new Error('Lookup failed');
    return { items: request_id === '1' ? [event(1, 1)] : [], next: null };
  });
  const render = (id: number) =>
    renderToString(
      createSSRApp({
        async setup() {
          const store = provideDashboardStore();
          await store.openRequest(request(id, 1));
          return () => h(drawer);
        },
      }),
    );
  assert.doesNotMatch(await render(2), /Correlated events/);
  assert.match(await render(1), /Correlated events.*step_timing_toggled/);
  assert.match(await render(3), /Correlated events.*Lookup failed/);
});
