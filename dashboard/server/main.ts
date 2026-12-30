import { createApi } from './api.js';
import { CollectorManager } from './collector.js';
import { loadConfig } from './config.js';
import { History } from './history.js';

const config = loadConfig();
const history = new History(config.database, config.fineHistoryHours, config.historyDays);
const manager = new CollectorManager(config, history);
const app = createApi(manager);
app.addHook('onClose', async () => {
  await manager.stop();
  history.close();
});

try {
  const address = await app.listen({ host: config.host, port: config.port });
  manager.start();
  console.log(`NInfer Dashboard listening at ${address}`);
  for (const signal of ['SIGINT', 'SIGTERM']) process.once(signal, () => void app.close());
} catch (error) {
  await app.close();
  throw error;
}
