import type { Service } from '../shared/types.js';

export type Scope = Service | 'unknown';
export const tabNames = {
  overview: 'Overview',
  execution: 'Execution',
  memory: 'Memory',
  topology: 'Topology',
  requests: 'Requests',
  events: 'Events',
};
export type Tab = keyof typeof tabNames;
export const tabs: Record<Scope, Tab[]> = {
  serve: ['overview', 'execution', 'memory', 'requests', 'events'],
  router: ['overview', 'topology', 'requests', 'events'],
  unknown: ['overview', 'requests', 'events'],
};
export function coerceTab(scope: Scope, tab?: string | null): Tab {
  return tabs[scope].find((t) => t === tab) ?? 'overview';
}
