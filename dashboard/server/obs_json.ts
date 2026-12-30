import type { Info } from '../shared/types.js';

// Instance identifiers may use all 64 bits. Preserve their original numeric
// JSON tokens through the HTTP relay and a round trip through SQLite.
const { rawJSON } = JSON as JSON & { rawJSON(source: string): unknown };

export function parseInventory<T extends Info = Info>(text: string): T {
  return JSON.parse(text, (key: string, value: unknown, context?: { source: string }) => {
    if (
      (key === 'numeric_instance_id' || key === 'incarnation_epoch') &&
      typeof value === 'number' &&
      !Number.isSafeInteger(value) &&
      context
    )
      return rawJSON(context.source);
    return value;
  }) as T;
}
