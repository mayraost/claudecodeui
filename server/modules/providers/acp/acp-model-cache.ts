import type { ProviderModelOption, ProviderModelsDefinition } from '@/shared/types.js';

export type AcpModelCache = {
  get(): ProviderModelsDefinition;
  update(values: ProviderModelOption[], selected?: string): void;
  /** True once a live discovery or `session/new` has populated the cache. */
  hasDiscovered(): boolean;
};

/**
 * ACP agents report their models from `session/new` (and optionally a CLI
 * listing command), so each ACP provider keeps the last list it saw, starting
 * from a built-in default.
 */
export function createAcpModelCache(initial: ProviderModelsDefinition): AcpModelCache {
  let models = initial;
  let discovered = false;
  return {
    get: () => models,
    hasDiscovered: () => discovered,
    update(values, selected) {
      if (values.length === 0) return;
      discovered = true;
      models = {
        OPTIONS: values,
        DEFAULT: selected && values.some((entry) => entry.value === selected) ? selected : values[0]!.value,
      };
    },
  };
}
