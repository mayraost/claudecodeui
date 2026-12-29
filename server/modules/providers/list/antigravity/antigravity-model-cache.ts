import { execFile } from 'node:child_process';

import { createAcpModelCache } from '@/modules/providers/acp/acp-model-cache.js';
import type { ProviderModelOption } from '@/shared/types.js';

const EFFORT_ORDER = ['low', 'medium', 'high', 'xhigh'] as const;
const EFFORT_ID_SUFFIX = /^(.*)-(low|medium|high|xhigh)$/;
const EFFORT_LABEL_SUFFIX = /\s*\((low|medium|high|xhigh|extra)\)\s*$/i;
const ANSI_ESCAPE = /\x1b\[[0-9;]*[A-Za-z]/g;

/**
 * Parses `agy models` stdout (`<id>\t<label>` lines) into deduplicated base
 * model options with per-model effort selectors. Models with only one row
 * (including orchestrators or single-variant entries) keep their exact id.
 */
export function parseAntigravityModelsOutput(stdout: string): {
  values: ProviderModelOption[];
  selected?: string;
} {
  const rows: Array<{ id: string; label: string }> = [];
  for (const rawLine of stdout.split(/\r?\n/)) {
    const cleaned = rawLine.replace(ANSI_ESCAPE, '').split('\r').at(-1)?.trim() ?? '';
    if (!cleaned) continue;
    const match = cleaned.match(/^(\S+)(?:\t+|\s{2,})(.+)$/);
    if (!match) continue;
    const id = match[1]?.trim() ?? '';
    const label = match[2]?.trim() || id;
    if (!id) continue;
    rows.push({ id, label });
  }
  if (rows.length === 0) return { values: [] };

  type Group = { baseId: string; baseLabel: string; efforts: string[]; rows: Array<{ id: string; label: string }> };
  const groups = new Map<string, Group>();
  const order: Array<{ kind: 'group'; key: string } | { kind: 'single'; row: { id: string; label: string } }> = [];

  for (const row of rows) {
    const match = row.id.match(EFFORT_ID_SUFFIX);
    if (!match) {
      order.push({ kind: 'single', row });
      continue;
    }
    const [, baseId, effort] = match;
    if (!baseId || !effort) {
      order.push({ kind: 'single', row });
      continue;
    }
    let group = groups.get(baseId);
    if (!group) {
      group = {
        baseId,
        baseLabel: row.label.replace(EFFORT_LABEL_SUFFIX, '').trim() || baseId,
        efforts: [],
        rows: [],
      };
      groups.set(baseId, group);
      order.push({ kind: 'group', key: baseId });
    }
    if (!group.efforts.includes(effort)) group.efforts.push(effort);
    group.rows.push(row);
  }

  const values: ProviderModelOption[] = [];
  for (const item of order) {
    if (item.kind === 'single') {
      if (!values.some((entry) => entry.value === item.row.id)) {
        values.push({ value: item.row.id, label: item.row.label });
      }
      continue;
    }
    const group = groups.get(item.key)!;
    if (group.rows.length === 1) {
      const only = group.rows[0]!;
      if (!values.some((entry) => entry.value === only.id)) {
        values.push({ value: only.id, label: only.label });
      }
      continue;
    }
    group.efforts.sort(
      (a, b) => EFFORT_ORDER.indexOf(a as (typeof EFFORT_ORDER)[number]) - EFFORT_ORDER.indexOf(b as (typeof EFFORT_ORDER)[number]),
    );
    const defaultEffort = group.efforts.includes('high') ? 'high' : group.efforts[0];
    values.push({
      value: group.baseId,
      label: group.baseLabel,
      effort: {
        ...(defaultEffort ? { default: defaultEffort } : {}),
        values: group.efforts.map((value) => ({ value })),
      },
    });
  }

  return { values, selected: values[0]?.value };
}

export async function discoverAntigravityModels(
  resolveBinary: () => string,
  timeoutMs = 15_000,
): Promise<{ values: ProviderModelOption[]; selected?: string }> {
  const binary = resolveBinary();
  return new Promise((resolve) => {
    execFile(binary, ['models'], { timeout: timeoutMs, env: process.env, maxBuffer: 1024 * 1024 }, (error, stdout) => {
      if (error || !stdout) {
        resolve({ values: [] });
        return;
      }
      resolve(parseAntigravityModelsOutput(stdout));
    });
  });
}

export const antigravityModelCache = createAcpModelCache({
  OPTIONS: [
    {
      value: 'gemini-4-hydrogen',
      label: 'Gemini Hydrogen',
      effort: {
        default: 'high',
        values: [{ value: 'low' }, { value: 'medium' }, { value: 'high' }, { value: 'xhigh' }],
      },
    },
  ],
  DEFAULT: 'gemini-4-hydrogen',
});
