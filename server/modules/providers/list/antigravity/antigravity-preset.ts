import path from 'node:path';

import {
  assertCliVersion,
  resolveCliBinary,
  type BinaryResolutionDependencies,
} from '@/modules/providers/acp/acp-binary.js';
import type { AcpPermissionContext, AcpProviderPreset } from '@/modules/providers/acp/acp-runtime.js';
import type { AnyRecord } from '@/shared/types.js';

import { antigravityModelCache } from './antigravity-model-cache.js';

export const ANTIGRAVITY_MINIMUM_VERSION = '1.5.12';

const READ_ONLY_KINDS = new Set(['read', 'search', 'fetch', 'think']);
const WORKSPACE_EDIT_KINDS = new Set(['edit', 'write', 'create', 'move', 'rename']);
const PATH_KEYS = ['Path', 'path', 'TargetFile', 'file_path', 'Cwd', 'cwd'] as const;

const record = (value: unknown): AnyRecord => (
  value && typeof value === 'object' && !Array.isArray(value) ? value as AnyRecord : {}
);

function isWithinWorkspace(workspaceCwd: string, targetPath: string): boolean {
  const root = path.resolve(workspaceCwd);
  const resolved = path.resolve(root, targetPath);
  return resolved === root || resolved.startsWith(`${root}${path.sep}`);
}

function collectCandidatePaths(toolCall: AnyRecord, rawInput: AnyRecord): string[] {
  const paths: string[] = [];
  if (Array.isArray(toolCall.locations)) {
    for (const loc of toolCall.locations) {
      const p = record(loc).path;
      if (typeof p === 'string' && p.trim()) paths.push(p.trim());
    }
  }
  for (const key of PATH_KEYS) {
    const val = rawInput[key];
    if (typeof val === 'string' && val.trim()) paths.push(val.trim());
  }
  return paths;
}

/**
 * In `acceptEdits` ("Full auto mode" in CloudCLI UI), `agy` itself only
 * auto-approves workspace edits and escalates every `run_command` and external
 * read via `session/request_permission`. Auto-approve read-only tools and
 * in-workspace commands/edits; still prompt if a mutation explicitly targets
 * outside the workspace.
 */
export function shouldAutoApproveAcceptEdits({ params, cwd }: Pick<AcpPermissionContext, 'params' | 'cwd'>): boolean {
  const toolCall = record(params.toolCall);
  const rawInput = record(toolCall.rawInput);
  const kind = typeof toolCall.kind === 'string' ? toolCall.kind.toLowerCase() : '';

  if (READ_ONLY_KINDS.has(kind)) return true;

  if (kind === 'execute') {
    const explicitCwd = typeof rawInput.Cwd === 'string'
      ? rawInput.Cwd.trim()
      : (typeof rawInput.cwd === 'string' ? rawInput.cwd.trim() : '');
    return !explicitCwd || isWithinWorkspace(cwd, explicitCwd);
  }

  if (!WORKSPACE_EDIT_KINDS.has(kind)) return false;

  const paths = collectCandidatePaths(toolCall, rawInput);
  return paths.length > 0 && paths.every((p) => isWithinWorkspace(cwd, p));
}

/** agy: env override → PATH → `~/.local/bin` (the official installer's target, missing from systemd's PATH). */
export const resolveAntigravityBinary = (dependencies: BinaryResolutionDependencies = {}): string => resolveCliBinary({
  name: 'agy',
  envVars: ['ANTIGRAVITY_BINARY_PATH', 'AGY_BINARY_PATH'],
  fallbackDirs: [['.local', 'bin']],
}, dependencies);

export const antigravityPreset: AcpProviderPreset = {
  provider: 'antigravity',
  command: resolveAntigravityBinary,
  args: ['acp'],
  minimumVersion: ANTIGRAVITY_MINIMUM_VERSION,
  supportsSteering: true,
  warmProcess: {
    idleTtlMs: 10 * 60 * 1000,
    fingerprintPaths: [
      ['.gemini', 'config', 'mcp_config.json'],
      ['.gemini', 'antigravity-cli', 'settings.json'],
      ['.gemini', 'antigravity-cli', 'antigravity-oauth-token-unified'],
    ],
  },
  updateModels: antigravityModelCache.update,
  async assertAvailable() {
    assertCliVersion(resolveAntigravityBinary(), {
      missing: 'Antigravity CLI (agy)',
      version: 'Antigravity CLI',
    }, ANTIGRAVITY_MINIMUM_VERSION);
    // OAuth presence is reported by the auth endpoint, but absence must not
    // prevent API-key/agent-platform auth methods negotiated by initialize.
  },
  // agy has no yolo mode and no sandboxed auto mode in containers:
  // - bypassPermissions runs `default` and auto-allows every request
  // - auto tries native `auto` and falls back to `accept-edits` + autoApprove
  // - acceptEdits runs `accept-edits` and auto-allows reads + workspace commands/edits
  mapPermissionMode(mode) {
    if (mode === 'acceptEdits') {
      return { modeId: 'accept-edits', autoApprove: shouldAutoApproveAcceptEdits };
    }
    if (mode === 'auto') {
      return {
        modeId: 'auto',
        fallbackModeId: 'accept-edits',
        autoApprove: ({ availableModeIds }) => !availableModeIds.has('auto'),
      };
    }
    if (mode === 'plan') return { modeId: 'plan', autoApprove: false };
    if (mode === 'bypassPermissions') return { modeId: 'default', autoApprove: true };
    return { modeId: 'default', autoApprove: false };
  },
  mapConfigOptions(model, effort) {
    const selectedModel = typeof model === 'string' && model !== 'default' ? model : undefined;
    const suffix = selectedModel?.match(/-(low|medium|high|xhigh)$/)?.[1];
    return {
      model: suffix ? selectedModel!.slice(0, -(suffix.length + 1)) : selectedModel,
      effort: typeof effort === 'string' && effort !== 'default' ? effort : suffix,
    };
  },
};
