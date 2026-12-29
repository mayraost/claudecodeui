/*
 * Portions inspired by T3 Code's ACP provider (MIT).
 * Copyright (c) 2025 Ping Labs, Inc.
 */
import type { ChildProcess } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { statSync } from 'node:fs';
import { appendFile, mkdir, readFile, realpath, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import spawn from 'cross-spawn';

import type { IProviderRuntime } from '@/shared/interfaces.js';
import {
  appendFilesInputTag,
  isAllowedImageSourcePath,
  normalizeAttachmentDescriptors,
  normalizeImageDescriptors,
  resolveImageAbsolutePath,
  resolveImageMediaType,
  type ChatAttachmentDescriptor,
} from '@/shared/image-attachments.js';
import type {
  AnyRecord,
  LLMProvider,
  NormalizedMessage,
  ProviderModelOption,
  ProviderPermissionDecision,
  ProviderRuntimeWriter,
} from '@/shared/types.js';
import { createCompleteMessage, createNormalizedMessage, errorMessage } from '@/shared/utils.js';

import { AcpJsonRpcClient, type JsonRpcMessage } from './acp-json-rpc.client.js';
import type { AcpSessionResult, AcpSessionUpdate } from './acp.types.js';

export type AcpPermissionContext = {
  params: AnyRecord;
  cwd: string;
  availableModeIds: Set<string>;
};

export type AcpPermissionMapping = {
  modeId: string;
  fallbackModeId?: string;
  autoApprove: boolean | ((context: AcpPermissionContext) => boolean);
};

export type AcpWarmProcessConfig = {
  /** Idle timeout before closing an unused warm process (default: 10 minutes). */
  idleTtlMs?: number;
  /** Home-relative config/auth paths whose mtime+size invalidate the warm process. */
  fingerprintPaths?: string[][];
  /** Testing opt-in so presets using a custom spawnProcess can exercise the pool. */
  allowCustomSpawn?: boolean;
};

export type AcpProviderPreset = {
  provider: LLMProvider;
  command(): string;
  args: string[];
  minimumVersion?: string;
  supportsSteering?: boolean;
  warmProcess?: boolean | AcpWarmProcessConfig;
  assertAvailable?(): Promise<void>;
  mapPermissionMode?(mode: unknown): AcpPermissionMapping;
  mapConfigOptions?(model: unknown, effort: unknown): { model?: string; effort?: string };
  spawnProcess?(command: string, args: string[], options: {
    cwd: string;
    env: NodeJS.ProcessEnv;
    stdio: ['pipe', 'pipe', 'pipe'];
  }): ChildProcess;
  updateModels?(values: ProviderModelOption[], selected?: string): void;
  /** Test hook: overrides transcript persistence. */
  appendTranscript?(sessionId: string, message: NormalizedMessage): Promise<void>;
  /** Test hook: overrides the post-settle continuation deadline. */
  postSettleTimeoutMs?: number;
};

type Approval = {
  runId: string;
  requestId: string;
  sessionId: string;
  toolName: string;
  input: unknown;
  resolve(decision: ProviderPermissionDecision): void;
};

type AcpSteerOptions = {
  images?: unknown;
  files?: unknown;
};

type ActiveRun = {
  client: AcpJsonRpcClient | null;
  providerSessionId: string | null;
  cancel(): void;
  steer?(command: string, messageId: string, options?: AcpSteerOptions): Promise<boolean>;
};

const pendingApprovals = new Map<string, Approval>();
const activeRuns = new Map<string, ActiveRun>();
const transcriptQueues = new Map<string, Promise<void>>();
const POST_SETTLE_TIMEOUT_MS = 30 * 60 * 1000;
const DEFAULT_WARM_IDLE_TTL_MS = 10 * 60 * 1000;

type WarmAcpSlot = {
  preset: AcpProviderPreset;
  child: ChildProcess;
  client: AcpJsonRpcClient;
  fingerprint: string;
  idleTimer: NodeJS.Timeout | null;
  dead: boolean;
  stderrTail: string;
  onRequest: ((message: JsonRpcMessage) => void) | null;
  onExit: ((code: number | null, signal: NodeJS.Signals | null) => void) | null;
};

const warmSlots = new Map<AcpProviderPreset, WarmAcpSlot>();
let warmPoolExitHookRegistered = false;

function getWarmConfig(preset: AcpProviderPreset): AcpWarmProcessConfig | null {
  if (!preset.warmProcess) return null;
  const cfg: AcpWarmProcessConfig = preset.warmProcess === true ? {} : preset.warmProcess;
  if (preset.spawnProcess && !cfg.allowCustomSpawn) return null;
  return cfg;
}

function statFingerprint(filePath: string): string {
  try {
    const info = statSync(filePath);
    return `${info.mtimeMs}:${info.size}`;
  } catch {
    return 'missing';
  }
}

function computeWarmFingerprint(preset: AcpProviderPreset, cfg: AcpWarmProcessConfig | null): string {
  const command = preset.command();
  const home = os.homedir();
  const extraStats = (cfg?.fingerprintPaths ?? []).map((segments) =>
    `${segments.join('/')}=${statFingerprint(path.join(home, ...segments))}`);
  return [
    command,
    preset.args.join('\0'),
    home,
    statFingerprint(command),
    ...extraStats,
  ].join('|');
}

function clearWarmIdleTimer(slot: WarmAcpSlot): void {
  if (slot.idleTimer) {
    clearTimeout(slot.idleTimer);
    slot.idleTimer = null;
  }
}

function disposeWarmSlot(slot: WarmAcpSlot): void {
  clearWarmIdleTimer(slot);
  if (warmSlots.get(slot.preset) === slot) {
    warmSlots.delete(slot.preset);
  }
  slot.dead = true;
  slot.onRequest = null;
  slot.onExit = null;
  slot.client.close();
  if (!slot.child.killed) slot.child.kill();
}

export function disposeWarmAcpProcesses(): void {
  for (const slot of [...warmSlots.values()]) {
    disposeWarmSlot(slot);
  }
}

function ensureWarmPoolExitHook(): void {
  if (warmPoolExitHookRegistered) return;
  warmPoolExitHookRegistered = true;
  process.once('exit', () => {
    disposeWarmAcpProcesses();
  });
}

async function acquireAcpSlot(
  preset: AcpProviderPreset,
  cwd: string,
  options: { skipCache?: boolean; onSpawning?: (slot: WarmAcpSlot) => void } = {},
): Promise<{ slot: WarmAcpSlot; reused: boolean }> {
  const warmCfg = getWarmConfig(preset);
  const fingerprint = computeWarmFingerprint(preset, warmCfg);

  if (warmCfg && !options.skipCache) {
    ensureWarmPoolExitHook();
    const cached = warmSlots.get(preset);
    if (cached) {
      warmSlots.delete(preset);
      clearWarmIdleTimer(cached);
      if (!cached.dead && !cached.child.killed && cached.child.stdin?.writable && cached.fingerprint === fingerprint) {
        cached.stderrTail = '';
        return { slot: cached, reused: true };
      }
      disposeWarmSlot(cached);
    }
  }

  // Long-lived warm processes must not pin a deletable project workspace as OS cwd;
  // each ACP session receives its explicit workspace cwd via session/new|resume|fork.
  const spawnCwd = warmCfg ? os.homedir() : cwd;
  const child = (preset.spawnProcess ?? spawn)(preset.command(), preset.args, {
    cwd: spawnCwd,
    env: process.env,
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  const client = new AcpJsonRpcClient(child);
  const slot: WarmAcpSlot = {
    preset,
    child,
    client,
    fingerprint,
    idleTimer: null,
    dead: false,
    stderrTail: '',
    onRequest: null,
    onExit: null,
  };
  options.onSpawning?.(slot);
  // Always drain stderr so large OAuth URLs and progress logs never stall the pipe.
  child.stderr?.on('data', (chunk) => {
    slot.stderrTail = `${slot.stderrTail}${String(chunk)}`.slice(-2000);
  });
  client.on('request', (message: JsonRpcMessage) => {
    if (slot.onRequest) {
      slot.onRequest(message);
      return;
    }
    if (message.id !== undefined) {
      client.respondError(message.id, -32601, `Unexpected ACP request while idle: ${message.method}`);
    }
  });
  client.on('exit', (code: number | null, signal: NodeJS.Signals | null) => {
    slot.dead = true;
    clearWarmIdleTimer(slot);
    if (warmSlots.get(preset) === slot) warmSlots.delete(preset);
    slot.onExit?.(code, signal);
  });

  try {
    await client.call('initialize', {
      protocolVersion: 1,
      clientCapabilities: { fs: { readTextFile: true, writeTextFile: true }, terminal: false },
      clientInfo: { name: 'CloudCLI', version: process.env.npm_package_version ?? '0.0.0' },
    }, 90_000);
    return { slot, reused: false };
  } catch (error) {
    disposeWarmSlot(slot);
    throw error;
  }
}

async function releaseAcpSlot(
  preset: AcpProviderPreset,
  slot: WarmAcpSlot,
  options: { closeSessionId?: string; keepAlive: boolean },
): Promise<void> {
  slot.onRequest = null;
  slot.onExit = null;
  const warmCfg = getWarmConfig(preset);
  if (!warmCfg || !options.keepAlive || slot.dead || slot.child.killed || !slot.child.stdin?.writable) {
    disposeWarmSlot(slot);
    return;
  }

  if (options.closeSessionId) {
    try {
      await slot.client.call('session/close', { sessionId: options.closeSessionId }, 5_000);
    } catch (error) {
      // Older or minimal ACP agents may not implement session/close (-32601);
      // only dispose on transport/timeout failures.
      const code = (error as { code?: number } | null)?.code;
      if (code !== -32601) {
        disposeWarmSlot(slot);
        return;
      }
    }
  }

  const currentFingerprint = computeWarmFingerprint(preset, warmCfg);
  if (slot.dead || slot.child.killed || !slot.child.stdin?.writable || slot.fingerprint !== currentFingerprint) {
    disposeWarmSlot(slot);
    return;
  }

  const previous = warmSlots.get(preset);
  if (previous && previous !== slot) {
    disposeWarmSlot(previous);
  }
  warmSlots.set(preset, slot);
  const idleTtlMs = warmCfg.idleTtlMs ?? DEFAULT_WARM_IDLE_TTL_MS;
  clearWarmIdleTimer(slot);
  slot.idleTimer = setTimeout(() => {
    disposeWarmSlot(slot);
  }, idleTtlMs);
  slot.idleTimer.unref?.();
}

const record = (value: unknown): AnyRecord => value && typeof value === 'object' && !Array.isArray(value)
  ? value as AnyRecord
  : {};

const contentText = (content: unknown): string => {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) return content.map(contentText).filter(Boolean).join('\n');
  const value = record(content);
  return typeof value.text === 'string' ? value.text : '';
};

export function normalizeAcpUpdate(
  provider: LLMProvider,
  sessionId: string,
  update: AcpSessionUpdate,
): NormalizedMessage[] {
  switch (update.sessionUpdate) {
    case 'agent_message_chunk':
      return contentText(update.content) ? [createNormalizedMessage({
        kind: 'stream_delta', content: contentText(update.content), sessionId, provider,
      })] : [];
    case 'agent_thought_chunk':
      return contentText(update.content) ? [createNormalizedMessage({
        kind: 'thinking', content: contentText(update.content), sessionId, provider,
      })] : [];
    case 'tool_call':
      return [createNormalizedMessage({
        kind: 'tool_use',
        toolId: update.toolCallId,
        toolName: update.title || update.kind || 'tool',
        toolInput: update.rawInput,
        status: update.status,
        sessionId,
        provider,
      })];
    case 'tool_call_update': {
      const terminal = update.status === 'completed' || update.status === 'failed';
      if (!terminal && update.rawInput === undefined) return [];

      const output = update.rawOutput ?? update.content;
      const outputContent = contentText(output) || (output === undefined ? '' : JSON.stringify(output) ?? '');
      const updatedToolName = update.title || update.kind;
      const common = {
        toolId: update.toolCallId,
        ...(updatedToolName ? { toolName: updatedToolName } : {}),
        toolInput: update.rawInput,
        status: update.status,
        sessionId,
        provider,
      };
      if (!terminal) return [createNormalizedMessage({ ...common, kind: 'tool_use' })];
      return [
        // Settle the card's own status first: a card that last reported
        // in_progress keeps showing Running even after its result arrives.
        createNormalizedMessage({ toolId: update.toolCallId, status: update.status, sessionId, provider, kind: 'tool_use' }),
        createNormalizedMessage({
          ...common,
          kind: 'tool_result',
          content: outputContent,
          isError: update.status === 'failed',
          toolUseResult: output,
        }),
      ];
    }
    case 'usage_update': {
      const usage = record(update.usage);
      const used = Number(update.used ?? usage.used ?? 0);
      const total = Number(update.size ?? usage.size ?? usage.contextWindow ?? 0);
      return [createNormalizedMessage({
        kind: 'status', text: 'token_budget',
        // ACP usage_update is a context-window snapshot, not billable turn usage.
        tokenBudget: { used, total },
        sessionId, provider,
      })];
    }
    case 'session_info_update':
      return [createNormalizedMessage({
        kind: 'status', text: 'session_info', context: update, sessionId, provider,
      })];
    case 'plan':
      return [createNormalizedMessage({
        kind: 'status', text: 'plan', context: update, sessionId, provider,
      })];
    default:
      return [];
  }
}

const EFFORT_SUFFIX_ORDER = ['low', 'medium', 'high', 'xhigh'] as const;
const EFFORT_SUFFIX_PATTERN = /^(.*)-(low|medium|high|xhigh)$/;

/**
 * Parses an ACP `session/new` (or `session/resume`) response into deduplicated
 * CloudCLI model options. When the agent provides `configOptions` with id
 * `model`, those base IDs are authoritative and variant entries in
 * `models.availableModels` (e.g. `gemini-4-neon-high`) are folded into each
 * model's per-model `effort` metadata instead of duplicating rows.
 */
export function parseAcpModels(result: AcpSessionResult): { values: ProviderModelOption[]; selected?: string } {
  const direct = result.models?.availableModels ?? [];
  const modelConfig = result.configOptions?.find((entry) => entry.id === 'model');
  const modelConfigOptions = (modelConfig?.options ?? []).filter((option) => Boolean(option.value));

  if (modelConfigOptions.length > 0) {
    const thoughtConfig = result.configOptions?.find((entry) => entry.id === 'thought_level');
    const thoughtOrder = (thoughtConfig?.options ?? [])
      .map((option) => option.value)
      .filter((value): value is string => Boolean(value));
    const allowedEfforts = new Set<string>(thoughtOrder.length > 0 ? thoughtOrder : EFFORT_SUFFIX_ORDER);
    const effortRank = (value: string): number => {
      const idx = thoughtOrder.length > 0
        ? thoughtOrder.indexOf(value)
        : EFFORT_SUFFIX_ORDER.indexOf(value as (typeof EFFORT_SUFFIX_ORDER)[number]);
      return idx === -1 ? Number.MAX_SAFE_INTEGER : idx;
    };

    const variantsByBase = new Map<string, string[]>();
    for (const entry of direct) {
      const modelId = entry.modelId ?? '';
      const match = modelId.match(EFFORT_SUFFIX_PATTERN);
      if (!match) continue;
      const [, baseId, effort] = match;
      if (!baseId || !effort || !allowedEfforts.has(effort)) continue;
      const list = variantsByBase.get(baseId) ?? [];
      if (!list.includes(effort)) list.push(effort);
      variantsByBase.set(baseId, list);
    }

    const values: ProviderModelOption[] = modelConfigOptions.map((option) => {
      const value = option.value!;
      const label = option.name || value;
      const levels = variantsByBase.get(value);
      if (!levels || levels.length === 0) {
        return { value, label };
      }
      levels.sort((a, b) => effortRank(a) - effortRank(b));
      const defaultEffort = thoughtConfig?.currentValue && levels.includes(thoughtConfig.currentValue)
        ? thoughtConfig.currentValue
        : (levels.includes('high') ? 'high' : levels[0]);
      return {
        value,
        label,
        effort: {
          ...(defaultEffort ? { default: defaultEffort } : {}),
          values: levels.map((level) => ({ value: level })),
        },
      };
    });

    const selected = modelConfig?.currentValue && values.some((entry) => entry.value === modelConfig.currentValue)
      ? modelConfig.currentValue
      : result.models?.currentModelId;
    return { values, selected };
  }

  const values: ProviderModelOption[] = direct.map((entry) => ({
    value: entry.modelId || '', label: entry.name || entry.modelId || '',
  })).filter((entry) => entry.value);
  return { values, selected: result.models?.currentModelId };
}

export function extractAcpModels(result: AcpSessionResult, preset: AcpProviderPreset): void {
  const { values, selected } = parseAcpModels(result);
  preset.updateModels?.(values, selected);
}

export function createAcpRuntime(preset: AcpProviderPreset): IProviderRuntime {
  const provider = preset.provider;

  const permissions = {
    resolve(requestId: string, decision: ProviderPermissionDecision): void {
      pendingApprovals.get(requestId)?.resolve(decision);
    },
    listPending(sessionId: string): unknown[] {
      return [...pendingApprovals.values()].filter((entry) => entry.sessionId === sessionId).map((entry) => ({
        requestId: entry.requestId, sessionId: entry.sessionId, toolName: entry.toolName, input: entry.input,
      }));
    },
  };

  const runtime: IProviderRuntime = {
    permissions,
    async run(command, options, writer, context) {
      await preset.assertAvailable?.();
      const cwd = String(options.cwd ?? options.projectPath ?? process.cwd());
      const appSessionId = String(options.sessionId ?? '');
      const runId = randomUUID();
      const resumeSessionId = options.resumeFromScratch
        ? ''
        : (options.providerSessionId
          ? String(options.providerSessionId)
          : context.resolveProviderSessionId(options.sessionId as string | undefined) ?? '');
      const persistTranscript = preset.appendTranscript ?? appendTranscript;
      let slot: WarmAcpSlot | null = null;
      let aborted = false;
      let failed = false;
      let processExitError: Error | null = null;
      let asyncError: Error | null = null;
      const contextBudget: { current: { used: number; total: number } | null } = { current: null };
      let settleWake: (() => void) | null = null;
      let runWritesTail: Promise<void> = Promise.resolve();
      const recordAsyncError = (error: unknown) => {
        const normalizedError = error instanceof Error ? error : new Error(String(error));
        if (!asyncError) asyncError = normalizedError;
        settleWake?.();
      };
      const runKey = appSessionId || runId;
      const active: ActiveRun = {
        client: null,
        providerSessionId: null,
        cancel() {
          aborted = true;
          if (slot && active.providerSessionId) {
            try {
              slot.client.notify('session/cancel', { sessionId: active.providerSessionId });
            } catch {
              // Stdin may already be closed when cancellation runs.
            }
          }
          if (slot) disposeWarmSlot(slot);
          settleWake?.();
        },
      };
      activeRuns.set(runKey, active);
      let sessionId = resumeSessionId;
      let streamStarted = false;
      const pendingTools = new Set<string>();
      const availableModeIds = new Set<string>();
      const inFlightPrompts = new Set<Promise<void>>();
      let canSteer = false;
      let latestUsage: AnyRecord | null = null;
      let sawBackgroundWork = false;
      let continuationReplyEnded = false;

      const persist = (targetSessionId: string, message: NormalizedMessage): Promise<void> => {
        const writePromise = enqueueTranscriptWrite(targetSessionId, message, persistTranscript);
        runWritesTail = runWritesTail.then(() => writePromise.catch(recordAsyncError));
        return writePromise;
      };

      const send = (message: NormalizedMessage): Promise<void> => {
        writer.send(message);
        return active.providerSessionId ? persist(active.providerSessionId, message) : Promise.resolve();
      };

      const handlePermission = async (client: AcpJsonRpcClient, message: JsonRpcMessage, params: AnyRecord) => {
        if (message.id === undefined) return;
        const optionsList = Array.isArray(params.options) ? params.options.map(record) : [];
        const allow = optionsList.find((entry) => entry.kind === 'allow_once' || entry.optionId === 'allow');
        const deny = optionsList.find((entry) => entry.kind === 'reject_once' || entry.optionId === 'deny');
        const mode = preset.mapPermissionMode?.(options.permissionMode) ?? { modeId: 'default', autoApprove: false };
        const select = (allowed: boolean) => {
          const selected = allowed ? allow : deny;
          client.respond(message.id!, selected?.optionId
            ? { outcome: { outcome: 'selected', optionId: selected.optionId } }
            : { outcome: 'cancelled' });
        };
        const autoApprove = typeof mode.autoApprove === 'function'
          ? mode.autoApprove({ params, cwd, availableModeIds })
          : mode.autoApprove;
        if (autoApprove) {
          select(true);
          return;
        }
        const requestId = `${provider}:${appSessionId || sessionId}:${String(params.requestId ?? message.id)}:${randomUUID()}`;
        const toolCall = record(params.toolCall);
        const approval: Approval = {
          runId,
          requestId,
          sessionId: appSessionId || sessionId,
          toolName: String(toolCall.title ?? toolCall.kind ?? params.toolName ?? 'ACP tool'),
          input: toolCall.rawInput ?? params,
          resolve(decision) {
            pendingApprovals.delete(requestId);
            try {
              select(decision.allow);
            } catch (error) {
              if (!aborted) recordAsyncError(error);
            }
            void send(createNormalizedMessage({
              kind: decision.allow ? 'permission_resolved' : 'permission_cancelled',
              requestId, sessionId: appSessionId || sessionId, provider,
            })).catch(recordAsyncError);
          },
        };
        pendingApprovals.set(requestId, approval);
        await send(createNormalizedMessage({
          kind: 'permission_request', requestId, toolName: approval.toolName, input: approval.input,
          sessionId: appSessionId || sessionId, provider,
        }));
      };

      const attachSlotHandlers = (targetSlot: WarmAcpSlot): void => {
        const client = targetSlot.client;
        active.client = client;
        targetSlot.onExit = (code, signal) => {
          if (aborted) {
            settleWake?.();
            return;
          }
          processExitError = new Error(`ACP process exited (${code ?? signal ?? 'unknown'})`);
          settleWake?.();
        };
        targetSlot.onRequest = (message: JsonRpcMessage) => {
          const params = record(message.params);
          if (message.method === 'session/update') {
            const update = record(params.update) as AcpSessionUpdate;
            const toolId = typeof update.toolCallId === 'string' ? update.toolCallId : null;
            if (toolId && (update.sessionUpdate === 'tool_call' || update.status === 'pending' || update.status === 'in_progress')) {
              pendingTools.add(toolId);
            }
            if (toolId && (update.status === 'completed' || update.status === 'failed')) pendingTools.delete(toolId);
            if (update.sessionUpdate === 'usage_update') {
              const updateUsage = record(update.usage);
              contextBudget.current = {
                used: Number(update.used ?? updateUsage.used ?? 0),
                total: Number(update.size ?? updateUsage.size ?? updateUsage.contextWindow ?? 0),
              };
            }
            if (sawBackgroundWork && update.sessionUpdate === 'usage_update') continuationReplyEnded = true;
            if (sawBackgroundWork) settleWake?.();
            for (const normalized of normalizeAcpUpdate(provider, appSessionId || sessionId, update)) {
              void send(normalized).catch(recordAsyncError);
            }
            return;
          }
          if (message.method === 'session/request_permission') {
            void handlePermission(client, message, params).catch(recordAsyncError);
            return;
          }
          if (message.method === 'fs/read_text_file' && message.id !== undefined) {
            let target: string;
            try {
              target = safeWorkspacePath(cwd, String(params.path ?? ''));
            } catch (error) {
              client.respondError(message.id, -32602, errorMessage(error));
              return;
            }
            void readFile(target, 'utf8').then(
              (content) => client.respond(message.id!, { content }),
              (error) => client.respondError(message.id!, -32603, errorMessage(error)),
            );
            return;
          }
          if (message.method === 'fs/write_text_file' && message.id !== undefined) {
            let target: string;
            try {
              target = safeWorkspacePath(cwd, String(params.path ?? ''));
            } catch (error) {
              client.respondError(message.id, -32602, errorMessage(error));
              return;
            }
            void writeFile(target, String(params.content ?? ''), 'utf8').then(
              () => client.respond(message.id!, null),
              (error) => client.respondError(message.id!, -32603, errorMessage(error)),
            );
            return;
          }
          if (message.id !== undefined) client.respondError(message.id, -32601, `Unsupported ACP request: ${message.method}`);
        };
      };

      try {
        let acquired = await acquireAcpSlot(preset, cwd, {
          onSpawning: (spawningSlot) => {
            slot = spawningSlot;
            active.client = spawningSlot.client;
            if (aborted) disposeWarmSlot(spawningSlot);
          },
        });
        slot = acquired.slot;
        if (aborted) {
          disposeWarmSlot(slot);
          return;
        }
        attachSlotHandlers(slot);

        const openSession = (targetClient: AcpJsonRpcClient) => targetClient.call(
          sessionId ? 'session/resume' : 'session/new',
          {
            ...(sessionId ? { sessionId } : {}),
            cwd,
            mcpServers: Array.isArray(options.mcpServers) ? options.mcpServers : [],
          },
          120_000,
        ) as Promise<AcpSessionResult>;

        let setup: AcpSessionResult;
        try {
          setup = await openSession(slot.client);
        } catch (openError) {
          // If a cached warm process died right before reuse, respawn once cleanly.
          const slotDied = slot.dead || slot.child.killed || !slot.child.stdin?.writable;
          if (!acquired.reused || aborted || !slotDied) throw openError;
          disposeWarmSlot(slot);
          slot = null;
          processExitError = null;
          acquired = await acquireAcpSlot(preset, cwd, {
            skipCache: true,
            onSpawning: (spawningSlot) => {
              slot = spawningSlot;
              active.client = spawningSlot.client;
              if (aborted) disposeWarmSlot(spawningSlot);
            },
          });
          slot = acquired.slot;
          if (aborted) {
            disposeWarmSlot(slot);
            return;
          }
          attachSlotHandlers(slot);
          setup = await openSession(slot.client);
        }
        const client = slot.client;
        sessionId = setup.sessionId || sessionId;
        if (!sessionId) throw new Error('ACP agent did not return a sessionId');
        active.providerSessionId = sessionId;
        writer.setSessionId?.(sessionId);
        const parsedModels = parseAcpModels(setup);
        preset.updateModels?.(parsedModels.values, parsedModels.selected);
        await send(createNormalizedMessage({
          kind: 'session_created', newSessionId: sessionId, sessionId, provider,
        }));
        const initialPrompt = await buildAcpPromptBlocks(command, {
          images: options.images,
          files: options.files,
        }, cwd);
        await persist(sessionId, createNormalizedMessage({
          kind: 'text',
          role: 'user',
          content: command,
          ...(initialPrompt.images.length > 0 ? { images: initialPrompt.images } : {}),
          ...(initialPrompt.files.length > 0 ? { files: initialPrompt.files } : {}),
          sessionId,
          provider,
        }));

        const trackPrompt = (promptBlocks: AcpPromptBlock[]): Promise<void> => {
          const promptPromise = client.call('session/prompt', {
            sessionId, prompt: promptBlocks,
          }, 30 * 60 * 1000).then((raw) => {
            const promptUsage = record(record(raw).usage);
            if (Object.keys(promptUsage).length > 0) {
              latestUsage = promptUsage;
            }
          }).catch((error) => {
            if (!aborted) recordAsyncError(error);
          }).finally(() => {
            inFlightPrompts.delete(promptPromise);
          });
          inFlightPrompts.add(promptPromise);
          return promptPromise;
        };

        if (preset.supportsSteering) {
          active.steer = async (steerCommand, messageId, steerOptions) => {
            if (aborted || failed || !canSteer || !active.providerSessionId) return false;
            const steerPrompt = await buildAcpPromptBlocks(steerCommand, steerOptions ?? {}, cwd);
            if (!steerCommand.trim() && steerPrompt.images.length === 0 && steerPrompt.files.length === 0) {
              return false;
            }
            if (aborted || failed || !canSteer || !active.providerSessionId) return false;
            trackPrompt(steerPrompt.blocks);
            if (sawBackgroundWork) {
              sawBackgroundWork = false;
              continuationReplyEnded = false;
              settleWake?.();
            }
            await send(createNormalizedMessage({
              id: messageId,
              kind: 'text',
              role: 'user',
              content: steerCommand,
              ...(steerPrompt.images.length > 0 ? { images: steerPrompt.images } : {}),
              ...(steerPrompt.files.length > 0 ? { files: steerPrompt.files } : {}),
              sessionId: appSessionId || active.providerSessionId,
              provider,
            }));
            return true;
          };
        }

        const mapped = preset.mapPermissionMode?.(options.permissionMode);
        for (const mode of setup.modes?.availableModes ?? []) {
          if (mode.id) availableModeIds.add(mode.id);
        }
        const targetModeId = mapped && availableModeIds.has(mapped.modeId)
          ? mapped.modeId
          : (mapped?.fallbackModeId && availableModeIds.has(mapped.fallbackModeId) ? mapped.fallbackModeId : undefined);
        if (targetModeId) {
          await client.call('session/set_mode', { sessionId, modeId: targetModeId }, 30_000);
        }
        const config = preset.mapConfigOptions?.(options.model, options.effort) ?? {
          model: options.model === 'default' ? undefined : options.model as string | undefined,
          effort: options.effort === 'default' ? undefined : options.effort as string | undefined,
        };
        let activeConfigOptions = setup.configOptions ?? [];
        const modelSetResult = await setConfigOption(client, sessionId, activeConfigOptions, 'model', config.model);
        if (Array.isArray(modelSetResult?.configOptions)) {
          activeConfigOptions = modelSetResult.configOptions;
        }
        const effectiveModelId = config.model
          ?? activeConfigOptions.find((entry) => entry.id === 'model')?.currentValue
          ?? parsedModels.selected;
        const effectiveModel = effectiveModelId
          ? parsedModels.values.find((entry) => entry.value === effectiveModelId)
          : undefined;
        // Skip thought_level when the selected model does not offer that effort
        // (e.g. Orchestrator has no thinking levels; Claude Opus 5.5 omits xhigh).
        const effortSupportedByModel = !effectiveModel
          || !parsedModels.values.some((entry) => Boolean(entry.effort))
          || Boolean(effectiveModel.effort?.values.some((entry) => entry.value === config.effort));
        if (effortSupportedByModel) {
          await setConfigOption(client, sessionId, activeConfigOptions, 'thought_level', config.effort);
        }
        canSteer = preset.supportsSteering === true;
        trackPrompt(initialPrompt.blocks);
        while (true) {
          while (inFlightPrompts.size > 0 && !aborted && !asyncError && !processExitError) {
            await Promise.allSettled([...inFlightPrompts]);
          }
          if (!aborted && !asyncError && !processExitError && pendingTools.size > 0) {
            sawBackgroundWork = true;
            await waitForPostSettleContinuation(
              () => (pendingTools.size === 0 && continuationReplyEnded) || inFlightPrompts.size > 0,
              () => aborted,
              (wake) => { settleWake = wake; },
              () => processExitError ?? asyncError,
              preset.postSettleTimeoutMs,
            );
            if (inFlightPrompts.size > 0) {
              sawBackgroundWork = false;
              continuationReplyEnded = false;
              continue;
            }
          }
          break;
        }
        canSteer = false;
        if (!aborted && asyncError) throw asyncError;
        if (!aborted && processExitError) throw processExitError;
        const usage: AnyRecord = latestUsage ?? {};
        if (Object.keys(usage).length > 0) {
          const inputTokens = Number(usage.inputTokens ?? 0);
          const outputTokens = Number(usage.outputTokens ?? 0);
          const cachedReadTokens = Number(usage.cachedReadTokens ?? 0);
          const cachedWriteTokens = Number(usage.cachedWriteTokens ?? 0);
          const billableTokens = Number(usage.totalTokens ?? inputTokens + outputTokens);
          await send(createNormalizedMessage({
            kind: 'status', text: 'token_budget', sessionId: appSessionId || sessionId, provider,
            tokenBudget: {
              // Keep the latest context-window snapshot when available so billable
              // turn usage does not replace the displayed context usage counter.
              used: contextBudget.current ? contextBudget.current.used : billableTokens,
              total: contextBudget.current ? contextBudget.current.total : 0,
              totalTokens: billableTokens,
              inputTokens, outputTokens, cacheReadTokens: cachedReadTokens,
              cacheCreationTokens: cachedWriteTokens, cacheTokens: cachedReadTokens + cachedWriteTokens,
              thoughtTokens: Number(usage.thoughtTokens ?? 0),
              breakdown: { input: inputTokens, output: outputTokens },
            },
          }));
        }
        await runWritesTail;
        if (!aborted && asyncError) throw asyncError;
        streamStarted = true;
        writer.send(createNormalizedMessage({ kind: 'stream_end', sessionId: appSessionId || sessionId, provider }));
      } catch (error) {
        failed = true;
        if (!aborted) {
          await send(createNormalizedMessage({
            kind: 'error', content: errorMessage(error), sessionId: appSessionId || sessionId, provider,
          })).catch(() => undefined);
          throw error;
        }
      } finally {
        canSteer = false;
        settleWake = null;
        if (activeRuns.get(runKey) === active) activeRuns.delete(runKey);
        if (sessionId && activeRuns.get(sessionId) === active) activeRuns.delete(sessionId);
        for (const [id, approval] of pendingApprovals) {
          if (approval.runId === runId) pendingApprovals.delete(id);
        }
        if (slot) {
          const finishedSlot = slot;
          await releaseAcpSlot(preset, finishedSlot, {
            closeSessionId: sessionId || undefined,
            keepAlive: !aborted && !failed && !asyncError && !processExitError,
          }).catch(() => {
            disposeWarmSlot(finishedSlot);
          });
        }
        if (!aborted) writer.send(createCompleteMessage({
          provider, sessionId: appSessionId || sessionId, exitCode: failed ? 1 : 0,
        }));
        if (!streamStarted) writer.send(createNormalizedMessage({
          kind: 'stream_end', sessionId: appSessionId || sessionId, provider,
        }));
      }
    },
    async abort(sessionId) {
      const active = activeRuns.get(sessionId) ?? [...activeRuns.values()].find((entry) => entry.providerSessionId === sessionId);
      if (!active) return false;
      active.cancel();
      return true;
    },
    ...(preset.supportsSteering ? {
      async steer(sessionId, command, options) {
        const active = activeRuns.get(sessionId)
          ?? [...activeRuns.values()].find((entry) => entry.providerSessionId === sessionId);
        if (!active?.steer) return false;
        const messageId = typeof options?.messageId === 'string' && options.messageId.trim()
          ? options.messageId.trim()
          : randomUUID();
        return active.steer(command, messageId, {
          images: options?.images,
          files: options?.files,
        });
      },
    } : {}),
  };
  return runtime;
}

async function setConfigOption(
  client: AcpJsonRpcClient,
  sessionId: string,
  configOptions: NonNullable<AcpSessionResult['configOptions']>,
  configId: string,
  value: unknown,
): Promise<{ configOptions?: AcpSessionResult['configOptions'] } | undefined> {
  if (typeof value !== 'string' || !value.trim()) return undefined;
  const option = configOptions.find((entry) => entry.id === configId);
  if (!option) return undefined;
  if (Array.isArray(option.options) && option.options.length > 0
      && !option.options.some((entry) => entry.value === value)) {
    return undefined;
  }
  const result = await client.call('session/set_config_option', { sessionId, configId, value }, 30_000);
  return result && typeof result === 'object' ? result as { configOptions?: AcpSessionResult['configOptions'] } : undefined;
}

function safeWorkspacePath(cwd: string, requested: string): string {
  const root = path.resolve(cwd);
  const target = path.resolve(root, requested);
  if (target !== root && !target.startsWith(`${root}${path.sep}`)) throw new Error('ACP file request is outside the workspace');
  return target;
}

function transcriptPath(sessionId: string): string {
  const safe = sessionId.replace(/[^a-zA-Z0-9._-]/g, '_');
  return path.join(os.homedir(), '.cloudcli', 'acp-sessions', `${safe}.jsonl`);
}

function enqueueTranscriptWrite(
  sessionId: string,
  message: NormalizedMessage,
  writerFn: (sessionId: string, message: NormalizedMessage) => Promise<void>,
): Promise<void> {
  const previous = transcriptQueues.get(sessionId) ?? Promise.resolve();
  const next = previous.then(() => writerFn(sessionId, message));
  const tail = next.then(
    () => undefined,
    () => undefined,
  ).finally(() => {
    if (transcriptQueues.get(sessionId) === tail) {
      transcriptQueues.delete(sessionId);
    }
  });
  transcriptQueues.set(sessionId, tail);
  return next;
}

async function appendTranscript(sessionId: string, message: NormalizedMessage): Promise<void> {
  const filePath = transcriptPath(sessionId);
  await mkdir(path.dirname(filePath), { recursive: true });
  await appendFile(filePath, `${JSON.stringify(message)}\n`, 'utf8');
}

async function waitForPostSettleContinuation(
  done: () => boolean,
  isAborted: () => boolean,
  register: (wake: () => void) => void,
  getError: () => Error | null,
  timeoutMs = POST_SETTLE_TIMEOUT_MS,
): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!done() && !isAborted() && Date.now() < deadline) {
    const beforeWaitError = getError();
    if (beforeWaitError) throw beforeWaitError;
    const remainingMs = deadline - Date.now();
    if (remainingMs <= 0) break;
    await new Promise<void>((resolve) => {
      const timer = setTimeout(resolve, Math.min(30_000, remainingMs));
      register(() => { clearTimeout(timer); resolve(); });
    });
    const afterWaitError = getError();
    if (afterWaitError) throw afterWaitError;
  }
  if (!done() && !isAborted()) {
    const finalError = getError();
    if (finalError) throw finalError;
    throw new Error('ACP post-settle continuation timed out');
  }
}

export type AcpPromptBlock =
  | { type: 'text'; text: string }
  | { type: 'image'; data: string; mimeType: string }
  | { type: 'resource'; resource: { uri: string; mimeType?: string; text: string } }
  | { type: 'resource_link'; uri: string; name: string; mimeType?: string };

const MAX_EMBEDDED_RESOURCE_BYTES = 256 * 1024;

export async function buildAcpPromptBlocks(
  command: string,
  options: { images?: unknown; files?: unknown },
  cwd?: string,
): Promise<{
  blocks: AcpPromptBlock[];
  images: ChatAttachmentDescriptor[];
  files: ChatAttachmentDescriptor[];
}> {
  const images = normalizeImageDescriptors(options.images);
  const files = normalizeAttachmentDescriptors(options.files);
  const allowedImages: ChatAttachmentDescriptor[] = [];
  const allowedFiles: ChatAttachmentDescriptor[] = [];
  const attachmentBlocks: AcpPromptBlock[] = [];

  for (const descriptor of images) {
    const mimeType = resolveImageMediaType(descriptor) ?? 'image/png';
    if (!mimeType.startsWith('image/')) continue;
    const resolvedPath = resolveImageAbsolutePath(cwd, descriptor.path);
    if (!isAllowedImageSourcePath(resolvedPath, cwd)) continue;
    try {
      const canonicalPath = await realpath(resolvedPath);
      if (!isAllowedImageSourcePath(canonicalPath, cwd)) continue;
      const bytes = await readFile(canonicalPath);
      allowedImages.push(descriptor);
      attachmentBlocks.push({ type: 'image', data: bytes.toString('base64'), mimeType });
    } catch {
      // Skip unreadable attachment paths so the text prompt still goes through.
    }
  }

  for (const descriptor of files) {
    const resolvedPath = resolveImageAbsolutePath(cwd, descriptor.path);
    if (!isAllowedImageSourcePath(resolvedPath, cwd)) continue;
    try {
      const canonicalPath = await realpath(resolvedPath);
      if (!isAllowedImageSourcePath(canonicalPath, cwd)) continue;
      allowedFiles.push(descriptor);
      const bytes = await readFile(canonicalPath);
      const isBinary = bytes.includes(0) || bytes.length > MAX_EMBEDDED_RESOURCE_BYTES;
      const uri = pathToFileURL(canonicalPath).href;
      if (!isBinary) {
        attachmentBlocks.push({
          type: 'resource',
          resource: {
            uri,
            mimeType: descriptor.mimeType || 'text/plain',
            text: bytes.toString('utf8'),
          },
        });
      } else {
        attachmentBlocks.push({
          type: 'resource_link',
          uri,
          name: descriptor.name || path.basename(canonicalPath),
          ...(descriptor.mimeType ? { mimeType: descriptor.mimeType } : {}),
        });
      }
    } catch {
      // Skip unreadable attachment paths so disallowed/broken paths never leak into <files_input>.
    }
  }

  const promptText = appendFilesInputTag(command, allowedFiles);
  return {
    blocks: [{ type: 'text', text: promptText }, ...attachmentBlocks],
    images: allowedImages,
    files: allowedFiles,
  };
}

/**
 * Forks an ACP session at its current tip by spawning a short-lived ACP child
 * and calling `session/fork`. Resolves with the newly created provider session ID.
 */
export async function forkAcpSession(
  preset: AcpProviderPreset,
  input: { sessionId: string; cwd: string },
): Promise<string> {
  await preset.assertAvailable?.();
  const cwd = path.resolve(input.cwd || process.cwd());
  let acquired = await acquireAcpSlot(preset, cwd);
  let slot = acquired.slot;
  let forkedSessionId = '';
  let succeeded = false;
  try {
    let result: AcpSessionResult | null;
    try {
      result = await slot.client.call('session/fork', {
        sessionId: input.sessionId,
        cwd,
      }, 30_000) as AcpSessionResult | null;
    } catch (forkError) {
      const slotDied = slot.dead || slot.child.killed || !slot.child.stdin?.writable;
      if (!acquired.reused || !slotDied) throw forkError;
      disposeWarmSlot(slot);
      acquired = await acquireAcpSlot(preset, cwd, { skipCache: true });
      slot = acquired.slot;
      result = await slot.client.call('session/fork', {
        sessionId: input.sessionId,
        cwd,
      }, 30_000) as AcpSessionResult | null;
    }
    forkedSessionId = typeof result?.sessionId === 'string' ? result.sessionId.trim() : '';
    if (!forkedSessionId) {
      throw new Error(slot.stderrTail.trim() || 'ACP session/fork returned no sessionId');
    }
    succeeded = true;
    return forkedSessionId;
  } finally {
    await releaseAcpSlot(preset, slot, {
      closeSessionId: forkedSessionId || undefined,
      keepAlive: succeeded,
    }).catch(() => {
      disposeWarmSlot(slot);
    });
  }
}

export const acpTranscript = { path: transcriptPath };
