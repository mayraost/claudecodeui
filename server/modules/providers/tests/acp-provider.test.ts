import assert from 'node:assert/strict';
import type { ChildProcess } from 'node:child_process';
import { EventEmitter } from 'node:events';
import { readFile, rm, mkdtemp, writeFile, mkdir } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { PassThrough } from 'node:stream';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { AcpJsonRpcClient } from '@/modules/providers/acp/acp-json-rpc.client.js';
import {
  acpTranscript,
  buildAcpPromptBlocks,
  createAcpRuntime,
  disposeWarmAcpProcesses,
  forkAcpSession,
  normalizeAcpUpdate,
  type AcpProviderPreset,
} from '@/modules/providers/acp/acp-runtime.js';
import {
  antigravityPreset,
  resolveAntigravityBinary,
  shouldAutoApproveAcceptEdits,
} from '@/modules/providers/list/antigravity/antigravity-preset.js';
import { AcpSessionsProvider } from '@/modules/providers/acp/acp-sessions.provider.js';
import type { NormalizedMessage, ProviderRuntimeContext, ProviderRuntimeWriter } from '@/shared/types.js';

const FIXTURE = fileURLToPath(new URL('./fixtures/antigravity-acp.ndjson', import.meta.url));
const HISTORY_FIXTURE = fileURLToPath(new URL('./fixtures/antigravity-acp-history.jsonl', import.meta.url));

function fakeChild() {
  const child = new EventEmitter() as ChildProcess;
  Object.assign(child, {
    stdin: new PassThrough(),
    stdout: new PassThrough(),
    stderr: new PassThrough(),
  });
  return child;
}

type RpcFrame = {
  id?: string | number;
  method?: string;
  params?: unknown;
  result?: unknown;
};

function scriptedChild(onFrame: (frame: RpcFrame, control: {
  send(frame: RpcFrame): void;
  exit(code: number | null, signal?: NodeJS.Signals | null): void;
}) => void) {
  const child = fakeChild();
  let killed = false;
  const send = (frame: RpcFrame) => (child.stdout as PassThrough).write(`${JSON.stringify({ jsonrpc: '2.0', ...frame })}\n`);
  const exit = (code: number | null, signal: NodeJS.Signals | null = null) => {
    if (killed) return;
    killed = true;
    child.emit('exit', code, signal);
  };
  Object.defineProperty(child, 'killed', { get: () => killed });
  Object.assign(child, { kill: () => { exit(0); return true; } });
  let input = '';
  child.stdin!.on('data', (chunk) => {
    input += String(chunk);
    while (input.includes('\n')) {
      const newline = input.indexOf('\n');
      const line = input.slice(0, newline);
      input = input.slice(newline + 1);
      if (line) onFrame(JSON.parse(line) as RpcFrame, { send, exit });
    }
  });
  return { child, send, exit };
}

const runtimeContext = {
  resolveProviderSessionId: () => null,
  resolveResumeModel: async () => undefined,
  getProviderModels: async () => ({ OPTIONS: [], DEFAULT: 'default' }),
  normalizeMessage: () => [],
  isProviderInstalled: async () => true,
} satisfies ProviderRuntimeContext;

function collectingWriter() {
  const messages: NormalizedMessage[] = [];
  const writer: ProviderRuntimeWriter = { send: (message) => messages.push(message as NormalizedMessage) };
  return { messages, writer };
}

const waitFor = async (condition: () => boolean): Promise<void> => {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    if (condition()) return;
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  throw new Error('Timed out waiting for ACP test condition');
};

test('ACP JSON-RPC client correlates responses and exposes agent requests', async () => {
  const child = fakeChild();
  const client = new AcpJsonRpcClient(child);
  const outbound: string[] = [];
  const stdout = child.stdout as PassThrough;
  child.stdin!.on('data', (chunk) => outbound.push(String(chunk)));

  const resultPromise = client.call('initialize', { protocolVersion: 1 });
  await new Promise((resolve) => setImmediate(resolve));
  const request = JSON.parse(outbound.join('').trim()) as { id: number };
  stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: request.id, result: { ok: true } })}\n`);
  assert.deepEqual(await resultPromise, { ok: true });

  const incoming = new Promise((resolve) => client.once('request', resolve));
  stdout.write('{"jsonrpc":"2.0","id":9,"method":"session/request_permission","params":{}}\n');
  assert.equal((await incoming as { method: string }).method, 'session/request_permission');
  client.close();
});

test('recorded Antigravity ACP frames normalize into CloudCLI events', async () => {
  const frames = (await readFile(FIXTURE, 'utf8')).trim().split('\n').map((line) => JSON.parse(line));
  const updates = frames
    .filter((frame) => frame.method === 'session/update')
    .flatMap((frame) => normalizeAcpUpdate('antigravity', 'app-session', frame.params.update));

  assert.deepEqual(updates.map((event) => event.kind), [
    'thinking', 'tool_use', 'tool_use', 'tool_result', 'stream_delta', 'status', 'status',
  ]);
  assert.equal(updates[1]?.toolName, 'Run write_file?');
  // The completion first settles the card's status, then carries the result.
  assert.equal(updates[2]?.status, 'completed');
  assert.equal(updates[3]?.content, '{"path":"notes.txt"}');
  assert.equal(updates[3]?.isError, false);
  assert.deepEqual(updates[3]?.toolUseResult, { path: 'notes.txt' });
  assert.deepEqual(updates[5]?.tokenBudget, {
    used: 4096,
    total: 1048576,
  });
});

test('ACP tool updates emit results at completion and only input-bearing live updates before it', () => {
  assert.deepEqual(normalizeAcpUpdate('antigravity', 'app-session', {
    sessionUpdate: 'tool_call_update',
    toolCallId: 'tool-1',
    status: 'in_progress',
  }), []);

  const [inputUpdate] = normalizeAcpUpdate('antigravity', 'app-session', {
    sessionUpdate: 'tool_call_update',
    toolCallId: 'tool-1',
    status: 'in_progress',
    rawInput: { path: 'README.md' },
  });
  assert.equal(inputUpdate?.kind, 'tool_use');
  assert.deepEqual(inputUpdate?.toolInput, { path: 'README.md' });
  assert.equal('toolName' in inputUpdate!, false);
  assert.equal('content' in inputUpdate!, false);
  assert.equal('isError' in inputUpdate!, false);
  assert.equal('toolUseResult' in inputUpdate!, false);

  const [settle, result] = normalizeAcpUpdate('antigravity', 'app-session', {
    sessionUpdate: 'tool_call_update',
    toolCallId: 'tool-1',
    status: 'completed',
  });
  assert.equal(settle?.kind, 'tool_use');
  assert.equal(settle?.toolId, 'tool-1');
  assert.equal(settle?.status, 'completed');
  assert.equal('toolName' in settle!, false);
  assert.equal(result?.kind, 'tool_result');
  assert.equal(result?.content, '');
  assert.equal(result?.isError, false);
});

test('Antigravity history upgrades legacy tool results and preserves current tool results', async () => {
  const result = await new AcpSessionsProvider('antigravity').fetchHistory('app-session', {
    transcriptPath: HISTORY_FIXTURE,
  });
  const toolResults = result.messages.filter((message) => message.kind === 'tool_result');
  const toolUses = result.messages.filter((message) => message.kind === 'tool_use');

  assert.equal(toolUses.length, 2);
  assert.deepEqual(toolUses[0]?.toolInput, { command: 'final' });
  // The legacy card last said in_progress; its failed result settles it.
  assert.equal(toolUses[0]?.status, 'failed');

  assert.deepEqual(toolResults.map((message) => ({
    content: message.content,
    isError: message.isError,
    toolUseResult: message.toolUseResult,
  })), [
    { content: 'legacy output', isError: true, toolUseResult: { exitCode: 1 } },
    { content: 'current output', isError: false, toolUseResult: { exitCode: 0 } },
  ]);
});

test('Antigravity permission modes map to ACP modes, auto fallback, and workspace-scoped acceptEdits', () => {
  const cwd = '/workspace/project';
  assert.deepEqual(antigravityPreset.mapPermissionMode?.('default'), { modeId: 'default', autoApprove: false });
  assert.deepEqual(antigravityPreset.mapPermissionMode?.('plan'), { modeId: 'plan', autoApprove: false });
  assert.deepEqual(antigravityPreset.mapPermissionMode?.('bypassPermissions'), { modeId: 'default', autoApprove: true });

  const acceptEdits = antigravityPreset.mapPermissionMode?.('acceptEdits');
  assert.equal(acceptEdits?.modeId, 'accept-edits');
  assert.equal(typeof acceptEdits?.autoApprove, 'function');
  assert.equal(shouldAutoApproveAcceptEdits({ cwd, params: { toolCall: { kind: 'execute', rawInput: { CommandLine: 'npm test' } } } }), true);
  assert.equal(shouldAutoApproveAcceptEdits({ cwd, params: { toolCall: { kind: 'execute', rawInput: { CommandLine: 'ls', Cwd: '/etc' } } } }), false);
  assert.equal(shouldAutoApproveAcceptEdits({ cwd, params: { toolCall: { kind: 'read', locations: [{ path: '/home/user/.gemini/config.json' }] } } }), true);
  assert.equal(shouldAutoApproveAcceptEdits({ cwd, params: { toolCall: { kind: 'edit', locations: [{ path: '/workspace/project/src/a.ts' }] } } }), true);
  assert.equal(shouldAutoApproveAcceptEdits({ cwd, params: { toolCall: { kind: 'edit', locations: [{ path: '/etc/passwd' }] } } }), false);

  const auto = antigravityPreset.mapPermissionMode?.('auto');
  assert.equal(auto?.modeId, 'auto');
  assert.equal(auto?.fallbackModeId, 'accept-edits');
  assert.equal(typeof auto?.autoApprove, 'function');
  if (typeof auto?.autoApprove === 'function') {
    assert.equal(auto.autoApprove({ params: {}, cwd, availableModeIds: new Set(['default', 'accept-edits', 'plan']) }), true);
    assert.equal(auto.autoApprove({ params: {}, cwd, availableModeIds: new Set(['default', 'auto', 'accept-edits', 'plan']) }), false);
  }

  assert.deepEqual(antigravityPreset.mapConfigOptions?.('gemini-4-hydrogen-xhigh', undefined), {
    model: 'gemini-4-hydrogen', effort: 'xhigh',
  });
  assert.deepEqual(antigravityPreset.mapConfigOptions?.('gemini-4-hydrogen-high', 'low'), {
    model: 'gemini-4-hydrogen', effort: 'low',
  });
});

test('Antigravity binary resolution falls back from environment to PATH to the user install', () => {
  const pathBinaryName = process.platform === 'win32' ? 'agy.exe' : 'agy';
  const executablePaths = new Set([
    path.join('/service-bin', pathBinaryName),
    path.join('/user-home', '.local', 'bin', 'agy'),
  ]);
  const isExecutable = (filePath: string) => executablePaths.has(filePath);

  assert.equal(resolveAntigravityBinary({
    env: { ANTIGRAVITY_BINARY_PATH: '/configured/agy', AGY_BINARY_PATH: '/legacy/agy', PATH: '/service-bin' },
    homeDirectory: '/user-home', isExecutable,
  }), '/configured/agy');
  assert.equal(resolveAntigravityBinary({
    env: { AGY_BINARY_PATH: '/legacy/agy', PATH: '/service-bin' },
    homeDirectory: '/user-home', isExecutable,
  }), '/legacy/agy');
  assert.equal(resolveAntigravityBinary({
    env: { PATH: `/missing${path.delimiter}/service-bin` },
    homeDirectory: '/user-home', isExecutable,
  }), path.join('/service-bin', pathBinaryName));
  assert.equal(resolveAntigravityBinary({
    env: { PATH: '/missing' },
    homeDirectory: '/user-home', isExecutable,
  }), path.join('/user-home', '.local', 'bin', 'agy'));
});

test('generic ACP runtime skips optional mode and config methods when the agent advertises neither', async () => {
  const methods: string[] = [];
  const sessionId = `minimal-${Date.now()}`;
  const scripted = scriptedChild((frame, { send }) => {
    if (!frame.method) return;
    methods.push(frame.method);
    if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
    if (frame.method === 'session/new') send({ id: frame.id, result: { sessionId } });
    if (frame.method === 'session/prompt') send({ id: frame.id, result: { stopReason: 'end_turn' } });
  });
  const preset: AcpProviderPreset = {
    provider: 'antigravity', command: () => 'fake-acp', args: [],
    spawnProcess: () => scripted.child,
  };
  const { messages, writer } = collectingWriter();
  try {
    await createAcpRuntime(preset).run('hello', { sessionId: 'app-minimal', cwd: process.cwd() }, writer, runtimeContext);
    assert.deepEqual(methods, ['initialize', 'session/new', 'session/prompt']);
    assert.equal(messages.find((message) => message.kind === 'complete')?.exitCode, 0);
  } finally {
    await rm(acpTranscript.path(sessionId), { force: true });
  }
});

test('ACP process exit interrupts post-settle continuation and completes with failure', async () => {
  const sessionId = `exit-${Date.now()}`;
  const scripted = scriptedChild((frame, { send, exit }) => {
    if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
    if (frame.method === 'session/new') send({ id: frame.id, result: { sessionId } });
    if (frame.method === 'session/prompt') {
      send({ method: 'session/update', params: { sessionId, update: {
        sessionUpdate: 'tool_call', toolCallId: 'background-1', title: 'Background command', status: 'in_progress',
      } } });
      send({ id: frame.id, result: { stopReason: 'end_turn', usage: { inputTokens: 10, outputTokens: 2 } } });
      setImmediate(() => exit(17));
    }
  });
  const preset: AcpProviderPreset = {
    provider: 'antigravity', command: () => 'fake-acp', args: [],
    spawnProcess: () => scripted.child,
  };
  const { messages, writer } = collectingWriter();
  try {
    await assert.rejects(
      createAcpRuntime(preset).run('wait', { sessionId: 'app-exit', cwd: process.cwd() }, writer, runtimeContext),
      /ACP process exited \(17\)/,
    );
    assert.equal(messages.find((message) => message.kind === 'complete')?.exitCode, 1);
  } finally {
    await rm(acpTranscript.path(sessionId), { force: true });
  }
});

test('default ACP permission mode waits for approval and writes allow or deny back to the agent', async () => {
  const createPermissionAgent = (sessionId: string, selections: string[]) => {
    let promptId: string | number | undefined;
    return scriptedChild((frame, { send }) => {
      if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
      if (frame.method === 'session/new') send({ id: frame.id, result: { sessionId } });
      if (frame.method === 'session/prompt') {
        promptId = frame.id;
        send({ id: 8, method: 'session/request_permission', params: {
          sessionId,
          toolCall: { toolCallId: 'tool-1', title: 'Run command' },
          options: [
            { optionId: 'allow', kind: 'allow_once' },
            { optionId: 'deny', kind: 'reject_once' },
          ],
        } });
      }
      if (frame.id === 8 && frame.result) {
        const result = frame.result as { outcome?: { optionId?: string } };
        selections.push(result.outcome?.optionId ?? 'cancelled');
        send({ id: promptId, result: { stopReason: 'end_turn' } });
      }
    });
  };

  const selectedOne: string[] = [];
  const selectedTwo: string[] = [];
  const firstAgent = createPermissionAgent('permission-one', selectedOne);
  const secondAgent = createPermissionAgent('permission-two', selectedTwo);
  const firstRuntime = createAcpRuntime({
    provider: 'antigravity', command: () => 'fake-one', args: [], spawnProcess: () => firstAgent.child,
  });
  const secondRuntime = createAcpRuntime({
    provider: 'antigravity', command: () => 'fake-two', args: [], spawnProcess: () => secondAgent.child,
  });
  const first = collectingWriter();
  const second = collectingWriter();
  const firstRun = firstRuntime.run(
    'one',
    { sessionId: 'app-one', cwd: process.cwd(), permissionMode: 'default' },
    first.writer,
    runtimeContext,
  );
  const secondRun = secondRuntime.run(
    'two',
    { sessionId: 'app-two', cwd: process.cwd(), permissionMode: 'default' },
    second.writer,
    runtimeContext,
  );
  try {
    await waitFor(() => first.messages.some((message) => message.kind === 'permission_request')
      && second.messages.some((message) => message.kind === 'permission_request'));
    const firstRequestId = first.messages.find((message) => message.kind === 'permission_request')!.requestId!;
    const secondRequestId = second.messages.find((message) => message.kind === 'permission_request')!.requestId!;
    assert.notEqual(firstRequestId, secondRequestId);
    firstRuntime.permissions!.resolve(firstRequestId, { allow: true });
    secondRuntime.permissions!.resolve(secondRequestId, { allow: false });
    await Promise.all([firstRun, secondRun]);
    assert.deepEqual(selectedOne, ['allow']);
    assert.deepEqual(selectedTwo, ['deny']);
  } finally {
    await Promise.all([
      rm(acpTranscript.path('permission-one'), { force: true }),
      rm(acpTranscript.path('permission-two'), { force: true }),
    ]);
  }
});

test('ACP JSON-RPC client handles child stdin errors and fails pending calls', async () => {
  const child = fakeChild();
  const client = new AcpJsonRpcClient(child);
  const pending = client.call('initialize', { protocolVersion: 1 });
  const epipe = Object.assign(new Error('write EPIPE'), { code: 'EPIPE' });
  child.stdin!.emit('error', epipe);
  await assert.rejects(pending, /write EPIPE/);
  client.close();
});

test('ACP runtime preserves latest context usage when reporting billable turn usage', async () => {
  const sessionId = `usage-${Date.now()}`;
  const scripted = scriptedChild((frame, { send }) => {
    if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
    if (frame.method === 'session/new') send({ id: frame.id, result: { sessionId } });
    if (frame.method === 'session/prompt') {
      send({
        method: 'session/update',
        params: { sessionId, update: { sessionUpdate: 'usage_update', used: 4096, size: 1048576 } },
      });
      send({
        id: frame.id,
        result: {
          stopReason: 'end_turn',
          usage: { inputTokens: 200, outputTokens: 36, totalTokens: 236 },
        },
      });
    }
  });
  const preset: AcpProviderPreset = {
    provider: 'antigravity',
    command: () => 'fake-acp',
    args: [],
    spawnProcess: () => scripted.child,
  };
  const { messages, writer } = collectingWriter();
  try {
    await createAcpRuntime(preset).run('hello', { sessionId: 'app-usage', cwd: process.cwd() }, writer, runtimeContext);
    const budgetMessages = messages.filter((message) => message.kind === 'status' && message.text === 'token_budget');
    const finalBudget = budgetMessages[budgetMessages.length - 1]?.tokenBudget as Record<string, unknown>;
    assert.equal(finalBudget.used, 4096);
    assert.equal(finalBudget.total, 1048576);
    assert.equal(finalBudget.totalTokens, 236);
    assert.equal(finalBudget.inputTokens, 200);
    assert.equal(finalBudget.outputTokens, 36);
  } finally {
    await rm(acpTranscript.path(sessionId), { force: true });
  }
});

test('ACP abort wakes post-settle continuation immediately and preserves replacement run handle', async () => {
  const appSessionId = `abort-cont-${Date.now()}`;
  const firstSessionId = `${appSessionId}-first`;
  const secondSessionId = `${appSessionId}-second`;
  let firstInContinuation = false;
  let secondPromptStarted = false;
  let secondKilled = false;

  const firstAgent = scriptedChild((frame, { send }) => {
    if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
    if (frame.method === 'session/new') send({ id: frame.id, result: { sessionId: firstSessionId } });
    if (frame.method === 'session/prompt') {
      send({
        method: 'session/update',
        params: {
          sessionId: firstSessionId,
          update: { sessionUpdate: 'tool_call', toolCallId: 'bg-1', title: 'Background task', status: 'in_progress' },
        },
      });
      send({ id: frame.id, result: { stopReason: 'end_turn' } });
      firstInContinuation = true;
    }
  });
  const secondAgent = scriptedChild((frame, { send }) => {
    if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
    if (frame.method === 'session/new') send({ id: frame.id, result: { sessionId: secondSessionId } });
    if (frame.method === 'session/prompt') {
      secondPromptStarted = true;
    }
  });
  const originalSecondKill = secondAgent.child.kill.bind(secondAgent.child);
  secondAgent.child.kill = ((signal?: NodeJS.Signals | number) => {
    secondKilled = true;
    return originalSecondKill(signal);
  }) as typeof secondAgent.child.kill;

  let spawnIndex = 0;
  const runtime = createAcpRuntime({
    provider: 'antigravity',
    command: () => 'fake-acp',
    args: [],
    spawnProcess: () => (spawnIndex++ === 0 ? firstAgent.child : secondAgent.child),
    appendTranscript: async () => undefined,
  });

  const first = collectingWriter();
  const second = collectingWriter();
  const firstRun = runtime.run('first', { sessionId: appSessionId, cwd: process.cwd() }, first.writer, runtimeContext);
  await waitFor(() => firstInContinuation);

  const startedAt = Date.now();
  assert.equal(await runtime.abort(appSessionId), true);
  // Start replacement run before the first run's cleanup completes.
  const secondRun = runtime.run('second', { sessionId: appSessionId, cwd: process.cwd() }, second.writer, runtimeContext);
  await firstRun;
  assert.ok(Date.now() - startedAt < 2_000, 'abort must wake post-settle continuation promptly');

  await waitFor(() => secondPromptStarted);
  // First run's finally must not have deleted second run's activeRuns entry.
  assert.equal(await runtime.abort(appSessionId), true);
  await secondRun;
  assert.equal(secondKilled, true);
});

test('ACP post-settle continuation timeout fails the run with exit code 1', async () => {
  const sessionId = `timeout-${Date.now()}`;
  const scripted = scriptedChild((frame, { send }) => {
    if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
    if (frame.method === 'session/new') send({ id: frame.id, result: { sessionId } });
    if (frame.method === 'session/prompt') {
      send({
        method: 'session/update',
        params: {
          sessionId,
          update: { sessionUpdate: 'tool_call', toolCallId: 'bg-timeout', title: 'Stuck tool', status: 'in_progress' },
        },
      });
      send({ id: frame.id, result: { stopReason: 'end_turn' } });
    }
  });
  const runtime = createAcpRuntime({
    provider: 'antigravity',
    command: () => 'fake-acp',
    args: [],
    spawnProcess: () => scripted.child,
    appendTranscript: async () => undefined,
    postSettleTimeoutMs: 40,
  });
  const { messages, writer } = collectingWriter();
  await assert.rejects(
    runtime.run('wait', { sessionId: 'app-timeout', cwd: process.cwd() }, writer, runtimeContext),
    /timed out/,
  );
  assert.equal(messages.find((message) => message.kind === 'complete')?.exitCode, 1);
});

test('ACP serializes per-session transcript writes in receive order and drains before settle', async () => {
  const sessionId = `order-${Date.now()}`;
  const persistedChunks: string[] = [];
  let pendingWrites = 0;
  const scripted = scriptedChild((frame, { send }) => {
    if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
    if (frame.method === 'session/new') send({ id: frame.id, result: { sessionId } });
    if (frame.method === 'session/prompt') {
      for (const token of ['first', 'second', 'third', 'fourth']) {
        send({
          method: 'session/update',
          params: { sessionId, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: token } } },
        });
      }
      send({ id: frame.id, result: { stopReason: 'end_turn' } });
    }
  });
  const runtime = createAcpRuntime({
    provider: 'antigravity',
    command: () => 'fake-acp',
    args: [],
    spawnProcess: () => scripted.child,
    // Reverse delays: without a per-session queue, "fourth" would land before "first".
    appendTranscript: async (_sid, message) => {
      pendingWrites += 1;
      try {
        const delayMs = message.content === 'first' ? 35 : message.content === 'second' ? 20 : 5;
        await new Promise((resolve) => setTimeout(resolve, delayMs));
        if (message.kind === 'stream_delta' && message.content) {
          persistedChunks.push(message.content);
        }
      } finally {
        pendingWrites -= 1;
      }
    },
  });
  const { messages, writer } = collectingWriter();
  await runtime.run('hello', { sessionId: 'app-order', cwd: process.cwd() }, writer, runtimeContext);
  assert.equal(pendingWrites, 0, 'all transcript writes must drain before run settles');
  assert.deepEqual(persistedChunks, ['first', 'second', 'third', 'fourth']);
  assert.equal(messages.find((message) => message.kind === 'complete')?.exitCode, 0);
});

test('ACP routes transcript persistence failures from notifications into run error handling', async () => {
  const sessionId = `write-err-${Date.now()}`;
  const unhandled: unknown[] = [];
  const onUnhandled = (reason: unknown) => unhandled.push(reason);
  process.on('unhandledRejection', onUnhandled);
  const scripted = scriptedChild((frame, { send }) => {
    if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
    if (frame.method === 'session/new') send({ id: frame.id, result: { sessionId } });
    if (frame.method === 'session/prompt') {
      send({
        method: 'session/update',
        params: { sessionId, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'chunk' } } },
      });
      send({ id: frame.id, result: { stopReason: 'end_turn' } });
    }
  });
  const runtime = createAcpRuntime({
    provider: 'antigravity',
    command: () => 'fake-acp',
    args: [],
    spawnProcess: () => scripted.child,
    appendTranscript: async (_sid, message) => {
      if (message.kind === 'stream_delta') {
        throw new Error('disk full');
      }
    },
  });
  const { messages, writer } = collectingWriter();
  try {
    await assert.rejects(
      runtime.run('hello', { sessionId: 'app-write-err', cwd: process.cwd() }, writer, runtimeContext),
      /disk full/,
    );
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(unhandled, []);
    assert.equal(messages.find((message) => message.kind === 'error')?.content, 'disk full');
    assert.equal(messages.find((message) => message.kind === 'complete')?.exitCode, 1);
  } finally {
    process.off('unhandledRejection', onUnhandled);
  }
});

test('ACP acceptEdits auto-approves workspace commands and reads, and auto falls back to accept-edits', async () => {
  const cwd = '/workspace/project';
  const sessionId = `perm-${Date.now()}`;
  const setModes: string[] = [];
  const replies: Array<{ id: RpcFrame['id']; result: unknown }> = [];
  const scripted = scriptedChild((frame, { send }) => {
    if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
    if (frame.method === 'session/new') {
      send({
        id: frame.id,
        result: {
          sessionId,
          modes: { availableModes: [{ id: 'default' }, { id: 'accept-edits' }, { id: 'plan' }] },
        },
      });
    }
    if (frame.method === 'session/set_mode') {
      setModes.push(String((frame.params as { modeId?: string })?.modeId));
      send({ id: frame.id, result: {} });
    }
    if (frame.method === 'session/prompt') {
      send({
        id: 'perm-cmd',
        method: 'session/request_permission',
        params: {
          options: [{ optionId: 'allow', kind: 'allow_once' }, { optionId: 'deny', kind: 'reject_once' }],
          toolCall: { kind: 'execute', title: 'ls -la', rawInput: { CommandLine: 'ls -la' } },
        },
      });
      send({
        id: 'perm-outside',
        method: 'session/request_permission',
        params: {
          options: [{ optionId: 'allow', kind: 'allow_once' }, { optionId: 'deny', kind: 'reject_once' }],
          toolCall: { kind: 'edit', title: 'edit /etc/hosts', locations: [{ path: '/etc/hosts' }] },
        },
      });
      setTimeout(() => send({ id: frame.id, result: { stopReason: 'end_turn' } }), 40);
    }
    if (frame.id !== undefined && !frame.method) {
      replies.push({ id: frame.id, result: frame.result });
    }
  });

  const runtime = createAcpRuntime({
    ...antigravityPreset,
    command: () => 'fake-acp',
    assertAvailable: undefined,
    spawnProcess: () => scripted.child,
    appendTranscript: async () => undefined,
  });
  const { messages, writer } = collectingWriter();
  const runPromise = runtime.run(
    'check permissions',
    { sessionId: 'app-perm', cwd, permissionMode: 'acceptEdits' },
    writer,
    runtimeContext,
  );
  await new Promise((resolve) => setTimeout(resolve, 25));
  const pending = runtime.permissions!.listPending('app-perm') as Array<{ requestId: string }>;
  assert.equal(pending.length, 1, 'only outside-workspace edit should prompt');
  runtime.permissions!.resolve(pending[0].requestId, { allow: true });
  await runPromise;

  assert.deepEqual(setModes, ['accept-edits']);
  assert.equal(replies.find((r) => r.id === 'perm-cmd')?.result !== undefined, true);
  assert.equal(messages.filter((m) => m.kind === 'permission_request').length, 1);

  // Now verify `auto` falls back to `accept-edits` and auto-approves everything when `auto` is unavailable.
  const autoScripted = scriptedChild((frame, { send }) => {
    if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
    if (frame.method === 'session/new') {
      send({
        id: frame.id,
        result: {
          sessionId: `${sessionId}-auto`,
          modes: { availableModes: [{ id: 'default' }, { id: 'accept-edits' }, { id: 'plan' }] },
        },
      });
    }
    if (frame.method === 'session/set_mode') {
      setModes.push(String((frame.params as { modeId?: string })?.modeId));
      send({ id: frame.id, result: {} });
    }
    if (frame.method === 'session/prompt') {
      send({
        id: 'perm-auto-outside',
        method: 'session/request_permission',
        params: {
          options: [{ optionId: 'allow', kind: 'allow_once' }],
          toolCall: { kind: 'edit', locations: [{ path: '/etc/hosts' }] },
        },
      });
      setTimeout(() => send({ id: frame.id, result: { stopReason: 'end_turn' } }), 25);
    }
  });
  const autoRuntime = createAcpRuntime({
    ...antigravityPreset,
    command: () => 'fake-acp',
    assertAvailable: undefined,
    spawnProcess: () => autoScripted.child,
    appendTranscript: async () => undefined,
  });
  const autoOut = collectingWriter();
  await autoRuntime.run('auto run', { sessionId: 'app-auto', cwd, permissionMode: 'auto' }, autoOut.writer, runtimeContext);
  assert.deepEqual(setModes, ['accept-edits', 'accept-edits']);
  assert.equal(autoOut.messages.filter((m) => m.kind === 'permission_request').length, 0);
});

test('ACP steering dispatches concurrent session/prompt, echoes user messageId, and awaits all prompts', async () => {
  const sessionId = `steer-${Date.now()}`;
  const persisted: NormalizedMessage[] = [];
  const promptCalls: Array<{ id: RpcFrame['id']; text: string }> = [];
  let prompt1Id: RpcFrame['id'];

  const scripted = scriptedChild((frame, { send }) => {
    if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
    if (frame.method === 'session/new') send({ id: frame.id, result: { sessionId } });
    if (frame.method === 'session/prompt') {
      const text = (frame.params as { prompt?: Array<{ text?: string }> })?.prompt?.[0]?.text ?? '';
      promptCalls.push({ id: frame.id, text });
      if (promptCalls.length === 1) {
        prompt1Id = frame.id;
        send({
          method: 'session/update',
          params: { sessionId, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'part-1 ' } } },
        });
      } else {
        // Mirror real agy acp behavior: superseded prompt 1 resolves immediately, prompt 2 finishes later with usage.
        send({ id: prompt1Id, result: { stopReason: 'end_turn' } });
        setTimeout(() => {
          send({
            method: 'session/update',
            params: { sessionId, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'part-2' } } },
          });
          send({
            id: frame.id,
            result: { stopReason: 'end_turn', usage: { inputTokens: 10, outputTokens: 20, totalTokens: 30 } },
          });
        }, 30);
      }
    }
  });

  const runtime = createAcpRuntime({
    ...antigravityPreset,
    command: () => 'fake-acp',
    assertAvailable: undefined,
    spawnProcess: () => scripted.child,
    appendTranscript: async (_sid, message) => {
      persisted.push(message);
    },
  });

  assert.equal(await runtime.steer?.('missing-session', 'hello', { messageId: 'm0' }), false);

  const { messages, writer } = collectingWriter();
  const runPromise = runtime.run('first prompt', { sessionId: 'app-steer', cwd: process.cwd() }, writer, runtimeContext);

  // Wait until prompt 1 is in flight.
  await new Promise((resolve) => {
    const check = () => (promptCalls.length >= 1 ? resolve(undefined) : setTimeout(check, 5));
    check();
  });

  const accepted = await runtime.steer?.('app-steer', 'steer course', { messageId: 'steer-uuid-1' });
  assert.equal(accepted, true);
  assert.equal(await runtime.steer?.('app-steer', '   ', { messageId: 'steer-empty' }), false);

  await runPromise;

  assert.equal(promptCalls.length, 2);
  assert.equal(promptCalls[1].text, 'steer course');
  const steerEcho = messages.find((m) => m.kind === 'text' && m.role === 'user' && m.id === 'steer-uuid-1');
  assert.ok(steerEcho, 'steered user message must be emitted with exact messageId');
  assert.equal(steerEcho.content, 'steer course');
  assert.ok(persisted.some((m) => m.id === 'steer-uuid-1' && m.kind === 'text' && m.role === 'user'));
  assert.equal(messages.filter((m) => m.kind === 'stream_delta').map((m) => m.content).join(''), 'part-1 part-2');
  const budget = messages.find((m) => m.kind === 'status' && m.text === 'token_budget')?.tokenBudget as { totalTokens?: number } | undefined;
  assert.equal(budget?.totalTokens, 30);
  assert.equal(messages.find((m) => m.kind === 'complete')?.exitCode, 0);
  assert.equal(await runtime.steer?.('app-steer', 'too late', { messageId: 'steer-late' }), false);
});

test('ACP steering wakes post-settle background tool wait and runs steered prompt before completing', async () => {
  const sessionId = `steer-bg-${Date.now()}`;
  let promptCount = 0;
  const scripted = scriptedChild((frame, { send }) => {
    if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
    if (frame.method === 'session/new') send({ id: frame.id, result: { sessionId } });
    if (frame.method === 'session/prompt') {
      promptCount += 1;
      if (promptCount === 1) {
        send({
          method: 'session/update',
          params: { sessionId, update: { sessionUpdate: 'tool_call', toolCallId: 'bg-1', title: 'Background task', status: 'in_progress' } },
        });
        send({ id: frame.id, result: { stopReason: 'end_turn' } });
      } else {
        setTimeout(() => {
          send({
            method: 'session/update',
            params: { sessionId, update: { sessionUpdate: 'tool_call_update', toolCallId: 'bg-1', status: 'completed', rawOutput: 'done' } },
          });
          send({ method: 'session/update', params: { sessionId, update: { sessionUpdate: 'usage_update', used: 50, size: 1000 } } });
          send({ id: frame.id, result: { stopReason: 'end_turn' } });
        }, 20);
      }
    }
  });

  const runtime = createAcpRuntime({
    ...antigravityPreset,
    command: () => 'fake-acp',
    assertAvailable: undefined,
    spawnProcess: () => scripted.child,
    appendTranscript: async () => undefined,
    postSettleTimeoutMs: 500,
  });

  const { messages, writer } = collectingWriter();
  const runPromise = runtime.run('start bg', { sessionId: 'app-steer-bg', cwd: process.cwd() }, writer, runtimeContext);
  await new Promise((resolve) => setTimeout(resolve, 25));

  assert.equal(await runtime.steer?.('app-steer-bg', 'follow up', { messageId: 'steer-bg-1' }), true);
  await runPromise;

  assert.equal(promptCount, 2);
  assert.equal(messages.find((m) => m.kind === 'complete')?.exitCode, 0);
});

test('ACP runtime sends image and file blocks in run and steer and honors resumeFromScratch', async () => {
  const scratchDir = await mkdtemp(path.join(os.tmpdir(), 'acp-media-'));
  const sessionId = `media-${Date.now()}`;
  const resumeMethods: string[] = [];
  const promptPayloads: Array<Array<Record<string, unknown>>> = [];
  let promptCalls = 0;

  try {
    const imgPath = path.join(scratchDir, 'shot.png');
    const txtPath = path.join(scratchDir, 'notes.txt');
    const binPath = path.join(scratchDir, 'blob.bin');
    await writeFile(imgPath, Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));
    await writeFile(txtPath, 'hello embedded file\n', 'utf8');
    await writeFile(binPath, Buffer.from([0x00, 0x01, 0x02]));

    const built = await buildAcpPromptBlocks(
      'inspect these',
      {
        images: [{ path: imgPath, mimeType: 'image/png', name: 'shot.png' }],
        files: [
          { path: txtPath, mimeType: 'text/plain', name: 'notes.txt' },
          { path: binPath, mimeType: 'application/octet-stream', name: 'blob.bin' },
        ],
      },
      scratchDir,
    );
    assert.equal(built.blocks[0]?.type, 'text');
    assert.ok(String((built.blocks[0] as { text?: string }).text).includes('<files_input>'));
    assert.equal(built.blocks[1]?.type, 'image');
    assert.equal(built.blocks[2]?.type, 'resource');
    assert.equal(built.blocks[3]?.type, 'resource_link');

    const scripted = scriptedChild((frame, { send }) => {
      if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
      if (frame.method === 'session/new' || frame.method === 'session/resume') {
        resumeMethods.push(frame.method);
        send({ id: frame.id, result: { sessionId } });
      }
      if (frame.method === 'session/prompt') {
        promptCalls += 1;
        const prompt = (frame.params as { prompt?: Array<Record<string, unknown>> })?.prompt ?? [];
        promptPayloads.push(prompt);
        if (promptCalls === 1) {
          // Wait until steer prompt arrives before completing first run.
          setTimeout(() => send({ id: frame.id, result: { stopReason: 'end_turn' } }), 40);
        } else {
          send({ id: frame.id, result: { stopReason: 'end_turn' } });
        }
      }
    });

    const persisted: NormalizedMessage[] = [];
    const runtime = createAcpRuntime({
      ...antigravityPreset,
      command: () => 'fake-acp',
      assertAvailable: undefined,
      spawnProcess: () => scripted.child,
      appendTranscript: async (_sid, message) => {
        persisted.push(message);
      },
    });

    const { messages, writer } = collectingWriter();
    const runPromise = runtime.run(
      'check files',
      {
        sessionId: 'app-media',
        cwd: scratchDir,
        resumeFromScratch: true,
        images: [{ path: imgPath, mimeType: 'image/png', name: 'shot.png' }],
        files: [{ path: txtPath, mimeType: 'text/plain', name: 'notes.txt' }],
      },
      writer,
      { ...runtimeContext, resolveProviderSessionId: () => 'old-provider-session' },
    );

    await waitFor(() => promptPayloads.length >= 1);
    const steered = await runtime.steer?.('app-media', 'also look here', {
      messageId: 'steer-media-1',
      images: [{ path: imgPath, mimeType: 'image/png', name: 'shot.png' }],
    });
    assert.equal(steered, true);
    await runPromise;

    assert.deepEqual(resumeMethods, ['session/new'], 'resumeFromScratch must bypass session/resume');
    assert.equal(promptPayloads.length, 2);
    assert.equal(promptPayloads[0]?.some((b) => b.type === 'image'), true);
    assert.equal(promptPayloads[0]?.some((b) => b.type === 'resource'), true);
    assert.equal(promptPayloads[1]?.some((b) => b.type === 'image'), true);
    const persistedUser = persisted.find((m) => m.kind === 'text' && m.role === 'user' && m.content === 'check files');
    assert.ok(Array.isArray(persistedUser?.images) && persistedUser.images.length === 1);
    assert.ok(Array.isArray(persistedUser?.files) && persistedUser.files.length === 1);
    const echoedSteer = messages.find((m) => m.id === 'steer-media-1');
    assert.ok(Array.isArray(echoedSteer?.images) && echoedSteer.images.length === 1);
  } finally {
    await rm(scratchDir, { recursive: true, force: true });
  }
});

test('AcpSessionsProvider collapses thinking chunks, exposes tokenUsage, and gates edit/fork anchors', async () => {
  const scratchDir = await mkdtemp(path.join(os.tmpdir(), 'acp-history-collapse-'));
  const transcriptPath = path.join(scratchDir, 's.jsonl');
  try {
    const rows = [
      { id: 'u1', kind: 'text', role: 'user', content: 'first', sessionId: 's', provider: 'antigravity', timestamp: '2026-01-01T00:00:01Z' },
      { kind: 'thinking', role: 'assistant', content: 'step ', sessionId: 's', provider: 'antigravity', timestamp: '2026-01-01T00:00:02Z' },
      { kind: 'thinking', role: 'assistant', content: 'one', sessionId: 's', provider: 'antigravity', timestamp: '2026-01-01T00:00:03Z' },
      { kind: 'stream_delta', content: 'reply ', sessionId: 's', provider: 'antigravity', timestamp: '2026-01-01T00:00:04Z' },
      { kind: 'stream_delta', content: 'one', sessionId: 's', provider: 'antigravity', timestamp: '2026-01-01T00:00:05Z' },
      { id: 'u2', kind: 'text', role: 'user', content: 'second', sessionId: 's', provider: 'antigravity', timestamp: '2026-01-01T00:00:06Z' },
      { kind: 'status', text: 'token_budget', tokenBudget: { used: 300, total: 1000 }, sessionId: 's', provider: 'antigravity' },
      { kind: 'status', text: 'token_budget', tokenBudget: { used: 300, total: 1000, inputTokens: 200, outputTokens: 100, totalTokens: 300 }, sessionId: 's', provider: 'antigravity' },
    ];
    await writeFile(transcriptPath, `${rows.map((r) => JSON.stringify(r)).join('\n')}\n`, 'utf8');

    const sessions = new AcpSessionsProvider('antigravity', {
      annotateAnchors: true,
      supportsAnchorEditing: true,
    });
    const history = await sessions.fetchHistory('app-s', { transcriptPath, limit: null, offset: 0 });
    assert.deepEqual(history.messages.map((m) => [m.kind, m.content]), [
      ['text', 'first'],
      ['thinking', 'step one'],
      ['text', 'reply one'],
      ['text', 'second'],
    ]);
    assert.equal(history.messages[0]?.transcriptAnchorId, 'u1');
    assert.equal(history.messages[0]?.canEdit, true);
    assert.equal(history.messages[0]?.canFork, false);
    assert.equal(history.messages[3]?.transcriptAnchorId, 'u2');
    assert.equal(history.messages[3]?.canEdit, false);
    assert.equal(history.messages[3]?.canFork, true);
    const usage = history.tokenUsage as { used?: number; inputTokens?: number; outputTokens?: number } | undefined;
    assert.equal(usage?.used, 300);
    assert.equal(usage?.inputTokens, 200);
    assert.equal(usage?.outputTokens, 100);
  } finally {
    await rm(scratchDir, { recursive: true, force: true });
  }
});

test('ACP 1-slot warm process reuses initialized child, invalidates on config change, and disposes on abort or idle TTL', async () => {
  const scratchHome = await mkdtemp(path.join(os.tmpdir(), 'acp-warm-'));
  const origHomedir = os.homedir;
  (os as { homedir: () => string }).homedir = () => scratchHome;
  const cfgPath = path.join(scratchHome, '.gemini', 'config', 'mcp_config.json');
  await mkdir(path.dirname(cfgPath), { recursive: true });
  await writeFile(cfgPath, '{"mcpServers":{}}\n', 'utf8');

  let spawns = 0;
  let initCalls = 0;
  let closeCalls = 0;
  const children: Array<{ killed: boolean }> = [];
  const methodsPerChild: string[][] = [];

  const preset: AcpProviderPreset = {
    provider: 'antigravity',
    command: () => 'fake-acp',
    args: [],
    warmProcess: {
      idleTtlMs: 80,
      fingerprintPaths: [['.gemini', 'config', 'mcp_config.json']],
      allowCustomSpawn: true,
    },
    appendTranscript: async () => undefined,
    spawnProcess: () => {
      const idx = spawns++;
      const calls: string[] = [];
      methodsPerChild.push(calls);
      const scripted = scriptedChild((frame, { send }) => {
        if (frame.method) calls.push(frame.method);
        if (frame.method === 'initialize') {
          initCalls += 1;
          send({ id: frame.id, result: { protocolVersion: 1 } });
        }
        if (frame.method === 'session/new') send({ id: frame.id, result: { sessionId: `warm-s-${idx}` } });
        if (frame.method === 'session/resume') send({ id: frame.id, result: { sessionId: (frame.params as { sessionId?: string })?.sessionId } });
        if (frame.method === 'session/close') {
          closeCalls += 1;
          send({ id: frame.id, result: {} });
        }
        if (frame.method === 'session/fork') send({ id: frame.id, result: { sessionId: `warm-fork-${idx}` } });
        if (frame.method === 'session/prompt') {
          const text = (frame.params as { prompt?: Array<{ text?: string }> })?.prompt?.[0]?.text ?? '';
          if (text === 'hang') return; // Wait for abort.
          send({ id: frame.id, result: { stopReason: 'end_turn' } });
        }
      });
      children.push(scripted.child);
      return scripted.child;
    },
  };

  try {
    const runtime = createAcpRuntime(preset);
    // Run 1 spawns child 0 and keeps it warm after session/close.
    await runtime.run('first', { sessionId: 'app-warm-1', cwd: scratchHome }, collectingWriter().writer, runtimeContext);
    assert.equal(spawns, 1);
    assert.equal(initCalls, 1);
    assert.equal(closeCalls, 1);
    assert.equal(children[0]?.killed, false);

    // Run 2 reuses child 0 without another spawn or initialize, and resumes warm-s-0.
    await runtime.run('second', { sessionId: 'app-warm-1', cwd: scratchHome }, collectingWriter().writer, {
      ...runtimeContext,
      resolveProviderSessionId: () => 'warm-s-0',
    });
    assert.equal(spawns, 1);
    assert.equal(initCalls, 1);
    assert.equal(closeCalls, 2);

    // forkAcpSession also reuses child 0 and closes the forked session cleanly.
    const forkedId = await forkAcpSession(preset, { sessionId: 'warm-s-0', cwd: scratchHome });
    assert.equal(forkedId, 'warm-fork-0');
    assert.equal(spawns, 1);
    assert.equal(closeCalls, 3);
    assert.ok(methodsPerChild[0]?.includes('session/fork'));

    // Changing fingerprinted MCP config invalidates child 0 and spawns child 1.
    await writeFile(cfgPath, '{"mcpServers":{"x":{"serverUrl":"https://x"}}}\n', 'utf8');
    await runtime.run('after-cfg', { sessionId: 'app-warm-2', cwd: scratchHome }, collectingWriter().writer, runtimeContext);
    assert.equal(spawns, 2);
    assert.equal(children[0]?.killed, true);
    assert.equal(children[1]?.killed, false);

    // Wait past idle TTL (80ms) -> child 1 is disposed automatically.
    await new Promise((resolve) => setTimeout(resolve, 140));
    assert.equal(children[1]?.killed, true);

    // Aborted run spawns child 2 and never returns it to pool.
    const abortRun = runtime.run('hang', { sessionId: 'app-warm-abort', cwd: scratchHome }, collectingWriter().writer, runtimeContext);
    await waitFor(() => methodsPerChild[2]?.includes('session/prompt') ?? false);
    assert.equal(await runtime.abort('app-warm-abort'), true);
    await abortRun;
    assert.equal(spawns, 3);
    assert.equal(children[2]?.killed, true);
  } finally {
    disposeWarmAcpProcesses();
    (os as { homedir: () => string }).homedir = origHomedir;
    await rm(scratchHome, { recursive: true, force: true });
  }
});

test('ACP validation hardening: acceptEdits rejects empty/unknown tools, media filters disallowed paths, and initialize is abortable with error/complete frames', async () => {
  const cwd = '/workspace/project';
  // High #1: empty paths / unknown kinds / delete must NEVER be auto-approved in acceptEdits.
  assert.equal(shouldAutoApproveAcceptEdits({ cwd, params: { toolCall: { kind: 'other' } } }), false);
  assert.equal(shouldAutoApproveAcceptEdits({ cwd, params: { toolCall: { kind: '' } } }), false);
  assert.equal(shouldAutoApproveAcceptEdits({ cwd, params: { toolCall: { kind: 'edit' } } }), false);
  assert.equal(shouldAutoApproveAcceptEdits({ cwd, params: { toolCall: { kind: 'delete', locations: [{ path: '/workspace/project/a.ts' }] } } }), false);
  assert.equal(shouldAutoApproveAcceptEdits({ cwd, params: { toolCall: { kind: 'write', locations: [{ path: '/workspace/project/a.ts' }] } } }), true);

  // Medium #4: buildAcpPromptBlocks strips disallowed paths from <files_input> and returned descriptors.
  const scratchDir = await mkdtemp(path.join(os.tmpdir(), 'acp-trust-'));
  try {
    const allowedTxt = path.join(scratchDir, 'ok.txt');
    await writeFile(allowedTxt, 'ok', 'utf8');
    const built = await buildAcpPromptBlocks(
      'read this',
      {
        images: [{ path: '/etc/passwd', mimeType: 'image/png' }],
        files: [
          { path: '/etc/passwd', mimeType: 'text/plain', name: 'passwd' },
          { path: allowedTxt, mimeType: 'text/plain', name: 'ok.txt' },
        ],
      },
      scratchDir,
    );
    const promptText = String((built.blocks[0] as { text?: string }).text ?? '');
    assert.equal(promptText.includes('/etc/passwd'), false);
    assert.equal(promptText.includes('ok.txt'), true);
    assert.deepEqual(built.images, []);
    assert.equal(built.files.length, 1);
  } finally {
    await rm(scratchDir, { recursive: true, force: true });
  }

  // High #2: abort during hanging initialize works AND failed initialize emits error + complete + stream_end.
  const hangingInit = scriptedChild(() => { /* never responds to initialize */ });
  const abortRuntime = createAcpRuntime({
    provider: 'antigravity',
    command: () => 'fake-acp',
    args: [],
    spawnProcess: () => hangingInit.child,
    appendTranscript: async () => undefined,
  });
  const abortOut = collectingWriter();
  const abortPromise = abortRuntime.run('hello', { sessionId: 'app-init-abort', cwd: process.cwd() }, abortOut.writer, runtimeContext);
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(await abortRuntime.abort('app-init-abort'), true);
  await abortPromise;
  assert.equal(hangingInit.child.killed, true);

  const failingInit = scriptedChild((frame, { send }) => {
    if (frame.method === 'initialize') {
      send({ id: frame.id, error: { code: -32000, message: 'boom init' } } as unknown as RpcFrame);
    }
  });
  const failRuntime = createAcpRuntime({
    provider: 'antigravity',
    command: () => 'fake-acp',
    args: [],
    spawnProcess: () => failingInit.child,
    appendTranscript: async () => undefined,
  });
  const failOut = collectingWriter();
  await assert.rejects(
    failRuntime.run('hello', { sessionId: 'app-init-fail', cwd: process.cwd() }, failOut.writer, runtimeContext),
    /boom init/,
  );
  assert.ok(failOut.messages.some((m) => m.kind === 'error'));
  assert.equal(failOut.messages.find((m) => m.kind === 'complete')?.exitCode, 1);
  assert.ok(failOut.messages.some((m) => m.kind === 'stream_end'));

  // Medium #5: warm spawn uses os.homedir() cwd and retries once if cached warm slot dies on reuse.
  const spawnCwds: string[] = [];
  let warmSpawnCount = 0;
  let warmChild0Exit: ((code: number) => void) | null = null;
  const retryPreset: AcpProviderPreset = {
    provider: 'antigravity',
    command: () => 'fake-acp',
    args: [],
    warmProcess: { idleTtlMs: 5000, allowCustomSpawn: true },
    appendTranscript: async () => undefined,
    spawnProcess: (_cmd, _args, opts) => {
      spawnCwds.push(opts.cwd);
      const idx = warmSpawnCount++;
      const scripted = scriptedChild((frame, { send, exit }) => {
        if (idx === 0) warmChild0Exit = (code) => exit(code);
        if (frame.method === 'initialize') send({ id: frame.id, result: { protocolVersion: 1 } });
        if (frame.method === 'session/new') send({ id: frame.id, result: { sessionId: `retry-s-${idx}` } });
        if (frame.method === 'session/resume') {
          if (idx === 0) {
            // Simulate cached warm process dying right as session/resume arrives.
            exit(1);
            return;
          }
          send({ id: frame.id, result: { sessionId: 'retry-s-0' } });
        }
        if (frame.method === 'session/close') send({ id: frame.id, result: {} });
        if (frame.method === 'session/prompt') send({ id: frame.id, result: { stopReason: 'end_turn' } });
      });
      return scripted.child;
    },
  };
  try {
    const retryRuntime = createAcpRuntime(retryPreset);
    await retryRuntime.run('first', { sessionId: 'app-retry', cwd: '/tmp' }, collectingWriter().writer, runtimeContext);
    assert.equal(spawnCwds[0], os.homedir());
    assert.ok(warmChild0Exit !== null);
    await retryRuntime.run('second', { sessionId: 'app-retry', cwd: '/tmp' }, collectingWriter().writer, {
      ...runtimeContext,
      resolveProviderSessionId: () => 'retry-s-0',
    });
    assert.equal(warmSpawnCount, 2, 'must respawn once when cached warm process dies on reuse');
  } finally {
    disposeWarmAcpProcesses();
  }
});
