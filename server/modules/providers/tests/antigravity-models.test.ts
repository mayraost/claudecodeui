import { EventEmitter } from 'node:events';
import { PassThrough } from 'node:stream';
import assert from 'node:assert/strict';
import test from 'node:test';

import { createAcpModelCache } from '@/modules/providers/acp/acp-model-cache.js';
import { AcpProvider } from '@/modules/providers/acp/acp-provider.js';
import { createAcpRuntime, parseAcpModels } from '@/modules/providers/acp/acp-runtime.js';
import { createAcpAccountProbe } from '@/modules/providers/acp/acp-account.js';
import { parseAntigravityModelsOutput } from '@/modules/providers/list/antigravity/antigravity-model-cache.js';

const AGY_164_MODELS_STDOUT = [
  'gemini-4-neon-high\tGemini Neon (High)',
  'gemini-4-neon-xhigh\tGemini Neon (XHigh)',
  'gemini-4-neon-medium\tGemini Neon (Medium)',
  'gemini-4-neon-low\tGemini Neon (Low)',
  'gemini-4-carbon-medium\tGemini Carbon (Medium)',
  'gemini-4-carbon-high\tGemini Carbon (High)',
  'gemini-4-carbon-low\tGemini Carbon (Low)',
  'gemini-helium-high\tGemini Helium (High)',
  'gemini-helium-xhigh\tGemini Helium (XHigh)',
  'gemini-helium-medium\tGemini Helium (Medium)',
  'gemini-helium-low\tGemini Helium (Low)',
  'gemini-4-hydrogen-high\tGemini Hydrogen (High)',
  'gemini-4-hydrogen-xhigh\tGemini Hydrogen (XHigh)',
  'gemini-4-hydrogen-medium\tGemini Hydrogen (Medium)',
  'gemini-4-hydrogen-low\tGemini Hydrogen (Low)',
  'gemini-pro-orchestrator-neon\tOrchestrator (Neon)',
  'gemini-pro-orchestrator\tOrchestrator (Carbon)',
  'claude-opus-5-5-low\tClaude Opus 5.5 (Low)',
  'claude-opus-5-5-medium\tClaude Opus 5.5 (Medium)',
  'claude-opus-5-5-high\tClaude Opus 5.5 (High)',
  'claude-sonnet-5-5-low\tClaude Sonnet 5.5 (Low)',
  'claude-sonnet-5-5-medium\tClaude Sonnet 5.5 (Medium)',
  'claude-sonnet-5-5-high\tClaude Sonnet 5.5 (High)',
].join('\n');

test('parseAntigravityModelsOutput groups agy 1.6.4 effort variants without duplicates', () => {
  const parsed = parseAntigravityModelsOutput(`\r⠋ Fetching...\r${AGY_164_MODELS_STDOUT}\n`);
  assert.equal(parsed.selected, 'gemini-4-neon');
  assert.equal(parsed.values.length, 8);
  assert.deepEqual(parsed.values.map((m) => m.value), [
    'gemini-4-neon',
    'gemini-4-carbon',
    'gemini-helium',
    'gemini-4-hydrogen',
    'gemini-pro-orchestrator-neon',
    'gemini-pro-orchestrator',
    'claude-opus-5-5',
    'claude-sonnet-5-5',
  ]);
  const neon = parsed.values.find((m) => m.value === 'gemini-4-neon')!;
  assert.equal(neon.label, 'Gemini Neon');
  assert.deepEqual(neon.effort, {
    default: 'high',
    values: [{ value: 'low' }, { value: 'medium' }, { value: 'high' }, { value: 'xhigh' }],
  });
  const carbon = parsed.values.find((m) => m.value === 'gemini-4-carbon')!;
  assert.deepEqual(carbon.effort, {
    default: 'high',
    values: [{ value: 'low' }, { value: 'medium' }, { value: 'high' }],
  });
  const orchestrator = parsed.values.find((m) => m.value === 'gemini-pro-orchestrator-neon')!;
  assert.equal(orchestrator.effort, undefined);
  assert.equal(orchestrator.label, 'Orchestrator (Neon)');
});

test('parseAntigravityModelsOutput keeps single-variant entries intact', () => {
  const parsed = parseAntigravityModelsOutput('solo-model-high\tSolo Model (High)\n');
  assert.deepEqual(parsed.values, [{ value: 'solo-model-high', label: 'Solo Model (High)' }]);
  assert.equal(parsed.selected, 'solo-model-high');
});

test('parseAcpModels deduplicates configOptions base models and folds variant efforts', () => {
  const parsed = parseAcpModels({
    sessionId: 's-1',
    models: {
      currentModelId: 'gemini-4-neon-high',
      availableModels: [
        { modelId: 'gemini-4-neon-low', name: 'Gemini Neon (Low)' },
        { modelId: 'gemini-4-neon-medium', name: 'Gemini Neon (Medium)' },
        { modelId: 'gemini-4-neon-high', name: 'Gemini Neon (High)' },
        { modelId: 'gemini-4-neon-xhigh', name: 'Gemini Neon (XHigh)' },
        { modelId: 'gemini-4-carbon-low', name: 'Gemini Carbon (Low)' },
        { modelId: 'gemini-4-carbon-medium', name: 'Gemini Carbon (Medium)' },
        { modelId: 'gemini-4-carbon-high', name: 'Gemini Carbon (High)' },
        { modelId: 'gemini-pro-orchestrator', name: 'Orchestrator (Carbon)' },
      ],
    },
    configOptions: [
      {
        id: 'model',
        currentValue: 'gemini-4-neon',
        options: [
          { value: 'gemini-4-neon', name: 'Gemini Neon' },
          { value: 'gemini-4-carbon', name: 'Gemini Carbon' },
          { value: 'gemini-pro-orchestrator', name: 'Orchestrator (Carbon)' },
        ],
      },
      {
        id: 'thought_level',
        currentValue: 'high',
        options: [
          { value: 'low', name: 'Low' },
          { value: 'medium', name: 'Medium' },
          { value: 'high', name: 'High' },
          { value: 'xhigh', name: 'Extra' },
        ],
      },
    ],
  });
  assert.equal(parsed.selected, 'gemini-4-neon');
  assert.equal(parsed.values.length, 3);
  assert.deepEqual(parsed.values[0]?.effort, {
    default: 'high',
    values: [{ value: 'low' }, { value: 'medium' }, { value: 'high' }, { value: 'xhigh' }],
  });
  assert.deepEqual(parsed.values[1]?.effort, {
    default: 'high',
    values: [{ value: 'low' }, { value: 'medium' }, { value: 'high' }],
  });
  assert.equal(parsed.values[2]?.effort, undefined);
});

test('parseAcpModels falls back to availableModels when configOptions has no model list', () => {
  const parsed = parseAcpModels({
    sessionId: 's-2',
    models: {
      currentModelId: 'b',
      availableModels: [
        { modelId: 'a', name: 'Model A' },
        { modelId: 'b', name: 'Model B' },
      ],
    },
  });
  assert.equal(parsed.selected, 'b');
  assert.deepEqual(parsed.values, [
    { value: 'a', label: 'Model A' },
    { value: 'b', label: 'Model B' },
  ]);
});

test('AcpProviderModels discovers lazily, caches results, and refreshes on demand', async () => {
  let calls = 0;
  const cache = createAcpModelCache({ OPTIONS: [{ value: 'fallback', label: 'Fallback' }], DEFAULT: 'fallback' });
  const preset = { provider: 'antigravity' as const, command: () => 'agy', args: ['acp'], updateModels: cache.update };
  const provider = new AcpProvider({
    preset,
    label: 'Test ACP',
    models: cache,
    discoverModels: async () => {
      calls += 1;
      return {
        values: [{ value: `model-${calls}`, label: `Model ${calls}` }],
        selected: `model-${calls}`,
      };
    },
    account: createAcpAccountProbe({ preset, signInHint: 'hint' }),
    authMethod: 'test',
    mcpConfig: ['.test', 'mcp.json'],
    skillDirs: { project: ['.test'], user: ['.test'] },
  });

  const first = await provider.models.getSupportedModels();
  assert.equal(first.DEFAULT, 'model-1');
  const second = await provider.models.getSupportedModels();
  assert.equal(second.DEFAULT, 'model-1');
  assert.equal(calls, 1);

  const refreshed = await provider.models.refreshSupportedModels!();
  assert.equal(refreshed.DEFAULT, 'model-2');
  assert.equal(calls, 2);
});

test('parseAntigravityModelsOutput also accepts space-aligned TTY output', () => {
  const parsed = parseAntigravityModelsOutput([
    'gemini-4-neon-high            Gemini Neon (High)',
    'gemini-4-neon-low             Gemini Neon (Low)',
    'gemini-pro-orchestrator-neon  Orchestrator (Neon)',
  ].join('\n'));
  assert.deepEqual(parsed.values.map((m) => m.value), ['gemini-4-neon', 'gemini-pro-orchestrator-neon']);
  assert.deepEqual(parsed.values[0]?.effort?.values, [{ value: 'low' }, { value: 'high' }]);
  assert.equal(parsed.values[1]?.effort, undefined);
});

test('ACP runtime skips thought_level when unsupported by the chosen model', async () => {
  const sentConfigs: Array<{ configId: string; value: string }> = [];
  const runCase = async (model: string, effort: string) => {
    sentConfigs.length = 0;
    const runtime = createAcpRuntime({
      provider: 'antigravity',
      command: () => 'agy',
      args: ['acp'],
      appendTranscript: async () => {},
      spawnProcess: () => {
        const proc = new EventEmitter() as any;
        proc.stdin = new PassThrough();
        proc.stdout = new PassThrough();
        proc.stderr = new PassThrough();
        proc.killed = false;
        proc.kill = () => { proc.killed = true; proc.emit('exit', 0, null); };
        let buf = '';
        proc.stdin.on('data', (chunk: Buffer) => {
          buf += chunk.toString('utf8');
          const lines = buf.split('\n');
          buf = lines.pop() ?? '';
          for (const line of lines) {
            if (!line.trim()) continue;
            const msg = JSON.parse(line);
            const reply = (result: unknown) => proc.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id: msg.id, result })}\n`);
            if (msg.method === 'initialize') reply({ protocolVersion: 1 });
            else if (msg.method === 'session/new') {
              reply({
                sessionId: 's-cfg',
                models: {
                  currentModelId: 'gemini-4-neon-high',
                  availableModels: [
                    { modelId: 'gemini-4-neon-low', name: 'Gemini Neon (Low)' },
                    { modelId: 'gemini-4-neon-high', name: 'Gemini Neon (High)' },
                    { modelId: 'gemini-4-neon-xhigh', name: 'Gemini Neon (XHigh)' },
                    { modelId: 'claude-opus-5-5-low', name: 'Claude Opus 5.5 (Low)' },
                    { modelId: 'claude-opus-5-5-high', name: 'Claude Opus 5.5 (High)' },
                    { modelId: 'gemini-pro-orchestrator-neon', name: 'Orchestrator (Neon)' },
                  ],
                },
                configOptions: [
                  {
                    id: 'model',
                    currentValue: 'gemini-4-neon',
                    options: [
                      { value: 'gemini-4-neon', name: 'Gemini Neon' },
                      { value: 'claude-opus-5-5', name: 'Claude Opus 5.5' },
                      { value: 'gemini-pro-orchestrator-neon', name: 'Orchestrator (Neon)' },
                    ],
                  },
                  {
                    id: 'thought_level',
                    currentValue: 'high',
                    options: [{ value: 'low' }, { value: 'high' }, { value: 'xhigh' }],
                  },
                ],
              });
            } else if (msg.method === 'session/set_config_option') {
              sentConfigs.push({ configId: msg.params.configId, value: msg.params.value });
              reply({});
            } else if (msg.method === 'session/prompt') {
              reply({ stopReason: 'end_turn' });
            }
          }
        });
        return proc;
      },
    });
    await runtime.run(
      'hello',
      { cwd: '/tmp', model, effort },
      { send: () => {}, setSessionId: () => {} },
      {
        resolveProviderSessionId: () => null,
        resolveResumeModel: async (_id, m) => m ?? undefined,
        getProviderModels: async () => ({ OPTIONS: [], DEFAULT: '' }),
        normalizeMessage: (m) => m as any,
        isProviderInstalled: async () => true,
      },
    );
    return [...sentConfigs];
  };

  assert.deepEqual(await runCase('gemini-4-neon', 'xhigh'), [
    { configId: 'model', value: 'gemini-4-neon' },
    { configId: 'thought_level', value: 'xhigh' },
  ]);
  assert.deepEqual(await runCase('gemini-pro-orchestrator-neon', 'high'), [
    { configId: 'model', value: 'gemini-pro-orchestrator-neon' },
  ]);
  assert.deepEqual(await runCase('claude-opus-5-5', 'xhigh'), [
    { configId: 'model', value: 'claude-opus-5-5' },
  ]);
});
