import { AcpProvider, type AcpProviderDefinition } from '@/modules/providers/acp/acp-provider.js';

import { antigravityAccountProbe } from './antigravity-account.js';
import { antigravityModelCache, discoverAntigravityModels } from './antigravity-model-cache.js';
import { antigravityPreset, resolveAntigravityBinary } from './antigravity-preset.js';
import {
  AntigravityForkProvider,
  AntigravitySessionSynchronizer,
  readAntigravityBrainHistory,
} from './antigravity-sessions.js';

export const antigravityDefinition: AcpProviderDefinition = {
  preset: antigravityPreset,
  label: 'Antigravity CLI',
  models: antigravityModelCache,
  discoverModels: () => discoverAntigravityModels(resolveAntigravityBinary),
  account: antigravityAccountProbe,
  authMethod: 'agy',
  mcpConfig: ['.gemini', 'config', 'mcp_config.json'],
  mcpTransports: ['stdio', 'http'],
  httpUrlField: 'serverUrl',
  sessions: {
    readFallbackTranscript: readAntigravityBrainHistory,
    annotateAnchors: true,
    supportsAnchorEditing: true,
  },
  createFork: (sessions) => new AntigravityForkProvider(antigravityPreset, sessions),
  createSessionSynchronizer: () => new AntigravitySessionSynchronizer(),
  skillDirs: { project: ['.agents', 'skills'], user: ['.gemini', 'config', 'skills'] },
};

export class AntigravityProvider extends AcpProvider {
  constructor() { super(antigravityDefinition); }
}
