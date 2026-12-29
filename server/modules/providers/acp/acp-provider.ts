import os from 'node:os';
import path from 'node:path';

import { AbstractProvider } from '@/modules/providers/shared/base/abstract.provider.js';
import { McpProvider } from '@/modules/providers/shared/mcp/mcp.provider.js';
import { SkillsProvider } from '@/modules/providers/shared/skills/skills.provider.js';
import type {
  IProviderAuth,
  IProviderFork,
  IProviderMcp,
  IProviderModels,
  IProviderRuntime,
  IProviderSessionSynchronizer,
  IProviderSessions,
  IProviderSkills,
} from '@/shared/interfaces.js';
import type {
  CliVersionProbe,
  LLMProvider,
  McpScope,
  McpTransport,
  ProviderAuthStatus,
  ProviderCurrentActiveModel,
  ProviderModelOption,
  ProviderModelsDefinition,
  ProviderMcpServer,
  ProviderSkillSource,
  UpsertProviderMcpServerInput,
} from '@/shared/types.js';
import {
  AppError,
  isNewerVersion,
  probeCliVersion,
  readJsonConfig,
  readStringArray,
  readStringRecord,
  writeJsonConfig,
} from '@/shared/utils.js';

import type { AcpAccountProbe } from './acp-account.js';
import type { AcpModelCache } from './acp-model-cache.js';
import { createAcpRuntime, type AcpProviderPreset } from './acp-runtime.js';
import { AcpSessionsProvider, type AcpSessionsOptions } from './acp-sessions.provider.js';

/**
 * Everything CloudCLI needs to run one ACP agent as a provider. Adding an ACP
 * harness takes one definition (with its preset, account probe and model
 * cache) and a subclass of AcpProvider, plus the places that list providers by
 * name: the `LLMProvider` union (server/shared/types.ts and src/shared/types.ts),
 * provider.registry.ts, a database migration widening the provider CHECK
 * constraints (server/modules/database), the provider services that switch on
 * the id (capabilities, CLI, usage), and the frontend's provider lists, logo,
 * labels and i18n strings.
 */
export type AcpProviderDefinition = {
  /** Runtime preset: command, args, permission and model/effort mapping. */
  preset: AcpProviderPreset;
  /** Human name of the CLI, used in status and error messages, e.g. "Antigravity CLI". */
  label: string;
  models: AcpModelCache;
  account: AcpAccountProbe;
  /** Shown as the auth method when signed in. */
  authMethod: string;
  /**
   * The agent's stdio `mcpServers` JSON config, relative to home. Used by the
   * default MCP provider (user scope, stdio only, Gemini-style JSON).
   */
  mcpConfig: string[];
  /** MCP transports supported by the default JSON config provider (default: stdio). */
  mcpTransports?: McpTransport[];
  /** Property name holding the HTTP endpoint URL in the JSON config (default: 'url'). */
  httpUrlField?: 'url' | 'serverUrl';
  /** Replaces the default MCP provider for agents with a different config layout. */
  createMcp?(provider: LLMProvider): IProviderMcp;
  /** Optional CLI-based model discovery (avoids creating an ACP probe session). */
  discoverModels?(): Promise<{ values: ProviderModelOption[]; selected?: string }>;
  /** Optional history/anchor configuration for AcpSessionsProvider. */
  sessions?: AcpSessionsOptions;
  /** Optional session fork adapter (when the ACP agent implements session/fork). */
  createFork?(sessions: IProviderSessions): IProviderFork;
  /** Optional synchronizer overriding the default no-op synchronizer. */
  createSessionSynchronizer?(provider: LLMProvider): IProviderSessionSynchronizer;
  /** Skill roots: project-relative and home-relative directories. */
  skillDirs: { project: string[]; user: string[] };
};

class AcpProviderAuth implements IProviderAuth {
  private readonly definition: AcpProviderDefinition;

  constructor(definition: AcpProviderDefinition) {
    this.definition = definition;
  }

  checkInstalled(): CliVersionProbe {
    return probeCliVersion(this.definition.preset.command());
  }

  async getStatus(options?: { force?: boolean }): Promise<ProviderAuthStatus> {
    const { preset, label, account: probe, authMethod } = this.definition;
    const { installed, exitCode, version: installedVersion } = this.checkInstalled();
    const minimum = preset.minimumVersion;
    const versionSupported = Boolean(installedVersion && (!minimum || !isNewerVersion(minimum, installedVersion)));
    if (!installed || exitCode !== 0 || !versionSupported) {
      return {
        provider: preset.provider, installed, installedVersion, authenticated: false, email: null, method: null,
        error: !installed || exitCode !== 0 ? `${label} is not installed` : `${label} ${minimum} or newer is required`,
      };
    }
    const account = await probe.get({ force: options?.force });
    return {
      provider: preset.provider, installed, installedVersion,
      authenticated: account.authenticated,
      // ACP has no standard account field; the agent's identity (plan name, email, …) is the closest.
      email: account.identity,
      method: account.authenticated ? authMethod : null,
      ...(account.authenticated ? {} : { error: account.error ?? probe.signInHint }),
    };
  }
}

const MODEL_DISCOVERY_TTL_MS = 5 * 60_000;
const MODEL_DISCOVERY_EMPTY_TTL_MS = 15_000;

class AcpProviderModels implements IProviderModels {
  private readonly cache: AcpModelCache;
  private readonly discover?: () => Promise<{ values: ProviderModelOption[]; selected?: string }>;
  private expiresAt = 0;
  private inflight: Promise<ProviderModelsDefinition> | null = null;

  constructor(
    cache: AcpModelCache,
    discover?: () => Promise<{ values: ProviderModelOption[]; selected?: string }>,
  ) {
    this.cache = cache;
    this.discover = discover;
  }

  private runDiscovery(): Promise<ProviderModelsDefinition> {
    if (!this.discover) return Promise.resolve(this.cache.get());
    this.inflight ??= this.discover()
      .catch((): { values: ProviderModelOption[]; selected?: string } => ({ values: [] }))
      .then((result) => {
        if (result.values.length > 0) {
          this.cache.update(result.values, result.selected);
          this.expiresAt = Date.now() + MODEL_DISCOVERY_TTL_MS;
        } else {
          this.expiresAt = Date.now() + MODEL_DISCOVERY_EMPTY_TTL_MS;
        }
        return this.cache.get();
      })
      .finally(() => {
        this.inflight = null;
      });
    return this.inflight;
  }

  async getSupportedModels(): Promise<ProviderModelsDefinition> {
    if (!this.discover) return this.cache.get();
    if (!this.cache.hasDiscovered() && this.expiresAt === 0) {
      return this.runDiscovery();
    }
    if (Date.now() >= this.expiresAt) {
      void this.runDiscovery();
    }
    return this.cache.get();
  }

  async refreshSupportedModels(): Promise<ProviderModelsDefinition> {
    if (!this.discover) return this.cache.get();
    return this.runDiscovery();
  }

  async getCurrentActiveModel(): Promise<ProviderCurrentActiveModel> {
    return { model: (await this.getSupportedModels()).DEFAULT };
  }
}

/** User-scope servers in an `mcpServers` JSON file (the Gemini-style layout ACP agents use). */
class AcpJsonMcpProvider extends McpProvider {
  private readonly configPath: () => string;
  private readonly httpUrlField: 'url' | 'serverUrl';

  constructor(
    provider: LLMProvider,
    configPath: string[],
    supportedTransports: McpTransport[] = ['stdio'],
    httpUrlField: 'url' | 'serverUrl' = 'url',
  ) {
    super(provider, ['user'], supportedTransports);
    this.configPath = () => path.join(os.homedir(), ...configPath);
    this.httpUrlField = httpUrlField;
  }

  protected override getConfigLockKey(): string {
    return path.resolve(this.configPath());
  }

  protected async readScopedServers(_scope: McpScope): Promise<Record<string, unknown>> {
    const config = await readJsonConfig(this.configPath());
    return config.mcpServers && typeof config.mcpServers === 'object' ? config.mcpServers as Record<string, unknown> : {};
  }

  protected async writeScopedServers(_scope: McpScope, _workspacePath: string, servers: Record<string, unknown>): Promise<void> {
    const config = await readJsonConfig(this.configPath());
    config.mcpServers = servers;
    await writeJsonConfig(this.configPath(), config);
  }

  protected buildServerConfig(input: UpsertProviderMcpServerInput): Record<string, unknown> {
    if (input.transport === 'http') {
      if (!input.url?.trim()) {
        throw new AppError('url is required for http MCP servers.', { code: 'MCP_URL_REQUIRED', statusCode: 400 });
      }
      return {
        [this.httpUrlField]: input.url.trim(),
        ...(input.headers && Object.keys(input.headers).length > 0 ? { headers: input.headers } : {}),
      };
    }
    if (!input.command?.trim()) throw new AppError('command is required for stdio MCP servers.', { code: 'MCP_COMMAND_REQUIRED', statusCode: 400 });
    return { command: input.command, args: input.args ?? [], env: input.env ?? {} };
  }

  protected normalizeServerConfig(scope: McpScope, name: string, rawConfig: unknown): ProviderMcpServer | null {
    if (!rawConfig || typeof rawConfig !== 'object') return null;
    const config = rawConfig as Record<string, unknown>;
    if (typeof config.command === 'string') {
      return {
        provider: this.provider, name, scope, transport: 'stdio', command: config.command,
        args: readStringArray(config.args), env: readStringRecord(config.env),
      };
    }
    if (this.supportedTransports.includes('http')) {
      const urlValue = typeof config[this.httpUrlField] === 'string'
        ? config[this.httpUrlField] as string
        : (typeof config.serverUrl === 'string'
          ? config.serverUrl
          : (typeof config.url === 'string' ? config.url : null));
      if (urlValue) {
        return {
          provider: this.provider,
          name,
          scope,
          transport: 'http',
          url: urlValue,
          headers: readStringRecord(config.headers),
        };
      }
    }
    return null;
  }
}

class AcpSkillsProvider extends SkillsProvider {
  private readonly dirs: { project: string[]; user: string[] };

  constructor(provider: LLMProvider, dirs: { project: string[]; user: string[] }) {
    super(provider);
    this.dirs = dirs;
  }

  protected async getSkillSources(workspacePath: string): Promise<ProviderSkillSource[]> {
    return [
      { scope: 'project', rootDir: path.join(workspacePath, ...this.dirs.project), commandPrefix: '/' },
      { scope: 'user', rootDir: path.join(os.homedir(), ...this.dirs.user), commandPrefix: '/' },
    ];
  }

  protected async getGlobalSkillSource(): Promise<ProviderSkillSource> {
    return { scope: 'user', rootDir: path.join(os.homedir(), ...this.dirs.user), commandPrefix: '/' };
  }
}

/** App-created rows are authoritative; an agent's native history format is not a stable public API. */
class AcpSessionSynchronizer implements IProviderSessionSynchronizer {
  async synchronize(): Promise<number> { return 0; }
  async synchronizeFile(): Promise<string | null> { return null; }
}

/** A provider assembled from an ACP definition. */
export class AcpProvider extends AbstractProvider {
  readonly runtime: IProviderRuntime;
  readonly models: IProviderModels;
  readonly mcp: IProviderMcp;
  readonly auth: IProviderAuth;
  readonly skills: IProviderSkills;
  readonly sessions: IProviderSessions;
  readonly sessionSynchronizer: IProviderSessionSynchronizer;
  readonly fork?: IProviderFork;

  constructor(definition: AcpProviderDefinition) {
    const id = definition.preset.provider;
    super(id);
    this.runtime = createAcpRuntime(definition.preset);
    this.models = new AcpProviderModels(definition.models, definition.discoverModels);
    this.mcp = definition.createMcp?.(id) ?? new AcpJsonMcpProvider(
      id,
      definition.mcpConfig,
      definition.mcpTransports,
      definition.httpUrlField,
    );
    this.auth = new AcpProviderAuth(definition);
    this.skills = new AcpSkillsProvider(id, definition.skillDirs);
    this.sessions = new AcpSessionsProvider(id, definition.sessions);
    this.sessionSynchronizer = definition.createSessionSynchronizer?.(id) ?? new AcpSessionSynchronizer();
    if (definition.createFork) {
      this.fork = definition.createFork(this.sessions);
    }
  }
}
