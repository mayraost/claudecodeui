import { existsSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { fileURLToPath } from 'node:url';

import { sessionsDb } from '@/modules/database/index.js';
import {
  acpTranscript,
  forkAcpSession,
  type AcpProviderPreset,
} from '@/modules/providers/acp/acp-runtime.js';
import type { AcpFallbackTranscriptResult } from '@/modules/providers/acp/acp-sessions.provider.js';
import type {
  IProviderFork,
  IProviderSessionSynchronizer,
  IProviderSessions,
} from '@/shared/interfaces.js';
import type { NormalizedMessage } from '@/shared/types.js';
import { AppError, createNormalizedMessage, normalizeSessionName } from '@/shared/utils.js';

type ConversationSummaryRow = {
  conversation_id: string;
  title: string;
  workspace_uris: string;
  step_count: number;
  last_modified_time: string;
  last_user_input_time: string;
};

type BrainToolCall = {
  name?: unknown;
  args?: unknown;
};

type BrainTranscriptEntry = {
  step_index?: number;
  type?: string;
  created_at?: string;
  content?: string;
  thinking?: string;
  tool_calls?: BrainToolCall[];
  model?: string;
  input_tokens?: number;
  cache_read_tokens?: number;
  output_tokens?: number;
};

function antigravityHomeDir(): string {
  return path.join(os.homedir(), '.gemini', 'antigravity-cli');
}

export function resolveAntigravitySummaryDbPath(): string {
  return path.join(antigravityHomeDir(), 'conversation_summaries.db');
}

export function resolveAntigravityBrainTranscriptPath(conversationId: string): string {
  const safeId = path.basename(conversationId.trim());
  return path.join(antigravityHomeDir(), 'brain', safeId, '.system_generated', 'logs', 'transcript.jsonl');
}

function normalizeIsoTimestamp(raw: unknown): string {
  if (typeof raw !== 'string' || !raw.trim()) return new Date().toISOString();
  // SQLite timestamps from agy look like "2026-12-28 23:26:36.502016132+00:00".
  const isoCandidate = raw.trim()
    .replace(' ', 'T')
    .replace(/(\.\d{3})\d+/, '$1');
  const parsed = new Date(isoCandidate);
  return Number.isNaN(parsed.getTime()) ? new Date().toISOString() : parsed.toISOString();
}

function parseWorkspaceUri(rawUris: unknown): string | null {
  if (typeof rawUris !== 'string' || !rawUris.trim()) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawUris);
  } catch {
    return null;
  }
  if (!Array.isArray(parsed)) return null;
  for (const entry of parsed) {
    if (typeof entry !== 'string' || !entry.trim()) continue;
    const trimmed = entry.trim();
    if (trimmed.startsWith('file://')) {
      try {
        return fileURLToPath(trimmed);
      } catch {
        continue;
      }
    }
    if (path.isAbsolute(trimmed)) return trimmed;
  }
  return null;
}

function extractSessionIdFromBrainPath(filePath: string): string | null {
  const normalized = path.normalize(filePath);
  const marker = `${path.sep}brain${path.sep}`;
  const idx = normalized.lastIndexOf(marker);
  if (idx < 0) return null;
  const remainder = normalized.slice(idx + marker.length);
  const conversationId = remainder.split(path.sep)[0]?.trim();
  return conversationId || null;
}

function resolveTranscriptPathForSession(conversationId: string): string | null {
  const acpPath = acpTranscript.path(conversationId);
  if (existsSync(acpPath)) return acpPath;
  const brainPath = resolveAntigravityBrainTranscriptPath(conversationId);
  if (existsSync(brainPath)) return brainPath;
  return null;
}

/**
 * Reads Antigravity's native brain `transcript.jsonl` as NormalizedMessages and
 * latest token usage when CloudCLI does not have an ACP transcript file for the
 * session (for example, sessions started directly from the terminal).
 */
export async function readAntigravityBrainHistory(
  providerSessionId: string,
  transcriptPathOverride?: string,
): Promise<AcpFallbackTranscriptResult | null> {
  const primaryCandidate = transcriptPathOverride ?? resolveAntigravityBrainTranscriptPath(providerSessionId);
  const candidates = primaryCandidate === resolveAntigravityBrainTranscriptPath(providerSessionId)
    ? [primaryCandidate]
    : [primaryCandidate, resolveAntigravityBrainTranscriptPath(providerSessionId)];

  let contents: string | null = null;
  for (const candidate of candidates) {
    try {
      contents = await readFile(candidate, 'utf8');
      break;
    } catch {
      // Try next candidate.
    }
  }
  if (contents === null) return null;

  const messages: NormalizedMessage[] = [];
  let latestUsage: {
    inputTokens: number;
    outputTokens: number;
    cacheReadTokens: number;
  } | null = null;

  for (const line of contents.split('\n')) {
    if (!line.trim()) continue;
    let entry: BrainTranscriptEntry;
    try {
      entry = JSON.parse(line) as BrainTranscriptEntry;
    } catch {
      continue;
    }

    const timestamp = typeof entry.created_at === 'string' ? entry.created_at : undefined;
    const stepAnchor = entry.step_index !== undefined ? `step-${entry.step_index}` : undefined;

    if (entry.type === 'USER_INPUT') {
      const content = typeof entry.content === 'string' ? entry.content : '';
      if (!content.trim()) continue;
      messages.push(createNormalizedMessage({
        id: stepAnchor,
        kind: 'text',
        role: 'user',
        content,
        timestamp,
        sessionId: providerSessionId,
        provider: 'antigravity',
      }));
      continue;
    }

    if (entry.type === 'PLANNER_RESPONSE') {
      if (typeof entry.thinking === 'string' && entry.thinking.trim()) {
        messages.push(createNormalizedMessage({
          kind: 'thinking',
          role: 'assistant',
          content: entry.thinking,
          timestamp,
          sessionId: providerSessionId,
          provider: 'antigravity',
        }));
      }

      if (Array.isArray(entry.tool_calls)) {
        entry.tool_calls.forEach((call, idx) => {
          const toolName = typeof call.name === 'string' && call.name.trim() ? call.name.trim() : 'tool';
          messages.push(createNormalizedMessage({
            kind: 'tool_use',
            toolId: `${stepAnchor ?? 'step'}-tool-${idx}`,
            toolName,
            toolInput: call.args,
            status: 'completed',
            timestamp,
            sessionId: providerSessionId,
            provider: 'antigravity',
          }));
        });
      }

      if (typeof entry.content === 'string' && entry.content) {
        messages.push(createNormalizedMessage({
          kind: 'text',
          role: 'assistant',
          content: entry.content,
          ...(typeof entry.model === 'string' && entry.model.trim() ? { model: entry.model } : {}),
          timestamp,
          sessionId: providerSessionId,
          provider: 'antigravity',
        }));
      }

      if (
        typeof entry.input_tokens === 'number'
        || typeof entry.output_tokens === 'number'
        || typeof entry.cache_read_tokens === 'number'
      ) {
        latestUsage = {
          inputTokens: Number(entry.input_tokens ?? 0),
          outputTokens: Number(entry.output_tokens ?? 0),
          cacheReadTokens: Number(entry.cache_read_tokens ?? 0),
        };
      }
    }
  }

  const tokenUsage = latestUsage
    ? {
      used: latestUsage.inputTokens + latestUsage.cacheReadTokens + latestUsage.outputTokens,
      inputTokens: latestUsage.inputTokens,
      outputTokens: latestUsage.outputTokens,
      cacheReadTokens: latestUsage.cacheReadTokens,
      cacheTokens: latestUsage.cacheReadTokens,
      breakdown: {
        input: latestUsage.inputTokens,
        output: latestUsage.outputTokens,
      },
    }
    : undefined;

  return { messages, ...(tokenUsage ? { tokenUsage } : {}) };
}

/**
 * Indexes top-level Antigravity CLI conversations from
 * `~/.gemini/antigravity-cli/conversation_summaries.db` so terminal-started
 * sessions appear in CloudCLI's sidebar and existing rows get `jsonl_path`.
 */
export class AntigravitySessionSynchronizer implements IProviderSessionSynchronizer {
  private readonly provider = 'antigravity' as const;

  private skipSuperseded(conversationId: string): boolean {
    if (!sessionsDb.isProviderSessionSuperseded(conversationId, this.provider)) {
      return false;
    }
    const jsonlPath = resolveTranscriptPathForSession(conversationId);
    if (jsonlPath) {
      sessionsDb.recordSupersededTranscriptPath(conversationId, this.provider, jsonlPath);
    }
    return true;
  }

  private upsertSummaryRow(row: ConversationSummaryRow, since?: Date): boolean {
    const conversationId = typeof row.conversation_id === 'string' ? row.conversation_id.trim() : '';
    if (!conversationId) return false;

    const updatedAt = normalizeIsoTimestamp(row.last_modified_time);
    if (since && new Date(updatedAt) < since) return false;

    if (this.skipSuperseded(conversationId)) return false;

    const projectPath = parseWorkspaceUri(row.workspace_uris);
    if (!projectPath) return false;

    const jsonlPath = resolveTranscriptPathForSession(conversationId);
    if (!jsonlPath) return false;

    const createdAt = normalizeIsoTimestamp(row.last_user_input_time || row.last_modified_time);
    const sessionName = normalizeSessionName(row.title, 'Antigravity Session');

    sessionsDb.createSession(
      conversationId,
      this.provider,
      projectPath,
      sessionName,
      createdAt,
      updatedAt,
      jsonlPath,
    );
    return true;
  }

  async synchronize(since?: Date): Promise<number> {
    const dbPath = resolveAntigravitySummaryDbPath();
    if (!existsSync(dbPath)) return 0;

    let db: DatabaseSync;
    try {
      db = new DatabaseSync(dbPath, { readOnly: true });
    } catch {
      return 0;
    }

    try {
      const rows = db.prepare(`
        SELECT conversation_id, title, workspace_uris, step_count, last_modified_time, last_user_input_time
        FROM conversation_summaries
        WHERE COALESCE(non_top_level, 0) = 0
          AND COALESCE(parent_conversation_id, '') = ''
        ORDER BY last_modified_time DESC
      `).all() as ConversationSummaryRow[];

      let processed = 0;
      for (const row of rows) {
        if (this.upsertSummaryRow(row, since)) processed += 1;
      }
      return processed;
    } catch {
      return 0;
    } finally {
      try {
        db.close();
      } catch {
        // Ignore close errors on read-only summary DB.
      }
    }
  }

  async synchronizeFile(filePath: string): Promise<string | null> {
    if (path.basename(filePath) === 'conversation_summaries.db') {
      await this.synchronize();
      return null;
    }
    const conversationId = extractSessionIdFromBrainPath(filePath);
    if (!conversationId) return null;
    if (this.skipSuperseded(conversationId)) return null;

    const dbPath = resolveAntigravitySummaryDbPath();
    if (!existsSync(dbPath)) return null;

    let db: DatabaseSync;
    try {
      db = new DatabaseSync(dbPath, { readOnly: true });
    } catch {
      return null;
    }

    try {
      const row = db.prepare(`
        SELECT conversation_id, title, workspace_uris, step_count, last_modified_time, last_user_input_time
        FROM conversation_summaries
        WHERE conversation_id = ?
          AND COALESCE(non_top_level, 0) = 0
          AND COALESCE(parent_conversation_id, '') = ''
      `).get(conversationId) as ConversationSummaryRow | undefined;
      if (!row) return null;
      return this.upsertSummaryRow(row) ? conversationId : null;
    } catch {
      return null;
    } finally {
      try {
        db.close();
      } catch {
        // Ignore close errors on read-only summary DB.
      }
    }
  }
}

async function seedForkedAcpTranscript(
  sourceProviderSessionId: string,
  forkedProviderSessionId: string,
  sessions: IProviderSessions,
  projectPath: string,
  sourceJsonlPath: string,
): Promise<string> {
  const targetPath = acpTranscript.path(forkedProviderSessionId);
  await mkdir(path.dirname(targetPath), { recursive: true });

  const sourceAcpPath = acpTranscript.path(sourceProviderSessionId);
  if (existsSync(sourceAcpPath)) {
    const raw = await readFile(sourceAcpPath, 'utf8');
    const rewritten = raw.split('\n').filter(Boolean).map((line) => {
      try {
        const parsed = JSON.parse(line) as Record<string, unknown>;
        return JSON.stringify({ ...parsed, sessionId: forkedProviderSessionId });
      } catch {
        return line;
      }
    }).join('\n');
    await writeFile(targetPath, rewritten ? `${rewritten}\n` : '', 'utf8');
    return targetPath;
  }

  const history = await sessions.fetchHistory(forkedProviderSessionId, {
    providerSessionId: sourceProviderSessionId,
    transcriptPath: sourceJsonlPath,
    projectPath,
    limit: null,
    offset: 0,
  });
  const lines = history.messages.map((message) => {
    const { canEdit: _canEdit, canFork: _canFork, ...rest } = message;
    return JSON.stringify({ ...rest, sessionId: forkedProviderSessionId });
  });
  if (history.tokenUsage && typeof history.tokenUsage === 'object') {
    lines.push(JSON.stringify(createNormalizedMessage({
      kind: 'status',
      text: 'token_budget',
      tokenBudget: history.tokenUsage,
      sessionId: forkedProviderSessionId,
      provider: 'antigravity',
    })));
  }
  const serialized = lines.join('\n');
  await writeFile(targetPath, serialized ? `${serialized}\n` : '', 'utf8');
  return targetPath;
}

/**
 * Forks an Antigravity session via `agy acp` (`session/fork`). Because `agy`
 * only forks at the conversation tip (ignoring `forkPoint`), mid-conversation
 * anchor forks are rejected explicitly with `FORK_POINT_UNSUPPORTED` (409).
 */
export class AntigravityForkProvider implements IProviderFork {
  private readonly preset: AcpProviderPreset;
  private readonly sessions: IProviderSessions;
  private readonly forkInvoker: (preset: AcpProviderPreset, input: { sessionId: string; cwd: string }) => Promise<string>;

  constructor(
    preset: AcpProviderPreset,
    sessions: IProviderSessions,
    forkInvoker: (preset: AcpProviderPreset, input: { sessionId: string; cwd: string }) => Promise<string> = forkAcpSession,
  ) {
    this.preset = preset;
    this.sessions = sessions;
    this.forkInvoker = forkInvoker;
  }

  async forkSession(input: {
    providerSessionId: string;
    jsonlPath: string;
    projectPath: string;
    upToAnchorId?: string;
    title?: string;
  }): Promise<{ providerSessionId: string; jsonlPath: string }> {
    if (input.upToAnchorId) {
      const history = await this.sessions.fetchHistory(input.providerSessionId, {
        providerSessionId: input.providerSessionId,
        transcriptPath: input.jsonlPath,
        projectPath: input.projectPath,
        limit: null,
        offset: 0,
      });
      const userMessages = history.messages.filter((message) => message.kind === 'text' && message.role === 'user');
      const lastUserAnchorId = userMessages.at(-1)?.transcriptAnchorId;
      if (!lastUserAnchorId || input.upToAnchorId !== lastUserAnchorId) {
        throw new AppError(
          'Antigravity CLI can only fork the full conversation or from its latest turn.',
          { code: 'FORK_POINT_UNSUPPORTED', statusCode: 409 },
        );
      }
    }

    const forkedSessionId = await this.forkInvoker(this.preset, {
      sessionId: input.providerSessionId,
      cwd: input.projectPath,
    });
    const jsonlPath = await seedForkedAcpTranscript(
      input.providerSessionId,
      forkedSessionId,
      this.sessions,
      input.projectPath,
      input.jsonlPath,
    );
    return { providerSessionId: forkedSessionId, jsonlPath };
  }
}
