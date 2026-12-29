import { readFile } from 'node:fs/promises';

import { sessionsDb } from '@/modules/database/index.js';
import { scanAcpTokenUsage } from '@/modules/providers/services/provider-token-usage.service.js';
import type { IProviderSessions } from '@/shared/interfaces.js';
import type { FetchHistoryOptions, FetchHistoryResult, LLMProvider, NormalizedMessage } from '@/shared/types.js';
import { createNormalizedMessage, sliceTailPage } from '@/shared/utils.js';

import { acpTranscript, normalizeAcpUpdate } from './acp-runtime.js';

export type AcpFallbackTranscriptResult = {
  messages: NormalizedMessage[];
  tokenUsage?: unknown;
};

export type AcpSessionsOptions = {
  readFallbackTranscript?: (providerSessionId: string, transcriptPath?: string) => Promise<AcpFallbackTranscriptResult | null>;
  annotateAnchors?: boolean;
  supportsAnchorEditing?: boolean;
};

function normalizeStoredMessage(message: NormalizedMessage): NormalizedMessage {
  if (message.kind !== 'tool_result' || message.content !== undefined) return message;

  const legacyResult = message.toolResult;
  return {
    ...message,
    content: legacyResult?.content ?? '',
    isError: legacyResult?.isError ?? message.isError,
    toolUseResult: legacyResult?.toolUseResult ?? message.toolUseResult,
  };
}

function collapseStreamMessages(provider: LLMProvider, messages: NormalizedMessage[], sessionId: string): NormalizedMessage[] {
  const collapsed: NormalizedMessage[] = [];
  const toolUseIndexes = new Map<string, number>();
  let text = '';
  let timestamp: string | undefined;
  let thinkingText = '';
  let thinkingTimestamp: string | undefined;
  const flush = () => {
    if (!text) return;
    collapsed.push(createNormalizedMessage({
      kind: 'text', role: 'assistant', content: text, timestamp,
      sessionId, provider,
    }));
    text = '';
    timestamp = undefined;
  };
  const flushThinking = () => {
    if (!thinkingText) return;
    collapsed.push(createNormalizedMessage({
      kind: 'thinking', role: 'assistant', content: thinkingText, timestamp: thinkingTimestamp,
      sessionId, provider,
    }));
    thinkingText = '';
    thinkingTimestamp = undefined;
  };
  for (const message of messages) {
    if (message.kind === 'thinking') {
      flush();
      thinkingTimestamp ??= message.timestamp;
      thinkingText += message.content ?? '';
      continue;
    }
    if (message.kind === 'stream_delta') {
      flushThinking();
      timestamp ??= message.timestamp;
      text += message.content ?? '';
      continue;
    }
    if (message.kind === 'stream_end') {
      flushThinking();
      flush();
      continue;
    }
    flushThinking();
    flush();
    if (!['session_created', 'status', 'complete'].includes(message.kind)) {
      if (message.kind === 'tool_use' && message.toolId) {
        const existingIndex = toolUseIndexes.get(message.toolId);
        if (existingIndex !== undefined) {
          const existing = collapsed[existingIndex]!;
          collapsed[existingIndex] = {
            ...existing,
            toolInput: message.toolInput ?? existing.toolInput,
            status: message.status ?? existing.status,
          };
          continue;
        }
        toolUseIndexes.set(message.toolId, collapsed.length);
      }
      if (message.kind === 'tool_result' && message.toolId) {
        // Transcripts written before tool_use carried its final status still
        // end a call with an in_progress card; its result settles it.
        const useIndex = toolUseIndexes.get(message.toolId);
        const use = useIndex === undefined ? undefined : collapsed[useIndex];
        if (use && (use.status === undefined || use.status === 'pending' || use.status === 'in_progress')) {
          collapsed[useIndex!] = { ...use, status: message.status ?? (message.isError ? 'failed' : 'completed') };
        }
      }
      collapsed.push({ ...message, sessionId });
    }
  }
  flushThinking();
  flush();
  return collapsed;
}

function annotateUserAnchors(
  messages: NormalizedMessage[],
  supportsEditing: boolean,
): NormalizedMessage[] {
  const userIndices: number[] = [];
  for (let i = 0; i < messages.length; i += 1) {
    const message = messages[i]!;
    if (message.kind === 'text' && message.role === 'user') {
      userIndices.push(i);
    }
  }
  if (userIndices.length === 0) return messages;
  const firstUserIndex = userIndices[0]!;
  const lastUserIndex = userIndices[userIndices.length - 1]!;
  let userOrdinal = 0;
  return messages.map((message, index) => {
    if (message.kind !== 'text' || message.role !== 'user') return message;
    const anchorId = message.transcriptAnchorId ?? message.id ?? `acp-user-${userOrdinal}`;
    userOrdinal += 1;
    return {
      ...message,
      transcriptAnchorId: anchorId,
      canEdit: supportsEditing && index === firstUserIndex,
      canFork: index === lastUserIndex,
    };
  });
}

/**
 * History of an ACP session, read from the transcript CloudCLI writes while it
 * runs, with an optional provider-supplied fallback for CLI-started sessions.
 */
export class AcpSessionsProvider implements IProviderSessions {
  private readonly provider: LLMProvider;
  private readonly options: AcpSessionsOptions;
  resolveEditAnchor?: (sessionId: string, anchorId: string) => Promise<{ found: boolean; resumeThroughId: string | null }>;

  constructor(provider: LLMProvider, options: AcpSessionsOptions = {}) {
    this.provider = provider;
    this.options = options;
    if (options.supportsAnchorEditing) {
      this.resolveEditAnchor = async (sessionId, anchorId) => {
        const session = sessionsDb.getSessionById(sessionId);
        if (!session?.provider_session_id) {
          return { found: false, resumeThroughId: null };
        }
        const history = await this.fetchHistory(sessionId, {
          providerSessionId: session.provider_session_id,
          transcriptPath: session.jsonl_path ?? undefined,
          limit: null,
          offset: 0,
        });
        const firstUser = history.messages.find((message) => message.kind === 'text' && message.role === 'user');
        if (!firstUser?.transcriptAnchorId || firstUser.transcriptAnchorId !== anchorId) {
          return { found: false, resumeThroughId: null };
        }
        // Only the initial prompt can be edited faithfully without rewriting
        // mid-conversation history, so resuming starts a fresh session.
        return { found: true, resumeThroughId: null };
      };
    }
  }

  normalizeMessage(raw: unknown, sessionId: string | null): NormalizedMessage[] {
    if (raw && typeof raw === 'object' && 'sessionUpdate' in raw) {
      return normalizeAcpUpdate(this.provider, sessionId ?? '', raw as Parameters<typeof normalizeAcpUpdate>[2]);
    }
    return [];
  }

  async fetchHistory(sessionId: string, options: FetchHistoryOptions = {}): Promise<FetchHistoryResult> {
    const providerSessionId = options.providerSessionId ?? sessionId;
    let messages: NormalizedMessage[] = [];
    let tokenUsage: unknown;
    const primaryPath = options.transcriptPath ?? acpTranscript.path(providerSessionId);
    let readCloudCliTranscript = false;

    try {
      const contents = await readFile(primaryPath, 'utf8');
      const parsedLines = contents.split('\n').filter(Boolean).flatMap((line) => {
        try {
          const parsed = JSON.parse(line) as NormalizedMessage;
          return typeof parsed?.kind === 'string' ? [normalizeStoredMessage(parsed)] : [];
        } catch {
          return [];
        }
      });
      if (parsedLines.length > 0 || !contents.trim() || !this.options.readFallbackTranscript) {
        messages = parsedLines;
        readCloudCliTranscript = true;
        const scanned = scanAcpTokenUsage(contents);
        if (scanned.usage) {
          tokenUsage = scanned.usage;
        }
      }
    } catch {
      // Missing primary ACP transcript; fall through to provider fallback if configured.
    }

    if (!readCloudCliTranscript && this.options.readFallbackTranscript) {
      const fallback = await this.options.readFallbackTranscript(providerSessionId, options.transcriptPath).catch(() => null);
      if (fallback) {
        messages = fallback.messages;
        if (fallback.tokenUsage !== undefined) {
          tokenUsage = fallback.tokenUsage;
        }
      }
    }

    messages = collapseStreamMessages(this.provider, messages, sessionId);
    if (this.options.annotateAnchors) {
      messages = annotateUserAnchors(messages, this.options.supportsAnchorEditing === true);
    }
    const offset = Math.max(0, options.offset ?? 0);
    const limit = options.limit === undefined ? 100 : options.limit;
    const { page, hasMore } = sliceTailPage(messages, limit, offset);
    return {
      messages: page,
      total: messages.length,
      hasMore,
      offset,
      limit,
      ...(tokenUsage !== undefined ? { tokenUsage } : {}),
    };
  }
}
