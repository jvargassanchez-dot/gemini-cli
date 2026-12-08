/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import fs from 'node:fs/promises';
import path from 'node:path';
import type { Content } from '@google/genai';
import { Storage } from '../config/storage.js';
import { debugLogger } from './debugLogger.js';
import { isNodeError, isNonFatalFsError } from './errors.js';
import { coreEvents } from './events.js';

const ERROR_REPORTS_DIR_NAME = 'error-reports';
let hasWarnedReportWriteFailure = false;

/**
 * Resets warning state between unit test runs.
 * @internal
 */
export function resetErrorReportingWarningForTesting(): void {
  hasWarnedReportWriteFailure = false;
}

function emitReportWriteWarningIfNeeded(
  error: unknown,
  reportPath: string,
): void {
  if (hasWarnedReportWriteFailure || !isNonFatalFsError(error)) {
    return;
  }
  hasWarnedReportWriteFailure = true;
  const code = isNodeError(error) && error.code ? error.code : 'I/O error';
  coreEvents.emitFeedback(
    'warning',
    `Unable to write error report (${code}) to ${path.dirname(reportPath)}. ` +
      'Diagnostics are reduced for this session.',
  );
}

/**
 * Returns the dedicated CLI diagnostics directory used for client error reports.
 */
export function getErrorReportsDir(): string {
  return path.join(Storage.getGlobalTempDir(), ERROR_REPORTS_DIR_NAME);
}

async function writeReport(reportPath: string, content: string): Promise<void> {
  await fs.mkdir(path.dirname(reportPath), { recursive: true, mode: 0o700 });
  await fs.writeFile(reportPath, content, { mode: 0o600 });
}

interface ErrorReportData {
  error: { message: string; stack?: string } | { message: string };
  context?: unknown;
  additionalInfo?: Record<string, unknown>;
}

const MAX_REDACT_DEPTH = 6;

const SAFE_CONFIG_SCALAR_KEYS = [
  'temperature',
  'topP',
  'topK',
  'maxOutputTokens',
  'candidateCount',
  'responseMimeType',
  'presencePenalty',
  'frequencyPenalty',
  'seed',
] as const;

const SAFE_THINKING_KEYS = ['includeThoughts', 'thinkingBudget'] as const;

interface RedactedTurnSummary {
  role: string;
  partCount: number;
  partTypes: string[];
  functionCalls?: string[];
  functionResponses?: string[];
}

interface RedactedContentArraySummary {
  redacted: true;
  turnCount: number;
  turns: RedactedTurnSummary[];
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isContentLike(
  value: unknown,
): value is { role?: unknown; parts?: unknown } {
  if (!isPlainRecord(value)) {
    return false;
  }
  const role = value['role'];
  const parts = value['parts'];
  const hasRole = 'role' in value && typeof role === 'string';
  const hasParts = 'parts' in value && Array.isArray(parts);
  return hasRole || hasParts;
}

function isHistoryTurnLike(
  value: unknown,
): value is { id: unknown; content: { role?: unknown; parts?: unknown } } {
  return (
    isPlainRecord(value) && 'id' in value && isContentLike(value['content'])
  );
}

function classifyContentPart(part: unknown): {
  partType: string;
  functionCallName?: string;
  functionResponseName?: string;
} {
  if (!isPlainRecord(part)) {
    return { partType: typeof part };
  }
  if ('thought' in part && part['thought'] === true) {
    return { partType: 'thought' };
  }
  if ('functionCall' in part && isPlainRecord(part['functionCall'])) {
    const rawName = part['functionCall']['name'];
    return {
      partType: 'functionCall',
      functionCallName: typeof rawName === 'string' ? rawName : undefined,
    };
  }
  if ('functionResponse' in part && isPlainRecord(part['functionResponse'])) {
    const rawName = part['functionResponse']['name'];
    return {
      partType: 'functionResponse',
      functionResponseName: typeof rawName === 'string' ? rawName : undefined,
    };
  }
  if ('inlineData' in part && part['inlineData'] != null) {
    return { partType: 'inlineData' };
  }
  if ('fileData' in part && part['fileData'] != null) {
    return { partType: 'fileData' };
  }
  if ('executableCode' in part && part['executableCode'] != null) {
    return { partType: 'executableCode' };
  }
  if ('codeExecutionResult' in part && part['codeExecutionResult'] != null) {
    return { partType: 'codeExecutionResult' };
  }
  if ('text' in part) {
    return { partType: 'text' };
  }
  return { partType: 'unknown' };
}

function summarizeContentTurn(item: unknown): RedactedTurnSummary {
  const content = isHistoryTurnLike(item)
    ? item.content
    : isContentLike(item)
      ? item
      : null;
  const role =
    content && typeof content.role === 'string' ? content.role : 'unknown';
  const parts = content && Array.isArray(content.parts) ? content.parts : [];
  const partTypes: string[] = [];
  const functionCalls: string[] = [];
  const functionResponses: string[] = [];

  for (const part of parts) {
    const info = classifyContentPart(part);
    partTypes.push(info.partType);
    if (info.functionCallName) {
      functionCalls.push(info.functionCallName);
    }
    if (info.functionResponseName) {
      functionResponses.push(info.functionResponseName);
    }
  }

  return {
    role,
    partCount: parts.length,
    partTypes,
    ...(functionCalls.length > 0 ? { functionCalls } : {}),
    ...(functionResponses.length > 0 ? { functionResponses } : {}),
  };
}

function summarizeContentArray(items: unknown[]): RedactedContentArraySummary {
  return {
    redacted: true,
    turnCount: items.length,
    turns: items.map(summarizeContentTurn),
  };
}

function summarizeRequestConfig(
  config: Record<string, unknown>,
): Record<string, unknown> {
  const summary: Record<string, unknown> = {
    redacted: true,
    keys: Object.keys(config),
    hasSystemInstruction: config['systemInstruction'] !== undefined,
    toolCount: Array.isArray(config['tools']) ? config['tools'].length : 0,
  };

  for (const key of SAFE_CONFIG_SCALAR_KEYS) {
    const val = config[key];
    if (
      typeof val === 'number' ||
      typeof val === 'boolean' ||
      (key === 'responseMimeType' && typeof val === 'string')
    ) {
      summary[key] = val;
    }
  }

  if (isPlainRecord(config['thinkingConfig'])) {
    const rawThinking = config['thinkingConfig'];
    const thinkingSummary: Record<string, number | boolean> = {};
    for (const key of SAFE_THINKING_KEYS) {
      const val = rawThinking[key];
      if (typeof val === 'number' || typeof val === 'boolean') {
        thinkingSummary[key] = val;
      }
    }
    if (Object.keys(thinkingSummary).length > 0) {
      summary['thinkingConfig'] = thinkingSummary;
    }
  }

  return summary;
}

function isContentArray(items: unknown[]): boolean {
  return items.every((item) => isContentLike(item) || isHistoryTurnLike(item));
}

function redactGenericValue(
  value: unknown,
  seen: WeakSet<object>,
  depth: number,
): unknown {
  if (value === null || value === undefined) {
    return value;
  }
  if (typeof value === 'boolean' || typeof value === 'number') {
    return value;
  }
  if (typeof value !== 'object') {
    return '[REDACTED]';
  }
  if (seen.has(value)) {
    return '[Circular]';
  }
  if (depth >= MAX_REDACT_DEPTH) {
    return '[Truncated]';
  }

  seen.add(value);
  try {
    if (Array.isArray(value)) {
      if (value.length > 0 && isContentArray(value)) {
        return summarizeContentArray(value);
      }
      return value.map((item) => redactGenericValue(item, seen, depth + 1));
    }

    if (isHistoryTurnLike(value) || isContentLike(value)) {
      return { redacted: true, ...summarizeContentTurn(value) };
    }

    const out: Record<string, unknown> = {};
    for (const [key, val] of Object.entries(value)) {
      if (
        key === 'requestContents' &&
        Array.isArray(val) &&
        (val.length === 0 || isContentArray(val))
      ) {
        out[key] = summarizeContentArray(val);
      } else if (key === 'requestConfig' && isPlainRecord(val)) {
        out[key] = summarizeRequestConfig(val);
      } else {
        out[key] = redactGenericValue(val, seen, depth + 1);
      }
    }
    return out;
  } finally {
    seen.delete(value);
  }
}

/**
 * Removes raw conversation text, system instructions, and tool payloads from
 * error report context, preserving structural metadata for diagnostics.
 */
function redactErrorContext(context: unknown): unknown {
  if (context === undefined || context === null) {
    return context;
  }
  if (Array.isArray(context) && context.length > 0 && isContentArray(context)) {
    return summarizeContentArray(context);
  }
  return redactGenericValue(context, new WeakSet<object>(), 0);
}

/**
 * Generates an error report, writes it to the CLI diagnostics directory, and logs information to user.
 * @param error The error object.
 * @param baseMessage The initial message to log before the report path.
 * @param context The relevant context (e.g., chat history, request contents).
 * @param type A string to identify the type of error (e.g., 'startChat', 'generateJson-api').
 * @param reportingDir Target directory for the report file (defaults to getErrorReportsDir()).
 */
export async function reportError(
  error: Error | unknown,
  baseMessage: string,
  context?: Content[] | Record<string, unknown> | unknown[],
  type = 'general',
  reportingDir = getErrorReportsDir(), // overridable for testing
): Promise<void> {
  const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
  const reportFileName = `gemini-client-error-${type}-${timestamp}.json`;
  const reportPath = path.join(reportingDir, reportFileName);

  let errorToReport: { message: string; stack?: string };
  if (error instanceof Error) {
    errorToReport = { message: error.message, stack: error.stack };
  } else if (
    typeof error === 'object' &&
    error !== null &&
    'message' in error
  ) {
    errorToReport = {
      message: String((error as { message: unknown }).message),
    };
  } else {
    errorToReport = { message: String(error) };
  }

  let redactedContext: unknown;
  let stringifiedReportContent: string;
  try {
    redactedContext = context ? redactErrorContext(context) : undefined;
    const reportContent: ErrorReportData = { error: errorToReport };

    if (redactedContext !== undefined) {
      reportContent.context = redactedContext;
    }

    stringifiedReportContent = JSON.stringify(reportContent, null, 2);
  } catch (stringifyError) {
    // This can happen if context contains something like BigInt
    debugLogger.error(
      `${baseMessage} Could not stringify report content (likely due to context):`,
      stringifyError,
    );
    debugLogger.error(
      'Original error that triggered report generation:',
      error,
    );
    if (context) {
      debugLogger.error(
        'Original context could not be stringified or included in report.',
      );
    }
    // Fallback: try to report only the error if context was the issue
    try {
      const minimalReportContent = { error: errorToReport };
      stringifiedReportContent = JSON.stringify(minimalReportContent, null, 2);
      // Still try to write the minimal report
      await writeReport(reportPath, stringifiedReportContent);
      debugLogger.error(
        `${baseMessage} Partial report (excluding context) available at: ${reportPath}`,
        error,
      );
    } catch (minimalWriteError) {
      debugLogger.error(
        `${baseMessage} Failed to write even a minimal error report:`,
        minimalWriteError,
      );
      emitReportWriteWarningIfNeeded(minimalWriteError, reportPath);
    }
    return;
  }

  try {
    await writeReport(reportPath, stringifiedReportContent);
    debugLogger.error(
      `${baseMessage} Full report available at: ${reportPath}`,
      error,
    );
  } catch (writeError) {
    debugLogger.error(
      `${baseMessage} Additionally, failed to write detailed error report:`,
      writeError,
    );
    // Log the original error as a fallback if report writing fails
    debugLogger.error(
      'Original error that triggered report generation:',
      error,
    );

    if (redactedContext !== undefined) {
      debugLogger.error('Original context:', redactedContext);
    }

    emitReportWriteWarningIfNeeded(writeError, reportPath);
  }
}
