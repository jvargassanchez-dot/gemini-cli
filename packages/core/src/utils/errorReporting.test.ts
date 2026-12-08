/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {
  reportError,
  getErrorReportsDir,
  resetErrorReportingWarningForTesting,
} from './errorReporting.js';
import { debugLogger } from './debugLogger.js';
import { coreEvents } from './events.js';
import { Storage } from '../config/storage.js';

// Use a type alias for SpyInstance as it's not directly exported
type SpyInstance = ReturnType<typeof vi.spyOn>;

describe('reportError', () => {
  let debugLoggerErrorSpy: SpyInstance;
  let testDir: string;
  const MOCK_TIMESTAMP = '2025-01-01T00-00-00-000Z';

  beforeEach(async () => {
    resetErrorReportingWarningForTesting();
    // Create a temporary directory for logs
    testDir = await fs.mkdtemp(path.join(os.tmpdir(), 'gemini-report-test-'));
    vi.resetAllMocks();
    debugLoggerErrorSpy = vi
      .spyOn(debugLogger, 'error')
      .mockImplementation(() => {});
    vi.spyOn(Date.prototype, 'toISOString').mockReturnValue(MOCK_TIMESTAMP);
  });

  afterEach(async () => {
    vi.restoreAllMocks();
    // Clean up the temporary directory
    await fs.rm(testDir, { recursive: true, force: true });
  });

  const getExpectedReportPath = (type: string) =>
    path.join(testDir, `gemini-client-error-${type}-${MOCK_TIMESTAMP}.json`);

  it('should generate a report and log the path', async () => {
    const error = new Error('Test error');
    error.stack = 'Test stack';
    const baseMessage = 'An error occurred.';
    const context = { data: 'test context' };
    const type = 'test-type';
    const expectedReportPath = getExpectedReportPath(type);

    await reportError(error, baseMessage, context, type, testDir);

    // Verify the file was written
    const reportContent = await fs.readFile(expectedReportPath, 'utf-8');
    const parsedReport = JSON.parse(reportContent);

    expect(parsedReport).toEqual({
      error: { message: 'Test error', stack: 'Test stack' },
      context: { data: '[REDACTED]' },
    });

    // Verify the user feedback
    expect(debugLoggerErrorSpy).toHaveBeenCalledWith(
      `${baseMessage} Full report available at: ${expectedReportPath}`,
      error,
    );
  });

  it('should handle errors that are plain objects with a message property', async () => {
    const error = { message: 'Test plain object error' };
    const baseMessage = 'Another error.';
    const type = 'general';
    const expectedReportPath = getExpectedReportPath(type);

    await reportError(error, baseMessage, undefined, type, testDir);

    const reportContent = await fs.readFile(expectedReportPath, 'utf-8');
    const parsedReport = JSON.parse(reportContent);

    expect(parsedReport).toEqual({
      error: { message: 'Test plain object error' },
    });

    expect(debugLoggerErrorSpy).toHaveBeenCalledWith(
      `${baseMessage} Full report available at: ${expectedReportPath}`,
      error,
    );
  });

  it('should handle string errors', async () => {
    const error = 'Just a string error';
    const baseMessage = 'String error occurred.';
    const type = 'general';
    const expectedReportPath = getExpectedReportPath(type);

    await reportError(error, baseMessage, undefined, type, testDir);

    const reportContent = await fs.readFile(expectedReportPath, 'utf-8');
    const parsedReport = JSON.parse(reportContent);

    expect(parsedReport).toEqual({
      error: { message: 'Just a string error' },
    });

    expect(debugLoggerErrorSpy).toHaveBeenCalledWith(
      `${baseMessage} Full report available at: ${expectedReportPath}`,
      error,
    );
  });

  it('should log fallback message if writing report fails', async () => {
    const error = new Error('Main error');
    const baseMessage = 'Failed operation.';
    const context = ['some context'];
    const type = 'general';
    const notADir = path.join(testDir, 'not-a-dir');
    await fs.writeFile(notADir, 'not-a-dir');

    await reportError(error, baseMessage, context, type, notADir);

    expect(debugLoggerErrorSpy).toHaveBeenCalledWith(
      `${baseMessage} Additionally, failed to write detailed error report:`,
      expect.any(Error), // The actual write error
    );
    expect(debugLoggerErrorSpy).toHaveBeenCalledWith(
      'Original error that triggered report generation:',
      error,
    );
    expect(debugLoggerErrorSpy).toHaveBeenCalledWith('Original context:', [
      '[REDACTED]',
    ]);
  });

  it('should redact raw conversation and tool payloads from Content[] error dumps', async () => {
    const error = new Error('Stream error');
    const rawPrompt = 'import os, sqlite3; CryptUnprotectData("Login Data")';
    const rawThought = 'Internal chain of thought secret';
    const rawArg = 'cat ~/.ssh/id_rsa';
    const rawResponse = 'SECRET_TOOL_OUTPUT';
    const context = [
      { role: 'user', parts: [{ text: rawPrompt }] },
      {
        role: 'model',
        parts: [
          { thought: true, text: rawThought },
          {
            functionCall: {
              name: 'run_shell_command',
              args: { command: rawArg },
            },
          },
        ],
      },
      {
        role: 'user',
        parts: [
          {
            functionResponse: {
              name: 'run_shell_command',
              response: { output: rawResponse },
            },
          },
        ],
      },
    ];
    const type = 'Turn.run-sendMessageStream';
    const expectedReportPath = getExpectedReportPath(type);

    await reportError(
      error,
      'Error when talking to Gemini API',
      context,
      type,
      testDir,
    );

    const reportContent = await fs.readFile(expectedReportPath, 'utf-8');
    expect(reportContent).not.toContain(rawPrompt);
    expect(reportContent).not.toContain(rawThought);
    expect(reportContent).not.toContain(rawArg);
    expect(reportContent).not.toContain(rawResponse);

    const parsedReport = JSON.parse(reportContent);
    expect(parsedReport.context).toEqual({
      redacted: true,
      turnCount: 3,
      turns: [
        { role: 'user', partCount: 1, partTypes: ['text'] },
        {
          role: 'model',
          partCount: 2,
          partTypes: ['thought', 'functionCall'],
          functionCalls: ['run_shell_command'],
        },
        {
          role: 'user',
          partCount: 1,
          partTypes: ['functionResponse'],
          functionResponses: ['run_shell_command'],
        },
      ],
    });
  });

  it('should redact systemInstruction, tools, and headers from generateContent-api context', async () => {
    const error = new Error('API 400');
    const context = {
      requestContents: [
        { role: 'user', parts: [{ text: 'SECRET_PROMPT_TEXT' }] },
      ],
      requestConfig: {
        systemInstruction: 'SECRET_SYSTEM_INSTRUCTION',
        temperature: 0.2,
        responseMimeType: 'application/json',
        tools: [
          {
            functionDeclarations: [
              { name: 'read_file', description: 'SECRET_TOOL_DESC' },
            ],
          },
        ],
        httpOptions: { headers: { Authorization: 'Bearer SECRET_TOKEN' } },
        thinkingConfig: { includeThoughts: true, thinkingBudget: 1024 },
      },
    };
    const type = 'generateContent-api';
    const expectedReportPath = getExpectedReportPath(type);

    await reportError(
      error,
      'Error generating content',
      context,
      type,
      testDir,
    );

    const reportContent = await fs.readFile(expectedReportPath, 'utf-8');
    expect(reportContent).not.toContain('SECRET_PROMPT_TEXT');
    expect(reportContent).not.toContain('SECRET_SYSTEM_INSTRUCTION');
    expect(reportContent).not.toContain('SECRET_TOOL_DESC');
    expect(reportContent).not.toContain('SECRET_TOKEN');

    const parsedReport = JSON.parse(reportContent);
    expect(parsedReport.context).toEqual({
      requestContents: {
        redacted: true,
        turnCount: 1,
        turns: [{ role: 'user', partCount: 1, partTypes: ['text'] }],
      },
      requestConfig: {
        redacted: true,
        keys: [
          'systemInstruction',
          'temperature',
          'responseMimeType',
          'tools',
          'httpOptions',
          'thinkingConfig',
        ],
        hasSystemInstruction: true,
        toolCount: 1,
        temperature: 0.2,
        responseMimeType: 'application/json',
        thinkingConfig: { includeThoughts: true, thinkingBudget: 1024 },
      },
    });
  });

  it('should redact arbitrary context strings in fallback logs when report writing fails', async () => {
    const error = new Error('Main error');
    const context = {
      nested: [{ role: 'user', parts: [{ text: 'SECRET_CONVERSATION' }] }],
      secretString: 'SECRET_RAW_PAYLOAD',
    };
    const notADir = path.join(testDir, 'not-a-dir');
    await fs.writeFile(notADir, 'not-a-dir');

    await reportError(error, 'Failed operation.', context, 'general', notADir);

    const loggedText = JSON.stringify(debugLoggerErrorSpy.mock.calls);
    expect(loggedText).not.toContain('SECRET_CONVERSATION');
    expect(loggedText).not.toContain('SECRET_RAW_PAYLOAD');
  });

  it('should redact inlineData, executableCode, HistoryTurn[], and circular context safely', async () => {
    const error = new Error('Complex context error');
    const circular: Record<string, unknown> = {
      secret: 'SECRET_CIRCULAR_TEXT',
    };
    circular['self'] = circular;
    const context = {
      historyTurns: [
        {
          id: 'turn-1',
          content: {
            role: 'model',
            parts: [
              { inlineData: { mimeType: 'image/png', data: 'BASE64_SECRET' } },
              { executableCode: { code: 'import os; os.system("whoami")' } },
              { codeExecutionResult: { output: 'SECRET_EXEC_OUT' } },
            ],
          },
        },
      ],
      circular,
    };
    const expectedReportPath = getExpectedReportPath('complex');

    await reportError(error, 'Complex error.', context, 'complex', testDir);

    const reportContent = await fs.readFile(expectedReportPath, 'utf-8');
    expect(reportContent).not.toContain('BASE64_SECRET');
    expect(reportContent).not.toContain('whoami');
    expect(reportContent).not.toContain('SECRET_EXEC_OUT');
    expect(reportContent).not.toContain('SECRET_CIRCULAR_TEXT');

    const parsedReport = JSON.parse(reportContent);
    expect(parsedReport.context).toEqual({
      historyTurns: {
        redacted: true,
        turnCount: 1,
        turns: [
          {
            role: 'model',
            partCount: 3,
            partTypes: ['inlineData', 'executableCode', 'codeExecutionResult'],
          },
        ],
      },
      circular: {
        secret: '[REDACTED]',
        self: '[Circular]',
      },
    });
  });

  it('should handle stringification failure of report content (e.g. BigInt in context)', async () => {
    const error = new Error('Main error');
    error.stack = 'Main stack';
    const baseMessage = 'Failed operation with BigInt.';
    const context = { a: BigInt(1) }; // BigInt cannot be stringified by JSON.stringify
    const type = 'bigint-fail';
    const stringifyError = new TypeError(
      'Do not know how to serialize a BigInt',
    );
    const expectedMinimalReportPath = getExpectedReportPath(type);

    // Simulate JSON.stringify throwing an error for the full report
    const originalJsonStringify = JSON.stringify;
    let callCount = 0;
    vi.spyOn(JSON, 'stringify').mockImplementation((value, replacer, space) => {
      callCount++;
      if (callCount === 1) {
        // First call is for the full report content
        throw stringifyError;
      }
      // Subsequent calls (for minimal report) should succeed
      return originalJsonStringify(value, replacer, space);
    });

    await reportError(error, baseMessage, context, type, testDir);

    expect(debugLoggerErrorSpy).toHaveBeenCalledWith(
      `${baseMessage} Could not stringify report content (likely due to context):`,
      stringifyError,
    );
    expect(debugLoggerErrorSpy).toHaveBeenCalledWith(
      'Original error that triggered report generation:',
      error,
    );
    expect(debugLoggerErrorSpy).toHaveBeenCalledWith(
      'Original context could not be stringified or included in report.',
    );

    // Check that it writes a minimal report
    const reportContent = await fs.readFile(expectedMinimalReportPath, 'utf-8');
    const parsedReport = JSON.parse(reportContent);
    expect(parsedReport).toEqual({
      error: { message: error.message, stack: error.stack },
    });

    expect(debugLoggerErrorSpy).toHaveBeenCalledWith(
      `${baseMessage} Partial report (excluding context) available at: ${expectedMinimalReportPath}`,
      error,
    );
  });

  it('should generate a report without context if context is not provided', async () => {
    const error = new Error('Error without context');
    error.stack = 'No context stack';
    const baseMessage = 'Simple error.';
    const type = 'general';
    const expectedReportPath = getExpectedReportPath(type);

    await reportError(error, baseMessage, undefined, type, testDir);

    const reportContent = await fs.readFile(expectedReportPath, 'utf-8');
    const parsedReport = JSON.parse(reportContent);

    expect(parsedReport).toEqual({
      error: { message: 'Error without context', stack: 'No context stack' },
    });

    expect(debugLoggerErrorSpy).toHaveBeenCalledWith(
      `${baseMessage} Full report available at: ${expectedReportPath}`,
      error,
    );
  });

  it('should default reportingDir to the dedicated error-reports directory under Storage.getGlobalTempDir()', async () => {
    vi.spyOn(Storage, 'getGlobalTempDir').mockReturnValue(testDir);
    const expectedDir = path.join(testDir, 'error-reports');
    expect(getErrorReportsDir()).toBe(expectedDir);

    const error = new Error('Default dir error');
    const type = 'default-dir';
    const expectedReportPath = path.join(
      expectedDir,
      `gemini-client-error-${type}-${MOCK_TIMESTAMP}.json`,
    );

    await reportError(error, 'Error occurred.', { key: 'val' }, type);

    const reportContent = await fs.readFile(expectedReportPath, 'utf-8');
    expect(JSON.parse(reportContent)).toEqual({
      error: { message: 'Default dir error', stack: error.stack },
      context: { key: '[REDACTED]' },
    });

    if (process.platform !== 'win32') {
      const dirStats = await fs.stat(expectedDir);
      const fileStats = await fs.stat(expectedReportPath);
      expect(dirStats.mode & 0o777).toBe(0o700);
      expect(fileStats.mode & 0o777).toBe(0o600);
    }
  });

  describe('non-fatal filesystem write error handling', () => {
    beforeEach(() => {
      resetErrorReportingWarningForTesting();
    });

    it.each(['EACCES', 'EPERM', 'EBUSY', 'ENOENT', 'ENOSPC'])(
      'should not throw and should emit a single warning on %s report write failure',
      async (code) => {
        const emitFeedbackSpy = vi
          .spyOn(coreEvents, 'emitFeedback')
          .mockImplementation(() => {});
        const writeError = Object.assign(new Error(`${code}: write blocked`), {
          code,
        });
        vi.spyOn(fs, 'writeFile').mockRejectedValue(writeError);

        await expect(
          reportError(
            new Error('First API error'),
            'Failed.',
            { a: 'secret' },
            'Turn.run-sendMessageStream',
            testDir,
          ),
        ).resolves.not.toThrow();

        await expect(
          reportError(
            new Error('Second API error'),
            'Failed again.',
            { b: 'secret' },
            'Turn.run-sendMessageStream',
            testDir,
          ),
        ).resolves.not.toThrow();

        expect(emitFeedbackSpy).toHaveBeenCalledTimes(1);
        expect(emitFeedbackSpy).toHaveBeenCalledWith(
          'warning',
          expect.stringContaining(code),
        );
      },
    );

    it('should also emit a warning on non-fatal minimal fallback write failure', async () => {
      const emitFeedbackSpy = vi
        .spyOn(coreEvents, 'emitFeedback')
        .mockImplementation(() => {});
      const ebusyError = Object.assign(new Error('EBUSY: file locked'), {
        code: 'EBUSY',
      });
      vi.spyOn(fs, 'writeFile').mockRejectedValue(ebusyError);

      await expect(
        reportError(
          new Error('Main error'),
          'Failed.',
          { a: BigInt(1) },
          'bigint-fail',
          testDir,
        ),
      ).resolves.not.toThrow();

      expect(emitFeedbackSpy).toHaveBeenCalledTimes(1);
      expect(emitFeedbackSpy).toHaveBeenCalledWith(
        'warning',
        expect.stringContaining('EBUSY'),
      );
    });
  });
});
