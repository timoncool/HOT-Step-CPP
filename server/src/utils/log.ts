// Leveled logging for selected server console sources.
// HOT_LOG_LEVEL selects debug, info, warn or error; info preserves existing output.

export type LogLevel = 'debug' | 'info' | 'warn' | 'error';

const ORDER: Record<LogLevel, number> = { debug: 10, info: 20, warn: 30, error: 40 };

function levelFromEnv(): LogLevel {
  const raw = (process.env.HOT_LOG_LEVEL ?? '').toLowerCase();
  if (raw === 'debug' || raw === 'info' || raw === 'warn' || raw === 'error') return raw;
  return process.env.HOT_DEBUG === '1' ? 'debug' : 'info';
}

let overrideThreshold: number | undefined;

/** Set the level for this process. Exists for tests; the env var is the switch. */
export function setLogLevel(level: LogLevel): void {
  overrideThreshold = ORDER[level];
}

function emit(level: LogLevel, scope: string, message: string, detail: unknown[]): void {
  if (ORDER[level] < (overrideThreshold ?? ORDER[levelFromEnv()])) return;
  const line = scope ? `[${scope}] ${message}` : message;
  const write = level === 'error' ? console.error : level === 'warn' ? console.warn : console.log;
  if (detail.length === 0) write(line);
  else write(line, ...detail);
}

/** Diagnostic detail that is only useful while developing. */
export function logDebug(scope: string, message: string, ...detail: unknown[]): void {
  emit('debug', scope, message, detail);
}

export function logInfo(scope: string, message: string, ...detail: unknown[]): void {
  emit('info', scope, message, detail);
}

export function logWarn(scope: string, message: string, ...detail: unknown[]): void {
  emit('warn', scope, message, detail);
}

export function logError(scope: string, message: string, ...detail: unknown[]): void {
  emit('error', scope, message, detail);
}

/** The same four methods with the scope bound once, for a module or a loop. */
export function createLogger(scope: string) {
  return {
    debug: (message: string, ...detail: unknown[]) => logDebug(scope, message, ...detail),
    info: (message: string, ...detail: unknown[]) => logInfo(scope, message, ...detail),
    warn: (message: string, ...detail: unknown[]) => logWarn(scope, message, ...detail),
    error: (message: string, ...detail: unknown[]) => logError(scope, message, ...detail),
  };
}

/** Console-compatible methods retain the original arguments and formatting. */
export const leveledConsole = {
  log: (...args: unknown[]) => { if ((overrideThreshold ?? ORDER[levelFromEnv()]) <= ORDER.info) console.log(...args); },
  warn: (...args: unknown[]) => { if ((overrideThreshold ?? ORDER[levelFromEnv()]) <= ORDER.warn) console.warn(...args); },
  error: (...args: unknown[]) => { if ((overrideThreshold ?? ORDER[levelFromEnv()]) <= ORDER.error) console.error(...args); },
};