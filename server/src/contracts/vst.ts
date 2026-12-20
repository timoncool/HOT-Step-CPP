// contracts/vst.ts — wire shapes for /api/vst (server/src/routes/vst.ts).
//
// VstPlugin and ChainEntry used to be declared in the route file itself and
// duplicated again as api.ts's own copies (VstPlugin, VstChainEntry) — same
// shape, three places. This is now the one definition.

export interface VstPlugin {
  name: string;
  vendor: string;
  version: string;
  path: string;
  uid: string;
  subcategories: string;
}

export interface ChainEntry {
  uid: string;
  name: string;
  vendor: string;
  /** .vst3 module path. */
  path: string;
  enabled: boolean;
  /** .vststate file path (may not exist yet). */
  statePath: string;
}

export interface ChainConfig { plugins: ChainEntry[] }

/** `failed` lists modules whose scan crashed, hung or exited non-zero; the rest still load. */
export interface ScanPluginsResponse { plugins: VstPlugin[]; failed?: { path: string; error: string }[] }
export type GetChainResponse = ChainConfig;
export type UpdateChainResponse = ChainConfig;

export interface GuiResponse { ok: true; pid: number | undefined }
export interface ProcessResponse { ok: true; skipped?: true; elapsed?: number }

export interface MonitorStartResponse { ok: true; pid: number | undefined; plugins: number }
export interface MonitorStopResponse { ok: true; wasRunning: boolean }
export interface MonitorSwitchResponse { ok: true }
export type MonitorSource = 'raw' | 'chain';

export interface MonitorAuditionRequest {
  range?: { start: number; end: number } | null;
  ab?: MonitorSource;
  bypass?: { uid: string; bypassed: boolean };
  wetGainDb?: number;
}

export interface MonitorStatusResponse {
  supported: boolean;
  running: boolean;
  paused: boolean;
  pid: number | null;
  position: number;
  duration: number;
  trackUrl: string | null;
  plugins: { uid: string; name: string; bypassed: boolean }[];
  loopIn: number | null;
  loopOut: number | null;
  ab: MonitorSource;
  wetGainDb: number;
  dryDb: number | null;
  wetDb: number | null;
  latency: number;
  savedSeq: number;
  saveError: string | null;
}

export interface MonitorAuditionResponse { ok: true }
export interface MonitorSaveResponse { ok: true; saveSeq: number }
export interface MonitorSeekResponse { ok: true; position: number }
export interface MonitorPauseResponse { ok: true }
export interface MonitorResumeResponse { ok: true }
export type MonitorRestartResponse = MonitorStartResponse;
