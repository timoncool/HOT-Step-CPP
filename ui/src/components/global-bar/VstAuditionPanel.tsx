import { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { useTranslation } from 'react-i18next';
import { X } from 'lucide-react';
import type { MonitorSource, MonitorStatusResponse } from '../../../../server/src/contracts/vst';
import { fetchPeaks, peaksCached, type Peaks } from '@/audio/peaksClient';
import { Waveform } from '@/components/compare-studio/Waveform';
import { HintButton } from '@/components/shared/controls/HintButton';
import { Toggle } from '@/components/shared/controls/Toggle';
import { useBackdropDismiss } from '@/components/shared/overlays/useBackdropDismiss';
import { useVstChainStore } from '@/stores/vstChainStore';
import { formatClockFine } from '@/utils/format/format';

const actionClass = 'rounded-lg border border-zinc-300 px-2.5 py-1.5 text-xs font-medium hover:bg-violet-500/10 disabled:opacity-50 dark:border-white/15';
const sources: MonitorSource[] = ['raw', 'chain'];

function useMonitorPosition() {
  return useVstChainStore(s => s.monitorPosition);
}

export function VstAuditionPanel({ status, onClose }: { status: MonitorStatusResponse; onClose: () => void }) {
  const { t } = useTranslation();
  const dismiss = useBackdropDismiss(onClose);
  const [peaks, setPeaks] = useState<{ url: string; data: Peaks | null } | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveRequest, setSaveRequest] = useState<{ seq: number; previousError: string | null } | null>(null);
  const [saveTimedOut, setSaveTimedOut] = useState(false);
  const audition = useVstChainStore(s => s.auditionMonitor);
  const save = useVstChainStore(s => s.saveMonitor);
  const seek = useVstChainStore(s => s.seekMonitor);
  const { trackUrl, loopIn, loopOut, duration, dryDb, wetDb, wetGainDb } = status;

  useEffect(() => {
    if (!trackUrl) return;
    let current = true;
    void fetchPeaks(trackUrl).then(data => {
      if (current) setPeaks({ url: trackUrl, data });
    });
    return () => { current = false; };
  }, [trackUrl]);

  const saved = saveRequest !== null && status.savedSeq >= saveRequest.seq;
  const saveError = !saved && saveRequest && status.saveError
    && (saveTimedOut || status.saveError !== saveRequest.previousError) ? status.saveError : null;
  const savePending = saveRequest !== null && !saved && !saveError && !saveTimedOut;
  useEffect(() => {
    if (!savePending) return;
    const timer = window.setTimeout(() => setSaveTimedOut(true), 5000);
    return () => window.clearTimeout(timer);
  }, [savePending, saveRequest]);

  const saveStates = async () => {
    setSaving(true);
    setSaveTimedOut(false);
    setSaveRequest(null);
    const seq = await save();
    if (seq !== null) setSaveRequest({ seq, previousError: status.saveError });
    setSaving(false);
  };

  const loop = loopIn !== null && loopOut !== null && (loopIn > 0 || loopOut < duration)
    ? { start: loopIn, end: loopOut }
    : null;
  const readyToMatch = dryDb !== null && wetDb !== null;
  const match = () => {
    if (dryDb !== null && wetDb !== null) void audition({ wetGainDb: dryDb - wetDb });
  };

  return createPortal(
    <div data-portal-layer className="fixed inset-0 z-[150] flex items-center justify-center bg-black/50 p-3"
      {...dismiss}>
      <section role="dialog" aria-modal="true" aria-label={t('monitor.audition', 'VST audition')}
        className="w-full max-w-lg max-h-[85vh] overflow-y-auto rounded-2xl border border-zinc-200 bg-zinc-50 p-4 shadow-2xl dark:border-white/10 dark:bg-zinc-900"
        onKeyDown={event => {
          event.stopPropagation();
          if (event.key === 'Escape') onClose();
        }}>
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold">{t('monitor.audition', 'VST audition')}</h2>
          <button type="button" autoFocus onClick={onClose} aria-label={t('monitor.closeAudition', 'Close audition')}
            className="rounded p-1 text-zinc-500 hover:bg-zinc-200 dark:hover:bg-white/10">
            <X size={16} />
          </button>
        </div>

        <Waveform
          key={trackUrl}
          peaks={peaks && peaks.url === trackUrl ? peaks.data : trackUrl ? peaksCached(trackUrl) : null}
          duration={duration}
          engine={{ loop, setLoop: range => { void audition({ range }); }, useCurrentTime: useMonitorPosition }}
          onTap={time => { void seek(time); }}
          height={76}
          active
        />
        <div className="mt-2 flex items-center justify-between gap-2 text-xs">
          <span className="text-zinc-600 dark:text-zinc-400">
            {loop
              ? t('monitor.loopRange', '{{start}} to {{end}}', {
                start: formatClockFine(loop.start), end: formatClockFine(loop.end),
              })
              : t('monitor.dragLoop', 'Drag on the waveform to loop a range.')}
          </span>
          <button type="button" className={actionClass} disabled={!loop}
            onClick={() => { void audition({ range: null }); }}>
            {t('monitor.wholeTrack', 'Whole track')}
          </button>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
          <div role="group" aria-label={t('monitor.source', 'Audition source')}
            className="inline-flex gap-1 rounded-lg bg-zinc-200 p-1 dark:bg-white/5">
            {sources.map(source => (
              <button key={source} type="button" aria-pressed={status.ab === source}
                onClick={() => { void audition({ ab: source }); }}
                className={`rounded-md px-3 py-1 text-xs font-medium ${status.ab === source
                  ? 'bg-violet-600 text-white' : 'hover:bg-violet-500/10'}`}>
                {source === 'raw' ? t('monitor.raw', 'A · Raw') : t('monitor.chain', 'B · Chain')}
              </button>
            ))}
          </div>
          <div className="flex items-center gap-2">
            <HintButton className={actionClass} disabled={!readyToMatch} onClick={match}
              label={t('monitor.match', 'Match')}
              info={t('monitor.matchInfo', 'Wait for the loop to play, then apply a fixed gain to match the chain to the raw track.')}>
              {t('monitor.match', 'Match')}
            </HintButton>
            <output className="text-xs tabular-nums text-zinc-600 dark:text-zinc-400">
              {t('monitor.matchGain', '{{gain}} dB', { gain: `${wetGainDb > 0 ? '+' : ''}${wetGainDb.toFixed(1)}` })}
            </output>
          </div>
        </div>

        <ul className="mt-3 divide-y divide-zinc-200 rounded-lg border border-zinc-200 dark:divide-white/10 dark:border-white/10">
          {status.plugins.map(plugin => (
            <li key={plugin.uid} className="px-2.5 py-2">
              <Toggle size="sm" accent="violet" checked={!plugin.bypassed} label={plugin.name} aria-label={plugin.name}
                info={t('monitor.pluginBypass', 'Switch this plugin in or out for the current monitor session.')}
                onChange={checked => { void audition({ bypass: { uid: plugin.uid, bypassed: !checked } }); }} />
            </li>
          ))}
        </ul>

        <div className="mt-4 flex items-center gap-3">
          <button type="button" className={actionClass} disabled={saving || savePending}
            onClick={() => { void saveStates(); }}>
            {t('monitor.save', 'Save')}
          </button>
          <p role="status" className="min-w-0 break-words text-xs text-zinc-600 dark:text-zinc-400">
            {saving || savePending ? t('monitor.saving', 'Saving plugin states…')
              : saved ? t('monitor.saved', 'Plugin states saved.')
              : saveError ? t('monitor.saveFailed', 'Could not save {{files}}.', { files: saveError })
              : saveTimedOut ? t('monitor.saveTimeout', 'Waiting for the host timed out. Try Save again.')
              : t('monitor.stopSaves', 'Stop also saves plugin states.')}
          </p>
        </div>
      </section>
    </div>,
    document.body,
  );
}
