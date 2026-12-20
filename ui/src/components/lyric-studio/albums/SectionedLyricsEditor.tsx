import React, { useLayoutEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Loader2, RefreshCw } from 'lucide-react';
import { HintButton } from '@/components/shared/controls/HintButton';
import { lireekApi } from '@/services/lireekApi';
import { replaceSection, splitSections } from '@/utils/lyrics/lyricSections';
import { errorMessage } from '@/utils/format/errorMessage';

const actionClass = 'rounded-lg px-3 py-1 text-xs font-medium disabled:opacity-50';
const fieldClass = 'w-full rounded-lg border border-zinc-300 bg-transparent p-2 font-mono text-sm focus:border-pink-500/60 focus:outline-none dark:border-white/15';

type Draft = { index: number; field: 'body' | 'tag'; genId: number; lyrics: string };

export const SectionedLyricsEditor: React.FC<{
  genId: number;
  lyrics: string;
  provider: string;
  model?: string;
  loadingProvider?: boolean;
  onSave: (lyrics: string) => void | Promise<void>;
  showToast: (msg: string) => void;
}> = ({ genId, lyrics, provider, model, loadingProvider, onSave, showToast }) => {
  const { t } = useTranslation();
  const [draft, setDraft] = useState<Draft | null>(null);
  const [busy, setBusy] = useState<number | null>(null);
  const input = useRef<HTMLInputElement | HTMLTextAreaElement | null>(null);
  const version = useRef<object | null>(null);
  const sections = splitSections(lyrics);
  const activeDraft = draft?.genId === genId && draft.lyrics === lyrics ? draft : null;
  const locked = busy !== null || activeDraft !== null;
  const regenerateLabel = t('lyric.section.regenerate', 'Regenerate');

  // A rewrite can finish after a refresh or after the song is closed.
  useLayoutEffect(() => {
    version.current = {};
    return () => { version.current = null; };
  }, [genId, lyrics]);

  const commit = async (index: number, next: { tag?: string; body?: string }) => {
    const section = sections[index];
    const out = replaceSection(lyrics, index, {
      tag: next.tag ?? section.tag,
      body: next.body ?? section.body,
    });
    if (out !== lyrics) await onSave(out);
  };

  const saveDraft = async (editing: Draft) => {
    if (!input.current || busy !== null) return;
    const value = input.current.value;
    let change: { tag?: string; body?: string } = { body: value };
    if (editing.field === 'tag') {
      const raw = value.trim();
      const name = raw.startsWith('[') && raw.endsWith(']') ? raw.slice(1, -1).trim() : raw;
      if ((raw && !name) || /[[\]\r\n]/.test(name)) {
        showToast(t('lyric.section.invalidTag', 'Enter one tag, such as Chorus or [Chorus].'));
        return;
      }
      change = { tag: name ? '[' + name + ']' : '' };
    }
    setBusy(editing.index);
    try {
      await commit(editing.index, change);
      setDraft(null);
    } catch (err) {
      showToast(t('lyric.section.saveFailed', 'Could not save the section. {{reason}}', { reason: errorMessage(err) }));
    } finally {
      setBusy(null);
    }
  };

  const regenerate = async (index: number) => {
    if (locked || loadingProvider) return;
    if (!provider) {
      showToast(t('lyric.section.selectModel', 'Select a refinement model first.'));
      return;
    }
    const startVersion = version.current;
    const { tag, body } = sections[index];
    setBusy(index);
    try {
      const result = await lireekApi.regenerateSection(genId, { provider_name: provider, model, tag, body, lyrics });
      if (version.current === startVersion) await commit(index, { body: result.body });
    } catch (err) {
      if (version.current === startVersion) {
        showToast(t('lyric.section.regenerateFailed', 'Could not regenerate the section. {{reason}}', { reason: errorMessage(err) }));
      }
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="space-y-3">
      {sections.map((section, index) => {
        const label = section.tag || t('lyric.section.untagged', 'Untagged section');
        const body = section.body.replace(/(?:\r?\n)+$/, '');
        const editing = activeDraft?.index === index ? activeDraft : null;
        return (
          <div key={index} role="group" aria-label={label} aria-busy={busy === index}
            className="space-y-2 rounded-xl border border-zinc-200 bg-black/5 p-3 dark:border-white/5 dark:bg-black/40">
            <div className="flex flex-wrap items-center gap-2">
              <span className="mr-auto break-words font-mono text-sm text-pink-700 dark:text-pink-400">{label}</span>
              <button type="button" onClick={() => setDraft({ index, field: 'body', genId, lyrics })} disabled={locked}
                className={actionClass + ' bg-zinc-500/10 hover:bg-zinc-500/20'}>
                {t('lyric.section.edit', 'Edit')}
              </button>
              <button type="button" onClick={() => setDraft({ index, field: 'tag', genId, lyrics })} disabled={locked}
                className={actionClass + ' bg-zinc-500/10 hover:bg-zinc-500/20'}>
                {section.tag ? t('lyric.section.editTag', 'Edit Tag') : t('lyric.section.addTag', 'Add Tag')}
              </button>
              <HintButton label={regenerateLabel}
                info={t('lyric.section.regenerateHint', 'Ask the lyric LLM to rewrite only this section')}
                onClick={() => void regenerate(index)} disabled={locked || loadingProvider}
                className={actionClass + ' flex items-center gap-1.5 bg-purple-500/20 text-purple-800 hover:bg-purple-500/30 dark:text-purple-300'}>
                {busy === index && !editing ? <Loader2 className="h-3 w-3 animate-spin" /> : <RefreshCw className="h-3 w-3" />}
                {regenerateLabel}
              </HintButton>
            </div>
            {editing && (
              <form onSubmit={event => { event.preventDefault(); void saveDraft(editing); }} className="space-y-2">
                {editing.field === 'tag' ? (
                  <input ref={el => { input.current = el; }} autoFocus defaultValue={section.tag} disabled={busy !== null}
                    aria-label={t('lyric.section.tag', 'Section tag')}
                    placeholder={t('lyric.section.tagPlaceholder', '[Chorus]')}
                    className={fieldClass} />
                ) : (
                  <textarea ref={el => { input.current = el; }} autoFocus defaultValue={body} disabled={busy !== null}
                    aria-label={t('lyric.section.lines', 'Section lines')}
                    rows={Math.max(3, body.split('\n').length + 1)}
                    className={fieldClass + ' resize-y leading-relaxed'} />
                )}
                <div className="flex justify-end gap-2">
                  <button type="button" onClick={() => setDraft(null)} disabled={busy !== null}
                    className={actionClass + ' bg-zinc-500/10 hover:bg-zinc-500/20'}>{t('common.cancel', 'Cancel')}</button>
                  <button type="submit" disabled={busy !== null}
                    className={actionClass + ' bg-pink-600 text-white hover:bg-pink-700'}>{t('common.save', 'Save')}</button>
                </div>
              </form>
            )}
            {editing?.field !== 'body' && (
              <p className="whitespace-pre-wrap break-words px-2 font-mono text-sm leading-relaxed">{body}</p>
            )}
          </div>
        );
      })}
    </div>
  );
};
