import assert from 'node:assert/strict';
import test, { type TestContext } from 'node:test';
import { parseHTML } from 'linkedom';
import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';

const { window, document } = parseHTML('<html><body><div id="root"></div></body></html>');
Object.assign(window, { location: { href: 'http://localhost/', origin: 'http://localhost' } });
Object.assign(globalThis, { window, document, IS_REACT_ACT_ENVIRONMENT: true });

const { SectionedLyricsEditor } = await import('./SectionedLyricsEditor');
const { lireekApi } = await import('@/services/lireekApi');

const original = 'Opening line\n\n[Chorus]\nRefrain here\n';

async function mount(t: TestContext, onSave?: (lyrics: string) => Promise<void>) {
  const root = createRoot(document.getElementById('root')!);
  t.after(async () => { await act(async () => root.unmount()); });
  const saves: string[] = [];
  const messages: string[] = [];
  const render = async (lyrics = original) => {
    await act(async () => root.render(createElement(SectionedLyricsEditor, {
      genId: 7, lyrics, provider: 'test-provider', model: 'test-model',
      onSave: onSave ?? (text => { saves.push(text); }),
      showToast: (message: string) => { messages.push(message); },
    })));
  };
  await render();
  return { render, saves, messages };
}

async function click(section: string, label: string) {
  const group = document.querySelector('[role="group"][aria-label="' + section + '"]');
  assert.ok(group, section);
  const button = Array.from(group.querySelectorAll('button')).find(node => node.textContent?.trim() === label);
  assert.ok(button, label);
  assert.equal(button.disabled, false);
  await act(async () => button.click());
}

async function submit(value: string) {
  const form = document.querySelector('form');
  const field = form?.querySelector('input, textarea');
  assert.ok(form && field);
  field.value = value;
  await act(async () => { form.dispatchEvent(new window.Event('submit', { bubbles: true, cancelable: true })); });
}

test('edits one section, cancels a draft, and adds a bracketed tag to untagged lyrics', async t => {
  const { render, saves, messages } = await mount(t);
  assert.equal(document.querySelector('textarea'), null);
  await click('[Chorus]', 'Edit');
  await click('[Chorus]', 'Cancel');
  assert.deepEqual(saves, []);
  await click('[Chorus]', 'Edit');
  await submit('New refrain');
  const edited = 'Opening line\n\n[Chorus]\nNew refrain\n';
  assert.deepEqual(saves, [edited]);
  await render(edited);
  await click('Untagged section', 'Add Tag');
  await submit('[Verse][Bridge]');
  assert.deepEqual(saves, [edited]);
  assert.match(messages[0], /Enter one tag/);
  await submit('Verse 1');
  assert.deepEqual(saves, [edited, '[Verse 1]\n' + edited]);
});

test('regenerates only the selected section with the current refinement model', async t => {
  const { saves } = await mount(t);
  const regenerate = t.mock.method(lireekApi, 'regenerateSection', async () => ({ body: 'New refrain' }));
  await click('[Chorus]', 'Regenerate');
  assert.deepEqual(regenerate.mock.calls[0].arguments, [7, {
    provider_name: 'test-provider', model: 'test-model', tag: '[Chorus]', body: 'Refrain here\n', lyrics: original,
  }]);
  assert.deepEqual(saves, ['Opening line\n\n[Chorus]\nNew refrain\n']);
});

test('preserves the draft when saving fails so it can be retried', async t => {
  const { messages } = await mount(t, async () => { throw new Error('Connection lost'); });
  await click('[Chorus]', 'Edit');
  await submit('A line worth keeping');
  assert.equal(document.querySelector('textarea')?.value, 'A line worth keeping');
  assert.match(messages[0], /Connection lost/);
});

test('discards a rewrite if the lyrics change before the model responds', async t => {
  const { render, saves } = await mount(t);
  let finish!: (result: { body: string }) => void;
  const response = new Promise<{ body: string }>(resolve => { finish = resolve; });
  t.mock.method(lireekApi, 'regenerateSection', () => response);

  await click('[Chorus]', 'Regenerate');
  await render('[Verse]\nOutside edit');
  await act(async () => finish({ body: 'New refrain' }));
  assert.deepEqual(saves, []);
});
