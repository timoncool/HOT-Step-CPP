import assert from 'node:assert/strict';
import test from 'node:test';
import { act, createElement, createRef } from 'react';
import { createRoot } from 'react-dom/client';
import { parseHTML } from 'linkedom';
import i18next from 'i18next';
import { initReactI18next } from 'react-i18next';

const { window, document } = parseHTML('<html><body><div id="root"></div><div id="timeline"></div></body></html>');
const stored = new Map<string, string>();
Object.assign(globalThis, {
  window, document, IS_REACT_ACT_ENVIRONMENT: true,
  ResizeObserver: class { observe() {} disconnect() {} },
  localStorage: {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value); },
    removeItem: (key: string) => { stored.delete(key); },
  },
});
await i18next.use(initReactI18next).init({ lng: 'en', resources: {} });
const { useTimelineView } = await import('./useTimelineView');

test('plain wheel pans in pixels, lines or pages and releases Follow when it moves', async t => {
  const scroller = createRef<HTMLDivElement>();
  scroller.current = document.querySelector<HTMLDivElement>('#timeline')!;
  Object.defineProperties(scroller.current, {
    clientWidth: { value: 200 },
    scrollWidth: { value: 1000 },
    scrollLeft: { value: 0, writable: true },
  });
  let follow = true;
  function Probe() {
    ({ follow } = useTimelineView({
      scrollerRef: scroller, lines: [], currentTime: 0, total: 15, anchorTime: 0,
    }).data);
    return null;
  }

  const root = createRoot(document.getElementById('root')!);
  t.after(async () => { await act(async () => { root.unmount(); }); });
  await act(async () => root.render(createElement(Probe)));

  async function wheel(deltaY: number, options: Partial<WheelEvent> = {}) {
    const event = Object.assign(new window.Event('wheel', { cancelable: true }), {
      deltaX: 0, deltaY, deltaMode: 0, ...options,
    });
    await act(async () => { scroller.current!.dispatchEvent(event); });
    return event.defaultPrevented;
  }

  assert.equal(follow, true);
  assert.equal(await wheel(-20), false);
  assert.equal(follow, true);
  assert.equal(await wheel(45, { ctrlKey: true }), false);
  assert.equal(await wheel(45, { shiftKey: true }), false);
  assert.equal(await wheel(45, { altKey: true }), false);
  assert.equal(await wheel(45, { metaKey: true }), false);
  assert.equal(await wheel(45, { deltaX: 60 }), false);
  assert.equal(scroller.current.scrollLeft, 0);

  assert.equal(await wheel(45), true);
  assert.equal(scroller.current.scrollLeft, 45);
  assert.equal(follow, false);
  assert.equal(await wheel(3, { deltaMode: 1 }), true);
  assert.equal(scroller.current.scrollLeft, 93);
  assert.equal(await wheel(2, { deltaMode: 2 }), true);
  assert.equal(scroller.current.scrollLeft, 493);
  assert.equal(await wheel(600), true);
  assert.equal(scroller.current.scrollLeft, 800);
  assert.equal(await wheel(20), false);

  await act(async () => root.render(null));
  assert.equal(await wheel(-45), false);
  assert.equal(scroller.current.scrollLeft, 800);
});
