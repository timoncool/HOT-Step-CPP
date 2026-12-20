import { test } from 'node:test';
import assert from 'node:assert/strict';
import { stopAceServer, enginePausedError } from './aceEngineProcess.js';
import { aceClient } from './aceClient.js';
import { mm3Synth } from './backends/minimax/client.js';
import { yue2Synth } from './backends/yue2/client.js';
import { stemEngineFetch } from '../routes/stemStudio.js';

test('all three engine forwarders preserve the pause reason', async t => {
  const failure = new TypeError('fetch failed', { cause: { code: 'ECONNREFUSED' } });
  t.mock.method(globalThis, 'fetch', async () => { throw failure; });
  await assert.rejects(() => mm3Synth({} as any), err => err === failure);
  await stopAceServer('Paused for MM3 source preparation');
  assert.equal(enginePausedError().status, 503);
  for (const call of [() => aceClient.health(), () => aceClient.getJobResult('1'), () => mm3Synth({} as any), () => yue2Synth({} as any),
    ...['separate', 'progress', 'result', 'serve'].map(endpoint => () => stemEngineFetch(`http://engine/supersep/${endpoint}`))]) {
    await assert.rejects(call, (err: any) => err.status === 503 && err.message === 'Engine paused for MM3 source preparation, retry when it finishes');
  }
});
