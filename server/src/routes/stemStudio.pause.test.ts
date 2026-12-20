import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import express from 'express';
import type { AddressInfo } from 'node:net';
import { config } from '../config.js';

test('SuperSep progress reports the job holding a paused engine', async t => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'stem-pause-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const originalDir = config.data.dir;
  config.data.dir = root;
  t.after(() => { config.data.dir = originalDir; });
  const source = path.join(root, 'input.wav'); fs.writeFileSync(source, Buffer.from('fixture'));
  const { stopAceServer } = await import('../services/aceEngineProcess.js');
  const { default: router } = await import('./stemStudio.js');
  await stopAceServer('Paused for test training');
  t.mock.method(globalThis, 'fetch', async () => { throw new Error('fetch failed'); });
  const app = express(); app.use(express.json()); app.use('/api/stem-studio', router);
  const server = app.listen(0, '127.0.0.1'); await new Promise<void>(r => server.once('listening', r));
  t.after(() => server.close());
  const port = (server.address() as AddressInfo).port;
  const request = (method: string, route: string, body?: object) => new Promise<any>((resolve, reject) => {
    const req = http.request({ host: '127.0.0.1', port, path: `/api/stem-studio${route}`, method, headers: { 'content-type': 'application/json' } }, res => {
      let data = ''; res.on('data', chunk => { data += chunk; }); res.on('end', () => resolve(JSON.parse(data)));
    });
    req.on('error', reject); req.end(body ? JSON.stringify(body) : undefined);
  });
  const { id } = await request('POST', '/supersep', { sourceAudioUrl: source });
  let progress: any;
  for (let i = 0; i < 50; i++) {
    progress = await request('GET', `/${id}/progress`);
    if (progress.status === 'failed') break;
    await new Promise(r => setTimeout(r, 20));
  }
  assert.equal(progress.status, 'failed');
  assert.equal(progress.error, 'Engine paused for test training, retry when it finishes');
});
