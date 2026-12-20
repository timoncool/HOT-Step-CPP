import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

// The YuE2 renderer snapshots YuE2's saved picks, which live in the settings table.
process.env.DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'flash-yue2-render-'));
const database = await import('../../../db/database.js');
database.initDb();
const { flashOptions } = await import('./index.js');

test('YuE2 renderer drops the Flash DiT adapter, keeps the LM adapter', () => {
  const picks = { flashLmAdapter: 'lm.safetensors', flashDitAdapter: 'dit.safetensors' };
  const options = (flashRenderer: string, dit = ['dit.safetensors']) =>
    flashOptions({ ...picks, flashRenderer }, ['lm.safetensors'], dit);
  assert.equal(options('flash').flashDitAdapter, 'dit.safetensors');
  assert.equal(options('yue2').flashDitAdapter, '');
  assert.equal(options('yue2').flashLmAdapter, 'lm.safetensors');
  // A DiT file removed since does not block a YuE2 render that never loads it.
  assert.equal(options('yue2', []).flashDitAdapter, '');
});
