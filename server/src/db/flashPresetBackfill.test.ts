// flashPresetBackfill.test.ts — Flash rungs picked before presets had the column reach their album once.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

test('startup fills empty Flash preset slots from earlier picks, once', async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'flash-backfill-'));
  process.env.DATA_DIR = root;
  const { initDb, closeDb, getDb } = await import('./database.js');
  const lireek = await import('./lireekDb.js');
  const { insertDataset, updateDataset } = await import('../services/training/datasetsRepo.js');
  try {
    initDb();
    const artist = lireek.getOrCreateArtist('Fixture');
    const [fresh, held, kept] = ['A', 'B', 'C'].map(n => Number(lireek.saveLyricsSet(Number(artist.id), n, 0, []).id));
    const at = '2026-01-01T00:00:00.000Z';
    for (const [id, ls] of [['d1', fresh], ['d2', held], ['d3', kept]] as const) {
      insertDataset({ id, slug: id, name: id, sourceDir: id, recursive: false, customTag: '', tagPosition: 'prepend', genreRatio: 0,
        defaultArtist: '', defaultAlbum: '', defaultGenre: '', defaultLanguage: 'en', sampleCount: 1, labeledCount: 1, excludedCount: 0,
        status: 'built', builtAt: at, datasetJsonPath: '', albumName: '', createdAt: at, updatedAt: at });
      updateDataset(id, { lyricsSetId: ls });
    }
    lireek.upsertPreset(held, { adapterPath: 'keep' });
    lireek.upsertPreset(kept, { flashLmAdapterPath: 'hand-picked' });
    lireek.setSetting('flash_lm_linked', JSON.stringify({ d1: 'r1', d2: 'r2', d3: 'r3', gone: 'r4' }));
    getDb().prepare("DELETE FROM settings WHERE key = 'flash_presets_backfilled'").run();
    closeDb();

    initDb();
    assert.equal(lireek.getPreset(fresh)?.flash_lm_adapter_path, 'r1', 'an album without a preset gets one');
    assert.equal(lireek.getPreset(held)?.flash_lm_adapter_path, 'r2');
    assert.equal(lireek.getPreset(held)?.adapter_path, 'keep');
    assert.equal(lireek.getPreset(kept)?.flash_lm_adapter_path, 'hand-picked', 'a filled slot is left alone');

    lireek.upsertPreset(held, { flashLmAdapterPath: null });
    closeDb();
    initDb();
    assert.equal(lireek.getPreset(held)?.flash_lm_adapter_path, null, 'it runs once');
  } finally {
    closeDb();
    fs.rmSync(root, { recursive: true, force: true });
  }
});
