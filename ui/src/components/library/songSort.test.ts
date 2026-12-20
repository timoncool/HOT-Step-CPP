import test from 'node:test';
import assert from 'node:assert/strict';
import { sortSongs, DEFAULT_SORT } from './songSort';
import type { Song } from '@/types';

const s = (id: string, title: string, o: Partial<Song> = {}) =>
  ({ id, title, duration: 0, created_at: '2026-01-01 00:00:00', tags: [], ...o }) as unknown as Song;
const ids = (l: Song[]) => l.map(x => x.id).join(',');

const list = [
  s('a', 'banana', { rating: 3, duration: 100, created_at: '2026-01-02 00:00:00' }),
  s('b', 'Apple', { rating: 5, duration: 100, created_at: '2026-01-03 00:00:00' }),
  s('c', 'cherry', { rating: null, duration: 50, created_at: '2026-01-01 00:00:00' }),
  s('d', 'date', { rating: 3, duration: '2:00' as unknown as number, created_at: '2026-01-04 00:00:00' }),
];

test('name is case-insensitive', () => assert.equal(ids(sortSongs(list, { key: 'name', dir: 'asc', then: 'none' })), 'b,a,c,d'));
test('date desc is newest first, asc oldest first', () => {
  assert.equal(ids(sortSongs(list, DEFAULT_SORT)), 'd,b,a,c');
  assert.equal(ids(sortSongs(list, { key: 'date', dir: 'asc', then: 'none' })), 'c,a,b,d');
});
test('duration reads numbers and m:ss', () => assert.equal(ids(sortSongs(list, { key: 'duration', dir: 'desc', then: 'none' })), 'd,a,b,c'));
test('unrated is last in both directions', () => {
  assert.equal(ids(sortSongs(list, { key: 'rating', dir: 'desc', then: 'none' })), 'b,a,d,c');
  assert.equal(ids(sortSongs(list, { key: 'rating', dir: 'asc', then: 'none' })), 'a,d,b,c');
});
test('secondary key breaks ties only', () => {
  assert.equal(ids(sortSongs(list, { key: 'rating', dir: 'desc', then: 'name' })), 'b,a,d,c');
  assert.equal(ids(sortSongs(list, { key: 'rating', dir: 'desc', then: 'date' })), 'b,d,a,c');
});
test('does not mutate the input', () => { const before = ids(list); sortSongs(list, { key: 'name', dir: 'asc', then: 'none' }); assert.equal(ids(list), before); });
