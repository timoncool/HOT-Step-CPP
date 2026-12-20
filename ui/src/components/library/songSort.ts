// songSort.ts — sort order for the Generations and Library lists (#469).
// Only keys stored per song: title, created_at, duration, rating.
import type { Song } from '@/types';

export type SortKey = 'name' | 'date' | 'duration' | 'rating';
export interface SortSpec { key: SortKey; dir: 'asc' | 'desc'; then: SortKey | 'none' }

export const SORT_KEYS: SortKey[] = ['name', 'date', 'duration', 'rating'];
/** Newest first = the order /api/songs sends. */
export const DEFAULT_SORT: SortSpec = { key: 'date', dir: 'desc', then: 'none' };

/** The direction a key takes as the secondary sort: A-Z, then newest/longest/best first. */
const THEN_DIR: Record<SortKey, 'asc' | 'desc'> = { name: 'asc', date: 'desc', duration: 'desc', rating: 'desc' };

function value(s: Song, key: SortKey): string | number | null {
  switch (key) {
    case 'name': return (s.title || '').toLowerCase();
    case 'rating': return s.rating ?? null;
    case 'date': {
      const t = s.created_at ? Date.parse(s.created_at.replace(' ', 'T') + 'Z') : s.createdAt ? new Date(s.createdAt).getTime() : NaN;
      return Number.isNaN(t) ? null : t;
    }
    case 'duration': {
      const d = s.duration;
      if (typeof d === 'number') return d;
      const m = /^(\d+):(\d{2})$/.exec(d || '');
      return m ? Number(m[1]) * 60 + Number(m[2]) : null;
    }
  }
}

/** Missing values (unrated, no date) sort last in either direction. */
function compare(a: Song, b: Song, key: SortKey, dir: 'asc' | 'desc'): number {
  const x = value(a, key), y = value(b, key);
  if (x === null || y === null) return x === y ? 0 : x === null ? 1 : -1;
  const c = typeof x === 'string' ? x.localeCompare(y as string, undefined, { numeric: true }) : x - (y as number);
  return dir === 'asc' ? c : -c;
}

/** A new array; equal songs keep their incoming (newest-first) order. */
export function sortSongs(songs: Song[], spec: SortSpec): Song[] {
  return [...songs].sort((a, b) =>
    compare(a, b, spec.key, spec.dir)
    || (spec.then !== 'none' && spec.then !== spec.key ? compare(a, b, spec.then, THEN_DIR[spec.then]) : 0));
}
