// StarRating.tsx — 1-5 stars on a song row (#470). Clicking the current star clears it.
import { Star } from 'lucide-react';
import { useTranslation } from 'react-i18next';

export function StarRating({ rating, onRate, size = 12 }: {
  rating?: number | null;
  onRate?: (rating: number | null) => void;
  size?: number;
}) {
  const { t } = useTranslation();
  const value = rating ?? 0;
  return (
    <span className="inline-flex items-center flex-shrink-0" onClick={e => e.stopPropagation()} onDoubleClick={e => e.stopPropagation()}>
      {[1, 2, 3, 4, 5].map(n => (
        <button
          key={n}
          type="button"
          disabled={!onRate}
          onClick={() => onRate?.(n === value ? null : n)}
          className="p-px text-zinc-400 dark:text-zinc-600 hover:text-amber-400 disabled:hover:text-zinc-400 transition-colors"
          title={n === value ? t('library.rating.clear', 'Clear rating') : t('library.rating.set', 'Rate {{n}} of 5', { n })}
          aria-label={t('library.rating.set', 'Rate {{n}} of 5', { n })}
        >
          <Star size={size} className={n <= value ? 'fill-amber-400 text-amber-400' : ''} />
        </button>
      ))}
    </span>
  );
}
