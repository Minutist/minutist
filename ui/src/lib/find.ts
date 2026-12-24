/**
 * Text matching shared by the two in-app find surfaces (notes editor and
 * transcript pane), so both agree on what counts as a match.
 */

/** A half-open `[start, end)` character range within a searched string. */
export type TextRange = readonly [start: number, end: number];

/**
 * The global pattern matching `query` literally, or `null` for an empty query.
 * Case folding is left to the regex engine, so match offsets always index the
 * searched string itself.
 */
export function findPatternFor(
  query: string,
  caseSensitive: boolean,
): RegExp | null {
  if (query === "") return null;
  const literal = query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return new RegExp(literal, caseSensitive ? "gu" : "giu");
}

/** Every non-overlapping match of `pattern` in `text`, in order. */
export function findRanges(text: string, pattern: RegExp): TextRange[] {
  return Array.from(text.matchAll(pattern), (m) => [
    m.index,
    m.index + m[0].length,
  ]);
}
