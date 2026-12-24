/**
 * In-app find (Ctrl/Cmd+F) state.
 *
 * Each surface (notes editor, transcript pane) searches its own content and
 * reports a match count here. Navigation runs over one combined sequence:
 * every notes match, then every transcript match, wrapping at both ends. A
 * surface that is not mounted counts zero matches.
 *
 * The current match is remembered relative to its surface, so content gained or
 * lost on the other surface does not move it.
 */
import { useMemo } from "react";
import { create } from "zustand";
import { findPatternFor } from "../lib/find";

export type FindSurface = "notes" | "transcript";

export type FindStore = {
  open: boolean;
  query: string;
  caseSensitive: boolean;
  notesCount: number;
  transcriptCount: number;
  /** The match navigated to, or `null` for the first match in the sequence. */
  cursor: { surface: FindSurface; index: number } | null;
  /** Bumped when the current match should be scrolled into view. */
  revealNonce: number;
  /** Bumped on each open request, so the bar re-takes focus. */
  openNonce: number;

  openFind: () => void;
  closeFind: () => void;
  setQuery: (query: string) => void;
  toggleCaseSensitive: () => void;
  setCount: (surface: FindSurface, count: number) => void;
  /** Move to the next (`1`) or previous (`-1`) match. */
  step: (delta: 1 | -1) => void;
};

/**
 * Position of the current match in the combined sequence, or `-1` when there
 * are no matches.
 */
export function currentPosition(
  s: Pick<FindStore, "notesCount" | "transcriptCount" | "cursor">,
): number {
  if (s.notesCount + s.transcriptCount === 0) return -1;
  if (s.cursor === null) return 0;
  const count = s.cursor.surface === "notes" ? s.notesCount : s.transcriptCount;
  if (count === 0) return 0;
  const index = Math.min(s.cursor.index, count - 1);
  return s.cursor.surface === "notes" ? index : s.notesCount + index;
}

/** Index of the current match within `surface`, or `-1` if it is not there. */
export function currentIndexIn(s: FindStore, surface: FindSurface): number {
  const position = currentPosition(s);
  if (position < 0) return -1;
  if (surface === "notes") return position < s.notesCount ? position : -1;
  return position >= s.notesCount ? position - s.notesCount : -1;
}

export const useFindStore = create<FindStore>((set) => ({
  open: false,
  query: "",
  caseSensitive: false,
  notesCount: 0,
  transcriptCount: 0,
  cursor: null,
  revealNonce: 0,
  openNonce: 0,

  openFind: () =>
    set((s) => ({
      open: true,
      openNonce: s.openNonce + 1,
      revealNonce: s.revealNonce + 1,
    })),
  closeFind: () =>
    set({ open: false, cursor: null, notesCount: 0, transcriptCount: 0 }),
  setQuery: (query) =>
    set((s) => ({ query, cursor: null, revealNonce: s.revealNonce + 1 })),
  toggleCaseSensitive: () =>
    set((s) => ({
      caseSensitive: !s.caseSensitive,
      cursor: null,
      revealNonce: s.revealNonce + 1,
    })),
  setCount: (surface, count) =>
    set((s) => {
      const key = surface === "notes" ? "notesCount" : "transcriptCount";
      return s[key] === count ? s : { [key]: count };
    }),
  step: (delta) =>
    set((s) => {
      const position = currentPosition(s);
      if (position < 0) return s;
      const total = s.notesCount + s.transcriptCount;
      const next = (position + delta + total) % total;
      return {
        cursor:
          next < s.notesCount
            ? { surface: "notes", index: next }
            : { surface: "transcript", index: next - s.notesCount },
        revealNonce: s.revealNonce + 1,
      };
    }),
}));

/** The pattern to highlight, or `null` when the bar is closed or empty. */
export function useFindPattern(): RegExp | null {
  const open = useFindStore((s) => s.open);
  const query = useFindStore((s) => s.query);
  const caseSensitive = useFindStore((s) => s.caseSensitive);
  return useMemo(
    () => (open ? findPatternFor(query, caseSensitive) : null),
    [open, query, caseSensitive],
  );
}
