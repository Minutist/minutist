/**
 * Find-in-notes highlighting.
 *
 * A decoration-only ProseMirror plugin: it never changes the document. The
 * search pattern and the current match arrive as transaction metadata
 * ({@link setFindHighlight}); the document is scanned only while a pattern is
 * set, and rescanned when it changes.
 *
 * Text is matched per textblock, so a match may run across marks but not across
 * blocks. A transcript chip (an atom whose text lives in an attribute) counts as
 * one match and is highlighted whole.
 */
import { Extension } from "@tiptap/core";
import type { Editor } from "@tiptap/core";
import { Plugin, PluginKey } from "@tiptap/pm/state";
import type { EditorState } from "@tiptap/pm/state";
import { Decoration, DecorationSet } from "@tiptap/pm/view";
import type { Node as ProseMirrorNode } from "@tiptap/pm/model";
import { findRanges } from "../lib/find";
import { CHIP_NODE_NAME } from "./transcript-chip";

type FindMatch = { from: number; to: number; wholeNode: boolean };

type FindMeta = { pattern: RegExp | null; active: number };

type FindState = FindMeta & {
  matches: FindMatch[];
  decorations: DecorationSet;
};

const findHighlightKey = new PluginKey<FindState>("findHighlight");

function findInDoc(
  doc: ProseMirrorNode,
  pattern: RegExp | null,
): FindMatch[] {
  const matches: FindMatch[] = [];
  if (pattern === null) return matches;
  doc.descendants((node, pos) => {
    if (node.type.name === CHIP_NODE_NAME) {
      if (String(node.attrs.text).search(pattern) !== -1) {
        matches.push({ from: pos, to: pos + node.nodeSize, wholeNode: true });
      }
      return false;
    }
    if (!node.isTextblock) return true;
    // One placeholder character per inline leaf keeps string offsets equal to
    // document offsets.
    const text = node.textBetween(0, node.content.size, undefined, "\ufffc");
    for (const [start, end] of findRanges(text, pattern)) {
      matches.push({
        from: pos + 1 + start,
        to: pos + 1 + end,
        wholeNode: false,
      });
    }
    return false;
  });
  return matches;
}

function decorate(
  doc: ProseMirrorNode,
  matches: FindMatch[],
  active: number,
): DecorationSet {
  return DecorationSet.create(
    doc,
    matches.map((m, i) => {
      const attrs = {
        class: i === active ? "find-match find-match--current" : "find-match",
      };
      return m.wholeNode
        ? Decoration.node(m.from, m.to, attrs)
        : Decoration.inline(m.from, m.to, attrs);
    }),
  );
}

/** Set what the editor highlights; a no-op when nothing would change. */
export function setFindHighlight(
  editor: Editor,
  pattern: RegExp | null,
  active: number,
): void {
  const current = findHighlightKey.getState(editor.state);
  if (current?.pattern === pattern && current.active === active) return;
  const meta: FindMeta = { pattern, active };
  editor.view.dispatch(editor.state.tr.setMeta(findHighlightKey, meta));
}

/** Number of matches the editor currently highlights. */
export function findMatchCount(state: EditorState): number {
  return findHighlightKey.getState(state)?.matches.length ?? 0;
}

export const FindHighlight = Extension.create({
  name: "findHighlight",

  addProseMirrorPlugins() {
    return [
      new Plugin<FindState>({
        key: findHighlightKey,
        state: {
          init: () => ({
            pattern: null,
            active: -1,
            matches: [],
            decorations: DecorationSet.empty,
          }),
          apply: (tr, prev, _oldState, newState) => {
            const meta = tr.getMeta(findHighlightKey) as FindMeta | undefined;
            const { pattern, active } = meta ?? prev;
            const rescan =
              pattern !== prev.pattern || (tr.docChanged && pattern !== null);
            if (!meta && !rescan) return prev;
            const matches = rescan
              ? findInDoc(newState.doc, pattern)
              : prev.matches;
            return {
              pattern,
              active,
              matches,
              decorations: decorate(newState.doc, matches, active),
            };
          },
        },
        props: {
          decorations: (state) => findHighlightKey.getState(state)?.decorations,
        },
      }),
    ];
  },
});
