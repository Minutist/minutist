#!/usr/bin/env node
/**
 * Generates a base64-encoded Y.js v1 update encoding the dev-shim notes content.
 *
 * Output is the value of DEV_NOTES_YDOC_B64 in ui/src/ipc/dev-shim.ts. Paste
 * the printed string constant there when DEV_NOTES_JSON changes.
 *
 * Uses @tiptap/y-tiptap and @tiptap/pm from the ui/ node_modules with a minimal
 * ProseMirror schema that matches the Tiptap editor's paragraph/heading/blockquote
 * types, including the data-anchor-ms attribute.
 *
 * Usage (from repo root):
 *   node scripts/gen-dev-ydoc.mjs
 */
import { createRequire } from "module";
const require = createRequire(import.meta.url);

const Y = require("../ui/node_modules/yjs");
const { Schema } = require("../ui/node_modules/@tiptap/pm/dist/model/index.cjs");
const { prosemirrorJSONToYDoc } = require("../ui/node_modules/@tiptap/y-tiptap/dist/y-tiptap.cjs");

const schema = new Schema({
  nodes: {
    doc: { content: "block+" },
    paragraph: {
      group: "block",
      content: "inline*",
      attrs: {
        "data-anchor-ms":   { default: null },
        "data-anchor-wall": { default: null },
      },
      parseDOM: [{ tag: "p" }],
      toDOM() { return ["p", 0]; },
    },
    heading: {
      group: "block",
      content: "inline*",
      attrs: { level: { default: 1 } },
      parseDOM: [1,2,3,4,5,6].map(i => ({ tag: `h${i}`, attrs: { level: i } })),
      toDOM(node) { return [`h${node.attrs.level}`, 0]; },
    },
    blockquote: {
      group: "block",
      content: "block+",
      parseDOM: [{ tag: "blockquote" }],
      toDOM() { return ["blockquote", 0]; },
    },
    text: { group: "inline" },
  },
  marks: {},
});

// Must match DEV_NOTES_JSON in ui/src/ipc/dev-shim.ts.
const DEV_NOTES_JSON = {
  type: "doc",
  content: [
    {
      type: "heading",
      attrs: { level: 1 },
      content: [{ type: "text", text: "Launch sync — Tuesday" }],
    },
    {
      type: "paragraph",
      content: [
        {
          type: "text",
          text: "Three open risks against the date; offline model download is the one to watch. First-run should feel deliberate.",
        },
      ],
    },
    {
      type: "paragraph",
      attrs: { "data-anchor-ms": 24100, "data-anchor-wall": null },
      content: [
        {
          type: "text",
          text: "Owner: progress affordance + retry path. Target: this week.",
        },
      ],
    },
    {
      type: "heading",
      attrs: { level: 2 },
      content: [{ type: "text", text: "Design direction" }],
    },
    {
      type: "paragraph",
      content: [
        {
          type: "text",
          text: "Transcript and notes should read as one document — warm paper, a single oxblood ink accent, timestamps as quiet marginalia.",
        },
      ],
    },
    {
      type: "blockquote",
      content: [
        {
          type: "paragraph",
          content: [
            {
              type: "text",
              text: "It should feel like writing on a fine sheet of paper on a warm desk.",
            },
          ],
        },
      ],
    },
  ],
};

const ydoc = prosemirrorJSONToYDoc(schema, DEV_NOTES_JSON, "prosemirror");
const update = Y.encodeStateAsUpdate(ydoc);
const b64 = Buffer.from(update).toString("base64");

console.log(`// Update DEV_NOTES_YDOC_B64 in ui/src/ipc/dev-shim.ts:`);
console.log(`const DEV_NOTES_YDOC_B64 =`);
console.log(`  "${b64}";`);
