/**
 * In-app find (Ctrl/Cmd+F): the bar driving the real notes editor and
 * transcript pane together.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor } from "@testing-library/react";
import { act } from "react";
import type { Editor as TiptapEditor } from "@tiptap/core";

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(),
  Channel: vi.fn(),
  convertFileSrc: (path: string) => path,
}));
vi.mock("@tauri-apps/api/event", () => ({
  listen: vi.fn().mockResolvedValue(() => {}),
  once: vi.fn().mockResolvedValue(() => {}),
  emit: vi.fn().mockResolvedValue(undefined),
}));
vi.mock("@tauri-apps/api/webviewWindow", () => ({ WebviewWindow: vi.fn() }));
vi.mock("../ipc/notes", () => ({
  saveNotes: vi.fn().mockResolvedValue(undefined),
  loadNotes: vi.fn().mockResolvedValue(null),
  applyNotesUpdate: vi.fn().mockResolvedValue(undefined),
  loadNotesYdoc: vi.fn().mockResolvedValue(null),
}));

import { Editor } from "../editor/Editor";
import { TranscriptPane } from "../transcript/TranscriptPane";
import { FindBar } from "../shell/FindBar";
import { useFindStore } from "../state/find";
import { useRecordingStore } from "../state/recording";
import { useMeetingsStore } from "../state/meetings";
import type { Segment } from "../ipc/bindings";

function segment(start_ms: number, text: string): Segment {
  return { start_ms, end_ms: start_ms + 1000, text, words: [], shared_speakers: [] };
}

/**
 * Two matches for "alpha" in the notes (one case-sensitive), three in the
 * transcript (all lower-case).
 */
async function renderSurfaces() {
  act(() => {
    useRecordingStore.setState({
      transcript: [segment(0, "alpha one"), segment(2000, "two alpha alpha")],
    });
  });
  render(
    <div className="main-window__panes">
      <FindBar enabled />
      <Editor />
      <TranscriptPane />
    </div>,
  );
  const notes = await waitFor(() => screen.getByLabelText("Notes"));
  const editor = (notes as HTMLElement & { editor: TiptapEditor }).editor;
  act(() => {
    editor.commands.setContent("<p>al<strong>pha</strong> beta</p><p>Alpha</p>");
  });
  return editor;
}

/** Dispatch a shortcut; returns `false` when the default was prevented. */
function press(key: string, init: KeyboardEventInit = {}) {
  return fireEvent.keyDown(document.body, { key, ...init });
}

function search(query: string) {
  press("f", { ctrlKey: true });
  fireEvent.change(screen.getByRole("textbox", { name: "Find in meeting" }), {
    target: { value: query },
  });
}

function count() {
  return screen.getByRole("search").querySelector(".find-bar__count")?.textContent;
}

function click(name: string) {
  fireEvent.click(screen.getByRole("button", { name }));
}

/** Which surface holds the current match, and the text around it. */
function currentMatch() {
  const current = document.querySelectorAll(".find-match--current");
  const first = current[0];
  if (!first) return null;
  const row = first.closest(".transcript-pane__row");
  if (row) {
    const marks = Array.from(row.querySelectorAll(".find-match"));
    return `transcript:${row.getAttribute("data-index")}:${marks.indexOf(first)}`;
  }
  return `notes:${first.closest("p")?.textContent?.includes("beta") ? 0 : 1}`;
}

describe("in-app find", () => {
  beforeEach(() => {
    act(() => {
      useFindStore.setState(useFindStore.getInitialState(), true);
      useRecordingStore.setState({ state: { kind: "idle" }, transcript: [] });
      useMeetingsStore.setState({ openMeetingId: null, openMeetingState: null });
    });
  });

  afterEach(cleanup);

  it("suppresses the native find bar and opens a focused bar on Ctrl+F and Cmd+F", async () => {
    await renderSurfaces();
    expect(screen.queryByRole("search")).toBeNull();

    expect(press("f", { ctrlKey: true })).toBe(false);
    const input = screen.getByRole("textbox", { name: "Find in meeting" });
    expect(input).toHaveFocus();

    fireEvent.keyDown(input, { key: "Escape" });
    expect(screen.queryByRole("search")).toBeNull();

    expect(press("f", { metaKey: true })).toBe(false);
    expect(screen.getByRole("search")).toBeInTheDocument();
  });

  it("cancels the shortcut without opening when no meeting is on screen", () => {
    render(<FindBar enabled={false} />);
    expect(press("f", { ctrlKey: true })).toBe(false);
    expect(screen.queryByRole("search")).toBeNull();
  });

  it("counts matches across the notes and the transcript", async () => {
    await renderSurfaces();
    search("alpha");
    expect(count()).toBe("1 of 5");

    click("Match case");
    expect(count()).toBe("1 of 4");

    fireEvent.change(screen.getByRole("textbox", { name: "Find in meeting" }), {
      target: { value: "zebra" },
    });
    expect(count()).toBe("No results");
    expect(document.querySelector(".find-match")).toBeNull();
  });

  it("steps through notes then transcript, wrapping in both directions", async () => {
    await renderSurfaces();
    search("alpha");
    const input = screen.getByRole("textbox", { name: "Find in meeting" });

    const forward = [currentMatch()];
    for (let i = 0; i < 5; i += 1) {
      fireEvent.keyDown(input, { key: "Enter" });
      forward.push(currentMatch());
    }
    expect(forward).toEqual([
      "notes:0",
      "notes:1",
      "transcript:0:0",
      "transcript:1:0",
      "transcript:1:1",
      "notes:0",
    ]);

    fireEvent.keyDown(input, { key: "Enter", shiftKey: true });
    expect(currentMatch()).toBe("transcript:1:1");
    expect(count()).toBe("5 of 5");
    click("Previous match");
    expect(currentMatch()).toBe("transcript:1:0");
    click("Next match");
    expect(currentMatch()).toBe("transcript:1:1");
  });

  it("follows content changes and keeps the current match in place", async () => {
    const editor = await renderSurfaces();
    search("alpha");
    click("Next match");
    click("Next match");
    expect(currentMatch()).toBe("transcript:0:0");

    act(() => {
      editor.commands.insertContentAt(editor.state.doc.content.size, "<p>alpha</p>");
    });
    expect(count()).toBe("4 of 6");
    expect(currentMatch()).toBe("transcript:0:0");

    act(() => {
      useRecordingStore.setState({
        transcript: [
          ...useRecordingStore.getState().transcript,
          segment(4000, "more alpha"),
        ],
      });
    });
    expect(count()).toBe("4 of 7");
    expect(currentMatch()).toBe("transcript:0:0");
  });

  it("removes every highlight on Escape", async () => {
    await renderSurfaces();
    search("alpha");
    expect(document.querySelector(".find-match")).not.toBeNull();

    // jsdom leaves `keyCode` at 0, which ProseMirror reads; 27 makes the editor
    // cancel the event as it does in a real webview.
    fireEvent.keyDown(screen.getByLabelText("Notes"), {
      key: "Escape",
      keyCode: 27,
    });
    expect(screen.queryByRole("search")).toBeNull();
    expect(document.querySelector(".find-match")).toBeNull();
  });
});
