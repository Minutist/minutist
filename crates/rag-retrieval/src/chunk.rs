//! Markdown / transcript chunking for retrieval.
//!
//! [`chunk_text`] makes fixed-size character windows with overlap, each extended
//! to the next newline so chunks break on line boundaries (paragraphs, list
//! items, speaker turns) rather than mid-sentence. Char-boundary-safe: never
//! splits a multi-byte UTF-8 sequence. ~`chunk_chars` ≈ `chunk_chars / 4`
//! tokens; the SP-LIVE E6 benchmark used ~256-token (≈1024-char) chunks with
//! ~200-char overlap.
//!
//! [`chunk_markdown`] splits on headings first and labels each chunk with the
//! headings that enclose it, so a chunk can be identified on its own.

use serde::{Deserialize, Serialize};

/// One retrievable chunk of a source document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunk {
    /// The chunk text.
    pub text: String,
    /// Byte offset of the chunk start within the source document (for
    /// provenance / re-anchoring back to the original).
    pub byte_offset: usize,
}

/// Largest byte index `<= idx` that is a char boundary of `s`.
fn floor_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Smallest byte index `>= idx` that is a char boundary of `s`, at most its length.
fn ceil_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// How far past the target window to scan for a newline so a chunk ends on a line
/// boundary (paragraph, list item, speaker turn) instead of mid-sentence — a small
/// fixed slack, large enough to reach the end of a typical prose/markdown line yet
/// small enough not to meaningfully skew the ~256-token chunk budget.
const NEWLINE_LOOKAHEAD_BYTES: usize = 400;

/// Split `text` into ~`chunk_chars`-char windows (each extended to the next
/// newline) with `overlap` characters of overlap between consecutive chunks.
///
/// `overlap` is clamped to `chunk_chars / 2`, so the step between chunks is at
/// least `chunk_chars / 2`. This guarantees forward progress and bounds total
/// output to ~2× the input (an unclamped `overlap == chunk_chars - 1` would make
/// the step ~1 char and blow output up to O(n · chunk_chars)). A single chunk is
/// at most `chunk_chars` + `NEWLINE_LOOKAHEAD_BYTES` (the newline-lookahead
/// window). Returns an empty vec for empty input.
pub fn chunk_text(text: &str, chunk_chars: usize, overlap: usize) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let n = text.len();
    if n == 0 || chunk_chars == 0 {
        return chunks;
    }
    let overlap = overlap.min(chunk_chars / 2);
    let mut start = 0usize;
    while start < n {
        let target = floor_boundary(text, (start + chunk_chars).min(n));
        // Extend to the next newline within a small lookahead so chunks end on
        // a line boundary; otherwise hard-cut at the char-boundary target.
        let mut end = target;
        if end < n {
            // Clamp the lookahead's upper bound to a char boundary too — `end` is
            // already aligned, but `(end + NEWLINE_LOOKAHEAD_BYTES).min(n)` can land
            // mid-codepoint and panic the slice on multi-byte (e.g. CJK) text.
            let hi = floor_boundary(text, (end + NEWLINE_LOOKAHEAD_BYTES).min(n));
            if let Some(nl) = text[end..hi].find('\n') {
                end = floor_boundary(text, end + nl + 1);
            }
        }
        if end <= start {
            // The window is narrower than the next character; take it whole.
            end = ceil_boundary(text, start + 1);
        }
        chunks.push(Chunk {
            text: text[start..end].to_string(),
            byte_offset: start,
        });
        if end >= n {
            break;
        }
        // Step forward by (window − overlap), char-boundary-aligned, always > 0.
        let step_back = floor_boundary(text, end.saturating_sub(overlap));
        start = step_back.max(ceil_boundary(text, start + 1));
    }
    chunks
}

/// Longest heading breadcrumb, in characters.
const BREADCRUMB_MAX_CHARS: usize = 200;
const BREADCRUMB_SEPARATOR: &str = " > ";

/// The text under one heading, up to the next heading of any level.
struct Section<'a> {
    /// 1 to 6, or 0 for the text before the first heading.
    level: usize,
    title: &'a str,
    /// Index of the enclosing heading's section.
    parent: Option<usize>,
    heading_start: usize,
    body_start: usize,
    end: usize,
}

/// A Markdown table, as byte offsets into the text that holds it.
struct Table {
    header_start: usize,
    /// First byte after the separator row.
    data_start: usize,
    end: usize,
}

/// The open code fence (marker byte and length), if any.
#[derive(Default)]
struct Fence(Option<(u8, usize)>);

impl Fence {
    /// Advance over `line`; true if it is part of a fenced block, delimiters
    /// included.
    fn consume(&mut self, line: &str) -> bool {
        let marker = strip_indent(line).and_then(|rest| {
            let mark = rest.bytes().next().filter(|b| matches!(b, b'`' | b'~'))?;
            let len = rest.bytes().take_while(|&b| b == mark).count();
            (len >= 3).then(|| (mark, len, rest[len..].trim()))
        });
        match (self.0, marker) {
            // A backtick in the info string makes it inline code, not a fence.
            (None, Some((mark, len, info))) if mark == b'~' || !info.contains('`') => {
                self.0 = Some((mark, len));
                true
            }
            (None, _) => false,
            (Some((open, open_len)), Some((mark, len, info)))
                if mark == open && len >= open_len && info.is_empty() =>
            {
                self.0 = None;
                true
            }
            (Some(_), _) => true,
        }
    }
}

/// `line` without its indent, or `None` if indented by more than 3 spaces.
fn strip_indent(line: &str) -> Option<&str> {
    let rest = line.trim_start_matches(' ');
    (line.len() - rest.len() <= 3).then_some(rest)
}

/// Level and title of an ATX heading line.
fn parse_heading(line: &str) -> Option<(usize, &str)> {
    let rest = strip_indent(line)?;
    let level = rest.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&level) {
        return None;
    }
    let title = rest[level..].strip_prefix(' ')?.trim();
    // Drop an optional closing run of `#`, which must follow a space.
    let open = title.trim_end_matches('#');
    let title = if open.is_empty() || open.ends_with([' ', '\t']) {
        open.trim_end()
    } else {
        title
    };
    Some((level, title))
}

/// The preamble (possibly empty) followed by one section per heading.
fn parse_sections(text: &str) -> Vec<Section<'_>> {
    let mut sections = vec![Section {
        level: 0,
        title: "",
        parent: None,
        heading_start: 0,
        body_start: 0,
        end: text.len(),
    }];
    let mut fence = Fence::default();
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        let start = offset;
        offset += line.len();
        if fence.consume(line) {
            continue;
        }
        let Some((level, title)) = parse_heading(line) else {
            continue;
        };
        let last = sections.len() - 1;
        sections[last].end = start;
        let mut parent = Some(last);
        while let Some(p) = parent.filter(|&p| sections[p].level >= level) {
            parent = sections[p].parent;
        }
        sections.push(Section {
            level,
            title,
            parent: parent.filter(|&p| sections[p].level > 0),
            heading_start: start,
            body_start: offset,
            end: text.len(),
        });
    }
    sections
}

/// The headings from the outermost down to `innermost` that fit in
/// [`BREADCRUMB_MAX_CHARS`], as `(section index, title)`. Outer headings are
/// dropped first; an innermost title that is too long by itself is cut.
fn breadcrumb_parts<'a>(
    sections: &[Section<'a>],
    innermost: Option<usize>,
) -> Vec<(usize, &'a str)> {
    let mut parts = Vec::new();
    let mut used = 0;
    let mut next = innermost;
    while let Some(i) = next {
        next = sections[i].parent;
        let title = sections[i].title;
        if title.is_empty() {
            continue;
        }
        let separator = if parts.is_empty() {
            0
        } else {
            BREADCRUMB_SEPARATOR.len()
        };
        let len = separator + title.chars().count();
        if used + len > BREADCRUMB_MAX_CHARS {
            if parts.is_empty() {
                let cut = title
                    .char_indices()
                    .nth(BREADCRUMB_MAX_CHARS)
                    .map_or(title.len(), |(at, _)| at);
                parts.push((i, &title[..cut]));
            }
            break;
        }
        used += len;
        parts.push((i, title));
    }
    parts.reverse();
    parts
}

fn breadcrumb(sections: &[Section<'_>], innermost: Option<usize>) -> String {
    let titles: Vec<&str> = breadcrumb_parts(sections, innermost)
        .into_iter()
        .map(|(_, title)| title)
        .collect();
    titles.join(BREADCRUMB_SEPARATOR)
}

/// Whether the breadcrumb of some chunk below section `i` names it.
fn named_by_descendants(text: &str, sections: &[Section<'_>], i: usize) -> bool {
    (i + 1..sections.len())
        .take_while(|&j| sections[j].level > sections[i].level)
        .filter(|&j| {
            !has_subsections(sections, j)
                || !text[sections[j].body_start..sections[j].end]
                    .trim()
                    .is_empty()
        })
        // Ancestors have lower indices than their descendants.
        .any(|j| {
            breadcrumb_parts(sections, Some(j))
                .first()
                .is_some_and(|&(outermost, _)| outermost <= i)
        })
}

fn with_breadcrumb(crumb: &str, header: &str, body: &str) -> String {
    if crumb.is_empty() {
        [header, body].concat()
    } else {
        [crumb, "\n", header, body].concat()
    }
}

fn has_subsections(sections: &[Section<'_>], i: usize) -> bool {
    sections.get(i + 1).is_some_and(|next| next.parent == Some(i))
}

/// End of a section's text, ignoring trailing whitespace.
fn content_end(text: &str, section: &Section<'_>) -> usize {
    section.heading_start + text[section.heading_start..section.end].trim_end().len()
}

/// Index one past the run of small sibling sections starting at `first` that fit
/// in one chunk. `first + 1` if there is nothing to pack.
fn pack_end(text: &str, sections: &[Section<'_>], first: usize, chunk_chars: usize) -> usize {
    let small = |i: usize| {
        let s = &sections[i];
        s.level > 0
            && !has_subsections(sections, i)
            && content_end(text, s) - s.heading_start < chunk_chars / 4
    };
    let mut end = first + 1;
    if small(first) {
        let head = &sections[first];
        while end < sections.len()
            && sections[end].parent == head.parent
            && small(end)
            && content_end(text, &sections[end]) - head.heading_start <= chunk_chars
        {
            end += 1;
        }
    }
    end
}

/// The tables in `text` that are outside fenced code.
fn find_tables(text: &str) -> Vec<Table> {
    let mut tables = Vec::new();
    let mut open: Option<Table> = None;
    let mut previous_row = None;
    let mut fence = Fence::default();
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        let start = offset;
        offset += line.len();
        let content = line.trim();
        if fence.consume(line) || !content.contains('|') {
            tables.extend(open.take());
            previous_row = None;
            continue;
        }
        if let Some(table) = open.as_mut() {
            table.end = offset;
        } else if content.contains('-') && content.chars().all(|c| "|-: \t".contains(c)) {
            open = previous_row.map(|header_start| Table {
                header_start,
                data_start: offset,
                end: offset,
            });
        }
        previous_row = Some(start);
    }
    tables.extend(open);
    tables
}

/// Add the chunks for one section that is not packed with its siblings.
fn push_section(
    chunks: &mut Vec<Chunk>,
    text: &str,
    sections: &[Section<'_>],
    i: usize,
    chunk_chars: usize,
    overlap: usize,
) {
    let section = &sections[i];
    // A title too long for the breadcrumb stays with the section's own text.
    let mut start = if section.title.chars().count() > BREADCRUMB_MAX_CHARS {
        section.heading_start
    } else {
        section.body_start
    };
    for line in text[start..section.end].split_inclusive('\n') {
        if !line.trim().is_empty() {
            break;
        }
        start += line.len();
    }
    let rest = &text[start..section.end];
    let content = rest.trim_end().len();
    let crumb = breadcrumb(sections, Some(i));
    if content == 0 {
        // A bare heading can state a fact, so it needs a chunk unless the
        // breadcrumb of a subsection already names it.
        let named = has_subsections(sections, i) && named_by_descendants(text, sections, i);
        if !crumb.is_empty() && !named {
            chunks.push(Chunk {
                text: with_breadcrumb(&crumb, "", ""),
                byte_offset: start,
            });
        }
        return;
    }
    // Keep the last line's newline so that windows can end on it.
    let body = &rest[..rest[content..]
        .find('\n')
        .map_or(content, |nl| content + nl + 1)];
    let tables = find_tables(body);
    for piece in chunk_text(body, chunk_chars, overlap) {
        let mut from = piece.byte_offset;
        let to = from + piece.text.trim_end().len();
        if to <= from {
            continue;
        }
        let mut header = "";
        if let Some(table) = tables
            .iter()
            .find(|t| t.header_start < from && from < t.end)
        {
            let repeated = &body[table.header_start..table.data_start];
            // A long header would crowd out the rows.
            if repeated.len() <= chunk_chars / 2 {
                if from >= table.data_start {
                    // Start on a whole row, unless the row is very long.
                    let near = ceil_boundary(body, from.saturating_sub(NEWLINE_LOOKAHEAD_BYTES));
                    if let Some(nl) = body[near..from].rfind('\n') {
                        from = near + nl + 1;
                    }
                    header = repeated;
                } else if table.data_start < to {
                    // The overlap began inside the header, which is repeated whole.
                    from = table.data_start;
                    header = repeated;
                }
            }
        }
        chunks.push(Chunk {
            text: with_breadcrumb(&crumb, header, &body[from..to]),
            byte_offset: start + from,
        });
    }
}

/// Split Markdown on ATX headings, starting each chunk with a breadcrumb of the
/// enclosing headings (`Title > Section > Subsection`) on its own line.
///
/// A section longer than `chunk_chars` is windowed as by [`chunk_text`], and a
/// table split that way repeats its header rows if they are no longer than half
/// of `chunk_chars`. Adjacent sibling sections under a quarter of `chunk_chars`
/// share a chunk, which keeps their heading lines. A heading that the capped
/// breadcrumb cannot carry is kept in a chunk of its own section.
/// `byte_offset` is where the text after the breadcrumb (and any repeated table
/// header) starts in `text`. Without headings the result is that of
/// [`chunk_text`].
pub fn chunk_markdown(text: &str, chunk_chars: usize, overlap: usize) -> Vec<Chunk> {
    if chunk_chars == 0 {
        return Vec::new();
    }
    let sections = parse_sections(text);
    if sections.len() == 1 {
        return chunk_text(text, chunk_chars, overlap);
    }
    let mut chunks = Vec::new();
    let mut i = 0;
    while i < sections.len() {
        let end = pack_end(text, &sections, i, chunk_chars);
        if end > i + 1 {
            let start = sections[i].heading_start;
            let body = &text[start..content_end(text, &sections[end - 1])];
            let crumb = breadcrumb(&sections, sections[i].parent);
            chunks.push(Chunk {
                text: with_breadcrumb(&crumb, "", body),
                byte_offset: start,
            });
        } else {
            push_section(&mut chunks, text, &sections, i, chunk_chars, overlap);
        }
        i = end;
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_input_yields_no_chunks() {
        assert!(chunk_text("", 100, 10).is_empty());
        assert!(chunk_text("abc", 0, 0).is_empty());
    }

    #[test]
    fn covers_all_text_in_order() {
        let text = "line one\nline two\nline three\nline four\n";
        let chunks = chunk_text(text, 12, 4);
        assert!(!chunks.is_empty());
        // Offsets are non-decreasing and within bounds.
        for w in chunks.windows(2) {
            assert!(w[0].byte_offset < w[1].byte_offset, "offsets strictly increase");
        }
        // Every byte of the source appears in at least one chunk (coverage).
        let mut covered = vec![false; text.len()];
        for c in &chunks {
            for slot in covered.iter_mut().skip(c.byte_offset).take(c.text.len()) {
                *slot = true;
            }
        }
        assert!(covered.iter().all(|&b| b), "all source bytes covered");
    }

    #[test]
    fn chunks_are_valid_utf8_on_multibyte() {
        // Greek letters are 2 bytes each; chunking must not split them.
        let text = "α β γ δ ε\nζ η θ ι κ\nλ μ ν ξ ο\n".repeat(4);
        for c in chunk_text(&text, 10, 3) {
            assert!(std::str::from_utf8(c.text.as_bytes()).is_ok());
        }
    }

    #[test]
    fn overlap_is_clamped_below_window() {
        // overlap >= chunk_chars must still make progress (no infinite loop).
        let text = "aaaa\nbbbb\ncccc\ndddd\n";
        let chunks = chunk_text(text, 5, 999);
        assert!(chunks.len() >= 2);
        assert_eq!(chunks[0].byte_offset, 0);
    }

    #[test]
    fn cjk_without_newline_in_lookahead_does_not_panic() {
        // 3-byte CJK chars, no '\n' anywhere: the newline-lookahead slice's upper
        // bound `(end + 400).min(n)` lands mid-codepoint and panics unless clamped
        // to a char boundary. Regression for the chunk.rs char-boundary bug.
        let text = "中".repeat(5000); // 15_000 bytes, no newlines
        let chunks = chunk_text(&text, 6, 2);
        assert!(!chunks.is_empty());
        for c in &chunks {
            assert!(std::str::from_utf8(c.text.as_bytes()).is_ok());
        }
    }

    #[test]
    fn output_bounded_on_no_newline_adversarial_overlap() {
        // overlap ~= chunk_chars would (unclamped) make the step ~1 char and blow
        // output up to O(n · chunk_chars). Clamped to chunk_chars/2, total output
        // stays near ~2x the input.
        let n = 100_000;
        let text = "a".repeat(n); // no newlines, no extension
        let chunks = chunk_text(&text, 4000, 3999);
        let total: usize = chunks.iter().map(|c| c.text.len()).sum();
        assert!(total <= 3 * n, "output {total} bytes must stay near ~2x input ({n})");
    }

    fn texts(chunks: &[Chunk]) -> Vec<&str> {
        chunks.iter().map(|c| c.text.as_str()).collect()
    }

    #[test]
    fn markdown_without_headings_matches_chunk_text() {
        let text = "plain line\n#hashtag\n    # indented code\n####### seven\n".repeat(5);
        assert_eq!(chunk_markdown(&text, 40, 10), chunk_text(&text, 40, 10));
        assert!(chunk_markdown("", 100, 10).is_empty());
        assert!(chunk_markdown("# A\nbody", 0, 0).is_empty());
    }

    #[test]
    fn breadcrumb_follows_heading_nesting() {
        let text = "intro\n# Doc\n## One\n   ### Deep ###\ndeep body\n## Two\ntwo body\n";
        let chunks = chunk_markdown(text, 24, 0);
        assert_eq!(
            texts(&chunks),
            ["intro", "Doc > One > Deep\ndeep body", "Doc > Two\ntwo body"]
        );
        for (chunk, body) in chunks.iter().zip(["intro", "deep body", "two body"]) {
            assert_eq!(chunk.byte_offset, text.find(body).unwrap());
        }
    }

    #[test]
    fn headings_inside_fences_are_body_text() {
        let text = "# Real\n```sh\n# comment\n~~~\n## still code\n```\n~~~~\n# tilde\n~~~\n## also\n";
        let chunks = chunk_markdown(text, 1000, 0);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, format!("Real\n{}", &text[7..].trim_end()));
    }

    #[test]
    fn breadcrumb_is_capped_keeping_inner_headings() {
        let outer = "é".repeat(150);
        let inner = "ü".repeat(100);
        let text = format!("# {outer}\n## {inner}\nbody\n");
        // The dropped outer heading has no body, so it gets its own chunk.
        assert_eq!(
            texts(&chunk_markdown(&text, 1000, 0)),
            [format!("{outer}\n"), format!("{inner}\nbody")]
        );
    }

    #[test]
    fn cut_title_stays_whole_in_the_section_text() {
        let long = "中".repeat(300);
        let crumb = "中".repeat(200);
        let text = format!("# {long}\nbody\n");
        assert_eq!(
            texts(&chunk_markdown(&text, 2000, 0)),
            [format!("{crumb}\n# {long}\nbody")]
        );
        let text = format!("# {long}\n## Sub\nbody\n");
        assert_eq!(
            texts(&chunk_markdown(&text, 2000, 0)),
            [format!("{crumb}\n# {long}"), "Sub\nbody".to_string()]
        );
    }

    #[test]
    fn large_section_is_windowed_with_a_breadcrumb_on_every_piece() {
        let body = "alpha beta gamma\n".repeat(30);
        let text = format!("# Doc\n## Part\n{body}");
        let start = text.find("alpha").unwrap();
        let expected: Vec<Chunk> = chunk_text(&body, 100, 20)
            .into_iter()
            .map(|c| Chunk {
                text: format!("Doc > Part\n{}", c.text.trim_end()),
                byte_offset: start + c.byte_offset,
            })
            .collect();
        assert!(expected.len() > 1);
        assert_eq!(chunk_markdown(&text, 100, 20), expected);
    }

    #[test]
    fn split_table_repeats_header_and_starts_on_whole_rows() {
        let header = "| Name | Value |\n| :--- | ----: |\n";
        let rows: String = (0..40).map(|i| format!("| row{i:02} | {i:05} |\n")).collect();
        let text = format!("# T\n{header}{rows}");
        let chunks = chunk_markdown(&text, 200, 40);
        assert!(chunks.len() > 2);
        for chunk in &chunks {
            let own = chunk.text.strip_prefix(&format!("T\n{header}")).unwrap();
            assert!(own.starts_with("| "), "partial row: {own:?}");
        }
        for chunk in &chunks[1..] {
            assert!(text[chunk.byte_offset..].starts_with("| row"));
        }
        for row in rows.lines() {
            assert!(chunks.iter().any(|c| c.text.contains(row)), "{row}");
        }
    }

    #[test]
    fn long_table_header_is_not_repeated() {
        let name = "A".repeat(150);
        let rows: String = (0..30).map(|i| format!("| row{i:02} | {i:05} |\n")).collect();
        let text = format!("# T\n| {name} | B |\n|---|---|\n{rows}");
        let chunks = chunk_markdown(&text, 200, 40);
        assert!(chunks.len() > 2);
        assert!(chunks[0].text.contains(&name));
        assert!(chunks[1..].iter().all(|c| !c.text.contains(&name)));
        for row in rows.lines() {
            assert!(chunks.iter().any(|c| c.text.contains(row)), "{row}");
        }
    }

    #[test]
    fn small_sibling_sections_are_packed_under_their_parent() {
        let text = "# FAQ\n## A\none\n## B\ntwo\n## C\nthree\n# Other\nfour\n";
        let chunks = chunk_markdown(text, 100, 10);
        assert_eq!(
            texts(&chunks),
            ["FAQ\n## A\none\n## B\ntwo\n## C\nthree", "Other\nfour"]
        );
        assert_eq!(chunks[0].byte_offset, text.find("## A").unwrap());
    }

    #[test]
    fn packing_stops_at_the_chunk_size_and_at_large_sections() {
        let small: String = (0..8).map(|i| format!("## S{i}\nbody text {i}\n")).collect();
        let large = "x".repeat(40);
        let text = format!("# D\n{small}## Big\n{large}\n## Last\nz\n");
        let chunks = chunk_markdown(&text, 80, 0);
        assert!(chunks.len() < 8);
        for chunk in &chunks {
            assert!(chunk.text.split_once('\n').unwrap().1.len() <= 80);
        }
        assert!(texts(&chunks).contains(&format!("D > Big\n{large}").as_str()));
        assert!(texts(&chunks).contains(&"D > Last\nz"));
    }

    #[test]
    fn bare_heading_yields_a_chunk_unless_it_has_subsections() {
        let text = "# Plan\n## Ship date moved to May\n\n## Owner\nSam Okafor, who also covers support.\n";
        let chunks = chunk_markdown(text, 100, 0);
        assert_eq!(
            texts(&chunks),
            [
                "Plan > Ship date moved to May\n",
                "Plan > Owner\nSam Okafor, who also covers support."
            ]
        );
    }

    #[test]
    fn markdown_keeps_all_body_text_on_awkward_input() {
        // Every line is shorter than the newline lookahead and ends in a newline,
        // so no window size may split a word.
        let text = "préface ☕\r\n# Ünï\r\n\r\n中文内容没有换行中文内容没有换行\r\n## | a |\r\n| α | β |\r\n|---|---|\r\n| γ | δ |\r\n| ε | ζ |\r\n```\r\n# unclosed ✓\r\nlast line\r\n";
        for chunk_chars in 1..80 {
            let chunks = chunk_markdown(text, chunk_chars, chunk_chars / 3);
            for word in text
                .split_whitespace()
                .filter(|word| word.chars().any(|c| c != '#'))
            {
                assert!(
                    chunks.iter().any(|c| c.text.contains(word)),
                    "{word:?} missing at {chunk_chars}"
                );
            }
            assert!(chunks.iter().all(|c| text.is_char_boundary(c.byte_offset)));
        }
        for text in ["#", "# ", "## \n", "```", "# A", "\r\n# A\r\n", "# A\n中文中文"] {
            chunk_markdown(text, 2, 1);
        }
    }
}
