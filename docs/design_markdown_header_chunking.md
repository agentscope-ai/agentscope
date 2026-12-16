# Markdown header chunking

## Scope

Expose `MarkdownHeaderChunker` as the third built-in knowledge base strategy,
`markdown_header`. Keep `approx_token` first. Existing knowledge bases retain
their configuration. Changing a stored strategy and reindexing old documents
are separate work.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `chunk_size` | 512 | Approximate tokens per chunk including the heading path, four UTF-8 bytes per token |
| `overlap` | 50 | Maximum overlap within a chapter, at most half the chunk size |
| `max_header_level` | 3 | Deepest heading that starts a chapter, from 1 to 6 |
| `include_headers` | true | Repeat the heading path in the text sent to the embedding model |

## Usage

Choose **Markdown Header** when creating a knowledge base, or pass
`{"type": "markdown_header", "parameters": {}}` as `chunker_config`.
The same strategy is available directly in the SDK.

```python
from agentscope.rag import MarkdownHeaderChunker, TextParser

sections = await TextParser().parse(
    b"# Guide\n## Linux\nRun setup",
    "guide.md",
)
chunks = await MarkdownHeaderChunker().chunk(sections)
assert chunks[0].metadata == {
    "markdown_header_1": "Guide",
    "markdown_header_2": "Linux",
}
assert chunks[0].content.text == "# Guide\n## Linux\n\nRun setup"
```

## Behavior

Process each input Section independently. Recognize Markdown by its `.md`
or `.markdown` suffix or by `text/markdown` in `metadata["media_type"]`.
The worker supplies the normalized Markdown media type before chunking if
the parser has not set it. Remove a leading BOM and use markdown-it-py
block locations to slice the source at top-level ATX and Setext headings.
Ignore headings in code, quotes and lists. A leading `---` opens front
matter only when the text up to the next `---` or `...` parses as a YAML
mapping. Preserve it and any introductory text as a preamble. Keep deeper
headings in the body. A heading with no body updates the path without
creating a standalone chunk. If the entire Section contains only headings
and whitespace, recursively split the original outline so it stays
searchable even with `include_headers=False`. Blank input yields no chunks.

Before building a line list or parsing Markdown, check the Section size.
Above 4 MiB of UTF-8 text or 10,000 lines, log a warning and recursively
split the text without extracting headings. Count LF, CRLF and CR as one
line break each.

On a new heading, discard headings at the same or deeper level. Copy the
source metadata and add the current path as `markdown_header_1` through
`markdown_header_6` using the original levels. Parser fields take precedence.
Clip generated titles at UTF-8 character boundaries to 512 bytes each and
2048 bytes in total. Share the space across all levels, redistributing the
unused space from short titles to longer ones.

Only the text is embedded, so prepend the path to each body fragment by
default. Cap the prefix at 2048 UTF-8 bytes, including heading markers,
spaces and newlines, regardless of `chunk_size`. Deduct its cost before
recursive splitting. For long bodies, reserve a quarter of the budget (rounded
down, at least one token) to avoid repeating a large heading every few
bytes. Drop the outermost headings first. If the deepest title alone is
too long, keep as much as fits on a UTF-8 boundary. If no character fits,
try the parent heading before falling back to body text alone. Cap overlap
against the remaining body budget.

Each Section has two independent budgets equal to its UTF-8 byte length.
One covers all heading prefixes and the other covers all generated heading
values. Count every copy, including recursive fragments. If a total exceeds
its budget, divide that budget evenly among chunks with a heading path.
Keep the deepest headings first. This can omit ancestors on short chapters.
The limits exclude body overlap, input metadata and serialization overhead.

Use recursive token splitting for preambles, text without matching headings
and other file types. Pass DataBlocks through unchanged. Number all resulting
chunks together. Register the same built-ins for app creation, validation
and worker reconstruction. The web form uses the existing JSON Schema API.

## Verification checklist

- [x] Agree on the strategy, defaults and scope.
- [x] Implement the SDK chunker and verify boundaries, budgets and metadata.
- [x] Verify configuration discovery, validation, persistence and indexing.
- [x] Verify the localized creation form and summary, build and lint.
- [x] Check retrieval context and run related regression tests.

The retrieval test uses an in-memory Qdrant collection and deterministic
word features. It verifies that queries can distinguish identical instructions
under different headings. It does not measure recall with a production
embedding model.

## Review fixes

- [x] Validate leading YAML as a mapping before excluding it from parsing.
- [x] Limit heading metadata to 512 UTF-8 bytes per title and 2048 per path.
- [x] Cap the embedded prefix at 2048 bytes even for large chunk sizes.
- [x] Check repeated parent titles and multibyte leaf titles at the cap.
- [x] Preserve a useful heading prefix when the deepest title is too long.
- [x] Isolate generated keys under `markdown_header_1` to `markdown_header_6`.
- [x] Recognize Markdown from the media type as well as the source suffix.
- [x] Strip the leading BOM consistently for Markdown strings and bytes.
- [x] Verify regression cases, indexing, retrieval and the RAG suite.

In the prefix regression case, a 64 KiB parent followed by 256 copies of
`## B\nx\n` produced 16,779,776 bytes of chunk text at `chunk_size=32768`.
With the cap, both 512 and 32768 produce 1,792 bytes across 256 chunks.

## Resource limits and heading-only sections

- [x] Guard Markdown parsing before allocating line lists or parser tokens.
- [x] Check 4 MiB and 10,000-line boundaries with LF, CRLF and CR.
- [x] Budget prefix bytes and generated heading values independently per
      Section, including every recursive fragment.
- [x] Keep headings searchable when a Section has no body text.
- [x] Verify upload, memory use, amplification and RAG regressions.

For 50,000 copies of `# X\n` followed by `Body`, local peak allocations
measured by `tracemalloc` during chunking fell from 62.09 MiB to 0.40 MiB.
Recursive splitting produced 109 chunks and preserved the heading lines.
These figures exclude the rest of the worker process.

With a 2,037-byte parent and 1,024 copies of `## B\nx\n`, the 9,208-byte
input produced 7,168 bytes of chunk text, down from 2,096,128 bytes.
Generated heading values totaled 1,024 bytes. Every chunk kept its
`B` heading and `x` body.

Shared splitter extraction and special handling for oversized code blocks
and tables remain outside this change.
