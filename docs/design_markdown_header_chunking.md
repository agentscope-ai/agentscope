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
creating a standalone chunk.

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

For a 64 KiB parent title and 256 short subsections, the total size of
serialized chunks fell from 16,843,922 to 202,386 bytes. This measures
chunk JSON before inserting vectors.

In the prefix regression case, a 64 KiB parent followed by 256 copies of
`## B\nx\n` produced 16,779,776 bytes of chunk text at `chunk_size=32768`.
With the cap, both 512 and 32768 produce 1,792 bytes across 256 chunks.

Heading-only fallback, shared splitter extraction and special handling for
oversized code blocks and tables remain outside this change.
