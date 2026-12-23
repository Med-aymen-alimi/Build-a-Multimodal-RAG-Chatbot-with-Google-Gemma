# 4. Knowledge ingestion

All ingestion goes through `IngestionService`, the only code that writes to the
file store, SQLite and ChromaDB together.

## Documents and custom text

```mermaid
flowchart TD
    up[Upload PDF / TXT / DOCX<br/>or typed text] --> v{extension, size,<br/>file signature OK?}
    v -- no --> e1[415 / 413 / 400]
    v -- yes --> h{SHA-256 already<br/>indexed?}
    h -- "yes, replace=false" --> e2[409 with existing ID]
    h -- "no, or replace" --> s[save original as data/documents/ID.ext<br/>row status = pending]
    s --> x[extract text<br/>PDF keeps page numbers]
    x --> c[chunk]
    c --> em["embed 'title: … | text: …'"]
    em --> w[write vectors to Chroma,<br/>chunks to SQLite]
    w --> ok[status = indexed]
    x -- error --> f[status = failed + reason<br/>no vectors left behind]
    em -- error --> f
```

### Extraction

| Type | Library | Notes |
|---|---|---|
| PDF | `pypdf` | One block per page; blank pages skipped. Scanned PDFs have no text layer and are rejected with an explanation. |
| TXT | built in | UTF-8 (with or without BOM), then Windows-1252 |
| DOCX | `python-docx` | Paragraphs and tables in reading order. No page numbers: DOCX has no fixed pages. |

### Chunking

`KA_CHUNK_SIZE` (default 1000 characters) and `KA_CHUNK_OVERLAP` (150). The
splitter prefers paragraph, then line, then sentence, then word boundaries. A
chunk never spans two PDF pages. Overlap repeats the end of one chunk at the
start of the next when it fits.

Each chunk stores: chunk ID, document ID, chunk index, page number, text and
creation time. The document row stores filename, type, size, hash, page count,
and the chunk size and overlap used.

Custom text is stored as a `.txt` original with `kind='context'` and follows the
same path.

## Images

```mermaid
flowchart TD
    up[Upload PNG / JPEG / WEBP] --> v{readable, supported format,<br/>pixel count within limit?}
    v -- no --> e[415 / 413]
    v -- yes --> h{duplicate hash?}
    h -- "yes, replace=false" --> e2[409]
    h -- "no, or replace" --> s[save the ORIGINAL bytes<br/>data/images/ID.ext]
    s --> p[preprocess a copy:<br/>EXIF rotation, RGB,<br/>transparency on white]
    p --> em[EmbeddingGemma 2<br/>image input, no prompt]
    em --> w[vector in the image collection]
    w --> ok[status = indexed]
```

Stored metadata: image ID, filename, path, type, size, hash, width, height and
timestamps. **No caption and no OCR text** are generated: the vector is only used
to find the image.

## Duplicates, re-indexing, removal

* **Duplicate**: same bytes, whatever the name. Rejected with `409` unless
  `replace=true`. An item whose earlier attempt failed is simply retried.
* **Re-index** (`POST /api/knowledge-base/reindex`): re-reads the stored
  original with the current settings. New vectors are computed first; if that
  fails, the previous index stays searchable.
* **Delete**: vectors, then rows (chunks cascade), then the file.

## Failure behaviour

An upload never reports success unless its vectors are stored. If the embedding
model cannot load, the API answers `503`, the item is listed as `failed` with
the reason, and nothing is searchable.

A crash between the vector write and the database write could leave an item
`pending`. The retriever ignores vectors that have no metadata row, and
re-indexing repairs the item.
