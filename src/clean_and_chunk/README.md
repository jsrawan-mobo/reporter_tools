# clean_and_chunk

Turns the transcripts zip into clean, punctuated sentences and retrieval-ready chunks with metadata.
No re-transcription: it only works on the text in the SRT files.

```sh
# from the project root
uv run python clean_and_chunk/run.py                    # newest .zip in clean_and_chunk/data/
uv run python clean_and_chunk/run.py --punct ollama --ollama-model qwen3:14b   # better punctuation (needs `ollama serve`)
uv run python clean_and_chunk/run.py --llm-enrich       # + summary / hypothetical questions per chunk (Ollama)
uv run python clean_and_chunk/run.py --zip ~/Downloads/new.zip --out /tmp/out
```

**Updating:** put the new zip in `data/` and run again. The newest zip is used, and `output/` is rewritten.
Ollama answers are cached in `.cache/`, so a re-run only sends new or changed text.

## Files

| file | what |
|---|---|
| `config.py` | every setting, threshold, word list, theme and entity list |
| `manifest_overrides.csv` | hand fixes to metadata (date, speaker, include, merge_group…), matched by path glob or video_id |
| `run.py` | runs the steps below and writes the outputs |
| `srt_io.py` | finds the zip, reads transcripts in it, parses SRT |
| `metadata.py` | collection / role / speaker / date / content_type from folder and file names; overrides |
| `dedupe.py` | exact copies + files contained in a bigger file |
| `clean_text.py` | cue-level cleaning steps (each returns how many cues it changed) |
| `punctuate.py` | words with times → punctuated sentences (rules / ollama / model backends) |
| `chunking.py` | sentences → chunks on sentence boundaries with overlap |
| `enrich.py` | chunk metadata: questions, entities, themes, quality, embed_text, optional LLM fields |

## Steps

1. **Read** every `*_optimized.srt` in the zip (`__MACOSX`, `._*` skipped).
2. **Metadata** from names. Typos are fixed (`Surivor`→Survivor, `Resliance`→Resilience…), and dates are read from
   `20241205_`, `2024_11_24_`, `Nov-2026` and `2026_Oct`. Then `manifest_overrides.csv` is applied.
3. **Exclude** content types in `EXCLUDE_CONTENT_TYPES` (music videos). `--keep-music` keeps them.
4. **Duplicates**: same bytes, ≥80% of 6-word phrases inside a bigger file, or same length with ≥30% shared.
   The copy kept is the bigger one, then the one without `temp` / ` 2` / `(1)` in its path, then the dated one.
5. **Clean cues**
   - text: NFC, tags, `♪`, `i 'm`→`I'm`, `do n't`→`don't`, `gon na`→`gonna`, lone `i`→`I`, uh/um removed,
     repeated phrases collapsed (`no no no no`→`no`, `X X`→`X` for phrases of 2+ words)
   - Whisper credit lines (`© transcript…`, `thanks for watching`) dropped
   - timing: cues sharing a whole-second start are spread evenly; zero-length cues get up to 1 s; no overlaps
   - hallucination loops: a cue equal to one of the last 3 within 30 s is dropped; any 3+ word line repeated
     more than 5 times in a video is kept once
   - set-up talk (recording / camera / share screen) dropped if short and within 90 s of the start or end
   - Cyrillic flagged per cue (`lang` = en / mixed / ru)
6. **Tiny clips**: a folder of ≥3 files with median length under 40 s (UkraineVisit_Jan20) becomes one document,
   after dropping clips with <10 words or >300 words per minute.
7. **Punctuate → sentences**: word times are interpolated inside cues so every backend keeps timings.
   - `rules` (default): sentence break at a cue boundary unless the cue ends in a dangling word (`the`, `and`, `my`),
     the next cue starts with a continuation word (`that`, `for`, `with`), or the sentence so far has fewer than 4 words.
     A sentence gets `?` when it starts like a question, otherwise `.`. Mid-sentence capitals are lowered, except
     names: words capitalised mid-cue ≥70% of the time, places, nationalities, speakers.
   - `ollama` / `model`: if the backend changes any word, that window falls back to `rules` (counted in documents.csv).
8. **Chunk**: about 120 words (max 180), always ending on a sentence. The last sentence is repeated in the next chunk
   if it has ≤40 words. A silence over 30 s starts a new chunk. A tail under 40 words joins the previous chunk.
   Chunks that are only filler ("Thank you.") are dropped.
9. **Metadata** (below) and `embed_text`.

## Outputs (`output/`)

| file | one row per |
|---|---|
| `chunks.parquet` / `chunks.jsonl` | chunk: embed `embed_text`, show `text` |
| `sentences.parquet` | sentence, with times, `is_question`, `is_filler`, `lang`, flags |
| `documents.csv` | document (video or merged clip folder): metadata, word counts, what each cleaning step changed |
| `files.csv` | file in the zip: `status` (kept / duplicate / excluded / dropped_clip / empty…), `reason`, `dup_of` |
| `clean_text/<video_id>.txt` | readable cleaned transcript, `[mm:ss] sentence` per line: check results here |
| `run_info.json` | zip name + sha256, backend, counts, full config |

### Chunk fields

| group | fields |
|---|---|
| ids / links | `chunk_id`, `video_id`, `chunk_index`, `n_chunks`, `prev_chunk_id`, `next_chunk_id` |
| video | `title`, `collection`, `role`, `speaker`, `date`, `year_month`, `content_type` |
| position | `start`, `end`, `duration`, `start_hms`, `rel_pos`, `source_file`, `source_start`, `source_files` |
| text | `text` (for display), `embed_text` (`[role · speaker · collection · type · month]` + optional summary + text without filler) |
| quality | `words`, `overlap_words`, `wpm`, `lang`, `has_non_english`, `loops_removed`, `music`, `timing_fixed`, `filler_share`, `punct_backend`, `quality` (0–1) |
| content | `contains_question`, `questions`, `prev_question` (last question in the 3 min before), `qa_role` (question / answer / narration / discussion), `people`, `places`, `orgs`, `themes`, `theme_scores` |
| `--llm-enrich` | `summary`, `hypothetical_questions`, `llm_themes`, `llm_ok` |

`places` and `orgs` come from the lists in `config.py`, with spellings normalised (Kishinev → Chisinau).
`people` are capitalised words that are usually capitalised in the corpus. Names that only ever appear at the start
of a cue can be missed, and odd words can slip in: add them to `NOT_PEOPLE`. `themes` = topics from `THEMES`
with ≥2 keyword hits.

## Known limits (text only, no audio)

- Rule punctuation is approximate: sentences follow the original cue breaks. `--punct ollama` with a 14B+ model
  is much better. `gemma2:2b` often changes words, and those windows fall back to rules.
- No speaker labels: `qa_role` / `prev_question` are guesses based on position.
- Russian/Ukrainian passages are flagged (`lang`), not translated.
- Timestamps are only as accurate as the source (whole seconds).
