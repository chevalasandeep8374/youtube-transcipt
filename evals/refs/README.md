# Reference transcripts

`evals/wer.py` scores every engine against the `.txt` files in this folder. A reference is only
useful if a person has listened to the audio and corrected every word, so a file counts as checked
only when it says `# checked: yes`. Until then the report warns that the numbers measure agreement
with a draft, not accuracy.

Use only videos you own or have permission to use.

## File format

```text
# title: My talk                          (optional, for people)
# url: https://www.youtube.com/watch?v=…  (or: # audio: clip.mp3, relative to this file)
# language: en                            (ISO code of the spoken language)
# checked: yes                            (only after a full listen)

[00:00:00] The words exactly as spoken.
[00:00:05] One line per caption is fine; lines are joined before scoring.
```

- Lines starting with `#` are headers or comments, never reference text.
- Anything in `[brackets]` or `(parentheses)` is ignored when scoring: timestamps, `[Music]`,
  `(laughs)`.
- Case, punctuation and symbols are ignored. Write numbers the way they are said ("twenty five",
  not "25"), because engines differ here and the reference decides.
- Write words in the script the speaker's language uses. For Telugu or Hindi speech that mixes in
  English words, write them the way native captions do (usually in the native script, as YouTube
  does), and keep it consistent.

## Making one

```bash
python evals/wer.py draft "https://www.youtube.com/watch?v=…" --name my-talk
```

This starts `my-talk.txt` from the video's captions (the creator's if there are any, otherwise
YouTube's automatic ones) with `# checked: no`. Play the video, fix every line, then change the
header to `# checked: yes`. `draft` never overwrites an existing file unless you pass `--force`.

## The references here

| File | Language | Length | Checked |
|---|---|---|---|
| `telugu-short.txt` | Telugu (with English words) | 1:17 | no: drafted from YouTube's automatic captions |
