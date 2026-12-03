# Local CPU Speaker Verification, Transcription, and Commitment Attribution with a 1B Model

**Author:** Bashir Ahlim — Rosqin Systemic Intelligence (Rosqin Tech Ltd)  
**Report URL:** https://si.rosqin.com/local-cpu-speaker-verification

## Release Contents
This folder contains the scripts, label/ground-truth files, and result artifacts used in the Stage 1 study, with local machine paths and usernames scrubbed and no raw audio included.

### Disclosures & Scope
- **Single runs & single enrolled speaker:** Each configuration was run once with one enrolled speaker (`enroll.wav`).
- **Synthetic user speech overlap:** Synthetic user excerpts are cut from the enrollment recording, so synthetic speaker verification numbers are an upper bound.
- **Missing generator code for two variants:** Generator code for the `SNR 0 dB` and `gain 1.0` variants is not in the repository; those runs are documented from their result folders.
- **Attribution parser behavior:** Parser `ok` / `parse_error` statuses reflect the regex extraction over `llama-cli` output (including echoed prompt text); see Section 4 of the report for full failure-mode analysis.
