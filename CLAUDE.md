# cluezip (working name during the sprint: wordhash-zip)

Research sprint: a hash-only sender (no model) and a language-model receiver
for long-text compression. Read `NOTES.md` first: the idea, prior art
(Samoilenko 2026, arXiv 2611.09848), feasibility results and the sprint plan.

- Claude writes the code; the user directs, checks results and makes the calls.
- The sprint is timeboxed: Wed Nov 25 to Sat Nov 28, 2026. Keep to the plan's
  four steps; park new ideas in NOTES.md instead of chasing them.
- Python env: `.venv` (uv, Python 3.12, torch + transformers, CUDA on the
  RTX 4060 Ti). Run scripts as `.venv/bin/python -I script.py ...`.
- Downloaded data lives in `data/`; scripts stay outside it.
- `feasibility.py` runs one model; `summarize.py` prints the tables from
  `results/*.json` (day-0 feasibility, lowercased text).
- From day 1 (real text, lossless): `textcodec.py` is the format (layers A, W,
  C and the arithmetic coder; `python -I textcodec.py --dict ... FILE` checks
  round trips), `lm.py` the receiver's model, `wordhash.py` runs one model on
  one file into `results/v1/<book>/<model>.json`, `report.py` prints the tables.
- From day 2 (step 2): `feedback.py` simulates the feedback protocol on a
  whole file into `results/v2/<book>/` (`--protocol mask`, the default, or
  `ask`; `--measure` logs every word's margin without feedback), and
  `feedback_estimate.py` prices the ask protocol on paper from a measure pass.
- Don't publish the repo or results anywhere without the user's OK.
  GitHub: `sayed-qutob-work/cluezip`, private until the user says to push and
  make it public. Commits use the GitHub noreply email (set in .git/config);
  keep personal emails, local paths and logs out of the repo.
