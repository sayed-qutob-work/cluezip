# cluezip

**Send a clue, not the word.**

cluezip is a research prototype of a text compressor whose sender has no
language model. For each word, the sender sends a few bits of the word's
hash: a clue. The receiver has the same dictionary, so each clue names a
bucket of candidate words, and the receiver's language model picks the one
that fits the context, like solving a crossword. The sender needs only a hash
function; all the computing happens at the receiver.

> **Status: work in progress** (a research sprint, 25-28 November 2026).
> The numbers below are early and may change. The hash-only sender is still
> lossy; making it lossless with feedback from the receiver is the next step.

## Why

Language-model compressors such as [ts_zip] and [llama-zip] need the same
model at both ends. cluezip tries the lopsided case: a cheap sender (a
sensor, a long-range radio, a satellite messenger) and a powerful receiver.
The link should carry only what the receiver's model can't guess on its own.
It is the bet behind distributed video coding, and in theory behind
Slepian-Wolf coding: each hash is a bin index, and the receiver's model is
the side information.

The closest prior work is Samoilenko (2026), [*How far does a hash-only
sender go?*][samoilenko], which tests a hash-only sender with a language-model
receiver on short messages (28-49 bytes). cluezip explores what that paper
leaves open: long texts, one hash per word with a dictionary, several
receiver model sizes, and feedback that asks only for the words the receiver
is unsure of.

## Results so far

The whole of `alice29.txt` (Canterbury corpus, 152,089 bytes), coded to the
exact bytes. Receiver model: SmolLM2-135M, beam search with 4 beams.

| Method | Size | Bits per byte |
|---|---|---|
| xz -9e | 48,528 B | 2.55 |
| bzip2 -9 | 43,202 B | 2.27 |
| PPMd, order 8 (the best classic compressor here) | 38,627 B | 2.03 |
| **cluezip, hash-only sender, 10 bits per word (lossy: 97.7% of hashed words right)** | **41,904 B** | **2.20** |
| cluezip, sender also runs the model, 4 bits per word plus a rank (lossless) | 28,461 B | 1.50 |
| The same model at both ends, arithmetic coding | 17,568 B | 0.92 |
| ts_zip, published (RWKV 169M at both ends) | 21,713 B | 1.14 |

The hash-only receiver on the whole book, by hash size and receiver model
(share of hashed words decoded right, no corrections):

| Receiver model | 8 bits (35.3 KB) | 10 bits (41.9 KB) | 12 bits (48.5 KB) |
|---|---|---|---|
| GPT-2 (124M) | | 96.4% | |
| SmolLM2-135M | 93.4% | 97.7% | 99.2% |
| Qwen2.5-0.5B | | 98.0% | |

What this does and doesn't show:
- The hash-only sender isn't competitive yet. At 10 bits per word it is
  smaller than xz and bzip2 but larger than PPMd, and 2.3% of its words come
  out wrong. The most frequent errors are names the model has never seen,
  repeated: the Dodo, the Pigeon and the Duchess are each mistaken 12-13 times.
- About 8.7 KB of the 41.9 KB is the side channel for case, punctuation and
  layout, which a sender without a model can't code well.
- The lossless row with a model at the sender is a reference point, not the
  design: once the sender runs a model, plain arithmetic coding does better.
- Alice is very likely in SmolLM2's training data (the model beats ts_zip
  when it runs at both ends), so every row that uses a model is probably
  flattered. A second book, Calgary `book1`, is being run now.

More numbers, and the reasoning behind each choice, are in [NOTES.md](NOTES.md).

## How it works

The file is split into words (runs of letters) and everything else. One
arithmetic-coded stream carries three layers:

1. **Shapes**, one per token: the kind of gap before it, a word's case and
   whether it is in the dictionary, or the punctuation mark itself. A small
   adaptive model codes this without looking at the words, so the receiver
   can decode it first.
2. **Words**: *n* bits of each word's SHA-256 hash. A word missing
   from the dictionary is spelled out once and then added to it at both ends.
3. **Layout**: the exact spaces, line breaks and indentation, coded with the
   room left on each line, which needs the decoded words.

The receiver rebuilds the text with its real case and punctuation and runs
beam search: for each word it scores every candidate in the word's bucket
with the language model and keeps the best few readings. Round trips are
byte-exact on the five Canterbury and Calgary texts tried so far.

## Running it

You need Python 3.12 and, for reasonable speed, a CUDA GPU with a few GB
free (`--device cpu` works, slowly).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
./get_data.sh        # downloads the texts and the word list into data/

# Check the lossless format (no model needed).
.venv/bin/python -I textcodec.py --dict data/en_50k.txt data/canterbury/alice29.txt

# One model on one file: every hash size with the true text so far, then the
# hash-only receiver with beam search at 10 bits.
.venv/bin/python -I wordhash.py --text data/canterbury/alice29.txt \
    --model HuggingFaceTB/SmolLM2-135M --beam-ns 10 \
    --out results/v1/alice29/SmolLM2-135M.json

.venv/bin/python -I report.py     # tables from results/v1/
```

A run like this on Alice takes about half an hour on an RTX 4060 Ti.

## Files

| File | What it is |
|---|---|
| `textcodec.py` | The format: tokens, the three layers, adaptive models, the arithmetic coder |
| `lm.py` | The receiver's model: cached contexts, exact pruned scoring of candidates, batched beams |
| `wordhash.py` | Experiments: one model on one file, all hash sizes, beam search, baselines (named after the project's working name, wordhash-zip) |
| `report.py` | Tables from `results/v1/` |
| `feasibility.py`, `summarize.py`, `bits_table.py` | Earlier experiments on lowercased text |
| `NOTES.md` | The lab notebook: idea, prior art, results, decisions |
| `IDEAS.md` | Ideas not tried yet |
| `results/` | The raw numbers behind the tables |

## Data

The data isn't included. `get_data.sh` downloads it from the original
sources and checks each file's SHA-256:
- `alice29.txt` from the [Canterbury corpus] and `book1` from the Calgary
  corpus, both distributed by the University of Canterbury.
- `en_50k.txt` from [FrequencyWords] by Hermit Dave (the 2018 English list,
  built from OpenSubtitles), licensed CC BY-SA 4.0. It is the shared
  dictionary.

## References

- M. Samoilenko, *How far does a hash-only sender go? A pre-registered map of
  sender memory versus bits for short text messages*, [arXiv:2611.09848][samoilenko],
  2026. Code: [msamoilenko/hash-sender-llm-receiver](https://github.com/msamoilenko/hash-sender-llm-receiver).
- D. Slepian and J. Wolf, *Noiseless coding of correlated information
  sources*, IEEE Transactions on Information Theory 19(4), 1973.
- F. Bellard, [ts_zip]: text compression using large language models.
- [llama-zip]: an LLM-powered lossless compression tool (llama.cpp models).
- C. S. K. Valmeekam et al., *LLMZip: lossless text compression using large
  language models*, [arXiv:2306.04050](https://arxiv.org/abs/2306.04050), 2023.
- D. Douglas, [*Text compression based on context free grammars*](https://cs.umd.edu/~jbg/teaching/COS_280_2008/douglas.pdf),
  course project, c. 2009: the same idea with a 5-bit hash per word and a
  hand-written grammar.

## License

The code is MIT-licensed (see [LICENSE](LICENSE)). The data keeps its own
licenses.

[ts_zip]: https://bellard.org/ts_zip/
[llama-zip]: https://github.com/AlexBuz/llama-zip
[samoilenko]: https://arxiv.org/abs/2611.09848
[Canterbury corpus]: https://corpus.canterbury.ac.nz/
[FrequencyWords]: https://github.com/hermitdave/FrequencyWords
