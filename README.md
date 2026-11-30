# cluezip

**Send a clue, not the word.**

cluezip is a research prototype of a lossless text compressor whose sender
has no language model. For each word, the sender sends a few bits of the
word's hash: a clue. The receiver has the same dictionary, so each clue names
a bucket of candidate words, and the receiver's language model picks the one
that fits the context, like solving a crossword. When the receiver is unsure
or wrong, a short exchange over a return channel settles it. The sender needs
only a hash function and some counters; all the modeling happens at the
receiver.

> **Status: research prototype**, from a four-day sprint (25-28 November
> 2026). Every result is byte-exact, but each comes from a single run on two
> books. The short report is [REPORT.md](REPORT.md); the lab notebook, with
> every number and decision, is [NOTES.md](NOTES.md).

## Why

Language-model compressors such as [ts_zip] and [llama-zip] need the same
model at both ends. cluezip tries the lopsided case: a cheap sender (a
sensor, a long-range radio, a satellite messenger) and a powerful receiver.
The link should carry only what the receiver's model can't guess on its own.
It is the bet behind distributed video coding, and in theory behind
Slepian-Wolf coding: each hash is a bin index, and the receiver's model is
the side information.

The closest prior work is Samoilenko (2026), [*How far does a hash-only
sender go?*][samoilenko], which tests a hash-only sender with a
language-model receiver on short messages (28-49 bytes). cluezip explores
what that paper leaves open: long texts, one hash per word with a
dictionary, receiver models of several sizes, and feedback that asks only
about the words the receiver may have wrong.

## Results

Two whole books, coded losslessly to the exact bytes: `alice29.txt` from the
Canterbury corpus and `book1` from the Calgary corpus. The receiver is
SmolLM2-135M with beam search (4 beams); the sender sends 4 hash bits per
word.

| Method | alice29 (152,089 B) | book1 (768,771 B) |
|---|---|---|
| gzip -9 | 54,170 B (2.85 bits/byte) | 312,486 B (3.25) |
| xz -9e | 48,528 B (2.55) | 261,376 B (2.72) |
| bzip2 -9 | 43,202 B (2.27) | 232,598 B (2.42) |
| PPMd var. I (the best classic compressor here) | 38,627 B (2.03) | 209,456 B (2.18) |
| **cluezip: a sender with no model, lossless** | **29,578 B (1.56), -23.4%** | **177,027 B (1.84), -15.5%** |
| The same model at both ends, arithmetic coding | 17,568 B (0.92) | 125,285 B (1.30) |
| ts_zip, published (RWKV 169M at both ends) | 21,713 B (1.14) | 137,477 B (1.43) |

The cluezip rows count what the **sender** transmits. That is the main
result: with no model at all, the sender sends 15-23% less than PPMd. The
receiver sends a lot back, though, and the chart shows how much.

![The sender's bits against the bits sent back, one point per hash size](results/forward-back.svg)

| Book | Hash bits | Sent by the sender | Sent back | Decodes per 32-word block | Time |
|---|---|---|---|---|---|
| alice29 | 4 | 29,578 B | 108,816 B | 5.8 | 79 min |
| alice29 | 5 | 30,466 B | 88,514 B | 4.8 | 55 min |
| alice29 | 6 | 31,819 B | 73,350 B | 3.8 | 40 min |
| book1 | 4 | 177,027 B | 795,980 B | 8.1 | 6.8 h |
| book1 | 5 | 179,154 B | 648,783 B | 7.1 | 5.8 h |

(Times on an RTX 4060 Ti, two runs sharing the GPU.)

What this does and doesn't show:
- **The return channel is the price.** At 4 bits the receiver sends back
  3.7x (Alice) to 4.5x (book1) as many bits as it receives; more hash bits
  lower that (Alice at 6 bits: 2.3x). If bits back cost as much as
  bits forward, cluezip loses badly: Alice at 4 bits comes to 138 KB both
  ways, against PPMd's 38.6 KB. It suits links where the sender's
  transmission is the expensive part and receiving is cheap. It doesn't suit
  links with a scarce downlink, such as LoRa or satellite messengers, even
  though those motivated the idea.
- **Where the sender's bits go** (4 bits): the hash is 36-42%, the feedback
  23-32%, and a third is the side channel for case, punctuation and layout.
  A sender without a model codes punctuation poorly (4.2 bits per mark on
  Alice, where the model would need about 2.6).
- **It is still well above the same model at both ends** (1.7x on Alice,
  1.4x on book1). Fewer hash bits keep helping down to about 4; below that,
  the feedback grows as fast as the hash shrinks.
- **A bigger receiver buys little.** Measured on the first 150 KB of book1,
  SmolLM2-360M (2.7x the parameters) cuts the feedback by 6% but the
  sender's total by only 1.9%, and the bits sent back by 4%. The hash and
  the side channel, two thirds of the sender's bits, don't depend on the
  receiver. On paper, Qwen2.5-1.5B (11x) would cut the total by about 5%,
  but the same estimate predicted 2.9% for the 360M, so the real gain is
  likely smaller.
- **Alice is memorized.** SmolLM2-1.7B codes it at 0.28 bits/byte, a quarter
  of ts_zip, so every model-based number on Alice is flattered. book1 is the
  fairer test, and the gain there is smaller.
- **Slow**: one hour to seven hours per book, with 4-8 decodes of every
  32-word block.

## How it works

The file is split into words (runs of letters) and everything else. One
arithmetic-coded stream carries three layers:

1. **Shapes**, one per token: the kind of gap before it, a word's case, how
   the word is sent (hashed, spelled, or sent in full), or the punctuation
   mark itself. A small adaptive model codes this without looking at the
   words, so the receiver can decode it first.
2. **Words**: *n* bits of each word's SHA-256 hash. A word missing from the
   dictionary is spelled out once and then added to it at both ends.
   Capitalized words that look like names are sent in full, from an adaptive
   list of the names seen so far: a repeated name costs about 6 bits, and
   it can't be guessed wrong.
3. **Layout**: the exact spaces, line breaks and indentation, coded with the
   room left on each line, which needs the decoded words.

The receiver rebuilds the text with its real case and punctuation and runs
beam search: for each word it scores every candidate in the word's bucket
with the language model and keeps the best few readings.

**Feedback** makes it lossless. The text goes in blocks of 32 words. For
each block, the receiver decodes and sends back a 24-bit check of its best
reading and, for every word it hasn't confirmed yet, 12 more hash bits of
its guess and how sure it was. The sender, which still has no model, compares
those bits with the true words and codes which guesses are wrong, with
adaptive counts per level of sureness. Right words are fixed, wrong guesses
are ruled out, and from a word's second wrong guess on the sender adds one
more hash bit. The receiver decodes the block again until its check matches.

## Running it

You need Python 3.12 and, for reasonable speed, a CUDA GPU with a few GB
free (`--device cpu` works, slowly).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
./get_data.sh        # downloads the texts and the word list into data/

# Check the lossless format (no model needed).
.venv/bin/python -I textcodec.py --dict data/en_50k.txt data/canterbury/alice29.txt

# The lossless protocol: hash-only sender, feedback, 4 bits, 32-word blocks.
.venv/bin/python -I feedback.py --text data/canterbury/alice29.txt \
    --model HuggingFaceTB/SmolLM2-135M --ns 4 --block 32 --names all \
    --out results/v2/alice29/SmolLM2-135M.mask-n4.json

# The forced pass and the hash-only receiver without feedback (10 bits).
.venv/bin/python -I wordhash.py --text data/canterbury/alice29.txt \
    --model HuggingFaceTB/SmolLM2-135M --beam-ns 10 \
    --out results/v1/alice29/SmolLM2-135M.json

.venv/bin/python -I report.py     # tables from results/v1/
.venv/bin/python -I chart.py      # the chart above, from results/v2/
```

The feedback run on Alice takes about 80 minutes on an RTX 4060 Ti, and
about 1.2 GB of GPU memory.

## Files

| File | What it is |
|---|---|
| `textcodec.py` | The format: tokens, the three layers, adaptive models, the arithmetic coder |
| `lm.py` | The receiver's model: cached contexts, exact pruned scoring of candidates, batched beams |
| `feedback.py` | The lossless protocol: the sender, the receiver and the feedback between them |
| `wordhash.py` | One model on one file: the forced pass at every hash size, the hash-only receiver, baselines (named after the project's working name, wordhash-zip) |
| `feedback_estimate.py`, `lab/` | Paper estimates of protocols and receiver models, from a forced pass |
| `report.py`, `chart.py` | Tables from `results/v1/`, the chart from `results/v2/` |
| `feasibility.py`, `summarize.py`, `bits_table.py` | The first experiments, on lowercased text |
| `REPORT.md` | The short report |
| `NOTES.md` | The lab notebook: idea, prior art, results, decisions |
| `IDEAS.md` | Ideas from the brainstorming sessions |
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
- B. Girod, A. Aaron, S. Rane and D. Rebollo-Monedero, *Distributed video
  coding*, Proceedings of the IEEE 93(1), 2005.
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
