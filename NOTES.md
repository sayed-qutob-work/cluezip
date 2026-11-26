# cluezip: notes

(Working name during the sprint: wordhash-zip; the folder still has that name.)

Idea (2026-11-24): compress text by hashing each word into a few bits.
The decoder hashes its whole dictionary ahead of time, so each hash gives a
bucket of candidate words, and a language model picks the sentence that makes
the most sense. Goal: see how small it gets, and how the error rate changes
with hash size and model size. Find the smallest model that still works.

## Research angle (the part that's new)

The core claim: "send less, compute more." The receiver spends computation
rebuilding what wasn't sent, so the link carries only what the receiver's
model can't guess on its own.

What sets it apart from llama-zip / ts_zip: they need the same LLM on *both*
ends. Here the sender needs only a hash function, and only the receiver runs
a model. That asymmetry suits cheap senders (sensors, long-range radio,
satellite messengers) with a powerful receiver. There's a precedent:
distributed video coding (2000s) made the same pitch for cheap cameras.
In theory (Slepian-Wolf), a sender that doesn't know the receiver's model can
lose surprisingly little.

Research question: how close can a model-free sender get to llama-zip, and
how small can the receiver's model be before errors climb?
Catch: lossless needs corrections, so either the sender runs the model too,
or the receiver asks for the words it's unsure of over a return channel.

Literature check (2026-11-24): the core idea was published this month.
Samoilenko, "How far does a hash-only sender go?", arXiv 2611.09848
(6 Nov 2026), code: https://github.com/msamoilenko/hash-sender-llm-receiver
- Sender: keyed BLAKE2b hash bits per 2-byte chunk (chained over the prefix),
  10 bits for the first 8 bytes and then 4, plus a 32-bit tag. No model, no table.
- Receiver: Qwen2.5-0.5B beam search (beam 64), tag check, NACK + raw fallback.
- Data: 1,000 short Taskmaster-1 messages (28-49 bytes).
- Result: 192.8 bits/message vs 174.4 for PPM order 1 (loses). Cheapest only
  for senders with 8-25 KB of memory. Loses on airtime (LoRa, APRS, RockBLOCK)
  because every failure costs a NACK and a fallback frame.
- NOT studied: long texts, per-word hashing with a dictionary, more than one
  receiver model (no model-size sweep), variable bits per word, smarter
  feedback than "resend everything".
Other related work: punctured text + LLM recovery (arXiv 2503.14831),
SemanticZip, lossy LLM decompression (arXiv 2605.24541), neural distributed
source coding for images (arXiv 2106.02797).

## Feasibility results (2026-11-24)

Run: `feasibility.py` then `summarize.py`. Raw numbers in `results/*.json`.
Setup: first 3,000 tokens of alice29.txt, lowercased, quotes dropped
(13,163 B), 46,731-word subtitle dictionary (7 OOV), SHA-256 low bits,
beam 4. All compressors measured on the same normalized text.

| Method (3,000 tokens)                                  | Size     |
|--------------------------------------------------------|----------|
| gzip -9 / xz -9e / bzip2 -9                            | 5,249 / 5,172 / 4,668 B |
| Hash-only sender, 10 bits/word (lossy, ~97.5% right)   | 3,750 B  |
| Hash + corrections, lossless (sender runs the model)   | 2,775 B (6 bits, Qwen 0.5B) |
| LM at both ends, arithmetic coding (Qwen 0.5B)         | 1,607 B  |

- Hash-only beam search, % of words right (1,500 tokens):
  8 bits 91-95%, 10 bits 97.1-97.9%, 12 bits 97.9-98.2%.
- Model size barely matters: GPT-2 124M, SmolLM2 135M, Qwen2.5 0.5B are
  within ~1-2 points. SmolLM2-135M matched Qwen 0.5B.
- Without an LM (pick the most frequent word in the bucket): 78% at 10 bits
  vs ~97% with one. The LM is what makes it work.
- Names are the main error: "alice" shares buckets with "track"/"yah", the
  model has never seen it and repeats the mistake every time (16 times in
  1,500 tokens, so likely ~40% of all errors at 10 bits). With the true text
  so far, the model copies the name once seen. Hypothesis (untested): one
  early correction over a return channel fixes most of these.
- Lossless was still shrinking at 6 bits (the lowest tested), so the optimum
  may be lower.
- Speed on the RTX 4060 Ti: beam decode of 1,500 tokens at 10 bits took 1-3 min.

Sprint candidate (open gap after Samoilenko 2026): lossless hash-only sender
for *long* text with targeted feedback (the receiver asks only for words it's
unsure of, e.g. the first time a name appears), with a model-size sweep.
Report bits in both directions and round trips vs xz / PPM / LM-at-both-ends.
Must handle case and quotes before the numbers count.

## Sprint plan (Wed Nov 25 - Sat Nov 28, hard stop)

Claude writes the code; the user directs and checks results.

1. **Real text.** Keep case, quotes and line breaks losslessly (side channel
   or case-aware dictionary), so the numbers count. Run on all of Alice plus
   a second book. `git init` the project.
2. **Feedback protocol.** Hash-only sender + per-block check tag. The receiver
   flags words it's unsure of (small gap between its top two candidates) and
   asks for them; the sender answers with extra hash bits or the spelling.
   Count bits in both directions and round trips. Test: does one early
   correction of a name fix the later errors?
3. **Sweeps and baselines.** Models: GPT-2, SmolLM2 135M / 360M / 1.7B,
   Qwen2.5 0.5B / 1.5B. Bits per word: 4-12. Baselines: gzip, xz, bzip2,
   PPM (pyppmd), LM at both ends.
4. **Write-up.** README, one chart, a short report framed as a follow-up to
   Samoilenko 2026 (what's new: long text, words, model sizes, feedback).
   Publish the repo only after the user OKs it.

## Day 1 (Wed Nov 25): real text, lossless

Code: `textcodec.py` (the format), `lm.py` (the receiver's model),
`wordhash.py` (one model on one file), `report.py` (tables from
`results/v1/<book>/*.json`). Repo: `sayed-qutob-work/cluezip` on GitHub,
private until the first push (then public); MIT license; data fetched by
`get_data.sh`, not committed.

Second book: Calgary `book1` (Hardy, *Far from the Madding Crowd*,
768,771 B), the only other book ts_zip publishes a number for (1.431 bits/byte,
137,477 B). It is messy real text: page and chapter markup (`<P 51>`, `<C i>`),
`+` where a word breaks across lines, spaced punctuation (` ;`), a NUL byte.

### The format (side channel, model-free sender)

Tokens are words (runs of ASCII letters) and symbols (any other non-space
character, or a clitic `'s 't 'm 're 'll 've 'd` right after a word). One
arithmetic-coded stream carries three layers, in this order:
- **A, shapes**: per token, the gap class before it (none / soft / paragraph)
  and its kind: a word's case (lower, Capitalized, UPPER, mixed) and whether
  it is in the dictionary, or the symbol itself. Order-2 PPM over shapes only,
  so the receiver has all of A before it decodes any word.
- **W, words**: n hash bits per dictionary word (plus its rank when the sender
  also runs the model). Other words are spelled (order-2 letter PPM) and then
  added to the dictionary at both ends.
- **C, layout**: how each gap is written (one or two spaces, line break,
  indent), coded with the room left on the line, which needs the words; the
  letter mask of mixed-case words. CRLF files are LF plus a 1-bit flag.
- The receiver's model reads a view built from A + W: the true case and
  punctuation, soft gaps as one space, paragraph gaps as a blank line.
- Byte-exact round trips on alice29, book1, asyoulik, lcet10, plrabn12
  (`textcodec.py`, with model-free word coders). The LM path uses the same
  container, with ranks from the forced pass rather than a live LM decode: a
  real decode would need bit-identical model runs at both ends, which stops
  mattering in step 2, where only the receiver runs a model.

Side channel cost (model-free at both ends):

| layer | alice29 | book1 |
|---|---|---|
| A shapes | 7,317 B (1.67 bits/token) | 33,181 B (1.52) |
| C layout | 797 B | 4,103 B |
| spellings (first use of unknown words) | 598 B (139 words) | 10,899 B (2,813 words) |
| total | 8,718 B | 48,189 B |

- Layer A is the big one, and better contexts don't help (order 3, words
  since the last symbol, the last symbol: < 1%). A model that can't see the
  words can't know where a comma goes (3.5 bits each) or when a capital comes
  (2.7 bits). That is the price of a model-free sender for case and
  punctuation.
- Layout: finer "room left on the line" buckets and coding new gaps as counts
  (spaces, newlines, indent) cut it by 24-59% across the five texts.

### Speed (needed for whole books)

- KV cache kept across words (window 512-1,024 tokens; before: 256 tokens
  recomputed for every word).
- Exact pruning: a candidate's first-token log-prob bounds its total, so only
  candidates that can still beat the true word (or the k-th best beam) get
  their other tokens scored.
- Tree attention: those candidates' tokens go end to end in one batch-1
  forward pass with a tree-shaped mask, using the cache in place and cropping
  it back. In fp32 it matches one-row-per-candidate scoring to 1e-4 nats
  (fp16: up to 0.14 nats, rounding).
- All beams in one batched cache, padding hidden by a per-row mask: one pass
  per word for every beam. In fp32 with no window restart its decodes are
  identical to the per-beam decoder.
- SmolLM2-135M: forced pass 26 ms/word (was ~190), beam 4 about 35 ms/word
  (was ~170). Full Alice: ~12 min forced, 4-12 min per beam setting.

### Results

Whole alice29.txt (152,089 B, exact bytes), SmolLM2-135M, beam 4. All sizes
are real coded streams except the LM-at-both-ends rows (ideal code length,
within bytes of a real arithmetic coder).

| method | size | bits/byte |
|---|---|---|
| gzip -9 / bzip2 -9 / xz -9e | 54,170 / 43,202 / 48,528 B | 2.85 / 2.27 / 2.55 |
| PPMd var. I, order 8 (best classic) | 38,627 B | 2.03 |
| no model at all: hash 6 bits + rank by word frequency | 44,852 B | 2.36 |
| hash only, 10 bits, lossy (97.7% of words right) | 41,904 B | 2.20 |
| hash + rank, sender runs the model, 4 bits (lossless) | 28,461 B | 1.50 |
| LM at both ends, SmolLM2-135M | 17,568 B | 0.92 |
| ts_zip, published (RWKV 169M) | 21,713 B | 1.14 |

- The receiver's top pick, given the true text so far: 74.0% right at 4 bits,
  93.1% at 8, 97.0% at 10, 99.0% at 12.
- Hash-only beam search, 10 bits: 25,933 of 26,548 words right (97.68%) over
  the whole book, with case and punctuation known from layer A.
- "alice" has left the error list now that its capital is known. The errors
  that remain repeat: character names (Dodo→coot ×13, Pigeon→leaf ×12,
  Duchess→assistant ×12, Whiting, Jury, Executioner, Hedgehog, Dinah) and the
  nonsense songs (beautiful→yellow ×11, soo→ty ×7, oop→ay ×7, twinkle). The
  top 40 confusions cover 197 of the 615 errors. This supports the
  name-correction idea for step 2.
- What the model itself pays for the words, given the view: 15,033 B
  (4.5 bits/word). Hash-only spends 10 bits/word to send them.

Model sizes and hash sizes on the whole of alice29 (beam 4):

| receiver model | LM at both ends | lossless, sender runs model (4 bits) | hash-only 8 bits | 10 bits | 12 bits |
|---|---|---|---|---|---|
| GPT-2 124M | 22,136 B (1.16) | 29,543 B | | 96.35% | |
| SmolLM2-135M | 17,568 B (0.92) | 28,461 B | 93.42% | 97.68% | 99.22% |
| Qwen2.5-0.5B | 17,052 B (0.90) | 28,259 B | | 97.98% | |

Hash-only sizes: 35,267 B at 8 bits (1.86 bits/byte), 41,904 B at 10 (2.20),
48,541 B at 12 (2.55), the same for every model.
- A 4x bigger model buys little: Qwen 0.5B vs SmolLM2 is +0.3 points at
  10 bits and 0.7% smaller lossless. GPT-2 is clearly worse (-1.3 points).
- Names dominate the errors at every setting; at 8 bits the top ones are
  Hatter (→gardener ×34, →defendant ×19), March (Hare) ×24, Gryphon ×23.
- Batched beams: 4-12 min per beam setting on the whole book (was 31).

`python -I report.py` prints every table from `results/v1/`.

### book1, the whole book (overnight Nov 25-26)

Calgary book1 (768,771 B, 138,685 words), beam 4, 10 bits, one run per model
(`results/v1/book1/`):

| method | size | bits/byte |
|---|---|---|
| gzip -9 / bzip2 -9 / xz -9e | 312,486 / 232,598 / 261,376 B | 3.25 / 2.42 / 2.72 |
| PPMd var. I, order 6 (best classic) | 209,456 B | 2.18 |
| no model at all: hash 7 bits + rank by word frequency | 248,380 B | 2.59 |
| hash only, 10 bits, lossy (SmolLM2 91.85%, Qwen 92.01% of words right) | 218,029 B | 2.27 |
| hash + rank, sender runs the model, 4 bits: SmolLM2 / Qwen | 172,715 / 172,093 B | 1.80 / 1.79 |
| LM at both ends: SmolLM2 / Qwen | 125,285 / 122,341 B | 1.30 / 1.27 |
| ts_zip, published (RWKV 169M) | 137,477 B | 1.43 |

- **Much harder than Alice for the hash-only receiver**: 8.1% of words wrong
  at 10 bits (Alice: 2.3%). The top pick given the true text so far is also
  worse: 91.7% right at 10 bits (Alice 97.0%), 84.9% at 8, 96.1% at 12.
- **The main characters' names lead the errors.** Hardy's names are ordinary
  dictionary words (oak, troy, gabriel, bathsheba is in the subtitle list
  too), so they are hashed. The receiver settles on a wrong name early and
  then copies its own mistake: Oak→Tanner ×181 (→Melanie, →Melton ×74 each),
  Bathsheba→Libby ×174 (→Stephens ×120, →Williamson ×102), Boldwood→Johnny
  ×129 (→Walker ×127), Gabriel→Sal ×115, Troy→Julie ×111, Liddy→Joyce ×96.
  Places and titles too: Weatherbury, Casterbridge, Farmer, Shepherd. Qwen
  makes the same kind of error (Boldwood→Walker ×226).
- But the top 40 confusions are only 2,139 of the 11,077 errors (19%); the
  rest is spread thin (dialect like 'ee, rare and old words), so names alone
  can't fix book1.
- A 4x bigger model again buys little: Qwen is +0.16 points at 10 bits and
  0.4% smaller lossless.
- Hash-only at 10 bits is 4% larger than PPMd here (Alice: 8.5%). The side
  channel is 48.2 KB of the 218 KB (22%); 10.9 KB of it is spelling the 2,813
  words the subtitle dictionary lacks.
- Contamination: both models beat ts_zip at both ends here too, but by less
  (SmolLM2 9% smaller than ts_zip on book1, 19% on Alice). That fits Alice
  being more memorized.
- Time: SmolLM2 2 h 06 min (forced pass 65 min, beam 60 min; it shared the GPU
  with the Alice names runs for its first hour), Qwen 1 h 46 min.

### Names sent in full (the user's idea, tested Nov 25 late)

The idea: words a model can't guess, like names, go in full instead of
hashed, marked by a flag. As built (`--names`): layer A gets a third word
mark, "sent in full" (next to hashed and spelled), coded adaptively, so the
flag costs ~0.03 bits/word instead of a fixed bit (a fixed bit would be
3.3 KB on Alice). The sender's rule needs no model: the **first** appearance
of a Capitalized dictionary word that doesn't start a sentence, quote or
bracket goes as its dictionary index (~15.5 bits). On Alice that's 185 words
(Queen, Hatter, Gryphon, Dodo, Mock Turtle, ...). Later appearances are hashed
as usual; the bet is that the model copies the name from its context.

Whole alice29, SmolLM2-135M, same decoder for both (batched, fp16):

| bits | run | size | wrong words | wrong on later appearances of those names |
|---|---|---|---|---|
| 10 | plain | 41,907 B | 633 | 115 |
| 10 | names in full | 42,118 B (+211 B) | 536 (-15%) | 87 (-24%) |
| 8 | plain | 35,270 B | 1,747 | 332 |
| 8 | names in full | 35,527 B (+257 B) | 1,528 (-13%) | 233 (-30%) |

- It works, and it's cheap: -13 to -15% errors for +0.5 to 0.7% size. The
  repeated name errors mostly go away (8 bits: Hatter 56 fewer, March Hare
  25, Gryphon 23, Dodo 13, Dormouse 13).
- Not every name gets copied. Bill (the lizard) is still wrong 16 times
  (picked as "M"), Footman and Dinah too. Beam search is chaotic, so the
  change also creates new errors elsewhere (10 bits: 198 fixed, 101 new).
- The rest of the errors are things the rule can't see: the songs (beautiful,
  soo, oop), lowercase roles (jury, executioner), rare words. That is what
  the receiver's own "unsure" flags in step 2 are for.
- Weak spot: verse capitalizes every line start (and Milton capitalizes
  Heaven, God): on plrabn12 the rule costs 4 KB. A line-start check would fix it.

**On book1 it barely helps** (whole book, SmolLM2-135M, 10 bits, overnight):

| run | size | wrong words | right |
|---|---|---|---|
| plain | 218,029 B | 11,077 | 91.85% |
| names in full (553 sent) | 218,718 B (+689 B) | 10,787 (-2.6%) | 92.03% |

(The plain run is from the queue, which started before the names change, so
the two decoders differ slightly: about ±0.1 point of the difference is noise.)
Bathsheba is still wrong 459 times, Oak 328, Boldwood 325, Troy 258.

The reason is the model's window (512-1,024 tokens, about 700-800 words).
Later uses of the 553 names, grouped by how many words back the name last
appeared correctly in the receiver's own text:

| words since the name was last right | later uses | wrong |
|---|---|---|
| under 100 | 43,675 | 116 (0.3%) |
| 100-400 | 13,760 | 130 (0.9%) |
| 400-800 | 4,059 | 115 (2.8%) |
| 800-3,000 | 4,302 | 466 (10.8%) |
| over 3,000 | 3,555 | 1,531 (43.1%) |

So the model copies a name well while it can see it. When a character comes
back after a few chapters away, the name is outside the window. The model
then guesses from the bucket (Oak→Tanner) and from there copies its own
mistake. Alice is short and its names come back often, which would explain
why the rule helped more there (not measured). Two zero-bit fixes (parked):
- Keep the names sent in full as a fixed prefix of the window, a cast list
  that is never cropped.
- Have the receiver keep a list of every name seen so far and prefer a
  bucket's candidate that is on the list.

The rule also sends some non-names on book1: paragraph starts without a blank
line (When, The, She) and markup letters (`<C i>`, `<P 51>`). That is harmless:
each word is sent at most once, and all 553 cost 1,075 B.

**The error margin, measured on the whole book**: the per-beam (old) and
batched decoders differ by 18 errors in 26,548 words at 10 bits (615 vs 633,
97.68% vs 97.62%), so whole-book beam accuracies carry about ±0.1 point of
rounding noise. Re-running the same decoder gives exactly the same result
(8 bits: 1,747 both times). The ±2% seen earlier was on 800 words at 7 bits.

### Findings

- **Contamination.** SmolLM2-135M at both ends codes alice29 in 17,568 B
  (0.924 bits/byte), better than ts_zip (1.142). Famous Gutenberg texts are
  almost surely in its training data, so every LM number on alice29 is
  optimistic (for all methods that use the model, ours included). book1 is
  less famous but also online.
- **PPMd is the classic baseline to beat**: 38,627 B on alice29 (order 8,
  2.03 bits/byte), 209,456 B on book1 (order 6). Hash-only at 10 bits is
  already ~41.9 KB on alice29 before any corrections, so step 2 must reach
  lossless under ~9 bits per word including feedback, or shrink layer A.
- **With a sender that runs the model, the hash adds nothing**: lossless keeps
  shrinking down to 4 bits (the lowest measured), heading to 0 bits = plain LM
  coding. The hash-only sender is the point of the project.
- **Beam search at low n is chaotic**: fp16 rounding alone flipped 31 of 800
  words at 7 bits (729 vs 711 right); at 10 bits nothing changed. Over a
  whole book this averages out to about ±0.1 point (see "Names sent in full").
- **The receiver remembers only its window.** On book1 a name is copied
  right 99%+ of the time while it was last seen within 400 words, and wrong
  43% of the time once it is more than 3,000 words back.

### Parked (not in the plan)

- A memory for names beyond the window: a cast list pinned at the start of
  the context, or a bonus for bucket candidates already seen as names (see
  "On book1 it barely helps"). Costs no bits; most of book1's name errors
  are words last seen more than 800 words back.
- The receiver could predict layer A (case, punctuation) with its LM and ask
  for its mistakes; layer A is ~20% of the hash-only size on alice29.
- book1's `+` line-break hyphens split words into fragments (314 of its
  2,813 spelled words); the view could join them. The rest are words the
  subtitle dictionary lacks ("diverging", "endeavoured"): a dictionary from
  books would spell far fewer.

## Why it can work

- n-bit hash, vocabulary V: about V / 2^n words per bucket
  (10 bits, 100k words: ~100 candidates per hash).
- A good LM is only ~5-6 bits unsure per English word. When the hash carries
  more bits than the model's uncertainty, the right word usually wins.
- It fails on names, numbers, typos, words missing from the dictionary, and
  surprising words that share a bucket with a likelier one.

## Size math (100 words of English)

| Method                       | Size     |
|------------------------------|----------|
| Plain text                   | ~570 B   |
| Full SHA-256 per word        | 3,200 B  |
| 10-bit hash per word         | 125 B    |
| LLM + arithmetic coding      | ~70 B    |

## Build plan (small steps)

1. Text: `alice29.txt` from the Canterbury corpus. It has published numbers
   (bits per byte: xz 2.551, ts_zip 1.142), so results are comparable.
2. Split into words and punctuation. Lowercase for v1 (deal with case later).
3. Hash: `int(hashlib.sha256(word.encode()).hexdigest(), 16) % 2**n`.
   Build `buckets: hash -> [words]` from the dictionary.
4. Encode: list of n-bit numbers, packed into bytes. Size = n * words / 8.
5. Decode v1 with a bigram model (word-pair counts from a *different* book).
   Beam search: keep the top ~5 partial sentences at each word.
6. Decode v2: swap the bigram model for a small LLM. Score a candidate =
   log-prob of " word" given the text so far (sum over its tokens).
7. Measure the word error rate for n = 6..14 bits, for each model.
8. Make it lossless: the encoder runs the decoder itself. Wherever the decoder
   guesses wrong, add a correction (position + index in the bucket).
   Total size = hashes + corrections. Compare with gzip, xz, ts_zip, llama-zip.

## Models to try (smallest first)

bigram counts -> GPT-2 124M -> SmolLM2 135M / 360M -> Qwen ~0.5B -> ~1.5B.
Hugging Face `transformers`, on the GPU.

## Gotchas

- Use beam search, not word-by-word greedy picks: a later word can fix an
  earlier choice. Listing every combination grows exponentially (Douglas 2009
  never finished his 4-bit run).
- Encoder and decoder must use the exact same model, dictionary and hash, and
  get identical numbers (determinism).
- Fixed bits per word wastes bits on "the" and gives too few to rare names.
  The fix (bits = how surprised the model is) is arithmetic coding, which is
  what ts_zip and llama-zip do. That's the final comparison.

## Prior art

- Daniel Douglas, "Text Compression Based on Context Free Grammars",
  LIN/COS 280 final project, ~2009:
  https://cs.umd.edu/~jbg/teaching/COS_280_2008/douglas.pdf
  The same idea: a 5-bit hash per word on Green Eggs and Ham (52-word lexicon),
  with a hand-written grammar filtering the candidates. 3,479 B -> 621 B
  (gzip: 801 B). Listing every combination was too slow at 4 bits. His
  future-work section proposes Markov models to rank candidates, which is
  the LLM step.
- llama-zip: https://github.com/AlexBuz/llama-zip
  Any llama.cpp GGUF model + arithmetic coding. The easiest one to run.
- ts_zip (Fabrice Bellard): https://bellard.org/ts_zip/ (RWKV 169M model).
- LLMZip paper: https://arxiv.org/abs/2306.04050
  Code: https://github.com/vcskaushik/LLMzip
- FineZip (speed-ups for LLMZip): https://arxiv.org/abs/2409.17141
- nnzip (PyPI): GPT-2 via llama.cpp.
- Theory: Slepian-Wolf coding (the hash is a "bin index", the LM is the
  "side information").
