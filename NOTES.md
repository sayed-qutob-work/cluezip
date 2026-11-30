# cluezip: notes

(Working name during the sprint: wordhash-zip.)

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
Later Capitalized uses of the 553 words sent in full, grouped by how many
words back the name last appeared correctly in the receiver's own text:

| words since the name was last right | later uses | wrong |
|---|---|---|
| under 100 | 5,326 | 24 (0.5%) |
| 100-400 | 2,199 | 28 (1.3%) |
| 400-800 | 640 | 50 (7.8%) |
| 800-3,000 | 995 | 343 (34.5%) |
| over 3,000 | 1,777 | 1,344 (75.6%) |

(Corrected Nov 26: the first version of this table counted every later use
of those words, lowercase too, so common words the rule caught by mistake
("The", "She") filled the short-distance rows.)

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
  right about 99% of the time while it was last seen within 400 words, and
  is wrong 76% of the time once it is more than 3,000 words back.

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

## Day 2 (Thu Nov 26): names every time, and the feedback protocol

### Names sent in full every time (replaces the cast list)

A repeated name costs less to send than to hash. Kept in an adaptive name
list (PPM-C-style escape for a new name, then its dictionary index), a repeat
costs about 6 bits on Alice, below a 10-bit hash, and it can't be wrong. So
`--names all` sends every Capitalized word (longer than one letter) in full
when it is already on the list or doesn't start a sentence. The mode is
agreed out of band, like the dictionary. Round trips are byte-exact on all
five texts in every mode.

Hash-only, SmolLM2-135M, 10 bits:

| text | plain | names first time only | names every time |
|---|---|---|---|
| alice29 | 41,907 B, 633 wrong | 42,118 B, 536 wrong | **41,368 B, 483 wrong** |
| book1 | 218,033 B, 91.85% right | 218,718 B, 92.03% | **216,374 B, 93.81%** |
| plrabn12 | 129,684 B | | 129,520 B |
| asyoulik | 36,850 B | | 36,872 B |
| lcet10 | 96,611 B | | 96,755 B |

- On book1 no names are left among the top errors (first time only:
  boldwood→johnny ×173, oak→tanner ×147, ...; every time: shepherd→matey
  ×21, forth→in ×14). That fixes the window problem with no cast list.
- More words go in full, so fewer are hashed: compare sizes, not only the
  share of words right. On the play and the essay (asyoulik, lcet10), it
  costs about 0.1%.
- From here on, every run uses `--names all`.

### Step 2: measuring before building

`feedback.py --measure` runs one beam pass over the file with no feedback and
logs, for every word, the receiver's **margin**: how far its pick beat the
best other candidate from the same beam row, in nats. `feedback_estimate.py`
and the lab scripts then price each protocol on paper from that pass and the
forced pass (the true word's rank in its bucket, given the true text). This
was the first time the plan-first rule ran end to end; it took seconds of CPU
per question.

Whole alice29, SmolLM2-135M, names every time, beam 4:

| bits | wrong | least-sure 5 / 10 / 20% of words hold | wrong but rank 1 given the true text |
|---|---|---|---|
| 6 | 4,280 of 24,663 (17.4%) | 13 / 27 / 49% of the errors | 49% |
| 8 | 1,389 (5.6%) | 29 / 48 / 71% | 42% |

- **At 6 bits the receiver can't tell which of its words are wrong.** Its
  least-sure fifth holds only half of its errors.
- **About half the errors are context errors.** The model would get them
  right if the words before them were right, so fixing one word repairs the
  next. Errors come in short runs (1.3-1.7 words).
- **Trying the receiver's second guesses against the tag is dead.** The true
  word is the runner-up (in the true context) for only 14-18% of the wrong
  words. Swapping up to 3 of the 24 least-sure words fixes at most 9% of
  failed 32-word blocks.

**Design 1, "ask" (the sprint plan's design).** The receiver asks for its
least-sure words, twice as many each round; each asked word gets one more
hash bit. Each 32-word block's check tag goes either forward (24 bits per
block) or backward: the receiver sends the tag, and the sender replies with
1 bit. On paper (forward bits, best to worst case; PPMd 38,627 B):

| bits | block | sender's bits | vs PPMd | receiver's bits | round trips / block |
|---|---|---|---|---|---|
| 6 | 32 | 32.5 - 39.7 KB | -16% to +3% | 21.8 KB | 6.0 |
| 8 | 32 | 36.7 - 38.9 KB | -5% to +1% | 12.3 KB | 3.0 |

The spread comes from words asked that were already right. A smoke test on
3 KB (8 bits) landed at the bad end: 657 of 735 answer bits went to words
that were already right. One confidently wrong word keeps its block going
through 9-11 rounds, with every word getting a bit in each.

**Design 2, "mask" (new).** Instead, the receiver sends back its guess for
each open word as 12 check bits (the guess's next hash bits), plus its margin
class (20 classes). The sender, still with no model, codes which guesses are
wrong, using adaptive counts per class. Both ends learn the same counts.
Words confirmed right are fixed. A wrong guess is ruled out, and the receiver
decodes the block again with the true text around it. From a word's second
wrong guess on, the sender adds one more hash bit, so long searches end
quickly. A tag of the receiver's best row, plus a 1-bit ACK, ends each block
and catches false "right"s (expected well under 1 word per book). On paper,
whole alice29 (`lab/mask_estimate.py`):

| bits | mask | corrections | sender's bits | vs PPMd | receiver's bits |
|---|---|---|---|---|---|
| 6 | 1,699 B | 1,435 B | 32.2 KB | -17% | ~40 KB + tags |
| 8 | 760 B | 467 B | 36.4 KB | -6% | ~40 KB + tags |

So it reaches design 1's best case in about 2 round trips for most blocks,
paid for with a larger back channel (12 check bits + a class for every word).
On the same 3 KB smoke test the feedback cost 289 bits forward (36 B),
against about 770 bits (96 B) for design 1. Both came out byte-exact.

**Confirmed on the GPU**: the first 40,000 B of alice29 (7,120 words, 6,787
hashed), 6 bits, 32-word blocks, both byte-exact. On this slice the side
channel is 2,784 B and the hash 5,090 B. PPMd on the slice is 12,072 B (a
short file gives PPM less to learn from: 2.41 bits/byte against 2.03 on the
whole book).

| design | feedback forward | total forward | vs PPMd | back | round trips / block | paper said |
|---|---|---|---|---|---|---|
| 1, ask | 1,996 B | 9,870 B | -18% | 5,119 B | 4.5 (up to 13) | answers 705 - 2,656 B |
| 2, mask | 697 B | **8,570 B** | **-29%** | 19,400 B | 2.7 (up to 10) | mask + corrections 806 B |

- Design 1 landed in the worse half of its range: 12,956 of its 14,746
  answer bits went to words that were already right.
- Design 2 did better than its paper estimate. The estimate took its errors
  from a single pass over the whole file, where errors carry from one block
  into the next. In the protocol, every block starts from the true text.
- Design 2's feedback, forward: mask 513 B, flags 83 B, extra hash bits
  100 B. 1,702 wrong guesses were ruled out. No false "right"s and no
  false accepts.
- Design 2's back channel: 15.1 KB of check bits and tags, plus 4.3 KB of
  margin classes. Back bits are the price of the forward saving.

**Whole alice29, design 2, 6 bits: 31,819 B lossless (1.674 bits/byte),
-17.6% vs PPMd, with a sender that runs no model.** Byte-exact. Feedback
forward 2,782 B (mask 2,027, flags 313, extra hash bits 442), against 3,134 B
on paper. Back 73,350 B: tags and check bits 57.3 KB, margin classes 16.0 KB.
2.84 round trips per 32-word block on average: 100 blocks needed none, 129
needed one, and 10 needed 9-10. 7,131 wrong guesses were ruled out, with no
false "right"s and no false accepts. It took 40 minutes, sharing the GPU.

| method (alice29, 152,089 B) | size | bits/byte |
|---|---|---|
| gzip -9 | 54,170 B | 2.849 |
| xz -9e | 48,528 B | 2.553 |
| bzip2 -9 | 43,202 B | 2.272 |
| PPMd (order 8) | 38,627 B | 2.032 |
| hash-only 10 bits, lossy (98.0% right), no feedback | 41,368 B | 2.176 |
| hash-only 6 bits + feedback (design 2), lossless | 31,819 B | 1.674 |
| hash-only 5 bits + feedback (design 2), lossless | 30,466 B | 1.603 |
| **hash-only 4 bits + feedback (design 2), lossless** | **29,578 B** | **1.556** |
| SmolLM2-135M at both ends | 17,568 B | 0.924 |

The whole book at 6, 5 and 4 bits (design 2, all byte-exact, two runs
sharing the GPU):

| bits | total forward | vs PPMd | hash | feedback forward | back | decodes / block (max) | minutes |
|---|---|---|---|---|---|---|---|
| 6 | 31,819 B | -17.6% | 18,497 B | 2,782 B | 73,350 B | 3.8 (11) | 40 |
| 5 | 30,466 B | -21.1% | 15,414 B | 4,512 B | 88,514 B | 4.8 (12) | 55 |
| 4 | **29,578 B** | **-23.4%** | 12,332 B | 6,707 B | 108,816 B | 5.8 (13) | 79 |

False "right"s: 5 at 5 bits (3.2 expected from 13,010 wrong guesses at 12
check bits) and 6 at 4 bits (5.4 expected from 21,944). The tag caught each
one, and its block was redone with 32 check bits, so the output stays exact.
At 4 bits, the 29.6 KB forward is about 5 KB above the floor of ~24 KB (the
model's own cost of the words plus the side channel).

**Fewer hash bits keep paying, down to about 4** (design 2, the 40 KB slice,
all byte-exact):

| bits | hash | feedback forward | total forward | back | decodes / block | minutes |
|---|---|---|---|---|---|---|
| 6 | 5,090 B | 697 B | 8,570 B | 19,400 B | 3.6 | 11 |
| 5 | 4,242 B | 1,171 B | 8,197 B | 23,418 B | 4.5 | 15 |
| 4 | 3,394 B | 1,790 B | 7,968 B | 29,143 B | 5.5 | 21 |
| 3 | 2,545 B | 2,579 B | **7,909 B** | 37,430 B | 6.5 | 33 |

Each bit fewer saves 848 B of hash; the feedback grows by 474 B, then 619 B,
then 789 B. So the curve is flat at 3-4 bits (3 bits is only 0.7% better
than 4). Below that, the extra round trips, back bits and time cost more than
the bytes saved. The receiver slows down as buckets grow (3 bits: ~5,800
words per bucket).

### book1 with design 2 (overnight Nov 26-27)

Whole Calgary book1, SmolLM2-135M, names every time, beam 4, 32-word blocks,
12 check bits (`results/v2/book1/`). Both runs are byte-exact.

| method (book1, 768,771 B) | size | bits/byte |
|---|---|---|
| PPMd var. I, order 6 (best classic) | 209,456 B | 2.180 |
| hash-only 10 bits, lossy (93.81% right), no feedback | 216,374 B | 2.252 |
| hash-only 5 bits + feedback (design 2), lossless | 179,154 B | 1.864 |
| **hash-only 4 bits + feedback (design 2), lossless** | **177,027 B** | **1.842** |
| hash + rank, the sender runs the model, 4 bits (day 1, names not sent in full) | 172,715 B | 1.797 |
| SmolLM2-135M at both ends | 125,285 B | 1.304 |

| bits | total forward | vs PPMd | paper said | hash | feedback forward | back | decodes / block (max) | hours |
|---|---|---|---|---|---|---|---|---|
| 5 | 179,154 B | -14.5% | ~181 KB | 79,709 B | 42,489 B | 648,783 B | 7.1 (19) | 5.8 |
| 4 | **177,027 B** | **-15.5%** | ~177 KB | 63,767 B | 56,303 B | 795,980 B | 8.1 (20) | 6.8 |

- **The paper estimate held**: right on at 4 bits, and 2 KB better than paper
  at 5 bits. Same reason as on Alice: in the protocol, every block starts
  from the true text.
- **Less gain than on Alice (-15.5% against -23.4%)**, because the model is
  wrong more often here. At 4 bits the feedback costs 3.53 bits per hashed
  word (Alice: 2.18): mask 36,116 B, extra hash bits 18,057 B, flags 2,131 B.
  The side channel is 56,957 B (layer A 34,444, spellings 10,900, names
  7,504, layout 4,103), 32% of the forward bits.
- **4 bits is the end of the curve on book1.** Going from 5 to 4 saves only
  2.1 KB (1.2%; Alice 2.9%). The hash shrinks by 15.9 KB, but the feedback
  grows by 13.8 KB. 3 bits would likely lose here.
- **A sender with no model now comes within 2.5% of day 1's sender that runs
  the model** (172,715 B at 4 bits). That run didn't send names in full, so
  the comparison is only roughly fair.
- **False "right"s**: 26 at 5 bits (36 expected from 148,801 wrong guesses at
  12 check bits) and 32 at 4 bits (53 expected from 216,500). The tag caught
  every one. There were no false accepts.
- **Back channel**: 3.6x the forward bits at 5 bits and 4.5x at 4 bits. Margin
  classes are 138 KB and 169 KB of it. Only 9 blocks (5 bits) and 1 block
  (4 bits) of the 4,334 were right on the first decode.
- Time: 5.8 and 6.8 hours, two runs sharing the GPU (the 4-bit run had it
  to itself for its last hour).

### Where the forward bits go (Alice, 6 bits, design 2 on paper)

| part | bytes | share |
|---|---|---|
| hash, 6 bits x 24,663 words | 18,497 | 57% |
| side channel (layer A + names + spelling + layout) | 10,539 | 33% |
| feedback (mask + corrections) | 3,134 | 10% |

Layer A alone is 7,584 B. Of that, 4,348 B is punctuation, at 4.2 bits per
mark (8,306 marks); the model codes the same marks at about 2.6 bits.
Capitalized words cost 4.0 bits each (950 B) and lowercase words 0.5 bits
(1,474 B). The floor for this model is its own cost of the words (13.7 KB for
the hashed ones) plus the side channel: about 24 KB. Below 6 bits the hash
keeps shrinking (4 bits: 12.3 KB) while the mask and corrections grow. That
is not measured yet, and the receiver slows down as buckets grow (n=6:
~730 words per bucket, 41 ms per word).

### Open decisions (for the user)

1. **Does the back channel count? Decided (Nov 27).** The headline stays the
   sender's (forward) bits, as in distributed video coding, where a weak
   encoder's decoder asks for more bits over a feedback channel. Every table
   also shows the back bits, the round trips and the two-way total.
   - The report states the limit plainly: if back bits cost as much as
     forward bits, design 2 loses. Alice at 4 bits comes to 29.6 + 108.8 =
     138 KB, against PPMd's 38.6 KB. On book1 the back channel is 4.5x the
     forward bits (796 KB).
   - The method suits links where the sender's transmission is the expensive
     part. It doesn't suit links with a scarce downlink, such as LoRa, where
     Samoilenko's version also lost.
   - Design 1 needs fewer back bits (5.1 against 19.4 KB on the slice), but
     more forward bits and more round trips.
   - The two parked back-channel ideas (below) go in as future work.
2. **Headline bits: 4. Decided (Nov 27).** It gives the fewest forward bits
   on both books (Alice -23.4%, book1 -15.5% vs PPMd), so it matches the
   metric.
   - The report also shows the 3-6 bit curve. 5 bits is 1.0-2.3 points
     worse, but 15-30% faster, with about 20% fewer back bits.
   - The one chart plots forward bits against back bits, one point per bits
     setting, with PPMd as a line.
3. **Commit**: the day-2 code and the Alice results went in as 11ffe12. The
   book1 design-2 results, this section and the GPU memory fix went in with
   the next commit (Nov 27). Nothing is pushed.
4. **Day 3 (step 3, sweeps)**: book1 is done (above). Larger models
   (SmolLM2-360M, Qwen2.5-0.5B) cut errors, and so the feedback, but each
   word costs more time. Book1 already takes 6-7 hours at 4-5 bits with the
   135M model, so model sweeps fit only on Alice or the 40 KB slice.
   - GPU memory (Nov 27): `feedback.py` and `wordhash.py` now turn on
     PyTorch's expandable segments. With them, a 135M run takes about
     1.2 GB instead of 3.6 GB, with identical bits and speed. The old
     default held 3.4 GB of cache for a 0.9 GB peak, and two runs filled the
     8 GB card overnight.
   - Two runs sharing the GPU each lose only about 5% speed, so 3-4 runs can
     run in parallel overnight (add `--budget-mb 400` for 4). That makes
     wider sweeps possible.

Ways to shrink design 2's back channel (parked, estimated only roughly):
- Skip the check on words with a large margin: the receiver treats them as
  right, and the block tag catches the rare miss. Most words have a large
  margin, so this could cut the check bits by more than half.
- Use 8 check bits instead of 12. False "right"s go up 16x (to about 86 on
  Alice at 4 bits), each costing a redone block, but the check bits drop
  by a third.

## Day 3 (Fri Nov 27 - Sat Nov 28): the model sweep

Forced passes only (the true text so far, no beams), names not sent in full,
one run per model (`results/v1/`, Nov 27).

### Alice is memorized

| receiver | params | LM at both ends | top pick right at 4 / 10 bits |
|---|---|---|---|
| GPT-2 | 124M | 22,136 B (1.16) | 70.5 / 95.9% |
| SmolLM2-135M | 135M | 17,568 B (0.92) | 74.0 / 97.0% |
| Qwen2.5-0.5B | 494M | 17,052 B (0.90) | 75.3 / 97.1% |
| SmolLM2-360M | 362M | 15,403 B (0.81) | 78.4 / 97.9% |
| Qwen2.5-1.5B | 1,544M | 13,281 B (0.70) | 82.4 / 98.4% |
| SmolLM2-1.7B | 1,711M | 5,320 B (0.28) | 94.8 / 99.4% |

SmolLM2-1.7B codes Alice at 0.28 bits/byte, a quarter of ts_zip's 1.14: it
has largely memorized the book. So Alice can't rank receivers, and the sweep
moved to book1.

### book1, first 150,000 B

The first 150 KB of book1 (26,916 words) keeps each forced pass to 8-20
minutes. SmolLM2-1.7B was not run.

| receiver | params | LM at both ends | vs 135M | top pick right at 4 / 10 bits |
|---|---|---|---|---|
| GPT-2 | 124M | 28,410 B (1.52) | +13.5% | 57.0 / 89.6% |
| SmolLM2-135M | 135M | 25,038 B (1.34) | | 60.3 / 91.3% |
| Qwen2.5-0.5B | 494M | 24,457 B (1.30) | -2.3% | 60.6 / 91.3% |
| SmolLM2-360M | 362M | 23,326 B (1.24) | -6.8% | 63.2 / 92.5% |
| Qwen2.5-1.5B | 1,544M | 21,888 B (1.17) | -12.6% | 65.2 / 93.2% |

Qwen2.5-0.5B, with 3.7x the parameters, is no better than SmolLM2-135M at
picking from a bucket.

### Design 2 with a bigger receiver, on paper (Nov 28)

`lab/model_estimate.py` (CPU, 9 s) prices design 2 from a forced pass alone.
For each hashed word (names every time), it replays the protocol in the true
context: the candidates the model ranks above the true word come up as
guesses in random order, and from the second wrong guess on, each one adds a
hash bit. The real protocol decodes a whole block at once, so a wrong word
can spoil the next ones. The five real SmolLM2-135M runs make 0.91-1.27x the
proxy's wrong guesses, more when the model is wrong more often. The script
calibrates on them (factors interpolated between the two book1 runs) and
applies the result to the other models. As a check, the 135M estimate on the
slice is 3.61 feedback bits per hashed word, against 3.53 measured on the
whole book.

book1, first 150 KB, 4 bits, 32-word blocks. The side channel (12,198 B) and
the hash (12,490 B) are the same for every receiver.

| receiver | wrong guesses | feedback forward | total forward | vs 135M | back (approx.) |
|---|---|---|---|---|---|
| GPT-2 | 50,244 | 12,311 B | 36,999 B | +2.9% | 175 KB |
| SmolLM2-135M | 43,878 | 11,261 B | 35,948 B | | 160 KB |
| Qwen2.5-0.5B | 43,906 | 11,276 B | 35,964 B | +0.0% | 160 KB |
| SmolLM2-360M | 38,293 | 10,208 B | 34,895 B | -2.9% | 146 KB |
| Qwen2.5-1.5B | 34,603 | 9,467 B | 34,155 B | -5.0% | 136 KB |

- **A bigger receiver buys little.** Qwen2.5-1.5B, 11x the parameters, cuts
  the feedback by 16% but the total by only 5%. A sender with no model fixes
  the hash (35% of the forward bits) and the side channel (34%). The
  receiver's model can only shrink the feedback (31%).
- It cuts the back channel a little more: -9% (360M) and -15% (1.5B), since
  there are fewer wrong guesses to check.
- At 5 bits the gaps are smaller: -2.0% (360M), -3.0% (1.5B).
- PPMd does worse on a 150 KB slice (2.47 bits/byte, against 2.18 on the
  whole book), so the slice flatters every receiver against PPMd (135M:
  -22.5% here, -15.5% on the whole book). Compare the rows with each other.
- Limits: one calibration for every model (a better model may spoil fewer
  neighbours, which would lower its factor). Speed is not estimated, and
  bigger models are slower per word. Not confirmed on the GPU.

### From the Nov 27 session, reported in chat only (audit, Nov 28)

- **An earlier estimate agrees.** On Nov 27 a first paper estimate (its
  script wasn't saved) put book1's feedback vs SmolLM2-135M at +11% (GPT-2),
  -9% (360M), 0% (Qwen 0.5B) and -14% (Qwen 1.5B). `lab/model_estimate.py`
  gives +9%, -9%, 0% and -16%. Its Alice numbers (sender's total at 4 bits,
  135M measured at 29.6 KB): GPT-2 ~30.7 KB, Qwen 0.5B ~29.4, 360M ~28.4,
  Qwen 1.5B ~27.4, SmolLM2-1.7B ~24.6 (-36% vs PPMd, from memorization).
- **Forced-pass times on Alice**: GPT-2 272 s, SmolLM2-360M 666 s, Qwen
  0.5B 621 s, Qwen 1.5B 959 s, SmolLM2-1.7B 913 s. The 135M pass (733 s) is
  from Nov 25, on older code, so the bigger models cost about 1.3x per pass,
  not more.
- **Peak GPU memory, forced pass**: 360M 1.5 GB, Qwen 1.5B 3.8 GB, SmolLM2-1.7B
  4.5 GB. A 4-beam protocol run with the 1.7B would need about 6 GB, which
  the card can't hold next to the desktop. Qwen 1.5B keeps less per token in
  context and should fit in about 4 GB.
- **Planned that day, never run**: SmolLM2-1.7B on book1's first 150 KB
  (the memorization check: near 1.1-1.2 bits/byte would mean real modeling),
  and a full design-2 run on all of book1 with Qwen 1.5B (6-9 hours).

## Day 4 (Sat Nov 28): write-up

- `README.md` rewritten around the lossless results (it was still day 1's),
  `REPORT.md` is the short report framed as a follow-up to Samoilenko 2026,
  and `chart.py` draws the one chart (`results/forward-back.svg`: forward
  bits against back bits, one point per hash size, PPMd as a dashed line per
  book; it follows the viewer's light or dark setting).
- Measured check of the receiver-size estimate: design 2 at 4 bits on
  book1's first 150,000 B, SmolLM2-135M and SmolLM2-360M side by side
  (`results/v2/book1/*.mask-n4-150k.json`, 120 and 122 min sharing the GPU).
  Both byte-exact.

  | | SmolLM2-135M | SmolLM2-360M | 360M vs 135M | estimate (360M vs 135M) |
  |---|---|---|---|---|
  | Sender's bits | 36,011 B (1.921) | 35,311 B (1.883) | -1.9% | 34,895 B (-2.9%) |
  | Feedback (mask, flags, extra hash bits) | 11,324 B | 10,623 B | -6.2% | 10,208 B (-9.4%) |
  | Wrong guesses | 43,888 | 40,290 | -8.2% | |
  | Sent back | 158,385 B (4.40x) | 151,623 B (4.29x) | -4.3% | ~146 KB (-8.7%) |
  | Decodes per block | 8.19 | 7.89 | -3.7% | |
  | False "right"s (expected W/4096) | 4 (10.7) | 9 (9.8) | | |

  Side channel 12,198 B and hash 12,490 B, the same for both. PPMd on the
  slice is 46,383 B, so both beat it by 22-24% (more than the whole book's
  15.5%: PPMd improves with more text, and the slice is the start).
  The estimate got the 135M right (35,948 B predicted, 36,011 B measured,
  +0.2%, so the slice transfers from the whole-book calibration), but it
  overstated the larger receiver's gain: -2.9% predicted, -1.9% measured; the
  feedback fell 6% instead of 9%. The mask fell less than the wrong guesses
  (-4.3% against -8.2%) because the mask entropy per check rises as the
  wrong share falls. Read the Qwen2.5-1.5B estimate (-5.0%) as an upper
  bound; scaled the same way it is about -3%.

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
