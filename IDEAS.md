# Ideas from the brainstorming session

Written only by the brainstorming session (the user discusses ideas there).
The working session reads it but doesn't edit it, so the two never write the
same file. Nothing here is a task until the user picks it.

## 2026-11-25

### 1. Name glossary
Names cause the biggest share of errors: in the feasibility run, "alice"
caused ~40% of the hash-only errors at 10 bits (16 times in 1,500 tokens).
It *is* in the dictionary, but the model gives it a low probability until it
has seen it once.
- Send a short glossary once at the start ("names: alice") and put it in the
  receiver model's context, so the model copies the name as it does after a
  correction. Spelling "alice" once is ~30 bits.
- The sender needs no model: a capitalized word mid-sentence is almost always
  a name (needs the case-preserving text).
- Rejected: a 1-bit "is a name" flag on every word (+1 bit x every word to help
  a few dozen). A reserved hash value as an escape is the alternative.
- Test: beam decode with vs without the glossary in context.

### 2. Block checks (verify each piece)
Split the text into blocks and send a t-bit hash of each block (between
blocks or at the end; same bits). The receiver:
1. knows which blocks are wrong, which makes targeted repair possible, and
2. can often repair a block without asking, by trying its next-best
   candidates (runner-up words at uncertain spots) until one matches the check.
Why it should beat more bits per word: per-word bits are wasted on words
the model is already sure of, while a block check gets used only where it's
needed. In theory, hashing the whole text at once needs the fewest bits but
can't be decoded; per-word + per-block is the practical middle.
- Block size: at ~3% word errors, ~62% of 16-word blocks and ~39% of 32-word
  blocks are already perfect. One wrong word in 16 means ~50 alternatives to
  try; two means ~1,000. Smaller blocks are easier to repair but cost more
  check bits per word.
- False pass per block ~ tries x 2^-t: with ~1,000 tries, 24 bits gives
  ~1/15,000 and 32 bits ~1/4,000,000.
- First design to test: 8 bits/word + a 24-bit check per 16 words
  = 9.5 bits/word, vs plain 10 bits/word (~97% right, errors not caught).
- Prior use: per-block CRC + resend in mobile networks (HARQ), per-piece hashes
  in BitTorrent, and one 32-bit check per message in Samoilenko 2026.

### 3. Uncertainty flags (the receiver asks as it goes)
The receiver's model knows where it's unsure. If it flags those words right
away ("word 37: send more bits"), the receiver's model decides where the bits
go and the sender never needs a model. That's how a model-free sender could
get close to arithmetic coding (1.6 KB vs 3.75 KB in the feasibility run).
- Beam search keeps both candidates alive while it waits, so decoding doesn't
  stall.
- Confidence isn't correctness: confidently wrong words slip through, so
  block checks (idea 2) stay as the safety net. Layers: per-word hash bits ->
  uncertainty flags -> block checks.
- Round trips: cheap on the internet, expensive on LoRa/satellite (that's
  why Samoilenko's scheme lost on airtime). Batch the flags per block.
- Measure for each confidence threshold: share of errors caught, share of
  words flagged needlessly, total bits in both directions, round trips.
  Needs the receiver's confidence (top-2 scores in the bucket) saved per word.
  `bits_table.py` doesn't store that yet.
- Close relative: distributed video coding decoders asked for more bits
  until decoding succeeded. Not found yet with an LM's per-word confidence on
  text; check during the write-up.

### 4. Hard text
- Truly random strings (keys, IDs) can't be compressed by anything: detect
  them with simple rules (digits, mixed case, no vowels) and send them raw
  with an escape.
- Numbers: code them as numbers, ~3.3 bits per digit instead of 8.
- The real weak spot: real words in an unpredictable order (lists, jargon,
  poetry). The model can't help, and the sender can't tell, so fixed bits give
  a run of errors there. Repair (ideas 2-3) makes it cost more bits instead of
  failing. Worth a test passage.

### Framing vs Samoilenko (arXiv 2611.09848), for the write-up
His: 2-byte chunks with chained hashes, short messages (28-49 B), one fixed
bit profile, all-or-nothing fallback, one model (Qwen2.5-0.5B), result
negative. New here: targeted repair (aimed at his failure cause), words +
dictionary vs chained byte chunks, long text, model-size sweep. Not new:
the core idea (his), per-word hashing (Douglas 2009), receivers asking for
more bits (distributed video coding). Option for later: run on his exact
benchmark (his 1,000 Taskmaster-1 messages: 192.8 bits/message vs PPM 174.4).

## Measured: how many bits each word needs (bits_table.py, 2026-11-25)

Same 3,000 normalized Alice tokens as the feasibility run. SmolLM2-135M.
GPT-2 is ~0.3-0.6 bits/word worse. Qwen2.5-0.5B is within ~0.1-0.2 of
SmolLM2 on every row (arithmetic coding 4.29, 1 bit + corrections 5.65,
97% at 10 bits fixed / 9.7 two-tier, 38% of words need 0 bits), so a 4x
bigger model buys almost nothing here.

| Scheme | Sender | Bits/word | Size | Words right |
|---|---|---|---|---|
| Fixed 8 / 10 / 13 bits | hash only | 8 / 10 / 13 | 3,000 / 3,750 / 4,875 B | 93.4 / 97.1 / 99.1% |
| Bits from word length (best rule) | hash only | 9.8 for 97%, 12.4 for 99% | | |
| Two tiers (top-K word list) | hash + small list | 9.8 for 97%, 11.9 for 99% | | |
| 1 bit + corrections | runs the model | 5.77 | 2,163 B | 100% |
| Ideal variable bits | runs the model | 6.11 | 2,290 B | 100% |
| Arithmetic coding | runs the model | 4.34 | 1,629 B | 100% |
| xz -9e / bzip2 -9 | - | 13.8 / 12.4 | 5,172 / 4,668 B | 100% |

- 35% of words need 0 bits: the model's first pick from all 47k words is
  right. The average need is 2.9 bits, but saying how many bits each word
  gets costs another 3.1.
- Sender-side rules (shorter hashes for short or common words) save only
  0.2-0.5 bits/word: short hashes make common words match almost
  everywhere, so they compete with everything.
- So the gains aren't in sender rules: only the receiver knows which words
  are easy. That's the measured case for idea 3 (uncertainty flags).

## Files from the brainstorming session
- `bits_table.py`: measures, for every word, every dictionary word the model
  ranks above it, then prices fixed and variable bit schemes.
  `--analyze results/bits_<model>.json` prints the tables.
- `results/bits_*.json`: its raw data (3-5 MB each; probably not worth
  committing).
