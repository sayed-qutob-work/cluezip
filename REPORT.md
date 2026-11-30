# A lossless hash-only sender for long text

*Short report, 28 November 2026. A follow-up to Samoilenko (2026). All
numbers come from single runs; the lab notebook ([NOTES.md](NOTES.md)) has
the details, and `results/` has the raw data.*

## Summary

A sender with no language model sends a few bits of each word's hash; a
receiver with a small language model picks each word from its hash bucket and
settles its doubts over a return channel. On two whole books the scheme is
lossless and byte-exact, and the sender transmits 23.4% (Alice) and 15.5%
(book1) less than PPMd, the best classic compressor tested. The price is the
return channel: the receiver sends back 3.7-4.5x as many bits as it
receives. A larger receiver model helps little, because most of what the
sender transmits doesn't depend on the receiver: a receiver 2.7x larger
cut the sender's bits by 1.9%.

## 1. The question

Samoilenko (2026) asked how far a sender can go with no model at all: keyed
hash bits per 2-byte chunk, a Qwen2.5-0.5B receiver with beam search, a
32-bit check per message, and a full resend when it fails. On 1,000 short
messages (28-49 bytes) it lost to PPM order 1 (192.8 against 174.4 bits per
message), and it lost on airtime on every radio link tested, because each
failure costs a round trip and a fallback frame.

That leaves open the regime where a language model is strongest: **long
text**, where the receiver has a lot of context. This report asks:
1. With one hash per word from a shared dictionary, can a model-free sender
   beat classic compressors on whole books, losslessly?
2. What does it cost in bits sent back and in round trips?
3. How much does the receiver's model size matter?

## 2. Setup

- **Texts**: `alice29.txt` (152,089 B, Canterbury corpus) and `book1`
  (768,771 B, Calgary corpus; Hardy, *Far from the Madding Crowd*), coded to
  the exact bytes, markup and line breaks included.
- **Dictionary**: the 50,000 most frequent English words from OpenSubtitles
  (FrequencyWords). Words missing from it are spelled out once.
- **Receiver**: SmolLM2-135M, beam search with 4 beams, a context window of
  512-1,024 tokens, on an RTX 4060 Ti. The sweep adds GPT-2, SmolLM2-360M and
  -1.7B, and Qwen2.5-0.5B and -1.5B.
- **Baselines**: gzip, xz, bzip2, PPMd (pyppmd, best order), and the same
  model at both ends with arithmetic coding.
- **What counts**: the headline is the bits the sender transmits (forward),
  as in distributed video coding, where a weak encoder's decoder asks for
  more bits over a feedback channel. Every table also gives the bits sent
  back and the decodes per block.

## 3. Method

**Format.** Tokens are words (runs of letters) and symbols. One
arithmetic-coded stream carries three layers, coded without a model:
- *Shapes*: per token, the gap before it, a word's case and how it is sent,
  or the symbol itself (adaptive order-2 context model). The receiver decodes
  this first, so its model sees the real case and punctuation.
- *Words*: *n* bits of each word's SHA-256 hash. Unknown words are spelled
  once. Capitalized words that look like names (repeats, or not at the start
  of a sentence) are sent in full from an adaptive list of names, about 6
  bits for a repeat.
- *Layout*: spaces, line breaks and indentation, coded against the room left
  on the line.

**Receiver.** For each word, the model scores every dictionary word in the
bucket that its hash bits name (4 bits: about 3,000 candidates), with a
shared key-value cache, exact pruning (a candidate's first token bounds its
score) and all beams in one batch.

**Feedback ("design 2").** The text goes in 32-word blocks. Each round, the
receiver decodes the block and sends back a 24-bit check of its best reading,
plus, for every word not yet confirmed, 12 more hash bits of its guess and a
class for its margin (how far the guess beat the runner-up). The sender
compares those bits with the true words and codes a right/wrong mask with
adaptive counts per margin class, which both ends keep in step. Right words
are fixed; wrong guesses are excluded; from a word's second wrong guess on,
the sender adds one more hash bit. The receiver decodes again, now with true
words around the open ones, until the block's check matches and the sender
answers with a 1-bit ACK. A wrong guess that passes its 12 check bits (a
false "right") shows up as a check mismatch with no open words, and its block
is redone with 32 check bits.

A first design ("design 1": the receiver asks for more hash bits of its
least sure words, doubling the count each round) was also built. On the
first 40 KB of Alice at 6 bits it sent 9,870 B forward, against 8,570 B for
design 2: most of its answer bits went to words that were already right. It
needs fewer bits back (5.1 against 19.4 KB).

The sender never runs a model, so the two ends don't need bit-identical
floating point, unlike any scheme with the model at both ends.

## 4. Results

### 4.1 Lossless, whole books (4 hash bits)

| Method | alice29 | book1 |
|---|---|---|
| bzip2 -9 | 43,202 B (2.27 bits/byte) | 232,598 B (2.42) |
| PPMd var. I, best order | 38,627 B (2.03) | 209,456 B (2.18) |
| **Hash-only sender + feedback (sender's bits)** | **29,578 B (1.56), -23.4%** | **177,027 B (1.84), -15.5%** |
| Bits sent back | 108,816 B | 795,980 B |
| Sender runs the model too, hash + rank, no names (reference) | 28,461 B | 172,715 B |
| The model at both ends, arithmetic coding | 17,568 B (0.92) | 125,285 B (1.30) |

Both runs are byte-exact. On book1, the sender with no model comes within
2.5% of a sender that runs the model and sends each word's rank in its
bucket (that reference run didn't send names in full, so the comparison is
rough). The false "right"s were as rare as 12 check bits predict (Alice 6,
expected 5.4; book1 32, expected 53), and the block check caught every one.

Where the sender's bits go, at 4 bits:

| Part | alice29 | book1 |
|---|---|---|
| Hash (4 bits per hashed word) | 12,331 B (42%) | 63,767 B (36%) |
| Feedback (mask, flags, extra hash bits) | 6,708 B (23%) | 56,303 B (32%) |
| Side channel (shapes, names, spellings, layout) | 10,539 B (36%) | 56,957 B (32%) |

### 4.2 Hash bits

![The sender's bits against the bits sent back](results/forward-back.svg)

Fewer hash bits keep paying down to about 4. On the first 40 KB of Alice,
each bit fewer saves 848 B of hash while the feedback grows by 474 B (6 to 5
bits), 619 B (5 to 4) and 789 B (4 to 3), so 3 bits is only 0.7% better than
4 and slower. On book1, 4 bits beats 5 by only 1.2%. Fewer hash bits mean
more back bits and more decodes: on Alice, 4 bits needs 5.8 decodes per block
and 79 minutes, against 3.8 and 40 minutes at 6 bits.

### 4.3 The return channel

At 4 bits the receiver sends back 3.7x (Alice) and 4.5x (book1) the forward
bits: 12 check bits for every guess and every confirmation, a margin class
for each, and a 24-bit check per decode. If bits back cost as much as bits
forward, the scheme loses: Alice at 4 bits is 138 KB both ways, against
PPMd's 38.6 KB. So it fits links where the sender's transmissions are the
expensive part and the link back to it is cheap and plentiful. It doesn't
fit links with a scarce downlink, such as LoRa or satellite messengers,
where Samoilenko's scheme also lost.

### 4.4 Without feedback, and names

Without feedback (hash only, 10 bits, lossy), the receiver gets 98.0% of
Alice's hashed words right and 93.8% of book1's. The errors repeat: a
receiver that guessed a character's name wrong copies its own mistake
(book1: Oak became "Tanner" 181 times). Sending a name in full only on its
first appearance helped on Alice (15% fewer errors) but barely on book1
(91.85% to 92.03%): the model copies a name well while it is in its window, and is wrong
76% of the time once the name was last seen more than 3,000 words back.
Sending names in full every time costs less than hashing them and removed
names from the error list (book1: 93.81%, and 0.8% smaller).

### 4.5 Receiver size

Forced passes (true text so far) on the first 150 KB of book1:

| Receiver | Parameters | Model at both ends | Top pick right at 4 bits | Design 2, sender's bits vs 135M (on paper) |
|---|---|---|---|---|
| GPT-2 | 124M | 28,410 B (1.52) | 57.0% | +2.9% |
| SmolLM2-135M | 135M | 25,038 B (1.34) | 60.3% | |
| Qwen2.5-0.5B | 494M | 24,457 B (1.30) | 60.6% | +0.0% |
| SmolLM2-360M | 362M | 23,326 B (1.24) | 63.2% | -2.9% |
| Qwen2.5-1.5B | 1,544M | 21,888 B (1.17) | 65.2% | -5.0% |

The estimate replays the protocol word by word from each forced pass,
calibrated on the five real SmolLM2-135M runs (`lab/model_estimate.py`). On
paper, an 11x larger receiver cuts the feedback by about 16% but the
sender's total by only 5%, because the hash and the side channel, two thirds
of the forward bits, are fixed by the sender.

To check it, both SmolLM2 receivers ran design 2 on the same slice at
4 bits (both byte-exact):

| | SmolLM2-135M | SmolLM2-360M | Change | Estimated change |
|---|---|---|---|---|
| Sender's bits | 36,011 B (1.92) | 35,311 B (1.88) | -1.9% | -2.9% |
| Feedback | 11,324 B | 10,623 B | -6.2% | -9.4% |
| Wrong guesses | 43,888 | 40,290 | -8.2% | |
| Bits sent back | 158,385 B | 151,623 B | -4.3% | -8.7% |
| Decodes per block | 8.2 | 7.9 | -3.7% | |

The estimate got the 135M itself right (35,948 B against 36,011 B) but
overstated what the larger receiver gains, so the Qwen2.5-1.5B figure is
best read as an upper bound. (Both runs beat PPMd on the slice, 46,383 B, by
22-24%; PPMd does better on the whole book, so the whole-book margin is
smaller.)

On Alice the sweep measures memory more than modeling: SmolLM2-1.7B codes
Alice at 0.28 bits/byte, a quarter of ts_zip's 1.14. Every model-based
number on Alice is flattered for that reason; book1 is the fairer test.

## 5. Compared with Samoilenko (2026)

| | Samoilenko (2026) | This report |
|---|---|---|
| Texts | 1,000 messages of 28-49 B | Two books, 152 KB and 769 KB |
| Sender | Keyed hash bits per 2-byte chunk | Hash bits per word from a 50,000-word dictionary, plus a model-free side channel |
| Receiver | Qwen2.5-0.5B, beam 64 | SmolLM2-135M, beam 4 (sweep: 124M-1.7B) |
| On failure | Resend the whole message | Mark wrong guesses per word, add hash bits where needed |
| vs a classic compressor | Loses to PPM order 1 (+10.6%) | Beats PPMd (-15.5% to -23.4%), sender's bits |
| Return channel | A NACK per failed message | 3.7-4.5x the forward bits |

The results agree where they overlap: the return channel decides whether a
hash-only sender is worth it. What changes with long text is the forward
side, where the receiver's context pays for the bits the sender doesn't
send.

## 6. Limits

- Two books, one run each. Beam search is chaotic at low bit counts (fp16
  rounding moves whole-book accuracies by about 0.1 point), though every
  lossless result is byte-exact.
- Contamination: both books are online and Alice is memorized by larger
  models.
- Slow: 4-8 decodes of every block; book1 takes about 7 hours.
- The dictionary comes from subtitles, so book1 spells out 2,813 words
  (10.9 KB); 314 of them are fragments of words broken across lines.
- Receiver size is measured only for SmolLM2-360M, on the first 150 KB of
  book1; the larger receivers are estimates, and the estimate overstated
  the 360M's gain (2.9% predicted, 1.9% measured).

## 7. Next steps

- **Shrink the return channel**: skip the check on words with a large margin
  (most words), letting the block check catch the rare miss; or use 8 check
  bits instead of 12.
- **Let the receiver predict punctuation and case**, and ask only for its
  mistakes: the shapes layer is a fifth (book1) to a quarter (Alice) of the
  sender's bits.
- A dictionary built from books, and joining words broken across lines.
- More texts, less famous ones, and measured runs with larger receivers.

## References

- M. Samoilenko, *How far does a hash-only sender go?*, arXiv:2611.09848, 2026.
- B. Girod, A. Aaron, S. Rane and D. Rebollo-Monedero, *Distributed video
  coding*, Proceedings of the IEEE 93(1), 2005.
- D. Slepian and J. Wolf, *Noiseless coding of correlated information
  sources*, IEEE Transactions on Information Theory 19(4), 1973.
- F. Bellard, ts_zip, https://bellard.org/ts_zip/.
