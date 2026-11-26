#!/usr/bin/env python3
"""Lossless text <-> words + side channel, with one arithmetic coder.

A file is split into tokens: words (runs of ASCII letters) and symbols (any
other non-space character, or a clitic such as 's or 't after a word).
Between tokens is a gap of whitespace. The sender codes three layers, in
this order, into one arithmetic-coded stream:

  A  shape, one symbol per token: the gap class before it (none / soft /
     paragraph) and its kind. For a word: its case, and whether it is in the
     dictionary. For a symbol: the symbol itself. Coded by a small adaptive
     PPM model over shapes only, so the receiver decodes all of A first.
  W  the words. In-dictionary words are sent by a word coder (hash bits,
     plus a rank if the sender runs the model); the rest are spelled out
     and then added to the dictionary at both ends.
  C  layout: how each soft or paragraph gap is written (one space, two,
     a line break, indentation) and the letter case of mixed-case words.
     Its contexts use line widths, so it needs the words and comes last.

The language model at the receiver reads a "view" of the text built from
A and W alone: soft gaps as one space, paragraph gaps as a blank line.

Usage (round trip with model-free word coders, prints the layer sizes):
  python -I textcodec.py --dict data/en_50k.txt data/canterbury/alice29.txt
"""
import argparse
import hashlib
import math
import re
from collections import Counter

WS = " \t\n\r\x0b\x0c"
TOKEN_RE = re.compile(
    r"[A-Za-z]+"
    r"|(?<=[A-Za-z])'(?:[sStTmMdD]|[rR][eE]|[lL][lL]|[vV][eE])(?![A-Za-z])"
    r"|[^A-Za-z \t\n\r\x0b\x0c]")


# ---------------------------------------------------- arithmetic coder ----
# Witten-Neal-Cleary, 32-bit. Every call goes through symbol() or uniform(),
# which take the same arguments in the encoder and the decoder, so each
# layer is written once and runs both ways. `cost` adds up the ideal code
# length per tag, to report what each layer costs.

PREC = 32
TOP = (1 << PREC) - 1
HALF = 1 << (PREC - 1)
QTR = 1 << (PREC - 2)


class Encoder:
    decoding = False

    def __init__(self):
        self.low, self.high, self.pending = 0, TOP, 0
        self.out = []
        self.cost = Counter()

    def _code(self, cum, freq, tot, tag):
        assert 0 < freq and cum + freq <= tot <= 1 << 24
        self.cost[tag] += math.log2(tot / freq)
        r = self.high - self.low + 1
        self.high = self.low + r * (cum + freq) // tot - 1
        self.low += r * cum // tot
        while True:
            if self.high < HALF:
                self._bit(0)
            elif self.low >= HALF:
                self._bit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QTR and self.high < HALF + QTR:
                self.pending += 1
                self.low -= QTR
                self.high -= QTR
            else:
                return
            self.low <<= 1
            self.high = (self.high << 1) | 1

    def _bit(self, b):
        self.out.append(b)
        if self.pending:
            self.out.extend([b ^ 1] * self.pending)
            self.pending = 0

    def symbol(self, freqs, idx, tag):
        self._code(sum(freqs[:idx]), freqs[idx], sum(freqs), tag)
        return idx

    def uniform(self, x, tot, tag):
        self._code(x, 1, tot, tag)
        return x

    def finish(self):
        self.pending += 1
        self._bit(0 if self.low < QTR else 1)
        bits = self.out + [0] * (-len(self.out) % 8)
        return bytes(int("".join(map(str, bits[i:i + 8])), 2)
                     for i in range(0, len(bits), 8))


class Decoder:
    decoding = True

    def __init__(self, data):
        self.bits = [(b >> (7 - k)) & 1 for b in data for k in range(8)]
        self.pos = 0
        self.low, self.high, self.value = 0, TOP, 0
        for _ in range(PREC):
            self.value = (self.value << 1) | self._next()
        self.cost = Counter()

    def _next(self):
        b = self.bits[self.pos] if self.pos < len(self.bits) else 0
        self.pos += 1
        return b

    def _target(self, tot):
        return ((self.value - self.low + 1) * tot - 1) // (self.high - self.low + 1)

    def _consume(self, cum, freq, tot, tag):
        self.cost[tag] += math.log2(tot / freq)
        r = self.high - self.low + 1
        self.high = self.low + r * (cum + freq) // tot - 1
        self.low += r * cum // tot
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low -= HALF
                self.high -= HALF
                self.value -= HALF
            elif self.low >= QTR and self.high < HALF + QTR:
                self.low -= QTR
                self.high -= QTR
                self.value -= QTR
            else:
                return
            self.low <<= 1
            self.high = (self.high << 1) | 1
            self.value = (self.value << 1) | self._next()

    def symbol(self, freqs, idx, tag):
        tot = sum(freqs)
        t, cum = self._target(tot), 0
        for i, f in enumerate(freqs):
            if t < cum + f:
                self._consume(cum, f, tot, tag)
                return i
            cum += f
        raise ValueError("corrupt stream")

    def uniform(self, x, tot, tag):
        t = self._target(tot)
        self._consume(t, 1, tot, tag)
        return t


def code_bits(ac, x, n, tag):
    """An n-bit integer, uniform. x is ignored when decoding."""
    if n == 0:
        return 0
    if n > 16:
        hi = code_bits(ac, None if x is None else x >> 16, n - 16, tag)
        return (hi << 16) | code_bits(ac, None if x is None else x & 0xFFFF, 16, tag)
    return ac.uniform(x, 1 << n, tag)


def code_gamma(ac, x, tag):
    """An integer x >= 1 in Elias gamma code."""
    if ac.decoding:
        L = 0
        while ac.uniform(None, 2, tag) == 0:
            L += 1
        return (1 << L) | code_bits(ac, None, L, tag)
    L = x.bit_length() - 1
    for _ in range(L):
        ac.uniform(0, 2, tag)
    ac.uniform(1, 2, tag)
    code_bits(ac, x & ((1 << L) - 1), L, tag)
    return x


class PPM:
    """Adaptive PPM (method C, with exclusions) over any hashable symbols.
    `ctxs` lists the contexts from longest to shortest; a symbol never seen
    in any of them is coded by `raw`."""

    def __init__(self, raw, limit=1 << 13):
        self.t, self.n = {}, {}
        self.raw, self.limit = raw, limit

    def code(self, ac, ctxs, sym, tag):
        excl = set()
        for c in ctxs:
            t = self.t.get(c)
            if not t:
                continue
            syms = [s for s in t if s not in excl] if excl else list(t)
            if not syms:
                continue
            idx = None
            if not ac.decoding:
                idx = syms.index(sym) if (sym in t and sym not in excl) else len(syms)
            idx = ac.symbol([t[s] for s in syms] + [len(syms)], idx, tag)
            if idx < len(syms):
                sym = syms[idx]
                break
            excl.update(syms)
        else:
            sym = self.raw(ac, sym, tag)
        for c in ctxs:
            t = self.t.setdefault(c, {})
            t[sym] = t.get(sym, 0) + 1
            self.n[c] = self.n.get(c, 0) + 1
            if self.n[c] > self.limit:
                for s in t:
                    t[s] = (t[s] + 1) // 2
                self.n[c] = sum(t.values())
        return sym


# --------------------------------------------------------------- text ----

class Doc:
    def __init__(self, toks, gaps, final, crlf, width):
        self.toks, self.gaps, self.final = toks, gaps, final
        self.crlf, self.width = crlf, width


def split(data):
    text = data.decode("latin-1")
    crlf = "\n" in text and text.count("\r\n") == text.count("\n")
    if crlf:
        text = text.replace("\r\n", "\n")
    toks, gaps, pos = [], [], 0
    for m in TOKEN_RE.finditer(text):
        gaps.append(text[pos:m.start()])
        toks.append(m.group())
        pos = m.end()
    width = max(len(line) for line in text.split("\n"))
    return Doc(toks, gaps, text[pos:], crlf, width)


def join(doc):
    text = "".join(g + t for g, t in zip(doc.gaps, doc.toks)) + doc.final
    if doc.crlf:
        text = text.replace("\n", "\r\n")
    return text.encode("latin-1")


def is_word(tok):
    return "a" <= tok[0].lower() <= "z"


def word_case(w):
    if w.islower():
        return "l"
    if w.isupper():
        return "c" if len(w) == 1 else "u"
    if w[0].isupper() and w[1:].islower():
        return "c"
    return "m"


def apply_case(w, case):
    """w is lowercase. Mixed case shows as capitalized until layer C."""
    if case == "l":
        return w
    if case == "u":
        return w.upper()
    return w[:1].upper() + w[1:]


def gap_class(g):
    if g == "":
        return "n"
    return "p" if g.count("\n") >= 2 else "s"


# --------------------------------------------------------- dictionary ----

def h64(w):
    return int.from_bytes(hashlib.sha256(w.encode()).digest()[:8], "little")


def load_words(path, size):
    """Lowercase letter-only words from a 'word count' frequency list,
    most frequent first."""
    words, seen = [], set()
    for line in open(path, encoding="utf-8"):
        parts = line.split()
        if len(parts) != 2:
            continue
        w = parts[0].lower()
        if not re.fullmatch(r"[a-z]+", w) or w in seen:
            continue
        seen.add(w)
        words.append(w)
        if len(words) >= size:
            break
    return words


class Dictionary:
    """Words in frequency order, their hashes, and buckets per hash size.
    Spelled-out words are appended (the receiver learns them too)."""

    def __init__(self, words, hashes=None):
        self.words = list(words)
        self.h = dict(hashes) if hashes else {w: h64(w) for w in self.words}
        self.rank = {w: i for i, w in enumerate(self.words)}
        self.tables = {}

    def copy(self):
        return Dictionary(self.words, self.h)

    def __contains__(self, w):
        return w in self.h

    def add(self, w):
        self.h[w] = h64(w)
        self.rank[w] = len(self.words)
        self.words.append(w)
        for n, tab in self.tables.items():
            tab.setdefault(self.h[w] & ((1 << n) - 1), []).append(w)

    def bucket(self, hval, n):
        tab = self.tables.get(n)
        if tab is None:
            tab = self.tables[n] = {}
            for w in self.words:
                tab.setdefault(self.h[w] & ((1 << n) - 1), []).append(w)
        return tab.get(hval & ((1 << n) - 1), [])


# ------------------------------------------------------------ layer A ----

def starts_sentence(doc, i):
    """True if token i would be capitalized anyway: the start of the text,
    of a paragraph, of a quote or bracket, or after . ! ? or :."""
    if i == 0 or "\n\n" in doc.gaps[i]:
        return True
    prev = doc.toks[i - 1]
    if prev in "`\"([":
        return True
    j = i - 1
    while j >= 0 and doc.toks[j] in "'\")]":      # closing quotes after the stop
        j -= 1
    return j < 0 or doc.toks[j] in ".!?:"


def names_mode(names):
    """None (all words hashed), "first" or "all"; True means "first"."""
    return "first" if names is True else names or None


def shapes(doc, dic, names=None):
    """The layer-A symbol of every token: (gap class, kind).
    A word's kind is its case plus '*' (not in the dictionary: spelled out)
    or '!' (a name, sent in full). A name is a Capitalized word that appears
    where a sentence doesn't start. names="first": only its first appearance
    is sent in full (as its dictionary index), later ones are hashed.
    names="all": every later Capitalized appearance is sent too, even at a
    sentence start, as an index into the list of names so far (code_words).
    Other words are hashed."""
    names = names_mode(names)
    known, named, out = set(), set(), []
    for i, (g, t) in enumerate(zip(doc.gaps, doc.toks)):
        if is_word(t):
            w = t.lower()
            case = word_case(t)
            mark = ""
            if w not in dic and w not in known:
                known.add(w)
                mark = "*"
            elif names == "first" and (case == "c" and w in dic and w not in named
                                       and not starts_sentence(doc, i)):
                named.add(w)
                mark = "!"
            elif names == "all" and case == "c" and len(t) > 1 and (
                    w in named or not starts_sentence(doc, i)):
                named.add(w)
                mark = "!"
            kind = case + mark
        else:
            kind = "=" + t
        out.append((gap_class(g), kind))
    return out


WORD_KINDS = ["l", "c", "u", "m", "l*", "c*", "u*", "m*", "l!", "c!", "u!", "m!"]


def raw_shape(ac, sym, tag):
    gc = "nsp"[ac.uniform(None if ac.decoding else "nsp".index(sym[0]), 3, tag)]
    kind = None if ac.decoding else sym[1]
    if ac.decoding:
        typ = ac.uniform(None, 14, tag)
    else:
        typ = (WORD_KINDS.index(kind) if kind[0] != "=" else 12 if len(kind) == 2 else 13)
        ac.uniform(typ, 14, tag)
    if typ < 12:
        return gc, WORD_KINDS[typ]
    text = None if ac.decoding else kind[1:]
    L = 1 if typ == 12 else code_gamma(ac, None if text is None else len(text), tag)
    chars = [chr(code_bits(ac, None if text is None else ord(text[k]), 8, tag))
             for k in range(L)]
    return gc, "=" + "".join(chars)


def code_shapes(ac, A, N):
    """Layer A. Encoder: A given. Decoder: A is None, returns it."""
    m = PPM(raw_shape)
    p2 = p1 = ("^", "^")
    out = []
    for i in range(N):
        a = m.code(ac, [(p2, p1), (p1,), ()], None if A is None else A[i], "A")
        out.append(a)
        p2, p1 = p1, a
    return out


def word_positions(A):
    return [i for i, a in enumerate(A) if a[1][0] != "="]


def view_piece(i, a, word=None):
    """What the language model reads for token i: the gap as '', ' ' or a
    blank line, then the symbol, or the (lowercase) word in its case."""
    gc, kind = a
    gap = "" if (gc == "n" or i == 0) else (" " if gc == "s" else "\n\n")
    if kind[0] == "=":
        return gap + kind[1:]
    return gap + apply_case(word, kind[0])


# ------------------------------------------------------------ layer W ----

def raw_letter(ac, c, tag):
    return "abcdefghijklmnopqrstuvwxyz$"[ac.uniform(
        None if ac.decoding else "abcdefghijklmnopqrstuvwxyz$".index(c), 27, tag)]


class Speller:
    """Spells words not in the dictionary: order-2 adaptive letter model."""

    def __init__(self):
        self.m = PPM(raw_letter)

    def code(self, ac, word, tag="oov"):
        out, p2, p1, i = [], "^", "^", 0
        while True:
            c = None if ac.decoding else (word[i] if i < len(word) else "$")
            c = self.m.code(ac, [(p2, p1), (p1,), ()], c, tag)
            if c == "$":
                return "".join(out)
            out.append(c)
            p2, p1, i = p1, c, i + 1


class NameList:
    """names="all": a name is coded as its place in the list of names so
    far, by how often each has come up (PPM method C); a new name is an
    escape plus its dictionary index. No model, just counts."""

    def __init__(self):
        self.names, self.count, self.at = [], [], {}

    def code(self, ac, w, dic):
        j = None if w is None else self.at.get(w, len(self.names))
        if self.names:
            j = ac.symbol(self.count + [len(self.names)], j, "names")
        else:
            j = 0
        if j < len(self.names):
            self.count[j] += 1
            return self.names[j]
        w = dic.words[ac.uniform(None if w is None else dic.rank[w], len(dic.words), "names")]
        self.at[w] = len(self.names)
        self.names.append(w)
        self.count.append(1)
        return w


def code_words(ac, A, dic, fn, words=None, names=None):
    """Layer W. OOV words are spelled and added to `dic`; words marked '!'
    are sent in full (see shapes); every other word goes to
    fn(ac, k, i, word, dic) -> word (word is None when decoding), where k
    counts words and i is the token index."""
    sp, out = Speller(), []
    nl = NameList() if names_mode(names) == "all" else None
    for k, i in enumerate(word_positions(A)):
        w = None if ac.decoding else words[k]
        if A[i][1].endswith("*"):
            w = sp.code(ac, w)
            dic.add(w)
        elif A[i][1].endswith("!") and nl:
            w = nl.code(ac, w, dic)
        elif A[i][1].endswith("!"):
            w = dic.words[ac.uniform(None if w is None else dic.rank[w], len(dic.words), "names")]
        else:
            w = fn(ac, k, i, w, dic)
        out.append(w)
    return out


def raw_rank(ac, r, tag):
    return ac.uniform(r, 16, tag)


class HashCoder:
    """Word coder: n hash bits, then (if the sender can run the receiver's
    ranking) the true word's rank in its bucket, adaptively coded.
    rank_fn(k, i, w, cands) -> rank (encoder); pick_fn(k, i, cands, r) -> word
    (decoder). With send_rank=False this is the hash-only sender."""

    def __init__(self, n, rank_fn=None, pick_fn=None, send_rank=True):
        self.n, self.rank_fn, self.pick_fn, self.send = n, rank_fn, pick_fn, send_rank
        self.rm = PPM(raw_rank)

    def __call__(self, ac, k, i, w, dic):
        h = code_bits(ac, None if w is None else dic.h[w] & ((1 << self.n) - 1),
                      self.n, "hash")
        cands = dic.bucket(h, self.n)
        if not self.send:
            return w if w is not None else self.pick_fn(k, i, cands, 0)
        r = None if w is None else self.rank_fn(k, i, w, cands)
        s = self.rm.code(ac, [()], None if r is None else min(r, 15), "rank")
        if s == 15:
            s = 14 + code_gamma(ac, None if r is None else r - 14, "rank")
        return w if w is not None else self.pick_fn(k, i, cands, s)


def freq_rank(k, i, w, cands):
    return cands.index(w)            # buckets keep frequency order


def freq_pick(k, i, cands, r):
    return cands[r]


def plain_coder(ac, k, i, w, dic):
    """No hash, no model: the word's index in the dictionary."""
    return dic.words[ac.uniform(None if w is None else dic.rank[w], len(dic.words), "word")]


# ------------------------------------------------------------ layer C ----

def tclass(t):
    if t is None:
        return "^"
    c = t[0]
    if is_word(t) or len(t) > 1:
        return "w"
    if c in ".!?":
        return "E"
    if c in ",;:":
        return "P"
    if c in "'\")]>":
        return "Q"
    if c in "`([<":
        return "O"
    return "H" if c == "-" else "o"


def fit_bucket(slack):
    """Room left on the line if the next word follows after one space:
    exact up to 3, then in steps of 3, capped at 40."""
    if slack < 0:
        return "X"
    return slack if slack < 4 else 4 + min(slack - 4, 36) // 3


GAPCH = " \n\t"
GAP_RE = re.compile(r"( *)(\n*)( *)")


def raw_gap(ac, s, tag):
    """A gap never seen in its context: spaces, newlines, spaces as three
    counts, or any other whitespace character by character."""
    m = None if s is None else GAP_RE.fullmatch(s)
    if ac.uniform(None if s is None else int(m is None), 2, tag) == 0:
        a, b, c = [code_gamma(ac, None if m is None else len(g) + 1, tag) - 1
                   for g in (m.groups() if m else (None,) * 3)]
        return " " * a + "\n" * b + " " * c
    L = code_gamma(ac, None if s is None else len(s) + 1, tag) - 1
    out = []
    for k in range(L):
        c = None if s is None else s[k]
        j = ac.uniform(None if c is None else (GAPCH.index(c) if c in GAPCH else 3), 4, tag)
        out.append(GAPCH[j] if j < 3 else
                   chr(code_bits(ac, None if c is None else ord(c), 8, tag)))
    return "".join(out)


def code_layout(ac, toks, A, width, gaps=None, final=None):
    """Layer C. toks: the tokens (mixed-case words may be wrong-cased when
    decoding; only lengths are used until their masks are read).
    Returns (gaps, final, toks)."""
    N = len(toks)
    m = PPM(raw_gap)
    chunk, run = [0] * N, 0
    for i in range(N - 1, -1, -1):
        run = len(toks[i]) + (run if i + 1 < N and A[i + 1][0] == "n" else 0)
        chunk[i] = run
    out_gaps, out_toks, col = [], list(toks), 0
    for i in range(N):
        gc = A[i][0]
        g = ""
        if gc != "n":
            if i == 0:
                ctxs = [("B",)]
            elif gc == "s":
                fb = fit_bucket(width - (col + 1 + chunk[i]))
                p1, p2 = tclass(toks[i - 1]), tclass(toks[i - 2] if i > 1 else None)
                ctxs = [("s", p2, p1, fb), ("s", p1, fb), ("s", fb), ("s",)]
            else:
                ctxs = [("p", tclass(toks[i - 1])), ("p",)]
            g = m.code(ac, ctxs, None if gaps is None else gaps[i], "C")
        out_gaps.append(g)
        col = (len(g) - g.rindex("\n") - 1) if "\n" in g else col + len(g)
        col += len(toks[i])
        if A[i][1][0] == "m":
            t = toks[i]
            mask = [ac.uniform(None if gaps is None else int(ch.isupper()), 2, "C")
                    for ch in t]
            out_toks[i] = "".join(ch.upper() if u else ch.lower() for ch, u in zip(t, mask))
    final = m.code(ac, [("E",)], final, "C")
    return out_gaps, final, out_toks


# ----------------------------------------------------------- container ----

def code_header(ac, doc=None):
    crlf = ac.uniform(None if doc is None else int(doc.crlf), 2, "hdr")
    width = code_gamma(ac, None if doc is None else doc.width + 1, "hdr") - 1
    N = code_gamma(ac, None if doc is None else len(doc.toks) + 1, "hdr") - 1
    return bool(crlf), width, N


def encode(data, dic, coder, names=None):
    """Returns (bytes, cost per layer in bits, doc, A). `names` (None,
    "first", "all") is agreed out of band, like the dictionary."""
    doc = split(data)
    ac = Encoder()
    code_header(ac, doc)
    A = shapes(doc, dic, names)
    code_shapes(ac, A, len(A))
    words = [doc.toks[i].lower() for i in word_positions(A)]
    code_words(ac, A, dic.copy(), coder, words, names)
    code_layout(ac, doc.toks, A, doc.width, doc.gaps, doc.final)
    return ac.finish(), ac.cost, doc, A


def decode(blob, dic, coder, names=None):
    ac = Decoder(blob)
    crlf, width, N = code_header(ac)
    A = code_shapes(ac, None, N)
    words = iter(code_words(ac, A, dic.copy(), coder, None, names))
    toks = [a[1][1:] if a[1][0] == "=" else apply_case(next(words), a[1][0])
            for a in A]
    gaps, final, toks = code_layout(ac, toks, A, width)
    return join(Doc(toks, gaps, final, crlf, width))


# ---------------------------------------------------------------- main ----

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--dict", required=True)
    ap.add_argument("--dict-size", type=int, default=50000)
    ap.add_argument("--ns", default="8,10,12")
    ap.add_argument("--names", choices=["first", "all"], default=None,
                    help="send names in full: their first appearance, or every one")
    a = ap.parse_args()
    base = Dictionary(load_words(a.dict, a.dict_size))
    for path in a.files:
        data = open(path, "rb").read()
        print(f"== {path}: {len(data):,} B")
        coders = [("dictionary index (no hash, no model)", lambda: plain_coder)]
        for n in map(int, a.ns.split(",")):
            coders.append((f"{n} hash bits + rank, frequency order (no model)",
                           lambda n=n: HashCoder(n, freq_rank, freq_pick)))
        for label, make in coders:
            blob, cost, doc, A = encode(data, base, make(), a.names)
            back = decode(blob, base, make(), a.names)
            assert back == data, f"round trip failed: {label}"
            nw = len(word_positions(A))
            oov = sum(1 for i in word_positions(A) if A[i][1].endswith("*"))
            print(f"  {label}: {len(blob):,} B, round trip OK")
            print("    " + ", ".join(f"{k} {v / 8:,.0f} B" for k, v in sorted(cost.items())))
        print(f"  tokens {len(A):,}, words {nw:,}, OOV first uses {oov:,}, "
              f"symbols {len(A) - nw:,}, width {doc.width}, crlf {doc.crlf}")


if __name__ == "__main__":
    main()
