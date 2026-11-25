#!/usr/bin/env bash
# Download the test texts and the word list into data/ from their original
# sources, and check each file's SHA-256.
set -euo pipefail
cd "$(dirname "$0")"

fetch() {  # url, destination, sha256
  local url=$1 dest=$2 sum=$3
  mkdir -p "$(dirname "$dest")"
  if [ ! -f "$dest" ]; then
    curl -fsSL -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
  echo "$sum  $dest" | sha256sum -c --quiet || { echo "checksum mismatch: $dest" >&2; exit 1; }
}

# Canterbury and Calgary corpora, distributed by the University of Canterbury.
fetch https://corpus.canterbury.ac.nz/resources/cantrbry.tar.gz data/canterbury/cantrbry.tar.gz \
  f140e8a5b73d3f53198555a63bfb827889394a42f20825df33c810c3d5e3f8fb
fetch https://corpus.canterbury.ac.nz/resources/calgary.tar.gz data/calgary/calgary.tar.gz \
  e109eebdc19c5cee533c58bd6a49a4be3a77cc52f84ba234a089148a4f2093b7
# English word frequencies from OpenSubtitles 2018, by Hermit Dave
# (github.com/hermitdave/FrequencyWords), CC BY-SA 4.0.
fetch https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/en/en_50k.txt \
  data/en_50k.txt 5351ff405b1126ef555791dd4d9798a48e3e9a501a9fc481a9da957752cfb458

tar -xzf data/canterbury/cantrbry.tar.gz -C data/canterbury alice29.txt
tar -xzf data/calgary/calgary.tar.gz -C data/calgary book1
chmod u+w data/canterbury/alice29.txt data/calgary/book1
echo "ready: data/canterbury/alice29.txt data/calgary/book1 data/en_50k.txt"
