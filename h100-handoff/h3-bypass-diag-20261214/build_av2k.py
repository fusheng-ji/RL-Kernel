# SPDX-License-Identifier: Apache-2.0
# usage: python build_av2k.py <audiocaps csv dir> <recipe prompts dir (G6 test.txt)> <out dir>
"""Build the av2k prompt lists from AudioCaps captions (train.csv -> train, val.csv -> test).

Keeps captions that name a visible sound source, 6-30 words, deduplicated case-insensitively;
samples 2048 train and 60 test with random.Random(20261211); appends the 4 G6 test prompts to test.
"""
import csv
import random
import re
import sys
from pathlib import Path

raw, g6, out = map(Path, sys.argv[1:4])
SOURCES = set(
    """man men woman women person people child children kid kids boy girl baby crowd dog dogs
puppy cat cats bird birds duck ducks chicken chickens rooster goose geese pigeon pigeons
crow owl horse horses sheep goat goats cow cows pig pigs frog frogs insect insects bee
bees cricket crickets car cars truck trucks bus vehicle vehicles motorcycle motorbike
train trains engine aircraft airplane plane jet helicopter boat boats ship motorboat siren
bell bells clock guitar piano drum drums violin trumpet saxophone flute organ toilet door
doors faucet sink phone telephone typewriter keyboard printer drill saw hammer chainsaw
lawnmower mower fire water waves ocean stream river rain thunder wind fountain waterfall
fireworks gun gunshots dishes pan pot spoon knife paper bicycle skateboard horn whistle
microphone audience choir band orchestra""".split()
)


def load(p):
    seen, keep = set(), []
    for row in csv.DictReader(open(p, newline="")):
        c = " ".join(row["caption"].split()).strip().rstrip(".")
        words = re.findall(r"[a-z]+", c.lower())
        if not 6 <= len(words) <= 30 or not SOURCES & set(words) or c.lower() in seen:
            continue
        seen.add(c.lower())
        keep.append(c[0].upper() + c[1:] + ".")
    return keep


rng = random.Random(20261211)
train, test = load(raw / "train.csv"), load(raw / "val.csv")
print("eligible train", len(train), "test", len(test))
train, test = rng.sample(train, 2048), rng.sample(test, 60)
test += [s.strip() for s in (g6 / "test.txt").read_text().splitlines() if s.strip()]
out.mkdir(parents=True, exist_ok=True)
(out / "train.txt").write_text("\n".join(train) + "\n")
(out / "test.txt").write_text("\n".join(test) + "\n")
print("train", len(train), "test", len(test))
