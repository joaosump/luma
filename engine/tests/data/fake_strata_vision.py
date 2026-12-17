#!/usr/bin/env python3
# A stand-in for Strata's strata-vision, for tests/qwen_server.rs: its line protocol without a model. It prints a stray
# line, then "READY 2560 own"; for "ENC <image> <out>" (a PNG, named relative to its directory) it writes an SVE1 file of
# the PNG's width x height grid whose row i is all i + width / 100, and answers "OK n nx ny 1". A PNG 9 pixels wide is
# answered "ERR", one 7 wide ends the process (a crash). "QUIT" ends it.
import struct
import sys

print("a library's banner on stdout", flush=True)
if "--mmproj" not in sys.argv or "--model" not in sys.argv:
    print("ERR expected --mmproj and --model", flush=True)
    sys.exit(1)
print("READY 2560 own", flush=True)
for line in sys.stdin:
    words = line.split()
    if words == ["QUIT"]:
        break
    if len(words) != 3 or words[0] != "ENC":
        print("ERR expected: ENC <image> <output>", flush=True)
        continue
    data = open(words[1], "rb").read()
    w, h = struct.unpack(">II", data[16:24])
    if w == 7:
        sys.exit(3)
    if w == 9:
        print(f"ERR cannot read the image {words[1]}", flush=True)
        continue
    n = w * h
    with open(words[2], "wb") as f:
        f.write(struct.pack("<5i", 0x31455653, n, w, h, 2560))
        for i in range(n):
            f.write(struct.pack("<f", i + w / 100) * 2560)
    print(f"OK {n} {w} {h} 1", flush=True)
