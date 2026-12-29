"""Tests of the .ab flags rule (absym.h, README "The flags word"): the tools ignore an informational bit they do not use
and refuse an incompatible bit they do not know, or a bad symmetry word.
    python3 flagstest.py [DIR]      DIR: where absort, absplit, ab2keys, abhash and abexpand are (default: this script's folder)
Every check prints PASS or FAIL; the script ends with the number of failures."""
import os, struct, subprocess, sys
D = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
T = D + "/t_flags"
os.makedirs(T, exist_ok=True)
fails = 0
def check(name, cond, info=""):
    global fails
    print(("PASS " if cond else "FAIL ") + name + ((": " + str(info)) if info and not cond else ""), flush=True)
    fails += not cond
def ab(path, flags, pairs, side=1):
    with open(path, "wb") as f:
        f.write(b"NFAB" + struct.pack("<III", 1, side, flags))
        for a, b in pairs:
            f.write(struct.pack("<qI", a, b))
def run(args, stdin=None):
    return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, input=stdin)
def shell(a, b):
    """absym::shell: 4 * bitlength(max(|a|, b)) plus the two bits after the leading bit."""
    m = max(abs(a), b); bl = m.bit_length()
    return 4 * bl + (((m >> (bl - 3)) & 3) if bl >= 3 else 0)
PAIRS = sorted({(a, b) for a in range(-40, 41, 3) for b in range(1, 30, 7)})
def ordered(flags, pairs):
    """the pairs in the order the flags claim: (shell, a, b) with the order bit, else (a, b)"""
    return sorted(pairs, key=(lambda p: (shell(*p), p)) if flags & 0x10 else None)
cases = [  # flags, readable, name
    (0x00, True, "no flags"), (0x01, True, "validated"), (0x20, True, "free informational bit 5"), (0xf9, True, "every informational bit"),
    (0x04, True, "recip"), (0x204, True, "recip:2"), (0x10 | 0x04, True, "recip, shell order"),
    (0x10000, False, "free incompatible bit 16"), (0x80000000, False, "bit 31"), (0x10002, False, "even plus bit 16"),
    (0x202, False, "scale without recip"), (0x404, False, "scale 4 (not prime)"), (0x100, False, "scale 1 stored as 1"),
]
for flags, ok, name in cases:
    src = f"{T}/in_{flags:x}.ab"
    SORTED = ordered(flags, PAIRS)
    ab(src, flags, SORTED)
    sym_only = flags & 0xff06
    order = flags & 0x10   # the exclude file and the merge inputs must share the order
    # absort sort path (-o), merge path and -exclude; abexpand; ab2keys; abhash; absplit
    r = run([D + "/absort", "-threads", "2", "-o", f"{T}/s_{flags:x}.ab", src])
    check(f"absort sort {name}: {'accepts' if ok else 'refuses'}", (r.returncode == 0) == ok, r.stderr.decode()[-200:])
    r = run([D + "/absort", "-merge", "-o", f"{T}/m_{flags:x}.ab", src])
    check(f"absort merge {name}: {'accepts' if ok else 'refuses'}", (r.returncode == 0) == ok, r.stderr.decode()[-200:])
    if ok:
        ab(f"{T}/plain_{flags:x}.ab", sym_only | order, SORTED[::2])
        r = run([D + "/absort", "-merge", "-exclude", src, "-o", f"{T}/x_{flags:x}.ab", f"{T}/plain_{flags:x}.ab"])
        check(f"absort -exclude {name}: accepts, nothing left", r.returncode == 0 and os.path.getsize(f"{T}/x_{flags:x}.ab") == 16, r.stderr.decode()[-200:])
    else:
        ab(f"{T}/plain_{flags:x}.ab", 0, SORTED[::2])
        r = run([D + "/absort", "-merge", "-exclude", src, "-o", f"{T}/x_{flags:x}.ab", f"{T}/plain_{flags:x}.ab"])
        check(f"absort -exclude {name}: refuses", r.returncode != 0 and b"cannot read" in r.stderr, r.stderr.decode()[-200:])
    r = run([D + "/abexpand", src])
    check(f"abexpand {name}: {'accepts' if ok else 'refuses'}", (r.returncode == 0) == ok and (ok or b"cannot read" in r.stderr), r.stderr.decode()[-200:])
    if ok:
        hdr = r.stdout[:16]
        check(f"abexpand {name}: output flags keep only the informational bits other than order", struct.unpack("<I", hdr[12:16])[0] == (flags & 0xf9 & ~0x10))
    # the C tools know only the bit range: bits 16-31 refused, everything else read
    low = not (flags & 0xffff0000)
    r = run([D + "/ab2keys", src])
    check(f"ab2keys {name}: {'accepts' if low else 'refuses'}", (r.returncode == 0) == low and (not low or r.stdout.count(b"\n") == len(SORTED)), r.stderr.decode()[-200:])
    r = run([D + "/abhash"], stdin=open(src, "rb").read())
    check(f"abhash {name}: {'accepts' if low else 'refuses'}", (r.returncode == 0) == low, r.stderr.decode()[-200:])
    r = run([D + "/absplit", "-b", "10", "-small", f"{T}/sm_{flags:x}.ab", "-large", f"{T}/lg_{flags:x}.ab", src])
    check(f"absplit {name}: {'accepts' if low else 'refuses'}", (r.returncode == 0) == low, r.stderr.decode()[-200:])
    if low:
        sm = open(f"{T}/sm_{flags:x}.ab", "rb").read()
        check(f"absplit {name}: outputs carry the symmetry bits only", struct.unpack("<I", sm[12:16])[0] == sym_only)
# a sorted output of an informational-only input is the same pairs, flags = the order bit alone
r = run([D + "/absort", "-threads", "2", "-order", "ab", "-o", f"{T}/s_plain.ab", f"{T}/in_f9.ab"])
check("absort -order ab of an all-informational input: the pairs of the plain file, flags 0", r.returncode == 0 and open(f"{T}/s_plain.ab", "rb").read() == open(f"{T}/in_0.ab", "rb").read())
print(f"{fails} failures")
sys.exit(1 if fails else 0)
