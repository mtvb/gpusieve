"""Tests of absort -split (user 2026-12-27): one compressed file per shell instead of one shell-ordered .ab.

Run next to an absort and an abhash built from the same source (e.g. ~/data/gsboinc/absort_shell on turing):
    python3 splittest.py [DIR]      DIR: where absort and abhash are (default: this script's folder)
Every check prints PASS or FAIL; the script ends with the number of failures. Needs xz on the PATH.

The reference for every split run is the same absort's -order shell -o output (the ShellWriter path, tested by
shelltest.py against a Python reference); cat header + shell files, decompressed, must equal it byte for byte, and the
manifest's pair counts and hashes must match abhash of the files."""
import glob, os, random, signal, struct, subprocess, sys, time

D = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ABSORT, ABHASH = D + "/absort", D + "/abhash"
T = D + "/t_split"
os.makedirs(T, exist_ok=True)
fails = 0


def check(name, cond, info=""):
    global fails
    print(("PASS " if cond else "FAIL ") + name + ((": " + str(info)) if info and not cond else ""), flush=True)
    fails += not cond


def run(args, stdin=None, ok=True, timeout=600):
    r = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, input=stdin, timeout=timeout)
    if ok and r.returncode:
        print("   command failed:", " ".join(args), r.stderr.decode()[-800:])
    return r


def sh(cmd):
    return subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def shell(a, b):
    """absym::shell, written independently."""
    m = max(abs(a), b)
    if m == 0:
        return 0
    bl = m.bit_length()
    return 4 * bl + (((m >> (bl - 3)) & 3) if bl >= 3 else 0)


M64 = (1 << 64) - 1


def mix(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def pair_hash(a, b):
    return mix(mix(a & M64) ^ b)


def read_ab(data):
    assert data[:4] == b"NFAB", "no NFAB header"
    ver, side, flags = struct.unpack_from("<III", data, 4)
    n = (len(data) - 16) // 12
    return (side, flags), [struct.unpack_from("<qI", data, 16 + 12 * k) for k in range(n)]


def clear(d):
    sh("rm -rf '%s'" % d)


def cat_split(d, compressed):
    """The store a split folder holds: header + shell files in name order, decompressed."""
    if compressed:
        files = [d + "/header.ab.xz"] + sorted(glob.glob(d + "/shell_*.xz"))
        r = sh("cat " + " ".join("'%s'" % f for f in files) + " | xz -dc")
        if r.returncode:
            print("   xz failed:", r.stderr.decode()[-300:])
        return r.stdout
    files = [d + "/header.ab"] + sorted(glob.glob(d + "/shell_*.pairs"))
    out = b""
    for f in files:
        out += open(f, "rb").read()
    return out


def manifest(d):
    shells, files, total = {}, [], None
    for line in open(d + "/shells.txt"):
        w = line.split()
        if not w or w[0] == "#":
            continue
        if w[0] == "shell":
            shells[int(w[1])] = (int(w[3]), int(w[5], 16), int(w[7], 16), int(w[9]))
        elif w[0] == "file":
            files.append((w[1], int(w[3]), int(w[5]), int(w[7])))
        elif w[0] == "total":
            total = (int(w[2]), int(w[4], 16), int(w[6], 16), int(w[8]))
    return shells, files, total


def abhash(data):
    r = run([ABHASH], stdin=data)
    w = r.stdout.decode().split()
    return int(w[2]), int(w[4], 16), int(w[6], 16)


def check_manifest(name, d, ref_pairs, compressed):
    """The manifest against the pairs themselves: per shell and in all."""
    shells, files, total = manifest(d)
    by_shell = {}
    for a, b in ref_pairs:
        s = shell(a, b)
        p, hs, hx = by_shell.get(s, (0, 0, 0))
        h = pair_hash(a, b)
        by_shell[s] = (p + 1, (hs + h) & M64, hx ^ h)
    ok = set(shells) == set(by_shell)
    for s in by_shell:
        if s in shells:
            ok = ok and shells[s][:3] == by_shell[s]
    check(name + ": manifest shells = pairs by shell", ok, "%d shells listed, %d expected" % (len(shells), len(by_shell)))
    tp = sum(v[0] for v in by_shell.values())
    ts = sum(v[1] for v in by_shell.values()) & M64
    tx = 0
    for v in by_shell.values():
        tx ^= v[2]
    check(name + ": manifest total", total is not None and total[:3] == (tp, ts, tx) and total[3] == len(by_shell), total)
    # every file line: the file exists with that size, its pairs sum to its shell's, and abhash of header + file agrees
    fok = True
    per_shell = {}
    for f, s, p, nbytes in files:
        path = d + "/" + f
        fok = fok and os.path.exists(path) and os.path.getsize(path) == nbytes
        per_shell[s] = per_shell.get(s, 0) + p
    for s in shells:
        fok = fok and per_shell.get(s, 0) == shells[s][0]
    check(name + ": file lines (sizes, pairs per shell)", fok)
    # abhash of each shell's files, the way a user would check them
    hok = True
    for s in sorted(shells)[:5] + sorted(shells)[-3:]:
        fs = sorted(f for f, s2, p, nb in files if s2 == s)
        if compressed:
            r = sh("cat '%s/header.ab.xz' %s | xz -dc | '%s'" % (d, " ".join("'%s/%s'" % (d, f) for f in fs), ABHASH))
        else:
            r = sh("cat '%s/header.ab' %s | '%s'" % (d, " ".join("'%s/%s'" % (d, f) for f in fs), ABHASH))
        w = r.stdout.decode().split()
        hok = hok and r.returncode == 0 and (int(w[2]), int(w[4], 16), int(w[6], 16)) == shells[s][:3]
    check(name + ": abhash of shell files = manifest", hok)


random.seed(20261227)


def rnd_pairs(n):
    out = []
    for _ in range(n):
        e = random.choice([3, 8, 14, 20, 28, 31, 32, 33, 40])
        a = random.randint(-(1 << e), 1 << e)
        b = random.randint(1, min((1 << random.choice([2, 10, 16, 24, 30, 32])) - 1, 0xFFFFFFFF))
        out.append((a, b))
    out += random.sample(out, n // 10)
    out += [(0, 1), (1, 1), (-1, 1), (-(1 << 31), 5), ((1 << 31) - 1, 7), (1 << 31, 9), (-(1 << 31) - 1, 3), (5, 0xFFFFFFFF)]
    random.shuffle(out)
    return out


A = rnd_pairs(200000)
B = rnd_pairs(150000) + random.sample(A, 20000)
C = random.sample(A, 30000) + rnd_pairs(5000)   # an exclude set
for name, pairs in (("a", A), ("b", B), ("c", C)):
    with open(T + "/%s.txt" % name, "w") as f:
        f.writelines("%d,%d\n" % p for p in pairs)
ref_set = sorted(set(A) | set(B))

# References from the ShellWriter path, checked once against Python.
run([ABSORT, "-side", "0", "-order", "shell", "-o", T + "/ref_shell.ab", T + "/a.txt", T + "/b.txt"])
REF = open(T + "/ref_shell.ab", "rb").read()
hdr, ref_pairs = read_ab(REF)
check("reference: -order shell -o is (shell, a, b) order of the unique pairs",
      hdr == (0, 16) and ref_pairs == sorted(ref_set, key=lambda p: (shell(*p), p[0], p[1])))

# 1. sort path, plain files
d = T + "/s_plain"
clear(d)
r = run([ABSORT, "-side", "0", "-split", d, "-compress", "none", T + "/a.txt", T + "/b.txt"])
check("sort -split -compress none: runs", r.returncode == 0)
check("sort -split -compress none: header.ab + shell_*.pairs = reference", cat_split(d, False) == REF)
check("sort -split -compress none: no .tmp left", not glob.glob(d + "/*.tmp"))
check_manifest("sort -split -compress none", d, ref_pairs, False)
shells_plain, _, _ = manifest(d)
check("sort -split: shell lines in increasing shell order",
      [int(l.split()[1]) for l in open(d + "/shells.txt") if l.startswith("shell ")] == sorted(shells_plain))

# 2. sort path, xz (the default compressor)
d = T + "/s_xz"
clear(d)
r = run([ABSORT, "-side", "0", "-split", d, T + "/a.txt", T + "/b.txt"])
check("sort -split (xz): runs", r.returncode == 0)
check("sort -split (xz): cat header.ab.xz shell_*.xz | xz -dc = reference", cat_split(d, True) == REF)
check_manifest("sort -split (xz)", d, ref_pairs, True)
check("sort -split (xz): the whole store's abhash = manifest total", abhash(cat_split(d, True)) == manifest(d)[2][:3])
check("sort -split (xz): -split implies shell order even on side 0 (flags 16)", read_ab(cat_split(d, True))[0] == (0, 16))

# 3. parts
d = T + "/s_part"
clear(d)
r = run([ABSORT, "-side", "0", "-split", d, "-part", "1000", T + "/a.txt", T + "/b.txt"])
check("sort -split -part 1000: runs", r.returncode == 0)
check("sort -split -part 1000: cat of parts in name order = reference", cat_split(d, True) == REF)
shells, files, total = manifest(d)
check("sort -split -part 1000: every file holds at most 1000 pairs, parts numbered from p0000",
      all(p <= 1000 for f, s, p, nb in files) and all("_p0000." in f for f, s, p, nb in files if shells[s][3] == 1))
check("sort -split -part 1000: file count per shell = ceil(pairs / 1000)",
      all(shells[s][3] == (shells[s][0] + 999) // 1000 for s in shells))
check_manifest("sort -split -part 1000", d, ref_pairs, True)

# 4. external sort (batches), split
d = T + "/s_ext"
clear(d)
r = run([ABSORT, "-side", "0", "-mem", "0.001", "-split", d, "-compress", "none", T + "/a.txt", T + "/b.txt"])
check("sort in batches (-mem 0.001) -split: runs", r.returncode == 0)
check("sort in batches (-mem 0.001) -split: = reference", cat_split(d, False) == REF)

# 5. side 1 recip (shell order by default): -split must equal -order shell -o with the same symmetry
run([ABSORT, "-side", "1", "-sym", "recip", "-o", T + "/ref_recip.ab", T + "/a.txt", T + "/b.txt"])
d = T + "/s_recip"
clear(d)
r = run([ABSORT, "-side", "1", "-sym", "recip", "-split", d, "-compress", "none", T + "/a.txt", T + "/b.txt"])
check("side 1 recip -split: = default (shell) -o output, header flags recip + shell",
      r.returncode == 0 and cat_split(d, False) == open(T + "/ref_recip.ab", "rb").read()
      and read_ab(cat_split(d, False))[0] == (1, 16 | 4))

# 6. merge path
run([ABSORT, "-side", "0", "-order", "ab", "-o", T + "/a.ab", T + "/a.txt"])
run([ABSORT, "-side", "0", "-order", "ab", "-o", T + "/b.ab", T + "/b.txt"])
run([ABSORT, "-side", "0", "-order", "ab", "-o", T + "/c.ab", T + "/c.txt"])
d = T + "/m_xz"
clear(d)
r = run([ABSORT, "-merge", "-split", d, T + "/a.ab", T + "/b.ab"])
check("merge -split (xz): runs", r.returncode == 0)
check("merge -split (xz): = reference", cat_split(d, True) == REF)
check_manifest("merge -split (xz)", d, ref_pairs, True)
d = T + "/m_part"
clear(d)
r = run([ABSORT, "-merge", "-split", d, "-compress", "none", "-part", "777", T + "/a.ab", T + "/b.ab"])
check("merge -split -part 777 plain: = reference", r.returncode == 0 and cat_split(d, False) == REF)
# with -exclude, against the ShellWriter merge
run([ABSORT, "-merge", "-order", "shell", "-exclude", T + "/c.ab", "-o", T + "/ref_ex.ab", T + "/a.ab", T + "/b.ab"])
d = T + "/m_ex"
clear(d)
r = run([ABSORT, "-merge", "-split", d, "-compress", "none", "-exclude", T + "/c.ab", T + "/a.ab", T + "/b.ab"])
check("merge -split -exclude: = -merge -order shell -exclude -o", r.returncode == 0 and cat_split(d, False) == open(T + "/ref_ex.ab", "rb").read())
# the exclude file streamed from xz through stdin, as the store builds do
sh("xz -k -f '%s/c.ab'" % T)
d = T + "/m_ex2"
clear(d)
r = sh("xz -dc '%s/c.ab.xz' | '%s' -merge -split '%s' -compress none -exclude - '%s/a.ab' '%s/b.ab'" % (T, ABSORT, d, T, T))
check("merge -split -exclude - (stdin from xz): = same", r.returncode == 0 and cat_split(d, False) == open(T + "/ref_ex.ab", "rb").read())
# inputs streamed through FIFOs, as the Drive build will do
d = T + "/m_fifo"
clear(d)
r = sh("mkfifo '%s/fa' '%s/fb'; (cat '%s/a.ab' > '%s/fa' &) ; (cat '%s/b.ab' > '%s/fb' &); '%s' -merge -split '%s' -compress none '%s/fa' '%s/fb'; rc=$?; rm -f '%s/fa' '%s/fb'; exit $rc"
       % (T, T, T, T, T, T, ABSORT, d, T, T, T, T))
check("merge -split with FIFO inputs: = reference", r.returncode == 0 and cat_split(d, False) == REF, r.stderr.decode()[-300:])

# 7. refusals
r = run([ABSORT, "-side", "0", "-split", T + "/x", "-o", T + "/x.ab", T + "/a.txt"], ok=False)
check("-split with -o is refused", r.returncode != 0 and b"replaces -o" in r.stderr)
r = run([ABSORT, "-side", "0", "-split", T + "/x", "-order", "ab", T + "/a.txt"], ok=False)
check("-split with -order ab is refused", r.returncode != 0 and b"-order ab" in r.stderr)
r = run([ABSORT, "-merge", "-split", T + "/x", T + "/ref_shell.ab"], ok=False)
check("-merge -split with a shell-ordered input is refused", r.returncode != 0 and b"(a, b) order" in r.stderr)
clear(T + "/x")
r = run([ABSORT, "-side", "0", "-split", T + "/x", "-compress", "false", T + "/a.txt"], ok=False)
check("a failing -compress command is an error (header)", r.returncode != 0 and b"cannot write" in r.stderr)
clear(T + "/x")
r = run([ABSORT, "-side", "0", "-split", T + "/x", "-compress", "n=$(wc -c); [ $n -eq 16 ]", T + "/a.txt"], ok=False)
check("a -compress command that fails on a part is an error, no .tmp left",
      r.returncode != 0 and b"compressing" in r.stderr and not glob.glob(T + "/x/shell_*.xz") and not glob.glob(T + "/x/*.tmp"),
      r.stderr.decode()[-300:])
# plain parts in another folder (-tmp), 3 compressors, small parts: many files, nothing left in -tmp
d = T + "/s_tmp"
clear(d)
clear(T + "/tmpx")
r = run([ABSORT, "-side", "0", "-split", d, "-tmp", T + "/tmpx", "-threads", "3", "-part", "3000", T + "/a.txt", T + "/b.txt"])
check("sort -split -tmp DIR -threads 3 -part 3000: = reference", r.returncode == 0 and cat_split(d, True) == REF, r.stderr.decode()[-300:])
check("sort -split -tmp DIR: the plain parts are gone from -tmp", os.listdir(T + "/tmpx") == [])
check_manifest("sort -split -tmp DIR", d, ref_pairs, True)
check("-split rejects a folder name with a quote", run([ABSORT, "-side", "0", "-split", T + "/it's", T + "/a.txt"], ok=False).returncode != 0)

# 8. restart from a manifest: keep the first K shells of a complete plain run, remove the rest, run again
d = T + "/r_plain"
clear(d)
run([ABSORT, "-side", "0", "-split", d, "-compress", "none", "-part", "5000", T + "/a.txt", T + "/b.txt"])
shells, files, total = manifest(d)
keep = sorted(shells)[: len(shells) // 2]
lines = [l for l in open(d + "/shells.txt") if not l.startswith("total") and (not l.startswith("shell ") or int(l.split()[1]) in keep)
         and (not l.startswith("file ") or int(l.split()[3]) in keep)]
open(d + "/shells.txt", "w").writelines(lines)
for f in glob.glob(d + "/shell_*"):
    if int(os.path.basename(f)[6:9]) not in keep:
        os.unlink(f)
open(d + "/shell_%03d_p000.pairs.tmp" % keep[-1], "wb").write(b"junk")   # a leftover of the stopped run
r = run([ABSORT, "-side", "0", "-split", d, "-compress", "none", "-part", "5000", T + "/a.txt", T + "/b.txt"])
check("restart: runs and reports the kept shells", r.returncode == 0 and (b"lists %d finished shells" % len(keep)) in r.stderr, r.stderr.decode()[-400:])
check("restart: = reference", cat_split(d, False) == REF)
check("restart: no .tmp left", not glob.glob(d + "/*.tmp"))
check_manifest("restart", d, ref_pairs, False)
check("restart: each shell listed once", len([l for l in open(d + "/shells.txt") if l.startswith("shell ")]) == len(shells))
# a complete folder run again: everything skipped, output unchanged
r = run([ABSORT, "-side", "0", "-split", d, "-compress", "none", "-part", "5000", T + "/a.txt", T + "/b.txt"])
check("rerun of a complete folder: skips everything, output unchanged", r.returncode == 0 and b"complete run" in r.stderr and cat_split(d, False) == REF)

# 9. kills: a bigger plain run killed at random moments, then restarted; the result must equal a clean run
BIG = rnd_pairs(1500000)
with open(T + "/big.txt", "w") as f:
    f.writelines("%d,%d\n" % p for p in BIG)
run([ABSORT, "-side", "0", "-order", "ab", "-o", T + "/big.ab", T + "/big.txt"])
run([ABSORT, "-merge", "-order", "shell", "-o", T + "/big_ref.ab", T + "/big.ab"])
BIGREF = open(T + "/big_ref.ab", "rb").read()
d = T + "/k_plain"
clear(d)
t0 = time.time()
run([ABSORT, "-merge", "-split", d, "-compress", "none", "-part", "20000", T + "/big.ab"])
full = time.time() - t0
check("kill test: clean run = reference (%d pairs, %.1f s)" % ((len(BIGREF) - 16) // 12, full), cat_split(d, False) == BIGREF)
for i in range(6):
    clear(d)
    p = subprocess.Popen([ABSORT, "-merge", "-split", d, "-compress", "none", "-part", "20000", T + "/big.ab"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(random.uniform(0.05, 0.9) * full)
    p.send_signal(signal.SIGKILL)
    p.wait()
    kept = len(manifest(d)[0]) if os.path.exists(d + "/shells.txt") else 0
    r = run([ABSORT, "-merge", "-split", d, "-compress", "none", "-part", "20000", T + "/big.ab"])
    check("kill %d (after %d shells finished): restart = reference" % (i, kept), r.returncode == 0 and cat_split(d, False) == BIGREF)
    check_manifest("kill %d" % i, d, read_ab(BIGREF)[1], False)

print("\n%d failures" % fails)
sys.exit(1 if fails else 0)
