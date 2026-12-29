# gpusieve

gpusieve is a special-q lattice siever for NVIDIA GPUs. It sieves **one side** of a number field sieve polynomial pair:
the side that many numbers share in a factorization factory. The result is a store of (a,b) pairs that are smooth on the
shared side. [NFS_factory](https://github.com/mtvb/NFS_factory) then checks the store against the other side of each
number, and writes the relations for msieve or CADO-NFS.

The shared side can be

- a **rational side** `Y1*x + Y0` (side 0), shared by numbers that use the same rational polynomial, or
- an **algebraic side** of degree up to 8 (side 1), shared by a family of numbers (SNFS).

gpusieve uses the conventions of CADO-NFS `las` (lattice reduction, sieve region, special-q), so on the same special-q it
finds the same relations as las.

## Requirements

- An NVIDIA GPU (tested on compute capability 7.5 and 8.9; the BOINC build includes 5.0 to 12.0). GPUs with less memory sieve each special-q in more
  passes (see [GPU memory](#gpu-memory)).
- Linux, the CUDA Toolkit, GCC with OpenMP, and make.
- NFS_factory from the fork linked above, which has `format: keys` and reads `.ab` files from standard input.

## Build

```
make            gpusieve, absort, absplit, ab2keys, gsc2ab, abexpand and abhash
make tools      only absort, absplit, ab2keys, gsc2ab, abexpand and abhash (no CUDA needed)
```

| Setting | Meaning |
|---|---|
| `CUDA_ARCH` | `native` (default): the GPUs of the build machine. `all`: every GPU nvcc supports, for a binary to run elsewhere. A list such as `"75 86 120"`: those, plus PTX for the last. |
| `NVCC_CCBIN` | Host compiler for nvcc, if the default GCC is too new for the CUDA version, e.g. `NVCC_CCBIN=g++-13` for CUDA 12.4. |
| `NVCC` | The CUDA compiler (default `nvcc`). |
| `OPT` | Host optimization flags (default `-O3 -march=native`, so build on the machine that runs the programs). |

With `CUDA_ARCH=native` and no GPU visible during the build, nvcc only warns and builds for an old default architecture;
use `CUDA_ARCH=all` there.

## Building a store

The example builds a store for a shared rational side `x - m`. For an algebraic store, swap the roles of the sides as
described in [Algebraic store](#algebraic-store).

### 1. Poly files

gpusieve reads a CADO-NFS poly file. The side that is not sieved must be linear; a **dummy** side `2x - 1` stands in for
it. `sieve.poly`:

```
n: <|2m - 1|, the resultant of the two sides>
skew: <skewness of the sieve region>
c0: -1
c1: 2
Y0: -<m>
Y1: 1
```

For a rational store, choose `skew` like the skewness of the numbers' algebraic polynomials.

`check.poly` for NFS_factory is the same file with the bounds of the shared side and two more lines:

```
rlim: 25000000
lpbr: 28
mfbr: 56
alim: 1000000
lpba: 32
mfba: 32
side: 0
format: keys
```

`side` is the side being checked, here the rational one. `format: keys` writes only `a,b` for each smooth pair.
`mfbr = 2*lpbr` keeps pairs with up to two large primes; `3*lpbr` keeps those with three as well.

### 2. Sieve

```
gpusieve -poly sieve.poly -side 0 -I 16 -lim 268435456 -mfb 0 -slack 16 -q0 Q0 -q1 Q1 -out part1.ab
```

`-lim` is `2^lpbr` here (`2^28`): see [Parameters](#parameters). gpusieve prints a progress line every minute. If a run is
interrupted, `lastq.py sieve.poly part1.ab Q0 Q1` gives the special-q to continue from with `-q0`.

### 3. Check

```
NFS_factory_gpu check.poly part1.ab part1.txt
```

### 4. Sort into a store

```
absort -side 0 -o store.ab part1.txt part2.txt ...
```

absort sorts all pairs, removes duplicates (a pair is found by every special-q that divides its value), and writes one
`.ab` file. `-side 0` marks the store as smooth on side 0. It needs 16 bytes of memory per pair. When the pairs need more
than 90% of the available memory, absort sorts them in batches, writes each batch to a temporary file (8 bytes per pair,
in the output's folder or `-tmp DIR`), and merges these into the output. The temporary files need up to 8 bytes per pair
of disk space, which the merge gives back as it goes.

To add new pairs to an existing store, sort only the new ones and merge the two sorted files. `absort -merge` reads its
inputs in one pass, with 3 MB of memory each, and removes the pairs found in both (about 12M pairs per second, one core):

```
absort -side 0 -o new.ab part3.txt part4.txt ...
absort -merge -o store2.ab store.ab new.ab
```

When there is no room for a merged copy, keep the store as it is and write only the pairs it does not have yet, as a second
file to read after it (NFS_factory reads a list of `.ab` files in order). `-exclude` reads the store, which may be streamed
from its `.xz`, alongside the new pairs and leaves out those it holds:

```
xz -dc store.ab.xz | absort -merge -exclude - -o add.ab new1.ab new2.ab ...
```

Inputs that are pipes (`-` on stdin, or FIFOs made with `mkfifo` and fed by `xz -dc`) are read ahead by a thread each,
into a 32 MB buffer, so several decoders run at once; without that, merging twelve FIFO inputs ran at the speed of a
single xz -dc, because the merge waited on one pipe at a time while the kernel's small pipe buffers held the others.

absort stops reading the exclude file after the last new pair, so xz can then end on SIGPIPE (exit status 141); any other
nonzero status from xz means the store was not read whole, and absort itself stops with an error when the exclude file
ends in a partial pair.

**Store order.** A run that stops at a relation target reads a store from its start, so the start should hold the pairs
with the smallest norms. By default absort sorts by (a, b), which for a store with negative a begins at a ≈ −2^32, the
largest pairs. With `-order shell` it sorts by the size class of max(|a|, b) first (four classes per power of 2), then by
(a, b), and marks the header (flags bit 4). This is the default for every store without the even symmetry: algebraic
(side 1) since 2026-12-12, when it cut a C107's matrix on a Φ15 store from 19.4M to 1.55M, and rational (side 0) since
2026-12-28, since what varies between the targets of a rational store is the algebraic side, whose norm grows with
max(|a|, b)^d. Even and both stores (a ≥ 0 only) stay in (a, b) order. NFS_factory reads a store in file order and does
not look at the order flag, so either order works for it. `absort -merge` keeps its inputs' order and refuses to mix
orders, so new pairs for an older (a, b) store must be sorted with `-order ab`; `absort -merge -order shell -o new.ab
old.ab` converts a store.

**Split stores.** `-order shell` stages the whole output in temporary files, which a merge of several terabytes of
stores cannot afford. `-split DIR` (instead of `-o`) writes the shell-ordered store as compressed files per shell with
no temporary files the size of the output:

```
xz -dc s1.ab.xz > f1 &  xz -dc s2.ab.xz > f2 &  ...        (FIFOs, or any sorted .ab files)
absort -merge -split DIR -threads 40 -tmp /scratch f1 f2 ...
```

Each shell's pairs go to plain parts of `-part` pairs (default 100M, 1.2 GB) in `-tmp` (default DIR), and `-threads`
compressors (`-compress`, default xz with the store options) turn each finished part into `DIR/shell_NNN_pKKKK.xz`
and delete the plain one, so DIR holds the compressed result and at most about twice `-threads` plain parts wait in
`-tmp`. The compressors work on finished parts rather than one per live shell because in (a, b) order most pairs of a
large store fall into one or two shells at a time. `DIR/header.ab.xz` is the 16-byte header, so

```
cat DIR/header.ab.xz DIR/shell_*.xz > store.ab.xz
```

is the whole store (xz decompresses concatenated streams as one), and the header plus any run of consecutive files is
a valid store of its first pairs: the chunks of a store that is read from its start. `DIR/shells.txt` lists every file
with its pairs and bytes, every shell with its pairs and the abhash fingerprint of them (so `cat header.ab.xz
shell_012_*.xz | xz -dc | abhash` checks a shell's files), and a total line. A shell is finished as soon as the merged
pairs have passed it, so a run that stops keeps its finished shells: run the same command into the same DIR again and
it skips them. `-compress none` keeps the parts plain (`.pairs`), and `-part 0` then writes one file per shell.

**Survivors of gpusieve up to f764f7a** contain the lattice basis vector (a0, b0) of each special-q without a smoothness
test (later versions test it like every other point). On a sieved side such as x - m with a large m its value is about
m·b0, almost never smooth. Such a pair is small, so for a deg-4 SNFS number it is smooth on the algebraic side: every
per-number check finds it, and NFS_factory then spends about a second of one CPU core on each before dropping it. If such
survivors were not checked, check at least their pairs with small b (b0 is below about the square root of q):

```
absplit -side 1 -small small.ab -large large.ab surv1.ab surv2.ab ...
NFS_factory_gpu storecheck.poly small.ab small.k
absort -side 0 -o store.ab small.k large.ab
```

(For a symmetric store, see [Symmetric polynomials](#symmetric-polynomials): give absort `-sym` when its inputs are text.)

### 5. Use the store for a number

`number.poly` holds the number's own polynomial pair: its algebraic side, and the shared rational side. Add
`side: 1` (the side to check now), the bounds of both sides, and `format: msieve` or `format: cado`:

```
NFS_factory_gpu number.poly store.ab rels.txt
```

A symmetric store (see [Symmetric polynomials](#symmetric-polynomials)) goes through abexpand first:
`abexpand store.ab | NFS_factory_gpu number.poly - rels.txt`. An NFS_factory without a check of the header flags reads
it without complaint and finds only a half or a quarter of the relations.

### 6. Share the store

Sorted by absort, an `.ab` file compresses best with xz's delta filter (about 28 bits per pair), and stays a plain `.ab`
file when unpacked:

```
xz -T0 -k --block-size=128MiB --delta=dist=12 --lzma2=preset=6,lc=1,lp=2,pb=2 store.ab
xz -T0 -dc store.ab.xz | NFS_factory_gpu number.poly - rels.txt
xz -T0 -dc store.ab.xz | abexpand | NFS_factory_gpu number.poly - rels.txt       (a symmetric store)
```

### Algebraic store

For a shared algebraic side, `sieve.poly` holds the shared polynomial (`c0` ... `cd`, its `skew`) and the dummy
rational side `Y1: 2`, `Y0: -1`, with `n` the resultant `|2^d * f(1/2)|`. Sieve with `-side 1` and
`-lim 2^lpba`. `check.poly` has `side: 1` and the bounds of the algebraic side. Build the store with `absort -side 1`.
Each number's poly file then holds the shared polynomial and the number's own `Y0`, `Y1`, with `side: 0`.

### Symmetric polynomials

When the sieved side's polynomial is even (every odd coefficient 0, as `x^8 + 1`) or reciprocal (`c_k = c_(d-k)` for every
k, or `c_k = -c_(d-k)` for every k, with `skew: 1`), the pairs of one special-q root map onto those of another: `(a,b)` to
`(-a,b)` from root r to -r, and `(a,b)` to `(b,a)` from r to 1/r. gpusieve sees this in `sieve.poly` by itself, sieves only
the special-q roots that are the least of their orbit `{r, -r, 1/r, -1/r}` (half the work, or a quarter for both), and
writes each pair in a canonical form: `(|a|, b)` for even, `(a, b)` with `|a| >= b` for reciprocal, `(max(|a|,b), min(|a|,b))`
for both. The `.ab` header names the symmetry (bits 1-2 of its flags; `.gsc` files are of version 2). absort keeps the
canonical form, so each orbit is stored once, and `abexpand` writes every pair of each orbit for NFS_factory:

```
xz -T0 -dc store.ab.xz | abexpand | NFS_factory_gpu number.poly - rels.txt
```

NFS_factory as released ignores the header's flags, and would read the canonical pairs alone (half or a quarter of the
relations) with no error: the symmetry bits are *incompatible* bits in the sense of [The flags word](#the-flags-word),
and the branch `symmetric-store-guard` of [gchilders/NFS_factory](https://github.com/gchilders/NFS_factory) makes it
refuse such a file (a check in `read_batch_from_ab_file`). NFS_factory's text output (`format: keys`) carries no flags,
so when a symmetric survivor file is checked and the smooth pairs sorted again, name the symmetry:
`absort -side 1 -sym both -o store.ab c.txt`.

The sieve region of a special-q is not exactly the image of its partners' regions (J also depends on the dummy side's
values, such as 2a - b, which have no symmetry), so a symmetric run finds a slightly different set of orbits than a full
one: in tests up to 0.9% of the orbits differ each way, for a net change of -0.2% to +0.02% of the pairs.

A scaled reciprocal is found too: `c_(d-j) k^(d-j) c_d = c_0 c_j` for every j with k a prime up to 255, so that
`F(kb, a) = (c_0/c_d) F(a, b)`, as `x^8 + 16` (k = 2) or `x^8 + 81` (k = 3), when `sieve.poly` has `skew:` sqrt(k) (to 0.1%).
The map is `(a,b)` to `(kb, a)` if k does not divide a, else to `(b, a/k)`, and takes the root r to k/r; the norm changes by a
power of k only. Orbits are `{r, -r, k/r, -k/r}` as before, the canonical pair is the member whose a k does not divide (then
`|a|` if the side is also even), and the symmetry is named `recip:k` or `both:k` (`absort -sym both:2`). The `.ab` header
holds k in bits 8-15 of the flags and a `.gsc` file in bits 16-23 of its logI word; gsc2ab and abexpand before this
version must not be used on such files (the old gsc2ab refuses them, the old abexpand would expand them as k = 1).
Unlike k = 1 the map scales the skewed plane by sqrt(k), so the image of a special-q's region is not its partner's: on
`x^8 + 16` at I 16 (T4 test, q 5M and 300M) the symmetric run sieved a quarter of the special-q and found 87% of the full
run's orbits and none it lacks, while the expanded pairs (about 92% in common) came to the same number as the full run's
(18.04M against 18.05M), the images of the orbits it found standing in for the orbits it missed.

`-nosym` sieves every root and writes every pair as before. Symmetry is not used with `-qfile` or a checked dummy side
(a store of a shared side wants `-dummybits 0`). Under BOINC, a symmetric work unit gives a `.gsc` of version 2, which
gsc2ab before this version rejects (exit status 2, so the validator marks the result invalid): update gsc2ab on the server
before sending symmetric work to clients of this version, or give those work units `-nosym`.

### Which side the header names

An `.ab` file's header names one side, and NFS_factory refuses to check that side:

- gpusieve writes the side that is not sieved, so that the check of the sieved side can run.
- `absort -side S` writes S, the side the store's pairs are smooth on, so that each number's check runs on the other one.

If NFS_factory says the relations "were sieved for side S, which is the side to check here", set byte 8 of the file to
the other side (here to 0):

```
printf '\000' | dd of=file.ab bs=1 seek=8 count=1 conv=notrunc
```

## Parameters

**Sieve to the large-prime bound.** Use `-lim 2^lpb -mfb 0` with a slack of 16 to 20 bits (16 for lpb 28, 20 for
lpb 29). With every prime up to the large-prime bound in the factor base, the part of a value that the sieve does not
account for is either small (prime powers counted once, rounding) or at least lpb bits (a prime above the bound). A
slack between the two keeps almost only smooth pairs: 60-95 % of the survivors pass the check, depending on how many large primes it
allows. The classic
mode, with `-lim` below `2^lpb` and `-mfb 2*lpb`, writes 15-20 times as many survivors, most of them not smooth.

**Sieve region.** Each step up in `-I` takes about 4 times as long per special-q and gives 1.8 (degree 7) to 3.6
(rational side) times as many relations, so the relations per GPU hour drop with it, the more so for high degrees.
`-I 16` and `-I 17` are the usual choices; up to `-I 19` works. A larger `-I` needs no larger GPU: gpusieve sieves a
special-q in as many passes as needed (see [GPU memory](#gpu-memory)).

### Enlarging the sieve region

`-I A-B` sieves only the part of the `-I B` region that a run with `-I A` did not cover. After a store was sieved with
`-I 17`, a run with `-I 17-18` over the same special-q adds the rest of the `-I 18` region, and the two outputs together
are the pairs of an `-I 18` run. Use the same poly file (its skew and both sides set the region) and the same special-q
range; the steps can be chained (`-I 16-17`, then `-I 17-18`).

The lattice basis of a special-q does not depend on `-I`, so the `-I A` region (`|i| < 2^(A-1)`, `j` below its own `J`)
lies inside the `-I B` one. gpusieve leaves out the large primes' bucket entries in that part, and with `A` of 16 or
more it skips its bucket regions (32768 columns of a row) altogether; with a smaller `A` the regions are still sieved
and only their points inside are left out. The run takes about as much less time as the `-I A` run took: on a Titan V,
x - 10^64 near q = 10^7 with lim `2^28`, `-I 17` took 663 ms per special-q, `-I 16` 171 ms and `-I 16-17` 511 ms.
Together the two runs give the pairs of `-I B` except a few in the inner part that the `-I A` run missed: those whose
value is divisible by a prime power (or, on an algebraic side, has a projective root) between `2^A` and `2^B`, which
only the larger region sieves. `-I 18` and `-I 18-19` on x - 10^64 at lim `2^32` missed 20 of the 1,191,249 pairs of
`-I 19` (all divisible by such a prime power, for example `547^2`); at degree 7, 0.02-0.06 % of the pairs.

**Special-q range.** Small special-q give the smallest pairs, which are the most useful ones, but more duplicates and
many survivors per special-q (raise `-maxout` if the run reports dropped survivors). `-random N` sieves N random
special-q of the range, to estimate the yield before a long run.

**Special-q above the check's lim.** If special-q go above the `rlim` (or `alim`) of the check, the special-q itself
counts as a large prime there. Then use a lim of at least the largest special-q in the check, or `mfb = 3*lpb`.

## Options

| Option | Meaning | Default |
|---|---|---|
| `-poly FILE` | CADO-NFS poly file | |
| `-side 0\|1` | side to sieve | algebraic if its degree is 2 or more, else rational |
| `-I N` | sieve region of `2^N` by up to `2^(N-1)`, N from 10 to 19 | 15 |
| `-I A-B` | the part of the `-I B` region that a run with `-I A` did not cover (see [Enlarging the sieve region](#enlarging-the-sieve-region)) | |
| `-parts N` | sieve each special-q in N passes over its rows, N a power of 2 | as few as fit into the GPU's memory and L2 cache |
| `-lim L` | factor base bound (below `2^32`) | 25000000 |
| `-mfb B` | bits of the value allowed beyond the factor base | 56 |
| `-slack S` | extra bits for prime powers and rounding | 12 |
| `-q0 Q0 -q1 Q1` | special-q range `[Q0, Q1)`, on the sieved side | |
| `-random N` | only N random special-q of the range | |
| `-qfile FILE` | special-q, basis and J from las output (`# Sieving side-S q=...` lines), for comparisons with las | |
| `-out FILE` | output `.ab` file | |
| `-dummybits B` | the other side's values must stay below `2^B` (0: not checked). `32` gives the pairs of las with lpb = mfb = 32 on a dummy side, for comparisons with las; for a factory it only drops pairs of large \|a\| (with `2x - 1`: \|2a - b\| of `2^32` or more) | 0 |
| `-maxout M` | at most `M * 2^20` survivors per special-q (16 MB of GPU and up to 20 MB of host memory per unit); more are counted and reported | 16 |
| `-threads N` | host threads for the factor base and the special-q roots | 16 |
| `-progress S` | a progress line every S seconds, 0 for none | 60 |
| `-v` | timings of each special-q | |
| `-compact` | write the survivors as a compact `.gsc` file, about 5 times smaller than `.ab` (see [Compact output](#compact-output)) | |
| `-ckpt FILE` | write a checkpoint to FILE (every `-ckpt-interval` seconds, default 60) | |
| `-resume` | continue from the checkpoint of an interrupted run with the same poly file and parameters | |
| `-device N` | the CUDA device (under BOINC the client's assignment wins) | 0 |
| `-skip L` | leave out the points whose i and j have a common factor, which are never written: no bucket entries where 2 (`L` 1), also 3 (2), also 5 or 7 (3) divides both, and in the even rows only the odd columns are sieved. The output is the same at every level; 0 sieves every point (see [Speed](#speed)) | 3 |
| `-noscale` | do not scale the logs when the sieved values reach `2^245` (see [Large values](#large-values)) | |

Tuning options, rarely needed: `-tiny P` (primes below P are sieved by all threads of a region, default 64), `-med M`
(primes from P to M are sieved by one warp each, default 2048), `-line L` (primes from I to L, at most 2^20, are
sieved row by row instead of through the buckets; default 2^17 for I up to 16, 0 for larger I),
`-lanes 2` (fill the buckets of the next special-q while the rows of this one are sieved), `-bblocks N` and
`-rblocks N` (persistent grids for the two kernels), `-twopass` (another bucket kernel), and `-dumpfb FILE` (write the
factor base and stop).

## GPU memory

The buckets hold the hits of the large primes. For a whole special-q they grow with the sieve region and the factor
base bound:

| `-I` | `-lim` | buckets of a whole special-q |
|---|---|---|
| 15 | 25000000 | 1.6 GB |
| 16 | 25000000 | 5.3 GB |
| 15 | `2^29` | 2.3 GB |
| 17 | `2^28` | 24.3 GB |
| 17 | `2^29` | 25.5 GB |
| 18 | `2^28` | 85 GB |
| 19 | `2^28` | 296 GB |

gpusieve sieves each special-q in N passes over its rows (N a power of 2) and holds the buckets of one pass at a time,
1/N of the value above. It chooses N so that they fit into the free GPU memory, and so that a pass has at most L2/256
and at most 65536 bucket regions (a region is 32768 columns of one row): the ends of the buckets being filled then stay
in the GPU's L2 cache, which makes the bucket fill faster. With a 4.5 MB L2, 16 passes at `-I 17` were 1.9 times as fast
as 2; with a 96 MB L2, 4 passes at `-I 17` were 1.25 times as fast as 1. Each further pass costs about 1 ms per
special-q. `-parts N` sets N.

Besides one pass' buckets, the GPU holds the factor base (25 bytes per entry with several passes, 17 with one: 0.4 GB
at lim `2^28` on a rational side, 2.6 GB at lim `2^31`, 5.1 GB at lim `2^32`) and two output buffers (16 MB per `-maxout`
unit, 256 MB by default). So `-I 18` at lim `2^32` (32-bit large primes) needs 6 to 7 GB and runs on 8 GB GPUs.
At startup gpusieve prints the number of passes and the memory it needs, and stops if the GPU does not have it.

## Speed

Sieving a point costs mostly its bucket entries: an atomic and a scattered store in the GPU's L2 cache for each hit of a
large prime. A quarter of all points have i and j both even, 1/12 more have 3 dividing both, and about 4 % more 5 or 7.
Such a point is never written (its (a,b) is not coprime), so gpusieve writes no bucket entries there, and in the even
rows sieves only the odd columns (`-skip 3`, the idea of cuda-sieve's `--sieve-skip`). On a T4, with the same output:

| side | `-I` | `-lim` | `-skip 0` | `-skip 3` |
|---|---|---|---|---|
| x - 10^53 | 16 | `2^28` | 320 ms per q | 228 ms (-29 %) |
| x^7 - 30 | 15 | `2^27` | 73 ms | 51 ms (-30 %) |
| x^7 - 30 | 17 | `2^27` | 1209 ms | 833 ms (-31 %) |

## Large values

The sieve adds the logs of a point's primes into one byte, so a sum of 256 or more would wrap (and carry into the next
point). A point's sum is at most about log2 of its value, so when the largest value |F(a,b)/q| of the region reaches
`2^245` (a high degree, a large `-I` or large coefficients; not the stores above, whose values stay below `2^220`),
gpusieve scales all logs and thresholds by 245 / log2 of that value, as las does, and says so at startup. On
x - 10^80 at `-I 16` (values up to `2^268`), that found 1072 smooth pairs in 2100 special-q against 814 unscaled (223 of them only unscaled and 481 only scaled: at the new scale the logs round differently, which moves points
near the threshold across it in both directions).

## Host memory

The large primes of the factor base are built a batch at a time on the host and copied to the GPU while the next is built,
so the host needs about 280 MB at lim `2^32` (it took 4.3 GB at startup, and 1 GB while sieving, before). Besides that
come the output buffer (8 bytes per `-maxout` survivor, 128 MB by default) and absort's and NFS_factory's own needs.

## Compact output

With `-compact` gpusieve writes a `.gsc` file instead of an `.ab` file: per special-q its root and lattice basis, then
the survivors as sorted lattice positions, coded as gaps with a Golomb-Rice code chosen per special-q, and a CRC-32
(format in `gsc.h`). That takes about 20 bits per pair (19.5 at I = 16 on a rational side, 17.4 at I = 15 on a degree-7
side) against 96 in an `.ab` file, for uploads from BOINC volunteers. `gsc2ab` turns `.gsc` files back into the very
pairs of the `.ab` file, with no poly file needed:

```
gsc2ab -o part.ab part1.gsc part2.gsc ...
gsc2ab -o - part.gsc | NFS_factory_gpu check.poly - part.txt
gsc2ab -info part.gsc        special-q blocks, first and last special-q, pairs, bits per pair
```

gsc2ab reads its inputs as streams and checks every block. A damaged or truncated file stops it with exit status 2, naming
the last good special-q, and leaves no output file (the output is written to `out.ab.part` and renamed at the end).

## Checkpoints

With `-ckpt FILE` gpusieve writes, after a special-q, the next special-q, the output's length and the totals to FILE
(through a temporary file and a rename, after the output has been flushed to disk), at most every `-ckpt-interval`
seconds. A run with `-resume` and the same poly file and parameters truncates the output to the recorded length and
continues there; a checkpoint of other parameters is ignored. The checkpoint is removed when the run ends.

## BOINC

`make gpusieve HAVE_BOINC=1 BOINC_DIR=DIR` builds gpusieve as a BOINC application, against a BOINC source tree in DIR
built with

```
git clone https://github.com/BOINC/boinc.git && cd boinc
./_autosetup && ./configure --disable-server --disable-client --disable-manager && make
```

The release build is made in the `nvidia/cuda:12.8.1-devel-rockylinux8` image (glibc 2.28; the binary needs only
GLIBC_2.17 symbols), for compute capabilities 5.0 to 12.0 with PTX for 8.0 (Rocky 8 needs
`dnf --enablerepo=powertools install libstdc++-static`):

```
make gpusieve HAVE_BOINC=1 BOINC_DIR=/path/to/boinc CUDA_ARCH="50 52 60 61 70 75 80 86 89 90 100 120" CUDA_PTX=80
```

libstdc++, libgcc and the CUDA runtime are linked statically.

On Windows, `build-windows.bat` builds `gpusieve.exe` with MSVC and the CUDA Toolkit (from an x64 Native Tools Command
Prompt), against a BOINC tree whose `win_build` solution has been built (x64 Release; set `BOINC`). MSVC has no
`__int128`, so `gs_port.h` uses portable 128-bit code there; `make NVCC="nvcc -DGS_NO_INT128"` builds the same code on
Linux, whose output is identical.

Under a BOINC client gpusieve

- takes its GPU from `init_data.xml` (`gpu_device_num`), else `--device N`;
- resolves the logical names of `-poly`, `-out` and `-qfile`;
- always checkpoints (to `gpusieve.ckpt` in the slot directory) when the client asks for one, and resumes from it;
- reports the fraction done, and prints a progress line every 10 minutes;
- exits temporarily (to be restarted later) when the GPU is missing or busy, or has too little free memory although it
  has enough in all, and with an error otherwise.

Note that the BOINC API redirects standard error to `stderr.txt` in the working directory, also for a run from a shell.

## Output format (.ab)

A 16-byte header (`"NFAB"`, then version 1, side and flags as 32-bit integers), then 12 bytes per pair: `a` as a 64-bit
and `b` as a 32-bit integer, little-endian. This is NFS_factory's format of only a and b. gpusieve writes the survivors
of each special-q before the next, in ascending order of special-q, and does not remove duplicates between special-q.

### The flags word

NFS_factory defines bit 0 of the flags and reads nothing else, and a reader that does the same stays correct as long as
no bit it ignores changes what the pairs are. The bits are therefore of two kinds (`absym.h`):

| Bits | Kind | Meaning |
|---|---|---|
| 0 | informational | The pairs were validated when the file was made (NFS_factory's `RelationsToBinaryFormat`). |
| 1-2 | incompatible | The symmetry of a store of one pair per orbit: bit 1 even, bit 2 reciprocal, both for both ([Symmetric polynomials](#symmetric-polynomials)). |
| 3, 5-7 | informational | Free. |
| 4 | informational | Shell order: the pairs are sorted by (shell(a, b), a, b), smallest max(|a|, b) first, instead of by (a, b) (Store order under [Sort into a store](#4-sort-into-a-store)). |
| 8-15 | incompatible | The scale k of a scaled reciprocal symmetry (0: k = 1), a prime, and only with bit 2. |
| 16-31 | incompatible | Free. |

- An **informational** bit tells a reader something it may use, and may ignore: the pairs are the same pairs either way.
- An **incompatible** bit changes what the pairs are, so a reader that does not know it must refuse the file instead
  of reading it as it is. A symmetric store read as a plain one gives a half or a quarter of the relations, with no
  error to show for it; that is what the rule is for.

The tools here keep to it: absort, absplit, ab2keys, abhash and abexpand refuse a file whose flags have an incompatible
bit they do not know (`absym::readable`), and ignore the informational bits they do not use. A new informational bit
takes the next free one of 3 and 5-7, a new incompatible bit the next free one from 16. NFS_factory as released reads
every file; the branch `symmetric-store-guard` of [gchilders/NFS_factory](https://github.com/gchilders/NFS_factory)
makes it refuse the symmetry bits, and a generic refusal of unknown incompatible bits is the change to propose there once
this layout is agreed.

## Tools

| Tool | Purpose |
|---|---|
| `absort [-side S] [-sym none\|even\|recip\|both] [-threads N] [-mem GB] [-tmp DIR] -o out.ab in ...` | Sorts `.ab` files and text files of `a,b` lines by (a, b), removes duplicates, and writes one `.ab` file (`-o -` for standard output). Needs 16 bytes of memory per pair, and uses at most 90% of the available memory (or `-mem GB`). If it needs more, it sorts in batches and merges them through temporary files of 8 bytes per pair in `-tmp DIR` (default: the output's folder). A symmetric store (header flags) is kept in canonical form; `-sym` names the symmetry for text inputs. |
| `absort -merge [-side S] [-exclude sorted.ab] -o out.ab sorted.ab ...` | Merges `.ab` files that are already sorted (as absort writes them) in one pass, with 3 MB of memory per input, and removes duplicates (`-` reads one input, or the exclude file, from standard input). The output must not be an input. `-exclude` also leaves out the pairs of another sorted `.ab` file (of the same side, unless `-side` is given; not one of the inputs), so the output holds only what the inputs add to it. |
| `absplit [-b B] [-side S] [-small s.ab] [-large l.ab] in.ab ...` | Splits `.ab` files by b, streaming: pairs with b < B (default 2^20) to `-small`, the others to `-large`, in input order (`-` reads standard input). `-side` sets the outputs' header side; the symmetry flags are passed on. |
| `ab2keys file.ab ...` | Writes the pairs of `.ab` files as `a,b` lines. |
| `abexpand [-o out.ab] [in.ab ...]` | Streams a symmetric store (one pair per orbit) out as every pair of each orbit, for NFS_factory; copies a store without symmetry unchanged. Default: standard input to standard output. |
| `gsc2ab [-o out.ab] in.gsc ...`, `gsc2ab -info in.gsc ...` | Turns compact files of `gpusieve -compact` into one `.ab` file (`-o -`: standard output), or lists their special-q and sizes. Checks each block's CRC. |
| `lastq.py poly file.ab Q0 Q1 [-side S]` | The special-q of the last pair of an interrupted run, to continue with `-q0`. |
| `lasnorm.pl` | Rewrites CADO-format relations as las prints them, so that `sort -u` removes relations found by both. |
| `factorypoly.py N m [options]` | Searches for algebraic polynomials of a number N with a fixed rational side `x - m`, rated with CADO-NFS (`-cado` names its polyselect folder). |

## Validation

On the same special-q as CADO-NFS las, gpusieve with the NFS_factory check finds las' relations (rational sides at
I = 15 and 16, algebraic sides of degree 6 and 7 at I = 15), except a few in 100,000. Those contain a prime power
that the sieve counts only once, and a larger slack keeps most of them. It also finds a few relations that las misses.
The lattice bases and J are the same as las'.

## Limitations

- The poly file's other side, which gpusieve does not sieve, must be linear: a dummy such as `2x - 1` (see
  [Poly files](#1-poly-files)). A polynomial of degree 2 or more there is refused.
- Degree up to 8, `-I` up to 19, `-lim` below `2^32`.
- `b` must stay below `2^32` (it has 32 bits in `.ab` files, NFS_factory and msieve). Larger `b` occur at large `-I`
  with large special-q (`-I 19`: above about `10^8`); such survivors are left out and counted at the end of the run.
- Prime powers above `2^I` are not sieved; the slack covers most of them.
- Tested on Linux only (absort maps its inputs into memory). The BOINC build runs on GPUs of compute capability 5.0 and
  later.

## Authors and license

Markus Tervooren with the help of AI (Claude). MIT license, see `LICENSE`.
