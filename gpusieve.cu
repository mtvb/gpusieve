// gpusieve: special-q lattice siever on the GPU for one side of a CADO poly file, the shared side of a factorization factory:
// either the rational side Y1*x + Y0 (side 0, any Y0, Y1) or the algebraic side c_d*x^d + ... + c0 (side 1, degree <= 8, any
// coefficients). Only that side is sieved, with the special-q on it; the other side must be linear. By default it is not
// checked at all. With -dummybits B > 0 and coefficients that fit into 64 bits, it is a dummy side whose values must stay
// below 2^B: -dummybits 32 gives the pairs of las with lpb = mfb = 32 on that side (for comparisons with las), and drops
// the pairs of large |a| that the dummy 2x - 1 then excludes.
//
// Survivors, the coprime (a,b) whose sieved log sum comes within mfb+slack bits of log2|F(a,b)/q|, are written to an .ab
// file whose header names the other side (NFS_factory rebuilds it) for the exact check by NFS_factory with "side:" the sieved
// side.
//
// Conventions follow CADO-NFS las: the special-q lattice is reduced with the skewed Gauss reduction and J is chosen as by
// las' default adjust strategy; (a,b) = i*(a0,b0) + j*(a1,b1) with -I/2 <= i < I/2, 1 <= j < J; large primes are
// enumerated with the Franke-Kleinjung basis (warp vector (-mi0,j0), step vector (i1,j1)).
//
//   gpusieve -poly trick.poly -I 15 -lim 25000000 -mfb 56 [-slack 12] [-dummybits B] -q0 Q0 -q1 Q1 [-random N] -out surv.ab
//   gpusieve ... -qfile lasq.txt -out surv.ab      special-q, basis and J taken from las "# Sieving side-S q=..." lines
//   -side 0|1: the side to sieve (default: the algebraic side if its degree is 2 or more, else the rational side)
//   -I 10..19; -parts N: sieve each special-q in N passes over its rows (N a power of 2; default: as few as fit into the
//   free GPU memory), with the buckets of one pass at a time
//   -I A-B (A < B): the part of the -I B region that a run with -I A (same poly file and special-q) did not cover, to
//   enlarge the region of special-q sieved before
//   -skip 0..3: no bucket entries (and in even rows no small-prime hits) at points whose i and j share 2, 3, 5 or 7,
//   which are never written (default 3; the output is the same at every level). -noscale: see lscale below.
//   Symmetric polynomials (see absym.h): if the sieved side is even (no odd coefficients) and/or reciprocal (c_k =
//   +-c_(d-k), one sign, with skew 1; or scaled by a prime k, e.g. x^8 + 16 with k = 2, with skew sqrt(k)), only the
//   special-q roots that are the least of their orbit {r, -r, k/r, -k/r} are sieved and every pair is written in its
//   canonical form, with the symmetry in the output's header; abexpand turns such a store back into every pair for
//   NFS_factory. Automatic (not with -qfile or a checked dummy side); -nosym turns it off.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cerrno>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>
#include <chrono>
#include <thread>
#include <atomic>
#include <functional>
#include <type_traits>
#include <cuda_runtime.h>
#include "boinc_glue.h"
#include "gs_port.h"
#include "gsc.h"
#include "absym.h"
#include "fproots.h"

// CUDA errors: those that a later attempt on the same host can get past (no device or out of memory while other programs
// use the GPU, a display watchdog, an ECC error) make a BOINC task exit temporarily, to be restarted from its checkpoint;
// all others end the run with an error.
[[noreturn]] static void cuda_fail(cudaError_t e, const char* file, int line)
{
	fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), file, line);
	switch (e) {
	case cudaErrorMemoryAllocation: case cudaErrorNoDevice: case cudaErrorDevicesUnavailable: case cudaErrorLaunchTimeout:
	case cudaErrorECCUncorrectable: case cudaErrorInitializationError: case cudaErrorDeviceUninitialized:
		gs_boinc_temporary_exit(600, cudaGetErrorString(e));
		break;
	default: break;
	}
	gs_boinc_finish(1);
}
#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) cuda_fail(e_, __FILE__, __LINE__); } while (0)

typedef gs_i128 i128;
#define MAXD 8                  // largest degree of the sieved polynomial
static_assert(MAXD <= FP_MAXD, "fproots.h: FP_MAXD must cover MAXD");

struct Poly {
	std::string Y0s, Y1s = "1";   // rational side Y1*x + Y0, any size (decimal strings)
	std::string c[MAXD + 1];      // algebraic side c0 .. c8, any size (empty: absent)
	int alg_deg = -1;             // its degree (-1: the file has none)
	double skew = 1;
};

static bool zero_str(const std::string& s) { for (char ch : s) if (ch >= '1' && ch <= '9') return false; return true; }

static Poly read_poly(const char* path)
{
	Poly P;
	FILE* f = fopen(path, "r");
	if (!f) { perror(path); exit(1); }
	char line[4096];
	while (fgets(line, sizeof line, f)) {
		char key[64], val[4000];
		if (sscanf(line, " %63[^: ] : %3999s", key, val) != 2) continue;
		std::string k = key;
		if (k == "Y0") P.Y0s = val;
		else if (k == "Y1") P.Y1s = val;
		else if (k.size() == 2 && k[0] == 'c' && k[1] >= '0' && k[1] <= '9') {
			int d = k[1] - '0';
			if (d > MAXD) { if (!zero_str(val)) { fprintf(stderr, "%s: degree %d, at most %d is supported\n", path, d, MAXD); exit(1); } }
			else P.c[d] = val;
		}
		else if (k == "skew") P.skew = atof(val);
	}
	fclose(f);
	for (int d = MAXD; d >= 0; d--) if (!P.c[d].empty() && !zero_str(P.c[d])) { P.alg_deg = d; break; }
	return P;
}

// (decimal string) mod m, for m < 2^63
static uint64_t mod_str(const std::string& s, uint64_t m)
{
	uint64_t r = 0; bool neg = false;
	const bool small = m < (1ull << 32);
	for (char ch : s) {
		if (ch == '-') { neg = true; continue; }
		if (ch < '0' || ch > '9') continue;
		r = small ? (r * 10 + (uint64_t)(ch - '0')) % m : gs_muladdmod(r, 10, (uint64_t)(ch - '0'), m);
	}
	return neg ? (r ? m - r : 0) : r;
}

// A special-q root r of a symmetric side is sieved iff it is the least of its orbit {r, -r (even), k/r, -k/r (recip,
// k = 1 unless scaled)} mod q: the lattices of the others are its images under the symmetries. r = 0 (q | c0) is always
// kept: under recip its partner is projective, which is not sieved.
static bool keep_root(uint32_t sym, uint64_t q, uint64_t r)
{
	if (!sym || r == 0) return true;
	uint64_t m = r;
	if (sym & absym::EVEN) m = std::min(m, q - r);
	if (sym & absym::RECIP) {
		const uint64_t k = (uint64_t)absym::scale(sym);
		if (k > 1 && q % k == 0) return true;
		const uint64_t ri = k == 1 ? invmod(r, q) : gs_muladdmod(invmod(r, q), k % q, 0, q);
		m = std::min(m, ri);
		if (sym & absym::EVEN) m = std::min(m, q - ri);
	}
	return r == m;
}

// The sieved side: F(a,b) = sum c[k] a^k b^(d-k) (rational side: c = {Y0, Y1}), as decimal strings.
static std::vector<std::string> g_spoly;

// the sieved polynomial mod m
static void spoly_mod(uint64_t m, uint64_t* f)
{
	for (size_t k = 0; k < g_spoly.size(); k++) f[k] = mod_str(g_spoly[k], m);
}

// roots of the sieved polynomial modulo the prime q (the special-q of side 1): affine roots only (q | c_d: no projective q)
static std::vector<uint64_t> spoly_roots(uint64_t q)
{
	uint64_t f[MAXD + 1]; spoly_mod(q, f);
	std::vector<uint64_t> r;
	if (!roots_mod_p(f, (int)g_spoly.size() - 1, q, r)) r.clear();
	return r;
}

// roots modulo m = p^k (m < 2^20) of the polynomial f[0..d] (reduced mod m) that are = some root of prev modulo m/p
static std::vector<uint64_t> lift_roots(const uint64_t* f, int d, uint64_t m, uint64_t p, const std::vector<uint64_t>& prev)
{
	std::vector<uint64_t> out;
	const uint64_t step = m / p;
	for (uint64_t r : prev)
		for (uint64_t t = 0; t < p; t++) {
			uint64_t x = r + t * step, v = 0;
			for (int k = d; k >= 0; k--) v = (v * x + f[k]) % m;
			if (v == 0) out.push_back(x);
		}
	std::sort(out.begin(), out.end());
	return out;
}

// root of a linear sieved side c1*x + c0 modulo a prime q not dividing c1: x = -c0/c1
static uint64_t lin_root(uint64_t m)
{
	uint64_t y0 = mod_str(g_spoly[0], m), y1 = mod_str(g_spoly[1], m);
	uint64_t r = y0 ? m - y0 : 0;
	return m < (1ull << 32) ? r * invmod(y1, m) % m : gs_muladdmod(r, invmod(y1, m), 0, m);   // r, inverse < m
}


// primes below n (n small: the sieving primes up to sqrt(lim))
static std::vector<uint32_t> base_primes(uint32_t n)
{
	std::vector<uint8_t> comp(n + 1, 0); std::vector<uint32_t> out;
	for (uint32_t p = 2; p < n; p++) { if (comp[p]) continue; out.push_back(p); for (uint64_t m = (uint64_t)p * p; m < n; m += p) comp[m] = 1; }
	return out;
}

// primes in [lo, hi), lo >= 2, appended to out (T: uint32_t for the factor base, uint64_t for special-q); base: all primes
// up to at least sqrt(hi)
template <typename T> static void seg_primes(uint64_t lo, uint64_t hi, const std::vector<uint32_t>& base, std::vector<T>& out)
{
	const uint64_t W = 1 << 20;
	std::vector<uint8_t> seg(W);
	for (uint64_t s = lo; s < hi; s += W) {
		const uint64_t e = std::min(hi, s + W);
		std::fill(seg.begin(), seg.end(), 0);
		for (uint32_t p : base) {
			const uint64_t pp = (uint64_t)p * p;
			if (pp >= e) break;
			for (uint64_t m = std::max(pp, (s + p - 1) / p * p); m < e; m += p) seg[m - s] = 1;
		}
		for (uint64_t x = s; x < e; x++) if (!seg[x - s]) out.push_back((T)x);
	}
}

// the odd primes in [lo, hi): the special-q
static std::vector<uint64_t> primes_in(uint64_t lo, uint64_t hi)
{
	std::vector<uint64_t> out;
	lo = std::max<uint64_t>(lo, 3);
	if (hi > lo) seg_primes(lo, hi, base_primes((uint32_t)sqrtl((long double)hi) + 2), out);
	return out;
}

// body(k) for k = 0 .. n-1 on nthreads threads (blocks of `grain` indices)
static void parallel_for(size_t n, int nthreads, const std::function<void(size_t)>& body, size_t grain = 64)
{
	nthreads = (int)std::max<size_t>(1, std::min<size_t>(nthreads, (n + grain - 1) / grain));
	std::atomic<size_t> next{0};
	auto work = [&]() { for (;;) { size_t s = next.fetch_add(grain); if (s >= n) break; for (size_t k = s; k < std::min(n, s + grain); k++) body(k); } };
	std::vector<std::thread> th;
	for (int t = 1; t < nthreads; t++) th.emplace_back(work);
	work();
	for (auto& t : th) t.join();
}

// Jin: with -I A-B, the J of the inner region (that of -I A); the basis does not depend on I, so the inner region is
// -2^(A-1) <= i < 2^(A-1), 0 <= j < Jin of this lattice
// lmax: log2 of the largest |F(a,b)/q| of the sieved side over the region (sizes the log scale of the sieve bytes)
struct QLattice { uint64_t q, r; int64_t a0, b0, a1, b1; uint32_t J; uint32_t Jin = 0; double lmax = 0; };

// ---------------------------------------------------------------- las' choice of J
// F(a,b) = sum c[k] a^k b^(d-k) of one side as doubles; sq: the special-q side (norms divided by q)
struct Side { std::vector<double> c; bool sq; };
static std::vector<Side> g_sides;                 // set in main from the poly file

static double peval(const std::vector<double>& p, double x) { double v = 0; for (int k = (int)p.size() - 1; k >= 0; k--) v = v * x + p[k]; return v; }
static std::vector<double> deriv(const std::vector<double>& p) { std::vector<double> d; for (size_t k = 1; k < p.size(); k++) d.push_back(k * p[k]); return d; }

// real roots of p (coefficients low to high), ascending: the roots of p' split the line into monotonic pieces, bisected
static std::vector<double> real_roots(std::vector<double> p)
{
	while (!p.empty() && p.back() == 0) p.pop_back();
	const int n = (int)p.size() - 1;
	if (n < 1) return {};
	if (n == 1) return {-p[0] / p[1]};
	std::vector<double> pts = real_roots(deriv(p));
	double B = 0;                                     // Fujiwara's bound on the roots
	for (int k = 0; k < n; k++) B = std::max(B, pow(fabs(p[k] / p[n]) / (k == 0 ? 2 : 1), 1.0 / (n - k)));
	B = 2 * B + 1;
	for (double x : pts) B = std::max(B, fabs(x) + 1);
	pts.insert(pts.begin(), -B); pts.push_back(B);
	std::vector<double> r;
	for (size_t t = 0; t + 1 < pts.size(); t++) {
		double lo = pts[t], hi = pts[t + 1], flo = peval(p, lo), fhi = peval(p, hi);
		if (flo == 0) { if (r.empty() || r.back() != lo) r.push_back(lo); continue; }
		if (fhi == 0 || (flo < 0) == (fhi < 0)) continue;
		for (int it = 0; it < 2200; it++) {
			double mid = 0.5 * (lo + hi);
			if (mid == lo || mid == hi) break;
			double fm = peval(p, mid);
			if (fm == 0) { lo = hi = mid; break; }
			if ((fm < 0) == (flo < 0)) lo = mid; else hi = mid;
		}
		r.push_back(0.5 * (lo + hi));
	}
	return r;
}

// las get_maxnorm_rectangular: max |F(x,y)| over -X <= x <= X, 0 <= y <= Y for a homogeneous F given by F(x,1); the
// critical points of F(x,1) and F(1,y) do not depend on X, Y and are found once
struct RectNorm {
	std::vector<double> p, rev, cp, crev; double d;
	explicit RectNorm(const std::vector<double>& f) : p(f), rev(f.rbegin(), f.rend()), d((double)f.size() - 1) {
		cp = real_roots(deriv(p)); crev = real_roots(deriv(rev));
	}
	static double aux(const std::vector<double>& q, const std::vector<double>& crit, double s) {   // max |q(x)|, |x| <= s
		if (q.size() == 1) return fabs(q[0]);
		double m = std::max(fabs(peval(q, -s)), fabs(peval(q, s)));
		for (double x : crit) if (fabs(x) <= s) m = std::max(m, fabs(peval(q, x)));
		return m;
	}
	double operator()(double X, double Y) const { return std::max(aux(p, cp, X / Y) * pow(Y, d), aux(rev, crev, Y / X) * pow(X, d)); }
};

// las get_maxnorm_circular: max |F(X cos t, Y sin t)| for 0 <= t <= pi
static double maxnorm_circ(const std::vector<double>& f, double X, double Y)
{
	const int d = (int)f.size() - 1;
	std::vector<double> P(d + 2, 0.0);
	for (int i = 1; i <= d; i++) { double t = pow(X / Y, i - 1.0); P[i + 1] += X * i * f[i] * t; P[i - 1] += X * i * f[i] * t; }
	for (int i = 0; i <= d; i++) P[i + 1] -= d * Y * f[i] * pow(X / Y, (double)i);
	P[d + 1] = 0;           // cancels exactly (las leaves the rounding residue, whose huge root only gives F(+-X, ~0))
	double m = fabs(f[d] * pow(X, (double)d));
	for (double u : real_roots(P)) {
		double x = X * u / sqrt(1 + u * u), y = Y / sqrt(1 + u * u), v = 0;
		for (int k = d; k >= 0; k--) v = v * x + f[k] * pow(y, d - k);
		m = std::max(m, fabs(v));
	}
	return m;
}

// F(a0*i + a1*j, b0*i + b1*j) as a polynomial in i (j = 1): coefficient k of i^k j^(d-k)
template <typename T> static std::vector<T> homography(const std::vector<T>& c, T a0, T b0, T a1, T b1)
{
	const int d = (int)c.size() - 1;
	std::vector<std::vector<T>> A(d + 1), B(d + 1);    // powers of a0*x + a1 and b0*x + b1
	A[0] = B[0] = {1};
	for (int k = 1; k <= d; k++) {
		A[k].assign(k + 1, 0); B[k].assign(k + 1, 0);
		for (int t = 0; t < k; t++) { A[k][t] += A[k - 1][t] * a1; A[k][t + 1] += A[k - 1][t] * a0; B[k][t] += B[k - 1][t] * b1; B[k][t + 1] += B[k - 1][t] * b0; }
	}
	std::vector<T> r(d + 1, 0);
	for (int m = 0; m <= d; m++)
		for (int x = 0; x <= m; x++) for (int y = 0; y <= d - m; y++) r[x + y] += c[m] * A[m][x] * B[d - m][y];
	return r;
}

// reduce_q works with the quadratic form (a^2 + s^2 b^2) * 2^-ex in 128 bits: its values start below about
// q^2 * 2^(53 - log2 s^2) and only shrink, and the reduction needs 3 bits above them. False if that does not fit (a skew
// far below 1 with special-q near 2^32, e.g. s 0.02 with q 2^31), where the reduction would silently give a wrong basis.
static bool reduce_q_fits(uint64_t qmax, double skew)
{
	int ex; frexp(skew * skew, &ex); ex -= 53;
	const double bits = 2 * log2((double)qmax + 1) + (ex < 0 ? -ex : 0) + (ex > 0 ? ex + 53 : 0);
	return bits <= 124;
}

// CADO generic_skew_gauss (quadratic form a^2 + s^2 b^2 with s^2 = mz * 2^ex) followed by sieve_info_adjust_IJ (strategy 0).

// log2 of the largest |F(a,b)/q| of the special-q side (the sieved one) over |i| <= I/2, 0 <= j < L.J of the lattice L
// (at least 0): the log sums of the sieve bytes stay near it (see lscale)
static double sq_lmax(const QLattice& L, int logI)
{
	const double Id = (double)(1u << logI), qd = (double)L.q;
	for (const Side& S : g_sides) {
		if (!S.sq) continue;
		double v;
		if (S.c.size() == 2) {
			const double alpha = (S.c[1] * (double)L.a0 + S.c[0] * (double)L.b0) / qd, beta = (S.c[1] * (double)L.a1 + S.c[0] * (double)L.b1) / qd;
			v = fabs(alpha) * Id / 2 + fabs(beta) * L.J;
		} else {
			std::vector<double> fij = homography<double>(S.c, (double)L.a0, (double)L.b0, (double)L.a1, (double)L.b1);
			for (double& x : fij) x /= qd;
			v = RectNorm(fij)(Id / 2, (double)L.J);
		}
		return log2(std::max(v, 1.0));
	}
	return 0;
}

static QLattice reduce_q(uint64_t q, uint64_t r, double skew, int logI)
{
	int ex; double mant = frexp(skew * skew, &ex);
	int64_t mz = (int64_t)ldexp(mant, 53); ex -= 53;
	i128 a[2] = {(i128)q, (i128)r}, b[2] = {0, 1};
	auto quad = [&](int x, int y) -> i128 {
		i128 d = a[x] * a[y], t = b[x] * b[y];
		if (ex < 0) d <<= -ex;
		if (ex > 0) t <<= ex;
		return d + t * mz;
	};
	auto rdiv = [](i128 n, i128 d) -> i128 {   // round to nearest, like mpz_rdiv_q
		bool neg = (n < 0) != (d < 0);
		i128 an = n < 0 ? -n : n, ad = d < 0 ? -d : d;
		i128 qq = (2 * an + ad) / (2 * ad);
		return neg ? -qq : qq;
	};
	i128 N0 = quad(0, 0), N1 = quad(1, 1), S = quad(0, 1);
	for (;;) {
		i128 k = rdiv(S, N1);
		if (k == 0) break;
		a[0] -= k * a[1]; b[0] -= k * b[1];
		i128 tmp = S; S -= k * N1; tmp += S; N0 -= k * tmp;
		k = rdiv(S, N0);
		if (k == 0) break;
		a[1] -= k * a[0]; b[1] -= k * b[0];
		tmp = S; S -= k * N0; tmp += S; N1 -= k * tmp;
	}
	if (N0 > N1) { std::swap(a[0], a[1]); std::swap(b[0], b[1]); }
	QLattice L{q, r, (int64_t)a[0], (int64_t)b[0], (int64_t)a[1], (int64_t)b[1], 0};
	// adjust_IJ: u0 must be the smaller in the skewed L2 norm a^2/s + b^2 s
	auto sn = [&](int64_t x, int64_t y) { return (double)x * x / skew + (double)y * y * skew; };
	if (sn(L.a0, L.b0) > sn(L.a1, L.b1)) { std::swap(L.a0, L.a1); std::swap(L.b0, L.b1); }
	double rt = sqrt(skew);
	double maxab1 = std::max(fabs((double)L.a1) / rt, fabs((double)L.b1) * rt);
	double B = sqrt(2.0 * (double)q / sqrt(3.0));
	(void)maxab1; (void)B;   // las computes a J from these (sieve_info_adjust_IJ) but then replaces it, see below
	// las sieve_info_update_norm_data_Jmax: the largest value |F(i,j)| over |i| <= I/2, 0 <= j < J must not exceed the
	// largest value over an ideal (elliptic) region of the same area, times a fudge 2 (closed forms for linear sides).
	const double fudge = 2.0, Id = (double)(1u << logI), qd = (double)q;
	const double Aw = Id * sqrt(qd * skew), Bw = (double)(1u << (logI - 1)) * sqrt(qd / skew);
	double Jmax = (double)(1u << (logI - 1));
	for (const Side& S : g_sides) {
		double X = fudge * Aw / 2, Y = fudge * Bw;
		std::function<double(double)> v;
		double maxnorm;
		if (S.c.size() == 2) {
			const double c1 = S.c[1], c0 = S.c[0];
			maxnorm = sqrt((c1 * X) * (c1 * X) + (c0 * Y) * (c0 * Y));
			double alpha = c1 * (double)L.a0 + c0 * (double)L.b0, beta = c1 * (double)L.a1 + c0 * (double)L.b1;
			if (S.sq) { maxnorm /= qd; alpha /= qd; beta /= qd; }
			v = [=](double J) { return fabs(alpha) * Id / 2 + fabs(beta) * J; };
		} else {
			maxnorm = maxnorm_circ(S.c, X, Y);
			std::vector<double> fij = homography<double>(S.c, (double)L.a0, (double)L.b0, (double)L.a1, (double)L.b1);
			if (S.sq) { maxnorm /= qd; for (double& x : fij) x /= qd; }
			RectNorm R(fij);
			v = [=](double J) { return R(Id / 2, J); };
		}
		if (v(Jmax) > maxnorm) {
			double a = 0, b = Jmax;
			while (trunc(a) != trunc(b)) { double c = (a + b) * 0.5; if (v(c) < maxnorm) a = c; else b = c; }
			Jmax = trunc(a) + 1;
		}
	}
	uint32_t J = (uint32_t)Jmax;
	uint32_t lines = 1u << std::max(16 - logI, 0);       // LOG_BUCKET_REGION = 16: round down to whole bucket regions
	J = (J / lines) * lines;
	L.J = J;
	L.lmax = sq_lmax(L, logI);
	return L;
}

// ---------------------------------------------------------------------------------------------------------------- device

struct DevFB {
	uint32_t* p; uint32_t* base; uint32_t* y0; uint32_t* y1; uint8_t* logp;   // all entries (small first): modulus p^k, prime p (small entries only), Y0 and Y1 mod p^k
	uint32_t* R;                                // transformed root i = j*R (mod p) for this special-q; flags below
	uint32_t* proj; uint32_t* nproj;            // the small entries with R = R_PROJ for this special-q (usually a few)
	uint4* part; uint32_t* npart;               // small prime powers hitting only rows j = 0 mod p^e: (p^k/p^e, R', p^e, logp)
	int n, nsmall;
	int ktiny, kmed;                            // first small entry with modulus >= tiny, >= med (the entries are sorted)
	uint32_t* minv;                             // small entries: floor((2^32-1)/p), for mod_b
	int nline;                                  // the first nline large entries (I <= p < -line) are line sieved by k_rows
};
#ifndef CPAD
#define CPAD 1                  // stride of the row counters (32 = one per 128-byte line: slower in tests)
#endif
#define R_SKIP 0xffffffffu      // no hits in the sieve region (p == q, vertical line, ...)
#define R_PROJ 0xfffffffeu      // projective: p divides every value of the rows j = 0 (mod p)

// Points whose (i,j) have a common factor are never written (the survivor test drops them), so with -skip their bucket
// entries are not written either: the bucket fill is bound by L2 transactions (an atomic and a scattered store per entry),
// and a quarter of all points have i and j even, 1/12 more 3 | gcd, about 4 % more 5 or 7 | gcd. x = i + I/2 with I/2
// even, so i = x (mod 2); (I/2) mod 3, 5, 7 are h3, h5, h7. Level 1: 2, 2: and 3, 3: and 5, 7.
struct SkipC { int level; uint32_t h3, h5, h7; };
__host__ __device__ inline SkipC make_skip(int level, uint32_t I) { return SkipC{level, (I >> 1) % 3u, (I >> 1) % 5u, (I >> 1) % 7u}; }
__device__ __forceinline__ bool skip_pt(const SkipC& s, uint32_t x, uint32_t j)
{
	if (s.level <= 0) return false;
	if (((x | j) & 1u) == 0) return true;
	if (s.level >= 2 && j % 3u == 0 && x % 3u == s.h3) return true;
	if (s.level >= 3 && ((j % 5u == 0 && x % 5u == s.h5) || (j % 7u == 0 && x % 7u == s.h7))) return true;
	return false;
}


__device__ __forceinline__ uint32_t d_mod(int64_t x, uint32_t p) { int64_t r = x % (int64_t)p; return (uint32_t)(r < 0 ? r + p : r); }
__device__ uint32_t d_invmod(uint32_t a, uint32_t m)
{
	int64_t t = 0, nt = 1, r = m, nr = a;
	while (nr) { int64_t q = r / nr, tmp = t - q * nt; t = nt; nt = tmp; tmp = r - q * nr; r = nr; nr = tmp; }
	return (uint32_t)(t < 0 ? t + m : t);
}

// transformed roots. Each entry stands for a linear form y1*a + y0*b whose multiples of p (= p^k) are its hits: on the
// rational side (y1, y0) = (Y1, Y0) mod p, needing no root (so primes dividing Y1 are handled too); on a side of degree >= 2
// (1, -r) for an affine root r of F mod p (a = r*b) and (-s, 1) for a projective one (b = s*a, s = 0 mod the prime).
// p | y1*a + y0*b with (a,b) = i*(a0,b0)+j*(a1,b1)  <=>  i*A + j*B = 0 (mod p), A = y1*a0 + y0*b0, B = y1*a1 + y0*b1.
// row0: the log sum of the entries that divide the value at (i,j) = (1,0), i.e. at (a0,b0) (those with A = 0): the sieve
// sum of that point, with which the host tests it (row j = 0 is not sieved).
// 32-bit modular arithmetic for k_transform (64-bit division is a long software routine on the GPU, especially before
// sm_70: the transform took 82 ms per special-q on a GTX 1070 Ti at lim 2^31, 45 ms with these).
// a*b mod p for a, b < p < 2^32, with the quotient estimated in float twice: the first estimate is within p*2^-21 + 1 of
// the quotient, so the remainder r is below 2^44 in absolute value; the second, rounded, leaves r within 0.51 p of 0
__device__ __forceinline__ uint32_t mulmod32(uint32_t a, uint32_t b, uint32_t p, float invp)
{
	const uint64_t x = (uint64_t)a * b;
	int64_t r = (int64_t)(x - (uint64_t)__float2ull_rz(__ull2float_rz(x) * invp) * p);
	r -= (int64_t)__float2ll_rn(__ll2float_rn(r) * invp) * p;
	if (r < 0) r += p;
	return (uint32_t)r;
}
__device__ __forceinline__ uint32_t addmod32(uint32_t a, uint32_t b, uint32_t p)   // a + b mod p for a, b < p < 2^32
{
	return a >= p - b ? a - (p - b) : a + b;    // a + b itself can exceed 2^32 when p > 2^31
}
__device__ __forceinline__ uint32_t smod32(int32_t x, uint32_t p)       // x mod p in [0, p)
{
	return x >= 0 ? (uint32_t)x % p : (p - (uint32_t)(-(int64_t)x) % p) % p;
}
__device__ uint32_t invmod32(uint32_t a, uint32_t m)                      // a^-1 mod m if gcd(a, m) = 1 (else not an inverse)
{
	int64_t t = 0, nt = 1; uint32_t r = m, nr = a;
	while (nr) { uint32_t q = r / nr, rt = r - q * nr; int64_t tt = t - (int64_t)q * nt; t = nt; nt = tt; r = nr; nr = rt; }
	return (uint32_t)(t < 0 ? t + m : t);
}
// p^k with p^e || A, 0 < e < k (and p not dividing B): the hits are in the rows j = p^e * j', at i = j' * R' mod p^(k-e)
// with R' = -B / (A / p^e): entered in the list of partial entries (small entries only; large ones are skipped)
__device__ void transform_partial(const DevFB& fb, int k, uint32_t p, uint32_t A, uint32_t B)
{
	const uint32_t base = k < fb.nsmall ? fb.base[k] : p;      // (base is stored for the small entries only)
	if (k < fb.nsmall && B % base != 0) {
		uint32_t pe = 1, Ar = A;
		while (Ar % base == 0) { Ar /= base; pe *= base; }
		const uint32_t m2 = p / pe;
		const uint32_t R2 = (uint32_t)((uint64_t)((m2 - B % m2) % m2) * d_invmod(Ar % m2, m2) % m2);
		fb.part[atomicAdd(fb.npart, 1u)] = make_uint4(m2, R2, pe, fb.logp[k]);
	}
	fb.R[k] = R_SKIP;
}
// small: q < 2^32 and the basis entries fit into 31 bits (always, in practice): the 32-bit path
__global__ void k_transform(DevFB fb, uint64_t q, int64_t a0, int64_t b0, int64_t a1, int64_t b1, uint32_t* row0, bool small)
{
	int k = blockIdx.x * blockDim.x + threadIdx.x;
	if (k >= fb.n) return;
	uint32_t p = fb.p[k];
	if (small) {
		const uint32_t y0 = fb.y0[k], y1 = fb.y1[k];
		if (p == q || ((uint32_t)q % p == 0 && k < fb.nsmall)) { fb.R[k] = R_SKIP; return; }
		const float invp = __frcp_rn((float)p);
		const uint32_t A = addmod32(mulmod32(y1, smod32((int32_t)a0, p), p, invp), mulmod32(y0, smod32((int32_t)b0, p), p, invp), p);
		if (A == 0) atomicAdd(row0, (uint32_t)fb.logp[k]);
		const uint32_t B = addmod32(mulmod32(y1, smod32((int32_t)a1, p), p, invp), mulmod32(y0, smod32((int32_t)b1, p), p, invp), p);
		if (A == 0) {
			if (k < fb.nsmall && B % fb.base[k] != 0) { fb.R[k] = R_PROJ; fb.proj[atomicAdd(fb.nproj, 1u)] = k; }
			else fb.R[k] = R_SKIP;
			return;
		}
		const uint32_t inv = invmod32(A, p);
		if (mulmod32(inv, A, p, invp) != 1) { transform_partial(fb, k, p, A, B); return; }
		fb.R[k] = mulmod32(B ? p - B : 0, inv, p, invp);
		return;
	}
	uint64_t y0 = fb.y0[k], y1 = fb.y1[k];
	if (p == q || (q % p == 0 && k < fb.nsmall)) { fb.R[k] = R_SKIP; return; }
	uint64_t A = (y1 * d_mod(a0, p) % p + y0 * d_mod(b0, p) % p) % p;
	if (A == 0) atomicAdd(row0, (uint32_t)fb.logp[k]);
	uint64_t B = (y1 * d_mod(a1, p) % p + y0 * d_mod(b1, p) % p) % p;
	if (A == 0) {   // p^k | i*A + j*B  <=>  p^k | j (when p does not divide B): whole rows j = 0 (mod p^k)
		if (k < fb.nsmall && B % fb.base[k] != 0) { fb.R[k] = R_PROJ; fb.proj[atomicAdd(fb.nproj, 1u)] = k; }
		else fb.R[k] = R_SKIP;
		return;
	}
	// for prime powers A must be invertible mod p^k: A != 0 mod p (otherwise the hits are not a simple progression: skipped)
	uint32_t inv = d_invmod((uint32_t)A, p);
	if ((uint64_t)inv * A % p != 1) { transform_partial(fb, k, p, (uint32_t)A, (uint32_t)B); return; }
	fb.R[k] = (uint32_t)((uint64_t)(B ? p - B : 0) * inv % p);
}

// the entries' logs, round(s * log2 of the prime): s = lscale, 1 unless the values come near 2^255 (a small entry's prime
// is its base; a large entry is a prime)
__global__ void k_logp(const uint32_t* base, const uint32_t* p, uint8_t* logp, int nsmall, int n, double s)
{
	const int k = blockIdx.x * blockDim.x + threadIdx.x;
	if (k < n) logp[k] = (uint8_t)llround(s * log2((double)(k < nsmall ? base[k] : p[k])));
}

// Franke-Kleinjung: reduce the lattice {(i,j): i = j*R mod p} for width I to warp (-mi0,j0), step (i1,j1).
__device__ bool fk_reduce(uint32_t p, uint32_t R, uint32_t I, uint32_t& mi0, uint32_t& j0, uint32_t& i1, uint32_t& j1)
{
	if (R == 0) return false;                  // vertical line i = 0: only non-coprime positions
	mi0 = p; j0 = 0; i1 = R; j1 = 1;
	for (;;) {
		if (i1 < I) {
			if (i1 == 0) return false;
			uint32_t a = (mi0 + i1 - I) / i1;
			mi0 -= a * i1; j0 += a * j1;
			return true;
		}
		{ uint32_t k = mi0 / i1; mi0 -= k * i1; j0 += k * j1; }
		if (mi0 < I) {
			if (mi0 == 0) return false;
			uint32_t a = (mi0 + i1 - I) / mi0;
			i1 -= a * mi0; j1 += a * j0;
			return true;
		}
		{ uint32_t k = i1 / mi0; i1 -= k * mi0; j1 += k * j0; }
	}
}

// Bucket regions: a row of I = 2^logI columns is split into regions of 2^logR columns, logR = min(logI, 15), so that a
// region fits into the shared memory of a block (32 KB) whatever I is. A special-q is sieved in one or more passes over its
// rows (-parts); in the pass over the rows jlo <= j < jhi, region g = (j - jlo) * (I >> logR) + (x >> logR).
// large primes: walk their hits in the strip in increasing j and append (column in the region, logp) to the bucket of the
// region. With several passes, st keeps each prime's next hit (x, j) from one pass to the next (resume: continue from it).
// With -I A-B, hits in the inner region (rows j < jin, columns xlo <= x < xhi) are walked over but not entered (INNER:
// compiled in only for those special-q; the test per hit costs 1 % of the bucket time on an RTX 5090).
__device__ __forceinline__ void fk_step(uint32_t& x, uint32_t& j, uint32_t I, uint32_t mi0, uint32_t j0, uint32_t i1, uint32_t j1)
{
	if (x >= mi0) { x -= mi0; j += j0; }
	else if (x < I - i1) { x += i1; j += j1; }
	else { x += i1 - mi0; j += j0 + j1; }
}
// SKIP (passes over fewer positions than the largest prime): a prime whose next hit is in a later pass needs nothing else,
// most primes above the pass' area. (Loading, reducing and storing every prime in every pass cost 15 % of the bucket time
// with the 32 passes of I = 17 on an 8 GB GPU at lim 2^31, 17 % with 64 passes on a Titan V.) Without primes above the
// area (a 2^31 pass on a GPU with a large L2 at lim 2^31) it would only cost: loading st first delays the prime's other
// loads (1 % on an RTX 5090).
template <bool INNER, bool SKIP>
__global__ void k_buckets(DevFB fb, uint32_t logI, uint32_t logR, uint32_t jlo, uint32_t jhi, uint2* st, bool resume,
                          uint32_t* bucket, uint32_t* count, uint32_t cap, unsigned long long* dropped,
                          uint32_t jin, uint32_t xlo, uint32_t xhi, SkipC sk)
{
	const uint32_t I = 1u << logI, shift = logI - logR, rmask = (1u << logR) - 1;
	for (int k = fb.nsmall + fb.nline + blockIdx.x * blockDim.x + threadIdx.x; k < fb.n; k += gridDim.x * blockDim.x) {
		uint32_t x, j;
		if (SKIP && resume) {
			const uint2 s = st[k - fb.nsmall];
			if (s.y >= jhi) continue;
			x = s.x; j = s.y;
		}
		uint32_t R = fb.R[k];
		uint32_t p = fb.p[k];
		uint32_t mi0, j0, i1, j1;
		if (R == R_SKIP || !fk_reduce(p, R, I, mi0, j0, i1, j1)) {
			if (SKIP && st) st[k - fb.nsmall] = make_uint2(0, 0xffffffffu);      // no hits: skipped in the later passes
			continue;
		}
		uint32_t lp = fb.logp[k];
		if (!SKIP && resume) { const uint2 s = st[k - fb.nsmall]; x = s.x; j = s.y; }
		else if (!resume) { x = I >> 1; j = 0; fk_step(x, j, I, mi0, j0, i1, j1); }     // x = i + I/2: the first hit after (0,0)
		while (j < jhi) {
			if ((!INNER || j >= jin || x < xlo || x >= xhi) && !skip_pt(sk, x, j)) {
				const size_t g = ((size_t)(j - jlo) << shift) | (x >> logR);
				uint32_t slot = atomicAdd(&count[g * CPAD], 1u);
				if (slot < cap) bucket[g * cap + slot] = ((x & rmask) << 8) | lp;
				else atomicAdd(dropped, 1ull);
			}
			fk_step(x, j, I, mi0, j0, i1, j1);
		}
		if (st) st[k - fb.nsmall] = make_uint2(x, j);
	}
}


// Large primes, two passes per block over a chunk of primes: count the hits per row in shared memory, reserve each row's
// space in the global bucket with one atomic per row, then walk again and write the entries into place.
__device__ __forceinline__ bool fk_next(uint32_t& x, uint32_t& j, uint32_t I, uint32_t mi0, uint32_t j0, uint32_t i1, uint32_t j1)
{
	if (x >= mi0) { x -= mi0; j += j0; }
	else if (x < I - i1) { x += i1; j += j1; }
	else { x += i1 - mi0; j += j0 + j1; }
	return true;
}
__global__ void __launch_bounds__(1024, 1)
k_buckets2(DevFB fb, uint32_t logI, uint32_t J, const int* chunk, uint32_t* bucket, uint32_t* count, uint32_t cap,
           unsigned long long* dropped, uint32_t jin, uint32_t xlo, uint32_t xhi, SkipC sk)
{
	extern __shared__ uint32_t hist[];           // J counters
	const uint32_t I = 1u << logI;
	const int k0 = chunk[blockIdx.x], k1 = chunk[blockIdx.x + 1];
	for (uint32_t r = threadIdx.x; r < J; r += blockDim.x) hist[r] = 0;
	__syncthreads();
	for (int k = k0 + threadIdx.x; k < k1; k += blockDim.x) {
		uint32_t R = fb.R[k];
		if (R >= R_PROJ) continue;
		uint32_t mi0, j0, i1, j1;
		if (!fk_reduce(fb.p[k], R, I, mi0, j0, i1, j1)) continue;
		uint32_t x = I >> 1, j = 0;
		for (;;) { fk_next(x, j, I, mi0, j0, i1, j1); if (j >= J) break; if ((j >= jin || x < xlo || x >= xhi) && !skip_pt(sk, x, j)) atomicAdd(&hist[j], 1u); }
	}
	__syncthreads();
	for (uint32_t r = threadIdx.x; r < J; r += blockDim.x) {
		uint32_t n = hist[r];
		if (n) hist[r] = atomicAdd(&count[(size_t)r * CPAD], n);    // hist becomes this block's write cursor in row r
	}
	__syncthreads();
	for (int k = k0 + threadIdx.x; k < k1; k += blockDim.x) {
		uint32_t R = fb.R[k];
		if (R >= R_PROJ) continue;
		uint32_t mi0, j0, i1, j1;
		if (!fk_reduce(fb.p[k], R, I, mi0, j0, i1, j1)) continue;
		uint32_t lp = fb.logp[k], x = I >> 1, j = 0;
		for (;;) {
			fk_next(x, j, I, mi0, j0, i1, j1);
			if (j >= J) break;
			if ((j < jin && x >= xlo && x < xhi) || skip_pt(sk, x, j)) continue;
			uint32_t slot = atomicAdd(&hist[j], 1u);
			if (slot < cap) bucket[(size_t)j * cap + slot] = (x << 8) | lp;
			else atomicAdd(dropped, 1ull);
		}
	}
}

__device__ __forceinline__ void add_log(uint32_t* sh, uint32_t x, uint32_t lp) { atomicAdd(&sh[x >> 2], lp << ((x & 3) * 8)); }

// Variants of the row kernel: one region per row (I <= 2^15), several (I = 2^16), several with j*R above 2^32 (I >= 2^17).
enum { ONE_REGION = 0, SPLIT32 = 1, SPLIT_WIDE = 2 };
// first column >= x0 of row j hit by the entry (p, R), relative to x0 (i = j*R mod p, column x = i + I/2)
// v mod p for v < 2^32 with m = floor((2^32-1)/p) (Barrett): the quotient estimate is at most 2 too small. Integer division
// takes about 20 instructions on the GPU; this takes 5.
__device__ __forceinline__ uint32_t mod_b(uint32_t v, uint32_t p, uint32_t m)
{
	uint32_t r = v - __umulhi(v, m) * p;
	if (r >= p) r -= p;
	if (r >= p) r -= p;
	return r;
}
template <int MODE> __device__ __forceinline__ uint32_t region_start(uint32_t j, uint32_t R, uint32_t p, uint32_t m, uint32_t I, uint32_t x0)
{
	if (MODE == ONE_REGION) return mod_b(j * R + (I >> 1), p, m);                  // j < I/2, R < p < I <= 2^15
	if (MODE == SPLIT32) return mod_b(j * R + (I >> 1) + p - mod_b(x0, p, m), p, m);  // I = 2^16: still below 2^32
	// I = 2^17 .. 2^19: j < I/2 and R < p < I, so j*R needs up to 37 bits; j is split into bytes so that every intermediate
	// value stays below 2^29
	uint32_t jr = mod_b(mod_b((j >> 8) * R, p, m) * 256 + (j & 255) * R, p, m);
	return mod_b(jr + (I >> 1) + p - mod_b(x0, p, m), p, m);
}

__device__ uint32_t gcd32(uint32_t a, uint32_t b)
{
	if (!a) return b; if (!b) return a;
	int s = __ffs(a | b) - 1; a >>= __ffs(a) - 1;
	do { b >>= __ffs(b) - 1; if (a > b) { uint32_t t = a; a = b; b = t; } b -= a; } while (b);
	return a << s;
}

struct OutPair { int32_t i; uint32_t j; };      // a survivor's lattice coordinates; the host computes (a,b)

// the start (first hit at or after x0 in row j, relative to x0), modulus and logp of small entry k; start RS (no hit) for
// k >= kend and for entries without hits in the sieved rows (R_SKIP, R_PROJ: these are handled elsewhere)
template <int MODE> __device__ __forceinline__ void entry_start(const DevFB& fb, int k, int kend, uint32_t j, uint32_t I,
                                                                 uint32_t x0, uint32_t RS, uint32_t& p, uint32_t& st, uint32_t& lp)
{
	p = 1; st = RS; lp = 0;
	if (k >= kend) return;
	const uint32_t R = fb.R[k];
	if (R >= R_PROJ) return;
	p = fb.p[k]; lp = fb.logp[k]; st = region_start<MODE>(j, R, p, fb.minv[k], I, x0);
}
// -skip 1 or more, in an even row: only the odd columns are sieved (i and j even: not coprime). The region's first column x0 is
// even, so a column's parity is that of x. An odd modulus then steps 2*step from its first odd hit; an even one (a power
// of 2) has hits of one parity only, and none here if they are even.
__device__ __forceinline__ void odd_only(uint32_t& st, uint32_t& step, uint32_t RS)
{
	if (step & 1) { if (!(st & 1)) st += step; step <<= 1; }
	else if (!(st & 1)) st = RS;
}

// one block per region (blocks loop over the regions when the grid is smaller): small primes into shared memory, then the
// region's bucket, then the survivors. 3 blocks of 512 threads per SM: the shared memory (32 KB per block for I = 2^15) allows no more
// on these GPUs, and sm_86/89/120 have at most 1536 threads per SM (sm_75: 1024).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
#define ROWS_MINB 2
#else
#define ROWS_MINB 3
#endif
// Norm of a sieved side of degree d >= 2: F(i,j)/q = 2^log_scale * sum G[k] t^k u^(d-k) with t = i/(I/2), u = j/(I/2), so
// |t|, u <= 1 and |G[k]| <= 1 keep the float values in range.
struct NormPoly { float G[MAXD + 1]; int d; float invS; };

template <int MODE, bool POLY> __global__ void __launch_bounds__(512, ROWS_MINB)
k_rows(DevFB fb, uint32_t logI, uint32_t logR, uint32_t jlo, uint32_t jn, const uint32_t* bucket, const uint32_t* count, uint32_t cap,
                       int64_t a0, int64_t b0, int64_t a1, int64_t b1, float alpha, float beta, NormPoly np, float log_scale,
                       float mfb_slack, float lsc, bool dummy, long long c1, long long c0, float dummy_bits,
                       OutPair* out, unsigned int* nout, unsigned int maxout, uint32_t jin, uint32_t xlo, uint32_t xhi, bool rowskip)
{
	extern __shared__ uint32_t sh[];
	const uint32_t I = 1u << logI, RS = 1u << logR, shift = MODE == ONE_REGION ? 0 : logI - logR, rpr = 1u << shift;
	// No static shared memory: with 96 KB of shared memory per SM (sm_70), 3 blocks of exactly 32 KB fill it, and 16 bytes more (shared
	// memory is allocated in units of 256 bytes) left room for only 2 blocks.
	const uint32_t nproj = *fb.nproj, npart = *fb.npart;
	// regions of the rows jlo .. jlo+jn-1 of this pass (row 0 is not sieved); g is the region's index in the pass' buckets
	for (uint32_t g = blockIdx.x + (jlo ? 0 : rpr); g < jn * rpr; g += gridDim.x) {
	const uint32_t j = jlo + (g >> shift), x0 = MODE == ONE_REGION ? 0 : (g & (rpr - 1)) << logR;   // row, first column of the region
	// -I A-B: a region inside the inner region (rows j < jin, columns xlo .. xhi-1) is skipped (the same for the whole block);
	// one that only overlaps it is sieved, and its points inside are skipped below
	if (j < jin && x0 >= xlo && x0 + RS <= xhi) continue;
	__syncthreads();                // the previous region's survivors are read
	for (uint32_t w = threadIdx.x; w < RS / 4; w += blockDim.x) sh[w] = 0;
	uint32_t bonus = 0;             // log sum of the projective entries dividing every value of this row
	for (uint32_t t = 0; t < nproj; t++) { int k = fb.proj[t]; if (j % fb.p[k] == 0) bonus += fb.logp[k]; }
	__syncthreads();
	const bool ev = rowskip && !(j & 1);     // -skip: an even row, only its odd columns are sieved
	// tiny primes (p < tiny, default 64): all threads share each prime. Larger primes have too few hits in a region for all
	// threads to share them (in tests, the rows took twice as long with tiny 1024 as with 64).
	// Here and for the medium primes, the lanes of a warp first compute the starts of up to 32 entries, one each, and pass
	// them around with shuffles: a start costs as much as a few hits, so all lanes computing the same one was most of the
	// work (rows at I = 17: Titan V 142 -> 119 ms, RTX 3060 Ti 264 -> 205 ms, with the medium primes shared by warps).
	const uint32_t lane = threadIdx.x & 31;
	for (int k0 = 0; k0 < fb.ktiny; k0 += 32) {
		uint32_t p, st, lp;
		entry_start<MODE>(fb, k0 + (int)lane, fb.ktiny, j, I, x0, RS, p, st, lp);
		if (ev) odd_only(st, p, RS);
		for (int e = 0; e < min(32, fb.ktiny - k0); e++) {
			const uint32_t pe = __shfl_sync(0xffffffffu, p, e), le = __shfl_sync(0xffffffffu, lp, e);
			for (uint32_t x = __shfl_sync(0xffffffffu, st, e) + threadIdx.x * pe; x < RS; x += blockDim.x * pe) add_log(sh, x, le);
		}
	}
	// partial entries (prime powers whose hits are only in the rows j = 0 mod p^e): all threads share each one
	for (uint32_t t = 0; t < npart; t++) {
		const uint4 e = fb.part[t];
		if (j % e.z) continue;
		uint32_t m2 = e.x, start = region_start<MODE>(j / e.z, e.y, m2, 0xffffffffu / m2, I, x0);
		if (ev) odd_only(start, m2, RS);
		for (uint32_t x = start + threadIdx.x * m2; x < RS; x += blockDim.x * m2) add_log(sh, x, e.w);
	}
	// medium primes (tiny <= p < med, default 2048): one warp each, whose lanes share the hits. With one thread per prime the
	// threads with the smallest of these primes (up to RS/tiny hits each) worked long after the others, and that loop took
	// two thirds of the rows' time (RTX 4090, I = 16: rows 23 -> 12 ms; groups of 8 lanes above 1024 gained nothing). With
	// the starts computed once per warp, med 2048 was 11 % faster than 1024 at I = 17 on an RTX 3060 Ti, 2 % on a
	// GTX 1070 Ti, 1 % slower on a Titan V.
	{
		const uint32_t warp = threadIdx.x >> 5, nwarp = blockDim.x >> 5;
		for (int k0 = fb.ktiny + 32 * (int)warp; k0 < fb.kmed; k0 += 32 * (int)nwarp) {
			uint32_t p, st, lp;
			entry_start<MODE>(fb, k0 + (int)lane, fb.kmed, j, I, x0, RS, p, st, lp);
			if (ev) odd_only(st, p, RS);
			for (int e = 0; e < min(32, fb.kmed - k0); e++) {
				const uint32_t pe = __shfl_sync(0xffffffffu, p, e), le = __shfl_sync(0xffffffffu, lp, e);
				for (uint32_t x = __shfl_sync(0xffffffffu, st, e) + lane * pe; x < RS; x += 32 * pe) add_log(sh, x, le);
			}
		}
	}
	// other small primes (p >= med): one thread each (entries are sorted by p; at most RS/med hits each)
	for (int k = fb.kmed + threadIdx.x; k < fb.nsmall; k += blockDim.x) {
		uint32_t p = fb.p[k];
		uint32_t R = fb.R[k];
		if (R >= R_PROJ) continue;
		uint32_t lp = fb.logp[k], st = region_start<MODE>(j, R, p, fb.minv[k], I, x0);
		if (ev) odd_only(st, p, RS);
		for (uint32_t x = st; x < RS; x += p) add_log(sh, x, lp);
	}
	// line primes (I <= p < -line): at most one hit per row, at x = (j*R + I/2) mod p (the Franke-Kleinjung walk of the
	// buckets enumerates the same points; R = 0 has only non-coprime ones). Testing each such prime in each region is
	// cheaper than its bucket entries for p up to a few times I: a bucket entry costs two L2 transactions (count atomic,
	// scattered store), the test one reduction. The quotient comes from a float reciprocal and is corrected exactly.
	for (int k = fb.nsmall + threadIdx.x; k < fb.nsmall + fb.nline; k += blockDim.x) {
		const uint32_t R = fb.R[k];
		if (R == 0 || R >= R_PROJ) continue;
		const uint32_t p = fb.p[k];
		const uint64_t t = (uint64_t)j * R + (I >> 1);
		const uint64_t qt = (uint64_t)((float)t * __frcp_rn((float)p));
		int64_t r = (int64_t)t - (int64_t)(qt * p);
		while (r < 0) r += p;
		while (r >= (int64_t)p) r -= p;
		const uint32_t x = (uint32_t)r - x0;
		if (x < RS && !(ev && !(x & 1))) add_log(sh, x, fb.logp[k]);
	}
	// large primes from the bucket of this region
	uint32_t n = min(count[(size_t)g * CPAD], cap);
	const uint32_t* bk = bucket + (size_t)g * cap;
	for (uint32_t k = threadIdx.x; k < n; k += blockDim.x) { uint32_t e = bk[k]; add_log(sh, e >> 8, e & 255); }
	__syncthreads();
	// survivors
	const uint8_t* bytes = (const uint8_t*)sh;
	const float bj = beta * (float)j - alpha * ((float)(I >> 1) - (float)x0);   // value/q = alpha*i + beta*j, i = x0 + x - I/2
	float hc[MAXD + 1], t0 = 0;     // POLY: the row's polynomial in t, coefficient k = G[k] u^(d-k)
	if (POLY) {
		const float u = (float)j * np.invS;
		float pw = 1.f;
#pragma unroll
		for (int k = MAXD; k >= 0; k--) { if (k <= np.d) { hc[k] = np.G[k] * pw; pw *= u; } else hc[k] = 0.f; }
		t0 = ((float)x0 - (float)(I >> 1)) * np.invS;
	}
	const uint32_t xs = ev ? 2 : 1;   // -skip: only the odd columns of an even row
	for (uint32_t x = threadIdx.x * xs + (xs - 1); x < RS; x += blockDim.x * xs) {
		if (j < jin && x0 + x >= xlo && x0 + x < xhi) continue;
		float lv;                       // log2 of the value/q scaled by 2^-log_scale
		if (POLY) {
			const float t = fmaf((float)x, np.invS, t0);
			float v = hc[MAXD];
#pragma unroll
			for (int k = MAXD - 1; k >= 0; k--) v = fmaf(v, t, hc[k]);
			v = fabsf(v);
			if (v >= 1e-30f) lv = __log2f(v);
			else {
				// Below about 2^-100 (near the origin or a real root; degree 7 at I = 17: values below about 2^57) the float
				// terms underflow: again in double, so that these small, very smooth values are not lost.
				const double td = ((double)x0 + (double)x - (double)(I >> 1)) * (double)np.invS, ud = (double)j * (double)np.invS;
				double hd[MAXD + 1], pd = 1.0;
#pragma unroll
				for (int k = MAXD; k >= 0; k--) { if (k <= np.d) { hd[k] = (double)np.G[k] * pd; pd *= ud; } else hd[k] = 0.0; }
				double vd = hd[MAXD];
#pragma unroll
				for (int k = MAXD - 1; k >= 0; k--) vd = fma(vd, td, hd[k]);
				lv = (float)log2(fmax(fabs(vd), 1e-300));
			}
		} else lv = __log2f(fmaxf(fabsf(fmaf(alpha, (float)x, bj)), 1e-30f));
		const float thr = (lv + log_scale - mfb_slack) * lsc;   // value/q = 2^(lv + log_scale); lsc: the log scale of the bytes
		const float sum = (float)(bytes[x] + bonus);
		if (sum < thr) continue;
		int64_t i = (int64_t)(x0 + x) - (int64_t)(I >> 1);
		int64_t b = i * b0 + (int64_t)j * b1;
		if (b == 0) continue;
		int64_t a = i * a0 + (int64_t)j * a1;
		if (gcd32((uint32_t)(i < 0 ? -i : i), j) != 1) continue;
		if (b < 0) { a = -a; b = -b; }
		if (dummy && log2(fabs((double)c1 * (double)a + (double)c0 * (double)b) + 1) >= dummy_bits) continue;
		unsigned int slot = atomicAdd(nout, 1u);
		if (slot < maxout) { out[slot].i = (int32_t)i; out[slot].j = j; }
	}
	}
}

// ---------------------------------------------------------------------------------------------------------------- host

int main(int argc, char** argv)
{
	const char* polyf = nullptr; const char* outf = nullptr; const char* qfile = nullptr;
	int logI = 15, logIin = 0; uint64_t lim = 25000000; int mfb = 56; double slack = 12;   // logIin: A of -I A-B (0: none)
	uint64_t q0 = 0, q1 = 0; long nrandom = 0; uint32_t tiny = 64, med = 2048; long long line_opt = -1; int verbose = 0; double dummy_bits = 0; int oldbuckets = 1;
	int skip_level = 3, noscale = 0;   // see -skip, -noscale
	bool nosym = false;                // see -nosym
	int lanes = 1, bblocks = 0, rblocks = 0; double progress_s = 60; int side = -1; const char* dumpfb = nullptr; double maxout_m = 16;
	long nparts_opt = 0;
	int nthreads = (int)std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
	// checkpoints: -ckpt FILE names the checkpoint (under BOINC always on, default "gpusieve.ckpt" in the slot directory);
	// -resume continues a standalone run from it. -device N: the CUDA device (BOINC: the client's assignment wins).
	const char* ckptf = nullptr; bool resume = false; bool compact = false; double ckpt_s = 60; int device = -1;
	if (gs_boinc_init()) return 1;
	const bool boinc = gs_boinc_managed();
	if (boinc) {
		progress_s = 600;
		// the host threads only work at startup (factor base, special-q roots); stay within what the client gives the task,
		// but use a few cores for that burst
		const double nc = gs_boinc_ncpus();
		nthreads = (int)std::max(1.0, std::min<double>(nthreads, std::max(4.0, nc)));
	}
	for (int k = 1; k < argc; k++) {
		std::string s = argv[k];
		auto nxt = [&]() { if (k + 1 >= argc) { fprintf(stderr, "missing value for %s\n", s.c_str()); exit(1); } return argv[++k]; };
		if (s == "-poly") polyf = nxt(); else if (s == "-out") outf = nxt(); else if (s == "-qfile") qfile = nxt();
		else if (s == "-I") {
			const char* v = nxt(); char* e;
			long a = strtol(v, &e, 10), b = a;
			const bool range = e != v && *e == '-';
			if (range) { const char* w = e + 1; b = strtol(w, &e, 10); if (e == w) e = (char*)w - 1; }
			if (e == v || *e) { fprintf(stderr, "-I takes N or A-B (for example 17 or 16-18), not %s\n", v); return 1; }
			if (range && (a < 10 || a >= b)) { fprintf(stderr, "-I A-B needs 10 <= A < B <= 19\n"); return 1; }
			logIin = range ? (int)a : 0;
			logI = (int)b;
		}
		else if (s == "-lim") lim = strtoull(nxt(), 0, 10);
		else if (s == "-mfb") mfb = atoi(nxt()); else if (s == "-slack") slack = atof(nxt());
		else if (s == "-q0") q0 = strtoull(nxt(), 0, 10); else if (s == "-q1") q1 = strtoull(nxt(), 0, 10);
		else if (s == "-random") nrandom = atol(nxt()); else if (s == "-tiny") tiny = atoi(nxt()); else if (s == "-med") med = atoi(nxt()); else if (s == "-line") line_opt = atoll(nxt());
		else if (s == "-dummybits") dummy_bits = atof(nxt());
		else if (s == "-twopass") oldbuckets = 0;
		else if (s == "-lanes") lanes = std::max(1, std::min(2, atoi(nxt())));
		else if (s == "-bblocks") bblocks = atoi(nxt()); else if (s == "-rblocks") rblocks = atoi(nxt());
		else if (s == "-v") verbose = 1;
		else if (s == "-progress") progress_s = atof(nxt());
		else if (s == "-ckpt") ckptf = nxt();
		else if (s == "-ckpt-interval") ckpt_s = atof(nxt());
		else if (s == "-resume") resume = true;
		else if (s == "-compact") compact = true;
		else if (s == "-device" || s == "--device") device = atoi(nxt());
		else if (s == "-side") side = atoi(nxt());
		else if (s == "-threads") nthreads = std::max(1, atoi(nxt()));
		else if (s == "-dumpfb") dumpfb = nxt();
		else if (s == "-maxout") maxout_m = atof(nxt());
		else if (s == "-parts") nparts_opt = atol(nxt());
		else if (s == "-skip") skip_level = std::max(0, std::min(3, atoi(nxt())));
		else if (s == "-noscale") noscale = 1;
		else if (s == "-nosym") nosym = true;
		else { fprintf(stderr, "unknown option %s\n", s.c_str()); return 1; }
	}
	if (!polyf || (!dumpfb && (!outf || (!qfile && (!q0 || !q1))))) { fprintf(stderr, "usage: see the top of gpusieve.cu\n"); return 1; }
	// BOINC: logical file names; the checkpoint lives in the slot directory and is always used
	polyf = gs_boinc_resolve(polyf);
	if (outf) outf = gs_boinc_resolve(outf);
	if (qfile) qfile = gs_boinc_resolve(qfile);
	if (boinc) { if (!ckptf) ckptf = "gpusieve.ckpt"; resume = true; }
	// the CUDA device: the client's assignment, else -device, else 0
	size_t gpu_total = 0;
	{
		const int bd = gs_boinc_gpu_device();
		if (bd >= 0) device = bd;
		if (device < 0) device = 0;
		int ndev = 0; CHECK(cudaGetDeviceCount(&ndev));
		if (device >= ndev) { fprintf(stderr, "device %d requested, %d present\n", device, ndev); gs_boinc_finish(1); }
		CHECK(cudaSetDevice(device));
		cudaDeviceProp pr; CHECK(cudaGetDeviceProperties(&pr, device));
		fprintf(stderr, "GPU %d: %s, compute capability %d.%d, %d SMs, %.1f GB\n", device, pr.name, pr.major, pr.minor,
			pr.multiProcessorCount, pr.totalGlobalMem / 1e9);
		gpu_total = pr.totalGlobalMem;
	}
	Poly P = read_poly(polyf);
	// the sieved side and the other (linear) side
	if (side < 0) side = P.alg_deg >= 2 ? 1 : 0;
	if (side != 0 && side != 1) { fprintf(stderr, "-side must be 0 or 1\n"); return 1; }
	std::vector<std::string> other;                  // the other side's c0, c1 (empty: none)
	if (side == 0) {
		if (P.Y0s.empty()) { fprintf(stderr, "no Y0 in %s\n", polyf); return 1; }
		if (P.alg_deg >= 2) { fprintf(stderr, "%s: the algebraic side has degree %d; the side that is not sieved must be linear "
		                                      "(sieve it with -side 1)\n", polyf, P.alg_deg); return 1; }
		g_spoly = {P.Y0s, P.Y1s};
		if (P.alg_deg >= 0) other = {P.c[0], P.c[1]};
	} else {
		if (P.alg_deg < 1) { fprintf(stderr, "%s: no algebraic side to sieve\n", polyf); return 1; }
		g_spoly.assign(P.c, P.c + P.alg_deg + 1);
		if (!P.Y0s.empty()) other = {P.Y0s, P.Y1s};
	}
	for (std::string& s : g_spoly) if (s.empty()) s = "0";
	for (std::string& s : other) if (s.empty()) s = "0";
	const int sdeg = (int)g_spoly.size() - 1;
	const bool poly_norm = sdeg >= 2;
	{
		Side S{{}, true}; for (const std::string& s : g_spoly) S.c.push_back((double)strtold(s.c_str(), nullptr));
		g_sides.push_back(S);
		if (!other.empty()) g_sides.push_back({{(double)strtold(other[0].c_str(), nullptr), (double)strtold(other[1].c_str(), nullptr)}, false});
	}
	// the other side is a dummy whose values are checked if its coefficients fit into 64 bits
	bool dummy = false; long long dc0 = 0, dc1 = 0;
	if (!other.empty() && dummy_bits > 0) {
		errno = 0; char *e0, *e1;
		dc0 = strtoll(other[0].c_str(), &e0, 10); dc1 = strtoll(other[1].c_str(), &e1, 10);
		dummy = errno == 0 && *e0 == 0 && *e1 == 0;
	}
	{
		char buf[64]; snprintf(buf, sizeof buf, "a dummy, |value| < 2^%g", dummy_bits);
		fprintf(stderr, "sieving side %d (degree %d) with the special-q on it; side %d: %s\n", side, sdeg, 1 - side,
			other.empty() ? "absent" : dummy ? buf : dummy_bits > 0 ? "not checked (coefficients above 64 bits)" : "not checked (-dummybits 0)");
	}
	// a symmetric sieved side: one special-q root per orbit, canonical pairs (absym.h). Not with -qfile (las' special-q are
	// taken as they are) or a checked dummy side (its values have no such symmetry).
	uint32_t sym = absym::NONE;
	{
		const uint32_t found = poly_norm ? absym::detect(g_spoly, P.skew) : absym::NONE;
		if (found && !nosym && !qfile && !dummy) {
			sym = found;
			fprintf(stderr, "side %d is symmetric (%s): sieving the special-q roots that are the least of their orbit, writing one "
				"pair per orbit (expand the store with abexpand)\n", side, absym::name(sym));
		} else if (found)
			fprintf(stderr, "side %d is symmetric (%s), not used (%s)\n", side, absym::name(found),
				nosym ? "-nosym" : qfile ? "-qfile" : "the dummy side is checked");
	}
	if (logI < 10 || logI > 19) { fprintf(stderr, "-I must be between 10 and 19\n"); return 1; }
	if (logIin && qfile) { fprintf(stderr, "-I A-B cannot be used with -qfile\n"); return 1; }
	const uint32_t I = 1u << logI;
	// -I A-B: the inner region (that of -I A) in columns x = i + I/2 (its rows j < Jin are set per special-q)
	const uint32_t Iin = logIin ? 1u << logIin : 0, xin_lo = (I - Iin) >> 1, xin_hi = (I + Iin) >> 1;
	if (logIin) fprintf(stderr, "sieve region: -I %d without the region of -I %d (columns %u .. %u of the rows below its J)\n",
		logI, logIin, xin_lo, xin_hi - 1);
	const uint32_t logR = std::min(logI, 15), RS = 1u << logR, rpr = I >> logR;   // bucket regions: rpr per row, RS columns
	if (!oldbuckets && rpr > 1) { fprintf(stderr, "-twopass needs I <= 15\n"); return 1; }
	auto t_start = std::chrono::steady_clock::now();

	// factor base: primes up to lim; prime powers below I for the small primes. The large entries (p >= I, nearly all of
	// them: 203M at lim 2^32) are built in chunks of the range by a segmented sieve, a batch of chunks at a time on the
	// host threads, and each batch is copied to the GPU while the next is built. So the host holds only two batches
	// (under 100 MB) instead of the whole factor base: building it whole (12 bytes per entry, its chunks and their concatenation
	// at once, then a 4-byte copy of the moduli kept for the run) took 4.5 GB at lim 2^32 and kept 1 GB.
	if (lim >= (1ull << 32)) { fprintf(stderr, "lim must be below 2^32\n"); return 1; }
	const std::vector<uint32_t> sieve_primes = base_primes((uint32_t)sqrtl((long double)lim) + 2);
	struct E { uint32_t p, base, y0, y1; };          // (logs: k_logp, once the scale is known)
	std::vector<E> small;
	{
		std::vector<uint32_t> sp;                        // primes below I (and up to lim)
		seg_primes(2, std::min<uint64_t>(I, lim + 1), sieve_primes, sp);
		if (!poly_norm) {       // linear: (y1, y0) = (c1, c0) mod p^k
			for (uint32_t p : sp)
				for (uint64_t pk = p; pk < I; pk *= p)
					small.push_back({(uint32_t)pk, p, (uint32_t)mod_str(g_spoly[0], pk), (uint32_t)mod_str(g_spoly[1], pk)});
		} else {                // degree >= 2: one entry per root, (y1, y0) = (1, -r) or (-s, 1) mod p^k
			uint64_t f[MAXD + 1], rv[MAXD + 1];
			std::vector<uint64_t> roots, s;
			for (uint32_t p : sp) {
				spoly_mod(p, f);
				if (!roots_mod_p(f, sdeg, p, roots)) { fprintf(stderr, "every value of the sieved side is divisible by %u: not sieved\n", p); continue; }
				const bool proj = f[sdeg] == 0;
				for (uint64_t m = p; m < I && !roots.empty(); m *= p) {      // affine roots mod p^k, lifted from those mod p^(k-1)
					if (m > p) { spoly_mod(m, f); roots = lift_roots(f, sdeg, m, p, roots); }
					for (uint64_t r : roots) small.push_back({(uint32_t)m, p, (uint32_t)((m - r) % m), 1});
				}
				s.assign(proj ? 1 : 0, 0);                                    // projective: roots s = 0 mod p of the reversed polynomial
				for (uint64_t m = p; m < I && !s.empty(); m *= p) {
					if (m > p) { spoly_mod(m, f); for (int k = 0; k <= sdeg; k++) rv[k] = f[sdeg - k]; s = lift_roots(rv, sdeg, m, p, s); }
					for (uint64_t x : s) small.push_back({(uint32_t)m, p, 1, (uint32_t)((m - x) % m)});
				}
			}
		}
	}
	// small entries sorted by modulus (prime powers of tiny primes stay tiny)
	std::sort(small.begin(), small.end(), [](const E& x, const E& y) { return x.p < y.p; });
	const int nsmall = (int)small.size();
	// line-sieved large entries: I <= p < line_lim (below 2^20, so that j*R stays far below the float quotient's limits).
	// Default 2^17 for I <= 2^16 (RTX 4090: 7 % faster at I = 16, 12 % at 15, 24 % at 13; T4: 2 % at 16, 0 at 15); none for
	// larger I, whose rows have several regions, each of which tests every line prime again (I = 17, 4090: 13 % slower).
	uint64_t line_lim = line_opt >= 0 ? (uint64_t)line_opt : logI <= 16 ? (1u << 17) : 0;
	line_lim = std::min<uint64_t>(line_lim, 1u << 20);
	if (line_lim <= I) line_lim = 0;
	// The large entries' count is known only once they are built (the roots of each prime on a side of degree >= 2), so
	// the GPU arrays start at an estimate: the primes in [I, lim] by the logarithmic integral (above the prime count in
	// this range), 1 % and 100000 more. Each prime has on average one root on an irreducible side; should the entries
	// still exceed it, the arrays grow.
	size_t lcap = 0;
	const uint64_t llo = I, lhi = lim + 1;
	if (llo < lhi) {
		const int N = 1 << 16; const double u0 = log((double)llo), u1 = log((double)lhi), h = (u1 - u0) / N;
		double li = 0;          // integral of dt / ln t = integral of e^u / u du, Simpson
		for (int t = 0; t <= N; t++) { const double u = u0 + t * h; li += (t == 0 || t == N ? 1 : t & 1 ? 4 : 2) * exp(u) / u; }
		li *= h / 3;
		lcap = (size_t)(li * 1.01) + 100000;
	}
	if ((size_t)nsmall + lcap >= (1ull << 31)) { fprintf(stderr, "factor base too large (about %zu entries)\n", nsmall + lcap); return 1; }
	FILE* dumpf = nullptr;
	if (dumpfb) {           // debug: the factor base as "modulus prime y1 y0" (hits: modulus | y1*a + y0*b)
		dumpf = fopen(dumpfb, "w"); if (!dumpf) { perror(dumpfb); return 1; }
		for (const E& e : small) fprintf(dumpf, "%u %u %u %u\n", e.p, e.base, e.y1, e.y0);
	}
	DevFB fb; fb.n = 0; fb.nsmall = nsmall; fb.proj = fb.nproj = fb.npart = nullptr; fb.part = nullptr;   // (fb.n: below, when known)
	// GPU memory that does not shrink with more passes: the factor base (p, y0, y1, logp: 13 bytes per entry; base and the
	// Barrett constant of the small entries: 8 more each), each lane's R (and the small entries' projective/partial lists)
	// and the two survivor buffers. A GPU without room for it in all can never run this; then fail instead of retrying (an
	// allocation that fails later, with the room there in all, means other programs hold the memory: a temporary exit).
	// Checked for the estimate before the factor base is built and again whenever its arrays grow.
	auto check_fits = [&](size_t nent) {
		const double fixed_bytes = 13.0 * nent + 8.0 * nsmall + lanes * (4.0 * nent + 20.0 * nsmall) + 16.0 * std::min<double>(maxout_m * 1048576.0, 4e9);
		if (fixed_bytes > 0.9 * (double)gpu_total) {
			fprintf(stderr, "the GPU has %.2f GB; the factor base and survivor buffers alone need %.2f GB (lower -lim or -maxout)\n",
				gpu_total / 1e9, fixed_bytes / 1e9);
			gs_boinc_finish(1);
		}
	};
	if (!dumpf) check_fits(nsmall + lcap);
	fb.ktiny = (int)(std::find_if(small.begin(), small.end(), [&](const E& e) { return e.p >= tiny; }) - small.begin());
	med = std::max(med, tiny);
	fb.kmed = (int)(std::find_if(small.begin(), small.end(), [&](const E& e) { return e.p >= med; }) - small.begin());
	// (base only for the small entries: a large entry is a prime, its own base. R: each lane allocates its own below.
	// logp: computed on the GPU by k_logp once the special-q, and with them the scale of the logs, are known.)
	size_t fbcap = dumpf ? 0 : nsmall + lcap;        // entries the GPU arrays hold
	fb.R = nullptr; fb.p = fb.y0 = fb.y1 = fb.base = fb.minv = nullptr; fb.logp = nullptr;
	if (!dumpf) {
		CHECK(cudaMalloc(&fb.p, fbcap * 4)); CHECK(cudaMalloc(&fb.base, (size_t)std::max(nsmall, 1) * 4)); CHECK(cudaMalloc(&fb.y0, fbcap * 4));
		CHECK(cudaMalloc(&fb.y1, fbcap * 4)); CHECK(cudaMalloc(&fb.logp, fbcap));
		std::vector<uint32_t> a(nsmall), b(nsmall), c(nsmall), d(nsmall);
		for (int t = 0; t < nsmall; t++) { a[t] = small[t].p; b[t] = small[t].base; c[t] = small[t].y0; d[t] = small[t].y1; }
		CHECK(cudaMemcpy(fb.p, a.data(), (size_t)nsmall * 4, cudaMemcpyHostToDevice));
		CHECK(cudaMemcpy(fb.base, b.data(), (size_t)nsmall * 4, cudaMemcpyHostToDevice));
		CHECK(cudaMemcpy(fb.y0, c.data(), (size_t)nsmall * 4, cudaMemcpyHostToDevice));
		CHECK(cudaMemcpy(fb.y1, d.data(), (size_t)nsmall * 4, cudaMemcpyHostToDevice));
		std::vector<uint32_t> mv(std::max(nsmall, 1));      // Barrett constants (mod_b) of the small entries
		for (int t = 0; t < nsmall; t++) mv[t] = 0xffffffffu / small[t].p;
		CHECK(cudaMalloc(&fb.minv, mv.size() * 4)); CHECK(cudaMemcpy(fb.minv, mv.data(), mv.size() * 4, cudaMemcpyHostToDevice));
	}
	// the large entries, a batch of chunks at a time: while the host threads build one batch, the main thread copies the
	// previous one to the GPU. Besides the entries, each chunk counts those below line_lim (the entries are sorted, so
	// these give nline) and sums 1/p of those at or above it (the bucket-sieved ones: the expected bucket fill). -twopass
	// keeps the moduli on the host for its chunking.
	size_t nlg = 0;
	int nline = 0;
	double inv_sum = 0;
	std::vector<uint32_t> fp_tp;                     // -twopass: the large moduli
	if (!oldbuckets) fp_tp.reserve(lcap);
	if (llo < lhi) {
		const size_t nchunk = 4096, batch = std::max<size_t>(32, 4 * (size_t)nthreads);
		struct Chunk { std::vector<uint32_t> p, y0, y1; int nl = 0; double inv = 0; };
		std::vector<Chunk> part[2] = {std::vector<Chunk>(batch), std::vector<Chunk>(batch)};
		// grow the GPU arrays to hold at least `need` entries (copies on the GPU, one array at a time; rare: only if the
		// estimate was low)
		auto grow = [&](size_t need) {
			const size_t nc = std::max(need, fbcap + fbcap / 8);
			check_fits(nc);
			auto re = [&](auto*& ptr, size_t elem) {
				void* np = nullptr; CHECK(cudaMalloc(&np, nc * elem));
				CHECK(cudaMemcpy(np, ptr, (nsmall + nlg) * elem, cudaMemcpyDeviceToDevice));
				CHECK(cudaFree(ptr)); ptr = (std::remove_reference_t<decltype(ptr)>)np;
			};
			re(fb.p, 4); re(fb.y0, 4); re(fb.y1, 4); re(fb.logp, 1);
			fprintf(stderr, "factor base: more entries than estimated, GPU arrays grown from %zu to %zu\n", fbcap, nc);
			fbcap = nc;
		};
		auto build = [&](size_t c0, std::vector<Chunk>& P) {       // the chunks c0 .. c0 + batch - 1 into P
			parallel_for(std::min(batch, nchunk - c0), nthreads, [&](size_t t) {
				const size_t c = c0 + t;
				std::vector<uint32_t> ps;
				seg_primes(llo + (lhi - llo) * c / nchunk, llo + (lhi - llo) * (c + 1) / nchunk, sieve_primes, ps);
				Chunk& C = P[t];
				C.p.clear(); C.y0.clear(); C.y1.clear();
				if (!poly_norm) {
					C.p = ps; C.y0.resize(ps.size()); C.y1.resize(ps.size());
					for (size_t u = 0; u < ps.size(); u++) { C.y0[u] = (uint32_t)mod_str(g_spoly[0], ps[u]); C.y1[u] = (uint32_t)mod_str(g_spoly[1], ps[u]); }
				} else {
					uint64_t f[MAXD + 1]; std::vector<uint64_t> roots;
					for (uint32_t p : ps) {
						spoly_mod(p, f);
						if (!roots_mod_p(f, sdeg, p, roots)) continue;
						for (uint64_t r : roots) { C.p.push_back(p); C.y0.push_back((uint32_t)((p - r) % p)); C.y1.push_back(1); }
						if (f[sdeg] == 0) { C.p.push_back(p); C.y0.push_back(1); C.y1.push_back(0); }   // projective: (-s, 1), s = 0
					}
				}
				C.nl = 0; C.inv = 0;
				for (uint32_t p : C.p) { if (p < line_lim) C.nl++; else C.inv += 1.0 / p; }
			}, 1);     // one chunk at a time: a batch has only a few per thread
		};
		auto take = [&](size_t c0, std::vector<Chunk>& P) {        // the built chunks to the GPU (or the dump file), in order
			for (size_t t = 0; t < std::min(batch, nchunk - c0); t++) {
				Chunk& C = P[t];
				const size_t m = C.p.size();
				if (dumpf) for (size_t u = 0; u < m; u++) fprintf(dumpf, "%u %u %u %u\n", C.p[u], C.p[u], C.y1[u], C.y0[u]);
				else if (m) {
					if (nsmall + nlg + m > fbcap) grow(nsmall + nlg + m);
					const size_t at = nsmall + nlg;
					CHECK(cudaMemcpy(fb.p + at, C.p.data(), m * 4, cudaMemcpyHostToDevice));
					CHECK(cudaMemcpy(fb.y0 + at, C.y0.data(), m * 4, cudaMemcpyHostToDevice));
					CHECK(cudaMemcpy(fb.y1 + at, C.y1.data(), m * 4, cudaMemcpyHostToDevice));
				}
				if (!oldbuckets) fp_tp.insert(fp_tp.end(), C.p.begin(), C.p.end());
				nlg += m; nline += C.nl; inv_sum += C.inv;
			}
		};
		build(0, part[0]);
		for (size_t c0 = 0, b = 0; c0 < nchunk; c0 += batch, b ^= 1) {
			std::thread next;
			if (c0 + batch < nchunk) next = std::thread(build, c0 + batch, std::ref(part[b ^ 1]));
			take(c0, part[b]);
			if (next.joinable()) next.join();
		}
	}
	if ((size_t)nsmall + nlg >= (1ull << 31)) { fprintf(stderr, "factor base too large (%zu entries)\n", nsmall + nlg); return 1; }
	if (dumpf) {
		fclose(dumpf);
		fprintf(stderr, "factor base: %zu entries (%d below I) written to %s in %.1f s\n", nsmall + nlg, nsmall, dumpfb,
			std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
		return 0;
	}
	fb.n = (int)(nsmall + nlg);
	fb.nline = nline;                                // (0 when line_lim is: no entry is below it)
	// (the arrays hold fbcap entries, up to 1 % more than fb.n, or 1/8 more after growing; R only fb.n)
	const double fb_bytes = 13.0 * fbcap + 8.0 * nsmall, lane_fb_bytes = 4.0 * fb.n + 20.0 * nsmall;
	fprintf(stderr, "factor base: %d entries (%d below I = %u), set up in %.1f s\n", fb.n, nsmall, I,
		std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());


	// special-q list
	std::vector<QLattice> qs;
	if (qfile) {
		FILE* f = fopen(qfile, "r"); if (!f) { perror(qfile); return 1; }
		char line[1024]; int nbasis_diff = 0, nother = 0;
		while (fgets(line, sizeof line, f)) {
			unsigned long long q, r; long long a0, b0, a1, b1; unsigned int Ii, J; int sqside;
			if (sscanf(line, "# Sieving side-%d q=%llu; rho=%llu; a0=%lld; b0=%lld; a1=%lld; b1=%lld; I=%u; J=%u;",
			           &sqside, &q, &r, &a0, &b0, &a1, &b1, &Ii, &J) == 9) {
				if (sqside != side) { nother++; continue; }
				if (!reduce_q_fits(q, P.skew)) { fprintf(stderr, "%s: special-q %llu is too large for skew %g (the lattice reduction would overflow)\n", qfile, q, P.skew); return 1; }
				if (!qs.empty() && std::any_of(qs.begin(), qs.end(), [&](const QLattice& x) { return x.q == q && x.r == r; })) continue;   // las repeats a q after bucket resizing
				if (poly_norm) {
					uint64_t fq[MAXD + 1], v = 0; spoly_mod(q, fq);
					for (int k = sdeg; k >= 0; k--) v = gs_muladdmod(v, r, fq[k], q);
					if (v != 0) { fprintf(stderr, "%s: rho=%llu is not a root modulo q=%llu of side %d\n", qfile, r, q, side); return 1; }
				}
				qs.push_back({q, r, a0, b0, a1, b1, J});
				QLattice M = reduce_q(q, poly_norm ? r : lin_root(q), P.skew, logI);   // compare with our own reduction
				qs.back().lmax = sq_lmax(qs.back(), logI);       // with las' basis and J, which are the ones sieved
				bool same = M.r == r && M.J == J && ((M.a0 == a0 && M.b0 == b0) || (M.a0 == -a0 && M.b0 == -b0))
				            && ((M.a1 == a1 && M.b1 == b1) || (M.a1 == -a1 && M.b1 == -b1));
				if (!same) { nbasis_diff++; if (verbose) fprintf(stderr, "q=%llu: las basis (%lld,%lld) (%lld,%lld) J=%u, ours (%lld,%lld) (%lld,%lld) J=%u\n",
					q, a0, b0, a1, b1, J, (long long)M.a0, (long long)M.b0, (long long)M.a1, (long long)M.b1, M.J); }
			}
		}
		fclose(f);
		fprintf(stderr, "%zu special-q from %s; our own reduction differs from las for %d of them%s\n", qs.size(), qfile, nbasis_diff,
			nother ? " (special-q of the other side ignored)" : "");
	} else {
		std::vector<uint64_t> primes = primes_in(q0, q1);
		if (!poly_norm)       // q | c1: projective special-q, not handled
			primes.erase(std::remove_if(primes.begin(), primes.end(), [](uint64_t q) { return mod_str(g_spoly[1], q) == 0; }), primes.end());
		const bool sample = nrandom > 0 && nrandom < (long)primes.size();
		if (sample) { std::mt19937_64 g(1); std::shuffle(primes.begin(), primes.end(), g); }
		std::vector<std::pair<uint64_t, uint64_t>> qr;     // (q, root)
		if (!poly_norm) {
			if (sample) { primes.resize(nrandom); std::sort(primes.begin(), primes.end()); }
			for (uint64_t q : primes) qr.push_back({q, lin_root(q)});
		} else {              // all affine roots of each q (with -random: of random q until there are N special-q)
			for (size_t done = 0; done < primes.size() && (!sample || (long)qr.size() < nrandom); ) {
				const size_t n = sample ? std::min<size_t>(primes.size() - done, 4096) : primes.size() - done;
				std::vector<std::vector<uint64_t>> rr(n);
				parallel_for(n, nthreads, [&](size_t t) { rr[t] = spoly_roots(primes[done + t]); });
				for (size_t t = 0; t < n && (!sample || (long)qr.size() < nrandom); t++)
					for (uint64_t r : rr[t]) if (keep_root(sym, primes[done + t], r)) qr.push_back({primes[done + t], r});
				done += n;
			}
			std::sort(qr.begin(), qr.end());
		}
		uint64_t qmax = 0; for (const auto& x : qr) qmax = std::max(qmax, x.first);
		if (!reduce_q_fits(qmax, P.skew)) {
			fprintf(stderr, "special-q up to %llu are too large for skew %g (the lattice reduction would overflow): use a larger skew\n",
			        (unsigned long long)qmax, P.skew);
			return 1;
		}
		qs.resize(qr.size());
		std::atomic<long> basis_diff{0};
		parallel_for(qr.size(), nthreads, [&](size_t t) {
			qs[t] = reduce_q(qr[t].first, qr[t].second, P.skew, logI);
			if (logIin) {         // the J of -I A; the basis does not depend on I
				const QLattice M = reduce_q(qr[t].first, qr[t].second, P.skew, logIin);
				if (M.a0 != qs[t].a0 || M.b0 != qs[t].b0 || M.a1 != qs[t].a1 || M.b1 != qs[t].b1) basis_diff++;
				qs[t].Jin = M.J;
			}
		});
		if (basis_diff) { fprintf(stderr, "internal error: the basis of %ld special-q depends on I\n", (long)basis_diff); return 1; }
	}
	fprintf(stderr, "%zu special-q\n", qs.size());
	// The sieve adds logs into bytes with 32-bit atomics (add_log): a sum above 255 would wrap and carry into the next
	// point. A point's sum is about log2|F/q| at most (rounded logs, prime powers), so if the largest |F/q| of the region
	// comes near 2^255, all logs and thresholds are scaled by lscale (as las' scale): 245 / its log2. Then the logs.
	double lscale = 1;
	{
		double ml = 0; for (const QLattice& Q : qs) ml = std::max(ml, Q.lmax);
		if (ml > 245 && !noscale) {
			lscale = 245 / ml;
			fprintf(stderr, "values up to 2^%.1f: logs scaled by %.4f so that the sieve sums stay below 256\n", ml, lscale);
		}
		k_logp<<<(fb.n + 255) / 256, 256>>>(fb.base, fb.p, fb.logp, nsmall, fb.n, lscale);
		CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
	}

	// chunks of large primes with equal expected hits (about I*J/p each), for k_buckets2
	const int nchunks = 320;
	std::vector<int> hchunk; {
		const int kb = nsmall + fb.nline;     // the first bucket-sieved entry
		hchunk.push_back(kb);
		if (!oldbuckets) {
			auto fpk = [&](int k) { return fp_tp[k - nsmall]; };
			double total = 0; for (int k = kb; k < fb.n; k++) total += 1.0 / fpk(k);
			double acc = 0;
			for (int k = kb; k < fb.n; k++) { acc += 1.0 / fpk(k); if (acc >= total * hchunk.size() / nchunks && (int)hchunk.size() < nchunks) hchunk.push_back(k + 1); }
			std::vector<uint32_t>().swap(fp_tp);
		}
		hchunk.push_back(fb.n);
	}
	int* dchunk; CHECK(cudaMalloc(&dchunk, hchunk.size() * sizeof(int)));
	CHECK(cudaMemcpy(dchunk, hchunk.data(), hchunk.size() * sizeof(int), cudaMemcpyHostToDevice));
	if (!oldbuckets) CHECK(cudaFuncSetAttribute(k_buckets2, cudaFuncAttributeMaxDynamicSharedMemorySize, (I >> 1) * 4));

	// Pipeline. Each lane has its own transformed roots, buckets and row counters; special-q k uses lane k % lanes. Transform
	// and buckets run on stream sb, the rows on stream sr, so with 2 lanes the buckets of special-q k+1 are filled while the
	// rows of special-q k are sieved (they use different units: global atomics in L2, shared-memory atomics). Two output
	// slots: the host copies and writes the survivors of special-q k (stream cs) while the GPU works on the next ones.
	// Bucket capacity per region: a large prime p > I hits a region of RS columns with probability RS/p, so the expected
	// number of entries is RS * sum(1/p); the counts are close to it (entries beyond cap are counted as dropped).
	// The rows of a special-q are sieved in nparts passes of Jmax/nparts rows (nparts a power of 2), each with the buckets of
	// its own rows only; the large primes' walks continue from one pass to the next (k_buckets, st: 8 bytes per large entry).
	const uint32_t Jmax = I >> 1;
	const int nlarge = fb.n - fb.nsmall;
	const double expect = RS * inv_sum;
	const uint32_t cap = ((uint32_t)(1.3 * expect + 10 * sqrt(expect)) + 255) & ~255u;
	const unsigned int maxout = (unsigned int)std::min<double>(maxout_m * 1048576.0, 4e9);
	auto need_for = [&](uint32_t np) {
		const size_t nregp = (size_t)(Jmax / np) * rpr;
		return (size_t)lanes * nregp * ((size_t)cap + CPAD) * 4 + 2 * (size_t)maxout * sizeof(OutPair) + (size_t)(lanes * lane_fb_bytes)
		       + (np > 1 ? (size_t)lanes * nlarge * sizeof(uint2) : 0);
	};
	uint32_t nparts = 1;
	{
		size_t freeb = 0, totalb = 0; CHECK(cudaMemGetInfo(&freeb, &totalb));
		if (nparts_opt > 0) {
			if ((nparts_opt & (nparts_opt - 1)) != 0 || nparts_opt > (long)Jmax) {
				fprintf(stderr, "-parts must be a power of 2 up to %u (I/2)\n", Jmax); return 1;
			}
			nparts = (uint32_t)nparts_opt;
		} else {
			// as few passes as fit into the memory, and with at most L2/256 and at most 65536 bucket regions per pass, so that
			// the ends of the buckets being filled stay in the L2 cache. In tests, a 4.5 MB L2 was fastest with 16384 regions
			// per pass at I = 16 and 17 (1.5 times faster than one pass), a 96 MB L2 with 65536 at I = 16 to 19 (1.25 times
			// faster than 262144); more passes cost about 1 ms each.
			int l2 = 0; CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
			const size_t maxreg = std::min<size_t>((size_t)l2 / 256, 65536);
			while (nparts < Jmax && (need_for(nparts) > freeb * 0.95 || (size_t)(Jmax / nparts) * rpr > maxreg)) nparts *= 2;
		}
		const size_t need = need_for(nparts);
		fprintf(stderr, "buckets: %zu regions of %u columns (%u per row), %u entries each (expected %.0f), in %u pass%s of %u rows: "
			"%.2f GB on the GPU (%.2f GB free)\n", (size_t)Jmax * rpr, RS, rpr, cap, expect, nparts, nparts > 1 ? "es" : "",
			Jmax / nparts, need / 1e9, freeb / 1e9);
		if (need > freeb * 0.95) {
			fprintf(stderr, "not enough GPU memory%s\n", lanes > 1 ? ": try -lanes 1" : nparts_opt > 0 ? ": try a larger -parts" : "");
			// the factor base itself is already on the GPU; if the GPU as a whole has room, other programs hold the rest: retry later
			// (need counts the survivor buffers and the lanes' R; the factor base's own arrays are fb_bytes)
			if (need + fb_bytes < totalb * 0.85) gs_boinc_temporary_exit(1800, "not enough free GPU memory");
			gs_boinc_finish(1);
		}
	}
	if (!oldbuckets && nparts > 1) { fprintf(stderr, "-twopass needs a single pass (-parts 1)\n"); return 1; }
	const size_t nregp = (size_t)(Jmax / nparts) * rpr;      // bucket regions of one pass
	struct Lane { DevFB fb; uint32_t* bucket; uint32_t* count; uint2* st; cudaEvent_t rows_done; };
	std::vector<Lane> lane(lanes);
	for (Lane& L : lane) {
		L.fb = fb; CHECK(cudaMalloc(&L.fb.R, fb.n * 4));
		CHECK(cudaMalloc(&L.fb.proj, (size_t)std::max(fb.nsmall, 1) * 4)); CHECK(cudaMalloc(&L.fb.nproj, 4));
		CHECK(cudaMalloc(&L.fb.part, (size_t)std::max(fb.nsmall, 1) * 16)); CHECK(cudaMalloc(&L.fb.npart, 4));
		CHECK(cudaMalloc(&L.bucket, nregp * cap * 4)); CHECK(cudaMalloc(&L.count, nregp * CPAD * 4));
		L.st = nullptr;
		if (nparts > 1) CHECK(cudaMalloc(&L.st, (size_t)std::max(nlarge, 1) * sizeof(uint2)));
		CHECK(cudaEventCreateWithFlags(&L.rows_done, cudaEventDisableTiming));
	}
	struct Slot {
		OutPair* dout; unsigned int* dn; unsigned long long* dropped; uint32_t* drow0;    // device
		unsigned int* hn; unsigned long long* hdropped; uint32_t* hrow0;                  // pinned host
		cudaEvent_t e[6];                         // e[0..1]: transform timing; e[5]: n and dropped copied
		std::vector<cudaEvent_t> pe;              // per pass: buckets start, end, rows start, end
		uint32_t used;                            // passes of the special-q in this slot
	} slot[2];
	for (Slot& s : slot) {
		CHECK(cudaMalloc(&s.dout, (size_t)maxout * sizeof(OutPair))); CHECK(cudaMalloc(&s.dn, 4)); CHECK(cudaMalloc(&s.dropped, 8));
		CHECK(cudaMallocHost(&s.hn, 4));
		CHECK(cudaMallocHost(&s.hdropped, 8));
		CHECK(cudaMalloc(&s.drow0, 4)); CHECK(cudaMallocHost(&s.hrow0, 4));
		for (cudaEvent_t& ev : s.e) CHECK(cudaEventCreate(&ev));
		s.pe.resize(4 * (size_t)nparts);
		for (cudaEvent_t& ev : s.pe) CHECK(cudaEventCreate(&ev));
		s.used = 0;
	}
	// one pinned host buffer for the survivors: process() copies and writes one special-q at a time
	OutPair* hout; CHECK(cudaMallocHost(&hout, (size_t)maxout * sizeof(OutPair)));
	cudaStream_t sb, sr, cs;
	CHECK(cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking)); CHECK(cudaStreamCreateWithFlags(&sr, cudaStreamNonBlocking));
	CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
	int nsm = 0; CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, device));
	FILE* out = nullptr;      // opened below, fresh or resumed from a checkpoint
	std::vector<char> wbuf;
	std::vector<uint64_t> keys, ktmp; std::vector<uint8_t> cbuf;     // -compact
	// With a persistent row grid of rblocks blocks per SM, each block asks for 1/rblocks of the SM's shared memory, so that
	// exactly rblocks blocks run on every SM (otherwise the scheduler can stack them unevenly, and the SMs with more blocks
	// set the pace).
	size_t rsmem = RS;
	if (rblocks > 0) {
		int smem_sm = 0, smem_res = 0, smem_optin = 0;
		CHECK(cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
		CHECK(cudaDeviceGetAttribute(&smem_res, cudaDevAttrReservedSharedMemoryPerBlock, device));
		CHECK(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
		size_t share = (size_t)(smem_sm / rblocks - smem_res) & ~(size_t)255;
		rsmem = std::max<size_t>(RS, std::min<size_t>(share, smem_optin));
	}
	auto rows_kernel = poly_norm ? (rpr == 1 ? k_rows<ONE_REGION, true> : logI <= 16 ? k_rows<SPLIT32, true> : k_rows<SPLIT_WIDE, true>)
	                             : (rpr == 1 ? k_rows<ONE_REGION, false> : logI <= 16 ? k_rows<SPLIT32, false> : k_rows<SPLIT_WIDE, false>);
	CHECK(cudaFuncSetAttribute(rows_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rsmem));
	const double Y0d = (double)strtold(g_spoly[0].c_str(), nullptr), Y1d = (double)strtold(g_spoly[1].c_str(), nullptr);
	std::vector<long double> sc; for (const std::string& s : g_spoly) sc.push_back(strtold(s.c_str(), nullptr));
	const int bgrid = bblocks > 0 ? nsm * bblocks : (nlarge + 127) / 128;
	fprintf(stderr, "%d SMs, %d lane%s, bucket grid %d x 128, row grid %s\n", nsm, lanes, lanes > 1 ? "s" : "", bgrid,
		rblocks > 0 ? (std::to_string(nsm * rblocks) + " x 512, " + std::to_string(rsmem) + " bytes shared each").c_str()
		            : "one block per region");

	const SkipC skc = make_skip(skip_level, I);
	auto enqueue = [&](size_t k) {
		const QLattice& Q = qs[k]; Lane& L = lane[k % lanes]; Slot& s = slot[k & 1];
		if (k >= (size_t)lanes) CHECK(cudaStreamWaitEvent(sb, L.rows_done, 0));   // rows of the lane's previous special-q done
		CHECK(cudaMemsetAsync(L.fb.nproj, 0, 4, sb)); CHECK(cudaMemsetAsync(L.fb.npart, 0, 4, sb));
		CHECK(cudaMemsetAsync(s.dropped, 0, 8, sb)); CHECK(cudaMemsetAsync(s.dn, 0, 4, sb)); CHECK(cudaMemsetAsync(s.drow0, 0, 4, sb));
		CHECK(cudaEventRecord(s.e[0], sb));
		const bool small32 = Q.q < (1ull << 32) && std::max({llabs(Q.a0), llabs(Q.b0), llabs(Q.a1), llabs(Q.b1)}) < (1ll << 31);
		k_transform<<<(fb.n + 255) / 256, 256, 0, sb>>>(L.fb, Q.q, Q.a0, Q.b0, Q.a1, Q.b1, s.drow0, small32);
		CHECK(cudaEventRecord(s.e[1], sb));
		// value/q = alpha*i + beta*j with alpha = (Y1*a0 + Y0*b0)/q, beta = (Y1*a1 + Y0*b1)/q
		// (scaled by 2^-e: they can exceed the float range)
		float alpha = 0, beta = 0; int e;
		NormPoly np{}; np.d = sdeg; np.invS = 1.0f / (float)(I >> 1);
		if (!poly_norm) {
			double ad = (Y1d * (double)Q.a0 + Y0d * (double)Q.b0) / (double)Q.q, bd = (Y1d * (double)Q.a1 + Y0d * (double)Q.b1) / (double)Q.q;
			e = (int)floor(log2(std::max(fabs(ad), fabs(bd))));
			alpha = (float)ldexp(ad, -e); beta = (float)ldexp(bd, -e);
		} else {
			// F(i,j)/q = sum g[k] i^k j^(d-k) = S^d sum g[k] t^k u^(d-k) with S = I/2: G[k] = g[k] S^d 2^-e, max |G[k]| in [1, 2)
			std::vector<long double> g = homography<long double>(sc, Q.a0, Q.b0, Q.a1, Q.b1);
			long double mx = 0;
			for (long double& x : g) { x = ldexpl(x / (long double)Q.q, (logI - 1) * sdeg); mx = std::max(mx, fabsl(x)); }
			e = (int)floorl(log2l(mx));
			for (int k = 0; k <= sdeg; k++) np.G[k] = (float)ldexpl(g[k], -e);
		}
		// the passes over the rows: buckets of rows jlo .. jlo+jn-1 (stream sb), then those rows (stream sr); the next pass
		// refills the buckets only after the rows have read them
		const uint32_t Jp = Jmax / nparts;
		const bool skip = ((uint64_t)Jp << logI) < lim;     // primes above a pass' area: k_buckets SKIP
		s.used = 0;
		for (uint32_t jlo = 0; jlo < Q.J; jlo += Jp) {
			const uint32_t jn = std::min(Jp, Q.J - jlo), t = s.used++;
			if (t > 0) CHECK(cudaStreamWaitEvent(sb, L.rows_done, 0));
			CHECK(cudaMemsetAsync(L.count, 0, (size_t)jn * rpr * CPAD * 4, sb));
			CHECK(cudaEventRecord(s.pe[4 * t], sb));
			if (oldbuckets) {
				const auto kb = Q.Jin ? (skip ? k_buckets<true, true> : k_buckets<true, false>)
				                      : (skip ? k_buckets<false, true> : k_buckets<false, false>);
				kb<<<bgrid, 128, 0, sb>>>(L.fb, logI, logR, jlo, jlo + jn, L.st, t > 0, L.bucket, L.count, cap, s.dropped,
				                          Q.Jin, xin_lo, xin_hi, skc);
			} else k_buckets2<<<(int)hchunk.size() - 1, 1024, Q.J * 4, sb>>>(L.fb, logI, Q.J, dchunk, L.bucket, L.count, cap, s.dropped,
			                                                               Q.Jin, xin_lo, xin_hi, skc);
			CHECK(cudaEventRecord(s.pe[4 * t + 1], sb));
			CHECK(cudaStreamWaitEvent(sr, s.pe[4 * t + 1], 0));
			CHECK(cudaEventRecord(s.pe[4 * t + 2], sr));
			const unsigned int nr = jn * rpr - (jlo ? 0 : rpr), rgrid = rblocks > 0 ? std::min<unsigned int>(nsm * rblocks, nr) : nr;
			if (nr > 0)
				rows_kernel<<<rgrid, 512, rsmem, sr>>>(L.fb, logI, logR, jlo, jn, L.bucket, L.count, cap, Q.a0, Q.b0, Q.a1, Q.b1,
				                              alpha, beta, np, (float)e, (float)(mfb + slack), (float)lscale, dummy, dc1, dc0, (float)dummy_bits,
				                              s.dout, s.dn, maxout, Q.Jin, xin_lo, xin_hi, skip_level >= 1);
			CHECK(cudaGetLastError());
			CHECK(cudaEventRecord(s.pe[4 * t + 3], sr));
			CHECK(cudaEventRecord(L.rows_done, sr));
		}
		CHECK(cudaMemcpyAsync(s.hn, s.dn, 4, cudaMemcpyDeviceToHost, sr));
		CHECK(cudaMemcpyAsync(s.hdropped, s.dropped, 8, cudaMemcpyDeviceToHost, sr));
		CHECK(cudaMemcpyAsync(s.hrow0, s.drow0, 4, cudaMemcpyDeviceToHost, sr));
		CHECK(cudaEventRecord(s.e[5], sr));
	};

	double t_tr = 0, t_bk = 0, t_rows = 0, t_wait = 0; unsigned long long total_out = 0, total_drop = 0, positions = 0, total_trunc = 0;
	unsigned long long total_bigb = 0;     // survivors with b >= 2^32, which the .ab format cannot hold
	auto process = [&](size_t k) {
		const QLattice& Q = qs[k]; Slot& s = slot[k & 1];
		auto tw = std::chrono::steady_clock::now();
		CHECK(cudaEventSynchronize(s.e[5]));
		t_wait += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
		float ms1, ms2 = 0, ms3 = 0, m;
		cudaEventElapsedTime(&ms1, s.e[0], s.e[1]);
		for (uint32_t t = 0; t < s.used; t++) {
			cudaEventElapsedTime(&m, s.pe[4 * t], s.pe[4 * t + 1]); ms2 += m;
			cudaEventElapsedTime(&m, s.pe[4 * t + 2], s.pe[4 * t + 3]); ms3 += m;
		}
		t_tr += ms1; t_bk += ms2; t_rows += ms3;
		unsigned int n = *s.hn; unsigned long long dr = *s.hdropped;
		if (n > maxout) {
			fprintf(stderr, "q=%llu: %u survivors, only %u kept (raise -maxout)\n", (unsigned long long)Q.q, n, maxout);
			n = maxout; total_trunc++;
		}
		CHECK(cudaMemcpyAsync(hout, s.dout, (size_t)n * sizeof(OutPair), cudaMemcpyDeviceToHost, cs));
		CHECK(cudaStreamSynchronize(cs));
		// gcd(i,j) = 1 was checked on the GPU, so gcd(a,b) is 1 or q
		const int64_t q = (int64_t)Q.q;
		if (!compact) wbuf.resize((size_t)(n + 1) * 12);
		char* w = wbuf.data();
		keys.clear();                   // -compact: the keys j*I + (i + I/2) of the pairs written
		unsigned int written = 0;       // pairs written (the GPU's survivors less those dropped here)
		for (unsigned int t = 0; t < n; t++) {
			const int64_t i = hout[t].i, j = hout[t].j;
			int64_t a = i * Q.a0 + j * Q.a1, b = i * Q.b0 + j * Q.b1;
			if (b < 0) { a = -a; b = -b; }
			// symmetric side: the pair's canonical form, which is what is written (with -compact, gsc2ab makes it from the key)
			if (sym ? !absym::canon(sym, a, b) : b >= (1ll << 32)) { total_bigb++; continue; }
			if (a % q == 0 && b % q == 0) continue;
			written++;
			if (compact) { keys.push_back(((uint64_t)j << logI) | (uint64_t)(i + (I >> 1))); continue; }
			uint32_t b32 = (uint32_t)b; memcpy(w, &a, 8); memcpy(w + 8, &b32, 4); w += 12;
		}
		if (!logIin) {   // row j = 0 is not sieved; its only coprime point (i,j) = (1,0) is (a0,b0). It survives like every other point: if
			// its sieve sum (the log sum of the entries dividing its value, from k_transform) comes within mfb+slack bits of
			// log2|F(a0,b0)/q|. (Up to f764f7a it was written without this test, so a non-smooth pair per special-q on sides
			// such as x - m with a large m, where F(a0,b0) is about m*b0.) With -I A-B it is in the inner region: the run with
			// -I A wrote it.
			int64_t a = Q.a0, b = Q.b0;
			if (b < 0) { a = -a; b = -b; }
			int64_t g = a < 0 ? -a : a, y = b;
			while (y) { int64_t t = g % y; g = y; y = t; }
			const bool dummy_ok = !dummy || log2(fabs((double)dc1 * (double)a + (double)dc0 * (double)b) + 1) < dummy_bits;
			long double F = 0, pa = 1;
			for (int t = 0; t <= sdeg; t++) { long double pb = 1; for (int u = t; u < sdeg; u++) pb *= (long double)b; F += sc[t] * pa * pb; pa *= (long double)a; }
			const bool sieved_ok = F != 0 && (double)*s.hrow0 >= ((double)log2l(fabsl(F) / (long double)Q.q) - (double)(mfb + slack)) * lscale;
			int64_t ca = a, cb = b;     // its canonical form on a symmetric side
			const bool b_ok = b > 0 && (sym ? absym::canon(sym, ca, cb) : b < (1ll << 32));
			if (b_ok && g == 1 && dummy_ok && sieved_ok) {
				if (compact) keys.push_back((uint64_t)(1 + (I >> 1)));    // (i,j) = (1,0)
				else { uint32_t b32 = (uint32_t)cb; memcpy(w, &ca, 8); memcpy(w + 8, &b32, 4); w += 12; }
				written++;
			}
		}
		if (compact) {
			gsc::sort_keys(keys, ktmp);
			cbuf.clear();
			gsc::encode_block(cbuf, Q.q, Q.r, Q.a0, Q.b0, Q.a1, Q.b1, keys);
			fwrite(cbuf.data(), 1, cbuf.size(), out);
		} else fwrite(wbuf.data(), 1, w - wbuf.data(), out);
		total_out += written; total_drop += dr;
		positions += (uint64_t)I * (Q.J - 1) - (uint64_t)Iin * (std::min(Q.Jin, Q.J) > 1 ? std::min(Q.Jin, Q.J) - 1 : 0);
		if (verbose) fprintf(stderr, "q=%llu J=%u%s: %u survivors, %llu bucket entries dropped, %u pass%s, %.2f + %.2f + %.2f ms\n",
			(unsigned long long)Q.q, Q.J, logIin ? (" (inner J=" + std::to_string(Q.Jin) + ")").c_str() : "", written, dr, s.used,
			s.used > 1 ? "es" : "", ms1, ms2, ms3);
	};

	// the host stays up to two special-q ahead of the one it writes (output slot (k+2)&1 = k&1 is free only after process(k))
	// progress: a line every progress_s seconds (the last special-q written, the share done, the time left)
	// Checkpoints. After special-q k is written, the checkpoint records k+1, the output's length and the totals; it is
	// written to a temporary file and renamed, after the output has been flushed to disk, so that it never points past
	// the output. A resumed run truncates the output to the recorded length (dropping survivors written after the last
	// checkpoint) and continues with special-q k+1. The run's parameters are hashed into the checkpoint, and a checkpoint
	// of other parameters is ignored.
	uint64_t phash = 1469598103934665603ull;
	auto mix = [&](const void* d, size_t n) { for (size_t t = 0; t < n; t++) { phash ^= ((const uint8_t*)d)[t]; phash *= 1099511628211ull; } };
	{
		auto mixfile = [&](const char* f) { FILE* h = fopen(f, "rb"); if (!h) return; char buf[65536]; size_t r;
			while ((r = fread(buf, 1, sizeof buf, h)) > 0) mix(buf, r); fclose(h); };
		mixfile(polyf); if (qfile) mixfile(qfile);
		const double pv[] = {(double)side, (double)logI, (double)logIin, (double)lim, (double)mfb, slack, (double)q0, (double)q1, (double)nrandom,
		                     dummy_bits, (double)maxout, (double)tiny, (double)qs.size(), (double)compact};
		mix(pv, sizeof pv);
		if (lscale != 1) mix(&lscale, sizeof lscale);    // (so unscaled runs keep the checkpoints of earlier versions)
		if (sym) mix(&sym, sizeof sym);                  // (likewise: a checkpoint of all roots is not one of fewer)
	}
	size_t k0 = 0;
	if (ckptf && resume) {
		FILE* c = fopen(ckptf, "r");
		if (c) {
			unsigned long long h = 0, kk = 0, off = 0, to = 0, td = 0, po = 0, tt = 0, tb = 0;
			const int got = fscanf(c, "gpusieve-ckpt 1 %llx %llu %llu %llu %llu %llu %llu %llu", &h, &kk, &off, &to, &td, &po, &tt, &tb);
			fclose(c);
			uint64_t outsize = 0;
			if (got != 8 || h != phash || kk > qs.size()) fprintf(stderr, "checkpoint %s: not for this run, starting over\n", ckptf);
			else if (!gs_file_size(outf, outsize) || outsize < off)
				fprintf(stderr, "checkpoint %s: the output %s is shorter than recorded, starting over\n", ckptf, outf);
			else {
				out = fopen(outf, "r+b");
				if (!out || gs_ftruncate(out, (int64_t)off) != 0 || gs_fseek(out, (int64_t)off) != 0) {
					fprintf(stderr, "cannot resume %s\n", outf); gs_boinc_finish(1);
				}
				k0 = kk; total_out = to; total_drop = td; positions = po; total_trunc = tt; total_bigb = tb;
				fprintf(stderr, "resuming from checkpoint %s: special-q %zu of %zu, %llu survivors so far\n", ckptf, k0, qs.size(), to);
			}
		}
	}
	if (!out) {
		out = fopen(outf, "wb");
		if (!out) { fprintf(stderr, "cannot write %s\n", outf); gs_boinc_finish(1); }
		// header: version 1, the side whose factors NFS_factory rebuilds (the other side; NFS_factory checks the sieved one)
		// and the flags: a symmetric side's canonical pairs in bits 1-2 (absym.h)
		uint32_t header[4] = {0, 1, (uint32_t)(1 - side), absym::to_flags(sym)}; memcpy(header, "NFAB", 4);
		if (compact) {     // see gsc.h: version 2 with the symmetry in bits 8-9 of the logI word (version 1 without)
			memcpy(header, "GSC1", 4);
			header[1] = sym ? 2 : 1;
			header[3] = (uint32_t)logI | (sym << 8);
		}
		fwrite(header, sizeof header, 1, out);
	}
	// flush the output to the disk (fsync fails with EINVAL on /dev/null and pipes: nothing to sync there)
	auto sync_out = [&]() {
		if (fflush(out) != 0 || (gs_fsync(out) != 0 && errno != EINVAL && errno != EROFS)) {
			fprintf(stderr, "cannot write %s: %s\n", outf, strerror(errno)); gs_boinc_finish(1);
		}
	};
	// A checkpoint that cannot be written completely is dropped (the previous one stays); either way the client is told
	// that the checkpoint is over, which also ends the critical section boinc_time_to_checkpoint() entered.
	auto write_ckpt = [&](size_t knext) {
		if (!ckptf) return;
		sync_out();
		const unsigned long long off = (unsigned long long)gs_ftell(out);
		const std::string tmp = std::string(ckptf) + ".tmp";
		bool ok = false;
		if (FILE* c = fopen(tmp.c_str(), "w")) {
			ok = fprintf(c, "gpusieve-ckpt 1 %llx %llu %llu %llu %llu %llu %llu %llu\n", (unsigned long long)phash,
			             (unsigned long long)knext, off, total_out, total_drop, positions, total_trunc, total_bigb) > 0;
			ok = fflush(c) == 0 && ok;
			ok = gs_fsync(c) == 0 && ok;
			ok = fclose(c) == 0 && ok;
		}
		if (!ok || gs_replace_file(tmp.c_str(), ckptf) != 0) {
			fprintf(stderr, "cannot write the checkpoint %s (%s); keeping the previous one\n", ckptf, strerror(errno));
			remove(tmp.c_str());
		}
		gs_boinc_checkpoint_completed();
	};
	const unsigned long long positions0 = positions;
	auto t_loop = std::chrono::steady_clock::now();
	double next_report = progress_s;
	const size_t N = qs.size();
	if (k0 < N) enqueue(k0);
	for (size_t k = k0; k < N; k++) {
		if (k + 1 < N) enqueue(k + 1);
		process(k);
		gs_boinc_fraction_done((double)(k + 1) / N);
		if (ckptf && k + 1 < N && gs_boinc_time_to_checkpoint(ckpt_s)) write_ckpt(k + 1);
		const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_loop).count();
		if (progress_s > 0 && el >= next_report && k + 1 < N) {
			next_report = el + progress_s;
			const double left = el / (k + 1 - k0) * (N - k - 1);
			fprintf(stderr, "q=%llu: %zu of %zu special-q (%.1f %%), %.1f ms per q, %llu survivors (%.1f GB), %dh%02dm left\n",
				(unsigned long long)qs[k].q, k + 1, N, 100.0 * (k + 1) / N, 1000 * el / (k + 1 - k0), total_out,
				12e-9 * total_out, (int)(left / 3600), (int)fmod(left / 60, 60));
		}
	}
	sync_out();
	if (fclose(out) != 0) { fprintf(stderr, "cannot write %s\n", outf); gs_boinc_finish(1); }
	if (ckptf) { remove(ckptf); }
	double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_loop).count();
	const size_t ndone = std::max<size_t>(1, N - k0);     // special-q sieved by this run (after a resume: since the checkpoint)
	fprintf(stderr, "%zu special-q, %.3g positions, %llu survivors (%llu bucket entries dropped) in %.2f s: %.1f ms per q "
		"(transform %.2f, buckets %.2f, rows %.2f ms; host waited %.1f ms), %.3g positions/s\n", qs.size(), (double)positions,
		total_out, total_drop, sec, 1000 * sec / ndone, t_tr / ndone, t_bk / ndone, t_rows / ndone,
		1000 * t_wait / ndone, (positions - positions0) / sec);
	if (total_bigb) fprintf(stderr, "WARNING: %llu survivors with b >= 2^32%s were left out (b has 32 bits in .ab files): use smaller special-q or I\n",
		total_bigb, sym ? " in their canonical form" : "");
	if (sym) fprintf(stderr, "the output holds one pair per orbit of the %s symmetry, in canonical form: expand it with abexpand for NFS_factory\n",
		absym::name(sym));
	if (total_trunc) fprintf(stderr, "WARNING: %llu special-q had more than %u survivors (-maxout %g); the rest of their survivors were lost\n",
		total_trunc, maxout, maxout_m);
	gs_boinc_finish(0);
}
