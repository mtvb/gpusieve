// fproots.h: roots of polynomials over F_p (p < 2^63), for gpusieve's factor base and special-q: the general routine
// (x^p - x mod f, then Cantor-Zassenhaus) and fast paths for binomials c_d x^d + c_0, cyclotomic polynomials c Phi_n(x)
// (x^8 - x^7 + x^5 - x^4 + x^3 - x + 1 = Phi_15 and the like), halved cyclotomics c psi_n(y) (Phi_n(x) = x^h psi_n(x +
// 1/x): Phi_17, Phi_32, Phi_40, Phi_48, Phi_60 as octics), and any other even or reciprocal polynomial (by halving its
// degree). Host code; tests/roots_test.cpp compares the fast paths with the general routine over every prime of a range.
#pragma once
#include <cstdint>
#include <vector>
#include <algorithm>
#include <numeric>
#include <utility>
#include "gs_port.h"
#include "gsc.h"

#define FP_MAXD 8               // largest degree handled (gpusieve's MAXD)

static uint64_t invmod(uint64_t a, uint64_t m)  // m need not be prime; gcd(a,m) = 1
{
	int64_t t = 0, nt = 1; int64_t r = (int64_t)m, nr = (int64_t)(a % m);
	while (nr) { int64_t q = r / nr, tmp = t - q * nt; t = nt; nt = tmp; tmp = r - q * nr; r = nr; nr = tmp; }
	return (uint64_t)(t < 0 ? t + (int64_t)m : t);
}

#if defined(_MSC_VER)
#define FP_NOINLINE __declspec(noinline)
#else
#define FP_NOINLINE __attribute__((noinline))
#endif

// a * b mod p for p >= 2^32, kept out of line on purpose: Apple clang 21 (arm64, -O2 and -O3) vectorizes the loops of
// Fp (rem, monic, ...) with this branch inline and drops it from the vector loop, so every product mod p > 2^32 came
// out wrong there (GCC is fine). A call it cannot vectorize keeps those loops scalar; the 128-bit remainder is a
// library call (__umodti3) anyway, and p < 2^32 still takes the inline branch.
FP_NOINLINE static uint64_t fp_mulbig(uint64_t a, uint64_t b, uint64_t p) { return gs_muladdmod(a, b, 0, p); }

// ---------------------------------------------------------------- polynomials over F_p (p < 2^63), for the roots of F
struct FPol { int deg = -1; uint64_t c[2 * FP_MAXD + 1]; };     // coefficients low to high; deg -1: the zero polynomial
struct Fp {
	uint64_t p;
	uint64_t mul(uint64_t a, uint64_t b) const { return p < (1ull << 32) ? a * b % p : fp_mulbig(a, b, p); }
	uint64_t add(uint64_t a, uint64_t b) const { uint64_t s = a + b; return s >= p ? s - p : s; }
	uint64_t sub(uint64_t a, uint64_t b) const { return a >= b ? a - b : a + (p - b); }
	void trim(FPol& f) const { while (f.deg >= 0 && f.c[f.deg] == 0) f.deg--; }
	void monic(FPol& f) const {
		if (f.deg < 0) return;
		uint64_t i = invmod(f.c[f.deg], p);
		for (int k = 0; k <= f.deg; k++) f.c[k] = mul(f.c[k], i);
	}
	void rem(FPol& r, const FPol& m) const {              // r mod m, m monic
		for (int k = r.deg; k >= m.deg; k--) {
			uint64_t t = r.c[k];
			if (t) for (int s = 0; s <= m.deg; s++) r.c[k - m.deg + s] = sub(r.c[k - m.deg + s], mul(t, m.c[s]));
		}
		if (r.deg >= m.deg) r.deg = m.deg - 1;
		trim(r);
	}
	FPol mulmod(const FPol& a, const FPol& b, const FPol& m) const {
		FPol r;
		if (a.deg < 0 || b.deg < 0) return r;
		r.deg = a.deg + b.deg;
		for (int k = 0; k <= r.deg; k++) r.c[k] = 0;
		for (int x = 0; x <= a.deg; x++) if (a.c[x]) for (int y = 0; y <= b.deg; y++) r.c[x + y] = add(r.c[x + y], mul(a.c[x], b.c[y]));
		rem(r, m);
		return r;
	}
	FPol powmod(const FPol& b, uint64_t e, const FPol& m) const {
		FPol r; r.deg = 0; r.c[0] = 1;
		if (m.deg == 0) { r.deg = -1; return r; }
		for (int bit = 63 - gsc::clz64(e); bit >= 0; bit--) { r = mulmod(r, r, m); if (e >> bit & 1) r = mulmod(r, b, m); }
		return r;
	}
	FPol gcd(FPol a, FPol b) const {
		trim(a); trim(b);
		while (b.deg >= 0) { monic(b); rem(a, b); std::swap(a, b); }
		monic(a);
		return a;
	}
	FPol divexact(FPol a, const FPol& m) const {          // a / m, m monic and dividing a
		FPol q; q.deg = a.deg - m.deg;
		for (int k = a.deg; k >= m.deg; k--) {
			uint64_t t = a.c[k]; q.c[k - m.deg] = t;
			if (t) for (int s = 0; s <= m.deg; s++) a.c[k - m.deg + s] = sub(a.c[k - m.deg + s], mul(t, m.c[s]));
		}
		return q;
	}
	void split(const FPol& g, std::vector<uint64_t>& out) const {   // g monic, a product of distinct linear factors; p odd
		if (g.deg <= 0) return;
		if (g.deg == 1) { out.push_back(g.c[0] ? p - g.c[0] : 0); return; }
		for (uint64_t a = 1;; a++) {                      // Cantor-Zassenhaus: gcd(g, (x+a)^((p-1)/2) - 1)
			FPol b; b.deg = 1; b.c[0] = a % p; b.c[1] = 1;
			FPol w = powmod(b, (p - 1) / 2, g);
			if (w.deg < 0) { w.deg = 0; w.c[0] = p - 1; } else w.c[0] = sub(w.c[0], 1);
			trim(w);
			FPol h = gcd(g, w);
			if (h.deg > 0 && h.deg < g.deg) { split(h, out); split(divexact(g, h), out); return; }
		}
	}
};

// ---------------------------------------------------------------- roots of a binomial c_d x^d + c_0 over F_p
// The multiplicative group of F_p is cyclic of order p - 1, so with a = -c_0/c_d and g = gcd(d, p - 1), x^d = a has
// roots iff a^((p-1)/g) = 1, and then exactly g of them: y w^k (k = 0 .. g-1) for one root y and a primitive g-th root of
// unity w. Most primes need only that one power instead of the general routine's x^p mod f (about 30 squarings of a
// degree-d polynomial), and the others a few more powers: x^8+1 at lim 2^30 took ~1000 CPU-seconds with the general
// routine alone. Every root found is checked (c_d y^d + c_0 = 0, g distinct roots); any failure falls back to it.

static uint64_t powm(const Fp& F, uint64_t b, uint64_t e)
{
	uint64_t r = 1;
	for (; e; e >>= 1) { if (e & 1) r = F.mul(r, b); b = F.mul(b, b); }
	return r;
}

// one r-th root of b (r prime, r | p - 1, b a nonzero r-th power) by Adleman-Manders-Miller: with p - 1 = r^s t,
// r not dividing t, x = b^alpha (r alpha = 1 mod t) has x^r = b e with e in the r-Sylow subgroup, which z = rho^t (rho
// not an r-th power) generates; e = z^L with r | L (Pohlig-Hellman), so (x z^(-L/r))^r = b
static bool fp_prime_root(const Fp& F, uint64_t b, uint64_t r, uint64_t& out)
{
	const uint64_t p = F.p;
	uint64_t t = p - 1, rs = 1; int s = 0;
	while (t % r == 0) { t /= r; rs *= r; s++; }
	if (s == 0) return false;
	const uint64_t x = powm(F, b, t == 1 ? 0 : invmod(r % t, t));
	const uint64_t e = F.mul(powm(F, x, r), invmod(b, p));          // x^r / b, of order dividing r^(s-1)
	uint64_t z = 0;
	for (uint64_t rho = 2; rho < p && rho < 100000; rho++)
		if (powm(F, rho, (p - 1) / r) != 1) { z = powm(F, rho, t); break; }
	if (!z) return false;
	const uint64_t gam = powm(F, z, rs / r), zi = invmod(z, p);    // gam: of order r
	uint64_t L = 0, rk = 1;                                           // e = z^L, digit by digit in base r
	for (int i = 0; i < s; i++, rk *= r) {
		const uint64_t h = powm(F, F.mul(e, powm(F, zi, L)), rs / rk / r);
		uint64_t l = 0, gl = 1;
		while (l < r && gl != h) { gl = F.mul(gl, gam); l++; }
		if (l == r) return false;
		L += l * rk;
	}
	if (L % r) return false;
	out = F.mul(x, powm(F, zi, L / r));
	return powm(F, out, r) == b;
}

static uint64_t least_prime_factor(uint64_t n) { for (uint64_t q = 2; q * q <= n; q++) if (n % q == 0) return q; return n; }

// one g-th root of b (g | p - 1, b a nonzero g-th power): an r-th root c of b for a prime r | g, taken among c, c u, ...
// c u^(r-1) (u of order r) so that it is a (g/r)-th power (y^(g/r) is one of them for any g-th root y), then on with g/r
static bool fp_root(const Fp& F, uint64_t b, uint64_t g, uint64_t& out)
{
	const uint64_t p = F.p;
	if (g == 1) { out = b; return true; }
	const uint64_t r = least_prime_factor(g), g2 = g / r;
	uint64_t c;
	if (!fp_prime_root(F, b, r, c)) return false;
	if (g2 == 1) { out = c; return true; }
	uint64_t u = 0;
	for (uint64_t h = 2; h < p && h < 100000; h++) { const uint64_t v = powm(F, h, (p - 1) / r); if (v != 1) { u = v; break; } }
	if (!u) return false;
	for (uint64_t k = 0; k < r; k++, c = F.mul(c, u))
		if (powm(F, c, (p - 1) / g2) == 1) return fp_root(F, c, g2, out);
	return false;
}

// the distinct roots of cd x^d + c0 in F_p, ascending (p >= 2048 prime, so odd and not dividing d <= FP_MAXD; cd, c0
// nonzero mod p); false if the computation did not check out (then the general routine is used)
static bool binomial_roots(const Fp& F, uint64_t cd, uint64_t c0, int d, std::vector<uint64_t>& out)
{
	const uint64_t p = F.p;
	out.clear();
	const uint64_t a = p - F.mul(c0, cd == 1 ? 1 : invmod(cd, p));   // x^d = a
	const uint64_t g = std::gcd((uint64_t)d, p - 1), m = (p - 1) / g;
	if (powm(F, a, m) != 1) return true;                              // no roots
	if (m == 1) return false;
	const uint64_t d1 = d / g;                                        // gcd(d1, m) = 1: b = a^(1/d1) is a g-th power
	const uint64_t b = powm(F, a, d1 == 1 ? 1 : invmod(d1 % m, m));
	uint64_t y;
	if (!fp_root(F, b, g, y)) return false;
	uint64_t w = 1;                                                   // of order exactly g
	if (g > 1) {
		w = 0;
		for (uint64_t h = 2; h < p && h < 100000 && !w; h++) {
			const uint64_t v = powm(F, h, m);
			bool prim = true;
			for (uint64_t n = g; n > 1; ) { const uint64_t q = least_prime_factor(n); if (powm(F, v, g / q) == 1) prim = false; while (n % q == 0) n /= q; }
			if (prim) w = v;
		}
		if (!w) return false;
	}
	for (uint64_t k = 0; k < g; k++, y = F.mul(y, w)) {
		if (F.add(F.mul(cd, powm(F, y, (uint64_t)d)), c0) != 0) { out.clear(); return false; }
		out.push_back(y);
	}
	std::sort(out.begin(), out.end());
	if (std::adjacent_find(out.begin(), out.end()) != out.end()) { out.clear(); return false; }
	return true;
}

// ---------------------------------------------------------------- roots of a cyclotomic polynomial c Phi_n(x) over F_p
// For p not dividing n the roots of Phi_n mod p are the elements of order exactly n of F_p^*, which is cyclic of order
// p - 1: none unless n | p - 1, and then all phi(n) = d of them, zeta^k (gcd(k, n) = 1) for any one zeta of order n,
// a power h^((p-1)/n). One power per prime (most need none: p = 1 mod 15 for 1/8 of them) instead of the general
// routine's x^p mod f: Phi_15 at lim 2^30 took 98 s of factor-base setup on a T4 host. Every root found is checked
// (it is a root of the reduced polynomial, d distinct roots); any failure falls back to the general routine.

struct FpCyclo { int n, d; int8_t c[FP_MAXD + 1]; };   // Phi_n, degree d = phi(n), coefficients low to high

// Phi_n for every n with 2 <= phi(n) <= FP_MAXD (n = 3 .. 30), by Phi_n = (x^n - 1) / prod_{m | n, m < n} Phi_m
static const std::vector<FpCyclo>& fp_cyclotomics()
{
	static const std::vector<FpCyclo> tab = [] {
		std::vector<std::vector<int64_t>> phi(64);
		std::vector<FpCyclo> t;
		for (int n = 1; n < 64; n++) {
			std::vector<int64_t> a(n + 1, 0); a[n] = 1; a[0] = -1;                 // x^n - 1
			for (int m = 1; m < n; m++) {
				if (n % m) continue;
				const std::vector<int64_t>& b = phi[m];                            // monic: exact division
				const int db = (int)b.size() - 1;
				std::vector<int64_t> q(a.size() - db, 0);
				for (int k = (int)a.size() - 1; k >= db; k--) {
					const int64_t c = a[k]; q[k - db] = c;
					if (c) for (int s = 0; s <= db; s++) a[k - db + s] -= c * b[s];
				}
				a = q;
			}
			phi[n] = a;
			const int d = (int)a.size() - 1;
			if (d < 2 || d > FP_MAXD) continue;
			FpCyclo e{n, d, {}};
			for (int k = 0; k <= d; k++) e.c[k] = (int8_t)a[k];
			t.push_back(e);
		}
		return t;
	}();
	return tab;
}

// the n for which g (degree >= 2, coefficients reduced mod p) is c Phi_n(x) mod p, or 0
static int fp_cyclotomic_index(const Fp& F, const FPol& g)
{
	const uint64_t p = F.p, cd = g.c[g.deg];
	for (const FpCyclo& e : fp_cyclotomics()) {
		if (e.d != g.deg) continue;
		bool ok = true;
		for (int k = 0; k < e.d && ok; k++) {
			const uint64_t v = e.c[k] == 0 ? 0 : e.c[k] > 0 ? F.mul(cd, (uint64_t)e.c[k]) : p - F.mul(cd, (uint64_t)-e.c[k]);
			if (g.c[k] != v) ok = false;
		}
		if (ok) return e.n;
	}
	return 0;
}

// the distinct roots of g = c Phi_n(x) in F_p, ascending (p >= 2048 prime, so not dividing n <= 30); false if the
// computation did not check out (then the general routine is used)
static bool cyclotomic_roots(const Fp& F, const FPol& g, int n, std::vector<uint64_t>& out)
{
	const uint64_t p = F.p;
	out.clear();
	if ((p - 1) % (uint64_t)n) return true;                          // no element of order n
	uint64_t ell[4]; int nl = 0;                                      // the primes dividing n
	for (int m = n, q = 2; m > 1; q++) if (m % q == 0) { ell[nl++] = (uint64_t)q; while (m % q == 0) m /= q; }
	uint64_t z = 0;
	for (uint64_t h = 2; h < p && h < 100000 && !z; h++) {
		const uint64_t v = powm(F, h, (p - 1) / (uint64_t)n);
		bool prim = true;
		for (int i = 0; i < nl && prim; i++) if (powm(F, v, (uint64_t)n / ell[i]) == 1) prim = false;
		if (prim) z = v;
	}
	if (!z) return false;
	uint64_t y = z;
	for (int k = 1; k < n; k++, y = F.mul(y, z)) {
		if (std::gcd(k, n) != 1) continue;
		uint64_t v = 0;
		for (int s = g.deg; s >= 0; s--) v = F.add(F.mul(v, y), g.c[s]);
		if (v) { out.clear(); return false; }
		out.push_back(y);
	}
	std::sort(out.begin(), out.end());
	if ((int)out.size() != g.deg || std::adjacent_find(out.begin(), out.end()) != out.end()) { out.clear(); return false; }
	return true;
}

// ---------------------------------------------------------------- roots of a halved cyclotomic polynomial c psi_n(y)
// psi_n is the minimal polynomial of zeta + 1/zeta (zeta of order n), of degree phi(n)/2, with Phi_n(x) =
// x^(phi(n)/2) psi_n(x + 1/x): the degree-16 cyclotomics Phi_17, Phi_32, Phi_40, Phi_48, Phi_60 become octics this way
// (psi_17 = y^8 + y^7 - 7y^6 - 6y^5 + 15y^4 + 10y^3 - 10y^2 - 4y + 1), and psi_2n(y) = +-psi_n(-y) for odd n. For p not
// dividing n, zeta + 1/zeta is in F_p iff zeta^p is zeta or 1/zeta, so psi_n has no roots mod p unless p = +-1 mod n,
// and then all of its phi(n)/2: 2/phi(n) of the primes (1/8 for psi_17) need any work at all. For those, with e = +1
// or -1 (p = e mod n), a root alpha of t^2 - P t + 1 for P with (P^2 - 4 | p) = e lies in F_p (e = 1, order dividing
// p - 1) or has norm 1 in F_p^2 (e = -1, order dividing p + 1), so beta = alpha^((p-e)/n) has order dividing n, and
// y = beta + 1/beta = V_m(P) (m = (p-e)/n, a Lucas sequence: no F_p^2 arithmetic). beta has order exactly n iff
// V_n/l(y) != 2 for the primes l | n (beta^k = 1 iff beta^k + beta^-k = 2); then the roots are V_k(y) = beta^k +
// beta^-k for 1 <= k < n/2, gcd(k, n) = 1. Every root found is checked; any failure falls back to the general routine.

struct FpHalved { int n, d; int32_t c[FP_MAXD + 1]; };  // psi_n, degree d = phi(n)/2, coefficients low to high

// psi_n for every n >= 5 with 2 <= phi(n)/2 <= FP_MAXD (n <= 60), from Phi_n(x)/x^h = c_h + sum_k c_(h+k) (x^k + x^-k)
// and x^k + x^-k = V_k(y) (V_0 = 2, V_1 = y, V_k = y V_(k-1) - V_(k-2))
static const std::vector<FpHalved>& fp_halved_cyclotomics()
{
	static const std::vector<FpHalved> tab = [] {
		std::vector<std::vector<int64_t>> phi(64);
		std::vector<FpHalved> t;
		std::vector<std::vector<int64_t>> V(FP_MAXD + 1);                          // V_k(y), coefficients low to high
		V[0] = {2}; V[1] = {0, 1};
		for (int k = 2; k <= FP_MAXD; k++) {
			V[k].assign(k + 1, 0);
			for (size_t s = 0; s < V[k - 1].size(); s++) V[k][s + 1] += V[k - 1][s];
			for (size_t s = 0; s < V[k - 2].size(); s++) V[k][s] -= V[k - 2][s];
		}
		for (int n = 1; n < 64; n++) {
			std::vector<int64_t> a(n + 1, 0); a[n] = 1; a[0] = -1;                 // x^n - 1
			for (int m = 1; m < n; m++) {
				if (n % m) continue;
				const std::vector<int64_t>& b = phi[m];
				const int db = (int)b.size() - 1;
				std::vector<int64_t> q(a.size() - db, 0);
				for (int k = (int)a.size() - 1; k >= db; k--) {
					const int64_t c = a[k]; q[k - db] = c;
					if (c) for (int s = 0; s <= db; s++) a[k - db + s] -= c * b[s];
				}
				a = q;
			}
			phi[n] = a;
			const int D = (int)a.size() - 1, h = D / 2;
			if (n < 5 || h < 2 || h > FP_MAXD) continue;
			std::vector<int64_t> psi(h + 1, 0);
			psi[0] = a[h];
			for (int k = 1; k <= h; k++) for (size_t s = 0; s < V[k].size(); s++) psi[s] += a[h + k] * V[k][s];
			FpHalved e{n, h, {}};
			for (int k = 0; k <= h; k++) e.c[k] = (int32_t)psi[k];
			t.push_back(e);
		}
		return t;
	}();
	return tab;
}

// the n for which g (degree >= 2, coefficients reduced mod p) is c psi_n(y) mod p, or 0
static int fp_halved_index(const Fp& F, const FPol& g)
{
	const uint64_t p = F.p, cd = g.c[g.deg];
	for (const FpHalved& e : fp_halved_cyclotomics()) {
		if (e.d != g.deg || e.c[e.d] != 1) continue;
		bool ok = true;
		for (int k = 0; k < e.d && ok; k++) {
			const uint64_t v = e.c[k] == 0 ? 0 : e.c[k] > 0 ? F.mul(cd, (uint64_t)e.c[k] % p) : p - F.mul(cd, (uint64_t)-e.c[k] % p);
			if (g.c[k] != v % p) ok = false;
		}
		if (ok) return e.n;
	}
	return 0;
}

// V_m(P) mod p for the Lucas sequence V_0 = 2, V_1 = P, V_k = P V_(k-1) - V_(k-2) (Q = 1)
static uint64_t lucas_v(const Fp& F, uint64_t P, uint64_t m)
{
	if (m == 0) return 2 % F.p;
	uint64_t v0 = 2 % F.p, v1 = P;                                       // V_k, V_(k+1), k = 0
	for (int bit = 63 - gsc::clz64(m); bit >= 0; bit--) {
		const uint64_t c = F.sub(F.mul(v0, v1), P);                      // V_(2k+1)
		if (m >> bit & 1) { v0 = c; v1 = F.sub(F.mul(v1, v1), 2); }      // k -> 2k + 1
		else { v1 = c; v0 = F.sub(F.mul(v0, v0), 2); }                  // k -> 2k
	}
	return v0;
}

// the distinct roots of g = c psi_n(y) in F_p, ascending (p >= 2048 prime, so not dividing n <= 60); false if the
// computation did not check out (then the general routine is used)
static bool halved_cyclotomic_roots(const Fp& F, const FPol& g, int n, std::vector<uint64_t>& out)
{
	const uint64_t p = F.p, N = (uint64_t)n;
	out.clear();
	const uint64_t pm = p % N;
	if (pm != 1 && pm != N - 1) return true;                          // zeta + 1/zeta is not in F_p
	const bool plus = pm == 1;                                         // p = 1 mod n: beta in F_p; else norm 1 in F_p^2
	const uint64_t m = (plus ? p - 1 : p + 1) / N;
	int ell[4], nl = 0;                                                // the primes dividing n
	for (int r = n, q = 2; r > 1; q++) if (r % q == 0) { ell[nl++] = q; while (r % q == 0) r /= q; }
	std::vector<uint64_t> W(n + 1);
	for (uint64_t P = 3; P < 3 + 400 && P < p; P++) {
		const uint64_t disc = F.sub(F.mul(P, P), 4);
		if (disc == 0) continue;
		const uint64_t leg = powm(F, disc, (p - 1) / 2);              // 1: a square, p - 1: not
		if ((leg == 1) != plus) continue;
		const uint64_t y = lucas_v(F, P, m);
		W[0] = 2; W[1] = y;
		for (int k = 2; k <= n; k++) W[k] = F.sub(F.mul(y, W[k - 1]), W[k - 2]);
		if (W[n] != 2) { out.clear(); return false; }                  // beta^n = 1 by construction
		bool exact = true;
		for (int i = 0; i < nl && exact; i++) if (W[n / ell[i]] == 2) exact = false;
		if (!exact) continue;
		for (int k = 1; 2 * k < n; k++) {
			if (std::gcd(k, n) != 1) continue;
			uint64_t v = 0;
			for (int s = g.deg; s >= 0; s--) v = F.add(F.mul(v, W[k]), g.c[s]);
			if (v) { out.clear(); return false; }
			out.push_back(W[k]);
		}
		std::sort(out.begin(), out.end());
		if ((int)out.size() != g.deg || std::adjacent_find(out.begin(), out.end()) != out.end()) { out.clear(); return false; }
		return true;
	}
	return false;
}

static bool roots_mod_p(const uint64_t* f, int d, uint64_t p, std::vector<uint64_t>& out, bool general_only = false);

// ---------------------------------------------------------------- even and reciprocal polynomials: half the degree
// g(x) = h(x^2) (every odd coefficient zero): the roots are the square roots of h's roots. g(x) = x^m h(x + 1/x) (d = 2m,
// c_k = c_(d-k), c_0 != 0): the roots are those of x^2 - y x + 1 for h's roots y. h has half the degree, and its roots come
// from roots_mod_p again (any fast path of its own, else the general routine on degree d/2: ~4x cheaper than on g). For
// any even or reciprocal octic or sextic that has no fast path of its own; every root found is checked, any failure
// falls back to the general routine. kind: 1 even, 2 reciprocal, 0 neither.
static int fp_decomposable(const FPol& g)
{
	if (g.deg < 4 || g.deg % 2 || g.c[0] == 0) return 0;
	bool even = true, recip = true;
	for (int k = 1; k < g.deg; k += 2) if (g.c[k]) { even = false; break; }
	if (even) return 1;
	for (int k = 0; k <= g.deg / 2; k++) if (g.c[k] != g.c[g.deg - k]) { recip = false; break; }
	return recip ? 2 : 0;
}

static bool fp_sqrt(const Fp& F, uint64_t a, uint64_t& s)      // a nonzero square
{
	if (!fp_root(F, a, 2, s)) return false;
	return F.mul(s, s) == a;
}

static bool decomposed_roots(const Fp& F, const FPol& g, int kind, std::vector<uint64_t>& out)
{
	const uint64_t p = F.p;
	const int m = g.deg / 2;
	out.clear();
	uint64_t h[FP_MAXD + 1];
	if (kind == 1) {
		for (int k = 0; k <= m; k++) h[k] = g.c[2 * k];
	} else {
		// g(x)/x^m = c_m + sum_k c_(m+k) V_k(y), V_k(y) = x^k + x^-k (V_0 = 2, V_1 = y, V_k = y V_(k-1) - V_(k-2))
		uint64_t V[FP_MAXD / 2 + 1][FP_MAXD / 2 + 1] = {};
		V[0][0] = 2 % p; if (m >= 1) V[1][1] = 1;
		for (int k = 2; k <= m; k++) for (int s = 0; s <= k; s++)
			V[k][s] = F.sub(s ? V[k - 1][s - 1] : 0, V[k - 2][s]);
		for (int s = 0; s <= m; s++) h[s] = 0;
		h[0] = g.c[m];
		for (int k = 1; k <= m; k++) for (int s = 0; s <= k; s++) h[s] = F.add(h[s], F.mul(g.c[m + k], V[k][s]));
	}
	std::vector<uint64_t> ys;
	if (!roots_mod_p(h, m, p, ys, false)) return false;
	const uint64_t half = (p + 1) / 2;
	for (uint64_t y : ys) {
		if (kind == 1) {                                               // x^2 = y, y != 0 (c_0 != 0)
			if (y == 0 || powm(F, y, (p - 1) / 2) != 1) continue;
			uint64_t s;
			if (!fp_sqrt(F, y, s)) { out.clear(); return false; }
			out.push_back(s); out.push_back(p - s);
		} else {                                                       // x^2 - y x + 1 = 0
			const uint64_t disc = F.sub(F.mul(y, y), 4);
			if (disc == 0) { out.push_back(F.mul(y, half)); continue; }
			if (powm(F, disc, (p - 1) / 2) != 1) continue;
			uint64_t s;
			if (!fp_sqrt(F, disc, s)) { out.clear(); return false; }
			out.push_back(F.mul(F.add(y, s), half)); out.push_back(F.mul(F.sub(y, s), half));
		}
	}
	for (uint64_t x : out) {
		uint64_t v = 0;
		for (int s = g.deg; s >= 0; s--) v = F.add(F.mul(v, x), g.c[s]);
		if (v) { out.clear(); return false; }
	}
	std::sort(out.begin(), out.end());
	if (std::adjacent_find(out.begin(), out.end()) != out.end()) { out.clear(); return false; }
	return true;
}

// distinct roots in F_p of the polynomial with coefficients f[0..d] (reduced mod p), ascending; false if it is 0 mod p.
// Fast paths, unless general_only (for tests): a binomial mod p (only f[0] and f[d] nonzero) takes binomial_roots(),
// c Phi_n(x) mod p cyclotomic_roots(), c psi_n(y) mod p halved_cyclotomic_roots(), and any other even or reciprocal
// polynomial of degree 4 .. 8 decomposed_roots().
static bool roots_mod_p(const uint64_t* f, int d, uint64_t p, std::vector<uint64_t>& out, bool general_only)
{
	out.clear();
	Fp F{p}; FPol g; g.deg = d;
	for (int k = 0; k <= d; k++) g.c[k] = f[k];
	F.trim(g);
	if (g.deg < 0) return false;
	if (g.deg == 0) return true;
	if (p < 2048) {
		for (uint64_t x = 0; x < p; x++) {
			uint64_t v = 0;
			for (int k = g.deg; k >= 0; k--) v = (v * x + g.c[k]) % p;
			if (v == 0) out.push_back(x);
		}
		return true;
	}
	if (!general_only && g.deg >= 2 && g.c[0] != 0) {
		bool binomial = true;
		for (int k = 1; k < g.deg; k++) if (g.c[k]) { binomial = false; break; }
		if (binomial && binomial_roots(F, g.c[g.deg], g.c[0], g.deg, out)) return true;
		out.clear();
		const int n = binomial ? 0 : fp_cyclotomic_index(F, g);
		if (n && cyclotomic_roots(F, g, n, out)) return true;
		out.clear();
		const int nh = binomial || n ? 0 : fp_halved_index(F, g);
		if (nh && halved_cyclotomic_roots(F, g, nh, out)) return true;
		out.clear();
		const int kind = binomial || n || nh ? 0 : fp_decomposable(g);
		if (kind && decomposed_roots(F, g, kind, out)) return true;
		out.clear();
	}
	F.monic(g);
	FPol x; x.deg = 1; x.c[0] = 0; x.c[1] = 1;
	FPol h = F.powmod(x, p, g);                           // x^p - x mod g: its gcd with g is the product of the x - r
	for (int k = h.deg + 1; k <= 1; k++) h.c[k] = 0;
	if (h.deg < 1) h.deg = 1;
	h.c[1] = F.sub(h.c[1], 1);
	F.trim(h);
	F.split(F.gcd(g, h), out);
	std::sort(out.begin(), out.end());
	return true;
}
