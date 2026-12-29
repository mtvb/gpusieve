// roots_test: fproots.h's fast paths (binomial, cyclotomic, halved cyclotomic, even/reciprocal) against its general routine, over every prime of a range.
//
//     roots_test LO HI c0 c1 ... cd [-threads N]      (coefficients low to high, signed 64-bit)
//
// For each prime LO <= p < HI it finds the roots of the polynomial mod p both ways (roots_mod_p with and without
// general_only) and compares them; it prints the primes tested, how many took the fast path and how many of those fell
// back, the roots found, the mismatches (the first few in full) and the CPU time of each way. Exit status 1 on a mismatch.
//
// Build: g++ -O2 -std=c++17 -pthread -I.. -o roots_test roots_test.cpp
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <atomic>
#include <mutex>
#include "fproots.h"

static std::vector<uint32_t> small_primes(uint32_t n)
{
	std::vector<uint8_t> comp(n + 1, 0); std::vector<uint32_t> out;
	for (uint32_t p = 2; p <= n; p++) { if (comp[p]) continue; out.push_back(p); for (uint64_t m = (uint64_t)p * p; m <= n; m += p) comp[m] = 1; }
	return out;
}

int main(int argc, char** argv)
{
	int nthreads = (int)std::max(1u, std::thread::hardware_concurrency());
	std::vector<const char*> pos;
	for (int k = 1; k < argc; k++) {
		if (!strcmp(argv[k], "-threads") && k + 1 < argc) nthreads = atoi(argv[++k]);
		else pos.push_back(argv[k]);
	}
	if (pos.size() < 4) { fprintf(stderr, "usage: roots_test LO HI c0 c1 ... cd [-threads N]\n"); return 2; }
	const uint64_t lo = strtoull(pos[0], 0, 10), hi = strtoull(pos[1], 0, 10);
	std::vector<int64_t> c;
	for (size_t k = 2; k < pos.size(); k++) c.push_back(strtoll(pos[k], 0, 10));
	const int d = (int)c.size() - 1;
	if (d < 1 || d > FP_MAXD) { fprintf(stderr, "degree 1 .. %d\n", FP_MAXD); return 2; }
	const std::vector<uint32_t> base = small_primes((uint32_t)std::sqrt((double)hi) + 2);
	const uint64_t chunk = 1 << 20, nchunk = (hi - lo + chunk - 1) / chunk;
	std::atomic<uint64_t> next{0}, nprimes{0}, nfast{0}, ncyc{0}, nhalf{0}, ndec{0}, nfall{0}, nroots{0}, nbad{0}, ns_fast{0}, ns_gen{0};
	std::atomic<int> cycn{0}, halfn{0}, deck{0};
	std::mutex mu;
	auto work = [&]() {
		std::vector<uint8_t> comp;
		std::vector<uint64_t> ps, r1, r2;
		std::vector<std::vector<uint64_t>> fast;
		for (;;) {
			const uint64_t ci = next++;
			if (ci >= nchunk) break;
			const uint64_t a = lo + ci * chunk, b = std::min(hi, a + chunk);
			comp.assign(b - a, 0);
			for (uint32_t q : base) {
				if ((uint64_t)q * q >= b) break;
				uint64_t s = std::max<uint64_t>((uint64_t)q * q, (a + q - 1) / q * q);
				for (uint64_t m = s; m < b; m += q) comp[m - a] = 1;
			}
			ps.clear();
			for (uint64_t x = std::max<uint64_t>(a, 2); x < b; x++) if (!comp[x - a]) ps.push_back(x);
			auto red = [&](uint64_t p, uint64_t* f) {
				for (int k = 0; k <= d; k++) { int64_t v = c[k] % (int64_t)p; f[k] = (uint64_t)(v < 0 ? v + (int64_t)p : v); }
			};
			fast.assign(ps.size(), {});
			auto t0 = std::chrono::steady_clock::now();
			for (size_t u = 0; u < ps.size(); u++) { uint64_t f[FP_MAXD + 1]; red(ps[u], f); roots_mod_p(f, d, ps[u], fast[u]); }
			auto t1 = std::chrono::steady_clock::now();
			uint64_t lfast = 0, lcyc = 0, lhalf = 0, ldec = 0, lfall = 0, lroots = 0, lbad = 0; int lcycn = 0, lhalfn = 0, ldeck = 0;
			for (size_t u = 0; u < ps.size(); u++) {
				const uint64_t p = ps[u]; uint64_t f[FP_MAXD + 1]; red(p, f);
				const bool ok1 = roots_mod_p(f, d, p, r1, true);
				lroots += r1.size();
				if (p >= 2048 && f[0] && f[d]) {
					bool bin = true;
					for (int k = 1; k < d; k++) if (f[k]) bin = false;
					if (bin && d >= 2) { lfast++; Fp F{p}; if (!binomial_roots(F, f[d], f[0], d, r2)) lfall++; }
					else if (d >= 2) {
						Fp F{p}; FPol g; g.deg = d;
						for (int k = 0; k <= d; k++) g.c[k] = f[k];
						const int n = fp_cyclotomic_index(F, g);
						const int nh = n ? 0 : fp_halved_index(F, g);
						const int kind = n || nh ? 0 : fp_decomposable(g);
						if (n) { lcyc++; lcycn = n; if (!cyclotomic_roots(F, g, n, r2)) lfall++; }
						else if (nh) { lhalf++; lhalfn = nh; if (!halved_cyclotomic_roots(F, g, nh, r2)) lfall++; }
						else if (kind) { ldec++; ldeck = kind; if (!decomposed_roots(F, g, kind, r2)) lfall++; }
					}
				}
				if (!ok1 ? !fast[u].empty() : r1 != fast[u]) {
					if (++lbad <= 3) {
						std::lock_guard<std::mutex> g(mu);
						fprintf(stderr, "MISMATCH p=%llu: general", (unsigned long long)p);
						for (uint64_t r : r1) fprintf(stderr, " %llu", (unsigned long long)r);
						fprintf(stderr, " | fast");
						for (uint64_t r : fast[u]) fprintf(stderr, " %llu", (unsigned long long)r);
						fprintf(stderr, "\n");
					}
				}
			}
			auto t2 = std::chrono::steady_clock::now();
			nprimes += ps.size(); nfast += lfast; ncyc += lcyc; nhalf += lhalf; ndec += ldec; if (lcycn) cycn = lcycn; if (lhalfn) halfn = lhalfn; if (ldeck) deck = ldeck; nfall += lfall; nroots += lroots; nbad += lbad;
			ns_fast += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
			ns_gen += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
		}
	};
	std::vector<std::thread> th;
	for (int t = 0; t < nthreads; t++) th.emplace_back(work);
	for (auto& t : th) t.join();
	printf("poly");
	for (int k = d; k >= 0; k--) printf(" %+lld*x^%d", (long long)c[k], k);
	printf("  primes %llu..%llu: %llu primes, %llu binomial mod p, %llu cyclotomic (Phi_%d), %llu halved (psi_%d), %llu %s mod p (fast paths), %llu fell back, %llu roots, %llu MISMATCHES; "
	       "CPU s: with fast path %.1f, general only %.1f (the general timing also includes the check)\n",
	       (unsigned long long)lo, (unsigned long long)hi, (unsigned long long)nprimes, (unsigned long long)nfast,
	       (unsigned long long)ncyc, cycn.load(), (unsigned long long)nhalf, halfn.load(), (unsigned long long)ndec,
	       deck.load() == 1 ? "even" : deck.load() == 2 ? "reciprocal" : "even/reciprocal",
	       (unsigned long long)nfall, (unsigned long long)nroots, (unsigned long long)nbad, ns_fast / 1e9, ns_gen / 1e9);
	return nbad ? 1 : 0;
}
