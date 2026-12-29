// Unit test of absym.h: detection, canonical forms and orbit expansion, including scaled reciprocals (x^8 + 16, x^8 + 81).
//   g++ -O2 -std=c++17 -I.. -o absym_test absym_test.cpp && ./absym_test
#include <cstdio>
#include <cmath>
#include <map>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include "absym.h"

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static std::vector<std::string> P(std::vector<long long> c) { std::vector<std::string> s; for (long long v : c) s.push_back(std::to_string(v)); return s; }

// F(a,b) = sum c_k a^k b^(d-k), as a long double (only its ratio to other values is used)
static long double F(const std::vector<long long>& c, int64_t a, int64_t b)
{
	const int d = (int)c.size() - 1;
	long double s = 0;
	for (int k = 0; k <= d; k++) s += (long double)c[k] * powl((long double)a, k) * powl((long double)b, d - k);
	return s;
}

static int64_t gcd(int64_t x, int64_t y) { x = x < 0 ? -x : x; y = y < 0 ? -y : y; while (y) { int64_t t = x % y; x = y; y = t; } return x; }

int main()
{
	// The flags word of an .ab header (absym.h): informational bits may be set freely, the known incompatible bits must
	// form a valid symmetry, and any other bit makes the file unreadable.
	for (uint32_t f : { 0u, 1u, 0x10u, 0x11u, 0xf9u, 0x2u, 0x4u, 0x6u, 0x204u, 0x306u, 0xf9u | 0x204u, 0xfb04u })
		CHECK(absym::readable(f), "flags 0x%x should be readable", f);
	for (uint32_t f : { 0x202u, 0x200u, 0x404u, 0x10000u, 0x80000000u, 0x10002u, 0x100u })
		CHECK(!absym::readable(f), "flags 0x%x should not be readable", f);
	CHECK(absym::FLAGS_INFORMATIONAL == 0xf9u && absym::FLAGS_INCOMPATIBLE_KNOWN == 0xff06u && absym::ORDER_SHELL == 0x10u && absym::FLAG_VALIDATED == 1u, "flag layout");
	CHECK(!(absym::FLAGS_INFORMATIONAL & absym::FLAGS_INCOMPATIBLE_KNOWN), "informational and incompatible bits overlap");

	const double s2 = std::sqrt(2.0), s3 = std::sqrt(3.0);
	struct T { const char* name; std::vector<long long> c; double skew; uint32_t want; };
	const std::vector<T> tests = {
		{ "x^8+1", { 1, 0, 0, 0, 0, 0, 0, 0, 1 }, 1.0, absym::BOTH },
		{ "x^8+16 skew sqrt2", { 16, 0, 0, 0, 0, 0, 0, 0, 1 }, s2, absym::BOTH | (2u << absym::SCALE_SHIFT) },
		{ "x^8+16 skew 1", { 16, 0, 0, 0, 0, 0, 0, 0, 1 }, 1.0, absym::EVEN },
		{ "16x^8+1 skew 1/sqrt2", { 1, 0, 0, 0, 0, 0, 0, 0, 16 }, 1 / s2, absym::EVEN },   // its scale would be 1/2
		{ "x^8+81 skew sqrt3", { 81, 0, 0, 0, 0, 0, 0, 0, 1 }, s3, absym::BOTH | (3u << absym::SCALE_SHIFT) },
		{ "x^8-16 (reducible, still symmetric)", { -16, 0, 0, 0, 0, 0, 0, 0, 1 }, s2, absym::BOTH | (2u << absym::SCALE_SHIFT) },
		{ "x^8+2", { 2, 0, 0, 0, 0, 0, 0, 0, 1 }, 1.0, absym::EVEN },
		{ "x^8+1296 (k = 6, not prime)", { 1296, 0, 0, 0, 0, 0, 0, 0, 1 }, std::sqrt(6.0), absym::EVEN },
		{ "Phi15", { 1, -1, 0, 1, -1, 1, 0, -1, 1 }, 1.0, absym::RECIP },
		{ "Phi24", { 1, 0, 0, 0, -1, 0, 0, 0, 1 }, 1.0, absym::BOTH },
		{ "x^4+2x^2+4 skew sqrt2 (k = 2)", { 4, 0, 2, 0, 1 }, s2, absym::BOTH | (2u << absym::SCALE_SHIFT) },
		{ "x^6+3x^3+27 skew sqrt3 (k = 3, not even)", { 27, 0, 0, 3, 0, 0, 1 }, s3, absym::RECIP | (3u << absym::SCALE_SHIFT) },
		{ "x^8+x+16", { 16, 1, 0, 0, 0, 0, 0, 0, 1 }, s2, absym::NONE },
	};
	for (const T& t : tests) {
		const uint32_t got = absym::detect(P(t.c), t.skew);
		CHECK(got == t.want, "%s: detect %s, want %s", t.name, absym::name(got), absym::name(t.want));
	}

	// names, flags, parse
	for (uint32_t sym : { 0u, 1u, 2u, 3u, 3u | (2u << 8), 2u | (3u << 8), 3u | (251u << 8) }) {
		CHECK(absym::valid(sym), "valid %x", sym);
		CHECK(absym::from_flags(absym::to_flags(sym)) == sym, "flags round trip %x", sym);
		CHECK(absym::parse_name(absym::name(sym)) == (int)sym, "name round trip %s", absym::name(sym));
		CHECK((absym::to_flags(sym) & 1) == 0, "bit 0 stays NFS_factory's");
	}
	CHECK(!absym::valid(1u | (2u << 8)), "even with a scale");
	CHECK(!absym::valid(3u | (4u << 8)), "scale 4");
	CHECK(absym::parse_name("both:4") < 0, "parse both:4");
	CHECK(absym::parse_name("both:1") == 3, "parse both:1");
	CHECK(absym::covers(3u | (2u << 8), 1u) && !absym::covers(3u, 3u | (2u << 8)) && !absym::covers(3u | (3u << 8), 3u | (2u << 8)),
		"covers");
	// the .gsc logI word as gpusieve writes it: logI | sym << 8, read back by gsc2ab
	{
		const uint32_t sym = 3u | (2u << 8), w = 16u | (sym << 8);
		const uint32_t back = ((w >> 8) & absym::KIND_MASK) | (((w >> 16) & 0xff) << absym::SCALE_SHIFT);
		CHECK(back == sym && (w & 0xff00fc00u) == 0, "gsc logI word");
	}

	// orbits: canon is constant on an orbit, expand(canon) gives the orbit, and every member's norm differs from the
	// others' by a power of k (so smoothness is shared)
	std::mt19937_64 rng(1);
	for (const T& t : tests) {
		const uint32_t sym = t.want;
		if (!sym) continue;
		const int64_t k = absym::scale(sym);
		long checked = 0;
		for (int it = 0; it < 200000; it++) {
			int64_t a = (int64_t)(rng() % 2000001) - 1000000, b = (int64_t)(rng() % 1000000) + 1;
			if (it < 1000) { a = (int64_t)(rng() % 41) - 20; b = (int64_t)(rng() % 20) + 1; }
			if (gcd(a, b) != 1) continue;
			int64_t o[4][2];
			const int n = absym::expand(sym, a, b, o);
			CHECK(n >= 1 && o[0][0] == a && o[0][1] == b, "%s: expand keeps (%lld,%lld)", t.name, (long long)a, (long long)b);
			std::set<std::pair<int64_t, int64_t>> canons;
			const long double f0 = F(t.c, a, b);
			for (int m = 0; m < n; m++) {
				CHECK(o[m][1] > 0 && gcd(o[m][0], o[m][1]) == 1, "%s: member (%lld,%lld) of (%lld,%lld) not coprime/positive",
					t.name, (long long)o[m][0], (long long)o[m][1], (long long)a, (long long)b);
				int64_t ca = o[m][0], cb = o[m][1];
				if (absym::canon(sym, ca, cb)) canons.insert({ ca, cb });
				// the expansion of any member is the same orbit
				int64_t o2[4][2];
				const int n2 = absym::expand(sym, o[m][0], o[m][1], o2);
				std::set<std::pair<int64_t, int64_t>> s1, s2;
				for (int u = 0; u < n; u++) s1.insert({ o[u][0], o[u][1] });
				for (int u = 0; u < n2; u++) s2.insert({ o2[u][0], o2[u][1] });
				CHECK(s1 == s2, "%s: orbit of (%lld,%lld) differs from that of its member (%lld,%lld)", t.name,
					(long long)a, (long long)b, (long long)o[m][0], (long long)o[m][1]);
				// norms: ratio a power of k (k^e, e integer, |e| <= d)
				const long double f = F(t.c, o[m][0], o[m][1]);
				if (f0 != 0 && f != 0) {
					const long double r = fabsl(f / f0);
					const long double e = logl(r) / logl((long double)(k > 1 ? k : 2));
					CHECK(fabsl(e - roundl(e)) < 1e-6 && (k > 1 || fabsl(r - 1) < 1e-9), "%s: |F| ratio %Lg for (%lld,%lld) -> (%lld,%lld)",
						t.name, r, (long long)a, (long long)b, (long long)o[m][0], (long long)o[m][1]);
				}
			}
			CHECK(canons.size() == 1, "%s: orbit of (%lld,%lld) has %zu canonical forms", t.name, (long long)a, (long long)b, canons.size());
			if (canons.size() == 1) {
				const auto c = *canons.begin();
				bool in = false;
				for (int m = 0; m < n; m++) in |= o[m][0] == c.first && o[m][1] == c.second;
				CHECK(in, "%s: canonical form not in the orbit", t.name);
				if (k > 1) CHECK(c.first % k != 0 || (c.first == 0), "%s: canonical (%lld,%lld) has k | a", t.name, (long long)c.first, (long long)c.second);
				if (sym & absym::EVEN) CHECK(c.first >= 0, "%s: canonical a < 0", t.name);
			}
			// orbit size: 4 for both (k > 1 too) unless a member coincides or is (x, 0)
			checked++;
		}
		fprintf(stderr, "%-44s %-8s %ld pairs checked\n", t.name, absym::name(sym), checked);
	}
	if (fails) { fprintf(stderr, "%d failures\n", fails); return 1; }
	fprintf(stderr, "all passed\n");
	return 0;
}
