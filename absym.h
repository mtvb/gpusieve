// Symmetric sieved polynomials: stores of one pair per orbit, and the expansion back to every pair.
//
// F(a,b) = sum c_k a^k b^(d-k) can have two symmetries of its values (so of its smoothness):
//   even:  every odd c_k is 0, so F(-a,b) = F(a,b);
//   recip: c_k = c_(d-k) for every k, or c_k = -c_(d-k) for every k (one sign for all), and skew 1, so F(b,a) = +-F(a,b);
//   both:  e.g. x^8 + 1; the group {1, a->-a, swap, both} has orbits of up to 4 pairs.
// Scaled reciprocal (recip or both with a factor k, a prime 2 .. 255): c_(d-j) k^(d-j) c_d = c_0 c_j for every j, so
// F(kb, a) = (c_0/c_d) F(a, b), e.g. x^8 + 16 (k = 2: 2^8 * 1 = 16 * 16) or x^8 + 81 (k = 3); the sieve region's skew must
// be sqrt(k) (within 0.1%), at which the map is a similarity of the skewed plane. On coprime pairs the involution is
// (a,b) -> (kb, a) if k does not divide a, else (b, a/k); the norm changes by a power of k only, so smoothness is kept.
// It takes the lattice of (q, r) into that of (q, k/r). Unlike k = 1 the map scales the skewed plane (by sqrt(k) on pairs
// with k not dividing a, by 1/sqrt(k) on the others), so the image of one special-q's sieve region is not its partner's:
// a symmetric run misses the orbits whose only member in a sieved region lies in a partner's (k/r) region - for k = 2
// those whose member in the lattice of r has a even and is 1 to sqrt(2) times the region's size. Measure it against a
// -nosym run before building a store.
// For an affine root r of F mod q, the lattice of (q, r) maps onto that of (q, -r) by (a,b) -> (-a,b) and onto that of
// (q, 1/r) by (a,b) -> (b,a). gpusieve therefore sieves only the special-q roots that are the least of their orbit
// {r, -r, 1/r, -1/r} ({r, -r, k/r, -k/r} for a scale k), and writes each pair in its canonical form:
//   even:  (|a|, b)
//   recip: (a, b) with |a| >= b (else (sgn(a)*b, |a|))
//   both:  (max(|a|,b), min(|a|,b))
//   scaled recip / both (k > 1): the member with k not dividing a (else (sgn(a)*b, |a|/k)), then |a| for both
// (and (0,1) as it is, since its swap (1,0) is no pair). The sieve region of a special-q is not exactly the image of its
// partners' regions (J also depends on the other, dummy side's values, e.g. 2a - b, which have no such symmetry), so a
// symmetric run finds a slightly different set of orbits than a full one: in tests up to 0.9% of the orbits differ each
// way, for a net change of -0.2% to +0.02% of the pairs. The store's .ab header records the symmetry in bits 1-2 of its
// flags word (bit 0 is NFS_factory's "validated", bit 4 absort's shell order, below) and a scale k > 1 in bits 8-15; .gsc files in bits 8-9 of their logI
// word and k in bits 16-23, with version 2 (version-2 readers before the scale refuse such a file). absort
// sorts and deduplicates the canonical forms, and abexpand writes every pair of each orbit (with b < 2^32, each once)
// for NFS_factory, so a store of one pair per orbit gives the relations of the full store.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <cmath>
#include <algorithm>
#include <string>
#include <vector>

namespace absym {

// A symmetry: EVEN and/or RECIP in bits 0-1, and for a scaled reciprocal its factor k (2 .. 255) in bits 8-15 (0: k = 1).
enum : uint32_t { NONE = 0, EVEN = 1, RECIP = 2, BOTH = 3 };
const uint32_t KIND_MASK = 3, SCALE_SHIFT = 8, SCALE_MASK = 0xffu << SCALE_SHIFT;
inline uint32_t kind(uint32_t sym) { return sym & KIND_MASK; }
inline int64_t scale(uint32_t sym) { const uint32_t k = (sym & SCALE_MASK) >> SCALE_SHIFT; return k ? k : 1; }
inline bool is_prime_small(uint32_t k) { if (k < 2) return false; for (uint32_t p = 2; p * p <= k; p++) if (k % p == 0) return false; return true; }
// a symmetry word as read from a file: a known kind, and a scale only with RECIP and only a prime
inline bool valid(uint32_t sym)
{
	if (sym & ~(KIND_MASK | SCALE_MASK)) return false;
	const uint32_t k = (sym & SCALE_MASK) >> SCALE_SHIFT;
	return k == 0 || ((sym & RECIP) && is_prime_small(k));
}

const uint32_t FLAG_SHIFT = 1, FLAG_MASK = (3u << FLAG_SHIFT) | SCALE_MASK;   // in the .ab header's flags word
inline uint32_t from_flags(uint32_t flags) { return ((flags >> FLAG_SHIFT) & KIND_MASK) | (flags & SCALE_MASK); }
inline uint32_t to_flags(uint32_t sym) { return ((sym & KIND_MASK) << FLAG_SHIFT) | (sym & SCALE_MASK); }

// Store order (absort -order shell; not a symmetry, but kept here with the other .ab header flags). Bit 4 of the flags
// word set: the pairs are sorted by (shell(a, b), a, b) instead of (a, b), so a store read from its start gives the pairs
// of smallest max(|a|, b) first; on a skew-1 side those have the smallest norms, which a run that stops at a relation
// target wants (a reciprocal store in (a, b) order starts with its largest pairs, a ~ -2^32). shell() grows with
// m = max(|a|, b) in four steps per power of 2: 4 * bitlength(m) plus the two bits after m's leading bit, 0 .. 259.
// Within a shell the pairs stay in (a, b) order, in long sorted runs that xz's delta filter still compresses well.
// Readers that do not know the bit can ignore it (NFS_factory checks only bits 1-2); abexpand clears it, since its
// output is in no order.
const uint32_t ORDER_SHELL = 1u << 4;
const uint32_t NSHELL = 260;

// The flags word of an .ab header, by what a reader that does not know a bit must do with it. NFS_factory, whose format
// this is, defines bit 0 and reads nothing else, and every reader that keeps to that stays correct as long as a bit it
// ignores cannot change what the pairs are. So the bits are of two kinds:
//   informational: a reader may ignore them. Bit 0, the pairs were validated when the file was made (NFS_factory);
//     bit 4, shell order (ORDER_SHELL). Bits 3 and 5-7 are free for more.
//   incompatible: the pairs mean something else when such a bit is set, so a reader that does not know it must refuse
//     the file instead of reading it as it is. Bits 1-2, the symmetry (one pair per orbit, FLAG_SHIFT); bits 8-15, its
//     scale k (SCALE_MASK). Bits 16-31 are free for more.
// A reader of this version accepts a file when readable(flags): no incompatible bit it does not know, and a symmetry
// word that is valid (a scale only with RECIP, and a prime).
const uint32_t FLAG_VALIDATED = 1u;
const uint32_t FLAGS_INFORMATIONAL = 0xf9u;                 // bits 0 and 3-7
const uint32_t FLAGS_INCOMPATIBLE_KNOWN = FLAG_MASK;         // bits 1-2 and 8-15
inline bool readable(uint32_t flags) { return !(flags & ~(FLAGS_INFORMATIONAL | FLAGS_INCOMPATIBLE_KNOWN)) && valid(from_flags(flags)); }
// absort's default order for a new store (user 2026-12-13): shell for an algebraic side (header side 1) without the even
// symmetry (none or recip), where (a, b) order starts with a ~ -2^32 and the largest norms; (a, b) otherwise: an even or
// both store holds a >= 0 only and already starts at its small pairs, and a rational side's norm ~ b * 10^k barely
// depends on a. -order ab|shell overrides it.
// The default order of a sorted store: shell order (absort -order shell) for a rational store, and for an algebraic one
// without the even symmetry; (a, b) for even and both stores, whose a >= 0 pairs already start small.
inline bool default_shell(uint32_t side, uint32_t sym) { return (side == 0 || side == 1) && !(sym & EVEN); }
inline uint32_t shell(int64_t a, uint64_t b)
{
	uint64_t m = a < 0 ? (uint64_t)0 - (uint64_t)a : (uint64_t)a;   // |a|, also for a = -2^63
	if (b > m) m = b;
	if (!m) return 0;
	const int bl = 64 - __builtin_clzll(m);
	return 4u * (uint32_t)bl + (bl >= 3 ? (uint32_t)((m >> (bl - 3)) & 3) : 0u);
}
// "none", "even", "recip", "both", and "recip:k" / "both:k" for a scale k > 1
inline const char* name(uint32_t sym)
{
	static const char* n[] = { "none", "even", "recip", "both" };
	if (scale(sym) == 1) return n[sym & KIND_MASK];
	static thread_local char buf[4][24];
	static thread_local int next = 0;
	char* b = buf[next++ & 3];
	snprintf(b, sizeof buf[0], "%s:%lld", n[sym & KIND_MASK], (long long)scale(sym));
	return b;
}
inline int parse_name(const std::string& s)
{
	const size_t c = s.find(':');
	const std::string k0 = s.substr(0, c);
	for (uint32_t t = 0; t < 4; t++) {
		if (k0 != name(t)) continue;
		if (c == std::string::npos) return (int)t;
		char* e; const long k = strtol(s.c_str() + c + 1, &e, 10);
		if (*e || k < 1 || k > 255) return -1;
		const uint32_t sym = t | (k > 1 ? (uint32_t)k << SCALE_SHIFT : 0);
		return valid(sym) ? (int)sym : -1;
	}
	return -1;
}
// true if a store canonical for sym holds every orbit of one canonical for in (no pair of in is lost by re-canonicalizing)
inline bool covers(uint32_t sym, uint32_t in)
{
	if (in & ~sym & KIND_MASK) return false;
	return !(in & RECIP) || scale(in) == scale(sym);
}

// an integer's decimal string ([+-]digits, blanks around it) as "-"? digits without "+" or leading zeros ("0" for zero);
// "" if it is not an integer (e.g. "1.0", "1e3"), so that no symmetry is detected from it
inline std::string norm(const std::string& s)
{
	size_t k = s.find_first_not_of(" \t\r\n"), e = s.find_last_not_of(" \t\r\n");
	if (k == std::string::npos) return "";
	bool neg = false;
	if (s[k] == '+' || s[k] == '-') neg = s[k++] == '-';
	if (k > e) return "";
	std::string d;
	for (; k <= e; k++) {
		if (s[k] < '0' || s[k] > '9') return "";
		if (!(d.empty() && s[k] == '0')) d += s[k];
	}
	if (d.empty()) return "0";
	return neg ? "-" + d : d;
}
inline std::string negate(const std::string& n) { return n == "0" ? n : n[0] == '-' ? n.substr(1) : "-" + n; }

// The scale k > 1 of a scaled reciprocal F (see above), or 0: c_(d-j) k^(d-j) c_d = c_0 c_j for every j, with k a prime
// up to 255 and the values within 2^62 (n: the normalized coefficients).
inline uint32_t scaled_recip(const std::vector<std::string>& n)
{
	const int d = (int)n.size() - 1;
	std::vector<int64_t> c;
	for (const std::string& s : n) {
		if (s.size() > 19) return 0;
		char* e; errno = 0;
		const long long v = strtoll(s.c_str(), &e, 10);
		if (errno || *e) return 0;
		c.push_back(v);
	}
	if (c[0] == 0 || c[d] == 0) return 0;
	// k^d = (c_0/c_d)^2
	const double kd = std::fabs((double)c[0] / (double)c[d]);
	const long k = std::lround(std::pow(kd, 2.0 / d));
	if (k < 2 || k > 255 || !is_prime_small((uint32_t)k)) return 0;
	double cmax = 0;
	for (int64_t v : c) cmax = std::max(cmax, std::fabs((double)v));
	if (std::pow((double)k, d) * cmax * cmax >= std::ldexp(1.0, 62)) return 0;
	int64_t kp = 1;   // k^(d-j), j from d down to 0
	for (int j = d; j >= 0; j--) {
		if (c[d - j] * kp * c[d] != c[0] * c[j]) return 0;
		kp *= k;
	}
	return (uint32_t)k;
}

// The symmetry of F with coefficients c[0..d] (decimal strings) and the sieve region's skew.
inline uint32_t detect(const std::vector<std::string>& c, double skew)
{
	const int d = (int)c.size() - 1;
	if (d < 2) return NONE;
	std::vector<std::string> n;
	for (const std::string& s : c) { n.push_back(norm(s)); if (n.back().empty()) return NONE; }
	bool even = true;
	for (int k = 1; k <= d; k += 2) if (n[k] != "0") even = false;
	bool recip = false;
	if (std::fabs(skew - 1.0) < 1e-9) {
		bool same = true, opp = true;
		for (int k = 0; k <= d; k++) {
			if (n[k] != n[d - k]) same = false;
			if (n[k] != negate(n[d - k])) opp = false;
		}
		recip = same || opp;
	}
	if (!recip) {   // a scaled reciprocal, at the skew sqrt(k)
		const uint32_t k = scaled_recip(n);
		if (k && std::fabs(skew / std::sqrt((double)k) - 1.0) < 1e-3)
			return (even ? EVEN : 0) | RECIP | (k << SCALE_SHIFT);
	}
	return (even ? EVEN : 0) | (recip ? RECIP : 0);
}

// The canonical form of the pair (a, b), b > 0, in place. False if it has no b in 1 .. 2^32 - 1 (the pair is dropped).
inline bool canon(uint32_t sym, int64_t& a, int64_t& b)
{
	const int64_t k = scale(sym);
	if ((sym & RECIP) && k > 1) {   // the member with k not dividing a; b < 2^32 is checked below
		if (a != 0 && a % k == 0) { const int64_t na = a < 0 ? -b : b; b = (a < 0 ? -a : a) / k; a = na; }
		if (sym & EVEN) a = a < 0 ? -a : a;
		return b > 0 && b < ((int64_t)1 << 32);
	}
	if (sym & EVEN) a = a < 0 ? -a : a;
	if (sym & RECIP) {
		const int64_t m = a < 0 ? -a : a;
		if (m < b && a != 0) { const int64_t na = a < 0 ? -b : b; b = m; a = na; }
	}
	return b > 0 && b < ((int64_t)1 << 32);
}

// The pairs of the orbit of (a, b) (any member), normalized to b > 0, with b < 2^32 and each once: up to 4 into out.
inline int expand(uint32_t sym, int64_t a, int64_t b, int64_t out[4][2])
{
	int n = 0;
	auto add = [&](int64_t x, int64_t y) {
		if (y < 0) { x = -x; y = -y; }
		if (y <= 0 || y >= ((int64_t)1 << 32)) return;
		for (int t = 0; t < n; t++) if (out[t][0] == x && out[t][1] == y) return;
		out[n][0] = x; out[n][1] = y; n++;
	};
	add(a, b);
	if (sym & EVEN) add(-a, b);
	if (sym & RECIP) {   // (b, a) for k = 1; (kb, a) or (b, a/k) for a scale k
		const int64_t k = scale(sym);
		const int64_t sa = a % k == 0 ? b : k * b, sb = a % k == 0 ? a / k : a;
		add(sa, sb);
		if (sym & EVEN) add(-sa, sb);
	}
	return n;
}

}  // namespace absym
