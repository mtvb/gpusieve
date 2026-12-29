/* abhash: an order-independent fingerprint of the pairs of an .ab stream on standard input (user 2026-12-12), to check
 * that a store converted to another order (absort -order shell) holds exactly the pairs of the original.
 *
 *     xz -dc store.ab.xz | abhash
 *
 * Prints the header (hex), the number of pairs, and the sum and xor (mod 2^64) of a 64-bit hash of every pair; two
 * streams with the same multiset of pairs give the same three numbers, in any order.
 * Build: gcc -O2 -o abhash abhash.c */
#include <stdio.h>
#include <stdint.h>
#include <string.h>

/* splitmix64's finalizer: a good 64-bit mix */
static uint64_t mix(uint64_t x)
{
	x += 0x9E3779B97F4A7C15ull;
	x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
	x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
	return x ^ (x >> 31);
}

int main(void)
{
	static unsigned char buf[12 << 20];
	unsigned char h[16];
	if (fread(h, 1, 16, stdin) != 16 || memcmp(h, "NFAB", 4) != 0) {
		fprintf(stderr, "abhash: not an .ab stream\n");
		return 1;
	}
	if (h[14] || h[15]) {   // flags bits 16-31: incompatible bits this version does not know (absym.h)
		fprintf(stderr, "abhash: header flags 0x%02x%02x%02x%02x this abhash cannot read (an unknown incompatible bit, see absym.h)\n", h[15], h[14], h[13], h[12]);
		return 1;
	}
	unsigned long long n = 0;
	uint64_t sum = 0, x = 0;
	size_t have = 0, got;
	while ((got = fread(buf + have, 1, sizeof buf - have, stdin)) > 0) {
		have += got;
		size_t k = 0;
		for (; k + 12 <= have; k += 12) {
			int64_t a;
			uint32_t b;
			memcpy(&a, buf + k, 8);
			memcpy(&b, buf + k + 8, 4);
			/* a and b both enter the hash: (a, b) and (a', b') with a != a' or b != b' hash apart */
			const uint64_t v = mix(mix((uint64_t)a) ^ (uint64_t)b);
			sum += v;
			x ^= v;
			n++;
		}
		memmove(buf, buf + k, have - k);
		have -= k;
	}
	if (ferror(stdin)) {
		fprintf(stderr, "abhash: read error\n");
		return 1;
	}
	for (int i = 0; i < 16; i++)
		printf("%02x", h[i]);
	printf(" pairs %llu sum %016llx xor %016llx%s\n", n, (unsigned long long)sum, (unsigned long long)x,
		have ? " (incomplete pair at the end)" : "");
	return have ? 1 : 0;
}
