// abexpand: turns a symmetric store (one pair per orbit, see absym.h) back into every pair, for NFS_factory.
//
//     abexpand [-o out.ab] [in.ab ...]          (no inputs or -: standard input; no -o or -o -: standard output)
//     xz -dc store.ab.xz | abexpand | NFS_factory_gpu N.poly - N.txt
//
// An input whose header names a symmetry (bits 1-2 of its flags, and a scale in bits 8-15) gives every pair of the orbit of each of its pairs (with
// b < 2^32, each once), and the output header has these bits cleared (and absort's shell-order bit 4: the output is in
// no order); an input without one is copied unchanged. The
// inputs are streamed and must agree on side and symmetry. Since the store holds each orbit once, the output holds each
// pair once; it is no longer sorted.
//
// Build: g++ -O2 -o abexpand abexpand.cpp
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <sys/stat.h>
#include "absym.h"

static const size_t RECORD = 12;
static const size_t IN_RECORDS = (size_t)1 << 20;

int main(int argc, char** argv)
{
	const char* outname = nullptr;
	std::vector<const char*> inputs;
	for (int k = 1; k < argc; k++) {
		if (!strcmp(argv[k], "-o") && k + 1 < argc) outname = argv[++k];
		else if (argv[k][0] == '-' && argv[k][1]) {
			fprintf(stderr, "usage: abexpand [-o out.ab] [in.ab ...]   (default: standard input to standard output)\n");
			return 1;
		}
		else inputs.push_back(argv[k]);
	}
	if (inputs.empty()) inputs.push_back("-");
	const bool to_stdout = !outname || !strcmp(outname, "-");
	if (!to_stdout) {             // fopen "wb" would empty an input that is the output file
		struct stat so, si;
		if (stat(outname, &so) == 0)
			for (const char* name : inputs)
				if (strcmp(name, "-") && stat(name, &si) == 0 && si.st_dev == so.st_dev && si.st_ino == so.st_ino) {
					fprintf(stderr, "abexpand: the output %s is one of the inputs\n", outname);
					return 1;
				}
	}
	FILE* out = to_stdout ? stdout : fopen(outname, "wb");
	if (!out) { perror(outname); return 1; }
	std::vector<unsigned char> in(IN_RECORDS * RECORD), obuf(IN_RECORDS * RECORD * 4);
	uint32_t side0 = ~0u, sym = 0;
	unsigned long long read_pairs = 0, written = 0;
	int status = 0;
	for (const char* name : inputs) {
		FILE* f = strcmp(name, "-") ? fopen(name, "rb") : stdin;
		if (!f) { perror(name); status = 1; break; }
		unsigned char h[16];
		uint32_t version = 0, side = 0, flags = 0;
		if (fread(h, 1, 16, f) != 16 || memcmp(h, "NFAB", 4)) {
			fprintf(stderr, "abexpand: %s is not an .ab file\n", name); status = 1; if (f != stdin) fclose(f); break;
		}
		memcpy(&version, h + 4, 4); memcpy(&side, h + 8, 4); memcpy(&flags, h + 12, 4);
		if (version != 1) {
			fprintf(stderr, "abexpand: %s is an .ab file of version %u, not 1\n", name, version); status = 1; if (f != stdin) fclose(f); break;
		}
		const uint32_t s = absym::from_flags(flags);
		if (!absym::readable(flags)) {   // an unknown incompatible bit, or a bad symmetry (absym.h)
			fprintf(stderr, "abexpand: %s has header flags 0x%x this abexpand cannot read (an unknown incompatible bit, or a bad symmetry; see absym.h)\n", name, flags); status = 1; if (f != stdin) fclose(f); break;
		}
		if (side0 == ~0u) {
			side0 = side; sym = s;
			// the symmetry bits and the order bit cleared: the output holds every pair, in no order
			const uint32_t hv[3] = { 1, side, flags & ~(absym::FLAG_MASK | absym::ORDER_SHELL) };
			unsigned char oh[16];
			memcpy(oh, "NFAB", 4); memcpy(oh + 4, hv, 12);
			if (fwrite(oh, 1, 16, out) != 16) { status = 1; if (f != stdin) fclose(f); break; }
		}
		else if (side != side0 || s != sym) {
			fprintf(stderr, "abexpand: %s differs from the inputs before it in side or symmetry\n", name);
			status = 1; if (f != stdin) fclose(f); break;
		}
		size_t rest = 0, got;
		while ((got = fread(in.data() + rest, 1, in.size() - rest, f)) > 0) {
			const size_t len = rest + got, whole = len - len % RECORD;
			unsigned char* w = obuf.data();
			if (!sym) { memcpy(w, in.data(), whole); w += whole; written += whole / RECORD; }
			else {
				for (size_t p = 0; p < whole; p += RECORD) {
					int64_t a; uint32_t b;
					memcpy(&a, in.data() + p, 8); memcpy(&b, in.data() + p + 8, 4);
					int64_t o[4][2];
					const int n = absym::expand(sym, a, (int64_t)b, o);
					for (int t = 0; t < n; t++) {
						const uint32_t ob = (uint32_t)o[t][1];
						memcpy(w, &o[t][0], 8); memcpy(w + 8, &ob, 4); w += RECORD;
					}
					written += n;
				}
			}
			read_pairs += whole / RECORD;
			if (fwrite(obuf.data(), 1, w - obuf.data(), out) != (size_t)(w - obuf.data())) { perror("abexpand: write"); status = 1; break; }
			rest = len - whole;
			memmove(in.data(), in.data() + whole, rest);
		}
		if (ferror(f)) { fprintf(stderr, "abexpand: error reading %s\n", name); status = 1; }
		if (rest) fprintf(stderr, "abexpand: warning: %s ends with %zu bytes of an incomplete pair (ignored)\n", name, rest);
		if (f != stdin) fclose(f);
		if (status) break;
	}
	if (fflush(out) != 0 || (!to_stdout && fclose(out) != 0)) { perror("abexpand: write"); status = 1; }
	fprintf(stderr, "abexpand: %llu pairs read, %llu written (%s%s)\n", read_pairs, written,
		sym ? "symmetry " : "no symmetry: copied", sym ? absym::name(sym) : "");
	return status;
}
