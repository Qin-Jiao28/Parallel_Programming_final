#include <iostream>
#include <string>
#include <cstring>

// immintrin.h 是 x86 特有的头文件，ARM 服务器上没有
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>

#define F_SIMD(x,y,z) \
    _mm_or_si128(_mm_and_si128((x), (y)), _mm_andnot_si128((x), (z)))

#define G_SIMD(x,y,z) \
    _mm_or_si128(_mm_and_si128((x), (z)), _mm_andnot_si128((z), (y)))

#define H_SIMD(x,y,z) \
    _mm_xor_si128(_mm_xor_si128((x), (y)), (z))

#define I_SIMD(x,y,z) \
    _mm_xor_si128((y), _mm_or_si128((x), _mm_xor_si128((z), _mm_set1_epi32(0xFFFFFFFF))))

#define ROTATELEFT_SIMD(x,n) \
    _mm_or_si128(_mm_slli_epi32((x), (n)), _mm_srli_epi32((x), (32 - (n))))

#define FF_SIMD(a,b,c,d,x,s,ac) { \
    (a) = _mm_add_epi32((a), F_SIMD((b), (c), (d))); \
    (a) = _mm_add_epi32((a), (x)); \
    (a) = _mm_add_epi32((a), _mm_set1_epi32((ac))); \
    (a) = ROTATELEFT_SIMD((a), (s)); \
    (a) = _mm_add_epi32((a), (b)); \
}

#define GG_SIMD(a,b,c,d,x,s,ac) { \
    (a) = _mm_add_epi32((a), G_SIMD((b), (c), (d))); \
    (a) = _mm_add_epi32((a), (x)); \
    (a) = _mm_add_epi32((a), _mm_set1_epi32((ac))); \
    (a) = ROTATELEFT_SIMD((a), (s)); \
    (a) = _mm_add_epi32((a), (b)); \
}

#define HH_SIMD(a,b,c,d,x,s,ac) { \
    (a) = _mm_add_epi32((a), H_SIMD((b), (c), (d))); \
    (a) = _mm_add_epi32((a), (x)); \
    (a) = _mm_add_epi32((a), _mm_set1_epi32((ac))); \
    (a) = ROTATELEFT_SIMD((a), (s)); \
    (a) = _mm_add_epi32((a), (b)); \
}

#define II_SIMD(a,b,c,d,x,s,ac) { \
    (a) = _mm_add_epi32((a), I_SIMD((b), (c), (d))); \
    (a) = _mm_add_epi32((a), (x)); \
    (a) = _mm_add_epi32((a), _mm_set1_epi32((ac))); \
    (a) = ROTATELEFT_SIMD((a), (s)); \
    (a) = _mm_add_epi32((a), (b)); \
}
#endif

using namespace std;

typedef unsigned char Byte;
typedef unsigned int bit32;

#define s11 7
#define s12 12
#define s13 17
#define s14 22
#define s21 5
#define s22 9
#define s23 14
#define s24 20
#define s31 4
#define s32 11
#define s33 16
#define s34 23
#define s41 6
#define s42 10
#define s43 15
#define s44 21

#define F(x, y, z) (((x) & (y)) | ((~x) & (z)))
#define G(x, y, z) (((x) & (z)) | ((y) & (~z)))
#define H(x, y, z) ((x) ^ (y) ^ (z))
#define I(x, y, z) ((y) ^ ((x) | (~z)))

#define ROTATELEFT(num, n) (((num) << (n)) | ((num) >> (32-(n))))

#define FF(a, b, c, d, x, s, ac) { \
  (a) += F ((b), (c), (d)) + (x) + ac; \
  (a) = ROTATELEFT ((a), (s)); \
  (a) += (b); \
}

#define GG(a, b, c, d, x, s, ac) { \
  (a) += G ((b), (c), (d)) + (x) + ac; \
  (a) = ROTATELEFT ((a), (s)); \
  (a) += (b); \
}
#define HH(a, b, c, d, x, s, ac) { \
  (a) += H ((b), (c), (d)) + (x) + ac; \
  (a) = ROTATELEFT ((a), (s)); \
  (a) += (b); \
}
#define II(a, b, c, d, x, s, ac) { \
  (a) += I ((b), (c), (d)) + (x) + ac; \
  (a) = ROTATELEFT ((a), (s)); \
  (a) += (b); \
}

void MD5Hash(string input, bit32 *state);
void MD5Hash_SIMD(string input[4], bit32 state[4][4]);

#ifdef __CUDACC__
#include <vector>
#include <array>
void MD5Hash_GPU_Batch(const vector<string>& passwords, vector<array<bit32, 4>>& hashes);
#endif
