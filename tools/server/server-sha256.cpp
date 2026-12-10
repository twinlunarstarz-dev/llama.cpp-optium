#include "server-sha256.h"

#include <cstring>

namespace {

constexpr uint32_t K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }
inline uint32_t f_ch(uint32_t x, uint32_t y, uint32_t z)  { return (x & y) | (~x & z); }
inline uint32_t f_maj(uint32_t x, uint32_t y, uint32_t z) { return (x & y) | (x & z) | (y & z); }
inline uint32_t big0(uint32_t x) { return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22); }
inline uint32_t big1(uint32_t x) { return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25); }
inline uint32_t sml0(uint32_t x) { return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3); }
inline uint32_t sml1(uint32_t x) { return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10); }

void sha256_transform(sha256_ctx * ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
               (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        w[i] = sml1(w[i - 2]) + w[i - 7] + sml0(w[i - 15]) + w[i - 16];
    }

    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t t1 = h + big1(e) + f_ch(e, f, g) + K[i] + w[i];
        const uint32_t t2 = big0(a) + f_maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

} // namespace

void sha256_init(sha256_ctx * ctx) {
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bitlen   = 0;
    ctx->datalen  = 0;
}

void sha256_update(sha256_ctx * ctx, const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    ctx->bitlen += uint64_t(len) * 8;

    if (ctx->datalen) {
        const size_t fill = 64 - ctx->datalen;
        if (len < fill) {
            std::memcpy(ctx->data + ctx->datalen, p, len);
            ctx->datalen += uint32_t(len);
            return;
        }
        std::memcpy(ctx->data + ctx->datalen, p, fill);
        sha256_transform(ctx, ctx->data);
        p   += fill;
        len -= fill;
        ctx->datalen = 0;
    }

    while (len >= 64) {
        sha256_transform(ctx, p);
        p   += 64;
        len -= 64;
    }

    if (len) {
        std::memcpy(ctx->data, p, len);
        ctx->datalen = uint32_t(len);
    }
}

void sha256_final(sha256_ctx * ctx, uint8_t digest[32]) {
    // capture the true message length BEFORE padding passes through update()
    const uint64_t msg_bitlen = ctx->bitlen;

    // append 0x80 + zeros so that (datalen + m) % 64 == 56, then the 8-byte
    // big-endian length makes the total a whole number of blocks
    size_t m = (56 - (ctx->datalen % 64) + 64) % 64;
    if (m == 0) {
        m = 64;
    }

    uint8_t buf[72];
    buf[0] = 0x80;
    std::memset(buf + 1, 0, m - 1);
    for (int i = 0; i < 8; ++i) {
        buf[m + i] = uint8_t(msg_bitlen >> (56 - 8 * i));
    }

    sha256_update(ctx, buf, m + 8);

    for (int i = 0; i < 8; ++i) {
        digest[i * 4]     = uint8_t(ctx->state[i] >> 24);
        digest[i * 4 + 1] = uint8_t(ctx->state[i] >> 16);
        digest[i * 4 + 2] = uint8_t(ctx->state[i] >> 8);
        digest[i * 4 + 3] = uint8_t(ctx->state[i]);
    }

    sha256_init(ctx); // leave the context clean
}

std::array<uint8_t, 32> sha256(const void * data, size_t len) {
    sha256_ctx ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    std::array<uint8_t, 32> digest{};
    sha256_final(&ctx, digest.data());
    return digest;
}

std::string sha256_hex(const void * data, size_t len) {
    const auto d = sha256(data, len);
    static const char * hexd = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[2 * i]     = hexd[d[i] >> 4];
        s[2 * i + 1] = hexd[d[i] & 0xf];
    }
    return s;
}
