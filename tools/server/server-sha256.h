#pragma once

// Minimal FIPS 180-4 SHA-256 for the APC prefix-state registry (t_0f565a7c).
// See wiki/projects/llama-cpp-optium/prefix-cache-registry-adr-2026-12-10.md (sec. 3).
// Reference-structure implementation validated against golden vectors by
// test-server-prefix-registry. Used for cache addressing integrity, not for
// secrets; no constant-time guarantees claimed or needed.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

struct sha256_ctx {
    uint32_t state[8];
    uint64_t bitlen;
    uint32_t datalen;
    uint8_t  data[64];
};

void sha256_init(sha256_ctx * ctx);
void sha256_update(sha256_ctx * ctx, const void * data, size_t len);
void sha256_final(sha256_ctx * ctx, uint8_t digest[32]);

std::array<uint8_t, 32> sha256(const void * data, size_t len);
std::string              sha256_hex(const void * data, size_t len);
