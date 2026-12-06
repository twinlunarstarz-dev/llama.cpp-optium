#include <map>
#include "llama-model-loader.h"


// Free memory right now, in MiB, as the kernel sees it (page cache included).
static size_t moe_meminfo_mib(const char * key) {
    FILE * f = fopen("/proc/meminfo", "r");
    if (f == nullptr) {
        return 0;
    }
    char line[256];
    size_t out = 0;
    const size_t klen = strlen(key);
    while (fgets(line, sizeof(line), f) != nullptr) {
        if (strncmp(line, key, klen) == 0) {
            unsigned long long kb = 0;
            if (sscanf(line + klen, ": %llu kB", &kb) == 1) {
                out = (size_t) (kb / 1024);
            }
            break;
        }
    }
    fclose(f);
    return out;
}

// A fixed --moe-ram-mib is sized from *total* RAM, but the RAM tier is anonymous
// memory and therefore competes with the KV cache, the draft model and every other
// process in the same cgroup slice. When the host is already busy the requested cap
// is unreachable and the arena over-commits, which is what made this server OOM-loop
// mid-load. Clamp to a fraction of what is actually free.
static size_t moe_effective_ram_mib(size_t requested) {
    // The RAM-tier arena is opt-in: rebinding experts to host memory makes the GPU
    // pull weights over PCIe that it could have read straight from the mapped GGUF,
    // which measured 2.9 vs 10.4 tok/s prompt and multi-minute stalls on this host.
    // Any config asking for it (a preset, a stale .ini) is pinned to zero unless the
    // operator explicitly opts in.
    if (requested > 0) {
        const char * arena_env = getenv("LLAMA_MOE_ARENA");
        if (arena_env == nullptr || atoi(arena_env) == 0) {
            return 0;
        }
    }
    const size_t avail = moe_meminfo_mib("MemAvailable");
    if (avail == 0) {
        return requested;
    }
    float frac = 0.70f;
    if (const char * e = getenv("LLAMA_MOE_RAM_FRACTION")) {
        const float v = (float) atof(e);
        if (v > 0.0f && v <= 1.0f) {
            frac = v;
        }
    }
    // Headroom for everything the arena does not own: KV cache, compute buffers,
    // draft model, page cache for attention weights.
    const size_t reserve = 6144;
    const size_t share   = (size_t) ((double) avail * (double) frac);
    size_t budget        = share > reserve ? share - reserve : share / 2;

    // MemAvailable counts reclaimable page cache, and the mmap'd GGUF *is* page cache.
    // Sizing the anonymous arena off that number lets the preload consume the very pages
    // that were serving expert reads, which is how a 31 GiB arena drove this host into
    // swap and stalled the whole box. Bound it by physical RAM as well.
    const size_t total = moe_meminfo_mib("MemTotal");
    if (total > 0) {
        const size_t hard = (size_t) ((double) total * (double) frac);
        const size_t cap  = hard > reserve ? hard - reserve : hard / 2;
        if (cap < budget) {
            budget = cap;
        }
    }
    return requested < budget ? requested : budget;
}

// Memory-pressure governor for the arena preload. The preload is a synchronous burst of
// anonymous writes; if the host is already short on free memory it evicts the page cache
// the same process is reading experts from and the machine stalls. These helpers let the
// preload pace itself and give up early (the arena then fills on demand) instead of
// turning a load into a system-wide hang.
static bool moe_read_proc_line(const char * path, const char * key, char * out, size_t out_cap) {
    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        return false;
    }
    char line[512];
    bool found = false;
    const size_t klen = strlen(key);
    while (fgets(line, sizeof(line), f) != nullptr) {
        if (strncmp(line, key, klen) == 0) {
            size_t n = strlen(line);
            while (n > 0 && (line[n-1] == '\n' || line[n-1] == '\r')) {
                line[--n] = '\0';
            }
            snprintf(out, out_cap, "%s", line + klen);
            found = true;
            break;
        }
    }
    fclose(f);
    return found;
}

// "some avg10=0.00 avg60=0.00 avg300=0.00 total=0" -> 0.00 ; 0.0 when unavailable
static double moe_memory_pressure(void) {
    char line[512];
    if (!moe_read_proc_line("/proc/pressure/memory", "some", line, sizeof(line))) {
        return 0.0;
    }
    const char * p = strstr(line, "avg10=");
    return p != nullptr ? atof(p + 6) : 0.0;
}

static size_t moe_swap_used_mib(void) {
    const size_t total = moe_meminfo_mib("SwapTotal");
    const size_t free_ = moe_meminfo_mib("SwapFree");
    return total > free_ ? total - free_ : 0;
}



#include "ggml-alloc.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-hparams.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdarg>
#include <cerrno>
#include <cstring>
#include <deque>
#include <future>
#include <regex>
#include <fstream>
#include <fstream>
#include <unordered_set>
#include <thread>
#include <mutex>
#include <set>
#include <atomic>
#include <chrono>
#include <condition_variable>


static const size_t kiB = 1024;
static const size_t MiB = 1024*kiB;
static const size_t GiB = 1024*MiB;

const char * llama_file_version_name(llama_fver version) {
    switch (version) {
        case GGUF_FILE_VERSION_V1: return "GGUF V1 (support until nov 2023)";
        case GGUF_FILE_VERSION_V2: return "GGUF V2";
        case GGUF_FILE_VERSION_V3: return "GGUF V3 (latest)";
    }

    return "unknown";
}

#define LLAMA_FTYPE_PREFIX "(guessed) "

const char * llama_ftype_name(llama_ftype ftype) {
    static constexpr size_t guessed_prefix_len = sizeof(LLAMA_FTYPE_PREFIX) - 1;
    const char * name;
    switch ((enum llama_ftype) (ftype & ~LLAMA_FTYPE_GUESSED)) {
        case LLAMA_FTYPE_ALL_F32:          name = LLAMA_FTYPE_PREFIX "all F32"; break;
        case LLAMA_FTYPE_MOSTLY_F16:       name = LLAMA_FTYPE_PREFIX "F16"; break;
        case LLAMA_FTYPE_MOSTLY_BF16:      name = LLAMA_FTYPE_PREFIX "BF16"; break;
        case LLAMA_FTYPE_MOSTLY_Q1_0:      name = LLAMA_FTYPE_PREFIX "Q1_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_0:      name = LLAMA_FTYPE_PREFIX "Q2_0"; break;
        case LLAMA_FTYPE_MOSTLY_PQ2_0:     name = LLAMA_FTYPE_PREFIX "PQ2_0 - 2.13 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_PQ2_0_LEGACY:name = LLAMA_FTYPE_PREFIX "PQ2_0 - 2.13 bpw (legacy)"; break;
        case LLAMA_FTYPE_MOSTLY_PTQ1_0:    name = LLAMA_FTYPE_PREFIX "PTQ1_0 - 1.75 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_Q1_0_g128: name = LLAMA_FTYPE_PREFIX "Q1_0_g128 - 2.125 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_Q1_T_g128: name = LLAMA_FTYPE_PREFIX "Q1_T_g128 - 1.75 bpw ternary (trit)"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_0:      name = LLAMA_FTYPE_PREFIX "Q4_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_1:      name = LLAMA_FTYPE_PREFIX "Q4_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_0:      name = LLAMA_FTYPE_PREFIX "Q5_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_1:      name = LLAMA_FTYPE_PREFIX "Q5_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q8_0:      name = LLAMA_FTYPE_PREFIX "Q8_0"; break;
        case LLAMA_FTYPE_MOSTLY_MXFP4_MOE: name = LLAMA_FTYPE_PREFIX "MXFP4 MoE"; break;
        case LLAMA_FTYPE_MOSTLY_NVFP4:     name = LLAMA_FTYPE_PREFIX "NVFP4"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K:      name = LLAMA_FTYPE_PREFIX "Q2_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K_S:    name = LLAMA_FTYPE_PREFIX "Q2_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_S:    name = LLAMA_FTYPE_PREFIX "Q3_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_M:    name = LLAMA_FTYPE_PREFIX "Q3_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_L:    name = LLAMA_FTYPE_PREFIX "Q3_K - Large"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_S:    name = LLAMA_FTYPE_PREFIX "Q4_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_M:    name = LLAMA_FTYPE_PREFIX "Q4_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_S:    name = LLAMA_FTYPE_PREFIX "Q5_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_M:    name = LLAMA_FTYPE_PREFIX "Q5_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q6_K:      name = LLAMA_FTYPE_PREFIX "Q6_K"; break;
        case LLAMA_FTYPE_MOSTLY_TQ1_0:     name = LLAMA_FTYPE_PREFIX "TQ1_0 - 1.69 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_TQ2_0:     name = LLAMA_FTYPE_PREFIX "TQ2_0 - 2.06 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XXS:   name = LLAMA_FTYPE_PREFIX "IQ2_XXS - 2.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XS:    name = LLAMA_FTYPE_PREFIX "IQ2_XS - 2.3125 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_S:     name = LLAMA_FTYPE_PREFIX "IQ2_S - 2.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_M:     name = LLAMA_FTYPE_PREFIX "IQ2_M - 2.7 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XS:    name = LLAMA_FTYPE_PREFIX "IQ3_XS - 3.3 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XXS:   name = LLAMA_FTYPE_PREFIX "IQ3_XXS - 3.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_S:     name = LLAMA_FTYPE_PREFIX "IQ1_S - 1.5625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_M:     name = LLAMA_FTYPE_PREFIX "IQ1_M - 1.75 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_NL:    name = LLAMA_FTYPE_PREFIX "IQ4_NL - 4.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_XS:    name = LLAMA_FTYPE_PREFIX "IQ4_XS - 4.25 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_S:     name = LLAMA_FTYPE_PREFIX "IQ3_S - 3.4375 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_M:     name = LLAMA_FTYPE_PREFIX "IQ3_S mix - 3.66 bpw"; break;
        default:                           name = LLAMA_FTYPE_PREFIX "unknown, may not work"; break;
    }
    return (ftype & LLAMA_FTYPE_GUESSED) ? name : name + guessed_prefix_len;
}

#undef LLAMA_FTYPE_PREFIX

// return a list of splits for a given path
// for example, given "<name>-00002-of-00004.gguf", returns list of all 4 splits
static std::vector<std::string> llama_get_list_splits(const std::string & path, const int idx, const int n_split) {
    std::vector<std::string> paths;
    std::string split_prefix;
    std::vector<char> buf(llama_path_max(), 0);

    {
        int ret = llama_split_prefix(buf.data(), buf.size(), path.c_str(), idx, n_split);
        if (!ret) {
            throw std::runtime_error(format("invalid split file name: %s", path.c_str()));
        }
        split_prefix = std::string(buf.data(), ret);
    }

    if (split_prefix.empty()) {
        throw std::runtime_error(format("invalid split file: %s", path.c_str()));
    }

    for (int idx = 0; idx < n_split; ++idx) {
        int ret = llama_split_path(buf.data(), buf.size(), split_prefix.c_str(), idx, n_split);
        paths.push_back(std::string(buf.data(), ret));
    }

    return paths;
}

namespace GGUFMeta {
    template <typename T, gguf_type gt_, T (*gfun)(const gguf_context *, const int64_t)>
    struct GKV_Base_Type {
        static constexpr gguf_type gt = gt_;

        static T getter(const gguf_context * ctx, const int kid) {
            return gfun(ctx, kid);
        }
    };

    template<typename T> struct GKV_Base;

    template<> struct GKV_Base<bool        >: GKV_Base_Type<bool,         GGUF_TYPE_BOOL,    gguf_get_val_bool> {};
    template<> struct GKV_Base<uint8_t     >: GKV_Base_Type<uint8_t,      GGUF_TYPE_UINT8,   gguf_get_val_u8  > {};
    template<> struct GKV_Base<uint16_t    >: GKV_Base_Type<uint16_t,     GGUF_TYPE_UINT16,  gguf_get_val_u16 > {};
    template<> struct GKV_Base<uint32_t    >: GKV_Base_Type<uint32_t,     GGUF_TYPE_UINT32,  gguf_get_val_u32 > {};
    template<> struct GKV_Base<uint64_t    >: GKV_Base_Type<uint64_t,     GGUF_TYPE_UINT64,  gguf_get_val_u64 > {};
    template<> struct GKV_Base<int8_t      >: GKV_Base_Type<int8_t,       GGUF_TYPE_INT8,    gguf_get_val_i8  > {};
    template<> struct GKV_Base<int16_t     >: GKV_Base_Type<int16_t,      GGUF_TYPE_INT16,   gguf_get_val_i16 > {};
    template<> struct GKV_Base<int32_t     >: GKV_Base_Type<int32_t,      GGUF_TYPE_INT32,   gguf_get_val_i32 > {};
    template<> struct GKV_Base<int64_t     >: GKV_Base_Type<int64_t,      GGUF_TYPE_INT64,   gguf_get_val_i64 > {};
    template<> struct GKV_Base<float       >: GKV_Base_Type<float,        GGUF_TYPE_FLOAT32, gguf_get_val_f32 > {};
    template<> struct GKV_Base<double      >: GKV_Base_Type<double,       GGUF_TYPE_FLOAT64, gguf_get_val_f64 > {};
    template<> struct GKV_Base<const char *>: GKV_Base_Type<const char *, GGUF_TYPE_STRING,  gguf_get_val_str > {};

    template<> struct GKV_Base<std::string> {
        static constexpr gguf_type gt = GGUF_TYPE_STRING;

        static std::string getter(const gguf_context * ctx, const int kid) {
            return gguf_get_val_str(ctx, kid);
        }
    };

    struct ArrayInfo {
        const gguf_type gt;
        const size_t length;
        const void * data;
    };

    template<> struct GKV_Base<ArrayInfo> {
        public:
        static constexpr gguf_type gt = GGUF_TYPE_ARRAY;
        static ArrayInfo getter(const gguf_context *ctx, const int k) {
            const enum gguf_type arr_type = gguf_get_arr_type(ctx, k);
            return ArrayInfo {
                arr_type,
                gguf_get_arr_n(ctx, k),
                arr_type == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(ctx, k),
            };
        }
    };

    template<typename T>
    class GKV : public GKV_Base<T> {
        GKV() = delete;

        public:
        static T get_kv(const gguf_context * ctx, const int k) {
            const enum gguf_type kt = gguf_get_kv_type(ctx, k);

            if (kt != GKV::gt) {
                throw std::runtime_error(format("key %s has wrong type %s but expected type %s",
                    gguf_get_key(ctx, k), gguf_type_name(kt), gguf_type_name(GKV::gt)));
            }
            return GKV::getter(ctx, k);
        }

        static const char * override_type_to_str(const llama_model_kv_override_type ty) {
            switch (ty) {
                case LLAMA_KV_OVERRIDE_TYPE_BOOL:  return "bool";
                case LLAMA_KV_OVERRIDE_TYPE_INT:   return "int";
                case LLAMA_KV_OVERRIDE_TYPE_FLOAT: return "float";
                case LLAMA_KV_OVERRIDE_TYPE_STR:   return "str";
            }
            return "unknown";
        }

        static bool validate_override(const llama_model_kv_override_type expected_type, const struct llama_model_kv_override * ovrd) {
            if (!ovrd) { return false; }
            if (ovrd->tag == expected_type) {
                LLAMA_LOG_INFO("%s: Using metadata override (%5s) '%s' = ",
                    __func__, override_type_to_str(ovrd->tag), ovrd->key);
                switch (ovrd->tag) {
                    case LLAMA_KV_OVERRIDE_TYPE_BOOL:  {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_bool ? "true" : "false");
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_INT:   {
                        LLAMA_LOG_INFO("%" PRId64 "\n", ovrd->val_i64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_FLOAT: {
                        LLAMA_LOG_INFO("%.6f\n", ovrd->val_f64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_STR: {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_str);
                    } break;
                    default:
                        // Shouldn't be possible to end up here, but just in case...
                        throw std::runtime_error(
                            format("Unsupported attempt to override %s type for metadata key %s\n",
                                override_type_to_str(ovrd->tag), ovrd->key));
                }
                return true;
            }
            LLAMA_LOG_WARN("%s: Warning: Bad metadata override type for key '%s', expected %s but got %s\n",
                __func__, ovrd->key, override_type_to_str(expected_type), override_type_to_str(ovrd->tag));
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, bool>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_BOOL, ovrd)) {
                target = ovrd->val_bool;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<!std::is_same<OT, bool>::value && std::is_integral<OT>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_INT, ovrd)) {
                target = ovrd->val_i64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_floating_point<OT>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_FLOAT, ovrd)) {
                target = ovrd->val_f64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, std::string>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_STR, ovrd)) {
                target = ovrd->val_str;
                return true;
            }
            return false;
        }

        static bool set(const gguf_context * ctx, const int k, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            if (try_override<T>(target, ovrd)) {
                return true;
            }
            if (k < 0) { return false; }
            target = get_kv(ctx, k);
            return true;
        }

        static bool set(const gguf_context * ctx, const char * key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, gguf_find_key(ctx, key), target, ovrd);
        }

        static bool set(const gguf_context * ctx, const std::string & key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, key.c_str(), target, ovrd);
        }
    };
}

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(const std::string & key, T & result, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);


        result = arr_info.length;
        return true;
    }

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(enum llm_kv kid, T & result, bool required) {
        return get_arr_n(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr_n(enum llm_kv kid, uint32_t & result, bool required);
    template std::enable_if<std::is_integral<uint32_t>::value, bool>::type
    llama_model_loader::get_arr_n<uint32_t>(const std::string & key, uint32_t & result, bool required);

    template<typename T>
    bool llama_model_loader::get_arr(const std::string & key, std::vector<T> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);
            result.clear();

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result.emplace_back(value);
            }
        } else {
            result.resize(arr_info.length);
            result.assign((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length);
        }

        return true;
    }

    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_BOOL:
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if (arr_info.length > N_MAX) {
            throw std::runtime_error(format("array length %u for key %s exceeds max %u", (uint32_t) arr_info.length, key.c_str(), (uint32_t) N_MAX));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result[i] = value;
            }
        } else {
            if (arr_info.gt == GGUF_TYPE_BOOL) {
                const int8_t * values = (const int8_t *) arr_info.data;
                std::transform(values, values + arr_info.length, result.begin(), [](int8_t x) {
                    return static_cast<T>(x != 0);
                });
            } else {
                std::copy((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length, result.begin());
            }
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_arr(enum llm_kv kid, T & result, bool required) {
        return get_arr(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr<std::vector<std::string>>(enum llm_kv kid, std::vector<std::string> & result, bool required);
    template bool llama_model_loader::get_arr<std::string>(const std::string & key, std::vector<std::string> & result, bool required);
    template bool llama_model_loader::get_arr<int32_t>(const std::string & key, std::vector<int32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<int32_t, 512>>(enum llm_kv kid, std::array<int32_t, 512> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<int32_t>>(enum llm_kv kid, std::vector<int32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint32_t, LLAMA_MAX_LAYERS>>(enum llm_kv kid, std::array<uint32_t, LLAMA_MAX_LAYERS> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint32_t>>(enum llm_kv kid, std::vector<uint32_t> & result, bool required);
    template bool llama_model_loader::get_arr<uint32_t>(const std::string & key, std::vector<uint32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_NGRAM>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_NGRAM> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_HEADS>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_HEADS> & result, bool required);

    template<typename T>
    bool llama_model_loader::get_key(const std::string & key, T & result, bool required) {
        auto it = kv_overrides.find(key);

        const struct llama_model_kv_override * override =
            it != kv_overrides.end() ? &it->second : nullptr;

        const bool found = GGUFMeta::GKV<T>::set(metadata, key, result, override);

        if (required && !found) {
            throw std::runtime_error(format("key not found in model: %s", key.c_str()));
        }

        return found;
    }

    template<typename T>
    bool llama_model_loader::get_key(enum llm_kv kid, T & result, bool required) {
        return get_key(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_key<bool>       (enum llm_kv kid, bool & result,        bool required);
    template bool llama_model_loader::get_key<bool>       (const std::string & key, bool & result, bool required);
    template bool llama_model_loader::get_key<float>      (enum llm_kv kid, float & result,       bool required);
    template bool llama_model_loader::get_key<uint32_t>   (enum llm_kv kid, uint32_t & result,    bool required);
    template bool llama_model_loader::get_key<std::string>(enum llm_kv kid, std::string & result, bool required);

    template<>
    bool llama_model_loader::get_key(enum llm_kv kid, enum llama_pooling_type & result, bool required) {
        uint32_t tmp;
        const bool found = get_key(kid, tmp, required);
        if (found) {
            result = (enum llama_pooling_type) tmp;
        } else {
            result = LLAMA_POOLING_TYPE_UNSPECIFIED;
        }
        return found;
    }

    // get array of n <= N_MAX elements, or a single element repeated n times
    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required) {
        if (n > N_MAX) {
            throw std::runtime_error(format("n > N_MAX: %u > %u for key %s", n, (uint32_t) N_MAX, key.c_str()));
        }

        // a valid KV override takes precedence over GGUF metadata whether the
        // key is a scalar, a per-layer array, or absent entirely; the value
        // broadcasts across all n slots
        if (kv_overrides.find(key) != kv_overrides.end()) {
            T value;
            if (get_key(key, value, false)) {
                for (uint32_t i = 0; i < n; i++) {
                    result[i] = value;
                }
                return true;
            }
        }

        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        if (gguf_get_kv_type(metadata, kid) == GGUF_TYPE_ARRAY) {
            struct GGUFMeta::ArrayInfo arr_info =
                GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);

            if (n != arr_info.length) {
                throw std::runtime_error(format("key %s has wrong array length; expected %u, got %u", key.c_str(), n, (uint32_t) arr_info.length));
            }

            return get_arr(key, result, required);
        }

        T value;

        bool ok = get_key(key, value, required);
        if (!ok) {
            return false;
        }

        for (uint32_t i = 0; i < n; i++) {
            result[i] = value;
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required) {
        return get_key_or_arr(llm_kv(kid), result, n, required);
    }

    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required) {
        const std::string key = llm_kv(kid);

        const int id = gguf_find_key(metadata, key.c_str());

        if (id < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        // throw and error if type is an array
        if (gguf_get_kv_type(metadata, id) == GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("expected scalar, found array for key: %s", key.c_str()));
            }
            return false;
        }

        return get_key(key, result, required);
    }

    // TODO: this is not very clever - figure out something better
    template bool llama_model_loader::get_key_or_arr<std::array<int,      4>>  (enum llm_kv kid, std::array<int,      4>   & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<uint32_t, 512>>(enum llm_kv kid, std::array<uint32_t, 512> & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<float,    512>>(enum llm_kv kid, std::array<float,    512> & result, uint32_t n, bool required);


// Read a per-layer uint32 array (or a scalar broadcast to every layer) from GGUF
// metadata. Returns false when the key is absent or its element type is not an
// integer type we can read; `out` is then left sized n_layer and zeroed, which
// is also what llama_hparams holds for an absent key - so the geometry
// fingerprint computed on either side stays identical.
static bool moe_read_layer_array(struct gguf_context * metadata, const std::string & key, int n_layer, std::vector<uint32_t> & out) {
    out.assign((size_t) std::max(0, n_layer), 0);
    if (metadata == nullptr || n_layer <= 0 || key.empty()) {
        return false;
    }
    const int kid = gguf_find_key(metadata, key.c_str());
    if (kid < 0) {
        return false;
    }
    const enum gguf_type kt = gguf_get_kv_type(metadata, kid);
    if (kt == GGUF_TYPE_ARRAY) {
        const size_t n = gguf_get_arr_n(metadata, kid);
        const enum gguf_type at = gguf_get_arr_type(metadata, kid);
        const void * data = gguf_get_arr_data(metadata, kid);
        if (data == nullptr) {
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t v = 0;
            if      (at == GGUF_TYPE_UINT32) v = ((const uint32_t *) data)[i];
            else if (at == GGUF_TYPE_INT32)  v = (uint32_t) ((const int32_t *) data)[i];
            else if (at == GGUF_TYPE_UINT64) v = (uint32_t) ((const uint64_t *) data)[i];
            else if (at == GGUF_TYPE_INT64)  v = (uint32_t) ((const int64_t *) data)[i];
            else return false;
            if ((int) i < n_layer) {
                out[i] = v;
            }
        }
        return true;
    }
    uint32_t v = 0;
    if      (kt == GGUF_TYPE_UINT32) v = gguf_get_val_u32(metadata, kid);
    else if (kt == GGUF_TYPE_INT32)  v = (uint32_t) gguf_get_val_i32(metadata, kid);
    else if (kt == GGUF_TYPE_UINT64) v = (uint32_t) gguf_get_val_u64(metadata, kid);
    else if (kt == GGUF_TYPE_INT64)  v = (uint32_t) gguf_get_val_i64(metadata, kid);
    else return false;
    std::fill(out.begin(), out.end(), v); // scalar: every layer uses the same value
    return true;
}

llama_model_loader::llama_model_loader(
        struct gguf_context * meta,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits,
        FILE * file,
        llama_load_mode load_mode,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p,
        // MoE tiered placement parameters
        size_t moe_ram_mib,
        const char * moe_placement,
        bool moe_pin_decode,
        const float * tensor_split,
        int n_devices,
        const char * moe_hot)
        : metadata(meta), set_tensor_data(set_tensor_data), set_tensor_data_ud(set_tensor_data_ud) {
    (void) moe_ram_mib;
    (void) moe_placement;
    (void) moe_hot;
    (void) moe_pin_decode;
    (void) tensor_split;
    (void) n_devices;
    int trace = 0;
    if (getenv("LLAMA_TRACE")) {
        trace = atoi(getenv("LLAMA_TRACE"));
    }

    if (param_overrides_p != nullptr) {
        for (const struct llama_model_kv_override * p = param_overrides_p; p->key[0] != 0; p++) {
            kv_overrides.insert({std::string(p->key), *p});
        }
    }

    tensor_buft_overrides = param_tensor_buft_overrides_p;

    this->use_mmap      = load_mode == LLAMA_LOAD_MODE_MMAP || load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK || load_mode == LLAMA_LOAD_MODE_AUTO;
    this->use_direct_io = load_mode == LLAMA_LOAD_MODE_DIRECT_IO;

    if (!fname.empty()) {
        // Load the main GGUF
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file(fname.c_str(), params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from %s", __func__, fname.c_str()));
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(fname.c_str(), "rb", use_direct_io));
        contexts.emplace_back(ctx);

        // Save tensors data offset of the main file.
        // For subsidiary files, `meta` tensor data offset must not be used,
        // so we build a unified tensors index for weights.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // make sure there is no duplicated tensor names
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
        auto paths = splits;
        uint16_t n_split = 0;
        size_t n_backbone = 1;
        const std::string kv_split_no = llm_kv(LLM_KV_SPLIT_NO);
        get_key(llm_kv(LLM_KV_SPLIT_COUNT), n_split, false);

        if (n_split > 1) {
            // make sure the main file is loaded first
            uint16_t idx = 0;
            get_key(kv_split_no, idx);
            if (idx != 0) {
                throw std::runtime_error(format("illegal split file idx: %d (file: %s), model must be loaded with the first split", idx, fname.c_str()));
            }

            std::vector<char> prefix(fname.size() + 1, 0);
            if (paths.empty() || llama_split_prefix(prefix.data(), prefix.size(), fname.c_str(), idx, n_split)) {
                auto backbone = llama_get_list_splits(fname, idx, n_split);
                auto file_name = [](const std::string & path) {
                    return path.substr(path.find_last_of("/\\") + 1);
                };
                std::vector<std::string> extras;
                for (const auto & path : paths) {
                    auto it = std::find_if(backbone.begin(), backbone.end(), [&](const std::string & b) {
                        return file_name(b) == file_name(path);
                    });
                    if (it != backbone.end()) {
                        *it = path; // given path wins, splits can be in different dirs
                    } else {
                        extras.push_back(path);
                    }
                }
                paths = std::move(backbone);
                paths.insert(paths.end(), extras.begin(), extras.end());
            } else if (paths.size() != n_split) {
                throw std::runtime_error(format("invalid split count, given: %zu splits, but expected %d", paths.size(), n_split));
            }
            n_backbone = n_split;
        } else if (paths.empty()) {
            paths.push_back(fname);
        }

        if (trace > 0) {
            LLAMA_LOG_INFO("%s: loading %zu GGUFs (%zu backbone)\n", __func__, paths.size(), n_backbone);
        }

        if (paths.size() > UINT16_MAX) {
            throw std::runtime_error("too many model files");
        }
        const bool has_extras = paths.size() > n_backbone;

        // special case for PLE-only GGUFs: no need to follow the exact split numbering (allow flexibility)
        // ref: https://github.com/ggml-org/llama.cpp/pull/31185
        auto is_ple_only = [](const gguf_context * ctx) {
            return gguf_get_n_tensors(ctx) == 1 && std::strcmp(gguf_get_tensor_name(ctx, 0), "per_layer_token_embd.weight") == 0;
        };
        bool skip_shard_order_validation = false;
        for (size_t idx = n_backbone; idx < paths.size(); idx++) {
            struct gguf_init_params probe_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ nullptr,
            };
            gguf_context_ptr probe { gguf_init_from_file(paths[idx].c_str(), probe_params) };
            skip_shard_order_validation |= probe && is_ple_only(probe.get());
        }

        size_t n_skipped = 0;
        size_t n_backbone_files = 1;
        int n_backbone_tensors = gguf_get_n_tensors(metadata);
        for (size_t idx = 1; idx < paths.size(); idx++) {
            const char * fname_split = paths[idx].c_str();
            if (skip_shard_order_validation && idx < n_backbone) {
                FILE * f = ggml_fopen(fname_split, "rb");
                if (f == nullptr) {
                    LLAMA_LOG_INFO("%s: GGUF split %s not found, assuming it only holds the per-layer embedding table\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                fclose(f);
            }
            ctx = nullptr; // still owned by contexts, not set by gguf on failure
            struct gguf_init_params split_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ &ctx,
            };
            gguf_context_ptr ctx_gguf { gguf_init_from_file(fname_split, split_params) };
            ggml_context_ptr ctx_ptr(ctx);
            if (!ctx_gguf) {
                throw std::runtime_error(format("%s: failed to load GGUF split from %s", __func__, fname_split));
            }

            bool allow_override_tensor = false;
            if (idx < n_backbone) {
                const int kid = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str());
                if (kid < 0) {
                    throw std::runtime_error(format("missing key %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_UINT16) {
                    throw std::runtime_error(format("invalid type for %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                const uint16_t idx_gguf = gguf_get_val_u16(ctx_gguf.get(), kid);
                if (idx_gguf != idx) {
                    throw std::runtime_error(format("invalid split file idx: %d (file: %s), expected %zu", idx_gguf, fname_split, idx));
                }
                if (skip_shard_order_validation && is_ple_only(ctx_gguf.get())) {
                    LLAMA_LOG_INFO("%s: skipping GGUF split %s, per-layer embedding table given separately\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                n_backbone_tensors += gguf_get_n_tensors(ctx_gguf.get());
            } else {
                // an external PLE table replaces the one in the model, if any
                allow_override_tensor = is_ple_only(ctx_gguf.get());
                const bool numbered = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_COUNT).c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_TENSORS_COUNT).c_str()) >= 0;
                LLAMA_LOG_INFO("%s: appended extra GGUF shard %s%s\n", __func__, fname_split,
                    numbered ? " (declared split numbering ignored)" : "");
            }

            files.emplace_back(new llama_file(fname_split, "rb", use_direct_io));
            contexts.emplace_back(std::move(ctx_ptr));
            if (idx < n_backbone) {
                n_backbone_files = files.size();
            }

            // skipped splits are not in files, so idx != file index
            const uint16_t file_idx = files.size() - 1;
            for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
                const std::string tensor_name = cur->name;
                auto it = weights_map.find(tensor_name);
                if (it != weights_map.end()) {
                    // only override tensors of the model, not of another extra shard
                    if (!allow_override_tensor || it->second.idx >= n_backbone_files) {
                        throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
                    }
                    LLAMA_LOG_INFO("%s: tensor '%s' overridden by %s\n", __func__, tensor_name.c_str(), fname_split);
                    n_elements -= ggml_nelements(it->second.tensor);
                    n_bytes    -= ggml_nbytes(it->second.tensor);
                    weights_map.erase(it);
                }
                n_elements += ggml_nelements(cur);
                n_bytes    += ggml_nbytes(cur);
                weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), file_idx, ctx_gguf.get(), cur));
            }
        }

        if (n_skipped > 0) {
            // the external table can only replace one tensor of the numbered set
            int declared_tensors = 0;
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors);
            if (n_skipped != 1 || n_backbone_tensors + 1 != declared_tensors) {
                throw std::runtime_error(format("incomplete model: %zu split(s) skipped, %d of %d tensors found in the split files", n_skipped, n_backbone_tensors, declared_tensors));
            }
        }
        if (n_split > 1 || has_extras) {
            int declared_tensors = gguf_get_n_tensors(metadata);
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors, n_split > 1 && !has_extras);
            if (declared_tensors != (int) weights_map.size()) {
                if (n_split > 1 && !has_extras) {
                    throw std::runtime_error(format("corrupted model: %d tensors expected but %zu found", declared_tensors, weights_map.size()));
                }
                LLAMA_LOG_INFO("%s: using %zu registered tensors instead of %d declared tensors\n", __func__, weights_map.size(), declared_tensors);
            }
        }
        if (files.size() > 1) {
            LLAMA_LOG_INFO("%s: additional %zu GGUFs metadata loaded.\n", __func__, files.size() - 1);
        }
    } else if (file != nullptr) {
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file_ptr(file, params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from file pointer", __func__));
        }

        // mmap places tensors at their file offsets, so an embedded GGUF must be aligned in the file too
        const size_t tensor_align = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        if (use_mmap && gguf_get_data_offset(metadata) % tensor_align != 0) {
            throw std::runtime_error(format("%s: GGUF data section at file offset %zu is not %zu byte aligned, cannot mmap",
                __func__, gguf_get_data_offset(metadata), tensor_align));
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(file));
        contexts.emplace_back(ctx);

        // Save tensors data offset info of the main file.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // make sure there is no duplicated tensor names
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
    } else {
        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));
    }

    n_kv      = gguf_get_n_kv(metadata);
    n_tensors = weights_map.size();

    fver = (enum llama_fver) gguf_get_version(metadata);

    LLAMA_LOG_INFO("%s: loaded meta data with %d key-value pairs and %d tensors from %s (version %s)\n",
            __func__, n_kv, n_tensors, fname.empty() ? "(file*)" : fname.c_str(), llama_file_version_name(fver));

    // determine file type based on the number of tensors for each quantization and print meta data
    // TODO: make optional
    {
        std::map<enum ggml_type, uint32_t> n_type;

        uint32_t n_type_max = 0;
        enum ggml_type type_max = GGML_TYPE_F32;

        for (const auto & it : weights_map) {
            const llama_tensor_weight & w = it.second;
            const ggml_tensor * tensor = w.tensor;

            enum ggml_type type = tensor->type;

            n_type[type]++;

            if (n_type_max < n_type[type]) {
                n_type_max = n_type[type];
                type_max   = type;
            }

            if (trace > 0) {
                const uint16_t sid = w.idx;
                LLAMA_LOG_INFO("%s: - tensor split %2d: %32s %-8s [ %s ] %8.2f MiB\n", __func__,
                        sid, ggml_get_name(tensor), ggml_type_name(type), llama_format_tensor_shape(tensor).c_str(),
                        ggml_nbytes(tensor)/1024.0f/1024.0f);
            }
        }

        switch (type_max) {
            case GGML_TYPE_F32:     ftype = LLAMA_FTYPE_ALL_F32;        break;
            case GGML_TYPE_F16:     ftype = LLAMA_FTYPE_MOSTLY_F16;     break;
            case GGML_TYPE_BF16:    ftype = LLAMA_FTYPE_MOSTLY_BF16;    break;
            case GGML_TYPE_Q4_0:    ftype = LLAMA_FTYPE_MOSTLY_Q4_0;    break;
            case GGML_TYPE_Q4_1:    ftype = LLAMA_FTYPE_MOSTLY_Q4_1;    break;
            case GGML_TYPE_Q5_0:    ftype = LLAMA_FTYPE_MOSTLY_Q5_0;    break;
            case GGML_TYPE_Q5_1:    ftype = LLAMA_FTYPE_MOSTLY_Q5_1;    break;
            case GGML_TYPE_Q8_0:    ftype = LLAMA_FTYPE_MOSTLY_Q8_0;    break;
            case GGML_TYPE_Q2_K:    ftype = LLAMA_FTYPE_MOSTLY_Q2_K;    break;
            case GGML_TYPE_Q3_K:    ftype = LLAMA_FTYPE_MOSTLY_Q3_K_M;  break;
            case GGML_TYPE_Q4_K:    ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;  break;
            case GGML_TYPE_Q5_K:    ftype = LLAMA_FTYPE_MOSTLY_Q5_K_M;  break;
            case GGML_TYPE_Q6_K:    ftype = LLAMA_FTYPE_MOSTLY_Q6_K;    break;
            case GGML_TYPE_TQ1_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ1_0;   break;
            case GGML_TYPE_TQ2_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ2_0;   break;
            case GGML_TYPE_IQ2_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ2_XXS; break;
            case GGML_TYPE_IQ2_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_XS;  break;
            case GGML_TYPE_IQ2_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ2_S;   break;
            case GGML_TYPE_IQ3_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ3_XXS; break;
            case GGML_TYPE_IQ1_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_S;   break;
            case GGML_TYPE_IQ1_M:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_M;   break;
            case GGML_TYPE_IQ4_NL:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_NL;  break;
            case GGML_TYPE_IQ4_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_XS;  break;
            case GGML_TYPE_IQ3_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ3_S;   break;
            case GGML_TYPE_NVFP4:   ftype = LLAMA_FTYPE_MOSTLY_NVFP4;   break;
            case GGML_TYPE_Q1_0:    ftype = LLAMA_FTYPE_MOSTLY_Q1_0;    break;
            case GGML_TYPE_Q2_0:    ftype = LLAMA_FTYPE_MOSTLY_Q2_0;    break;
            case GGML_TYPE_PQ2_0:   ftype = LLAMA_FTYPE_MOSTLY_PQ2_0;   break;
            case GGML_TYPE_PTQ1_0:  ftype = LLAMA_FTYPE_MOSTLY_PTQ1_0;  break;
            case GGML_TYPE_Q1_0_g128: ftype = LLAMA_FTYPE_MOSTLY_Q1_0_g128; break;
            case GGML_TYPE_Q1_T_g128: ftype = LLAMA_FTYPE_MOSTLY_Q1_T_g128; break;
            default:
                {
                    LLAMA_LOG_WARN("%s: unknown type %s\n", __func__, ggml_type_name(type_max));
                    ftype = LLAMA_FTYPE_ALL_F32;
                } break;
        }

        // this is a way to mark that we have "guessed" the file type
        ftype = (llama_ftype) (ftype | LLAMA_FTYPE_GUESSED);

        {
            uint32_t ftype_val = 0;
            if (get_key(LLM_KV_GENERAL_FILE_TYPE, ftype_val, false)) {
                ftype = (llama_ftype) ftype_val;
            }
        }

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values. Note: KV overrides do not apply in this output.\n", __func__);

        for (int i = 0; i < n_kv; i++) {
            const char * name           = gguf_get_key(metadata, i);
            const enum gguf_type type   = gguf_get_kv_type(metadata, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(metadata, i)), gguf_get_arr_n(metadata, i))
                : gguf_type_name(type);

            std::string value          = gguf_kv_to_str(metadata, i);
            const size_t MAX_VALUE_LEN = 40;
            if (value.size() > MAX_VALUE_LEN) {
                value = format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str());
            }
            replace_all(value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), value.c_str());
        }

        // print type counts
        for (auto & kv : n_type) {
            if (kv.second == 0) {
                continue;
            }

            LLAMA_LOG_INFO("%s: - type %4s: %4d tensors\n", __func__, ggml_type_name(kv.first), kv.second);
        }
    }

    if (this->use_mmap && !llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not supported on this platform\n", __func__);
        this->use_mmap = false;
    }

    this->check_tensors = check_tensors;
    this->no_alloc = no_alloc;
    this->load_mtp = load_mtp;


    if (moe_ram_mib > 0) {
        const size_t eff = moe_effective_ram_mib(moe_ram_mib);
        if (eff < moe_ram_mib) {
            LLAMA_LOG_WARN("%s: --moe-ram-mib %zu MiB exceeds the free-RAM budget "
                           "(MemAvailable %zu MiB), clamped to %zu MiB\n",
                           __func__, moe_ram_mib, moe_meminfo_mib("MemAvailable"), eff);
            moe_ram_mib = eff;
        }
    }

    // MoE tiered placement: compute plan and initialize RAM arena
    LLAMA_LOG_INFO("%s: moe diag: ram_mib=%zu metadata=%p fname='%s'\n",
                   __func__, moe_ram_mib, (const void *) metadata, fname.c_str());
    if (moe_ram_mib > 0 && metadata != nullptr && !fname.empty()) {
        // Extract MoE dimensions from metadata
        int n_layer = 0;
        int n_expert = 0;
        int n_expert_used = 0;

        auto get_u64 = [&](const char * key) -> uint64_t {
            const int kid = gguf_find_key(metadata, key);
            if (kid < 0) return 0;
            enum gguf_type type = gguf_get_kv_type(metadata, kid);
            if (type == GGUF_TYPE_UINT64) {
                return gguf_get_val_u64(metadata, kid);
            } else if (type == GGUF_TYPE_UINT32) {
                return gguf_get_val_u32(metadata, kid);
            } else if (type == GGUF_TYPE_INT32) {
                return gguf_get_val_i32(metadata, kid);
            } else if (type == GGUF_TYPE_INT64) {
                return gguf_get_val_i64(metadata, kid);
            }
            return 0;
        };

        // Keys are arch-prefixed ("nemotron_h_moe.expert_count", ...), so resolve
        // them through llm_kv and keep the historical qwen4exp/llama spellings as
        // fallbacks. Hard-coding the prefixes made n_expert read as 0 for every
        // other MoE arch, which silently skipped the whole arena.
        auto get_u64_kv = [&](enum llm_kv kid, const char * alt1, const char * alt2) -> uint64_t {
            uint64_t v = get_u64(llm_kv(kid).c_str());
            if (v == 0 && alt1 != nullptr) v = get_u64(alt1);
            if (v == 0 && alt2 != nullptr) v = get_u64(alt2);
            return v;
        };

        n_layer = (int) get_u64_kv(LLM_KV_BLOCK_COUNT, "qwen4exp.block_count", "llama.block_count");

        n_expert = (int) get_u64_kv(LLM_KV_EXPERT_COUNT, "qwen4exp.expert_count", "llama.expert_count");

        n_expert_used = (int) get_u64_kv(LLM_KV_EXPERT_USED_COUNT, "qwen4exp.expert_used_count", "llama.expert_used_count");

        // Per-layer expert geometry. Both keys are legitimately arrays on some
        // arches (nemotron_h_moe ships [0,2048,0,1536,...] widths and
        // [0,9,0,9,...] top-k), and a scalar on the uniform ones. Absent keys
        // read as zeros, which is what llama_hparams holds too, so the geometry
        // fingerprint computed here matches the inference-side one.
        std::vector<uint32_t> ff_exp_layers;
        std::vector<uint32_t> used_layers;
        const bool have_ff   = moe_read_layer_array(metadata, llm_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH), n_layer, ff_exp_layers);
        const bool have_used = moe_read_layer_array(metadata, llm_kv(LLM_KV_EXPERT_USED_COUNT),          n_layer, used_layers);
        if (n_expert_used == 0 && have_used) {
            for (uint32_t v : used_layers) {
                n_expert_used = std::max(n_expert_used, (int) v);
            }
        }

        if (n_layer > 0 && n_expert > 0 && n_expert_used > 0) {
            // 'auto' must be resolved here too: the cache resolves it for pinning,
            // but the placement solver needs the same concrete file or it silently
            // falls back to a uniform profile.
            std::string moe_hot_resolved;
            const char * moe_profile_path = moe_hot;
            {
                const std::string p = moe_hot != nullptr ? moe_hot : "";
                if (p == "auto") {
                    auto get_str = [&](const char * key) -> std::string {
                        const int kid = gguf_find_key(metadata, key);
                        if (kid < 0 || gguf_get_kv_type(metadata, kid) != GGUF_TYPE_STRING) {
                            return std::string();
                        }
                        return std::string(gguf_get_val_str(metadata, kid));
                    };
                    std::string name = get_str("general.name");
                    if (name.empty()) {
                        const size_t slash = fname.find_last_of("/\\");
                        const size_t beg   = slash == std::string::npos ? 0 : slash + 1;
                        const size_t dot   = fname.find_last_of('.');
                        name = fname.substr(beg, (dot == std::string::npos || dot < beg) ? std::string::npos : dot - beg);
                    }
                    for (char & c : name) {
                        if (!isalnum((unsigned char) c) && c != '-' && c != '_' && c != '.') {
                            c = '-';
                        }
                    }
                    if (name.empty() || name == "n/a") {
                        name = "model";
                    }
                    const char * cache = getenv("LLAMA_CACHE");
                    const char * home  = getenv("HOME");
                    const std::string dir = cache != nullptr ? cache : (home != nullptr ? std::string(home) + "/.cache/llama.cpp" : ".");
                    moe_hot_resolved = dir + "/moe-profiles/" + name + ".json";
                    moe_profile_path = moe_hot_resolved.c_str();
                    LLAMA_LOG_INFO("%s: moe profile 'auto' -> '%s'\n", __func__, moe_profile_path);
                }
            }

            // Compute placement plan
            if (moe_profile_path && *moe_profile_path) {
                moe_plan = std::make_unique<moe_placement_plan>(moe_solve_placement_expert_granular(
                    metadata, tensor_split, n_devices, moe_ram_mib, moe_placement,
                    moe_pin_decode, n_layer, n_expert, n_expert_used, moe_profile_path));
            } else {
                moe_plan = std::make_unique<moe_placement_plan>(moe_solve_placement(
                    metadata, tensor_split, n_devices, moe_ram_mib, moe_placement,
                    moe_pin_decode, n_layer, n_expert, n_expert_used, this));
            }

            // The expert cache IS the VRAM tier. Pre-placing whole layers in
            // dedicated device buffers would spend the expert budget twice:
            // once on 8 resident layers and again on the leftover cache. When
            // the cache is enabled, give it the whole expert budget and tier
            // every expert layer RAM or DISK.
            const size_t n_dev = moe_plan->device_budget.size();
            const bool have_dev_breakdown =
                n_dev > 0 &&
                moe_plan->device_total.size()     == n_dev &&
                moe_plan->device_nonexpert.size() == n_dev &&
                moe_plan->device_committed.size() == n_dev;
            if (moe_ram_mib > 0 && moe_plan->fits) {
                size_t full = 0;
                if (have_dev_breakdown) {
                    for (size_t i = 0; i < n_dev; ++i) {
                        moe_plan->device_budget[i] =
                            moe_plan->device_total[i] > (moe_plan->device_nonexpert[i] + moe_plan->device_committed[i])
                            ? moe_plan->device_total[i] - moe_plan->device_nonexpert[i] - moe_plan->device_committed[i] : 0;
                        full += moe_plan->device_budget[i];
                    }
                } else if (!moe_plan->vram_expert_budget.empty()) {
                    // Expert-granular path leaves the per-device breakdown empty;
                    // its budget vector is the authoritative source.
                    for (size_t b : moe_plan->vram_expert_budget) full += b;
                    moe_plan->device_budget = moe_plan->vram_expert_budget;
                }
                // The layer solver only fills layer_tier in its precise path, which
                // requires a loader handle. The expert-granular solver calls it
                // without one, leaving layer_tier empty -> indexing it segfaults.
                if (moe_plan->layer_tier.size() != (size_t) n_layer) {
                    moe_plan->layer_tier.assign(n_layer, 2);
                }
                std::fill(moe_plan->layer_tier.begin(), moe_plan->layer_tier.end(), (uint8_t) 2);
                size_t ram_used = 0;
                for (int l = 0; l < n_layer; ++l) {
                    const size_t need = l < (int) moe_plan->layer_expert_bytes.size() ? moe_plan->layer_expert_bytes[l] : 0;
                    if (ram_used + need <= moe_plan->ram_expert_budget) {
                        moe_plan->layer_tier[l] = 1;
                        ram_used += need;
                    }
                }
                moe_plan->n_layers_vram = 0;
                moe_plan->n_layers_ram  = 0;
                moe_plan->n_layers_disk = 0;
                for (uint8_t t : moe_plan->layer_tier) {
                    if      (t == 0) moe_plan->n_layers_vram++;
                    else if (t == 1) moe_plan->n_layers_ram++;
                    else             moe_plan->n_layers_disk++;
                }
                moe_plan->vram_expert_budget = moe_plan->device_budget;
                LLAMA_LOG_INFO("MoE cache mode: %.2f GiB VRAM expert budget to cache, layers VRAM=0 RAM=%d DISK=%d\n",
                               full / 1073741824.0, moe_plan->n_layers_ram, moe_plan->n_layers_disk);
            }

            if (moe_plan->fits) {
                // Print placement report
                for (const auto & line : moe_plan->report_lines) {
                    LLAMA_LOG_INFO("%s\n", line.c_str());
                }

                // Apply the plan: host-tier layers get CPU buffer overrides, VRAM
                // layers keep normal placement. Without this the plan was only
                // printed and every expert tensor still went to CUDA.
                // An override buffer can be non-null yet empty: the fit probe
                // hands in a scratch buffer terminated by {nullptr,nullptr}.
                const bool have_overrides = tensor_buft_overrides != nullptr &&
                                            tensor_buft_overrides[0].pattern != nullptr;
                fprintf(stderr, "MOEDIAG apply: existing_overrides=%p have=%d fits=%d nvram=%d\n",
                        (const void*)tensor_buft_overrides, (int)have_overrides, (int)moe_plan->fits, moe_plan->n_layers_vram);
                if (!have_overrides) {
                    moe_overrides_owned = moe_plan_to_overrides(this, *moe_plan, n_layer);
                    moe_overrides_owned.push_back({nullptr, nullptr});
                    tensor_buft_overrides = moe_overrides_owned.data();
                    LLAMA_LOG_INFO("%s: applying %zu MoE tensor overrides\n",
                                   __func__, moe_overrides_owned.size() - 1);
                }

                // Initialize the bounded RAM arena. Ownership moves to the
                // process-wide pointer so it outlives this loader and can be
                // read by llama_moe_cache during inference.
                fprintf(stderr, "TRACE ar1: arena init start cap=%zu expert_tier=%zu\n", moe_ram_mib, moe_plan->expert_tier.size());
                auto arena_new = std::make_unique<moe_ram_arena>();
                std::vector<int> arena_fds;
                arena_fds.reserve(files.size());
                for (const auto & f : files) {
                    arena_fds.push_back(f->file_id());
                }
                const bool arena_ok = arena_fds.size() > 1
                    ? arena_new->init_sharded(moe_ram_mib, *moe_plan, n_layer, n_expert, arena_fds)
                    : arena_new->init(moe_ram_mib, *moe_plan, n_layer, n_expert, fname.c_str());
                if (!arena_ok) {
                    LLAMA_LOG_WARN("MoE RAM arena: initialization failed, continuing without arena\n");
                } else {
                    // Expert geometry is part of the arena identity: every layer
                    // keeps its own expert width, and the fingerprint makes sure
                    // a second model with the same block/expert counts but
                    // different widths can never resolve to this arena.
                    const uint64_t geom_hash = moe_arena_geom_hash(n_layer, n_expert,
                            have_ff   ? ff_exp_layers.data() : nullptr,
                            have_used ? used_layers.data()   : nullptr);
                    bool hetero_geom = false;
                    for (int l = 1; l < n_layer && have_ff; ++l) {
                        hetero_geom |= ff_exp_layers[l] != ff_exp_layers[0];
                    }
                    arena_new->n_layer_total = n_layer;
                    arena_new->geom_hash     = geom_hash;
                    arena_new->layer_geom.assign((size_t) n_layer, moe_layer_geom{});
                    moe_arena = arena_new.get();
                    g_moe_ram_arena = moe_arena; // most recently initialised (compat)
                    g_moe_arenas[moe_arena_key{ n_layer, n_expert, geom_hash }] = std::move(arena_new);
                    LLAMA_LOG_INFO("MoE RAM arena: %s expert geometry (%d layers, %d experts, geom %016llx)\n",
                            hetero_geom ? "per-layer/heterogeneous" : "uniform",
                            n_layer, n_expert, (unsigned long long) geom_hash);
                    size_t warm_mib = 8192;
                    if (const char * e = getenv("LLAMA_MOE_WARM_MIB")) {
                        warm_mib = (size_t) std::max(0, atoi(e));
                    }
                    moe_arena->warm_arm(moe_profile_path, n_expert, warm_mib);
                    fprintf(stderr, "TRACE ar2: arena init ok\n");
                }
            } else {
                LLAMA_LOG_ERROR("MoE placement: plan does not fit: %s\n", moe_plan->error.c_str());
            }
        }
    }

}

std::string llama_model_loader::get_arch_name() const {
    return arch_name;
}

enum llm_arch llama_model_loader::get_arch() const {
    return llm_kv.arch;
}

const llama_model_loader::llama_tensor_weight * llama_model_loader::get_weight(const char * name) const {
    auto pos = weights_map.find(name);
    if (pos != weights_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

const llama_model_loader::llama_tensor_weight & llama_model_loader::require_weight(const char * name) const {
    const llama_tensor_weight * weight = get_weight(name);
    if (!weight) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name));
    }
    return *weight;
}

struct ggml_tensor * llama_model_loader::get_tensor_meta(const char * name) const {
    const auto * weight = get_weight(name);
    if (!weight) {
        return nullptr;
    }
    return weight->tensor;
}

struct ggml_tensor * llama_model_loader::require_tensor_meta(const std::string & name) const {
    struct ggml_tensor * tensor = get_tensor_meta(name.c_str());
    if (!tensor) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }
    return tensor;
}

const struct ggml_tensor * llama_model_loader::check_tensor_dims(
        const std::string & name,
        const std::vector<int64_t> & ne,
        bool required,
        bool allow_reshape) const {
    const struct ggml_tensor * cur = get_tensor_meta(name.c_str());

    if (cur == NULL) {
        if (!required) {
            return NULL;
        }
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }

    bool is_ok = true;

    if (allow_reshape) {
        // check total number of elements only
        const int64_t ncur = ggml_nelements(cur);
        int64_t nexp = 1;
        for (size_t i = 0; i < ne.size(); ++i) {
            nexp *= ne[i];
        }
        if (ncur != nexp) {
            is_ok = false;
        }
    } else {
        for (size_t i = 0; i < GGML_MAX_DIMS; ++i) {
            if ((i < ne.size() && ne[i] != cur->ne[i]) || (i >= ne.size() && cur->ne[i] != 1)) {
                is_ok = false;
                break;
            }
        }
    }

    if (!is_ok) {
        throw std::runtime_error(
                format("%s: tensor '%s' has wrong shape; expected %s, got %s",
                    __func__, name.c_str(),
                    llama_format_tensor_shape(ne).c_str(),
                    llama_format_tensor_shape(cur).c_str()));
    }

    return cur;
}

// checks if the weight tensor can be used with the specified buffer type and device
static bool weight_buft_supported(const llama_hparams & hparams, ggml_tensor * w, ggml_op op, ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev) {
    GGML_ASSERT(w != nullptr);

    if (op == GGML_OP_NONE) {
        return true;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    if (!ctx_ptr) {
        throw std::runtime_error(format("failed to create ggml context"));
    }
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * op_tensor = nullptr;

    switch (op) {
        case GGML_OP_GET_ROWS:
            {
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_get_rows(ctx, w, b);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], 512, w->ne[2], w->ne[3]);
                op_tensor = ggml_mul_mat(ctx, w, b);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                // Used for either MoE expert routing or embedded adapter routing
                const int n_ids_used = hparams.router_layer >= 0 ? 1 : hparams.n_expert_used_max();
                GGML_ASSERT(n_ids_used > 0);
                ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_ids_used, 512);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids_used, 512);
                op_tensor = ggml_mul_mat_id(ctx, w, b, ids);
            } break;
        case GGML_OP_ADD:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_add(ctx, a, w);
            } break;
        case GGML_OP_ADD_ID:
            {
                const int n_expert_used = hparams.n_expert_used_max();
                GGML_ASSERT(n_expert_used > 0);
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_expert_used, 512);
                ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert_used, 512);
                op_tensor = ggml_add_id(ctx, a, w, c);
            } break;
        case GGML_OP_MUL:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_mul(ctx, a, w);
            } break;
        case GGML_OP_DIV:
            {
                ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, w->ne[0]);
                op_tensor = ggml_div(ctx, a, w);
            } break;
        case GGML_OP_ROPE:
            {
                const int n_embd_head = hparams.n_embd_head_v();
                const int n_head = hparams.n_head();
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd_head, n_head, 512);
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_rope_ext(
                    ctx, a, b, w,
                    0, 0, 0, 0, 0,
                    0, 0, 0, 0
                );

            } break;
        case GGML_OP_SSM_CONV:
            {
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * conv_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0] - 1 + n_seq_tokens, w->ne[1], n_seqs);
                op_tensor = ggml_ssm_conv(ctx, conv_x, w);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                // w is ssm_a, which is used to distinguish Mamba-1 and Mamba-2
                const int64_t d_state      = w->ne[0] == 1 ? hparams.ssm_d_state : w->ne[0];
                const int64_t n_head       = w->ne[1];
                const int64_t head_dim     = hparams.ssm_d_inner / n_head;
                const int64_t n_group      = hparams.ssm_n_group ? hparams.ssm_n_group : 1;
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, head_dim, n_head, n_seqs);
                ggml_tensor * x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * dt  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * B   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * C   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
                op_tensor = ggml_ssm_scan(ctx, s, x, dt, w, B, C, ids, /*K=*/1);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                // FIXME
                const int64_t S = 123;
                const int64_t H = 123;
                const int64_t n_tokens = 123;
                const int64_t n_seqs = 123;
                ggml_tensor  * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * tf = w;
                ggml_tensor  * td = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, n_seqs, S, H);
                op_tensor = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, state);
            } break;
        case GGML_OP_IM2COL:
            {
                const int n_embd_inp = hparams.n_embd_inp();
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd_inp, w->ne[1], 1, 1);
                op_tensor = ggml_im2col(ctx, w, b, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
            } break;
        case GGML_OP_CPY:
            {
                op_tensor = ggml_cast(ctx, w, GGML_TYPE_F32);
            } break;
        case GGML_OP_SCALE:
            {
                op_tensor = ggml_scale(ctx, w, 1.0f);
            } break;
        default:
            GGML_ABORT("%s: missing test for op %s for tensor %s", __func__, ggml_op_name(op), w->name);
    }

    // create a temporary dummy buffer for the weight so that supports_op can check the buffer type
    GGML_ASSERT(w->buffer == nullptr);
    w->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);
    ggml_backend_buffer_free(w->buffer);
    w->buffer = nullptr;

    return op_supported;
}

// find the first buffer type in the list that can use the tensor
static ggml_backend_buffer_type_t select_weight_buft(const llama_hparams & hparams, ggml_tensor * tensor, ggml_op op, const buft_list_t * buft_list) {
    GGML_ASSERT(!buft_list->empty());
    for (const auto & cur : *buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (weight_buft_supported(hparams, tensor, op, cur_buft, cur_dev)) {
            return cur_buft;
        }
    }

    return nullptr;
}

ggml_backend_buffer_type_t llama_model_loader::lazy_read::buft() {
    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        throw std::runtime_error("no CPU backend found");
    }
    return ggml_backend_dev_buffer_type(cpu_dev);
}

bool llama_model_loader::lazy_read::add(const std::string & name, const ggml_tensor * t, const llama_tensor_weight * w, bool force) {
    if (!force) {
        if (mode == LLAMA_LAZY_MODE_OFF) {
            return false;
        }

        // do not lazy-read small tensors, it has significant overhead and is not worth it
        constexpr size_t auto_min_size = 4ull * 1024 * 1024 * 1024;
        if (mode != LLAMA_LAZY_MODE_ON && ggml_nbytes(t) <= auto_min_size) {
            return false;
        }
    }

    if (!llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not available, so tensor %s (size = %zu MiB) is loaded into RAM in full\n",
                __func__, name.c_str(), ggml_nbytes(t)/1024/1024);
        return false;
    }

    if (w) {
        ranges[w->idx].emplace_back(w->offs, w->offs + ggml_nbytes(t));
        tensors.insert(name);

        LLAMA_LOG_INFO("%s: tensor %s (size = %zu MiB) lazy read enabled%s\n",
                __func__, name.c_str(), ggml_nbytes(t)/1024/1024, force ? " (MoE tiered placement)" : "");
    }

    return true;
}

struct ggml_tensor * llama_model_loader::create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    // set below, before buft_for_tensor() runs
    bool is_lazy = false;

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        const ctx_key key { buft, is_lazy };

        auto it = ctx_map.find(key);
        if (it == ctx_map.end()) {
            // one ggml context per buffer type
            int max_n_tensors = n_tensors;
            max_n_tensors += 1;                   // duplicated output tensor
            max_n_tensors += hparams.n_layer()*2; // duplicated rope freq tensors
            if (files.empty()) {
                max_n_tensors += hparams.n_layer()*256; // this should be well above what any model actually uses
            }
            const size_t ctx_size = ggml_tensor_overhead()*max_n_tensors;

            ggml_init_params params = {
                /*.mem_size   =*/ ctx_size,
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error(format("failed to create ggml context"));
            }

            ctx_map.emplace(key, ctx);

            return ctx;
        }
        return it->second.get();
    };

    auto buft_for_tensor = [&](ggml_tensor * t_meta) -> ggml_backend_buffer_type_t {
        if (!t_meta) {
            if (flags & TENSOR_NOT_REQUIRED) {
                return nullptr;
            }
            throw std::runtime_error(format("missing tensor '%s'", tn.str().c_str()));
        }

        // some models use the token embedding tensor as the output, but since these are used in different layers and with different ops
        // the tensor is duplicated
        // to handle this, we check if the tensor is duplicated, and if so, we assume that it is being loaded as the output tensor
        llm_tensor tn_tensor = tn.tensor;
        if (tn.tensor == LLM_TENSOR_TOKEN_EMBD && (flags & TENSOR_DUPLICATED)) {
            tn_tensor = LLM_TENSOR_OUTPUT;
        }

        llm_tensor_info info;
        try {
            info = llm_tensor_info_for(tn_tensor);
        } catch (const std::out_of_range & e) {
            throw std::runtime_error(format("missing tensor info mapping for %s", tn.str().c_str()));
        }

        // skip unused tensors
        if (info.op == GGML_OP_NONE || (flags & TENSOR_SKIP)) {
            const size_t nbytes = ggml_nbytes(t_meta);
            LLAMA_LOG_WARN("model has unused tensor %s (size = %zu bytes) -- ignoring\n", tn.str().c_str(), nbytes);

            size_data -= nbytes;
            n_created++;

            return nullptr;
        }

        // tensors with "bias" suffix are always used with GGML_OP_ADD or GGML_OP_ADD_ID;
        // embedded-adapter ".lora_a"/".lora_b" tensors are always used with GGML_OP_MUL_MAT_ID
        ggml_op op;
        if (tn.suffix != nullptr && strcmp(tn.suffix, "bias") == 0) {
            op = info.op == GGML_OP_MUL_MAT_ID ? GGML_OP_ADD_ID : GGML_OP_ADD;
        } else if (hparams.router_layer >= 0 && tn.suffix != nullptr &&
                (strcmp(tn.suffix, "lora_a") == 0 || strcmp(tn.suffix, "lora_b") == 0)) {
            op = GGML_OP_MUL_MAT_ID;
        } else {
            op = info.op;
        }

        // sanity checks
        if (info.layer == LLM_TENSOR_LAYER_INPUT || info.layer == LLM_TENSOR_LAYER_OUTPUT) {
            if (tn.bid != -1) {
                GGML_ABORT("input/output layer tensor %s used with a layer number", tn.str().c_str());
            }
        } else {
            if (tn.bid == -1) {
                GGML_ABORT("repeating layer tensor %s used without a layer number", tn.str().c_str());
            }
        }

        if (is_lazy) {
            return lazy_read::buft();
        }

        // select the buffer type for this tensor
        const buft_list_t * buft_list;
        switch (info.layer) {
            case LLM_TENSOR_LAYER_INPUT:
                buft_list = buft_list_input;
                break;
            case LLM_TENSOR_LAYER_OUTPUT:
                buft_list = buft_list_output;
                break;
            case LLM_TENSOR_LAYER_REPEATING:
                GGML_ASSERT(buft_list_layer != nullptr);
                buft_list = buft_list_layer;
                break;
            default:
                GGML_ABORT("invalid layer %d for tensor %s", info.layer, tn.str().c_str());
        }

        ggml_backend_buffer_type_t buft = nullptr;

        // check overrides
        if (tensor_buft_overrides) {
            std::string tensor_name = tn.str();
            for (const auto * overrides = tensor_buft_overrides; overrides->pattern != nullptr; ++overrides) {
                std::regex pattern(overrides->pattern);
                if (std::regex_search(tensor_name, pattern)) {
                    if (overrides->buft == ggml_backend_cpu_buffer_type()) {
                        // when overriding to a CPU buffer, consider the extra buffer types
                        buft = select_weight_buft(hparams, t_meta, op, buft_list_cpu);
                        if (use_mmap) {
                            static std::once_flag once;
                            std::call_once(once, [] {
                                LLAMA_LOG_WARN("llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance\n");
                            });
                        }
                    } else {
                        buft = overrides->buft;
                    }

                    LLAMA_LOG_DEBUG("tensor %s (%zu MiB %s) buffer type overridden to %s\n",
                            tensor_name.c_str(),
                            ggml_nbytes(t_meta) / 1024 / 1024, ggml_type_name(t_meta->type),
                            ggml_backend_buft_name(buft));
                    break;
                }
            }
        }

        if (!buft) {
            buft = select_weight_buft(hparams, t_meta, op, buft_list);
            if (!buft) {
                throw std::runtime_error(format("failed to find a compatible buffer type for tensor %s", tn.str().c_str()));
            }
        }

        // avoid using a host buffer when using mmap
        auto * buft_dev = ggml_backend_buft_get_device(buft);
        if (use_mmap && buft_dev && buft == ggml_backend_dev_host_buffer_type(buft_dev)) {
            auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!cpu_dev) {
                throw std::runtime_error("no CPU backend found");
            }
            buft = ggml_backend_dev_buffer_type(cpu_dev);
        }

        if (buft != buft_list->front().second) {
            if (n_tensors_moved == 0) {
                first_tensor_moved_name = t_meta->name;
                first_tensor_moved_type_name = ggml_type_name(t_meta->type);
                first_moved_from_buft = buft_list->front().second;
                first_moved_to_buft   = buft;
            }
            n_tensors_moved++;
        }

        return buft;
    };

    if (files.empty()) {
        if (flags & TENSOR_SKIP_IF_VIRTUAL) {
            return nullptr;
        }
        ggml_type type = GGML_TYPE_F32;
        const int64_t tid = gguf_find_tensor(metadata, tn.str().c_str());
        if (tid != -1) {
            type = gguf_get_tensor_type(metadata, tid);
        }

        // for tensors that are not required some of the dimensions can be invalid:
        if (flags & TENSOR_NOT_REQUIRED) {
            for (size_t dim = 0; dim < ne.size(); dim++) {
                if (ne.begin()[dim] <= 0) {
                    return nullptr;
                }
            }
        }

        ggml_tensor t_meta;
        memset(&t_meta, 0, sizeof(ggml_tensor));
        t_meta.type = type;
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            GGML_ASSERT(t_meta.ne[dim] >= 1);
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.nb[dim-1]*t_meta.ne[dim-1];
            }
            GGML_ASSERT(t_meta.nb[dim] >= 1);
        }
        ggml_set_name(&t_meta, tn.str().c_str());

        ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
        GGML_ASSERT(buft != nullptr);
        ggml_context * ctx = ctx_for_buft(buft);
        ggml_tensor * ret = ggml_dup_tensor(ctx, &t_meta);
        ggml_set_name(ret, tn.str().c_str());
        return ret;
    }

    LLAMA_LOG_DEBUG("%s: loading tensor %s\n", __func__, tn.str().c_str());
    const struct ggml_tensor * cur = check_tensor_dims(tn.str(), ne, !(flags & TENSOR_NOT_REQUIRED), flags & TENSOR_ALLOW_RESHAPE);
    if (cur == NULL) {
        return NULL;
    }

    // MoE tiered placement: expert tensors of RAM/DISK-tier layers must never
    // be eagerly loaded into host RAM (the RAM arena or the mmap page cache
    // serves them on demand). Force the lazy path regardless of the global
    // lazy mode. VRAM-tier layers keep normal eager placement (weights must
    // be uploaded to the device).
    bool moe_lazy = false;
    if (moe_plan && tn.bid >= 0 && tn.suffix && strcmp(tn.suffix, "weight") == 0) {
        bool is_expert_tensor = false;
        switch (tn.tensor) {
            case LLM_TENSOR_FFN_GATE_EXPS:
            case LLM_TENSOR_FFN_UP_EXPS:
            case LLM_TENSOR_FFN_DOWN_EXPS:
            case LLM_TENSOR_FFN_GATE_UP_EXPS:
                is_expert_tensor = true;
                break;
            default:
                break;
        }
        if (is_expert_tensor) {
            if (!moe_plan->expert_tier.empty() && moe_plan->n_expert > 0) {
                const size_t base = (size_t) tn.bid * moe_plan->n_expert;
                for (int e = 0; e < moe_plan->n_expert; ++e) {
                    const size_t idx = base + e;
                    if (idx < moe_plan->expert_tier.size() && moe_plan->expert_tier[idx] != MOE_TIER_VRAM) {
                        moe_lazy = true;
                        break;
                    }
                }
            } else if (tn.bid < (int) moe_plan->layer_tier.size() && moe_plan->layer_tier[tn.bid] != MOE_TIER_VRAM) {
                moe_lazy = true;
            }
        }
    }

    if ((flags & TENSOR_READ_LAZY) || moe_lazy) {
        // the decision must not depend on the load mode, or the memory-fit pass (no_alloc, no mmap)
        is_lazy = lazy.add(tn.str(), cur, no_alloc ? nullptr : &require_weight(tn.str().c_str()), moe_lazy);
    }

    ggml_tensor t_meta = *cur;
    if (flags & TENSOR_ALLOW_RESHAPE) {
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(t_meta.type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(t_meta.type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.ne[dim-1]*t_meta.nb[dim-1];
            }
        }
    }

    GGML_ASSERT(ggml_nbytes(&t_meta) == ggml_nbytes(cur));

    ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
    if (buft == nullptr) {
        return nullptr;
    }

    ggml_context * ctx = ctx_for_buft(buft);

    // if duplicated, check if the original tensor was allocated in the same buffer type context and avoid creating a new one
    if (flags & TENSOR_DUPLICATED) {
        ggml_tensor * t = ggml_get_tensor(ctx, tn.str().c_str());
        if (t) {
            return t;
        }
    }

    const bool duplicated = flags & TENSOR_DUPLICATED;

    struct ggml_tensor * tensor = ggml_dup_tensor(ctx, &t_meta);
    ggml_set_name(tensor, ggml_get_name(&t_meta));

    if (duplicated) {
        size_data += ggml_nbytes(&t_meta);
    } else {
        n_created++;
    }

    return tensor;
}

void llama_model_loader::done_getting_tensors(bool partial) const {
    if (n_created > n_tensors) {
        throw std::runtime_error(format("%s: too many tensors created; expected %d, got %d", __func__, n_tensors, n_created));
    }
    if (n_created < n_tensors) {
        if (!partial) {
            throw std::runtime_error(format("%s: wrong number of tensors; expected %d, got %d", __func__, n_tensors, n_created));
        }
        LLAMA_LOG_INFO("%s: partial load — used %d of %d tensors in the file (rest belong to a sibling model on the same .gguf)\n",
                __func__, n_created, n_tensors);
    }
    if (n_tensors_moved > 0) {
        LLAMA_LOG_DEBUG("%s: tensor '%s' (%s) (and %zu others) cannot be used with preferred buffer type %s, using %s instead\n",
            __func__, first_tensor_moved_name.c_str(), first_tensor_moved_type_name.c_str(), n_tensors_moved - 1,
            ggml_backend_buft_name(first_moved_from_buft), ggml_backend_buft_name(first_moved_to_buft));
    }
}

void llama_model_loader::init_mappings(bool prefetch, llama_mlocks * mlock_mmaps) {
    // note: read_lazy also requires mmap; this condition make sure it's usable even when --load-mode is not set to mmap
    if (use_mmap || lazy.any()) {
        mappings.reserve(files.size());
        mmaps_used.reserve(files.size());
        for (uint32_t idx = 0; idx < files.size(); idx++) {
            const auto & file = files[idx];

            bool is_numa = false;

            auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (dev) {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                auto * is_numa_fn = (decltype(ggml_is_numa) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_is_numa");
                if (is_numa_fn) {
                    is_numa = is_numa_fn();
                }
            }

            const size_t prefetch_size = prefetch && use_mmap ? -1 : 0;

            std::unique_ptr<llama_mmap> mapping = std::make_unique<llama_mmap>(file.get(), prefetch_size, is_numa,
                    lazy.for_file(idx));
            mmaps_used.emplace_back(mapping->size(), 0);
            if (mlock_mmaps) {
                std::unique_ptr<llama_mlock> mlock_mmap(new llama_mlock());
                mlock_mmap->init(mapping->addr());
                mlock_mmaps->emplace_back(std::move(mlock_mmap));
            }
            mappings.emplace_back(std::move(mapping));
        }
    }

    // compute the total size of all tensors for progress reporting
    for (const auto & it : weights_map) {
        size_data += ggml_nbytes(it.second.tensor);
    }
}

using mapping_ranges = std::vector<llama_model_loader::mapping_range>;

// merge a list of [first, last) ranges into a sorted, non-overlapping list
static mapping_ranges merge_ranges(mapping_ranges ranges) {
    std::sort(ranges.begin(), ranges.end(), [](const auto & a, const auto & b) { return a.first < b.first; });

    mapping_ranges res;
    for (const auto & range : ranges) {
        if (!res.empty() && range.first <= res.back().last) {
            res.back().last = std::max(res.back().last, range.last);
        } else {
            res.push_back(range);
        }
    }

    return res;
}

// subtract the sorted, non-overlapping ranges 'sub' from 'a'
static mapping_ranges sub_ranges(const mapping_ranges & a, const mapping_ranges & sub) {
    mapping_ranges res;

    for (const auto & x : a) {
        size_t cur = x.first;
        for (const auto & y : sub) {
            if (y.last <= cur || y.first >= x.last) {
                continue;
            }
            if (y.first > cur) {
                res.push_back({ cur, y.first });
            }
            cur = std::max(cur, y.last);
        }
        if (cur < x.last) {
            res.push_back({ cur, x.last });
        }
    }

    return res;
}

std::vector<llama_model_loader::mapping_range> llama_model_loader::get_mapping_ranges(uint32_t idx, ggml_context * ctx) const {
    GGML_ASSERT(idx < mappings.size());

    // data of this context, and data of the other contexts that share the same file
    // a weight that is mapped in several contexts (e.g. the token embedding) is not foreign data
    std::unordered_set<const llama_tensor_weight *> own;
    mapping_ranges own_ranges;
    mapping_ranges other;

    for (ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
        const auto * weight = get_weight(ggml_get_name(tensor));
        if (!weight || weight->idx != idx) {
            continue;
        }
        own.insert(weight);
        own_ranges.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
    }

    for (const auto & it : ctx_map) {
        if (!it.second || it.second.get() == ctx) {
            continue;
        }

        for (ggml_tensor * tensor = ggml_get_first_tensor(it.second.get()); tensor; tensor = ggml_get_next_tensor(it.second.get(), tensor)) {
            const auto * weight = get_weight(ggml_get_name(tensor));
            if (!weight || weight->idx != idx || own.count(weight)) {
                continue;
            }
            other.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
        }
    }

    return sub_ranges(merge_ranges(std::move(own_ranges)), merge_ranges(std::move(other)));
}

void llama_model_loader::unmap_weight(const llama_tensor_weight & w) const {
    if (!use_mmap) { return; }
    mappings.at(w.idx)->unmap_fragment(w.offs, w.offs + ggml_nbytes(w.tensor));
}

const void * llama_model_loader::load_data_range(const llama_tensor_weight & w, size_t offs, size_t size, void * buf) const {
    GGML_ASSERT(offs + size <= ggml_nbytes(w.tensor));

    const void * data = buf;

    if (use_mmap) {
        data = (const uint8_t *) mappings.at(w.idx)->addr() + w.offs + offs;
    } else {
        GGML_ASSERT(buf != nullptr);
        GGML_ASSERT(w.idx < files.size());
        const auto & file = files.at(w.idx);
        file->seek(w.offs + offs, SEEK_SET);
        file->read_raw(buf, size);
    }

    if (check_tensors && !ggml_validate_row_data(w.tensor->type, data, size)) {
        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(w.tensor)));
    }

    return data;
}

bool llama_model_loader::load_all_data(
        struct ggml_context * ctx,
        std::vector<ggml_backend_buffer_t> & bufs,
        llama_mlocks * lmlocks,
        llama_progress_callback progress_callback,
        void * progress_callback_user_data) {
    if (files.empty()) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            set_tensor_data(t, set_tensor_data_ud);
        }
        return true;
    }
    GGML_ASSERT(size_data != 0 && "call init_mappings() first");

    std::vector<std::future<std::pair<ggml_tensor *, bool>>> validation_result;

    // 4 staging buffers for async uploads, each sized 1MB seems to be a good default for single NVMe drives.
    // NVMe raid configurations might require more / larger buffers.
    constexpr size_t n_buffers = 4;

    size_t alignment = 1;
    for (const auto & file : files) {
        alignment = std::max(file->read_alignment(), alignment);
    }

    // Buffer size: balance between memory usage and I/O efficiency
    const size_t buffer_size = alignment != 1 ? LLAMA_DIRECT_IO_BUFFER_SIZE + 2 * alignment : 1 * 1024 * 1024;

    std::vector<ggml_backend_buffer_t> host_buffers;
    std::vector<ggml_backend_event_t> events;
    std::vector<void *> host_ptrs;
    size_t buffer_idx = 0; // buffer to use for async loads
    ggml_backend_t upload_backend = [&](const char * func) -> ggml_backend_t {
        if (use_mmap || check_tensors) {
            return nullptr;
        }
        // When not using mmaped io use async uploads from pinned memory to GPU memory.
        // First determine if the backend supports the necessary features for async uploads.
        auto * buf = bufs.empty() ? nullptr : bufs[0];
        if (!buf) {
            LLAMA_LOG_DEBUG("%s: no buffer found for async uploads\n", func);
            return nullptr;
        }

        auto * buft = ggml_backend_buffer_get_type(buf);
        auto * dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            LLAMA_LOG_DEBUG("%s: no device found for buffer type %s for async uploads\n", func,
                ggml_backend_buft_name(buft));
            return nullptr;
        }

        if (buft != ggml_backend_dev_buffer_type(dev)) {
            LLAMA_LOG_DEBUG("%s: buffer type %s is not the default buffer type for device %s for async uploads\n", func,
                ggml_backend_buft_name(buft), ggml_backend_dev_name(dev));
            return nullptr;
        }

        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.host_buffer || !props.caps.events) {
            LLAMA_LOG_DEBUG("%s: device %s does not support async, host buffers or events\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        auto * host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (!host_buft) {
            LLAMA_LOG_DEBUG("%s: no host buffer type found for device %s\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        // If the backend is supported, create pinned memory buffers and events for synchronisation.
        for (size_t idx = 0; idx < n_buffers; ++idx) {
            auto * buf = ggml_backend_buft_alloc_buffer(host_buft, buffer_size);

            if (!buf) {
                LLAMA_LOG_DEBUG("%s: failed to allocate host buffer for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            host_buffers.emplace_back(buf);
            host_ptrs.emplace_back(ggml_backend_buffer_get_base(buf));

            auto * event = ggml_backend_event_new(dev);
            if (!event) {
                LLAMA_LOG_DEBUG("%s: failed to create event for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            events.emplace_back(event);
        }

        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            LLAMA_LOG_DEBUG("%s: failed to initialize backend for device %s for async uploads\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        return backend;
    }(__func__);

    if (upload_backend) {
        LLAMA_LOG_DEBUG("%s: using async uploads for device %s, buffer type %s, backend %s\n", __func__,
            ggml_backend_dev_name(ggml_backend_get_device(upload_backend)),
            ggml_backend_buft_name(ggml_backend_buffer_get_type(bufs[0])),
            ggml_backend_name(upload_backend));
    }

    std::vector<ggml_tensor *> tensors;
    for (struct ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != NULL; cur = ggml_get_next_tensor(ctx, cur)) {
        tensors.push_back(cur);
    }

    // without mmap, tensors in non-host buffers are staged through a temporary buffer sized like the tensor
    // load them biggest-first so the largest staging buffer is allocated while the fewest weights are resident
    if (!use_mmap) {
        std::stable_sort(tensors.begin(), tensors.end(), [](const ggml_tensor * a, const ggml_tensor * b) {
            const bool staged_a = a->buffer && !ggml_backend_buffer_is_host(a->buffer);
            const bool staged_b = b->buffer && !ggml_backend_buffer_is_host(b->buffer);
            if (staged_a != staged_b) {
                return staged_a;
            }
            return staged_a && ggml_nbytes(a) > ggml_nbytes(b);
        });
    }

    {
        static std::atomic<int> dbg_skip{0};
        if (getenv("LLAMA_MOE_DEBUG") != nullptr && dbg_skip.fetch_add(1) < 12) {
            fprintf(stderr, "MOECAPSKIP tensors_total=%zu moe_plan=%d moe_arena=%d\n",
                    tensors.size(), moe_plan != nullptr, moe_arena != nullptr);
        }
    }
    for (struct ggml_tensor * cur : tensors) {
        const auto * weight = get_weight(ggml_get_name(cur));
        if (weight == nullptr) {
            // this can happen with split experts models
            static std::atomic<int> dbg_wnull{0};
            if (getenv("LLAMA_MOE_DEBUG") != nullptr && dbg_wnull.fetch_add(1) < 8) {
                fprintf(stderr, "MOECAPSKIP weight_null name=%s\n", ggml_get_name(cur));
            }
            continue;
        }

        if (progress_callback) {
            if (!progress_callback((float) size_done / size_data, progress_callback_user_data)) {
                return false;
            }
        }

        size_t n_size = ggml_nbytes(cur);

        // Capture file offset for RAM-tier expert tensors
        capture_expert_file_offset(ggml_get_name(cur), weight->offs, n_size, cur, weight->idx);

        const bool from_mapping = use_mmap || lazy.has(cur);

        if (from_mapping) {
            const auto & mapping = mappings.at(weight->idx);
            uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;

            // the tensors of a file can be spread across several buffers - find the one containing this tensor's data
            ggml_backend_buffer_t buf_mmap = nullptr;
            for (const auto & buf : bufs) {
                const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(buf);
                if (base && base <= data && data + n_size <= base + ggml_backend_buffer_get_size(buf)) {
                    buf_mmap = buf;
                    break;
                }
            }

            if (check_tensors) {
                validation_result.emplace_back(std::async(std::launch::async, [cur, data, n_size] {
                    return std::make_pair(cur, ggml_validate_row_data(cur->type, data, n_size));
                }));
            }

            GGML_ASSERT(buf_mmap || cur->data); // either we have a buffer to allocate the tensor in, or it is already allocated
            if (sequential_load && cur->data != nullptr && ggml_backend_buffer_is_host(cur->buffer)) {
                // sequential mode: tensor data already points directly to mmap, skip copy
                // the buffer was set up in the creation loop with t->data = mapping->addr() + offset
                auto & mmap_used = mmaps_used[weight->idx];
                mmap_used.first  = std::min(mmap_used.first,  weight->offs);
                mmap_used.second = std::max(mmap_used.second, weight->offs + n_size);
            } else if (buf_mmap && cur->data == nullptr) {
                ggml_backend_tensor_alloc(buf_mmap, cur, data);

                // locking a lazy tensor would fault all of it in, which is what lazy avoids
                if (lmlocks && !lazy.has(cur)) {
                    const auto & lmlock = lmlocks->at(weight->idx);
                    lmlock->grow_to(weight->offs + n_size);
                }

                auto & mmap_used = mmaps_used[weight->idx];
                mmap_used.first  = std::min(mmap_used.first,  weight->offs);
                mmap_used.second = std::max(mmap_used.second, weight->offs + n_size);
            } else {
                ggml_backend_tensor_set(cur, data, 0, n_size);
            }
        } else {
            const auto & file = files.at(weight->idx);

            if (ggml_backend_buffer_is_host(cur->buffer)) {
                if (sequential_load && use_direct_io && cur->data != nullptr) {
                    size_done += n_size;
                    continue;
                }
                file->seek(weight->offs, SEEK_SET);
                file->read_raw(cur->data, n_size);
                if (check_tensors) {
                    validation_result.emplace_back(std::async(std::launch::async, [cur, n_size] {
                        return std::make_pair(cur, ggml_validate_row_data(cur->type, cur->data, n_size));
                    }));
                }
            } else {
                // If upload_backend is valid load the tensor in chunks to pinned memory and upload the buffers asynchronously to the GPU.
                if (upload_backend) {
                    size_t offset = weight->offs;
                    alignment = file->read_alignment();
                    size_t aligned_offset = offset & ~(alignment - 1);
                    size_t offset_from_alignment = offset - aligned_offset;
                    file->seek(aligned_offset, SEEK_SET);

                    // Calculate aligned read boundaries
                    size_t read_start = aligned_offset;
                    size_t read_end = (offset + n_size + alignment - 1) & ~(alignment - 1);

                    size_t bytes_read = 0;
                    size_t data_read = 0;  // Actual tensor data copied (excluding padding)

                    while (bytes_read < read_end - read_start) {
                        size_t read_size = std::min<size_t>(buffer_size, read_end - read_start - bytes_read);

                        // Align the destination pointer within the pinned buffer
                        uintptr_t ptr_dest_aligned = (reinterpret_cast<uintptr_t>(host_ptrs[buffer_idx]) + alignment - 1) & ~(alignment - 1);

                        // Wait for previous upload to complete before reusing buffer
                        ggml_backend_event_synchronize(events[buffer_idx]);

                        // Read aligned chunk from file
                        file->read_raw_unsafe(reinterpret_cast<void *>(ptr_dest_aligned), read_size);

                        // Calculate actual data portion (excluding alignment padding)
                        uintptr_t ptr_data = ptr_dest_aligned;
                        size_t data_to_copy = read_size;

                        // Skip alignment padding at start of first chunk
                        if (bytes_read == 0) {
                            ptr_data += offset_from_alignment;
                            data_to_copy -= offset_from_alignment;
                        }

                        // Trim alignment padding at end of last chunk
                        if (aligned_offset + bytes_read + read_size > offset + n_size) {
                            data_to_copy -= (read_end - (offset + n_size));
                        }

                        // Async upload actual data to GPU
                        ggml_backend_tensor_set_async(upload_backend, cur,
                                                      reinterpret_cast<void *>(ptr_data), data_read, data_to_copy);
                        ggml_backend_event_record(events[buffer_idx], upload_backend);

                        data_read += data_to_copy;
                        bytes_read += read_size;

                        ++buffer_idx;
                        buffer_idx %= n_buffers;
                    }
                } else {
                    // scoped to one tensor so only one staging buffer is alive at a time
                    std::vector<no_init<uint8_t>> read_buf(n_size);
                    file->seek(weight->offs, SEEK_SET);
                    file->read_raw(read_buf.data(), n_size);
                    ggml_backend_tensor_set(cur, read_buf.data(), 0, n_size);
                    if (check_tensors && !ggml_validate_row_data(cur->type, read_buf.data(), n_size)) {
                        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
                    }
                }
            }
        }

        size_done += n_size;
    }

    // free temporary resources used for async uploads
    for (auto * event : events) {
        ggml_backend_event_synchronize(event);
        ggml_backend_event_free(event);
    }
    for (auto * buf : host_buffers) {
        ggml_backend_buffer_free(buf);
    }
    ggml_backend_free(upload_backend);

    // check validation results
    bool validation_failed = false;
    for (auto & future : validation_result) {
        auto result = future.get();
        if (!result.second) {
            LLAMA_LOG_ERROR("%s: tensor '%s' has invalid data\n", __func__, ggml_get_name(result.first));
            validation_failed = true;
        }
    }
    if (validation_failed) {
        throw std::runtime_error("found tensors with invalid data");
    }

    // check if this is the last call and do final cleanup
    if (size_done >= size_data) {
        // unmap offloaded tensors and metadata
        if (use_mmap) {
            bool (*reg_fn)(void *, size_t) = nullptr;
            void (*unreg_fn)(void *) = nullptr;
            const char * register_host_env = getenv("GGML_CUDA_REGISTER_HOST");
            const bool register_host = !sequential_load && register_host_env != nullptr && atoi(register_host_env) != 0;

            if (register_host) {
                // Resolve the generic host-registration hook from the first backend
                // that exposes it. CUDA's implementation uses cudaHostRegister.
                for (size_t i = 0; i < ggml_backend_dev_count() && reg_fn == nullptr; ++i) {
                    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_dev_get(i));
                    reg_fn = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_register_host_buffer");
                    unreg_fn = (void (*)(void *)) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_unregister_host_buffer");
                    if (reg_fn == nullptr || unreg_fn == nullptr) {
                        reg_fn = nullptr;
                        unreg_fn = nullptr;
                    }
                }
            }

            for (uint32_t idx = 0; idx < mappings.size(); idx++) {
                const auto & mmap_used = mmaps_used.at(idx);
                auto & mapping = mappings.at(idx);
                if (sequential_load) {
                    // sequential mode: keep tensor data mapped for on-demand disk paging;
                    // only unmap the metadata header (before first tensor). Never pin
                    // this full span: sequential mode must work when the model exceeds RAM.
                    mapping->unmap_fragment(0, mmap_used.first);
                } else {
                    mapping->unmap_fragment(0, mmap_used.first);
                    if (mmap_used.second != 0) {
                        mapping->unmap_fragment(mmap_used.second, mapping->size());
                    }
                    if (mmap_used.second > mmap_used.first && reg_fn != nullptr && unreg_fn != nullptr) {
                        const size_t n_registered = mapping->register_host(
                            mmap_used.first, mmap_used.second, reg_fn, unreg_fn);
                        if (n_registered > 0) {
                            LLAMA_LOG_INFO("%s: registered %.2f MiB of mmap-backed CPU weights for direct H2D DMA\n",
                                __func__, n_registered / 1024.0 / 1024.0);
                        }
                    }
                }
            }
        }
        if (progress_callback) {
            // Even though the model is done loading, we still honor
            // cancellation since we need to free allocations.
            return progress_callback(1.0f, progress_callback_user_data);
        }
    }

    return true;
}


// ============================================================================
// MoE placement helper functions
// ============================================================================

std::vector<llama_model_tensor_buft_override> moe_plan_to_overrides(
        llama_model_loader * loader,
        const moe_placement_plan & plan,
        int n_layer) {
    std::vector<llama_model_tensor_buft_override> overrides;
    fprintf(stderr, "TRACE ov1: enter n_layer=%d layer_tier=%zu strings_cap=%zu\n",
            n_layer, plan.layer_tier.size(), loader->moe_pattern_strings.size());

    for (int l = 0; l < n_layer; ++l) {
        // Pattern for this layer's expert tensors
        static const char * fmt_layer = R"(blk\.%d\.ffn_.*_exps.*)";
        char pattern[128];
        int ret = snprintf(pattern, sizeof(pattern), fmt_layer, l);
        LLAMA_LOG_INFO("DEBUG snprintf ret=%d, pattern='%s'\n", ret, pattern);

        // Store pattern string for lifetime management
        loader->moe_pattern_strings.emplace_back(pattern);
        const char * pattern_ptr = loader->moe_pattern_strings.back().c_str();

        // Prefer the precise per-layer tier map when the solver had real
        // tensor sizes; fall back to the legacy contiguous counts otherwise.
        const int tier = (!plan.layer_tier.empty() && l < (int) plan.layer_tier.size())
                       ? (int) plan.layer_tier[l]
                       : (l < plan.n_layers_vram ? 0 : (l < plan.n_layers_vram + plan.n_layers_ram ? 1 : 2));

        // VRAM layers keep normal device placement: no override at all.
        if (tier == 0) {
            continue;
        }

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        if (tier == 1) {
            // RAM
            buft = ggml_backend_cpu_buffer_type();
        } else {
            // DISK
            buft = ggml_backend_cpu_buffer_type();
        }

        overrides.push_back({pattern_ptr, buft});
        if (l == 0 || l == n_layer - 1) {
            fprintf(stderr, "TRACE ov2: l=%d tier=%d n_overrides=%zu\n", l, tier, overrides.size());
        }
    }
    fprintf(stderr, "TRACE ov3: done n_overrides=%zu strings=%zu\n", overrides.size(), loader->moe_pattern_strings.size());

    return overrides;
}

// Convert expert-granular plan to tensor buffer type overrides
std::vector<llama_model_tensor_buft_override> moe_plan_to_overrides_expert_granular(
        llama_model_loader * loader,
        const moe_placement_plan & plan,
        int n_layer,
        int n_expert) {
    std::vector<llama_model_tensor_buft_override> overrides;

    for (int l = 0; l < n_layer; ++l) {
        for (int e = 0; e < n_expert; ++e) {
            const size_t idx = (size_t) l * n_expert + e;
            const auto tier = plan.expert_tier[idx];

            // Pattern: blk.L.ffn_*_exps.*.E
            static const char * fmt = R"(blk\.%d\.ffn_.*_exps\..*\.%d$)";
            char pattern[128];
            snprintf(pattern, sizeof(pattern), fmt, l, e);

            // Store pattern string for lifetime management
            loader->moe_pattern_strings.emplace_back(pattern);
            const char * pattern_ptr = loader->moe_pattern_strings.back().c_str();

            ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
            if (tier == MOE_TIER_VRAM) {
                // Let the meta device decide which GPU based on tensor_split
                buft = ggml_backend_cpu_buffer_type(); // will be remapped by llama_model_load_internal
            } else if (tier == MOE_TIER_RAM) {
                buft = ggml_backend_cpu_buffer_type();
            } else {
                buft = ggml_backend_cpu_buffer_type();
            }

            overrides.push_back({pattern_ptr, buft});
        }
    }

    return overrides;
}

// Early MoE solver - called from common.cpp before standard parameter fitting
// Returns true on success, false on failure (error in plan.error)
bool llama_moe_solve_early(
        const char * model_path,
        const float * tensor_split,
        int n_devices,
        size_t moe_ram_mib,
        const char * moe_placement_mode,
        bool moe_pin_decode,
        const char * moe_profile_path,
        int & n_layer_out,
        int & n_expert_out,
        int & n_expert_used_out,
        std::vector<llama_model_tensor_buft_override> & overrides_out) {

    // Open GGUF context to read metadata
    struct gguf_init_params gguf_params = { true, nullptr };
    gguf_context_ptr gguf_ctx(gguf_init_from_file(model_path, gguf_params));
    if (!gguf_ctx) {
        LLAMA_LOG_ERROR("llama_moe_solve_early: failed to open model file '%s'\n", model_path);
        return false;
    }

    // Extract n_layer and n_expert from metadata
    int n_layer = 0;
    int n_expert = 0;
    int n_expert_used = 0;

    auto get_u64 = [&](const char * key) -> uint64_t {
        const int kid = gguf_find_key(gguf_ctx.get(), key);
        if (kid < 0) return 0;
        // Try different types - GGUF may store as uint32 or uint64
        enum gguf_type type = gguf_get_kv_type(gguf_ctx.get(), kid);
        if (type == GGUF_TYPE_UINT64) {
            return gguf_get_val_u64(gguf_ctx.get(), kid);
        } else if (type == GGUF_TYPE_UINT32) {
            return gguf_get_val_u32(gguf_ctx.get(), kid);
        } else if (type == GGUF_TYPE_INT32) {
            return gguf_get_val_i32(gguf_ctx.get(), kid);
        } else if (type == GGUF_TYPE_INT64) {
            return gguf_get_val_i64(gguf_ctx.get(), kid);
        }
        LLAMA_LOG_WARN("MoE solver: key '%s' has unexpected type %d\n", key, type);
        return 0;
    };

    n_layer = (int) get_u64("qwen4exp.block_count");
    if (n_layer == 0) n_layer = (int) get_u64("llama.block_count");

    n_expert = (int) get_u64("qwen4exp.expert_count");
    if (n_expert == 0) n_expert = (int) get_u64("llama.expert_count");

    n_expert_used = (int) get_u64("qwen4exp.expert_used_count");
    if (n_expert_used == 0) n_expert_used = (int) get_u64("llama.expert_used_count");

    if (n_layer <= 0 || n_expert <= 0 || n_expert_used <= 0) {
        LLAMA_LOG_ERROR("llama_moe_solve_early: could not determine MoE dimensions from metadata\n");
        return false;
    }

    n_layer_out = n_layer;
    n_expert_out = n_expert;
    n_expert_used_out = n_expert_used;

    // Pattern strings must outlive this call: overrides_out stores raw const char*
    // pointers that callers keep for the lifetime of the model params. A local
    // vector here dangled as soon as the function returned. std::deque never
    // invalidates references to existing elements on push_back.
    static std::deque<std::string> pattern_strings;

    // Choose solver based on profile availability
    moe_placement_plan plan;
    if (moe_profile_path && *moe_profile_path) {
        plan = moe_solve_placement_expert_granular(
            gguf_ctx.get(), tensor_split, n_devices, moe_ram_mib, moe_placement_mode,
            moe_pin_decode, n_layer, n_expert, n_expert_used, moe_profile_path);
    } else {
        plan = moe_solve_placement(
            gguf_ctx.get(), tensor_split, n_devices, moe_ram_mib, moe_placement_mode,
            moe_pin_decode, n_layer, n_expert, n_expert_used);
    }

    if (!plan.fits) {
        LLAMA_LOG_ERROR("llama_moe_solve_early: placement failed: %s\n", plan.error.c_str());
        return false;
    }

    // Print placement report
    for (const auto & line : plan.report_lines) {
        LLAMA_LOG_INFO("%s\n", line.c_str());
    }

    // Generate overrides
    // Generate overrides directly
    overrides_out.clear();

    if (moe_profile_path && *moe_profile_path && !plan.expert_tier.empty()) {
        // Expert-granular overrides: assign combined tensors per layer based on expert tiers
        // Combined tensors: blk.L.ffn_{gate,up,down}_exps.weight (and gate_up_exps if merged)
        // Assign to VRAM if ANY expert in the layer is VRAM, otherwise RAM/CPU
        for (int l = 0; l < n_layer; ++l) {
            // Check if any expert in this layer is VRAM
            bool any_vram = false;
            bool any_ram = false;
            for (int e = 0; e < n_expert; ++e) {
                const size_t idx = (size_t) l * n_expert + e;
                if (idx < plan.expert_tier.size()) {
                    if (plan.expert_tier[idx] == MOE_TIER_VRAM) any_vram = true;
                    else if (plan.expert_tier[idx] == MOE_TIER_RAM) any_ram = true;
                }
            }

            // VRAM-tier layers must keep the NORMAL device placement: emit no
            // override at all. select_weight_buft() then puts the combined tensor
            // on the layer's GPU. A CPU override here would force the tensor into
            // host memory and there is no later "remap to GPU" step, so the VRAM
            // tier would silently become a CPU tier.
            if (any_vram) {
                LLAMA_LOG_DEBUG("%s: layer %d expert tier VRAM -> normal device placement\n", __func__, l);
                continue;
            }

            // RAM and disk tiers stay host-resident; the MoE hot cache uploads the
            // active experts to the device on demand.
            ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
            (void) any_ram;

            // Pattern matches all combined expert tensors for this layer
            static const char * fmt = R"(blk\.%d\.ffn_.*_exps\.weight$)";
            char pattern[128];
            snprintf(pattern, sizeof(pattern), fmt, l);

            pattern_strings.emplace_back(pattern);
            const char * pattern_ptr = pattern_strings.back().c_str();

            overrides_out.push_back({pattern_ptr, buft});
        }
    } else {
        // Layer-granular overrides
        for (int l = 0; l < n_layer; ++l) {
            static const char * fmt = R"(blk\.%d\.ffn_.*_exps.*)";
            char pattern[128];
            snprintf(pattern, sizeof(pattern), fmt, l);

            pattern_strings.emplace_back(pattern);
            const char * pattern_ptr = pattern_strings.back().c_str();

            // VRAM-tier layers keep normal device placement (see above).
            if (l < plan.n_layers_vram) {
                LLAMA_LOG_DEBUG("%s: layer %d in VRAM tier -> normal device placement\n", __func__, l);
                continue;
            }

            ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

            overrides_out.push_back({pattern_ptr, buft});
        }
    }

    // Null terminator
    overrides_out.push_back({nullptr, nullptr});

    return true;
}

// ============================================================================
// Phase 1: Layer-granular MoE placement solver
// ============================================================================

// Helper to format strings
static std::string moe_fmt(const char * fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(nullptr, 0, fmt, ap);
    va_end(ap);
    if (n < 0) return "";
    std::string s;
    s.resize(n + 1);
    vsnprintf(&s[0], s.size(), fmt, ap2);
    va_end(ap2);
    s.pop_back();
    return s;
}

// Solve MoE expert placement from metadata and params (Phase 1: layer-granular)
moe_placement_plan moe_solve_placement(
        struct gguf_context * /*metadata*/,
        const float * tensor_split,
        int n_devices,
        size_t moe_ram_mib,
        const char * /*moe_placement_mode*/,
        bool moe_pin_decode,
        int n_layer,
        int n_expert,
        int n_expert_used,
        llama_model_loader * loader) {
    moe_placement_plan plan;

    // Query actual VRAM per device
    std::vector<size_t> vram_per_device;
    std::vector<int>    gpu_dev_index; // maps compacted GPU ordinal -> ggml device index
    size_t total_vram = 0;
    if (n_devices <= 0) {
        n_devices = ggml_backend_dev_count();
    }
    // Enumerate the full backend registry: the caller's n_devices counts
    // accelerators, but ggml_backend_dev_get(i) indexes all devices and the
    // CPU typically occupies index 0. Bounding the loop by n_devices skipped
    // the GPU entirely and fell back to a fake 4 GiB plan.
    const int moe_dev_enum = ggml_backend_dev_count();
    for (int i = 0; i < moe_dev_enum; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * dev_name = ggml_backend_dev_name(dev);

        // Only count real accelerator devices. ggml_backend_dev_count() also
        // enumerates the CPU backend; treating that as a 12 GiB "GPU" inflated
        // the expert VRAM budget by ~12 GiB and over-assigned layers to CUDA.
        const enum ggml_backend_dev_type dev_type = ggml_backend_dev_type(dev);
        if (dev_type != GGML_BACKEND_DEVICE_TYPE_GPU && dev_type != GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            continue;
        }

        size_t dev_free = 0;
        size_t dev_total = 0;
        ggml_backend_dev_memory(dev, &dev_free, &dev_total);
        size_t dev_vram = dev_total > 0 ? dev_total : 0;
        if (dev_vram == 0) {
            dev_vram = 12ull * 1024 * 1024 * 1024; // unknown device fallback
        }
        vram_per_device.push_back(dev_vram);
        gpu_dev_index.push_back(i);
        total_vram += dev_vram;
        plan.report_lines.push_back(moe_fmt("  Device %d (%s): %.2f GiB", i, dev_name, dev_vram / 1024.0 / 1024.0 / 1024.0));
    }

    // Fallback if no devices
    if (vram_per_device.empty()) {
        vram_per_device.push_back(4ull * 1024 * 1024 * 1024); // 4 GB default
        gpu_dev_index.push_back(0);
        total_vram = vram_per_device[0];
        plan.report_lines.push_back("  No devices found, using 4 GiB default");
        {
            const int reg_total = ggml_backend_reg_count();
            fprintf(stderr, "MOEDIAG no-devices: n_devices_arg=%d reg_count=%d dev_count=%d\n",
                    n_devices, reg_total, ggml_backend_dev_count());
            for (int i = 0; i < ggml_backend_dev_count() && i < 6; ++i) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                fprintf(stderr, "MOEDIAG dev[%d] name=%s type=%d\n", i,
                        ggml_backend_dev_name(d), (int) ggml_backend_dev_type(d));
            }
        }
    }

    // Estimate expert bytes per layer
    // For qwen4exp: 512 experts/layer, ~2.3 MB per expert = ~1.17 GB per layer for all experts
    size_t expert_bytes_per_layer = (size_t)(1.45 * 1024 * 1024 * 1024);
    size_t total_expert_bytes = expert_bytes_per_layer * n_layer;

    plan.total_expert_bytes = total_expert_bytes;
    plan.expert_bytes_per_layer = expert_bytes_per_layer;

    // VRAM budget for experts (reserve some for KV cache and context)
    size_t ram_budget = moe_ram_mib * 1024 * 1024;
    size_t vram_budget = total_vram;
    // Reserve room for the non-expert weights (attention, embeddings, output) and
    // the KV/compute buffers. Those are not part of the expert budget but they do
    // land on the same devices; a 4 GiB reserve over-assigned expert layers and the
    // footprint estimate then exceeded the card.
    const size_t non_expert_reserve = std::min<size_t>(vram_budget / 2, (size_t) vram_per_device.size() * 6ull * 1024 * 1024 * 1024);
    if (vram_budget > non_expert_reserve) {
        vram_budget -= non_expert_reserve;
    } else {
        vram_budget = vram_budget / 4;
    }

    // Distribute VRAM budget across devices according to tensor_split.
    // vram_per_device is compacted to accelerator devices only, while tensor_split
    // is indexed by the original ggml device order, so translate via gpu_dev_index.
    plan.vram_expert_budget.resize(vram_per_device.size());
    auto split_for_gpu = [&](size_t g) -> float {
        if (!tensor_split) return 0.0f;
        const int dev_i = gpu_dev_index[g];
        return dev_i >= 0 ? tensor_split[dev_i] : 0.0f;
    };
    if (vram_per_device.size() > 1) {
        float split_sum = 0;
        for (size_t i = 0; i < vram_per_device.size(); ++i) split_sum += split_for_gpu(i);
        if (split_sum > 0) {
            for (size_t i = 0; i < vram_per_device.size(); ++i) {
                plan.vram_expert_budget[i] = std::min((size_t)(vram_budget * split_for_gpu(i) / split_sum), vram_per_device[i]);
            }
        } else {
            // Equal split
            size_t per_dev = vram_budget / vram_per_device.size();
            for (size_t i = 0; i < vram_per_device.size(); ++i) {
                plan.vram_expert_budget[i] = std::min(per_dev, vram_per_device[i]);
            }
        }
    } else {
        // Single device or no split
        for (size_t i = 0; i < vram_per_device.size(); ++i) {
            plan.vram_expert_budget[i] = std::min(vram_budget, vram_per_device[i]);
        }
    }

    // ---- precise accounting (real tensor sizes) ----------------------------
    if (loader != nullptr) {
        plan.precise = true;
        const int n_acc = (int) vram_per_device.size();
        std::vector<float> share(n_acc, 0.0f);
        {
            float sum = 0;
            for (int i = 0; i < n_acc; ++i) { share[i] = split_for_gpu(i); sum += share[i]; }
            if (sum <= 0) { for (int i = 0; i < n_acc; ++i) share[i] = 1.0f / n_acc; }
            else for (int i = 0; i < n_acc; ++i) share[i] /= sum;
        }

        // layer -> device, same rule as llama_model::load_tensors
        std::vector<int> layer_dev(n_layer, 0);
        {
            std::vector<float> cum(n_acc, 0.0f);
            float acc = 0;
            for (int i = 0; i < n_acc; ++i) { acc += share[i]; cum[i] = acc; }
            const int act = n_layer + 1;
            for (int l = 0; l < n_layer; ++l) {
                const float f = float(l) / act;
                int d = (int) (std::upper_bound(cum.begin(), cum.end(), f) - cum.begin());
                if (d >= n_acc) d = n_acc - 1;
                layer_dev[l] = d;
            }
        }

        plan.layer_expert_bytes.assign(n_layer, 0);
        std::vector<size_t> nonexpert(n_acc, 0);
        // The plan is computed in the loader constructor, before any tensor is
        // mapped, so read the real sizes straight from the GGUF directory.
        // loader->metadata can be a KV-only context on the no_alloc probe path,
        // so open each shard header directly (header-only, cheap) and sum the
        // real tensor sizes. Dedupe because fname may also appear in splits.
        std::vector<std::string> shards;
        for (const auto & f : loader->files) {
            char pbuf[64];
            snprintf(pbuf, sizeof(pbuf), "/proc/self/fd/%d", f->file_id());
            shards.emplace_back(pbuf);
        }
        if (shards.empty() && loader->metadata != nullptr) {
            shards.emplace_back(); // use metadata below
        }
        for (const auto & shard : shards) {
            gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
            gguf_context * g = shard.empty()
                             ? gguf_init_from_file("", gp) // never: guarded below
                             : gguf_init_from_file(shard.c_str(), gp);
            if (g == nullptr) continue;
            const int64_t nt = gguf_get_n_tensors(g);
            for (int64_t i = 0; i < nt; ++i) {
                const char * tname = gguf_get_tensor_name(g, i);
                if (tname == nullptr) continue;
                const std::string name(tname);
                const size_t nb = gguf_get_tensor_size(g, i);
                int l = -1;
                if (sscanf(name.c_str(), "blk.%d.", &l) != 1) l = -1;
                if (name.find("_exps") != std::string::npos && l >= 0 && l < n_layer) {
                    plan.layer_expert_bytes[l] += nb;
                    continue;
                }
                // PLE is a per-layer embedding table that is either lazy-read
                // or host-resident by design; it never belongs in a device
                // budget. Counting it put 30 GiB on CUDA0 and zeroed its budget.
                if (name.find("per_layer_token_embd") != std::string::npos) {
                    continue;
                }
                const int d = (l >= 0 && l < n_layer) ? layer_dev[l] : 0;
                nonexpert[d] += nb;
            }
            gguf_free(g);
        }

        size_t nonexpert_total = 0, expert_total = 0;
        for (size_t v : nonexpert) nonexpert_total += v;
        for (size_t v : plan.layer_expert_bytes) expert_total += v;
        plan.total_expert_bytes = expert_total;
        plan.expert_bytes_per_layer = n_layer > 0 ? expert_total / n_layer : 0;

        // Envelope for everything that is not an expert weight: real non-expert
        // bytes plus KV/compute/draft/mmproj and 512 MiB slack per device.
        // Draft and compute buffers measured ~5.5 GiB; the extra GiB keeps the
        // pool clear of VRAM saturation with system processes sharing the GPU.
        // Envelope for everything that is not an expert weight: real non-expert
        // bytes plus KV/compute/draft/mmproj and 512 MiB slack per device.
        // Draft and compute buffers measured ~5.5 GiB; the extra GiB keeps the
        // pool clear of VRAM saturation with system processes sharing the GPU.
        const size_t committed_total = (size_t) n_acc * 2048ull * 1024 * 1024;

        plan.device_total     = vram_per_device;
        plan.device_nonexpert.assign(n_acc, 0);
        plan.device_committed.assign(n_acc, 0);
        plan.device_budget.assign(n_acc, 0);
        size_t total_vram_budget = 0;
        for (int i = 0; i < n_acc; ++i) {
            plan.device_nonexpert[i] = nonexpert[i];
            plan.device_committed[i] = (size_t) (committed_total * share[i]);
            plan.device_budget[i] = vram_per_device[i] > (nonexpert[i] + plan.device_committed[i])
                                  ? vram_per_device[i] - nonexpert[i] - plan.device_committed[i] : 0;
            total_vram_budget += plan.device_budget[i];
        }

        const bool all_experts_fit_vram = (expert_total > 0 && expert_total <= total_vram_budget);
        plan.layer_tier.assign(n_layer, 2);
        size_t ram_used = 0;
        for (int l = 0; l < n_layer; ++l) {
            const int d = layer_dev[l];
            const size_t need = plan.layer_expert_bytes[l];
            if (all_experts_fit_vram && plan.device_budget[d] >= need) {
                plan.layer_tier[l] = 0;
                plan.device_budget[d] -= need;
            } else if (ram_used + need <= ram_budget) {
                plan.layer_tier[l] = 1;
                ram_used += need;
            }
        }

        plan.n_layers_vram = 0; plan.n_layers_ram = 0; plan.n_layers_disk = 0;
        for (uint8_t t : plan.layer_tier) {
            if (t == 0) plan.n_layers_vram++;
            else if (t == 1) plan.n_layers_ram++;
            else plan.n_layers_disk++;
        }
        plan.vram_expert_budget = plan.device_budget;
        plan.ram_expert_budget = ram_budget;
        plan.fits = (plan.n_layers_vram + plan.n_layers_ram + plan.n_layers_disk == n_layer);
        if (!plan.fits) plan.error = moe_fmt("Cannot place %d layers", n_layer);

        plan.report_lines.push_back(moe_fmt("MoE Placement Plan (precise, per-device):"));
        for (int i = 0; i < n_acc; ++i) {
            const double total = plan.device_total[i] / 1073741824.0;
            const double ne    = plan.device_nonexpert[i] / 1073741824.0;
            const double com   = plan.device_committed[i] / 1073741824.0;
            const double bud   = (plan.device_total[i] > plan.device_nonexpert[i] + plan.device_committed[i])
                               ? (plan.device_total[i] - plan.device_nonexpert[i] - plan.device_committed[i]) / 1073741824.0 : 0.0;
            plan.report_lines.push_back(moe_fmt(
                "  Device %d: total %.2f GiB | non-expert %.2f | kv+compute+draft+mmproj+reserve %.2f | expert budget %.2f GiB",
                i, total, ne, com, bud));
        }
        plan.report_lines.push_back(moe_fmt("  Expert bytes: total %.2f GiB, avg/layer %.3f GiB",
            expert_total / 1073741824.0, (n_layer ? (double) expert_total / n_layer : 0) / 1073741824.0));
        plan.report_lines.push_back(moe_fmt("  Layers VRAM: %d, RAM: %d, DISK: %d",
            plan.n_layers_vram, plan.n_layers_ram, plan.n_layers_disk));
        plan.report_lines.push_back(moe_fmt("  Fits: %s", plan.fits ? "YES" : "NO"));
        fprintf(stderr, "MOEDIAG precise: n_layer=%d n_acc=%d ne_total=%.2f GiB ex_total=%.2f GiB ex0=%.2f GiB vram=%d ram=%d disk=%d\n",
                n_layer, n_acc, nonexpert_total/1073741824.0, expert_total/1073741824.0,
                plan.layer_expert_bytes.empty()?0.0:plan.layer_expert_bytes[0]/1073741824.0,
                plan.n_layers_vram, plan.n_layers_ram, plan.n_layers_disk);
        for (int i = 0; i < n_acc; ++i) {
            fprintf(stderr, "MOEDIAG dev%d total=%.2f ne=%.2f com=%.2f budget=%.2f\n", i,
                plan.device_total[i]/1073741824.0, plan.device_nonexpert[i]/1073741824.0,
                plan.device_committed[i]/1073741824.0,
                (plan.device_total[i]>plan.device_nonexpert[i]+plan.device_committed[i])
                  ?(plan.device_total[i]-plan.device_nonexpert[i]-plan.device_committed[i])/1073741824.0:0.0);
        }
        // Expert count is needed downstream by capture_expert_file_offset and
        // the arena; leaving it at the struct default 0 made capture reject
        // every expert tensor (ne[2]=512 != 0) and disabled direct pread fills.
        plan.n_expert = n_expert;
        return plan;
    }

    plan.ram_expert_budget = ram_budget;
    plan.kv_compute_reserve.assign(vram_per_device.size(), non_expert_reserve);

    // Simple layer-granular placement: put as many layers in VRAM as fit
    size_t vram_for_experts = 0;
    for (size_t b : plan.vram_expert_budget) vram_for_experts += b;
    plan.n_layers_vram = std::min(n_layer, (int)(vram_for_experts / expert_bytes_per_layer));
    int remaining = n_layer - plan.n_layers_vram;
    plan.n_layers_ram = std::min(remaining, (int)(ram_budget / expert_bytes_per_layer));
    plan.n_layers_disk = remaining - plan.n_layers_ram;

    plan.fits = (plan.n_layers_vram + plan.n_layers_ram + plan.n_layers_disk == n_layer);

    if (!plan.fits) {
        plan.error = moe_fmt("Cannot fit %d layers: VRAM=%d, RAM=%d, DISK=%d", n_layer, plan.n_layers_vram, plan.n_layers_ram, plan.n_layers_disk);
    }

    // Pinned decode layer bytes
    if (moe_pin_decode && plan.n_layers_vram > 0) {
        plan.pinned_decode_bytes = expert_bytes_per_layer;
    }

    // Expert count is needed downstream by capture_expert_file_offset and the
    // arena; leaving it at the struct default 0 made capture reject every
    // expert tensor (ne[2]=512 != 0) and disabled direct pread fills.
    plan.n_expert = n_expert;

    // Report
    plan.report_lines.push_back(moe_fmt("MoE Placement Plan (Layer-Granular):"));
    plan.report_lines.push_back(moe_fmt("  Layers: %d, Experts/layer: %d, Active: %d", n_layer, n_expert, n_expert_used));
    plan.report_lines.push_back(moe_fmt("  Total expert bytes: %.2f GiB", total_expert_bytes / 1024.0 / 1024.0 / 1024.0));
    plan.report_lines.push_back(moe_fmt("  VRAM budget: %.2f GiB, RAM budget: %.2f GiB", vram_budget / 1024.0 / 1024.0 / 1024.0, ram_budget / 1024.0 / 1024.0 / 1024.0));
    plan.report_lines.push_back(moe_fmt("  Layers VRAM: %d, RAM: %d, DISK: %d", plan.n_layers_vram, plan.n_layers_ram, plan.n_layers_disk));
    plan.report_lines.push_back(moe_fmt("  Fits: %s", plan.fits ? "YES" : "NO"));

    return plan;
}

// ============================================================================
// Phase 2: Expert-granular MoE placement solver
// ============================================================================

// Load MoE profile (activation counts) from JSON file
static bool moe_load_profile(const char * path, int n_layer, int n_expert, std::vector<uint32_t> & counts, uint64_t & tokens) {
    if (!path || !*path) {
        return false;
    }
    std::ifstream f(path);
    if (!f) {
        LLAMA_LOG_WARN("MoE profile: could not open '%s'\n", path);
        return false;
    }
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    // Parse using the same logic as llama-moe-cache.cpp
    auto json_int = [&](const std::string & key, int64_t def) -> int64_t {
        const std::string k = "\"" + key + "\"";
        const size_t pos = s.find(k);
        if (pos == std::string::npos) return def;
        const size_t colon = s.find(':', pos + k.size());
        if (colon == std::string::npos) return def;
        char * end = nullptr;
        const long long v = strtoll(s.c_str() + colon + 1, &end, 10);
        return end == s.c_str() + colon + 1 ? def : v;
    };

    const int64_t nl = json_int("n_layer", -1);
    const int64_t ne = json_int("n_expert", -1);
    tokens = (uint64_t) std::max<int64_t>(0, json_int("tokens", 0));
    const size_t key = s.find("\"counts\"");
    // models with an MTP/nextn block have one more layer than the profile covers;
    // accept a prefix profile and treat the missing tail layers as cold
    if (nl > n_layer || ne != n_expert || nl <= 0 || ne <= 0 || key == std::string::npos) {
        LLAMA_LOG_WARN("MoE profile: dimension mismatch (expected %d layers, %d experts, got %ld, %ld)\n", n_layer, n_expert, (long)nl, (long)ne);
        return false;
    }    const char * p = s.c_str() + key;
    p = strchr(p, '[');
    if (!p) return false;
    ++p;

    counts.assign((size_t) n_layer * (size_t) ne, 0); // pad tail layers as cold
    int32_t row = 0;
    while (*p != 0) {
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',') ++p;
        if (*p == ']' || *p == 0) break;
        if (*p != '[') return false;
        ++p;
        for (int32_t e = 0; e < (int32_t) ne; ++e) {
            while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') ++p;
            char * end = nullptr;
            const unsigned long long v = strtoull(p, &end, 10);
            if (end == p) return false;
            counts[(size_t) row * (size_t) ne + (size_t) e] = (uint32_t) std::min<unsigned long long>(v, UINT32_MAX);
            p = end;
            while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') ++p;
            if (*p == ',') ++p;
        }
        while (*p != 0 && *p != ']') ++p;
        if (*p == ']') ++p;
        ++row;
    }
    if (row != (int32_t) nl) {
        LLAMA_LOG_WARN("MoE profile: row count mismatch (expected %d, got %d)\n", (int)nl, row);
        return false;
    }
    return true;
}

moe_placement_plan moe_solve_placement_expert_granular(
        struct gguf_context * metadata,
        const float * tensor_split,
        int n_devices,
        size_t moe_ram_mib,
        const char * moe_placement_mode,
        bool moe_pin_decode,
        int n_layer,
        int n_expert,
        int n_expert_used,
        const char * moe_profile_path) {

    // First run the layer-granular solver to get budgets
    moe_placement_plan plan = moe_solve_placement(
        metadata, tensor_split, n_devices, moe_ram_mib, moe_placement_mode,
        moe_pin_decode, n_layer, n_expert, n_expert_used);

    if (!plan.fits) {
        return plan; // Layer-granular already failed
    }

    plan.n_layer = n_layer;
    plan.n_expert = n_expert;

    // Load profile if provided
    std::vector<uint32_t> profile_counts;
    uint64_t profile_tokens = 0;
    bool has_profile = false;
    if (moe_profile_path && *moe_profile_path) {
        has_profile = moe_load_profile(moe_profile_path, n_layer, n_expert, profile_counts, profile_tokens);
        if (has_profile) {
            plan.profile_counts = std::move(profile_counts);
            LLAMA_LOG_INFO("MoE placement: loaded profile with %llu tokens\n", (unsigned long long) profile_tokens);
        } else {
            LLAMA_LOG_WARN("MoE placement: failed to load profile '%s', falling back to uniform\n", moe_profile_path);
        }
    }

    // If no profile, use uniform counts (all experts equally likely)
    if (!has_profile) {
        plan.profile_counts.assign((size_t) n_layer * (size_t) n_expert, 1);
    }
    fprintf(stderr, "TRACE eg: has_profile=%d profile_counts=%zu total_expert_bytes=%zu vram_budget=%zu ram_budget=%zu\n",
            (int) has_profile, plan.profile_counts.size(), plan.total_expert_bytes,
            plan.vram_expert_budget.size(), plan.ram_expert_budget);

    // Compute expert bytes (per expert, per layer)
    size_t expert_bytes_per_expert = 0;
    if (n_layer > 0 && n_expert > 0) {
        expert_bytes_per_expert = plan.total_expert_bytes / ((size_t) n_layer * (size_t) n_expert);
    }

    // Total VRAM budget for experts across all devices
    size_t total_vram_expert = 0;
    for (size_t b : plan.vram_expert_budget) total_vram_expert += b;

    // Total RAM budget
    size_t total_ram_expert = plan.ram_expert_budget;

    // Rank all experts by activation count (higher = hotter)
    struct ExpertRank {
        int layer;
        int expert;
        uint32_t count;
    };
    std::vector<ExpertRank> all_experts;
    fprintf(stderr, "TRACE eg2: n_layer=%d n_expert=%d pc=%zu\n", n_layer, n_expert, plan.profile_counts.size());
    all_experts.reserve((size_t) n_layer * (size_t) n_expert);
    for (int il = 0; il < n_layer; ++il) {
        for (int e = 0; e < n_expert; ++e) {
            all_experts.push_back({il, e, plan.profile_counts[(size_t) il * n_expert + e]});
        }
    }
    std::sort(all_experts.begin(), all_experts.end(),
        [](const ExpertRank & a, const ExpertRank & b) {
            return a.count != b.count ? a.count > b.count : (a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert);
        });
    fprintf(stderr, "TRACE eg3: sorted=%zu top_count=%u\n", all_experts.size(), all_experts.empty()?0u:all_experts[0].count);

    // Assign experts to tiers based on budget
    plan.expert_tier.assign((size_t) n_layer * (size_t) n_expert, MOE_TIER_DISK);
    plan.expert_slot.assign((size_t) n_layer * (size_t) n_expert, -1);
    plan.tier_expert_counts.assign(3, 0);
    plan.tier_bytes_per_layer.assign(3, 0);
    fprintf(stderr, "TRACE eg4: tier=%zu slot=%zu counts=%zu\n", plan.expert_tier.size(), plan.expert_slot.size(), plan.tier_expert_counts.size());

    size_t vram_used = 0;
    size_t ram_used = 0;
    std::vector<int> vram_slots_per_layer(n_layer, 0);
    std::vector<int> ram_slots_per_layer(n_layer, 0);

    for (const auto & er : all_experts) {
        const size_t idx = (size_t) er.layer * n_expert + er.expert;
        const size_t exp_bytes = expert_bytes_per_expert;

        // Try VRAM first
        if (vram_used + exp_bytes <= total_vram_expert) {
            plan.expert_tier[idx] = MOE_TIER_VRAM;
            plan.expert_slot[idx] = vram_slots_per_layer[er.layer]++;
            vram_used += exp_bytes;
            plan.tier_expert_counts[MOE_TIER_VRAM]++;
            plan.tier_bytes_per_layer[MOE_TIER_VRAM] += exp_bytes;
        }
        // Then RAM
        else if (ram_used + exp_bytes <= total_ram_expert) {
            plan.expert_tier[idx] = MOE_TIER_RAM;
            plan.expert_slot[idx] = ram_slots_per_layer[er.layer]++;
            ram_used += exp_bytes;
            plan.tier_expert_counts[MOE_TIER_RAM]++;
            plan.tier_bytes_per_layer[MOE_TIER_RAM] += exp_bytes;
        }
        // Rest go to disk
        else {
            plan.expert_tier[idx] = MOE_TIER_DISK;
            plan.expert_slot[idx] = -1; // no slot for disk
            plan.tier_expert_counts[MOE_TIER_DISK]++;
            plan.tier_bytes_per_layer[MOE_TIER_DISK] += exp_bytes;
        }
    }

    fprintf(stderr, "TRACE eg5: vram_used=%zu ram_used=%zu\n", vram_used, ram_used);
    // Recompute layer-granular counts from expert-granular assignment
    plan.n_layers_vram = 0;
    plan.n_layers_ram = 0;
    plan.n_layers_disk = 0;
    for (int il = 0; il < n_layer; ++il) {
        bool has_vram = false, has_ram = false, has_disk = false;
        for (int e = 0; e < n_expert; ++e) {
            const auto tier = plan.expert_tier[(size_t) il * n_expert + e];
            if (tier == MOE_TIER_VRAM) has_vram = true;
            else if (tier == MOE_TIER_RAM) has_ram = true;
            else has_disk = true;
        }
        if (has_vram && !has_ram && !has_disk) plan.n_layers_vram++;
        else if (has_ram && !has_vram && !has_disk) plan.n_layers_ram++;
        else if (has_disk && !has_vram && !has_ram) plan.n_layers_disk++;
        else {
            // Mixed layer - count as the highest tier present
            if (has_vram) plan.n_layers_vram++;
            else if (has_ram) plan.n_layers_ram++;
            else plan.n_layers_disk++;
        }
    }

    // Update report with expert-granular details
    plan.report_lines.push_back("");
    plan.report_lines.push_back("=== Expert-Granular Placement ===");
    plan.report_lines.push_back(moe_fmt("  Profile: %s", has_profile ? "loaded" : "uniform"));
    plan.report_lines.push_back(moe_fmt("  Expert bytes (est): %.2f MiB", expert_bytes_per_expert / 1024.0 / 1024.0));
    plan.report_lines.push_back(moe_fmt("  VRAM experts: %zu (%.2f MiB)", plan.tier_expert_counts[MOE_TIER_VRAM], vram_used / 1024.0 / 1024.0));
    plan.report_lines.push_back(moe_fmt("  RAM experts:  %zu (%.2f MiB)", plan.tier_expert_counts[MOE_TIER_RAM], ram_used / 1024.0 / 1024.0));
    plan.report_lines.push_back(moe_fmt("  DISK experts: %zu (%.2f MiB)", plan.tier_expert_counts[MOE_TIER_DISK],
        (plan.total_expert_bytes - vram_used - ram_used) / 1024.0 / 1024.0));
    plan.report_lines.push_back(moe_fmt("  Mixed layers: VRAM=%d, RAM=%d, DISK=%d", plan.n_layers_vram, plan.n_layers_ram, plan.n_layers_disk));

    // Expected cold bytes/token (k=8) from DISK experts
    if (n_expert > 0 && plan.tier_expert_counts[MOE_TIER_DISK] > 0) {
        double cold_per_layer = (double)plan.tier_bytes_per_layer[MOE_TIER_DISK] / n_layer;
        plan.report_lines.push_back(moe_fmt("  Expected cold bytes/token (k=8): %.2f MiB",
            (cold_per_layer * 8.0 / n_expert) / 1024.0 / 1024.0));
    }

    return plan;
}

// ============================================================================

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

// One arena per (n_layer, n_expert, per-layer geometry) identity. The target
// model and the MTP/draft head are loaded by separate loaders; a single global
// unique_ptr meant the draft load destroyed the target's arena, its disk_meta
// and its combined buffers. The geometry fingerprint keeps a heterogeneous
// model from ever aliasing a uniform one that happens to share the same
// block/expert counts.
std::map<moe_arena_key, std::unique_ptr<moe_ram_arena>> g_moe_arenas;
moe_ram_arena * g_moe_ram_arena = nullptr;

bool moe_ram_arena::note_layer_geom(int layer, int n_expert, const char * tensor_type, size_t bytes) {
    const int t = type_index(tensor_type);
    if (layer < 0 || layer >= (int) layer_geom.size() || t < 0 || bytes == 0 || n_expert <= 0) {
        disable("expert tensor outside the arena's layer range or empty geometry");
        return false;
    }
    moe_layer_geom & g = layer_geom[layer];
    if (g.known) {
        if (g.n_expert != n_expert || (g.bytes[t] != 0 && g.bytes[t] != bytes)) {
            LLAMA_LOG_WARN("moe_ram_arena: layer %d %s geometry changed (experts %d->%d, bytes %zu->%zu)\n",
                    layer, tensor_type ? tensor_type : "?", g.n_expert, n_expert, g.bytes[t], bytes);
            disable("a layer's expert geometry contradicts what was already captured");
            return false;
        }
    }
    g.n_expert = n_expert;
    g.bytes[t] = bytes;
    g.known    = true;
    return true;
}

void moe_ram_arena::disable(const char * reason) {
    if (!disabled) {
        disabled = true;
        LLAMA_LOG_WARN("moe_ram_arena: DISABLED (%s); every expert read falls back to the mmap path\n",
                reason ? reason : "unspecified");
    }
    // Drop the addressing metadata so no caller can pread through a stride we
    // no longer trust; the mmap view remains valid and is the proven-correct
    // path (it is exactly what moe-ram-mib=0 uses).
    std::lock_guard<std::mutex> lock(mutex);
    disk_meta.clear();
    combined_buffers.clear();
}

static uint64_t moe_get_time_us() {
    return (uint64_t) ggml_time_us();
}

// ============================================================================
// moe_ram_arena implementation with combined buffers
// ============================================================================

bool moe_ram_arena::init(size_t capacity_mib, const moe_placement_plan & plan, int n_layer, int n_expert, const char * model_path) {
    capacity_bytes = capacity_mib * 1024 * 1024;
    used_bytes = 0;
    slots.clear();
    lru_list.clear();
    combined_buffers.clear();

    // Open the GGUF file once. Every RAM-tier expert is served by pread() at
    // its tensor offset; nothing is copied to a separate cache file and the
    // model is not faulted in through mmap.
    model_fd = open(model_path, O_RDONLY);
    if (model_fd < 0) {
        LLAMA_LOG_ERROR("moe_ram_arena: failed to open model file '%s'\n", model_path);
        return false;
    }

    // Count RAM-tier experts. The layer-granular solver fills layer_tier only;
    // the expert-granular solver fills expert_tier. Fall back to layer_tier.
    size_t ram_expert_count = 0;
    if (!plan.expert_tier.empty()) {
        for (uint8_t t : plan.expert_tier) {
            if (t == MOE_TIER_RAM) {
                ram_expert_count++;
            }
        }
    } else {
        for (int l = 0; l < n_layer; ++l) {
            if (l < (int) plan.layer_tier.size() && plan.layer_tier[l] == MOE_TIER_RAM) {
                ram_expert_count += n_expert;
            }
        }
    }

    // Slots are created by capture_expert_file_offset when the real tensor
    // offsets and strides are known; reserve room for up to 3 tensors/expert.
    slots.reserve(ram_expert_count * 3);
    lru_list.reserve(ram_expert_count * 3);

    LLAMA_LOG_INFO("MoE RAM arena: %.2f MiB cap, %zu RAM-tier experts (slots filled at load)\n",
                   capacity_bytes / 1024.0 / 1024.0, ram_expert_count);

    return true;
}

// Page-cache policy for expert reads.
// The GGUF shards are read with plain pread (no O_DIRECT), so every read fills the
// page cache. Dropping it right away (POSIX_FADV_DONTNEED) forces each re-read of a
// hot expert back to disk, which dominates decode once the model is larger than
// VRAM+RAM. Keep the cache by default and let the kernel reclaim it under pressure.
// Set LLAMA_MOE_KEEP_PAGECACHE=0 to restore the old drop-after-read behaviour.
static bool moe_keep_pagecache() {
    static const bool keep = [] {
        const char * e = getenv("LLAMA_MOE_KEEP_PAGECACHE");
        return !(e && atoi(e) == 0);
    }();
    return keep;
}

static inline void moe_drop_pagecache(int fd, off_t off, size_t size) {
    if (!moe_keep_pagecache()) {
        posix_fadvise(fd, off, size, POSIX_FADV_DONTNEED);
    }
}

bool moe_ram_arena::init_sharded(size_t capacity_mib, const moe_placement_plan & plan, int n_layer, int n_expert, const std::vector<int> & shard_fds_in) {
    // Sharded GGUF: keep the callers' file descriptors open (dup them so the
    // arena owns its references) and record the source shard per expert slot.
    capacity_bytes = capacity_mib * 1024 * 1024;
    used_bytes = 0;
    slots.clear();
    lru_list.clear();
    combined_buffers.clear();

    for (int fd : shard_fds_in) {
        if (fd < 0) {
            LLAMA_LOG_ERROR("moe_ram_arena: invalid shard fd\n");
            return false;
        }
        // The GGUF shards are opened with O_DIRECT when load-mode=dio. dup()
        // preserves that flag, but the arena issues expert-slice preads whose
        // offsets/sizes are not block aligned, which O_DIRECT rejects with
        // EINVAL. Re-open the backing file without O_DIRECT so arena reads work.
        char link[64];
        snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
        char path[4096];
        const ssize_t nlen = readlink(link, path, sizeof(path) - 1);
        int dfd = -1;
        if (nlen > 0) {
            path[nlen] = '\0';
            dfd = open(path, O_RDONLY | O_CLOEXEC);
        }
        if (dfd < 0) {
            dfd = dup(fd);   // fallback: works if the shard was not O_DIRECT
        }
        if (dfd < 0) {
            LLAMA_LOG_ERROR("moe_ram_arena: cannot reopen shard fd %d: %s\n", fd, strerror(errno));
            return false;
        }
        shard_fds.push_back(dfd);
    }
    if (shard_fds.empty()) {
        LLAMA_LOG_ERROR("moe_ram_arena: no shard fds provided\n");
        return false;
    }
    model_fd = shard_fds[0];

    size_t ram_expert_count = 0;
    if (!plan.expert_tier.empty()) {
        for (uint8_t t : plan.expert_tier) {
            if (t == MOE_TIER_RAM) {
                ram_expert_count++;
            }
        }
    } else {
        for (int l = 0; l < n_layer; ++l) {
            if (l < (int) plan.layer_tier.size() && plan.layer_tier[l] == MOE_TIER_RAM) {
                ram_expert_count += n_expert;
            }
        }
    }

    slots.reserve(ram_expert_count * 3);
    lru_list.reserve(ram_expert_count * 3);

    LLAMA_LOG_INFO("MoE RAM arena: %.2f MiB cap, %zu RAM-tier experts, %zu shards (slots filled at load)\n",
                   capacity_bytes / 1024.0 / 1024.0, ram_expert_count, shard_fds.size());

    return true;
}

void * moe_ram_arena::load_expert(int layer, int expert, const char * tensor_type) {
    if (disabled) {
        return nullptr;
    }
    // Load every tensor type of (layer, expert) with a real pread into its
    // combined buffer, then mark it resident. Used by the copy fallback path.
    struct job { int fd; size_t offset; size_t size; uint8_t * dst; size_t slot_idx; };
    std::vector<job> jobs;
    {
        std::lock_guard<std::mutex> lock(mutex);
        const uint64_t now = moe_get_time_us();
        for (size_t si = 0; si < slots.size(); ++si) {
            moe_ram_slot & sl = slots[si];
            if (sl.layer != layer || sl.expert != expert || sl.resident) {
                continue;
            }
            if (tensor_type != nullptr && sl.tensor_type != tensor_type) {
                continue;
            }
            auto it = combined_buffers.find(std::make_pair(layer, sl.tensor_type));
            if (it == combined_buffers.end()) {
                continue;
            }
            const int fd = (sl.shard_idx < shard_fds.size()) ? shard_fds[sl.shard_idx] : model_fd;
            if (fd < 0 || sl.file_offset == 0) {
                continue;
            }
            sl.last_access = now;
            jobs.push_back({ fd, sl.file_offset, sl.size,
                             it->second.base() + (size_t) expert * it->second.stride, si });
            // mark resident optimistically
            sl.resident = true;
            it->second.resident[expert] = true;
        }
    }
    for (auto & j : jobs) {
        ssize_t got = pread(j.fd, j.dst, j.size, j.offset);
        if (got != (ssize_t) j.size) {
            LLAMA_LOG_ERROR("moe_ram_arena: pread failed for L%d_E%d: %zd of %zu (fd=%d off=%lld errno=%d %s)\n",
                            layer, expert, got, j.size, j.fd, (long long) j.offset, errno, strerror(errno));
        }
        moe_drop_pagecache(j.fd, j.offset, j.size);
    }
    // resolve the representative pointer (first tensor type that has a buffer)
    {
        std::lock_guard<std::mutex> lock(mutex);
        for (size_t si = 0; si < slots.size(); ++si) {
            if (slots[si].layer == layer && slots[si].expert == expert) {
                auto it = combined_buffers.find(std::make_pair(layer, slots[si].tensor_type));
                if (it != combined_buffers.end()) {
                    return it->second.base() + (size_t) expert * it->second.stride;
                }
            }
        }
    }
    return nullptr;
}

bool moe_ram_arena::ensure_experts_loaded(int layer, const char * tensor_type, const int * expert_ids, int n_experts) {
    if (disabled) {
        return false;
    }
    // Collect the experts that need a pread, then serve them with parallel preads:
    // one serial pread per expert made decode wait ~1.4 s per ubatch on NVMe models.
    struct job {
        int fd;
        size_t offset;
        size_t size;
        uint8_t * dst;
        size_t slot_idx;
        int expert;
    };
    std::vector<job> jobs;
    auto key = std::make_pair(layer, std::string(tensor_type ? tensor_type : ""));
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = combined_buffers.find(key);
        if (it == combined_buffers.end()) {
            return false; // Not a RAM-tier (or arena-backed) tensor
        }
        moe_combined_buffer & cb = it->second;
        const uint64_t now = moe_get_time_us();
        cb.last_access = now;
        for (int i = 0; i < n_experts; ++i) {
            const int expert = expert_ids[i];
            if (expert < 0 || expert >= (int) cb.resident.size() || cb.resident[expert]) {
                continue;
            }
            for (size_t si = 0; si < slots.size(); ++si) {
                moe_ram_slot & sl = slots[si];
                if (sl.layer == layer && sl.expert == expert && sl.tensor_type == tensor_type) {
                    if (sl.size != cb.stride) {
                        // slot and buffer disagree on this layer's expert size:
                        // filling would corrupt the neighbouring expert. Set the
                        // flag inline - disable() takes the mutex we already hold.
                        if (!disabled) {
                            disabled = true;
                            LLAMA_LOG_WARN("moe_ram_arena: DISABLED (arena slot size disagrees with its combined buffer stride)\n");
                        }
                        return false;
                    }
                    if (sl.file_offset == 0) {
                        LLAMA_LOG_WARN("moe_ram_arena: expert L%d_E%d has no file offset\n", layer, expert);
                        break;
                    }
                    const int fd = (sl.shard_idx < shard_fds.size()) ? shard_fds[sl.shard_idx] : model_fd;
                    if (fd < 0) {
                        break;
                    }
                    sl.last_access = now;
                    jobs.push_back({ fd, sl.file_offset, sl.size,
                                     cb.base() + (size_t) expert * cb.stride, si, expert });
                    break;
                }
            }
        }
    }
    if (jobs.empty()) {
        return false;
    }

    // pread(2) is positional and thread-safe on the shared fds; each job writes a
    // disjoint slice of the combined buffer, so no lock is needed in the workers
    const int n_workers = (int) std::min<size_t>(jobs.size(),
            (size_t) std::max(1u, std::thread::hardware_concurrency() / 2));
    std::atomic<size_t> next(0);
    auto worker = [&]() {
        for (;;) {
            const size_t k = next.fetch_add(1);
            if (k >= jobs.size()) {
                return;
            }
            job & j = jobs[k];
            ssize_t got = pread(j.fd, j.dst, j.size, j.offset);
            if (got != (ssize_t) j.size) {
                LLAMA_LOG_ERROR("moe_ram_arena: pread failed for L%d %s: %zd of %zu (fd=%d off=%lld errno=%d %s)\n",
                                layer, tensor_type, got, j.size, j.fd, (long long) j.offset, errno, strerror(errno));
            }
            moe_drop_pagecache(j.fd, j.offset, j.size);
        }
    };
    // a handful of experts is cheaper to read inline than to hand to a fresh pool
    if (n_workers <= 1 || jobs.size() <= 4) {
        worker();
    } else {
        std::vector<std::thread> pool;
        for (int t = 1; t < n_workers; ++t) {
            pool.emplace_back(worker);
        }
        worker();
        for (auto & th : pool) {
            th.join();
        }
    }

    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = combined_buffers.find(key);
        if (it == combined_buffers.end()) {
            return false;
        }
        for (auto & j : jobs) {
            it->second.resident[j.expert] = true;
            slots[j.slot_idx].resident = true;
        }
    }
    return true;
}

void * moe_ram_arena::get_combined_buffer(int layer, const char * tensor_type) {
    if (disabled) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex);

    auto key = std::make_pair(layer, std::string(tensor_type));
    auto it = combined_buffers.find(key);
    if (it == combined_buffers.end()) {
        return nullptr;
    }
    return it->second.base();
}

// ---- routing-lookahead warm (adapted from Strata's RouterLookahead) ----

bool moe_ram_arena::expert_resident(int il, const char * type, int e) const {
    if (!type) return false;
    const auto it = combined_buffers.find({ il, std::string(type) });
    if (it == combined_buffers.end()) return false;
    return e >= 0 && e < (int) it->second.resident.size() && it->second.resident[e];
}

bool moe_ram_arena::expert_resident_all(int layer, int expert, const std::vector<std::string> & types) const {
    if (disabled || types.empty()) {
        return false;
    }
    for (const std::string & ty : types) {
        const auto it = combined_buffers.find({ layer, ty });
        if (it == combined_buffers.end()) {
            return false;
        }
        const auto & cb = it->second;
        if (expert < 0 || expert >= (int) cb.resident.size() || !cb.resident[expert]) {
            return false;
        }
    }
    return true;
}

bool moe_ram_arena::preload_all(size_t n_workers, bool lock_ram) {
    if (disabled) {
        return false;
    }
    struct job { int fd; size_t off; size_t size; uint8_t * dst; size_t slot_idx; };
    std::vector<job> jobs;
    jobs.reserve(slots.size());
    {
        std::lock_guard<std::mutex> lk(mutex);
        for (size_t k = 0; k < slots.size(); ++k) {
            moe_ram_slot & sl = slots[k];
            if (sl.size == 0 || sl.data == nullptr) {
                continue;
            }
            const int fd = (sl.shard_idx < shard_fds.size()) ? shard_fds[sl.shard_idx] : model_fd;
            if (fd < 0) {
                continue;
            }
            jobs.push_back({ fd, sl.file_offset, sl.size, (uint8_t *) sl.data, k });
        }
    }
    if (jobs.empty()) {
        return true;
    }
    n_workers = std::max<size_t>(1, std::min<size_t>(n_workers, jobs.size()));
    std::atomic<size_t> next{0};
    std::vector<uint8_t> loaded(jobs.size(), 0);
    std::atomic<size_t> bytes{0};
    std::atomic<int>    failed{0};
    std::atomic<bool> stalled{false};
    const size_t floor_mib = 2048;
    auto worker = [&]() {
        for (;;) {
            if (stalled.load(std::memory_order_relaxed)) {
                return;
            }
            // Pace the burst: an anonymous write storm evicts the mmap'd model pages this
            // very process reads experts from. Yield while the host is under pressure and
            // stop entirely if free memory does not recover.
            for (int wait_ms = 0; ; wait_ms += 50) {
                const size_t avail = moe_meminfo_mib("MemAvailable");
                const double psi   = moe_memory_pressure();
                if (avail == 0 || (avail >= floor_mib && psi < 25.0)) {
                    break;
                }
                if (wait_ms >= 3000) {
                    stalled.store(true, std::memory_order_relaxed);
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            const size_t i = next.fetch_add(1);
            if (i >= jobs.size()) {
                return;
            }
            const job & j = jobs[i];
            size_t done = 0;
            while (done < j.size) {
                const ssize_t n = pread(j.fd, j.dst + done, j.size - done, (off_t) (j.off + done));
                if (n <= 0) {
                    failed.fetch_add(1);
                    return;
                }
                done += (size_t) n;
            }
            loaded[i] = 1;
            bytes.fetch_add(j.size);
            // Keep a healthy cushion so the next job does not have to wait: half the
            // floor, sampled once per expert tensor.
            if (moe_meminfo_mib("MemAvailable") < floor_mib * 2) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
    };
    const int64_t t0 = ggml_time_us();
    std::vector<std::thread> pool;
    for (size_t t = 1; t < n_workers; ++t) {
        pool.emplace_back(worker);
    }
    worker();
    for (auto & th : pool) {
        th.join();
    }
    {
        std::lock_guard<std::mutex> lk(mutex);
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (loaded[i] == 0) {
                continue; // not read: leave it non-resident so it is fetched on demand
            }
            moe_ram_slot & sl = slots[jobs[i].slot_idx];
            sl.resident = true;
            sl.last_access = 1;
            auto it = combined_buffers.find({ sl.layer, sl.tensor_type });
            if (it != combined_buffers.end() && sl.expert >= 0 &&
                sl.expert < (int) it->second.resident.size()) {
                it->second.resident[sl.expert] = true;
            }
        }
    }
    size_t locked = 0;
    if (lock_ram) {
        std::lock_guard<std::mutex> lk(mutex);
        for (auto & kv : combined_buffers) {
            moe_combined_buffer & cb = kv.second;
            if (cb.buffer.empty()) {
                continue;
            }
            const size_t n = cb.stride * (size_t) cb.resident.size();
            if (mlock(cb.base(), n) == 0) {
                locked += n;
            } else {
                LLAMA_LOG_WARN("MoE RAM arena: mlock failed for L%d %s (%.1f MiB): %s\n",
                        cb.layer, cb.tensor_type.c_str(), n / 1048576.0, strerror(errno));
            }
        }
    }
    LLAMA_LOG_INFO("MoE RAM arena: preload %zu expert tensors, %.1f MiB in %.1f s, mlock %.1f MiB, %d read errors\n",
            jobs.size(), bytes.load() / 1048576.0, (ggml_time_us() - t0) / 1e6,
            locked / 1048576.0, failed.load());
    return failed.load() == 0;
}

void moe_ram_arena::warm_note(int il, const int32_t * ids, int n) {
    if (il < 0 || !ids || n <= 0) return;
    std::lock_guard<std::mutex> lk(warm_mu);
    std::vector<int32_t> v(ids, ids + n);
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    auto & q = warm_hist[il];
    q.emplace_front(std::move(v));
    while ((int) q.size() > warm_hist_n) q.pop_back();
    warm_event_a.fetch_add(1, std::memory_order_relaxed);
    const uint64_t evn = warm_event_a.load(std::memory_order_relaxed);
    for (auto it = warm_armed.begin(); it != warm_armed.end(); ) {
        if (evn - it->second > 32) it = warm_armed.erase(it); else ++it;
    }
}

void moe_ram_arena::warm_lookahead(int il, int ahead) {
    std::lock_guard<std::mutex> lk(warm_mu);
    if (warm_workers.empty() && !warm_stop.load()) {
        if (const char * e = getenv("LLAMA_MOE_WARM_RING_MIB")) {
            warm_ring_mib = (size_t) std::max(0, atoi(e));
        }
        disk_lru_cap = warm_ring_mib << 20;
        for (int w = 0; w < 2; ++w) {
            warm_workers.emplace_back([this]() { warm_stage_worker(); });
        }
        LLAMA_LOG_INFO("MoE lookahead: init budget=%zuMiB ring=%zuMiB disk_meta=%zu combined=%zu\n",
                warm_budget >> 20, warm_ring_mib, disk_meta.size(), combined_buffers.size());
    }
    const auto now = std::chrono::steady_clock::now();
    const double win_ms = std::chrono::duration<double, std::milli>(now - warm_win_t0).count();
    if (warm_win_t0.time_since_epoch().count() == 0 || win_ms >= 250.0) {
        warm_win_bytes = 0;
        warm_win_t0 = now;
    }
    ahead = ahead < 1 ? 1 : (ahead > 3 ? 3 : ahead);
    for (int a = 1; a <= ahead; ++a) {
        const int lt = il + a;
        std::vector<int32_t> want;
        {
            const auto hit = warm_hist.find(lt);
            if (hit == warm_hist.end()) continue;
            for (const auto & st2 : hit->second) {
                want.insert(want.end(), st2.begin(), st2.end());
            }
        }
        std::sort(want.begin(), want.end());
        want.erase(std::unique(want.begin(), want.end()), want.end());
        for (const auto & dmk : disk_meta) {
            if (dmk.first.first != lt) continue;
            const std::string & type = dmk.first.second;
            const moe_disk_tensor & dt = dmk.second;
            if (dt.stride == 0) continue;
            const uint64_t ti = warm_type_idx(type.c_str());
            for (const int32_t e : want) {
                if (warm_win_bytes + dt.stride > warm_budget) break;
                if (expert_resident(lt, type.c_str(), e)) continue;
                const uint64_t kb = warm_key(lt, ti, e);
                if (warm_armed.count(kb)) { warm_dedup.fetch_add(1, std::memory_order_relaxed); continue; }
                {
                    std::lock_guard<std::mutex> qlk(warm_q_mu);
                    if (warm_q_keys.count(kb)) { warm_dedup.fetch_add(1, std::memory_order_relaxed); continue; }
                    if (warm_q.size() >= 256) break;
                    warm_q.push_back({ lt, (int) ti, (int) e, warm_event_a.load(std::memory_order_relaxed) });
                    warm_q_keys.insert(kb);
                }
                warm_armed[kb] = warm_event_a.load(std::memory_order_relaxed);
                warm_win_bytes += dt.stride;
                warm_pred.fetch_add(1, std::memory_order_relaxed);
                warm_labytes.fetch_add(dt.stride, std::memory_order_relaxed);
            }
        }
    }
    warm_q_cv.notify_all();
    const uint64_t wp = warm_pred.load(std::memory_order_relaxed);
    if (wp >= warm_next_stat) {
        warm_next_stat = wp + 16384;
        LLAMA_LOG_INFO("MoE lookahead: pred=%llu useful=%llu bytes=%llu MiB dedup=%llu late=%llu ring=%zu/%zu MiB hits=%llu misses=%llu\n",
                (unsigned long long) wp, (unsigned long long) warm_useful.load(),
                (unsigned long long) (warm_labytes.load() >> 20),
                (unsigned long long) warm_dedup.load(), (unsigned long long) warm_late.load(),
                disk_lru_bytes >> 20, disk_lru_cap >> 20,
                (unsigned long long) disk_lru_hits, (unsigned long long) disk_lru_misses);
    }
}

// pread one predicted expert into the disk_lru ring (idempotent, bounded)
bool moe_ram_arena::warm_stage(int il, int tidx, int expert) {
    if (expert < 0 || tidx < 0 || tidx > 3 || disk_lru_cap == 0) return false;
    static const char * tnames[4] = { "gate_up", "gate", "up", "down" };
    const auto it = disk_meta.find({ il, std::string(tnames[tidx]) });
    if (it == disk_meta.end()) return false;
    const moe_disk_tensor & dm = it->second;
    const int fd = (dm.shard_idx < shard_fds.size()) ? shard_fds[dm.shard_idx] : model_fd;
    if (fd < 0) return false;
    const uint64_t k = ((uint64_t)(uint32_t) il << 40) | ((uint64_t)(uint32_t) tidx << 32) | (uint32_t) expert;
    {
        std::lock_guard<std::mutex> lk(disk_lru_mu);
        if (disk_lru.count(k)) return false;
    }
    auto buf = std::make_shared<std::vector<uint8_t>>(dm.stride);
    const size_t off = dm.base_offset + (size_t) expert * dm.stride;
    const ssize_t got = pread(fd, buf->data(), dm.stride, off);
    if (got != (ssize_t) dm.stride) return false;
    std::lock_guard<std::mutex> lk(disk_lru_mu);
    if (disk_lru.count(k)) return true;
    if (disk_lru_bytes + dm.stride > disk_lru_cap) {
        while (disk_lru_bytes + dm.stride > disk_lru_cap && !disk_lru.empty()) {
            uint64_t best_k = 0;
            uint64_t best_t = UINT64_MAX;
            for (const auto & kv : disk_lru) {
                if (kv.second.last < best_t) {
                    best_t = kv.second.last;
                    best_k = kv.first;
                }
            }
            disk_lru_bytes -= disk_lru[best_k].size;
            disk_lru.erase(best_k);
        }
    }
    disk_lru.emplace(k, disk_lru_ent{ buf, ++disk_lru_clock, (size_t) dm.stride });
    disk_lru_bytes += dm.stride;
    return true;
}

void moe_ram_arena::warm_stage_worker() {
    for (;;) {
        warm_qjob job;
        {
            std::unique_lock<std::mutex> lk(warm_q_mu);
            warm_q_cv.wait(lk, [&]{ return warm_stop.load() || !warm_q.empty(); });
            if (warm_stop.load() && warm_q.empty()) return;
            job = warm_q.front();
            warm_q.pop_front();
            warm_q_keys.erase(warm_key(job.il, (uint64_t) job.tidx, job.e));
        }
        if (warm_event_a.load(std::memory_order_relaxed) - job.ev <= 24) {
            warm_stage(job.il, job.tidx, job.e);
        } else {
            warm_late.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

bool moe_ram_arena::warm_credit(int il, const char * type, int e) {
    if (!type) return false;
    std::lock_guard<std::mutex> lk(warm_mu);
    const auto it = warm_armed.find(warm_key(il, warm_type_idx(type), e));
    if (it == warm_armed.end()) return false;
    warm_useful.fetch_add(1, std::memory_order_relaxed);
    warm_armed.erase(it);
    return true;
}

void moe_ram_arena::prefetch_expert(int layer, int expert, const char * tensor_type) {
    // Non-blocking: just mark for prefetch
    // In a full implementation, this would push to a queue for the worker thread
    std::lock_guard<std::mutex> lock(mutex);
    for (size_t i = 0; i < slots.size(); ++i) {
        if (slots[i].layer == layer && slots[i].expert == expert && !slots[i].resident) {
            // Would queue for async load here
            break;
        }
    }
}

void moe_ram_arena::evict_lru(size_t need_bytes) {
    std::lock_guard<std::mutex> lock(mutex);
    while (used_bytes + need_bytes > capacity_bytes) {
        // find the least recently touched resident slot; eviction is bookkeeping
        // only (mark non-resident, fadvise DONTNEED) since combined buffers are
        // allocated once and never resized
        ssize_t best = -1;
        uint64_t best_t = UINT64_MAX;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].resident && slots[i].last_access < best_t) {
                best_t = slots[i].last_access;
                best = (ssize_t) i;
            }
        }
        if (best < 0) {
            break;
        }
        moe_ram_slot & sl = slots[best];
        const int fd = (sl.shard_idx < shard_fds.size()) ? shard_fds[sl.shard_idx] : model_fd;
        if (fd >= 0) {
            moe_drop_pagecache(fd, sl.file_offset, sl.size);
        }
        auto it = combined_buffers.find(std::make_pair(sl.layer, sl.tensor_type));
        if (it != combined_buffers.end() && sl.expert >= 0 &&
            sl.expert < (int) it->second.resident.size()) {
            it->second.resident[sl.expert] = false;
        }
        sl.resident = false;
    }
}

void moe_ram_arena::shutdown_worker() {
    shutdown = true;
    if (prefetch_thread.joinable()) {
        prefetch_thread.join();
    }
}

moe_ram_arena::~moe_ram_arena() {
    warm_stop.store(true);
    warm_q_cv.notify_all();
    for (auto & t : warm_workers) {
        if (t.joinable()) t.join();
    }
    warm_workers.clear();
    shutdown_worker();
    LLAMA_LOG_INFO("moe_ram_arena: lookahead stats pred=%llu useful=%llu late=%llu ring hits=%llu misses=%llu\n",
            (unsigned long long) warm_pred.load(), (unsigned long long) warm_useful.load(),
            (unsigned long long) warm_late.load(),
            (unsigned long long) disk_lru_hits, (unsigned long long) disk_lru_misses);
    // Free any remaining resident experts - combined buffers are auto-freed by vector destructor
    for (int fd : shard_fds) {
        if (fd >= 0) {
            close(fd);
        }
    }
    shard_fds.clear();
    if (model_fd >= 0) {
        close(model_fd);
        model_fd = -1;
    }
}

// Capture file offset for RAM-tier expert tensor and create combined buffers
void llama_model_loader::capture_expert_file_offset(const char * tensor_name, size_t file_offset, size_t tensor_size, struct ggml_tensor * cur, uint16_t shard_idx) {
    if (!moe_plan || !moe_arena) {
        static std::atomic<int> dbg_a{0};
        if (getenv("LLAMA_MOE_DEBUG") != nullptr && dbg_a.fetch_add(1) < 4) {
            fprintf(stderr, "MOEDBG skip_no_plan name=%s plan=%d arena=%d\n", tensor_name ? tensor_name : "?", moe_plan != nullptr, moe_arena != nullptr);
        }
        return; // MoE placement not enabled
    }

    const auto & plan = *moe_plan;
    auto & arena = *moe_arena;
    {
        static bool dbg_plan = getenv("LLAMA_MOE_ARENA_DEBUG") != nullptr;
        if (dbg_plan) {
            dbg_plan = false;
            LLAMA_LOG_INFO("ARENAPLAN n_expert=%d n_layer=%d tier_sz=%zu name=%s\n",
                    plan.n_expert, (int) plan.layer_tier.size(), plan.expert_tier.size(), tensor_name);
        }
    }

    // Parse tensor name: blk.L.ffn_{gate,up,down}_exps.weight (one tensor holds
    // all experts; expert e lives at file_offset + e*nb[2]).
    int layer = -1;
    char ffn_type[32];
    int  matched  = 0;
    // The %n check is essential: sscanf reports the two successful conversions even
    // when the trailing literal does not match, so a loose match also captured
    // blk.L.ffn_{up,down}_shexp.weight (shared expert, ne[2]=1) and blk.L.ffn_gate_inp.weight
    // (router), poisoning the per-layer geometry and disabling the arena.
    if (sscanf(tensor_name, "blk.%d.ffn_%31[^_]_exps.weight%n", &layer, ffn_type, &matched) != 2 ||
        matched != (int) strlen(tensor_name) || layer < 0) {
        static std::atomic<int> dbg_s{0};
        if (dbg_s.fetch_add(1) < 4) {
            fprintf(stderr, "MOEDBG skip_name name=%s\n", tensor_name ? tensor_name : "?");
        }
        return;
    }
    // Expert tensors are per layer: ne[2] is that layer's expert count and nb[2]
    // is that layer's stride. A layer may declare FEWER experts than the model
    // maximum (per-layer routers), so accept anything in (0, n_expert]; the old
    // exact-equality test silently dropped those layers from the arena.
    if (!cur || cur->ne[2] <= 0 || cur->ne[2] > (int64_t) plan.n_expert) {
        static std::atomic<int> dbg_n{0};
        if (dbg_n.fetch_add(1) < 4) {
            fprintf(stderr, "MOEDBG skip_ne name=%s ne2=%lld plan_n_expert=%d cur_null=%d\n",
                    tensor_name ? tensor_name : "?", cur ? (long long) cur->ne[2] : -1LL,
                    plan.n_expert, cur == nullptr);
        }
        return;
    }

    std::string tensor_type;
    if      (strcmp(ffn_type, "gate")    == 0) tensor_type = "gate";
    else if (strcmp(ffn_type, "up")      == 0) tensor_type = "up";
    else if (strcmp(ffn_type, "down")    == 0) tensor_type = "down";
    else if (strcmp(ffn_type, "gate_up") == 0) tensor_type = "gate_up";
    else return;

    // Only RAM-tier layers get a host arena buffer. VRAM-tier experts are
    // resident on the device; DISK-tier experts are pread'd on demand.
    bool is_ram = false;
    if (!plan.expert_tier.empty()) {
        for (int e = 0; e < plan.n_expert; ++e) {
            const size_t idx = (size_t) layer * plan.n_expert + e;
            if (idx < plan.expert_tier.size() && plan.expert_tier[idx] == MOE_TIER_RAM) {
                is_ram = true;
                break;
            }
        }
    } else {
        is_ram = layer < (int) plan.layer_tier.size() && plan.layer_tier[layer] == MOE_TIER_RAM;
    }
    {
        static std::atomic<int> dbg_cap{0};
        if (dbg_cap.fetch_add(1) < 40) {
            LLAMA_LOG_INFO("MOECAP %s layer=%d type=%s is_ram=%d ne2=%lld plan_ne=%d tier_sz=%zu\n",
                           tensor_name, layer, tensor_type.c_str(), (int) is_ram,
                           (long long) cur->ne[2], (int) plan.n_expert, plan.expert_tier.size());
        }
    }
    // Per-layer geometry. The file layout of one expert of THIS layer is
    // nb[2]; tensor_size / ne[2] must agree with it, otherwise the tensor is not
    // addressable by a uniform stride and the arena cannot serve it safely.
    const int    layer_n_expert = (int) cur->ne[2];
    const size_t stride         = cur->nb[2];
    const size_t per_expert     = tensor_size / (size_t) layer_n_expert;
    if (stride == 0 || per_expert != stride) {
        LLAMA_LOG_WARN("moe_ram_arena: %s (layer %d): per-expert %zu != stride %zu; "
                       "expert geometry cannot be determined, RAM arena disabled for correctness\n",
                       tensor_name, layer, per_expert, stride);
        arena.disable("expert tensor is not addressable by a uniform per-layer stride");
        return;
    }
    if (getenv("LLAMA_MOE_ARENA_DEBUG")) {
        LLAMA_LOG_INFO("ARENACAP name=%s layer=%d type=%s ne2=%d stride=%zu tensor_size=%zu\n",
                tensor_name, layer, tensor_type.c_str(), layer_n_expert, stride, tensor_size);
    }
    if (!arena.note_layer_geom(layer, layer_n_expert, tensor_type.c_str(), stride)) {
        return; // contradiction with this layer's recorded geometry: arena disabled
    }

    // Always record offset metadata so fills can pread directly into pinned
    // staging instead of faulting through the mmap view - even for layers
    // where only some experts are RAM-resident (partial-combined blocks too).
    // The stride stored here is the one of this layer, not a global constant.
    {
        std::lock_guard<std::mutex> lock(arena.mutex);
        auto & dm = arena.disk_meta[std::make_pair(layer, tensor_type)];
        dm.base_offset = file_offset;
        dm.stride      = stride;
        dm.shard_idx   = shard_idx;
    }
    if (!is_ram) {
        return;
    }

    std::lock_guard<std::mutex> lock(arena.mutex);

    auto key = std::make_pair(layer, tensor_type);
    auto it = arena.combined_buffers.find(key);
    if (it == arena.combined_buffers.end()) {
        const size_t need = stride * (size_t) layer_n_expert;
        if (arena.used_bytes + need > arena.capacity_bytes) {
            LLAMA_LOG_WARN("moe_ram_arena: %s needs %.2f MiB, arena full (%.2f/%.2f MiB), skipped\n",
                tensor_name, need/1048576.0, arena.used_bytes/1048576.0, arena.capacity_bytes/1048576.0);
            return;
        }
        arena.used_bytes += need;
        auto & cb = arena.combined_buffers[key];
        cb.layer        = layer;
        cb.tensor_type  = tensor_type;
        cb.expert_size  = stride;
        cb.stride       = stride;
        cb.buffer.reserve(need + 64); // lazy: pages are touched only when pread fills them; eager resize zero-fills 16 GiB at load and OOMs the host
        cb.offset    = (size_t) ((64 - ((uintptr_t) cb.buffer.data() & 63)) & 63);
        cb.alloc     = need;
        cb.expert_size = stride;
        if (cb.base() == nullptr || cb.buffer.capacity() < need + cb.offset) {
            LLAMA_LOG_WARN("moe_ram_arena: %s: arena block allocation failed\n", tensor_name);
            return;
        }
        cb.resident.assign((size_t) layer_n_expert, false);
        it = arena.combined_buffers.find(key);
    }

    moe_combined_buffer & cb = it->second;
    for (int e = 0; e < layer_n_expert; ++e) {
        moe_ram_slot slot;
        slot.layer       = layer;
        slot.expert      = e;
        slot.tensor_type = tensor_type;
        slot.file_offset = file_offset + (size_t) e * stride;
        slot.shard_idx   = shard_idx;
        slot.size        = stride;
        slot.data        = cb.base() + (size_t) e * stride;
        slot.resident    = false;
        arena.slots.push_back(slot);
    }

    LLAMA_LOG_INFO("moe_ram_arena: L%d %s %d experts x %.2f MiB (stride %zu), file offset %zu\n",
        layer, tensor_type.c_str(), layer_n_expert, (double)(stride * layer_n_expert)/1048576.0, stride, file_offset);
}

void llama_model_loader::rebind_moe_arena_tensors() {
    if (!moe_arena || moe_arena->disabled) {
        return;
    }
    // Binding the arena block as the tensor's weight buffer is what lets a
    // resident expert be *computed* on the CPU, but it also drags every expert
    // GEMM of that layer onto the CPU for the whole prefill. The arena is
    // equally useful as a pure fill source (copy_experts memcpy's out of the
    // combined block), so keep the escape hatch for A/B measurement.
    if (const char * e = getenv("LLAMA_MOE_REBIND")) {
        if (atoi(e) == 0) {
            LLAMA_LOG_INFO("%s: arena rebind disabled by LLAMA_MOE_REBIND=0; "
                           "arena serves as fill source only\n", __func__);
            return;
        }
    }
    // The arena blocks are owned by the arena (they outlive the model); the
    // wrapper buffers below only describe them to ggml, so they are never freed.
    static std::vector<ggml_backend_buffer_t> keep;
    int n_bound = 0;
    size_t bytes = 0;
    for (auto & kv : weights_map) {
        ggml_tensor * t = kv.second.tensor;
        if (t == nullptr) {
            continue;
        }
        const char * name = ggml_get_name(t);
        int layer = -1;
        int matched = 0;
        char ffn_type[32];
        if (sscanf(name, "blk.%d.ffn_%31[^_]_exps.weight%n", &layer, ffn_type, &matched) != 2 ||
            matched != (int) strlen(name) || layer < 0) {
            continue;
        }
        const auto it = moe_arena->combined_buffers.find({ layer, std::string(ffn_type) });
        if (it == moe_arena->combined_buffers.end()) {
            continue;
        }
        moe_combined_buffer & cb = it->second;
        const size_t need = cb.stride * (size_t) cb.resident.size();
        if (cb.base() == nullptr || cb.alloc < need || need != (size_t) ggml_nbytes(t) || cb.stride != (size_t) t->nb[2]) {
            LLAMA_LOG_WARN("%s: %s arena block does not match the tensor (alloc %zu need %zu nbytes %zu stride %zu/%lld)\n",
                    __func__, name, cb.alloc, need, (size_t) ggml_nbytes(t), cb.stride, (long long) t->nb[2]);
            continue;
        }
        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(cb.base(), need);
        if (buf == nullptr) {
            continue;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        t->buffer = buf;
        t->data   = cb.base();
        keep.push_back(buf);
        n_bound++;
        bytes += need;
    }
    if (n_bound > 0) {
        LLAMA_LOG_INFO("%s: %d expert tensors (%.1f MiB) now compute from the RAM arena on the CPU\n",
                __func__, n_bound, bytes / 1048576.0);
    }
}

void llama_model_loader::preload_moe_arena(size_t n_workers, bool lock_ram) {
    if (moe_arena == nullptr || moe_arena->disabled) {
        return;
    }
    moe_arena->preload_all(n_workers, lock_ram);
}

size_t moe_ram_arena::read_expert_direct(int layer, const char * tensor_type, int expert, void * dst, size_t dst_cap) {
    if (disabled) {
        return 0;
    }
    if (!warm_done.exchange(true) && !warm_profile_path.empty()) {
        warm_disk_from_profile(warm_profile_path.c_str(), warm_n_expert, warm_budget_mib);
    }
    // DISK-tier experts have no arena buffer; read straight from the GGUF shard.
    // Read-only map access + positional pread are thread-safe: no lock in the hot
    // path, so fill workers can stream disk experts in parallel.
    auto key = std::make_pair(layer, std::string(tensor_type ? tensor_type : ""));
    auto it = disk_meta.find(key);
    if (it == disk_meta.end() || expert < 0) {
        static std::mutex rd_mu2;
        static std::set<std::pair<int, std::string>> rd_note2;
        std::lock_guard<std::mutex> lk(rd_mu2);
        if (rd_note2.insert(key).second) {
            LLAMA_LOG_WARN("read_expert_direct: no disk_meta for L%d %s (capture missing?)\n", layer, tensor_type ? tensor_type : "?");
        }
        return 0;
    }
    const moe_disk_tensor & dm = it->second;
    // Per-layer geometry guards: the recorded stride must be the one this layer
    // actually uses, must fit the caller's buffer, and the expert index must be
    // inside this layer's expert count (layers may have fewer than the max).
    const size_t layer_bytes = layer_expert_bytes(layer, tensor_type);
    const int    layer_ne    = layer_n_expert(layer);
    if (dm.stride == 0 || (layer_bytes != 0 && dm.stride != layer_bytes) ||
        (layer_ne > 0 && expert >= layer_ne) || dm.stride > dst_cap) {
        static std::mutex geom_mu;
        static std::set<std::pair<int, std::string>> geom_note;
        std::lock_guard<std::mutex> lk(geom_mu);
        if (geom_note.insert(key).second) {
            LLAMA_LOG_WARN("read_expert_direct: geometry mismatch for L%d %s (stride=%zu layer=%zu experts=%d cap=%zu); arena read refused\n",
                layer, tensor_type ? tensor_type : "?", dm.stride, layer_bytes, layer_ne, dst_cap);
        }
        return 0;
    }
    const int fd = (dm.shard_idx < shard_fds.size()) ? shard_fds[dm.shard_idx] : model_fd;
    if (fd < 0) {
        return 0;
    }
    const size_t off = dm.base_offset + (size_t) expert * dm.stride;
    ssize_t got = pread(fd, dst, dm.stride, off);
    if (got != (ssize_t) dm.stride) {
        static std::mutex rd_mu;
        static std::set<std::pair<int, std::string>> rd_note;
        std::lock_guard<std::mutex> lk(rd_mu);
        if (rd_note.insert(key).second) {
            LLAMA_LOG_WARN("read_expert_direct: pread failed for L%d %s off=%zu stride=%zu shard=%d fds=%zu got=%zd\n",
                layer, tensor_type, off, dm.stride, dm.shard_idx, shard_fds.size(), got);
        }
        return 0;
    }
    moe_drop_pagecache(fd, off, dm.stride);
    return (size_t) got;
}

size_t moe_ram_arena::read_expert_cached(int layer, const char * tensor_type, int expert, void * dst, size_t dst_cap) {
    if (disabled || expert < 0) {
        return 0;
    }
    const int tidx = tensor_type ? (strcmp(tensor_type, "gate_up") == 0 ? 0 :
                                    strcmp(tensor_type, "gate")   == 0 ? 1 :
                                    strcmp(tensor_type, "up")     == 0 ? 2 :
                                    strcmp(tensor_type, "down")   == 0 ? 3 : -1) : -1;
    if (tidx < 0) {
        return read_expert_direct(layer, tensor_type, expert, dst, dst_cap);
    }
    if (disk_lru_cap == 0) {
        if (const char * e = getenv("LLAMA_MOE_DISK_LRU_MIB")) {
            disk_lru_cap = (size_t) std::max(0, atoi(e)) << 20;
        } else {
            disk_lru_cap = 0; // default off: displaces page cache, measured net loss
        }
    }
    if (disk_lru_cap == 0) {
        return read_expert_direct(layer, tensor_type, expert, dst, dst_cap);
    }
    auto key = std::make_pair(layer, std::string(tensor_type ? tensor_type : ""));
    auto it = disk_meta.find(key);
    if (it == disk_meta.end()) {
        return read_expert_direct(layer, tensor_type, expert, dst, dst_cap);
    }
    const moe_disk_tensor & dm = it->second;
    // Same per-layer geometry guards as read_expert_direct: never memcpy a
    // layer's expert with a stride that is not this layer's, and never overrun
    // the caller's buffer.
    const size_t layer_bytes = layer_expert_bytes(layer, tensor_type);
    const int    layer_ne    = layer_n_expert(layer);
    if (dm.stride == 0 || (layer_bytes != 0 && dm.stride != layer_bytes) ||
        (layer_ne > 0 && expert >= layer_ne) || dm.stride > dst_cap) {
        return read_expert_direct(layer, tensor_type, expert, dst, dst_cap);
    }
    const int fd = (dm.shard_idx < shard_fds.size()) ? shard_fds[dm.shard_idx] : model_fd;
    if (fd < 0) {
        return 0;
    }
    const uint64_t k = ((uint64_t)(uint32_t) layer << 40) | ((uint64_t)(uint32_t) tidx << 32) | (uint64_t)(uint32_t) expert;
    const uint64_t now = ++disk_lru_clock;
    {
        std::lock_guard<std::mutex> lk(disk_lru_mu);
        auto lit = disk_lru.find(k);
        if (lit != disk_lru.end()) {
            lit->second.last = now;
            disk_lru_hits++;
            memcpy(dst, lit->second.buf->data(), dm.stride);
            return dm.stride;
        }
    }
    disk_lru_misses++;
    auto buf = std::make_shared<std::vector<uint8_t>>(dm.stride);
    const size_t off = dm.base_offset + (size_t) expert * dm.stride;
    ssize_t got = pread(fd, buf->data(), dm.stride, off);
    if (got != (ssize_t) dm.stride) {
        return 0;
    }
    memcpy(dst, buf->data(), dm.stride);
    {
        std::lock_guard<std::mutex> lk(disk_lru_mu);
        if (disk_lru_bytes + dm.stride > disk_lru_cap) {
            while (disk_lru_bytes + dm.stride > disk_lru_cap && !disk_lru.empty()) {
                uint64_t best_k = 0;
                uint64_t best_t = UINT64_MAX;
                for (const auto & kv : disk_lru) {
                    if (kv.second.last < best_t) {
                        best_t = kv.second.last;
                        best_k = kv.first;
                    }
                }
                disk_lru_bytes -= disk_lru[best_k].size;
                disk_lru.erase(best_k);
            }
        }
        disk_lru.emplace(k, disk_lru_ent{ buf, now, (size_t) dm.stride });
        disk_lru_bytes += dm.stride;
    }
    return (size_t) got;
}

void moe_ram_arena::warm_disk_from_profile(const char * profile_path, int n_expert_in, size_t budget_mib) {
    if (!profile_path || !*profile_path) {
        LLAMA_LOG_WARN("moe warm: bail no path\n");
        return;
    }
    if (disk_meta.empty()) {
        LLAMA_LOG_WARN("moe warm: bail disk_meta empty (%zu combined)\n", combined_buffers.size());
        return;
    }
    if (budget_mib == 0) {
        return;
    }
    if (getenv("LLAMA_MOE_NO_WARM") != nullptr) {
        return;
    }
    std::ifstream f(profile_path);
    if (!f) {
        return;
    }
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto jint = [&](const char * key, int64_t def) {
        const std::string k = std::string("\"") + key + "\"";
        const size_t pos = s.find(k);
        if (pos == std::string::npos) {
            return def;
        }
        const size_t colon = s.find(':', pos + k.size());
        if (colon == std::string::npos) {
            return def;
        }
        return (int64_t) strtoll(s.c_str() + colon + 1, nullptr, 10);
    };
    const int64_t nl = jint("n_layer", 0);
    const int64_t ne = jint("n_expert", 0);
    if (nl <= 0 || ne != (int64_t) n_expert_in) {
        LLAMA_LOG_WARN("moe warm: bail dims nl=%lld ne=%lld want %d\n", (long long) nl, (long long) ne, n_expert_in);
        return;
    }
    const size_t cpos = s.find("\"counts\"");
    if (cpos == std::string::npos) {
        return;
    }
    std::vector<uint32_t> counts((size_t) nl * (size_t) ne, 0);
    size_t idx = 0;
    for (size_t i = s.find_first_of("0123456789", cpos); i != std::string::npos && idx < counts.size();
         i = s.find_first_of("0123456789", i)) {
        counts[idx++] = (uint32_t) strtoul(s.c_str() + i, nullptr, 10);
        while (i < s.size() && isdigit((unsigned char) s[i])) {
            i++;
        }
    }
    if (idx != counts.size()) {
        LLAMA_LOG_WARN("moe warm: bail counts idx=%zu want %zu\n", idx, counts.size());
        return;
    }
    // rank (layer, expert) pairs by profile usage among disk-tier tensors
    struct warm_job { int fd; size_t off; size_t len; uint64_t c; };
    std::vector<warm_job> jobs;
    for (const auto & kv : disk_meta) {
        const int il = kv.first.first;
        if (il >= nl) {
            continue;
        }
        if (combined_buffers.count(kv.first) > 0) {
            continue; // RAM-tier: already resident
        }
        const moe_disk_tensor & dm = kv.second;
        const int fd = (dm.shard_idx < shard_fds.size()) ? shard_fds[dm.shard_idx] : model_fd;
        if (fd < 0) {
            continue;
        }
        for (int e = 0; e < n_expert_in; ++e) {
            const uint32_t c = counts[(size_t) il * (size_t) ne + (size_t) e];
            if (c > 0) {
                jobs.push_back({ fd, dm.base_offset + (size_t) e * dm.stride, dm.stride, c });
            }
        }
    }
    if (jobs.empty()) {
        LLAMA_LOG_WARN("moe warm: bail jobs empty (disk_meta %zu, combined %zu)\n", disk_meta.size(), combined_buffers.size());
        return;
    }
    std::sort(jobs.begin(), jobs.end(), [](const warm_job & a, const warm_job & b) { return a.c > b.c; });
    // Synchronous real reads, not fadvise: an async WILLNEED storm keeps
    // draining during serving and starves the critical-path preads (measured
    // 2.2x slowdown). At load time nothing else reads the drive, so blocking
    // here is free; afterwards the pages simply sit in the page cache.
    const size_t cap = budget_mib << 20;
    size_t used = 0;
    size_t n_warm = 0;
    const auto t_w0 = std::chrono::steady_clock::now();
    // keep only what fits the budget, then read it for real with a small pool
    // (single-threaded random preads leave the drive mostly idle)
    std::vector<warm_job> sel;
    for (const auto & j : jobs) {
        if (used + j.len > cap) {
            continue;
        }
        used += j.len;
        n_warm++;
        sel.push_back(j);
    }
    {
        const int nw = 8;
        std::atomic<size_t> next{0};
        std::vector<std::thread> ths;
        for (int w = 0; w < nw; ++w) {
            ths.emplace_back([&sel, &next, this]() {
                std::vector<uint8_t> buf(1 << 20);
                for (;;) {
                    const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= sel.size()) {
                        break;
                    }
                    const warm_job & j = sel[i];
                    size_t done = 0;
                    while (done < j.len) {
                        const size_t chunk = std::min(buf.size(), j.len - done);
                        const ssize_t got = pread(j.fd, buf.data(), chunk, (off_t) (j.off + done));
                        if (got <= 0) {
                            break;
                        }
                        done += (size_t) got;
                    }
                }
            });
        }
        for (auto & t : ths) {
            t.join();
        }
    }
    LLAMA_LOG_INFO("%s: MoE page-cache warm: %zu experts (%.1f MiB) read in %.1f s\n",
                   "moe_ram_arena", n_warm, used / 1024.0 / 1024.0,
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t_w0).count());
}

std::string llama_model_loader::ftype_name() const {
    return llama_ftype_name(ftype);
}

void llama_model_loader::print_info() const {
    LLAMA_LOG_INFO("%s: file format = %s\n", __func__, llama_file_version_name(fver));
    LLAMA_LOG_INFO("%s: file type   = %s\n", __func__, llama_ftype_name(ftype));
    if (n_bytes < GiB) {
        LLAMA_LOG_INFO("%s: file size   = %.2f MiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0,        n_bytes*8.0/n_elements);
    } else {
        LLAMA_LOG_INFO("%s: file size   = %.2f GiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0/1024.0, n_bytes*8.0/n_elements);
    }
}
