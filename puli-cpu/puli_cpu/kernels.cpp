// CPU operations for Loyal Puli 30B. Store 128 ternary coefficients in 32 bytes.
// The input order is chosen to let AVX2 evaluate four groups with one load.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
template<class T> using Array = py::array_t<T, py::array::c_style>;
using F32 = Array<float>;
using Bytes = Array<uint8_t>;

void check(bool condition, const char * message) {
    if (!condition) throw std::invalid_argument(message);
}

struct Tables {
    uint8_t trits[256][8]{};
    alignas(32) __m256i gains[16];
    float scale[256];

    Tables() {
        for (int v = 0; v < 243; ++v) {
            int n = v;
            for (auto & digit : trits[v]) {
                digit = n % 3;
                n /= 3;
            }
        }
        // The four published gain multipliers times 50, exactly.
        constexpr int gain[] = {31, 43, 56, 74};
        for (int i = 0; i < 16; ++i) {
            gains[i] = _mm256_set_m128i(_mm_set1_epi8(gain[i>>2]), _mm_set1_epi8(gain[i&3]));
        }
        for (int i = 0; i < 256; ++i) scale[i] = std::exp2((i-128)/24.0f)/50;
    }
};
const Tables tables;

using I = __m256i;
inline I load(const void * p) { return _mm256_loadu_si256(static_cast<const I *>(p)); }

inline float sum(__m256 p) {
    auto x = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p,1));
    x = _mm_add_ps(x, _mm_movehl_ps(x,x));
    return _mm_cvtss_f32(_mm_add_ss(x, _mm_shuffle_ps(x,x,1)));
}

inline I pairs(I positive, I signed_x) {
    const auto products = _mm256_maddubs_epi16(positive, signed_x);
    return _mm256_madd_epi16(products, _mm256_set1_epi16(1));
}

inline I trit_dot(I weights, I x, unsigned code) {
    const auto t = _mm256_sub_epi8(_mm256_and_si256(weights, _mm256_set1_epi8(3)), _mm256_set1_epi8(1));
    return pairs(tables.gains[code&15], _mm256_sign_epi8(x,t));
}

inline I s8_dot(I weights, I x) {
    // -128 is allowed for weights. X is restricted to [-127,127].
    return pairs(_mm256_abs_epi8(weights), _mm256_sign_epi8(x,weights));
}

void rotate(float * x, int n) {
    const float d = 1.0f/std::sqrt(512.0f);
    for (int start = 0; start < n; start += 512) {
        float * block = x + start;
        for (int half = 1; half < 512; half *= 2) {
            for (int base = 0; base < 512; base += 2*half) {
                for (int j = 0; j < half; ++j) {
                    const float u = block[base+j], v = block[base+half+j];
                    block[base+j] = u+v;
                    block[base+half+j] = u-v;
                }
            }
        }
    }
    for (int i=0; i<n; ++i) x[i] *= d;
}

struct Input {
    std::vector<int8_t> codes;
    std::vector<float> scales;
    std::vector<float> offsets;

    Input(float * x, int width, int bits, bool keep_residual)
        : codes(width) {
        const int group = bits == 2 ? 128 : 64;
        for (int i = 0; i < width; i += group) {
            float peak = 0;
            for (int j=0; j<group; ++j) peak = std::max(peak, std::abs(x[i+j]));
            const float scale = peak/127;
            const float reciprocal = scale > 1e-35f ? 1/scale : 0;
            scales.push_back(scale);
            int total = 0;
            for (int j=0; j<group; ++j) {
                int q = std::clamp(int(std::nearbyint(x[i+j]*reciprocal)), -127, 127);
                const int dest = bits == 4 ? (j/2) + (j%2)*32 : j;
                codes[i+dest] = static_cast<int8_t>(q);
                if (keep_residual) x[i+j] -= q*scale;
                total += q;
            }
            if (bits == 4) offsets.push_back(7.5f*total);
        }
    }
};

struct Linear {
    int m, k, bits;
    // Keep references to the original arrays, including any read-only mappings.
    // The threads below only use raw pointers while the GIL is released.
    py::array code_array;
    Bytes factor_array, base3_scales;
    F32 diagonal_array, scale_array;
    const uint8_t * data = nullptr;
    const uint8_t * factors = nullptr;
    const uint8_t * compact_scales = nullptr;
    const float * diagonal;
    const float * scales;

    Linear(const F32 & diag, const F32 & ss, int format)
        : bits(format), diagonal_array(diag), scale_array(ss),
          diagonal(diag.data()), scales(ss.data()) {
        check((uintptr_t(diagonal) | uintptr_t(scales)) % alignof(float)==0, "Unaligned float array");
        check(diag.ndim()==1 && diag.size()>0 && diag.size()<=19968 && diag.size()%512==0, "Invalid diagonal");
        check(ss.ndim()==2 && ss.shape(0)>0 && ss.shape(0)<=202048, "Invalid scale matrix");
        k = static_cast<int>(diag.size());
        m = static_cast<int>(ss.shape(0));
        check(ss.shape(1)==(bits==2 ? 1 : k/64), "Inconsistent scale layout");
    }

    static Linear mapped(const Bytes & codes, const Bytes & groups,
                         const F32 & ref, const F32 & diag) {
        Linear out(diag, ref, 2);
        check(codes.ndim()==2 && codes.shape(0)==out.m && codes.shape(1)==out.k/4,
              "Invalid AVX2 code layout");
        check(groups.ndim()==3 && groups.shape(0)==out.m && groups.shape(1)==out.k/128 &&
              groups.shape(2)==4, "Invalid AVX2 group layout");
        out.code_array=codes;
        out.factor_array=groups;
        out.data=codes.data();
        out.factors=groups.data();
        return out;
    }

    static Linear ternary(const Bytes & packed, const Bytes & s, const Bytes & g,
                          const F32 & ref, const F32 & diag) {
        Linear out(diag, ref, 2);
        const int64_t count = int64_t(out.m)*out.k;
        check(count<=133000000LL && packed.ndim()==1 && packed.size()==(count+4)/5, "Invalid base-3 data");
        check(s.ndim()==2 && s.shape(0)==out.m && s.shape(1)==out.k/128, "Invalid trit scales");
        check(g.ndim()==2 && g.shape(0)==out.m && g.shape(1)==out.k/64, "Invalid trit gains");
        const auto src=packed.data(), gains=g.data(), scale=s.data();
        Bytes code_array({out.m, out.k/4});
        Bytes group_array({out.m, out.k/128, 4});
        auto * data=code_array.mutable_data();
        auto * factors=group_array.mutable_data();
        for (int64_t b=0; b<count/128; ++b) {
            factors[4*b] = gains[2*b];
            factors[4*b+1] = gains[2*b+1];
            factors[4*b+2] = scale[b];
            factors[4*b+3] = 0;
            const int64_t first = b*128;
            // Each byte represents five consecutive weights, including across rows.
            alignas(32) uint8_t tmp[136];
            const int64_t a = first/5;
            const int n = int((first%5+128+4)/5);
            for (int j=0; j<n; ++j) {
                uint8_t v=src[a+j];
                check(v<243, "Out-of-range base-3 byte");
                std::memcpy(tmp+5*j, tables.trits[v], 5);
            }
            const auto * base=tmp+(first%5);
            for (int j=0; j<32; ++j) {
                data[b*32+j] = base[j] | (base[j+32]<<2) | (base[j+64]<<4) | (base[j+96]<<6);
            }
        }
        return mapped(code_array, group_array, ref, diag);
    }

    // Keep the five-trits-per-byte representation in the original .st files.
    // The diagonal and one reference per row still use FP32.
    static Linear compact(const Bytes & packed, const Bytes & s, const Bytes & g,
                          const F32 & ref, const F32 & diag) {
        Linear out(diag, ref, 2);
        const int64_t count = int64_t(out.m)*out.k;
        check(count<=133000000LL && packed.ndim()==1 && packed.size()==(count+4)/5, "Invalid base-3 data");
        check(s.ndim()==2 && s.shape(0)==out.m && s.shape(1)==out.k/128, "Invalid trit scales");
        check(g.ndim()==2 && g.shape(0)==out.m && g.shape(1)==out.k/64, "Invalid trit gains");
        const auto * src = packed.data();
        check(std::all_of(src, src+packed.size(), [](uint8_t x) { return x < 243; }), "Out-of-range base-3 byte");
        out.code_array=packed;
        out.factor_array=g;
        out.base3_scales=s;
        out.data=src;
        out.factors=g.data();
        out.compact_scales=s.data();
        return out;
    }

    // One row of scratch per worker. A five-trit byte can straddle rows.
    // Overlapping 8-byte stores are safe with 16 extra bytes of padding.
    const uint8_t * expand_row(int i, uint8_t * buffer) const {
        const int64_t first = int64_t(i)*k;
        const int skip = int(first%5);
        const int n = (skip+k+4)/5;
        const auto * src = data+first/5;
        for (int j=0; j<n; ++j) std::memcpy(buffer+5*j, tables.trits[src[j]], 8);
        return buffer+skip;
    }

    static Linear quantized(const py::array & codes, const F32 & s, const F32 & diag) {
        const bool sign = codes.dtype().is(py::dtype::of<int8_t>());
        check(sign || codes.dtype().is(py::dtype::of<uint8_t>()), "Expected I8 or U8 codes");
        Linear out(diag, s, sign ? 8 : 4);
        check((codes.flags() & py::array::c_style) && codes.ndim()==2 &&
              codes.shape(0)==out.m && codes.shape(1)==(sign ? out.k : out.k/2), "Invalid quantized matrix");
        out.code_array=codes;
        out.data=static_cast<const uint8_t *>(codes.data());
        return out;
    }

    template<bool compact> float trit_row(int i, const Input & x, const uint8_t * row) const {
        const auto * q = compact ? row : data+int64_t(i)*(k/4);
        const auto * f = factors+int64_t(i)*(compact ? k/64 : k/32);
        auto acc = _mm256_setzero_ps();
        for (int j=0; j<k/128; ++j) {
            const auto * block = q+j*(compact ? 128 : 32);
            const auto w = load(block);
            const auto * a = x.codes.data()+j*128;
            const int off = j*(compact ? 2 : 4);
            const unsigned g = unsigned(f[off]) | (unsigned(f[off+1])<<8);
            const auto p = trit_dot(w, load(a), g);
            const auto r = trit_dot(compact ? load(block+32) : _mm256_srli_epi16(w,2), load(a+32), g>>4);
            const auto s = trit_dot(compact ? load(block+64) : _mm256_srli_epi16(w,4), load(a+64), g>>8);
            const auto t = trit_dot(compact ? load(block+96) : _mm256_srli_epi16(w,6), load(a+96), g>>12);
            const auto total = _mm256_add_epi32(_mm256_add_epi32(p,r), _mm256_add_epi32(s,t));
            const auto scale = compact ? compact_scales[int64_t(i)*(k/128)+j] : f[4*j+2];
            const auto d = _mm256_set1_ps(tables.scale[scale]*x.scales[j]);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(total), acc);
        }
        return sum(acc)*scales[i];
    }

    template<bool wide> float int_row(int i, const Input & x) const {
        const auto * w = data+int64_t(i)*(wide?k:k/2);
        const auto * s = scales+int64_t(i)*(k/64);
        auto acc = _mm256_setzero_ps();
        for (int j=0; j<k/64; ++j, w+=(wide?64:32)) {
            const auto a = load(x.codes.data()+j*64), b = load(x.codes.data()+j*64+32);
            const auto u = load(w);
            const auto mask = _mm256_set1_epi8(15);
            I product;
            if constexpr (wide) {
                product = _mm256_add_epi32(s8_dot(u,a), s8_dot(load(w+32),b));
            } else {
                const auto lo = _mm256_and_si256(u,mask);
                const auto hi = _mm256_and_si256(_mm256_srli_epi16(u,4),mask);
                product = _mm256_add_epi32(pairs(lo,a),pairs(hi,b));
            }
            auto values = _mm256_cvtepi32_ps(product);
            if constexpr (!wide) values = _mm256_sub_ps(values, _mm256_set1_ps(x.offsets[j]/8));
            acc = _mm256_fmadd_ps(values, _mm256_set1_ps(s[j]*x.scales[j]), acc);
        }
        return sum(acc);
    }

    F32 evaluate(const F32 & input, int threads, bool precise) const {
        check(input.ndim()==2 && input.shape(0)>=1 && input.shape(0)<=1024 &&
              input.shape(1)==k, "Expected a batch of 1 to 1024 rows with matching width");
        check(threads>=1 && threads<=128, "Invalid thread count");
        const int batch = static_cast<int>(input.shape(0));
        const int passes = precise ? 2 : 1;
        F32 result({batch,m});
        auto * y = result.mutable_data();
        const auto * src = input.data();
        py::gil_scoped_release release;
        std::vector<Input> acts;
        std::vector<float> v(k);
        acts.reserve(batch*passes);
        for (int j=0; j<batch; ++j) {
            for (int r=0; r<k; ++r) v[r]=src[j*k+r]*diagonal[r];
            rotate(v.data(),k);
            for (auto val : v) check(std::isfinite(val), "Nonfinite activation");
            acts.emplace_back(v.data(),k,bits,precise);
            if (precise) acts.emplace_back(v.data(),k,bits,false);
        }
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int i=0; i<m; ++i) {
            alignas(32) uint8_t tmp[19968+16];
            const auto * row = compact_scales ? expand_row(i,tmp) : nullptr;
            for (int j=0; j<batch; ++j) {
                float value=0;
                for (int a=j*passes; a<(j+1)*passes; ++a) {
                    if (row) value += trit_row<true>(i,acts[a],row);
                    else if (bits==2) value += trit_row<false>(i,acts[a],nullptr);
                    else if (bits==4) value += int_row<false>(i,acts[a]);
                    else value += int_row<true>(i,acts[a]);
                }
                y[j*m+i]=value;
            }
        }
        return result;
    }

    size_t bytes() const {
        return code_array.nbytes() + (bits==2 ? factor_array.nbytes() : 0)
             + diagonal_array.nbytes() + scale_array.nbytes() + (compact_scales ? base3_scales.nbytes() : 0);
    }

    py::dict arrays() const {
        check(!compact_scales, "Use the original files for compact weights");
        py::dict result;
        result["q"]=code_array;
        result["d"]=diagonal_array;
        result["s"]=scale_array;
        if (bits==2) result["f"]=factor_array;
        return result;
    }
};
} // namespace

PYBIND11_MODULE(_kernels, module) {
    py::class_<Linear>(module,"Linear")
        .def_static("ternary", &Linear::ternary, py::arg("codes").noconvert(), py::arg("scales").noconvert(),
                py::arg("gains").noconvert(), py::arg("reference").noconvert(), py::arg("diagonal").noconvert())
        .def_static("compact", &Linear::compact, py::arg("codes").noconvert(), py::arg("scales").noconvert(),
                py::arg("gains").noconvert(), py::arg("reference").noconvert(), py::arg("diagonal").noconvert())
        .def_static("quantized", &Linear::quantized, py::arg("codes").noconvert(),
                py::arg("scales").noconvert(), py::arg("diagonal").noconvert())
        .def_static("mapped", &Linear::mapped, py::arg("codes").noconvert(), py::arg("groups").noconvert(),
                py::arg("reference").noconvert(), py::arg("diagonal").noconvert())
        .def("arrays", &Linear::arrays)
        .def("evaluate", &Linear::evaluate, py::arg("input").noconvert(), py::arg("threads"), py::arg("precise"))
        .def_property_readonly("nbytes", &Linear::bytes);
    module.def("hadamard", [](F32 input) {
        check(input.ndim()==2 && input.shape(1)==6656 && input.shape(0)>0 && input.shape(0)<=1024, "Expected embedding rows");
        auto result = F32({input.shape(0),input.shape(1)});
        std::copy_n(input.data(), input.size(), result.mutable_data());
        rotate(result.mutable_data(), static_cast<int>(result.size()));
        return result;
    }, py::arg("input").noconvert());
}
