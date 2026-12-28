#pragma once

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

// Bit-exact port of CPython's `random.Random(seed)` for the two calls the dataset tools
// need -- seeding with a non-negative integer and `shuffle()` -- so the C++ converter
// reproduces rubik_training's train/val split exactly (same seed -> same split).
// CPython: Modules/_randommodule.c (init_by_array, genrand_uint32, getrandbits) and
// Lib/random.py (_randbelow_with_getrandbits, shuffle).

namespace rubik {

class PythonRandom {
public:
    explicit PythonRandom(uint64_t seed) {
        // random.seed(int): key = abs(seed) split into 32-bit words, least significant first.
        std::vector<uint32_t> key;
        do {
            key.push_back(static_cast<uint32_t>(seed & 0xffffffffu));
            seed >>= 32;
        } while (seed);
        init_by_array(key);
    }

    uint32_t genrand_uint32() {
        static constexpr uint32_t kMag01[2] = {0x0u, 0x9908b0dfu};
        uint32_t y;
        if (mti_ >= kN) {
            int kk = 0;
            for (; kk < kN - kM; kk++) {
                y = (mt_[kk] & 0x80000000u) | (mt_[kk + 1] & 0x7fffffffu);
                mt_[kk] = mt_[kk + kM] ^ (y >> 1) ^ kMag01[y & 0x1u];
            }
            for (; kk < kN - 1; kk++) {
                y = (mt_[kk] & 0x80000000u) | (mt_[kk + 1] & 0x7fffffffu);
                mt_[kk] = mt_[kk + (kM - kN)] ^ (y >> 1) ^ kMag01[y & 0x1u];
            }
            y = (mt_[kN - 1] & 0x80000000u) | (mt_[0] & 0x7fffffffu);
            mt_[kN - 1] = mt_[kM - 1] ^ (y >> 1) ^ kMag01[y & 0x1u];
            mti_ = 0;
        }
        y = mt_[mti_++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }

    // random.getrandbits(k) for 1 <= k <= 32.
    uint32_t getrandbits(int k) { return genrand_uint32() >> (32 - k); }

    // random._randbelow_with_getrandbits(n), n >= 1.
    uint64_t randbelow(uint64_t n) {
        int k = 0;
        for (uint64_t t = n; t; t >>= 1) k++;  // n.bit_length()
        uint64_t r = getrandbits(k);
        while (r >= n) r = getrandbits(k);
        return r;
    }

    template <typename T>
    void shuffle(std::vector<T>& x) {
        for (size_t i = x.size(); i-- > 1;) {
            size_t j = static_cast<size_t>(randbelow(i + 1));
            std::swap(x[i], x[j]);
        }
    }

private:
    static constexpr int kN = 624, kM = 397;
    std::array<uint32_t, kN> mt_{};
    int mti_ = kN + 1;

    void init_genrand(uint32_t s) {
        mt_[0] = s;
        for (mti_ = 1; mti_ < kN; mti_++) {
            mt_[mti_] = 1812433253u * (mt_[mti_ - 1] ^ (mt_[mti_ - 1] >> 30)) + static_cast<uint32_t>(mti_);
        }
    }

    void init_by_array(const std::vector<uint32_t>& key) {
        init_genrand(19650218u);
        size_t i = 1, j = 0;
        size_t k = kN > key.size() ? kN : key.size();
        for (; k; k--) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1664525u)) + key[j] + static_cast<uint32_t>(j);
            i++;
            j++;
            if (i >= kN) {
                mt_[0] = mt_[kN - 1];
                i = 1;
            }
            if (j >= key.size()) j = 0;
        }
        for (k = kN - 1; k; k--) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1566083941u)) - static_cast<uint32_t>(i);
            i++;
            if (i >= kN) {
                mt_[0] = mt_[kN - 1];
                i = 1;
            }
        }
        mt_[0] = 0x80000000u;
    }
};

}  // namespace rubik
