#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <vector>

// Step 1: Standard Sorted Binary Search (Baseline)
inline int32_t binary_search_std(const std::vector<int32_t>& a, int32_t x) {
    size_t l = 0, r = a.size();
    while (l < r) {
        size_t m = l + ((r - l) >> 1);
        if (a[m] < x) {
            l = m + 1;
        } else {
            r = m;
        }
    }
    return (l < a.size()) ? a[l] : -1;
}

// Step 2: Eytzinger (BFS-order) Layout Construction
class EytzingerArray {
public:
    explicit EytzingerArray(const std::vector<int32_t>& sorted)
        : n_(sorted.size()), data_(sorted.size() + 1, 0) {
        size_t idx = 0;
        build(sorted, 1, idx);
    }

    inline int32_t lower_bound_branchless(int32_t x) const {
        size_t k = 1;
        while (k <= n_) {
            k = 2 * k + (data_[k] < x);
        }
        k >>= __builtin_ffsll(~k);
        return (k > 0) ? data_[k] : -1;
    }

    // Step 3: Branchless Eytzinger + Software Prefetching (4 levels ahead)
    inline int32_t lower_bound_prefetch(int32_t x) const {
        size_t k = 1;
        while (k <= n_) {
            __builtin_prefetch(data_.data() + k * 16);
            k = 2 * k + (data_[k] < x);
        }
        k >>= __builtin_ffsll(~k);
        return (k > 0) ? data_[k] : -1;
    }

private:
    size_t n_;
    std::vector<int32_t> data_;

    void build(const std::vector<int32_t>& sorted, size_t k, size_t& idx) {
        if (k <= n_) {
            build(sorted, 2 * k, idx);
            data_[k] = sorted[idx++];
            build(sorted, 2 * k + 1, idx);
        }
    }
};

void run_unit_tests() {
    std::vector<size_t> sizes = {0, 1, 2, 3, 7, 8, 15, 16, 17, 100, 1023, 1024, 4099};
    std::mt19937 rng(42);
    for (size_t n : sizes) {
        std::vector<int32_t> a(n);
        for (size_t i = 0; i < n; ++i) a[i] = static_cast<int32_t>(i * 3 + 5);
        EytzingerArray eyt(a);

        std::vector<int32_t> queries = {-10, 0, 4, 5, 6, static_cast<int32_t>(n * 3 + 5), 1000000};
        for (int q = 0; q < 200; ++q) {
            queries.push_back(static_cast<int32_t>(rng() % (n * 3 + 20)));
        }
        for (int32_t x : queries) {
            int32_t ref = binary_search_std(a, x);
            int32_t r1 = eyt.lower_bound_branchless(x);
            int32_t r2 = eyt.lower_bound_prefetch(x);
            assert(ref == r1 && "Mismatch in branchless Eytzinger");
            assert(ref == r2 && "Mismatch in prefetch Eytzinger");
        }
    }
    std::cout << "[PASS] All unit tests passed across 13 edge-case array sizes.\n\n";
}

template <typename Fn>
double bench_ns(Fn&& fn, const std::vector<int32_t>& queries, int64_t& sink) {
    auto t0 = std::chrono::steady_clock::now();
    int64_t acc = 0;
    for (int32_t q : queries) {
        acc += fn(q);
    }
    auto t1 = std::chrono::steady_clock::now();
    sink += acc;
    double elapsed_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    return elapsed_ns / static_cast<double>(queries.size());
}

int main() {
    run_unit_tests();

    constexpr size_t Q = 1'000'000;
    std::vector<size_t> bench_sizes = {4'096, 65'536, 1'048'576, 16'777'216};
    std::mt19937 rng(2026);
    int64_t sink = 0;

    std::cout << std::left
              << std::setw(14) << "Array Size"
              << std::setw(12) << "Footprint"
              << std::setw(14) << "Std BS (ns)"
              << std::setw(16) << "Eytzinger (ns)"
              << std::setw(18) << "Eytz+Prefetch(ns)"
              << "Speedup\n";
    std::cout << std::string(84, '-') << "\n";

    for (size_t n : bench_sizes) {
        std::vector<int32_t> sorted(n);
        for (size_t i = 0; i < n; ++i) sorted[i] = static_cast<int32_t>(i * 2);

        EytzingerArray eyt(sorted);

        std::vector<int32_t> queries(Q);
        std::uniform_int_distribution<int32_t> dist(0, static_cast<int32_t>(n * 2));
        for (size_t i = 0; i < Q; ++i) queries[i] = dist(rng);

        bench_ns([&](int32_t x) { return binary_search_std(sorted, x); }, queries, sink);

        double ns_std = bench_ns([&](int32_t x) { return binary_search_std(sorted, x); }, queries, sink);
        double ns_eyt = bench_ns([&](int32_t x) { return eyt.lower_bound_branchless(x); }, queries, sink);
        double ns_pre = bench_ns([&](int32_t x) { return eyt.lower_bound_prefetch(x); }, queries, sink);

        double mb = (static_cast<double>(n) * sizeof(int32_t)) / (1024.0 * 1024.0);
        std::ostringstream fp;
        if (mb < 1.0) fp << std::fixed << std::setprecision(0) << (mb * 1024.0) << " KB";
        else fp << std::fixed << std::setprecision(0) << mb << " MB";

        std::cout << std::left << std::setw(14) << n
                  << std::setw(12) << fp.str()
                  << std::fixed << std::setprecision(1)
                  << std::setw(14) << ns_std
                  << std::setw(16) << ns_eyt
                  << std::setw(18) << ns_pre
                  << std::setprecision(2) << (ns_std / ns_pre) << "x\n";
    }
    if (sink == 42) std::cerr << sink;
    return 0;
}
