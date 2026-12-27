#pragma once
// What every host study over the reviewed tracks shares (barcycle_study, bias_study, phase_study, pl_study,
// vote_study): which reviews are complete, and a loop over jobs that keeps every failure.

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "blinky_scoring/json.h"
#include "blinky_scoring/labels.h"

namespace study {

// The tracks whose human review is marked complete, sorted.
inline std::vector<std::string> completeReviews(const std::string& corpus) {
    const std::filesystem::path dir = std::filesystem::path(corpus) / blinky_scoring::HUMAN_DIR;
    if (!std::filesystem::is_directory(dir)) throw std::runtime_error("no human reviews at " + dir.string());
    const std::string suffix = ".drums.json";
    std::vector<std::string> out;
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
        const std::string n = e.path().filename().string();
        if (n.size() <= suffix.size() || n.compare(n.size() - suffix.size(), std::string::npos, suffix) != 0) continue;
        const blinky_scoring::json::Value v = blinky_scoring::json::parse_file(e.path());
        const blinky_scoring::json::Value* c = v.is_object() ? v.find("complete") : nullptr;
        if (c && c->is_bool() && c->as_bool()) out.push_back(n.substr(0, n.size() - suffix.size()));
    }
    std::sort(out.begin(), out.end());
    return out;
}

// Runs fn(i) for i in [0, n) on `jobs` threads; every failure is kept (its message, after name(i) if given), none stops
// the others. The failures, sorted.
inline std::vector<std::string> parallelFor(size_t n, unsigned jobs, const std::function<void(size_t)>& fn,
                                            const std::function<std::string(size_t)>& name = nullptr) {
    std::vector<std::string> errors;
    std::mutex mu;
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < std::min<size_t>(jobs, n); t++)
        pool.emplace_back([&] {
            for (size_t i; (i = next++) < n;) {
                try {
                    fn(i);
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> g(mu);
                    errors.push_back((name ? name(i) + ": " : std::string()) + e.what());
                }
            }
        });
    for (auto& t : pool) t.join();
    std::sort(errors.begin(), errors.end());
    return errors;
}

}  // namespace study
