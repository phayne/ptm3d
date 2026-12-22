/**
 * @file run_timing.h
 * @brief Wall time, CPU time and peak resident memory per engine component,
 *        written as one JSON file.
 *
 * Enabled by setting the environment variable PTM_TIMING_JSON to the output
 * path, e.g. `PTM_TIMING_JSON=<path> ptm_thermal_sim --config ...`. Otherwise
 * every entry point returns after one test, nothing is printed and no file is
 * written. Timing must not change any result: a run with and without the
 * variable gives the same outputs.
 *
 * The record holds named intervals (accumulated over begin()/end() pairs or a
 * Scope), named counters, one record per coupling iteration, and marks (a
 * timeline of snapshots). Peak memory is ru_maxrss at a mark or at the end of
 * an interval, the high-water mark of the process so far, so the phase that
 * raises it is the first whose end value exceeds the previous one.
 */
#pragma once

#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace ptm {
namespace timing {

/// Process times and memory at one instant
struct Snapshot {
    double wall = 0.0;     // [s] since the registry was created, in practice the process start
    double cpu = 0.0;      // User plus system CPU time of the whole process [s]
    long long rss = 0;     // ru_maxrss [bytes]. macOS reports bytes and Linux KiB, converted here.
};

/// Totals of one named interval over all its calls [s], and peak memory at its last end [bytes]
struct Interval {
    double wall = 0.0, cpu = 0.0;
    long long rss_end = 0;
    long calls = 0;
};

/// Process-wide timing state, enabled when PTM_TIMING_JSON is set and not empty
struct Registry {
    bool enabled = false;
    std::string path;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    std::mutex mu;
    std::map<std::string, Interval> intervals;
    std::vector<std::string> interval_order;
    std::map<std::string, double> counters;
    std::vector<std::pair<std::string, Snapshot>> marks;
    std::vector<std::map<std::string, double>> iterations;
    std::map<std::string, Snapshot> open;   // Intervals begun and not yet ended
    bool written = false;

    Registry() {
        if (const char* p = std::getenv("PTM_TIMING_JSON")) {
            if (p[0] != '\0') { enabled = true; path = p; }
        }
    }
};

/// The registry, created on first use
inline Registry& reg() {
    static Registry r;
    return r;
}

/// True when timing is enabled
inline bool enabled() { return reg().enabled; }

/// Snapshot of wall time, CPU time and peak memory now
inline Snapshot now() {
    Snapshot s;
    s.wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - reg().t0).count();
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        s.cpu = ru.ru_utime.tv_sec + 1e-6 * ru.ru_utime.tv_usec
              + ru.ru_stime.tv_sec + 1e-6 * ru.ru_stime.tv_usec;
#ifdef __APPLE__
        s.rss = static_cast<long long>(ru.ru_maxrss);
#else
        s.rss = static_cast<long long>(ru.ru_maxrss) * 1024LL;
#endif
    }
    return s;
}

/// Append a named snapshot to the timeline
inline void mark(const std::string& name) {
    if (!enabled()) return;
    Snapshot s = now();
    std::lock_guard<std::mutex> g(reg().mu);
    reg().marks.emplace_back(name, s);
}

/// Start interval `name`
inline void begin(const std::string& name) {
    if (!enabled()) return;
    Snapshot s = now();
    std::lock_guard<std::mutex> g(reg().mu);
    reg().open[name] = s;
}

/// End interval `name` and add its time to the total. An end() with no begin() records nothing.
inline void end(const std::string& name) {
    if (!enabled()) return;
    Snapshot s = now();
    std::lock_guard<std::mutex> g(reg().mu);
    auto& r = reg();
    auto it = r.open.find(name);
    if (it == r.open.end()) return;   // end() without begin(): recorded as nothing
    auto ins = r.intervals.emplace(name, Interval{});
    if (ins.second) r.interval_order.push_back(name);
    Interval& iv = ins.first->second;
    iv.wall += s.wall - it->second.wall;
    iv.cpu += s.cpu - it->second.cpu;
    iv.rss_end = s.rss;
    ++iv.calls;
    r.open.erase(it);
}

/// Interval that begins on construction and ends on destruction, for scopes with several exits.
/// @note The calls inside are qualified as ptm::timing::begin and end. Unqualified calls on a
/// std::string resolve by argument-dependent lookup to std::begin and std::end, a better match
/// for a non-const lvalue, and the scope would then record nothing.
struct Scope {
    std::string name;
    explicit Scope(std::string n) : name(std::move(n)) { ptm::timing::begin(name); }
    ~Scope() { ptm::timing::end(name); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

/// Set counter `name` to value
inline void counter(const std::string& name, double value) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> g(reg().mu);
    reg().counters[name] = value;
}

/// Add value to counter `name`
inline void add(const std::string& name, double value) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> g(reg().mu);
    reg().counters[name] += value;
}

/// Append the record of one coupling iteration
inline void iteration(const std::map<std::string, double>& rec) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> g(reg().mu);
    reg().iterations.push_back(rec);
}

namespace detail {
/// s escaped for a JSON string. Control characters become spaces.
inline std::string esc(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (static_cast<unsigned char>(c) < 0x20) { o += ' '; }
        else o += c;
    }
    return o;
}
/// v with 9 significant digits
inline std::string num(double v) {
    char b[64];
    std::snprintf(b, sizeof(b), "%.9g", v);
    return b;
}
}  // namespace detail

/// Write the JSON file, once. Called at the end of a successful run. `extra` adds
/// string-valued run metadata from the caller. Later calls do nothing.
inline void write(const std::map<std::string, std::string>& extra = {}) {
    if (!enabled()) return;
    Snapshot fin = now();
    std::lock_guard<std::mutex> g(reg().mu);
    auto& r = reg();
    if (r.written) return;
    r.written = true;
    using detail::esc;
    using detail::num;
    std::ofstream f(r.path);
    if (!f) {
        std::fprintf(stderr, "[timing] WARNING: cannot write PTM_TIMING_JSON=%s\n", r.path.c_str());
        return;
    }
    f << "{\n  \"schema\": \"ptm.run_timing/1\",\n";
    for (const auto& kv : extra) f << "  \"" << esc(kv.first) << "\": \"" << esc(kv.second) << "\",\n";
    f << "  \"total\": {\"wall_s\": " << num(fin.wall) << ", \"cpu_s\": " << num(fin.cpu)
      << ", \"peak_rss_bytes\": " << fin.rss << "},\n";
    f << "  \"intervals\": {";
    bool first = true;
    for (const auto& name : r.interval_order) {
        const Interval& iv = r.intervals[name];
        f << (first ? "\n" : ",\n") << "    \"" << esc(name) << "\": {\"wall_s\": " << num(iv.wall)
          << ", \"cpu_s\": " << num(iv.cpu) << ", \"calls\": " << iv.calls
          << ", \"peak_rss_bytes_at_end\": " << iv.rss_end << "}";
        first = false;
    }
    f << "\n  },\n  \"unclosed_intervals\": [";
    first = true;
    for (const auto& kv : r.open) { f << (first ? "" : ", ") << "\"" << esc(kv.first) << "\""; first = false; }
    f << "],\n  \"counters\": {";
    first = true;
    for (const auto& kv : r.counters) {
        f << (first ? "\n" : ",\n") << "    \"" << esc(kv.first) << "\": " << num(kv.second);
        first = false;
    }
    f << "\n  },\n  \"coupling_iterations\": [";
    first = true;
    for (const auto& rec : r.iterations) {
        f << (first ? "\n    {" : ",\n    {");
        bool f2 = true;
        for (const auto& kv : rec) {
            f << (f2 ? "" : ", ") << "\"" << esc(kv.first) << "\": " << num(kv.second);
            f2 = false;
        }
        f << "}";
        first = false;
    }
    f << "\n  ],\n  \"marks\": [";
    first = true;
    for (const auto& m : r.marks) {
        f << (first ? "\n" : ",\n") << "    {\"name\": \"" << esc(m.first) << "\", \"wall_s\": "
          << num(m.second.wall) << ", \"cpu_s\": " << num(m.second.cpu)
          << ", \"peak_rss_bytes\": " << m.second.rss << "}";
        first = false;
    }
    f << "\n  ]\n}\n";
    std::fprintf(stderr, "[timing] wrote %s\n", r.path.c_str());
}

}  // namespace timing
}  // namespace ptm
