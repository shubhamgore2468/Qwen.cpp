#pragma once 
#include <chrono>
#include <iostream>
#include <iomanip>
#include<map>
#include<string>

struct ProfileStats {
  double total_ms = 0.0;
  size_t calls = 0;
};

struct Profiler{
  enum class Mode { Off, Collect, Print };
  inline static Mode mode = Mode::Print;
  
  inline static std::map<std::string, ProfileStats> stats;

  static void record(const std::string& name, double ms) {
    stats[name].total_ms += ms;
    stats[name].calls++;
  }

  static void reset() {
    stats.clear();
  }

  static void report(double forward_ms) {
    std::cout << std::fixed << std::setprecision(3);

    std::cout
      <<std::left<<std::setw(22) << "Operation"
      << std::setw(10) << "Calls"
      << std::setw(15) << "Total (ms)"
      << std::setw(15) << "Avg (ms)"
      << "Percentage\n";      

    for (const auto& [name, stat] : stats) {
      std::cout
        << std::setw(22) << name
        << std::setw(10) << stat.calls
        << std::setw(15) << stat.total_ms
        << std::setw(15) << stat.total_ms / stat.calls
        << (stat.total_ms / forward_ms) * 100
        << "%\n";
    }

    std::cout << "\nForward time " << forward_ms << " ms\n"; 
  }

};


struct ScopedTimer {
    using Clock = std::chrono::steady_clock;

    const char* name;
    Clock::time_point start;

    explicit ScopedTimer(const char* name)
        : name(name), start(Profiler::mode == Profiler::Mode::Off
                               ? Clock::time_point{} : Clock::now()) {}

    ~ScopedTimer() {
        if (Profiler::mode == Profiler::Mode::Off) return;
        auto end = Clock::now();

        double ms = std::chrono::duration<
            double, std::milli
        >(end - start).count();

        Profiler::record(name, ms);
    }
};
