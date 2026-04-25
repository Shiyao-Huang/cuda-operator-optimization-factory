#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cuda_case::search {
namespace {

using Clock = std::chrono::steady_clock;

struct ParameterSpec {
  std::string name;
  std::vector<int> values;
};

struct KernelConfig {
  std::vector<int> indices;
};

struct EvaluationResult {
  double score = -std::numeric_limits<double>::infinity();
  double runtime_ms = std::numeric_limits<double>::infinity();
  double throughput = 0.0;
  double bandwidth_util = 0.0;
  double compute_util = 0.0;
  bool valid = false;
  std::string note;
};

struct SearchRecord {
  int iteration = 0;
  std::string strategy;
  KernelConfig config;
  EvaluationResult result;
};

struct SearchOptions {
  std::string strategy = "random";
  int max_trials = 128;
  double time_budget_seconds = 300.0;
  std::string checkpoint_path;
  int checkpoint_every = 8;
  bool resume = false;
  std::uint64_t random_seed = 20260425ull;
  int warmup_trials = 8;
  int candidate_pool_size = 64;
  int population_size = 20;
  int elite_size = 4;
  double mutation_rate = 0.25;
};

struct SearchSummary {
  std::string strategy;
  KernelConfig best_config;
  EvaluationResult best_result;
  std::vector<SearchRecord> history;
  double elapsed_seconds = 0.0;
  bool resumed = false;
};

class SearchSpace {
 public:
  explicit SearchSpace(std::vector<ParameterSpec> params) : params_(std::move(params)) {
    if (params_.empty()) {
      throw std::invalid_argument("SearchSpace must contain at least one parameter");
    }
    for (const auto& p : params_) {
      if (p.values.empty()) {
        throw std::invalid_argument("Each parameter must provide at least one candidate value");
      }
    }
  }

  const std::vector<ParameterSpec>& params() const { return params_; }

  std::size_t dims() const { return params_.size(); }

  std::size_t total_configs() const {
    std::size_t total = 1;
    for (const auto& p : params_) {
      total *= p.values.size();
    }
    return total;
  }

  KernelConfig first() const {
    KernelConfig cfg;
    cfg.indices.assign(params_.size(), 0);
    return cfg;
  }

  bool next(KernelConfig* cfg) const {
    for (int i = static_cast<int>(params_.size()) - 1; i >= 0; --i) {
      if (++cfg->indices[i] < static_cast<int>(params_[i].values.size())) {
        return true;
      }
      cfg->indices[i] = 0;
    }
    return false;
  }

  KernelConfig sample(std::mt19937_64* rng) const {
    KernelConfig cfg;
    cfg.indices.resize(params_.size());
    for (std::size_t i = 0; i < params_.size(); ++i) {
      std::uniform_int_distribution<int> dist(0, static_cast<int>(params_[i].values.size()) - 1);
      cfg.indices[i] = dist(*rng);
    }
    return cfg;
  }

  std::string signature(const KernelConfig& cfg) const {
    std::ostringstream oss;
    for (std::size_t i = 0; i < cfg.indices.size(); ++i) {
      if (i) oss << '|';
      oss << cfg.indices[i];
    }
    return oss.str();
  }

  std::string describe(const KernelConfig& cfg) const {
    std::ostringstream oss;
    for (std::size_t i = 0; i < cfg.indices.size(); ++i) {
      if (i) oss << ", ";
      oss << params_[i].name << '=' << params_[i].values[cfg.indices[i]];
    }
    return oss.str();
  }

  std::vector<double> features(const KernelConfig& cfg) const {
    std::vector<double> x;
    x.reserve(params_.size());
    for (std::size_t i = 0; i < params_.size(); ++i) {
      const auto& vals = params_[i].values;
      const double denom = std::max<std::size_t>(1, vals.size() - 1);
      x.push_back(static_cast<double>(cfg.indices[i]) / denom);
    }
    return x;
  }

  int value(const KernelConfig& cfg, const std::string& name) const {
    for (std::size_t i = 0; i < params_.size(); ++i) {
      if (params_[i].name == name) {
        return params_[i].values[cfg.indices[i]];
      }
    }
    throw std::invalid_argument("Unknown parameter: " + name);
  }

  KernelConfig crossover(const KernelConfig& a, const KernelConfig& b, std::mt19937_64* rng) const {
    KernelConfig child;
    child.indices.resize(params_.size());
    std::bernoulli_distribution coin(0.5);
    for (std::size_t i = 0; i < params_.size(); ++i) {
      child.indices[i] = coin(*rng) ? a.indices[i] : b.indices[i];
    }
    return child;
  }

  void mutate(KernelConfig* cfg, double mutation_rate, std::mt19937_64* rng) const {
    std::bernoulli_distribution mutate_coin(mutation_rate);
    for (std::size_t i = 0; i < params_.size(); ++i) {
      if (mutate_coin(*rng)) {
        std::uniform_int_distribution<int> dist(0, static_cast<int>(params_[i].values.size()) - 1);
        cfg->indices[i] = dist(*rng);
      }
    }
  }

 private:
  std::vector<ParameterSpec> params_;
};

using SearchObjective = std::function<EvaluationResult(const KernelConfig&, const SearchSpace&)>;

std::string Trim(std::string s) {
  auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
  s.erase(s.begin(), std::find_if(s.begin(), s.end(), [&](unsigned char c) { return !is_space(c); }));
  s.erase(std::find_if(s.rbegin(), s.rend(), [&](unsigned char c) { return !is_space(c); }).base(), s.end());
  return s;
}

std::vector<std::string> Split(const std::string& s, char delim) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, delim)) out.push_back(item);
  return out;
}

std::string Escape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '\n') out += ' ';
    else if (c == '\t') out += ' ';
    else out += c;
  }
  return out;
}

std::uint64_t StableHash(const std::string& s) {
  std::uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

class SearchEngine {
 public:
  SearchEngine(SearchSpace space, SearchObjective objective)
      : space_(std::move(space)), objective_(std::move(objective)) {}

  SearchSummary Run(const SearchOptions& options) {
    std::mt19937_64 rng(options.random_seed);
    SearchSummary summary;
    summary.strategy = options.strategy;

    std::unordered_map<std::string, EvaluationResult> cache;
    if (options.resume && !options.checkpoint_path.empty()) {
      summary.resumed = LoadCheckpoint(options, &summary.history, &cache, &summary.best_config,
                                       &summary.best_result);
    }

    const auto start = Clock::now();
    auto can_continue = [&](int trials_done) {
      const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
      return trials_done < options.max_trials && elapsed < options.time_budget_seconds;
    };

    auto evaluate_once = [&](const KernelConfig& cfg) -> EvaluationResult {
      const auto key = space_.signature(cfg);
      auto it = cache.find(key);
      if (it != cache.end()) return it->second;
      EvaluationResult result = objective_(cfg, space_);
      cache.emplace(key, result);
      return result;
    };

    auto record_eval = [&](const KernelConfig& cfg, const EvaluationResult& result, int iteration) {
      SearchRecord record;
      record.iteration = iteration;
      record.strategy = options.strategy;
      record.config = cfg;
      record.result = result;
      summary.history.push_back(record);
      if (!summary.best_result.valid || result.score > summary.best_result.score) {
        summary.best_config = cfg;
        summary.best_result = result;
      }
      if (!options.checkpoint_path.empty() &&
          static_cast<int>(summary.history.size()) % std::max(1, options.checkpoint_every) == 0) {
        SaveCheckpoint(options, summary);
      }
    };

    int trials_done = static_cast<int>(summary.history.size());

    if (options.strategy == "grid") {
      RunGrid(options, &trials_done, can_continue, evaluate_once, record_eval, cache);
    } else if (options.strategy == "random") {
      RunRandom(options, &rng, &trials_done, can_continue, evaluate_once, record_eval, cache);
    } else if (options.strategy == "bayes") {
      RunBayes(options, &rng, &trials_done, can_continue, evaluate_once, record_eval, cache, &summary);
    } else if (options.strategy == "evolution") {
      RunEvolution(options, &rng, &trials_done, can_continue, evaluate_once, record_eval, cache, &summary);
    } else {
      throw std::invalid_argument("Unknown strategy: " + options.strategy);
    }

    summary.elapsed_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    if (!options.checkpoint_path.empty()) SaveCheckpoint(options, summary);
    return summary;
  }

 private:
  template <class ContinueFn, class EvalFn, class RecordFn>
  void RunGrid(const SearchOptions&, int* trials_done, ContinueFn&& can_continue,
               EvalFn&& evaluate_once, RecordFn&& record_eval,
               const std::unordered_map<std::string, EvaluationResult>& cache) {
    KernelConfig cfg = space_.first();
    bool has_next = true;
    while (has_next && can_continue(*trials_done)) {
      const auto key = space_.signature(cfg);
      if (cache.find(key) == cache.end()) {
        record_eval(cfg, evaluate_once(cfg), *trials_done);
        ++(*trials_done);
      }
      has_next = space_.next(&cfg);
    }
  }

  template <class ContinueFn, class EvalFn, class RecordFn>
  void RunRandom(const SearchOptions&, std::mt19937_64* rng, int* trials_done,
                 ContinueFn&& can_continue, EvalFn&& evaluate_once,
                 RecordFn&& record_eval,
                 const std::unordered_map<std::string, EvaluationResult>& cache) {
    std::unordered_set<std::string> visited;
    for (const auto& [k, _] : cache) visited.insert(k);
    while (can_continue(*trials_done) && visited.size() < space_.total_configs()) {
      KernelConfig cfg = space_.sample(rng);
      std::string key = space_.signature(cfg);
      if (!visited.insert(key).second) continue;
      record_eval(cfg, evaluate_once(cfg), *trials_done);
      ++(*trials_done);
    }
  }

  double DistanceSq(const std::vector<double>& a, const std::vector<double>& b) const {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      double d = a[i] - b[i];
      sum += d * d;
    }
    return sum;
  }

  std::pair<double, double> PredictScore(const KernelConfig& candidate,
                                         const std::vector<SearchRecord>& history) const {
    if (history.empty()) return {0.0, 1.0};
    const std::vector<double> x = space_.features(candidate);
    double weighted_sum = 0.0;
    double total_weight = 0.0;
    constexpr double length_scale = 0.35;
    for (const auto& rec : history) {
      const std::vector<double> xi = space_.features(rec.config);
      const double dist_sq = DistanceSq(x, xi);
      const double w = std::exp(-dist_sq / (2.0 * length_scale * length_scale));
      weighted_sum += w * rec.result.score;
      total_weight += w;
    }
    double mean = total_weight > 1e-9 ? weighted_sum / total_weight : 0.0;
    double sigma = 1.0 / std::sqrt(1.0 + total_weight);
    return {mean, sigma};
  }

  template <class ContinueFn, class EvalFn, class RecordFn>
  void RunBayes(const SearchOptions& options, std::mt19937_64* rng, int* trials_done,
                ContinueFn&& can_continue, EvalFn&& evaluate_once,
                RecordFn&& record_eval,
                const std::unordered_map<std::string, EvaluationResult>& cache,
                SearchSummary* summary) {
    std::unordered_set<std::string> visited;
    for (const auto& [k, _] : cache) visited.insert(k);

    while (can_continue(*trials_done) &&
           *trials_done < std::min(options.max_trials, options.warmup_trials) &&
           visited.size() < space_.total_configs()) {
      KernelConfig cfg = space_.sample(rng);
      std::string key = space_.signature(cfg);
      if (!visited.insert(key).second) continue;
      record_eval(cfg, evaluate_once(cfg), *trials_done);
      ++(*trials_done);
    }

    while (can_continue(*trials_done) && visited.size() < space_.total_configs()) {
      std::optional<KernelConfig> best_candidate;
      double best_acquisition = -std::numeric_limits<double>::infinity();
      const int pool = std::min<int>(options.candidate_pool_size,
                                     static_cast<int>(space_.total_configs() - visited.size()));
      for (int i = 0; i < pool * 4; ++i) {
        KernelConfig cfg = space_.sample(rng);
        std::string key = space_.signature(cfg);
        if (visited.count(key)) continue;
        auto [mean, sigma] = PredictScore(cfg, summary->history);
        double beta = 1.25 + 0.1 * std::log(2.0 + *trials_done);
        double acquisition = mean + beta * sigma;
        if (acquisition > best_acquisition) {
          best_acquisition = acquisition;
          best_candidate = cfg;
        }
      }
      if (!best_candidate.has_value()) {
        break;
      }
      visited.insert(space_.signature(*best_candidate));
      record_eval(*best_candidate, evaluate_once(*best_candidate), *trials_done);
      ++(*trials_done);
    }
  }

  template <class ContinueFn, class EvalFn, class RecordFn>
  void RunEvolution(const SearchOptions& options, std::mt19937_64* rng, int* trials_done,
                    ContinueFn&& can_continue, EvalFn&& evaluate_once,
                    RecordFn&& record_eval,
                    const std::unordered_map<std::string, EvaluationResult>& cache,
                    SearchSummary*) {
    std::unordered_set<std::string> visited;
    for (const auto& [k, _] : cache) visited.insert(k);

    struct Individual {
      KernelConfig config;
      EvaluationResult result;
    };
    std::vector<Individual> population;

    auto try_add = [&](const KernelConfig& cfg) {
      std::string key = space_.signature(cfg);
      if (!visited.insert(key).second) return false;
      EvaluationResult result = evaluate_once(cfg);
      record_eval(cfg, result, *trials_done);
      ++(*trials_done);
      population.push_back({cfg, result});
      return true;
    };

    while (population.size() < static_cast<std::size_t>(options.population_size) &&
           can_continue(*trials_done) && visited.size() < space_.total_configs()) {
      try_add(space_.sample(rng));
    }

    auto sort_population = [&]() {
      std::sort(population.begin(), population.end(), [](const Individual& a, const Individual& b) {
        return a.result.score > b.result.score;
      });
      if (population.size() > static_cast<std::size_t>(options.population_size)) {
        population.resize(options.population_size);
      }
    };
    sort_population();

    auto tournament = [&](int k) -> const KernelConfig& {
      std::uniform_int_distribution<int> dist(0, static_cast<int>(population.size()) - 1);
      int best = dist(*rng);
      for (int i = 1; i < k; ++i) {
        int cur = dist(*rng);
        if (population[cur].result.score > population[best].result.score) best = cur;
      }
      return population[best].config;
    };

    while (can_continue(*trials_done) && visited.size() < space_.total_configs() && !population.empty()) {
      sort_population();
      std::vector<Individual> next_population;
      for (int i = 0; i < std::min<int>(options.elite_size, static_cast<int>(population.size())); ++i) {
        next_population.push_back(population[i]);
      }
      while (next_population.size() < static_cast<std::size_t>(options.population_size) &&
             can_continue(*trials_done) && visited.size() < space_.total_configs()) {
        const KernelConfig& p1 = tournament(3);
        const KernelConfig& p2 = tournament(3);
        KernelConfig child = space_.crossover(p1, p2, rng);
        space_.mutate(&child, options.mutation_rate, rng);
        std::string key = space_.signature(child);
        if (!visited.insert(key).second) continue;
        EvaluationResult result = evaluate_once(child);
        record_eval(child, result, *trials_done);
        ++(*trials_done);
        next_population.push_back({child, result});
      }
      population = std::move(next_population);
    }
  }

  bool LoadCheckpoint(const SearchOptions& options,
                      std::vector<SearchRecord>* history,
                      std::unordered_map<std::string, EvaluationResult>* cache,
                      KernelConfig* best_config,
                      EvaluationResult* best_result) {
    if (options.checkpoint_path.empty() || !std::filesystem::exists(options.checkpoint_path)) return false;

    std::ifstream fin(options.checkpoint_path);
    if (!fin) return false;

    std::string line;
    while (std::getline(fin, line)) {
      line = Trim(line);
      if (line.empty() || line.rfind("#", 0) == 0) continue;
      auto parts = Split(line, '\t');
      if (parts.empty()) continue;
      if (parts[0] != "record" || parts.size() < 10) continue;

      SearchRecord rec;
      rec.iteration = std::stoi(parts[1]);
      rec.strategy = parts[2];
      rec.config.indices.clear();
      for (const auto& token : Split(parts[3], ',')) {
        if (!token.empty()) rec.config.indices.push_back(std::stoi(token));
      }
      rec.result.score = std::stod(parts[4]);
      rec.result.runtime_ms = std::stod(parts[5]);
      rec.result.throughput = std::stod(parts[6]);
      rec.result.bandwidth_util = std::stod(parts[7]);
      rec.result.compute_util = std::stod(parts[8]);
      rec.result.valid = (parts[9] == "1");
      if (parts.size() > 10) rec.result.note = parts[10];
      history->push_back(rec);
      (*cache)[space_.signature(rec.config)] = rec.result;
      if (!best_result->valid || rec.result.score > best_result->score) {
        *best_result = rec.result;
        *best_config = rec.config;
      }
    }
    return !history->empty();
  }

  void SaveCheckpoint(const SearchOptions& options, const SearchSummary& summary) {
    if (options.checkpoint_path.empty()) return;
    const auto parent = std::filesystem::path(options.checkpoint_path).parent_path();
    if (!parent.empty()) {
      std::filesystem::create_directories(parent);
    }
    std::ofstream fout(options.checkpoint_path, std::ios::trunc);
    fout << "# cudaCase search checkpoint\n";
    fout << "# strategy=" << summary.strategy << "\n";
    fout << std::setprecision(10);
    for (const auto& rec : summary.history) {
      fout << "record\t" << rec.iteration << '\t' << rec.strategy << '\t';
      for (std::size_t i = 0; i < rec.config.indices.size(); ++i) {
        if (i) fout << ',';
        fout << rec.config.indices[i];
      }
      fout << '\t' << rec.result.score
           << '\t' << rec.result.runtime_ms
           << '\t' << rec.result.throughput
           << '\t' << rec.result.bandwidth_util
           << '\t' << rec.result.compute_util
           << '\t' << (rec.result.valid ? 1 : 0)
           << '\t' << Escape(rec.result.note)
           << '\n';
    }
  }

  SearchSpace space_;
  SearchObjective objective_;
};

struct CliArgs {
  SearchOptions options;
  std::string mode = "auto";
  bool strategy_explicit = false;
};

CliArgs ParseArgs(int argc, char** argv) {
  CliArgs args;
  for (int i = 1; i < argc; ++i) {
    std::string flag = argv[i];
    auto need_value = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + name);
      return argv[++i];
    };
    if (flag == "--strategy") {
      args.options.strategy = need_value(flag);
      args.strategy_explicit = true;
    }
    else if (flag == "--mode") args.mode = need_value(flag);
    else if (flag == "--max-trials") args.options.max_trials = std::stoi(need_value(flag));
    else if (flag == "--time-budget") args.options.time_budget_seconds = std::stod(need_value(flag));
    else if (flag == "--checkpoint") args.options.checkpoint_path = need_value(flag);
    else if (flag == "--checkpoint-every") args.options.checkpoint_every = std::stoi(need_value(flag));
    else if (flag == "--resume") args.options.resume = true;
    else if (flag == "--seed") args.options.random_seed = static_cast<std::uint64_t>(std::stoull(need_value(flag)));
    else if (flag == "--warmup-trials") args.options.warmup_trials = std::stoi(need_value(flag));
    else if (flag == "--candidate-pool") args.options.candidate_pool_size = std::stoi(need_value(flag));
    else if (flag == "--population") args.options.population_size = std::stoi(need_value(flag));
    else if (flag == "--elite") args.options.elite_size = std::stoi(need_value(flag));
    else if (flag == "--mutation") args.options.mutation_rate = std::stod(need_value(flag));
    else if (flag == "--help") {
      std::cout << "Usage: search_engine [--strategy grid|random|bayes|evolution] [--mode demo|all]\\n"
                   "                    [--max-trials N] [--time-budget SEC] [--checkpoint path] [--resume]\\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown flag: " + flag);
    }
  }
  return args;
}

SearchSpace BuildDemoSearchSpace() {
  return SearchSpace({
      {"tile_m", {64, 128, 256}},
      {"tile_n", {64, 128, 256}},
      {"num_stages", {2, 3, 4, 5}},
      {"num_warps", {4, 8}},
      {"vector_bytes", {8, 16}},
      {"split_k", {1, 2, 4}},
  });
}

EvaluationResult DemoObjective(const KernelConfig& cfg, const SearchSpace& space) {
  const double tile_m = static_cast<double>(space.value(cfg, "tile_m"));
  const double tile_n = static_cast<double>(space.value(cfg, "tile_n"));
  const double stages = static_cast<double>(space.value(cfg, "num_stages"));
  const double warps = static_cast<double>(space.value(cfg, "num_warps"));
  const double vector_bytes = static_cast<double>(space.value(cfg, "vector_bytes"));
  const double split_k = static_cast<double>(space.value(cfg, "split_k"));

  EvaluationResult result;

  const double tile_area = tile_m * tile_n;
  const double smem_pressure = tile_area * stages / 1024.0;
  const double thread_pressure = warps * 32.0;

  if (thread_pressure > 256.0 || smem_pressure > 320.0) {
    result.valid = false;
    result.score = -1e9 - smem_pressure;
    result.note = "资源超限：共享内存或线程块压力过高";
    return result;
  }

  const double tensor_alignment_bonus = ((static_cast<int>(tile_m) % 128 == 0) &&
                                         (static_cast<int>(tile_n) % 128 == 0))
                                            ? 1.10
                                            : 0.97;
  const double stage_gain = 1.0 + 0.075 * std::min(3.0, stages - 2.0);
  const double vector_gain = 1.0 + 0.10 * ((vector_bytes / 8.0) - 1.0);
  const double warp_gain = (warps == 8.0) ? 1.08 : 0.98;
  const double splitk_gain = (split_k == 2.0) ? 1.03 : ((split_k == 4.0) ? 0.96 : 1.0);

  const double occupancy_penalty = 1.0 - std::max(0.0, (smem_pressure - 200.0) / 250.0);
  const double register_penalty = 1.0 - 0.03 * std::max(0.0, stages - 4.0) -
                                  0.02 * std::max(0.0, warps - 6.0);

  const double compute_util = std::clamp(0.48 * tensor_alignment_bonus * stage_gain * warp_gain * register_penalty,
                                         0.05, 0.97);
  const double bandwidth_util = std::clamp(0.52 * vector_gain * splitk_gain * occupancy_penalty,
                                           0.08, 0.96);

  const double effective_tflops = 989.0 * compute_util;
  const double effective_bandwidth = 3350.0 * bandwidth_util;
  const double ops = 2.0 * 4096.0 * 4096.0 * 4096.0;
  const double bytes = (4096.0 * 4096.0 * 2.0 + 4096.0 * 4096.0) * 2.0;
  const double runtime_compute_ms = ops / (effective_tflops * 1e12) * 1e3;
  const double runtime_memory_ms = bytes / (effective_bandwidth * 1e9) * 1e3;
  const double deterministic_jitter = (StableHash(space.signature(cfg)) % 1000) / 1000.0;
  result.runtime_ms = std::max(runtime_compute_ms, runtime_memory_ms) * (0.985 + deterministic_jitter * 0.03);
  result.compute_util = compute_util;
  result.bandwidth_util = bandwidth_util;
  result.throughput = ops / (result.runtime_ms / 1e3) / 1e12;
  result.score = result.throughput + 60.0 * bandwidth_util + 60.0 * compute_util;
  result.valid = true;
  result.note = (runtime_compute_ms >= runtime_memory_ms) ? "compute-bound" : "memory-bound";
  return result;
}

void PrintSummary(const SearchSummary& summary, const SearchSpace& space) {
  std::cout << "\n=== Strategy: " << summary.strategy << " ===\n";
  std::cout << "Trials: " << summary.history.size()
            << ", Elapsed: " << std::fixed << std::setprecision(3) << summary.elapsed_seconds << " s\n";
  if (!summary.best_result.valid) {
    std::cout << "No valid candidate found.\n";
    return;
  }
  std::cout << "Best Config: " << space.describe(summary.best_config) << "\n"
            << "  score          = " << summary.best_result.score << "\n"
            << "  runtime_ms     = " << summary.best_result.runtime_ms << "\n"
            << "  throughput(TF) = " << summary.best_result.throughput << "\n"
            << "  bw_util        = " << summary.best_result.bandwidth_util * 100.0 << "%\n"
            << "  compute_util   = " << summary.best_result.compute_util * 100.0 << "%\n"
            << "  note           = " << summary.best_result.note << "\n";
}

void PrintHistoryTsv(const SearchSummary& summary, const SearchSpace& space) {
  std::cout << "iteration\tstrategy\tscore\truntime_ms\tthroughput\tbw_util\tcompute_util\tconfig\tnote\n";
  for (const auto& rec : summary.history) {
    std::cout << rec.iteration << '\t' << rec.strategy << '\t'
              << rec.result.score << '\t' << rec.result.runtime_ms << '\t'
              << rec.result.throughput << '\t' << rec.result.bandwidth_util << '\t'
              << rec.result.compute_util << '\t' << space.describe(rec.config) << '\t'
              << rec.result.note << '\n';
  }
}

}  // namespace
}  // namespace cuda_case::search

int main(int argc, char** argv) {
  using namespace cuda_case::search;
  try {
    CliArgs cli = ParseArgs(argc, argv);
    SearchSpace space = BuildDemoSearchSpace();
    SearchEngine engine(space, DemoObjective);

    const bool run_all = (cli.mode == "all") || (cli.mode == "auto" && !cli.strategy_explicit);
    const std::vector<std::string> strategies =
        run_all ? std::vector<std::string>{"grid", "random", "bayes", "evolution"}
                : std::vector<std::string>{cli.options.strategy};

    for (const auto& strategy : strategies) {
      SearchOptions options = cli.options;
      options.strategy = strategy;
      if (options.checkpoint_path.empty()) {
        options.checkpoint_path = "reports/search/" + strategy + ".ckpt.tsv";
      } else if (run_all) {
        std::filesystem::path p(options.checkpoint_path);
        std::string stem = p.stem().string();
        std::string ext = p.extension().string();
        if (ext.empty()) ext = ".tsv";
        options.checkpoint_path = (p.parent_path() / (stem + "_" + strategy + ext)).string();
      }
      SearchSummary summary = engine.Run(options);
      PrintSummary(summary, space);
      PrintHistoryTsv(summary, space);
    }
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "search_engine failed: " << ex.what() << '\n';
    return 1;
  }
}
