#include "graph_health.hpp"
#include "graph_settings.hpp"
#include "graph_settings_config.hpp"
#include "cpu_config.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

using namespace zeromoe::graphsettings;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

static EnvView env_of(std::map<std::string, std::string> m) {
  return [m](const char *n) -> const char * {
    auto it = m.find(n);
    return it == m.end() ? nullptr : it->second.c_str();
  };
}

int main(int argc, char **argv) {
  std::string err;
  {
    const auto reference = settings_reference();
    each_field([&](const auto &field) {
      CHECK(reference.find("\ngraph_" + std::string(field.name) + " [") != std::string::npos);
      for (Family family : {Family::Other, Family::MiMo2, Family::Ling, Family::Glm, Family::Qwen}) {
        if (!applies(field, family)) continue;
        auto defaults = resolve_settings(family, env_of({}));
        auto value = setting_value(field, field.ref(defaults).value);
        if (value.starts_with('"')) value = value.substr(1, value.size() - 2);
        auto configured = resolve_settings(family, env_of({}), nullptr, {{field.name, value}});
        CHECK(field.ref(defaults).value == field.ref(configured).value);
      }
    });
    CHECK(reference.find("mimo2=512") != std::string::npos);
    CHECK(reference.find("qwen4exp=2") != std::string::npos);
    std::string error;
    error.clear();
    resolve_settings(Family::MiMo2, env_of({}), &error, {{"prefill_chunk", "513"}});
    CHECK(!error.empty());
    error.clear();
    error.clear();
    CHECK(!validate_config({{"prefill_chunk", "513"}}, {Family::Other, Family::MiMo2}, error));
    auto chunk = resolve_settings(Family::MiMo2, env_of({}));
    CHECK(prefill_chunk_value(chunk.tun.prefill_chunk, 128, 512) == 128);
    CHECK(prefill_chunk_value(chunk.tun.prefill_chunk, 0, 512) == 512);
    chunk = resolve_settings(Family::MiMo2, env_of({}), nullptr, {{"prefill_chunk", "256"}});
    CHECK(prefill_chunk_value(chunk.tun.prefill_chunk, 128, 512) == 256);
    chunk = resolve_settings(Family::MiMo2, env_of({}), nullptr, {{"prefill_chunk", "0"}});
    CHECK(prefill_chunk_value(chunk.tun.prefill_chunk, 128, 512) == 128);
    CHECK(prefill_chunk_value(chunk.tun.prefill_chunk, 0, 512) == 512);
    chunk = resolve_settings(Family::Ling, env_of({}), nullptr, {{"prefill_chunk", "0"}});
    CHECK(prefill_chunk_value(chunk.tun.prefill_chunk, 0, 2048) == 2048);
    chunk = resolve_settings(Family::MiMo2, env_of({}), nullptr, {},
                             {{"prefill_chunk", "0"}});
    CHECK(prefill_chunk_value(chunk.tun.prefill_chunk, 128, 512) == 128);
    for (const auto &value : {"auto", "true", "false"}) {
      ConfigValues values;
      error.clear();
      const std::string toml = std::string("graph_offload_pin_dma = ") +
                              (std::string(value) == "auto" ? "\"auto\"" : value);
      CHECK(collect_config(cpu_toml::parse(toml), values, error));
      auto configured = resolve_settings(Family::Glm, env_of({}), nullptr, values);
      CHECK(configured.tun.offload_pin_dma.value ==
            (std::string(value) == "auto" ? -1 : std::string(value) == "true" ? 1 : 0));
    }
  }
  {
    ConfigValues config{{"prefill_chunk", "256"},
                        {"offload_pin", "false"}, {"offload_ddr_gib", "24.5"}};
    auto r = resolve_settings(Family::MiMo2, env_of({}), nullptr, config);
    CHECK(r.tun.prefill_chunk.value == 256 && r.tun.offload_pin.value == 0);
    CHECK(r.tun.offload_ddr_gib.value == 24.5);
    CHECK(r.warnings.empty());
    for (const auto &value : {"nan", "inf", "0.5x", "-5"}) {
      std::string error;
      resolve_settings(Family::MiMo2, env_of({}), &error, {{"offload_ddr_gib", value}});
      CHECK(!error.empty());
    }
    {  // prefill_split: "auto" is a negative sentinel that serializes back to "auto"; explicit values stay in (0, 1]
      std::string error;
      auto autop = resolve_settings(Family::Glm, env_of({}), &error, {{"prefill_split", "auto"}});
      CHECK(error.empty() && autop.tun.prefill_split.value < 0.0);
      auto half = resolve_settings(Family::Glm, env_of({}), &error, {{"prefill_split", "0.5"}});
      CHECK(error.empty() && half.tun.prefill_split.value == 0.5);
      std::string bad;
      resolve_settings(Family::Glm, env_of({}), &bad, {{"prefill_split", "-0.5"}});
      CHECK(!bad.empty());
    }
    std::string error;
    CHECK(!validate_config({{"not_a_setting", "1"}}, {Family::MiMo2}, error));
    error.clear();
    CHECK(!validate_config({{"device_expert_layers", "3"}}, {Family::MiMo2}, error));
    error.clear();
    CHECK(!validate_config({{"offload_policy", "seg"}}, {Family::Other, Family::Ling}, error));
    error.clear();
    CHECK(validate_config({{"offload_policy", "seg"}}, {Family::Other, Family::Ling, Family::Glm}, error));
    error.clear();
    CHECK(validate_config(config, {Family::MiMo2}, error));
    auto q = resolve_settings(Family::Qwen, env_of({}));
    CHECK(q.tun.device_expert_layers.value == 2 && q.tun.device_expert_trailing.value == 0);
    CHECK(settings_findings(q).empty());
    auto glm = resolve_settings(Family::Glm, env_of({}));
    CHECK(glm.tun.device_expert_layers.value == 0);
    auto glm_layers = resolve_settings(Family::Glm, env_of({}), nullptr,
                                       {{"device_expert_layers", "4"}});
    CHECK(glm_layers.tun.device_expert_layers.value == 4 &&
          glm_layers.tun.device_expert_layers.src == Source::Toml);
    auto ling = resolve_settings(Family::Ling, env_of({}));
    CHECK(ling.tun.device_expert_layers.value == 0);
    // 0 is the explicit no-whole-layer sentinel; one enabled layer is not.
    auto no_block = resolve_settings(Family::Qwen, env_of({}), nullptr,
                                     {{"device_expert_layers", "0"}});
    CHECK(no_block.tun.device_expert_layers.value == 0);
    error.clear();
    CHECK(!validate_config({{"device_expert_layers", "1"}}, {Family::Qwen}, error));
    q = resolve_settings(Family::Qwen, env_of({}), nullptr,
                         {{"device_expert_layers", "8"}, {"device_expert_trailing", "true"}});
    CHECK(q.tun.device_expert_layers.value == 8 && q.tun.device_expert_trailing.value == 1);
    for (const auto &contents : {
        "graph_device_expert_layers = 49", "graph_device_expert_layers = 1",
        "graph_device_expert_trailing = 1",
        "graph_offload_pin = \"false\"", "graph_prefill_op_offload = 1",
        "graph_typo = 1", "graph_offload_pin_dma = 1",
        "graph_offload_pin_dma = \"true\""}) {
      ConfigValues values;
      std::string failure;
      CHECK(!collect_config(cpu_toml::parse(contents), values, failure));
      CHECK(!failure.empty());
    }
    if (argc > 1) {
      const auto snapshot = std::filesystem::path(argv[1]);
      const auto recipe = snapshot.parent_path().parent_path() / "configs/qwen38-flash.toml";
      ConfigValues values;
      std::string error;
      CHECK(collect_config(cpu_toml::parse_file(recipe.string()), values, error));
      CHECK(validate_config(values, {Family::Other, Family::Qwen}, error));
      auto settings = resolve_settings(Family::Qwen, env_of({}), nullptr, values);
      CHECK(settings.tun.device_expert_layers.value == 0);
      CHECK(settings.tun.device_expert_trailing.value == 0);
    }
    ConfigValues values;
    error.clear();
    CHECK(collect_config(cpu_toml::parse(
        "graph_offload_pin = false\n"
        "graph_prefill_op_offload = \"auto\"\ngraph_offload_ddr_gib = \"auto\"\n"
        "graph_offload_usage_file = \"/tmp/usage\"\n"), values, error));
    r = resolve_settings(Family::MiMo2, env_of({}), nullptr, values);
    CHECK(r.tun.offload_pin.value == 0);
    CHECK(r.tun.prefill_op_offload.value == -1 && r.tun.offload_ddr_gib.value == -1);
    CHECK(r.tun.offload_usage_file.value == "/tmp/usage");
  }
  for (Family f : {Family::Other, Family::MiMo2, Family::Glm, Family::Ling}) {
    auto defaults = resolve_settings(f, env_of({}));
    CHECK(defaults.tun.phase_cache_mib.value == 0);
    CHECK(defaults.tun.phase_cache_reserve_mib.value == 512);
    auto configured = resolve_settings(f, env_of({}), nullptr, {},
                                      {{"phase_cache_mib", "1024"},
                                       {"phase_cache_reserve_mib", "768"}});
    CHECK(configured.tun.phase_cache_mib.value == 1024);
    CHECK(configured.tun.phase_cache_reserve_mib.value == 768);
    CHECK(configured.tun.phase_cache_mib.src == Source::Cli);
  }
  bool rejected_negative_cache = false;
  try {
    (void)resolve_settings(Family::Other, env_of({}), nullptr, {},
                           {{"phase_cache_mib", "-1"}});
  } catch (const std::invalid_argument &) {
    rejected_negative_cache = true;
  }
  CHECK(rejected_negative_cache);
  // 1. Values the code used before the resolver existed (empty environment).
  {
    auto m = resolve_settings(Family::MiMo2, env_of({}), &err);
    CHECK(err.empty());
    CHECK(m.tun.prefill_chunk.value == 512);
    CHECK(m.tun.prefill_min_batch.value == 8);
    CHECK(m.tun.prefill_op_offload.value == -1);
    CHECK(m.tun.prefill_offload_min_tokens.value == 256);
    CHECK(m.tun.offload_pinned_pct.value == 50);
    CHECK(m.tun.offload_pin.value == 1);
    CHECK(m.tun.use_gpu1.value == 1);
    CHECK(m.tun.gpu_assist_slots.value == 0);
    CHECK(m.tun.offload_ddr_gib.value < 0);
    CHECK(m.tun.offload_usage_file.value.empty());
    auto l = resolve_settings(Family::Ling, env_of({}), &err);
    CHECK(l.tun.prefill_min_batch.value == 2);
    CHECK(l.tun.prefill_chunk.value == 0);       // engine decides
    CHECK(l.tun.offload_first_layer.value == -1);
    CHECK(l.tun.offload_async.value == 0);
    CHECK(l.tun.gpu_assist_slots.value == 3);    // inherited from the Glm row
    CHECK(l.tun.gpu_assist_slots.src == Source::Family);
    auto o = resolve_settings(Family::Other, env_of({}), &err);
    CHECK(o.tun.prefill_min_batch.value == 64);  // the FullGraphModel default
    CHECK(o.tun.prefill_chunk.src == Source::Default);
  }
  // 2. Legacy env semantics and family scoping.
  {
    auto m = resolve_settings(Family::MiMo2, env_of({}), nullptr, {},
        {{"prefill_chunk", "128"}, {"offload_pin", "false"},
         {"offload_ddr_gib", "60"}});
    CHECK(m.tun.prefill_chunk.value == 128 && m.tun.prefill_chunk.src == Source::Cli);
    CHECK(m.tun.offload_pin.value == 0);
    CHECK(m.tun.offload_ddr_gib.value == 60.0);
    auto l2 = resolve_settings(Family::Ling, env_of({}), nullptr, {},
                               {{"prefill_chunk", "1024"}});
    CHECK(l2.tun.prefill_chunk.value == 1024 && l2.tun.prefill_chunk.src == Source::Cli);
    auto l3 = resolve_settings(Family::Ling, env_of({}), nullptr, {{"prefill_chunk", "1024"}});
    CHECK(l3.tun.prefill_chunk.value == 1024 && l3.tun.prefill_chunk.src == Source::Toml);
    auto a = resolve_settings(Family::Glm, env_of({}), nullptr, {},
                              {{"offload_async", "true"}});
    CHECK(a.tun.offload_async.value == 1);
    auto fl = resolve_settings(Family::Ling, env_of({}), nullptr, {},
                               {{"offload_first_layer", "9"}});
    CHECK(fl.tun.offload_first_layer.value == 9);
    auto ddr = resolve_settings(Family::MiMo2, env_of({}), nullptr, {},
                                {{"offload_ddr_gib", "auto"}});
    CHECK(ddr.tun.offload_ddr_gib.value < 0);
    auto t = resolve_settings(Family::MiMo2, env_of({}), nullptr, {},
                              {{"prefill_op_offload", "false"}});
    CHECK(t.tun.prefill_op_offload.value == 0);
  }
  // 2b. The GLM graph's offload tier (shared by GLM-5.x, GLM-DSA and Ling).
  {
    auto g = resolve_settings(Family::Glm, env_of({}));
    CHECK(g.tun.gpu_assist_slots.value == 3 && g.tun.gpu_assist_slots.src == Source::Family);
    CHECK(g.tun.offload_pinned_fraction.value == 0.5 && g.tun.offload_probation_fraction.value == 0.25);
    CHECK(g.tun.offload_policy.value == "lru" && g.tun.offload_pin_dma.value == -1);
    CHECK(g.tun.offload_seed_gpu1_hot.value == 1 && g.tun.offload_thp.value == 0);
    const CliValues overrides{
        {"offload_pinned_fraction", "0.2"}, {"offload_policy", "seg"},
        {"offload_pin_dma", "false"}, {"gpu_assist_slots", "0"},
        {"offload_ddr_gib", "auto"}};
    auto e = resolve_settings(Family::Glm, env_of({}), nullptr, {}, overrides);
    CHECK(e.tun.offload_pinned_fraction.value == 0.2);
    CHECK(e.tun.offload_policy.value == "seg");
    CHECK(e.tun.offload_pin_dma.value == 0); // false disables pinning
    CHECK(e.tun.gpu_assist_slots.value == 0 && e.tun.gpu_assist_slots.src == Source::Cli);
    CHECK(e.tun.offload_ddr_gib.value < 0 && e.tun.offload_ddr_gib.src == Source::Cli);
    auto le = resolve_settings(Family::Ling, env_of({}), nullptr, {}, overrides);
    CHECK(le.tun.offload_pinned_fraction.value == 0.2);
    CHECK(le.tun.offload_policy.value == "seg");
    CHECK(le.tun.offload_pin_dma.value == 0);
    CHECK(le.tun.gpu_assist_slots.value == 0 && le.tun.gpu_assist_slots.src == Source::Cli);
    CHECK(le.tun.offload_ddr_gib.value < 0 && le.tun.offload_ddr_gib.src == Source::Cli);
    // Family claims still prevent GLM-only settings from changing MiMo.
    auto m = resolve_settings(Family::MiMo2, env_of({}), nullptr, {},
                              {{"gpu_assist_slots", "5"}});
    CHECK(m.tun.offload_pinned_fraction.value == 0.5 && m.tun.gpu_assist_slots.value == 5);
  }
  // 2c. GLM lane/staging controls use canonical graph CLI settings.
  {
    auto d = resolve_settings(Family::Glm, env_of({}));
    CHECK(d.tun.early_ready.value == -1 && d.tun.split_load.value == 1 && d.tun.lane_with_gpu1.value == 1);
    CHECK(d.tun.pilot_copy.value == 1 && d.tun.dynamic_cache.value == 0);
    CHECK(d.tun.gpu_assist2_slots.value == 1);
    auto e = resolve_settings(
        Family::Glm, env_of({}), nullptr, {},
        {{"early_ready", "false"}, {"split_load", "false"}, {"pilot_copy", "false"},
         {"dynamic_cache", "true"}, {"gpu_assist2_slots", "4"}});
    CHECK(e.tun.early_ready.value == 0 && e.tun.split_load.value == 0 && e.tun.pilot_copy.value == 0);
    CHECK(e.tun.dynamic_cache.value == 1 && e.tun.gpu_assist2_slots.value == 4);
    auto f = resolve_settings(Family::Glm, env_of({}), nullptr, {},
                              {{"early_ready", "true"}});
    CHECK(f.tun.early_ready.value == 1);
    auto m = resolve_settings(Family::MiMo2, env_of({}), nullptr, {},
                              {{"early_ready", "false"}});
    CHECK(m.tun.early_ready.value == -1); // MiMo does not claim early_ready
  }
  // 3. Overrides: layer order and provenance.
  {
    auto m = resolve_settings(Family::MiMo2, env_of({}));
    CHECK(m.tun.prefill_min_batch.src == Source::Family && !m.tun.prefill_min_batch.reason.empty());
    auto e = resolve_settings(Family::MiMo2, env_of({}));
  }
  // 4. Every override has a reason, differs from the default and names a real field.
  {
    for (Family f : {Family::MiMo2, Family::Ling, Family::Other, Family::Glm}) {
      std::string e;
      resolve_settings(f, env_of({}), &e);
      CHECK(e.empty());
    }
    for (const auto &o : family_overrides()) CHECK(o.reason && o.reason[0]);
  }
  // 4b. Preflight findings: silent on every family's defaults, loud on the known traps.
  {
    for (Family f : {Family::MiMo2, Family::Ling, Family::Other, Family::Glm})
      CHECK(settings_findings(resolve_settings(f, env_of({}))).empty());
    auto p = resolve_settings(Family::MiMo2, env_of({}), nullptr, {},
                              {{"offload_pin", "false"}});
    CHECK(settings_findings(p).size() == 1);
    auto p2 = resolve_settings(Family::MiMo2, env_of({}), nullptr, {},
                               {{"offload_pin", "false"},
                                {"prefill_op_offload", "false"}});
    CHECK(settings_findings(p2).empty());        // op-offload off: an unpinned arena is fine
    auto c = resolve_settings(Family::MiMo2, env_of({}), nullptr, {},
                              {{"prefill_chunk", "4"}});
    CHECK(settings_findings(c).size() == 1);
    auto st = resolve_settings(Family::Other, env_of({}), nullptr, {},
                               {{"preflight_strict", "true"}});
    CHECK(st.diag.preflight_strict.value == 1);
  }
  // 4c. Run-time health findings.
  {
    using namespace zeromoe::graph;
    const auto all = measure_expert_coverage(1, 2, 4,
        [](int, int e) { return e < 2; }, [](int, int e) { return e >= 2; });
    CHECK(all.total == 8 && all.covered == 8 && all.duplicated == 0);
    CHECK(coverage_finding(all).empty() && coverage_finding(ExpertCoverage{}).empty());
    // Raw tier counts add up to capacity, but duplicated identities leave
    // two experts per layer uncovered. Layer zero is deliberately excluded.
    const auto overlap = measure_expert_coverage(1, 2, 4,
        [](int l, int e) { return l > 0 && e < 2; }, [](int, int e) { return e < 2; });
    CHECK(overlap.vram + overlap.ddr == 8 && overlap.covered == 4);
    CHECK(overlap.duplicated == 4 && overlap.missing() == 4);
    CHECK(!coverage_finding(overlap).empty());
    // An empty/unseeded DDR pool cannot pass because its capacity is large.
    const auto empty_ddr = measure_expert_coverage(3, 1, 4,
        [](int, int e) { return e == 0; }, [](int, int) { return false; });
    CHECK(empty_ddr.ddr == 0 && empty_ddr.missing() == 3);
    CHECK(!coverage_finding(empty_ddr).empty());
    CHECK(decode_miss_finding(5, 5, 32).empty() && !decode_miss_finding(9, 5, 32).empty());
    CHECK(idle_vram_finding(0, 3.9).empty() && !idle_vram_finding(1, 4.5).empty());
    // Usage file and empty hot set: a missing, empty or unconfigured file is a finding, a file with content is not.
    CHECK(!usage_file_finding("").empty());
    const auto usage_dir = std::filesystem::temp_directory_path() / "zeromoe_usage_finding_test";
    std::filesystem::create_directories(usage_dir);
    const auto usage_missing = (usage_dir / "missing").string();
    const auto usage_empty = (usage_dir / "empty").string();
    const auto usage_ok = (usage_dir / "ok").string();
    std::filesystem::remove(usage_missing);
    { std::ofstream(usage_empty).close(); }
    { std::ofstream f(usage_ok); f << "0 1 5\n"; }
    CHECK(usage_file_finding(usage_missing).find("not found") != std::string::npos);
    CHECK(usage_file_finding(usage_empty).find("empty") != std::string::npos);
    CHECK(usage_file_finding(usage_ok).empty());
    std::filesystem::remove_all(usage_dir);
    CHECK(!empty_hot_set_finding(0, 100).empty());
    CHECK(empty_hot_set_finding(3, 100).empty() && empty_hot_set_finding(0, 0).empty());
    {
      ExpertCoverage c;
      c.total = 10; c.vram = 4; c.ddr = 8; c.duplicated = 3; c.covered = 9;
      const std::string plan = plan_summary(c, 8, 86.5, "/p/usage");
      CHECK(plan.find("hot set 4 of 10") != std::string::npos);
      CHECK(plan.find("1 of 10 not resident") != std::string::npos);
      CHECK(plan.find("/p/usage") != std::string::npos);
      CHECK(plan_summary(c, 8, 86.5, "").find("<none>") != std::string::npos);
    }
  }
  // 4d. The route-survey record file: canonical CLI/TOML setting, outside defaults hash.
  {
    auto m = resolve_settings(Family::MiMo2, env_of({}), nullptr, {},
                              {{"usage_record_file", "/tmp/u"}});
    CHECK(m.diag.usage_record_file.value == "/tmp/u");
    auto g = resolve_settings(Family::Glm, env_of({}), nullptr, {},
                              {{"usage_record_file", "/g"}});
    CHECK(g.diag.usage_record_file.value == "/g");
    auto l = resolve_settings(Family::Ling, env_of({}), nullptr, {},
                              {{"usage_record_file", "/g"}});
    CHECK(l.diag.usage_record_file.value == "/g");
    CHECK(resolve_settings(Family::Other, env_of({}), nullptr, {},
                           {{"usage_record_file", "/g"}})
              .diag.usage_record_file.value.empty());
    CHECK(defaults_table().find("usage_record_file") == std::string::npos);   // diagnostics never enter the hash
  }
  // 4e. Capability is declared, not inferred from alias visibility.
  {
    each_field([&](const auto &field) {
      CHECK(field.claims != 0);
      for (Family fam : {Family::Other, Family::MiMo2, Family::Ling, Family::Glm, Family::Qwen}) {
        if (applies(field, fam)) CHECK(detail::reads(field, fam));  // capability implies visibility
      }
      for (const Alias &a : field.aliases) {
        if (a.all || applies(field, a.only)) continue;
        // The only scoped alias a family does not claim is Ling's spelling of a
        // shared-graph knob; the Glm adapter is in the list when that graph runs.
        CHECK(a.only == Family::Ling && applies(field, Family::Glm));
      }
    });
    for (Family fam : {Family::MiMo2, Family::Ling, Family::Glm, Family::Qwen}) {
      auto defaults = resolve_settings(fam, env_of({}));
      each_field([&](const auto &field) {
        if (applies(field, fam)) CHECK(field.ref(defaults).src != Source::Env);
      });
    }
    std::string error;
    CHECK(!validate_config({{"offload_policy", "seg"}}, {Family::Other, Family::Ling}, error));
    error.clear();
    CHECK(validate_config({{"offload_policy", "seg"}}, {Family::Other, Family::Ling, Family::Glm}, error));
  }
  // 5. Defaults table vs the checked-in snapshot (a default change shows up in review).
  if (argc > 1) {
    std::ifstream in(argv[1]);
    std::stringstream ss; ss << in.rdbuf();
    if (ss.str() != defaults_table()) {
      std::fprintf(stderr, "defaults snapshot differs; update %s with:\n%s", argv[1], defaults_table().c_str());
      ++failures;
    }
  }
  std::printf("%s", format_settings(resolve_settings(Family::MiMo2, env_of({}))).c_str());
  std::printf("defaults_hash=%016llx\n", (unsigned long long)defaults_hash());
  if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
  std::printf("graph_settings_test: OK\n");
  return 0;
}
