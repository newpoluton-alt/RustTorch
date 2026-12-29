// RustTorch's optional boundary with the pinned LibTorch 2.13.0 runtime.
// No C++ handle, exception or tensor storage crosses this boundary.
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/LegacyVmapMode.h>
#include <ATen/ops/rand.h>
#include <ATen/ops/randn.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/headeronly/version.h>
#include <algorithm>
#include <cmath>
#include <mutex>

static_assert(TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 13 &&
              TORCH_VERSION_PATCH == 0, "native-runtime requires LibTorch 2.13.0");

namespace {
// Mirror src/native/mod.rs. Pass individual numeric fields, never a dump of
// the engine struct (padding, bool representation and native sentinels vary).
struct Snapshot {
  uint64_t seed;
  uint32_t next;
  uint32_t words[at::MERSENNE_STATE_N];
  float normal_f32;
  double normal_f64;
  uint32_t caches;
};
static_assert(at::MERSENNE_STATE_N == 624);

void capture(const at::Generator &generator, Snapshot &out) {
  auto *cpu = generator.get<at::CPUGeneratorImpl>();
  const auto data = cpu->engine().data();
  const auto f = cpu->next_float_normal_sample();
  const auto d = cpu->next_double_normal_sample();
  out.seed = data.seed_;
  out.next = data.next_;
  std::copy(data.state_.begin(), data.state_.end(), out.words);
  out.normal_f32 = f.value_or(0);
  out.normal_f64 = d.value_or(0);
  out.caches = (f ? 1u : 0u) | (d ? 2u : 0u);
}

// A freshly seeded engine starts at cursor zero. After a draw, next_ and
// left_ must agree, or the native engine could index beyond its state array.
void restore(const Snapshot &in, at::Generator &generator) {
  TORCH_CHECK(in.next <= at::MERSENNE_STATE_N && in.caches <= 3 &&
              std::isfinite(in.normal_f32) && std::isfinite(in.normal_f64));
  at::mt19937 engine(in.seed);
  auto data = engine.data();
  data.next_ = in.next;
  data.left_ = in.next == 0 ? 1 : at::MERSENNE_STATE_N + 1 - in.next;
  std::copy_n(in.words, at::MERSENNE_STATE_N, data.state_.begin());
  engine.set_data(data);
  TORCH_CHECK(engine.is_valid());
  auto *cpu = generator.get<at::CPUGeneratorImpl>();
  cpu->set_engine(engine);
  cpu->set_next_float_normal_sample(in.caches & 1 ? std::optional(in.normal_f32) : std::nullopt);
  cpu->set_next_double_normal_sample(in.caches & 2 ? std::optional(in.normal_f64) : std::nullopt);
}
} // namespace

extern "C" int rusttorch_cpu_capture(Snapshot *out) noexcept try {
  auto generator = at::detail::getDefaultCPUGenerator();
  std::lock_guard lock(generator.mutex());
  capture(generator, *out);
  return 0;
} catch (...) { return -1; }

extern "C" int rusttorch_cpu_restore(const Snapshot *state) noexcept try {
  auto generator = at::detail::getDefaultCPUGenerator();
  std::lock_guard lock(generator.mutex());
  restore(*state, generator);
  return 0;
} catch (...) { return -1; }

extern "C" int rusttorch_cpu_seed(uint64_t seed, int random,
                                  Snapshot *out) noexcept try {
  auto generator = at::detail::createCPUGenerator(seed);
  if (random) generator.seed();
  capture(generator, *out);
  return 0;
} catch (...) { return -1; }

extern "C" int rusttorch_cpu_draw(Snapshot *state, int64_t count,
                                  int normal, float *out) noexcept try {
  auto generator = at::detail::createCPUGenerator(0);
  restore(*state, generator);
  const auto data = normal ? at::randn({count}, generator, at::kFloat)
                           : at::rand({count}, generator, at::kFloat);
  if (count) std::copy_n(data.const_data_ptr<float>(), count, out);
  capture(generator, *state);
  return 0;
} catch (...) { return -1; }

extern "C" int rusttorch_enter_dual(uint64_t *level) noexcept try {
  *level = torch::autograd::forward_ad::enter_dual_level();
  return 0;
} catch (...) { return -1; }

extern "C" int rusttorch_exit_dual(uint64_t level) noexcept try {
  torch::autograd::forward_ad::exit_dual_level(level);
  return 0;
} catch (...) { return -1; }

// The pinned _add_batch_dim / _remove_batch_dim kernels use the legacy
// batching dispatch key. Nesting is thread-local and must unwind in order.
extern "C" int64_t rusttorch_enter_batch() noexcept try {
  // LegacyBatchedTensorImpl.h permits levels 0..63, inclusive.
  if (at::impl::VmapMode::current_vmap_level() >= 63) return -1;
  return at::impl::VmapMode::increment_nesting();
} catch (...) { return -1; }

extern "C" int rusttorch_exit_batch(int64_t level) noexcept try {
  if (level != at::impl::VmapMode::current_vmap_level()) return -1;
  return at::impl::VmapMode::decrement_nesting() == level - 1 ? 0 : -1;
} catch (...) { return -1; }
