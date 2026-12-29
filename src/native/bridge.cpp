// Pinned LibTorch 2.13.0. torch-sys 0.26 defines tensor as torch::Tensor*.
// Never reinterpret a tensor as a stable ABI/AOTI handle. All allocated
// objects have a corresponding release path in Rust, including on unwind.
#include <ATen/ATen.h>
#include <ATen/DLConvertor.h>
#include <ATen/DeviceAccelerator.h>
#include <ATen/record_function.h>
#include <c10/core/Event.h>
#include <c10/core/StreamGuard.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/csrc/distributed/c10d/FileStore.hpp>
#include <chrono>
#include <cstring>
#include <memory>

namespace {
void release_dl(DLManagedTensor* ptr) noexcept {
  if (ptr && ptr->deleter) ptr->deleter(ptr);
}
using Loader = torch::inductor::AOTIModelPackageLoader;
using Store = c10::intrusive_ptr<c10d::FileStore>;

c10::Device checked_device(int id) {
  const auto type = id < 0 ? c10::kMPS : c10::kCUDA;
  const int index = id < 0 ? 0 : id;
  TORCH_CHECK(at::accelerator::getAccelerator() == type &&
              index < at::accelerator::deviceCount(), "missing accelerator");
  return {type, static_cast<c10::DeviceIndex>(index)};
}
} // namespace

extern "C" DLManagedTensor* rt_dl_export(const at::Tensor* src, int shared) noexcept try {
  TORCH_CHECK(src->defined() && src->device().is_cpu() &&
              src->layout() == at::kStrided && !src->is_nested() &&
              !src->is_quantized() && !src->is_conj() && !src->is_neg() &&
              !src->requires_grad());
  return at::toDLPack(shared ? *src : src->clone());
} catch (...) { return nullptr; }

extern "C" void rt_dl_drop(DLManagedTensor* src) noexcept { release_dl(src); }

extern "C" at::Tensor* rt_dl_import(DLManagedTensor* src) noexcept try {
  // Transfer ownership immediately, even when conversion or allocation fails.
  // The ATen DataPtr retains a copy of the lease until its last alias dies.
  std::shared_ptr<DLManagedTensor> lease(src, release_dl);
  TORCH_CHECK(src->dl_tensor.device.device_type == kDLCPU);
  auto tensor = at::fromDLPack(src, [lease](void*) {});
  return new at::Tensor(std::move(tensor));
} catch (...) { return nullptr; }

extern "C" Loader* rt_load_package(const char* path) noexcept try {
  return new Loader(path);
} catch (...) { return nullptr; }

extern "C" void rt_package_drop(Loader* loader) noexcept { delete loader; }

extern "C" at::Tensor* rt_package_run(Loader* loader, const at::Tensor* src,
                                      const int64_t* shape, size_t rank) noexcept try {
  TORCH_CHECK(src->defined() && src->device().is_cpu() &&
              src->scalar_type() == at::kFloat && !src->is_nested() &&
              src->layout() == at::kStrided && !src->requires_grad() &&
              src->sizes().equals(at::IntArrayRef(shape, rank)));
  at::NoGradGuard guard;
  // Create private contiguous input storage. Clone the output before returning
  // so it never depends on allocator or deleter code from an unloaded library.
  auto input = at::empty(src->sizes(), at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
  input.copy_(*src);
  auto out = loader->run({input});
  TORCH_CHECK(out.size() == 1 && out[0].device().is_cpu() &&
              out[0].layout() == at::kStrided && out[0].scalar_type() == at::kFloat);
  return new at::Tensor(out[0].clone());
} catch (...) { return nullptr; }

extern "C" Store* rt_store_open(const char* path, int workers, int64_t ms) noexcept try {
  auto store = c10::make_intrusive<c10d::FileStore>(path, workers);
  store->setTimeout(std::chrono::milliseconds(ms));
  return new Store(std::move(store));
} catch (...) { return nullptr; }

extern "C" void rt_store_drop(Store* store) noexcept { delete store; }

extern "C" int rt_store_set(Store* store, const char* key,
                            const uint8_t* src, size_t len) noexcept try {
  std::vector<uint8_t> bytes;
  if (len) bytes.assign(src, src + len);
  (*store)->set(key, bytes);
  return 0;
} catch (...) { return -1; }

extern "C" int rt_store_get(Store* store, const char* key,
                            uint8_t* out, size_t cap) noexcept try {
  auto bytes = (*store)->get(key);
  TORCH_CHECK(bytes.size() <= cap);
  if (!bytes.empty()) std::memcpy(out, bytes.data(), bytes.size());
  return static_cast<int>(bytes.size());
} catch (...) { return -1; }

extern "C" int rt_store_add(Store* store, const char* key,
                            int64_t n, int64_t* value) noexcept try {
  *value = (*store)->add(key, n);
  return 0;
} catch (...) { return -1; }

extern "C" at::Tensor* rt_rng_capture(int id) noexcept try {
  auto gen = at::globalContext().defaultGenerator(checked_device(id));
  std::lock_guard lock(gen.mutex());
  return new at::Tensor(gen.get_state().clone());
} catch (...) { return nullptr; }

extern "C" int rt_rng_restore(int id, const at::Tensor* snapshot) noexcept try {
  auto gen = at::globalContext().defaultGenerator(checked_device(id));
  std::lock_guard lock(gen.mutex());
  gen.set_state(*snapshot);
  return 0;
} catch (...) { return -1; }

extern "C" int rt_memory(int id, int64_t* out) noexcept try {
  auto device = checked_device(id);
  auto stats = at::accelerator::getDeviceStats(device.index());
  constexpr auto all = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
  out[0] = stats.allocated_bytes[all].current;
  out[1] = stats.allocated_bytes[all].peak;
  out[2] = stats.reserved_bytes[all].current;
  out[3] = stats.reserved_bytes[all].peak;
  return 0;
} catch (...) { return -1; }

extern "C" c10::Stream* rt_stream(int id, int current) noexcept try {
  auto device = checked_device(id);
  c10::impl::VirtualGuardImpl backend(device.type());
  return new c10::Stream(current ? backend.getStream(device) : backend.getNewStream(device));
} catch (...) { return nullptr; }

extern "C" void rt_stream_drop(c10::Stream* p) noexcept { delete p; }
extern "C" c10::StreamGuard* rt_stream_enter(c10::Stream* p) noexcept try {
  return new c10::StreamGuard(*p);
} catch (...) { return nullptr; }
extern "C" void rt_stream_exit(c10::StreamGuard* p) noexcept { delete p; }

extern "C" int rt_stream_sync(c10::Stream* p) noexcept try {
  p->synchronize();
  return 0;
} catch (...) { return -1; }

extern "C" c10::Event* rt_record(c10::Stream* p) noexcept try {
  auto event = std::make_unique<c10::Event>(p->device_type());
  event->record(*p);
  return event.release();
} catch (...) { return nullptr; }
extern "C" void rt_event_drop(c10::Event* p) noexcept { delete p; }
extern "C" int rt_wait(c10::Event* event, c10::Stream* stream) noexcept try {
  if (stream) event->block(*stream);
  else event->synchronize();
  return 0;
} catch (...) { return -1; }

namespace {
using Clock = std::chrono::steady_clock;
struct Observation {
  uint64_t nanos;
  char name[192];
};
struct Recording {
  uint64_t generation;
  Observation* data;
  size_t capacity;
  size_t used;
  bool overflow;
};
thread_local Recording recording{};
thread_local uint64_t generation = 0;
thread_local at::CallbackHandle registration = at::INVALID_CALLBACK_HANDLE;
struct Timing : at::ObserverContext {
  Clock::time_point start = Clock::now();
  uint64_t id = recording.generation;
};
std::unique_ptr<at::ObserverContext> begin_op(const at::RecordFunction&) {
  if (recording.data) return std::make_unique<Timing>();
  return nullptr;
}
void end_op(const at::RecordFunction& op, at::ObserverContext* raw) {
  if (!raw || !recording.data) return;
  auto& timing = *static_cast<Timing*>(raw);
  if (timing.id != recording.generation) return;
  auto op_name = op.operator_name();
  if (!op_name) return;
  if (recording.used == recording.capacity) {
    recording.overflow = true;
    return;
  }
  auto& event = recording.data[recording.used++];
  event.nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(
      Clock::now() - timing.start).count();
  const auto& name = op_name->name;
  auto len = std::min(name.size(), sizeof(event.name) - 1);
  std::memcpy(event.name, name.data(), len);
  event.name[len] = 0;
}
} // namespace
extern "C" int rt_profile_start(Observation* data, size_t capacity) noexcept try {
  TORCH_CHECK(!recording.data);
  // removeCallback requires process-wide quiescence. Register a single
  // static callback per thread and keep it disabled between sessions.
  TORCH_CHECK(at::isRecordFunctionEnabled());
  if (registration == at::INVALID_CALLBACK_HANDLE) {
    auto cb = at::RecordFunctionCallback(begin_op, end_op);
    registration = at::addThreadLocalCallback(cb.scopes({at::RecordScope::FUNCTION}));
  } else {
    at::reenableCallback(registration);
  }
  recording = {++generation, data, capacity, 0, false};
  return 0;
} catch (...) { return -1; }

extern "C" int rt_profile_end(size_t* used) noexcept try {
  auto done = recording;
  recording = {};
  at::disableCallback(registration);
  *used = done.used;
  return done.overflow ? 1 : 0;
} catch (...) { return -1; }
