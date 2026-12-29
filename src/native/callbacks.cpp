// Pinning and ABI checks live in runtime.cpp. No context or tensor is
// borrowed beyond its owner's lifetime. Rust trampolines contain panics.
#include <ATen/ATen.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

namespace {
using Call = int (*)(void*, const at::Tensor*, const at::Tensor*, at::Tensor*);
using Free = void (*)(void*);

struct Callback final : torch::CustomClassHolder {
  std::shared_ptr<void> owner;
  Call call;
  Callback(std::shared_ptr<void> owner, Call call)
      : owner(std::move(owner)), call(call) {}
  at::Tensor run(const at::Tensor& value, const at::Tensor* saved = nullptr) const {
    at::Tensor output;
    TORCH_CHECK(call(owner.get(), &value, saved, &output) == 0 && output.defined(),
                "Rust tensor callback failed or panicked");
    return output;
  }
};
using Fn = c10::intrusive_ptr<Callback>;
Fn callback(void* raw, Call call, Free release) {
  // shared_ptr invokes release even if allocating its control block fails.
  auto owner = std::shared_ptr<void>(raw, release);
  return c10::make_intrusive<Callback>(std::move(owner), call);
}

struct Hook {
  at::Tensor tensor;
  unsigned index;
  bool active = false;
  Hook(const at::Tensor& t, Fn fn) : tensor(t) {
    index = tensor.register_hook([fn](const at::Tensor& grad) {
      auto replacement = fn->run(grad);
      TORCH_CHECK(replacement.sizes().equals(grad.sizes()) &&
                  replacement.scalar_type() == grad.scalar_type() &&
                  replacement.device() == grad.device(), "invalid hook result");
      return replacement;
    });
    active = true;
  }
  void remove() {
    if (active) {
      tensor.remove_hook(index);
      active = false;
    }
  }
  ~Hook() { try { remove(); } catch (...) {} }
};

struct Custom : torch::autograd::Function<Custom> {
  static at::Tensor forward(torch::autograd::AutogradContext* ctx,
                            at::Tensor input, at::Tensor output, Fn fn) {
    ctx->save_for_backward({input});
    ctx->saved_data["callback"] = at::IValue::make_capsule(std::move(fn));
    return output.clone();
  }
  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx, torch::autograd::variable_list grads) {
    auto saved = ctx->get_saved_variables();
    const auto& input = saved.at(0);
    auto cb = ctx->saved_data.at("callback").toCapsule();
    auto result = static_cast<Callback*>(cb.get())->run(grads.at(0), &input);
    TORCH_CHECK(result.sizes().equals(input.sizes()) &&
                result.device() == input.device() &&
                result.scalar_type() == input.scalar_type(), "invalid backward result");
    return {result, at::Tensor(), at::Tensor()};
  }
};

struct Unary {
  std::string name;
  // Destroy the library first. A capture's destructor may itself use the
  // dispatcher, so keep the callback alive until deregistration unlocks.
  Fn keep_alive;
  torch::Library lib;
  Unary(const char* local_name, Fn fn)
      : name(std::string("rusttorch::") + local_name),
        keep_alive(fn),
        lib(torch::Library::FRAGMENT,"rusttorch",std::nullopt,__FILE__,__LINE__) {
    auto schema = std::string(local_name) + "(Tensor input) -> Tensor";
    lib.def(schema.c_str(), [fn](const at::Tensor& x) -> at::Tensor {
      // The public schema promises no output aliasing.
      return fn->run(x).clone();
    });
  }
};
} // namespace

extern "C" int rt_callback_result(at::Tensor* out, const at::Tensor* value) noexcept try {
  *out = *value;
  return 0;
} catch (...) { return -1; }

extern "C" Hook* rt_register_hook(void* raw, Call call, Free release,
                                   const at::Tensor* input) noexcept try {
  auto fn = callback(raw, call, release);
  TORCH_CHECK(input->defined() && input->requires_grad());
  return new Hook(*input, std::move(fn));
} catch (...) { return nullptr; }
extern "C" int rt_remove_hook(Hook* hook) noexcept try {
  hook->remove();
  return 0;
} catch (...) { return -1; }
extern "C" void rt_drop_hook(Hook* hook) noexcept { delete hook; }

extern "C" at::Tensor* rt_backward(void* raw, Call call, Free release,
                                   const at::Tensor* input, const at::Tensor* value) noexcept try {
  auto fn = callback(raw, call, release);
  TORCH_CHECK(input->defined() && value->defined() && input->requires_grad() &&
              input->is_floating_point() && value->is_floating_point() &&
              input->device() == value->device());
  return new at::Tensor(Custom::apply(*input, value->detach(), std::move(fn)));
} catch (...) { return nullptr; }

extern "C" Unary* rt_register_unary(void* raw, Call call, Free release,
                                    const char* name) noexcept try {
  auto fn = callback(raw, call, release);
  return new Unary(name, std::move(fn));
} catch (...) { return nullptr; }
extern "C" at::Tensor* rt_call_unary(Unary* reg, const at::Tensor* input) noexcept try {
  TORCH_CHECK(input->defined());
  auto op = c10::Dispatcher::singleton().findSchemaOrThrow(reg->name.c_str(), "")
      .typed<at::Tensor(const at::Tensor&)>();
  return new at::Tensor(op.call(*input));
} catch (...) { return nullptr; }
extern "C" void rt_drop_unary(Unary* reg) noexcept { delete reg; }
