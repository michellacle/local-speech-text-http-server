#pragma once

#include <onnxruntime_c_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace silero {

#include "silero_graph.inc"

constexpr size_t frame = 512;
constexpr size_t context = 64;

template <typename T, typename Release>
auto handle(Release release) {
  return std::unique_ptr<T, Release>(nullptr, release);
}

inline std::vector<float> probabilities(const std::vector<float>& pcm) {
  const auto* base = OrtGetApiBase();
  const auto* api = base->GetApi(ORT_API_VERSION);
  if (!api || std::string_view(base->GetVersionString()) != "1.22.0")
    throw std::runtime_error("Silero requires native CUDA ONNX Runtime 1.22.0");
  const auto check = [&](OrtStatus* status) {
    auto owned = handle<OrtStatus>(api->ReleaseStatus);
    owned.reset(status);
    if (status)
      throw std::runtime_error(api->GetErrorMessage(status));
  };
  const auto create = [&](auto& owner, auto function) {
    typename std::remove_reference_t<decltype(owner)>::pointer value = nullptr;
    auto* status = function(&value);
    owner.reset(value);
    check(status);
  };
  auto env = handle<OrtEnv>(api->ReleaseEnv);
  auto options = handle<OrtSessionOptions>(api->ReleaseSessionOptions);
  auto cuda = handle<OrtCUDAProviderOptionsV2>(api->ReleaseCUDAProviderOptions);
  auto session = handle<OrtSession>(api->ReleaseSession);
  auto memory = handle<OrtMemoryInfo>(api->ReleaseMemoryInfo);
  create(env, [&](auto out) { return api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "silero", out); });
  create(options, [&](auto out) { return api->CreateSessionOptions(out); });
  check(api->SetIntraOpNumThreads(options.get(), 1));
  check(api->SetInterOpNumThreads(options.get(), 1));
  check(api->DisableCpuMemArena(options.get()));
  check(api->AddSessionConfigEntry(options.get(), "session.disable_cpu_ep_fallback", "1"));
  create(cuda, [&](auto out) { return api->CreateCUDAProviderOptions(out); });
  const char* keys[] = {"device_id", "gpu_mem_limit", "arena_extend_strategy",
                        "cudnn_conv_algo_search", "cudnn_conv_use_max_workspace"};
  const char* values[] = {"0", "536870912", "kSameAsRequested", "HEURISTIC", "0"};
  check(api->UpdateCUDAProviderOptions(cuda.get(), keys, values, std::size(keys)));
  check(api->SessionOptionsAppendExecutionProvider_CUDA_V2(options.get(), cuda.get()));
  create(session, [&](auto out) {
    return api->CreateSessionFromArray(env.get(), silero_graph, silero_graph_len, options.get(), out);
  });
  create(memory, [&](auto out) {
    return api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, out);
  });

  // Reference pads one full frame when already aligned and processes the
  // resulting sequence in one recurrent batch (max 3,751 frames at 120 s).
  const size_t count = pcm.size() / frame + 1;
  std::vector<float> input(count * (frame + context), 0);
  for (size_t i = 0; i < count; ++i) {
    const size_t offset = i * frame;
    auto dest = input.begin() + i * (frame + context);
    if (i != 0)
      std::copy_n(pcm.begin() + offset - context, context, dest);
    const auto samples = std::min(frame, pcm.size() - offset);
    // The reference zeros its final context view before concatenating,
    // which also zeros the final 64 samples of the padded inference input.
    std::copy_n(pcm.begin() + offset, i + 1 == count ? std::min(samples, frame - context) : samples,
                dest + context);
  }
  std::array<float, 128> h{}, c{};
  const int64_t input_shape[] = {static_cast<int64_t>(count), frame + context};
  const int64_t state_shape[] = {1, 1, 128};
  const auto tensor = [&](float* data, size_t size, const int64_t* shape, size_t rank) {
    auto value = handle<OrtValue>(api->ReleaseValue);
    create(value, [&](auto out) {
      return api->CreateTensorWithDataAsOrtValue(memory.get(), data, size * sizeof(float),
                                                shape, rank, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, out);
    });
    return value;
  };
  const auto audio = tensor(input.data(), input.size(), input_shape, 2);
  const auto hidden = tensor(h.data(), h.size(), state_shape, 3);
  const auto cell = tensor(c.data(), c.size(), state_shape, 3);
  const char* input_names[] = {"input", "h", "c"};
  const char* output_name = "speech_probs";
  const OrtValue* inputs[] = {audio.get(), hidden.get(), cell.get()};
  auto output = handle<OrtValue>(api->ReleaseValue);
  create(output, [&](auto out) {
    return api->Run(session.get(), nullptr, input_names, inputs, std::size(inputs),
                    &output_name, 1, out);
  });
  auto shape = handle<OrtTensorTypeAndShapeInfo>(api->ReleaseTensorTypeAndShapeInfo);
  create(shape, [&](auto out) { return api->GetTensorTypeAndShape(output.get(), out); });
  size_t length = 0;
  ONNXTensorElementDataType type;
  check(api->GetTensorShapeElementCount(shape.get(), &length));
  check(api->GetTensorElementType(shape.get(), &type));
  if (length != count || type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    throw std::runtime_error("unexpected Silero probability output shape or type");
  void* raw = nullptr;
  check(api->GetTensorMutableData(output.get(), &raw));
  const auto* probabilities = static_cast<float*>(raw);
  return {probabilities, probabilities + count};
}

inline std::vector<float> filter(const std::vector<float>& pcm) {
  constexpr float threshold = 0.5f, negative = 0.35f;
  constexpr size_t silence = 32000, pad = 6400;  // 2 s and 400 ms at 16 kHz.
  struct Span { size_t start, end; };
  std::vector<Span> speech;
  std::optional<size_t> start, pending_end;
  const auto probs = probabilities(pcm);
  for (size_t i = 0; i < probs.size(); ++i) {
    const float p = probs[i];
    if (!std::isfinite(p) || p < 0 || p > 1)
      throw std::runtime_error("invalid Silero probability");
    const auto offset = i * frame;
    if (p >= threshold) {
      pending_end.reset();
      if (!start)
        start = offset;
    } else if (p < negative && start) {
      if (!pending_end)
        pending_end = offset;
      if (offset - *pending_end >= silence) {
        if (*pending_end > *start)
          speech.push_back({*start, *pending_end});
        start.reset();
        pending_end.reset();
      }
    }
  }
  if (start && *start < pcm.size())
    speech.push_back({*start, pcm.size()});

  std::vector<float> compact;
  for (size_t i = 0; i < speech.size(); ++i) {
    const auto [begin, end] = speech[i];
    const auto left = i == 0 ? std::min(pad, begin)
                            : std::min(pad, (begin - speech[i - 1].end) / 2);
    const auto right = i + 1 == speech.size() ? std::min(pad, pcm.size() - end)
                                            : std::min(pad, (speech[i + 1].start - end) / 2);
    compact.insert(compact.end(), pcm.begin() + begin - left, pcm.begin() + end + right);
  }
  return compact;
}

}  // namespace silero
