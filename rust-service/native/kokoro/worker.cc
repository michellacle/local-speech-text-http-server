#include <ATen/ATen.h>
#include <torch/csrc/jit/runtime/graph_executor.h>
#include <torch/csrc/jit/serialization/import.h>

#include <cmath>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

constexpr size_t kMaxTokens = 510;

int espeak_ipa(const char* language) {
  auto close = [](void* handle) { dlclose(handle); };
  std::unique_ptr<void, decltype(close)> library(
      dlopen("libespeak-ng.so.1", RTLD_NOW | RTLD_LOCAL), close);
  if (!library)
    throw std::runtime_error(dlerror());
  auto initialize = reinterpret_cast<int (*)(int, int, const char*, int)>(
      dlsym(library.get(), "espeak_Initialize"));
  auto voice = reinterpret_cast<int (*)(const char*)>(
      dlsym(library.get(), "espeak_SetVoiceByName"));
  auto phonemes = reinterpret_cast<const char* (*)(const void**, int, int)>(
      dlsym(library.get(), "espeak_TextToPhonemes"));
  auto terminate = reinterpret_cast<int (*)()>(
      dlsym(library.get(), "espeak_Terminate"));
  // Synchronous output, no playback; UTF-8 input, IPA with combining ties.
  if (!initialize || !voice || !phonemes || !terminate ||
      initialize(2, 0, nullptr, 0x8000) <= 0 || voice(language) != 0)
    throw std::runtime_error("cannot initialize eSpeak NG");
  std::string span;
  while (std::getline(std::cin, span, '\0')) {
    const void* cursor = span.c_str();
    while (cursor) {
      const char* ipa = phonemes(&cursor, 1, 2 | (1 << 7) | (0x361 << 8));
      if (ipa && *ipa) {
        for (; *ipa; ++ipa)
          std::cout.put(*ipa == '\n' || *ipa == '\r' ? ' ' : *ipa);
        std::cout.put(' ');
      }
    }
    std::cout.put('\n');
  }
  terminate();
  std::cout.flush();
  if (!std::cin.eof() || !std::cout)
    throw std::runtime_error("eSpeak phonemizer I/O failed");
  return 0;
}

int main(int argc, char** argv) try {
  if (argc == 3 && std::string_view(argv[1]) == "--espeak-ipa")
    return espeak_ipa(argv[2]);
  if (argc == 2 && std::string_view(argv[1]) == "--health") {
    at::InferenceMode inference;
    const auto result = at::ones({32}, at::TensorOptions().device(at::kCUDA, 0)).sum();
    return result.item<int>() == 32 ? 0 : 1;
  }
  if (argc < 5)
    throw std::runtime_error("usage: worker graph.pt voice.bin speed [--style-length N] token... | --chunks");
  const bool explicit_style = std::string_view(argv[4]) == "--style-length";
  const int first_token = explicit_style ? 6 : 4;
  if (argc <= first_token || argc - first_token > static_cast<int>(kMaxTokens))
    throw std::runtime_error("invalid token count");
  size_t style_length = 0;
  if (explicit_style) {
    size_t parsed = 0;
    style_length = std::stoul(argv[5], &parsed);
    if (argv[5][parsed] != '\0' || style_length < static_cast<size_t>(argc - first_token) ||
        style_length > kMaxTokens)
      throw std::runtime_error("invalid style length");
  }
  const auto speed = std::stof(argv[3]);
  if (!std::isfinite(speed) || speed < 0.25 || speed > 4)
    throw std::runtime_error("invalid speed");
  const bool chunks = argc == 5 && std::string_view(argv[4]) == "--chunks";
  std::ifstream voice(argv[2], std::ios::binary);

  at::InferenceMode inference;
  torch::jit::GraphOptimizerEnabledGuard optimizer(false);
  const at::Device cuda(at::kCUDA, 0);
  auto model = torch::jit::load(argv[1], cuda);
  model.eval();
  const auto rate = at::scalar_tensor(speed, at::TensorOptions().device(cuda));
  std::vector<int64_t> ids{0};
  const auto append = [&](int64_t id) {
    if (id < 1 || id >= 178 || ids.size() > kMaxTokens)
      throw std::runtime_error("invalid phoneme token or utterance length");
    ids.push_back(id);
  };
  const auto render = [&] {
    if (ids.size() == 1)
      throw std::runtime_error("empty utterance");
    float style_values[256];
    const auto row = style_length ? style_length - 1 : ids.size() - 2;
    if (!voice.seekg(row * sizeof(style_values)) ||
        !voice.read(reinterpret_cast<char*>(style_values), sizeof(style_values)))
      throw std::runtime_error("unreadable voice row");
    ids.push_back(0);
    auto tokens = at::tensor(ids, at::TensorOptions().dtype(at::kLong)).unsqueeze(0).to(cuda);
    auto style = at::from_blob(style_values, {1, 256}, at::kFloat).to(cuda);
    auto result = model.forward({tokens, style, rate}).toTuple();
    auto wave = result->elements()[0].toTensor();
    if (!wave.is_cuda() || !wave.numel() || wave.numel() > 24000 * 180 ||
        !at::isfinite(wave).all().item<bool>())
      throw std::runtime_error("invalid CUDA synthesis output");
    auto pcm = (wave.clamp(-1, 1) * 32767).round().to(at::kShort).cpu().contiguous();
    std::cout.write(reinterpret_cast<const char*>(pcm.const_data_ptr<int16_t>()), pcm.nbytes());
    if (!std::cout)
      throw std::runtime_error("PCM write failed");
    ids.resize(1);
  };
  if (chunks) {
    // The stdin protocol uses zero to terminate each utterance; the worker
    // adds the graph's boundary tokens independently.
    bool rendered = false;
    while (std::cin >> std::ws && std::cin.peek() != EOF) {
      std::string token;
      std::cin >> token;
      size_t parsed = 0;
      const auto id = std::stoll(token, &parsed);
      if (parsed != token.size())
        throw std::runtime_error("invalid phoneme token");
      if (id == 0) {
        render();
        rendered = true;
      } else {
        append(id);
      }
    }
    if (!std::cin.eof() || !rendered || ids.size() != 1)
      throw std::runtime_error("incomplete utterance stream");
  } else {
    for (int i = first_token; i < argc; ++i)
      append(std::stoll(argv[i]));
    render();
  }
  std::cout.flush();
  if (!std::cout)
    throw std::runtime_error("PCM write failed");
} catch (const c10::Error& e) {
  std::cerr << e.what_without_backtrace() << '\n';
  return 1;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
