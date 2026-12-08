// Throwaway CT2 API probe: does a native process encode and generate on CUDA FP16?
// Synthetic silence by default, or one precomputed, row-major float32 mel tensor.
// This is not an audio frontend, tokenizer, VAD, or Faster-Whisper parity test.
#include <ctranslate2/models/whisper.h>

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) try {
  using namespace ctranslate2;
  if (argc != 3 && argc != 4)
    throw std::runtime_error("usage: smoke MODEL BEAM [FEATURES.f32]");

  const auto beam = std::stoll(argv[2]);
  if (beam < 1 || beam > 5)
    throw std::runtime_error("smoke beam must be in [1, 5]");
  models::ModelLoader loader(argv[1]);
  loader.device = Device::CUDA;
  loader.device_indices = {0};  // run-smoke.sh exposes only the selected GPU.
  loader.compute_type = ComputeType::FLOAT16;
  const auto model = loader.load().at(0);
  if (model->device() != Device::CUDA || model->effective_compute_type() != ComputeType::FLOAT16)
    throw std::runtime_error("effective device/compute type is not CUDA/FP16");

  models::Whisper whisper(model);
  if (!whisper.is_multilingual())
    throw std::runtime_error("smoke requires a multilingual model");
  const auto n_mels = static_cast<dim_t>(whisper.n_mels());
  constexpr dim_t frames = 3000;
  std::vector<float> mel(n_mels * frames, -1.5f);
  if (argc == 4) {
    std::ifstream input(argv[3], std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(mel.data()), mel.size() * sizeof(float))
        || input.peek() != std::char_traits<char>::eof())
      throw std::runtime_error("expected exactly n_mels * 3000 little-endian float32 values");
  }
  std::cout << "device=cuda compute=float16 n_mels=" << n_mels
            << " beam=" << beam << " input=" << (argc == 4 ? "features" : "synthetic-silence")
            << std::endl;
  StorageView features({1, n_mels, frames}, mel);
  const auto encoded = whisper.encode(features, false).get();
  const auto [lang, probability] = whisper.detect_language(encoded).at(0).get().at(0);
  std::cout << "language_token=" << lang << " language_probability=" << probability << std::endl;

  models::WhisperOptions options;
  options.beam_size = static_cast<size_t>(beam);
  options.return_scores = true;
  options.return_no_speech_prob = true;
  const std::vector<std::vector<std::string>> prompt{{"<|startoftranscript|>", lang, "<|transcribe|>"}};
  const auto result = whisper.generate(encoded, prompt, options).at(0).get();
  std::cout << "no_speech_probability=" << result.no_speech_prob
            << " raw_score=" << result.scores.at(0) << "\nraw_tokens=";
  for (const auto& token : result.sequences.at(0))
    std::cout << ' ' << std::quoted(token);
  std::cout << '\n';
  if (std::getenv("WHISPER_SMOKE_HOLD")) {
    std::cout << "resident" << std::endl;
    std::cin.get();
  }
} catch (const std::exception& e) {
  std::cerr << "Whisper native smoke: " << e.what() << '\n';
  return 1;
}
