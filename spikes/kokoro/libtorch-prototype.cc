// Throwaway inference probe; not a text frontend.
#include <ATen/ATen.h>
#include <torch/csrc/jit/serialization/import.h>
#include <torch/csrc/jit/runtime/graph_executor.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char** argv) try {
  if (argc != 4)
    throw std::runtime_error("usage: libtorch-prototype graph.pt voice.bin output.pcm");
  at::InferenceMode inference;
  // The profiling executor fails on the decoder's complex tensors.
  torch::jit::GraphOptimizerEnabledGuard optimizer(false);
  const at::Device cuda(at::kCUDA, 0);
  auto model = torch::jit::load(argv[1], cuda);
  model.eval();
  std::ifstream voice(argv[2], std::ios::binary);
  at::Tensor last;
  for (const auto& ids : std::vector<std::vector<int64_t>>{
           {0, 50, 83, 56, 0}, {0, 50, 83, 56, 54, 83, 0}}) {
    const auto row = ids.size() - 3;
    float style_values[256];
    if (!voice.seekg(row * sizeof(style_values)) ||
        !voice.read(reinterpret_cast<char*>(style_values), sizeof(style_values)))
      throw std::runtime_error("voice row could not be read");
    auto tokens = at::tensor(ids, at::TensorOptions().dtype(at::kLong)).unsqueeze(0).to(cuda);
    auto style = at::from_blob(style_values, {1, 256}, at::kFloat).to(cuda);
    for (const float speed : {1.0f, 1.25f}) {
      auto result = model.forward({tokens, style, at::scalar_tensor(speed, at::TensorOptions().device(cuda))}).toTuple();
      auto wave = result->elements()[0].toTensor();
      auto durations = result->elements()[1].toTensor();
      if (!wave.is_cuda() || !durations.is_cuda() || durations.numel() != tokens.numel() ||
          !wave.numel() || !at::isfinite(wave).all().item<bool>() ||
          wave.abs().max().item<float>() < 0.001f)
        throw std::runtime_error("invalid or non-CUDA inference output");
      std::cout << "device=" << wave.device() << " phonemes=" << ids.size() - 2
                << " speed=" << speed << " samples=" << wave.numel() << '\n';
      last = wave;
    }
  }
  auto pcm = (last.clamp(-1, 1) * 32767).round().to(at::kShort).cpu().contiguous();
  std::ofstream output(argv[3], std::ios::binary);
  if (!output.write(reinterpret_cast<const char*>(pcm.const_data_ptr<int16_t>()), pcm.nbytes()))
    throw std::runtime_error("PCM write failed");
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
