#include <ctranslate2/logging.h>
#include <ctranslate2/models/whisper.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <sstream>
#include <string_view>
#include <tuple>
#include <vector>

#ifdef WITH_SILERO_VAD
#include "silero.h"
#endif

namespace {
constexpr int sample_rate = 16000;
constexpr int fft_size = 400;
constexpr int hop = 160;
constexpr int frames = 3000;
constexpr int bins = 128;
constexpr int frequencies = fft_size / 2 + 1;
constexpr int window_samples = frames * hop;
constexpr size_t max_samples = 120 * sample_rate;
constexpr size_t timestamp_samples = 2 * hop;
constexpr size_t guard_samples = sample_rate;
constexpr unsigned max_windows = 16;
constexpr double pi = 3.14159265358979323846;

struct UnsafeBoundary : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct InvalidBeam : std::runtime_error {
  using std::runtime_error::runtime_error;
};

size_t configured_beam() {
  const auto* setting = std::getenv("STT_BEAM_SIZE");
  if (!setting)
    return 1;
  const std::string_view value(setting);
  if (value.size() != 1 || value[0] < '1' || value[0] > '5')
    throw InvalidBeam("STT_BEAM_SIZE must be a digit in 1..=5");
  return value[0] - '0';
}

bool env_enabled(const char* name, bool default_value) {
  const auto* setting = std::getenv(name);
  if (!setting)
    return default_value;
  std::string value(setting);
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
    return std::tolower(c);
  });
  return value == "1" || value == "true" || value == "yes" || value == "on";
}

bool vad_enabled() {
#ifdef WITH_SILERO_VAD
  return env_enabled("STT_VAD_FILTER", true);
#else
  return env_enabled("STT_VAD_FILTER", false);
#endif
}

std::vector<float> read_pcm() {
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
  std::vector<float> pcm;
  pcm.reserve(window_samples);
  std::array<unsigned char, 4> bytes;
  while (std::cin.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
    if (pcm.size() == max_samples)
      throw std::runtime_error("PCM exceeds the 120-second limit");
    const std::uint32_t word = std::uint32_t(bytes[0]) | (std::uint32_t(bytes[1]) << 8)
      | (std::uint32_t(bytes[2]) << 16) | (std::uint32_t(bytes[3]) << 24);
    float sample;
    std::memcpy(&sample, &word, sizeof(sample));
    if (!std::isfinite(sample))
      throw std::runtime_error("non-finite PCM sample");
    pcm.push_back(sample);
  }
  if (!std::cin.eof() || std::cin.gcount() != 0 || pcm.empty())
    throw std::runtime_error("expected nonempty mono 16 kHz float32 little-endian PCM");
  return pcm;
}

double mel_to_hz(double mel) {
  // Slaney is linear below 1 kHz and logarithmic above it.
  return mel < 15 ? mel * (200.0 / 3.0) : 1000 * std::exp((mel - 15) * std::log(6.4) / 27);
}

std::vector<float> log_mel(std::vector<float> pcm) {
  pcm.resize(window_samples, 0);
  std::array<float, fft_size> window{};
  for (int i = 0; i < fft_size; ++i)
    window[i] = (1 - std::cos(2 * pi * i / fft_size)) / 2;

  // Compute the real half of a 400-point DFT. Bounded to one 30 s window.
  std::vector<std::array<float, fft_size>> cosine(frequencies), sine(frequencies);
  for (int f = 0; f < frequencies; ++f)
    for (int i = 0; i < fft_size; ++i) {
      const double phase = 2 * pi * f * i / fft_size;
      cosine[f][i] = std::cos(phase);
      sine[f][i] = std::sin(phase);
    }

  std::array<double, bins + 2> edges{};
  const double max_mel = 15 + std::log(8.0) * 27 / std::log(6.4);
  for (int b = 0; b < bins + 2; ++b)
    edges[b] = mel_to_hz(b * max_mel / (bins + 1));
  std::array<std::vector<std::pair<int, float>>, bins> filters;
  for (int b = 0; b < bins; ++b)
    for (int f = 0; f < frequencies; ++f) {
      const double hz = f * (sample_rate / fft_size);
      const double weight = std::min(
        (hz - edges[b]) / (edges[b + 1] - edges[b]),
        (edges[b + 2] - hz) / (edges[b + 2] - edges[b + 1]));
      if (weight > 0)
        filters[b].emplace_back(f, weight * 2 / (edges[b + 2] - edges[b]));
    }

  std::vector<float> mel(bins * frames);
  float peak = -10;
  for (int t = 0; t < frames; ++t) {
    std::array<float, fft_size> frame{};
    bool silent = true;
    for (int i = 0; i < fft_size; ++i) {
      int index = t * hop + i - fft_size / 2;
      if (index < 0)
        index = -index;
      else if (index >= window_samples)
        index = 2 * (window_samples - 1) - index;
      frame[i] = pcm[index] * window[i];
      silent &= frame[i] == 0;
    }
    std::array<float, frequencies> power{};
    if (!silent)
      for (int f = 0; f < frequencies; ++f) {
        float re = 0, im = 0;
        for (int i = 0; i < fft_size; ++i) {
          re += frame[i] * cosine[f][i];
          im += frame[i] * sine[f][i];
        }
        power[f] = re * re + im * im;
      }
    for (int b = 0; b < bins; ++b) {
      float energy = 0;
      for (const auto& [f, weight] : filters[b])
        energy += power[f] * weight;
      const float log_energy = std::log10(std::max(energy, 1e-10f));
      if (!std::isfinite(log_energy))
        throw std::runtime_error("PCM energy is out of range");
      mel[b * frames + t] = log_energy;
      peak = std::max(peak, log_energy);
    }
  }
  for (float& value : mel)
    value = (std::max(peak - 8, value) + 4) / 4;
  return mel;
}

std::string decode_text(const std::vector<std::string>& tokens, const std::vector<size_t>& ids,
                        size_t first_special_id, size_t begin, size_t end) {
  // Inverse ByteLevel decoder from the pinned tokenizer's vocabulary.
  std::array<int, 324> byte_for_code_point;
  byte_for_code_point.fill(-1);
  unsigned next = 256;
  for (unsigned byte = 0; byte < 256; ++byte) {
    const bool preserved = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172)
      || (byte >= 174);
    byte_for_code_point[preserved ? byte : next++] = byte;
  }
  std::string text;
  for (size_t t = begin; t < end; ++t) {
    if (ids.at(t) >= first_special_id)
      continue;
    const auto& token = tokens[t];
    for (size_t i = 0; i < token.size(); ++i) {
      unsigned code = static_cast<unsigned char>(token[i]);
      if (code >= 128) {
        if ((code & 0xe0) != 0xc0 || i + 1 == token.size())
          throw std::runtime_error("unexpected token outside the ByteLevel vocabulary");
        const unsigned tail = static_cast<unsigned char>(token[++i]);
        if ((tail & 0xc0) != 0x80)
          throw std::runtime_error("invalid UTF-8 token");
        code = ((code & 0x1f) << 6) | (tail & 0x3f);
      }
      if (code >= byte_for_code_point.size() || byte_for_code_point[code] < 0)
        throw std::runtime_error("unmapped ByteLevel code point");
      text.push_back(static_cast<char>(byte_for_code_point[code]));
    }
  }
  constexpr std::string_view whitespace = " \t\n\r\f\v";
  const auto first = text.find_first_not_of(whitespace);
  return first == std::string::npos ? "" : text.substr(first, text.find_last_not_of(whitespace) - first + 1);
}

void append_text(std::string& text, const std::string& segment) {
  if (!segment.empty()) {
    if (!text.empty())
      text += ' ';
    text += segment;
  }
}

struct Decode {
  ctranslate2::models::WhisperGenerationResult result;
  float average_logprob;
  float temperature;
};

constexpr float min_logprob = -1.f;
constexpr float no_speech_threshold = .6f;
constexpr size_t max_tokens = 448, max_previous_tokens = max_tokens / 2 - 1;

bool repetitive(const std::string& text) {
  uLongf length = compressBound(text.size());
  std::vector<Bytef> compressed(length);
  if (compress(compressed.data(), &length, reinterpret_cast<const Bytef*>(text.data()), text.size())
      != Z_OK)
    throw std::runtime_error("could not calculate zlib compression ratio");
  return static_cast<double>(text.size()) / length > 2.4;
}

Decode generate_with_fallback(ctranslate2::models::Whisper& whisper,
                              const ctranslate2::StorageView& encoded,
                              const std::vector<size_t>& prompt,
                              size_t beam, size_t first_special) {
  constexpr std::array<float, 6> temperatures{0, .2f, .4f, .6f, .8f, 1.f};
  std::optional<Decode> best;
  bool best_is_repetitive = true;
  for (const auto temperature : temperatures) {
    ctranslate2::models::WhisperOptions options;
    options.beam_size = beam;
    options.max_length = max_tokens;
    options.return_scores = true;
    options.return_no_speech_prob = true;
    if (temperature > 0) {
      options.beam_size = 1;
      options.num_hypotheses = 5;
      options.sampling_topk = 0;
      options.sampling_temperature = temperature;
    }
    auto result = whisper.generate(encoded, std::vector<std::vector<size_t>>{prompt}, options)
      .at(0).get();
    const auto& ids = result.sequences_ids.at(0);
    const float average = result.scores.at(0) * ids.size() / (ids.size() + 1);
    const bool repeats = repetitive(decode_text(result.sequences.at(0), ids, first_special, 0, ids.size()));
    const bool low_confidence = average < min_logprob;
    const bool silence = low_confidence && result.no_speech_prob > no_speech_threshold;
    Decode candidate{std::move(result), average, temperature};
    if (silence || (!low_confidence && !repeats))
      return candidate;
    if (!best || (best_is_repetitive && !repeats)
        || (best_is_repetitive == repeats && average > best->average_logprob)) {
      best = std::move(candidate);
      best_is_repetitive = repeats;
    }
  }
  // The reference uses the last attempted temperature for prompt reset
  // even if it selects a hypothesis from an earlier attempt.
  best->temperature = temperatures.back();
  return std::move(*best);
}

std::pair<size_t, size_t> commit_timestamped_prefix(
    const ctranslate2::models::WhisperGenerationResult& result,
    size_t first_special, size_t first_timestamp, std::string& text) {
  const auto& ids = result.sequences_ids.at(0);
  const auto& tokens = result.sequences.at(0);
  size_t seek = 0;
  size_t begin = 0;
  // Each pair encloses one segment. Commit only closed, monotonic segments
  // ending before the right edge; retry the rest starting at the last end.
  while (begin < ids.size() && ids[begin] >= first_timestamp) {
    const auto start = (ids[begin] - first_timestamp) * timestamp_samples;
    size_t end = begin + 1;
    while (end < ids.size() && ids[end] < first_timestamp)
      ++end;
    if (end == ids.size())
      break;
    const auto stop = (ids[end] - first_timestamp) * timestamp_samples;
    if (start < seek || stop <= start || stop > window_samples - guard_samples)
      break;
    const auto segment = decode_text(tokens, ids, first_special, begin + 1, end);
    if (segment.empty())
      break;
    append_text(text, segment);
    seek = stop;
    begin = end + 1;
  }
  if (seek == 0)
    throw UnsafeBoundary("no complete timestamp segment before window edge");
  return {seek, begin};
}
constexpr std::uint32_t max_language_bytes = 16;
constexpr std::uint64_t max_pcm_bytes = static_cast<std::uint64_t>(max_samples) * sizeof(float);

bool read_exact(char* destination, size_t size) {
  size_t offset = 0;
  while (offset < size) {
    std::cin.read(destination + offset, static_cast<std::streamsize>(size - offset));
    const auto count = std::cin.gcount();
    if (count > 0)
      offset += static_cast<size_t>(count);
    if (offset == size)
      return true;
    if (std::cin.eof())
      return false;
    if (!std::cin)
      throw std::runtime_error("failed reading server frame");
  }
  return true;
}

std::uint32_t read_u32(const std::array<unsigned char, 4>& bytes) {
  return std::uint32_t(bytes[0]) | (std::uint32_t(bytes[1]) << 8)
    | (std::uint32_t(bytes[2]) << 16) | (std::uint32_t(bytes[3]) << 24);
}

std::uint64_t read_u64(const std::array<unsigned char, 8>& bytes) {
  std::uint64_t value = 0;
  for (unsigned i = 0; i < bytes.size(); ++i)
    value |= std::uint64_t(bytes[i]) << (8 * i);
  return value;
}

void write_u32(std::uint32_t value) {
  std::array<unsigned char, 4> bytes{
    static_cast<unsigned char>(value), static_cast<unsigned char>(value >> 8),
    static_cast<unsigned char>(value >> 16), static_cast<unsigned char>(value >> 24)};
  std::cout.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

std::vector<float> decode_server_pcm(const std::vector<unsigned char>& bytes) {
  if (bytes.empty() || bytes.size() % sizeof(float) != 0)
    throw std::runtime_error("server PCM frame must be nonempty and a multiple of 4 bytes");
  std::vector<float> pcm(bytes.size() / sizeof(float));
  for (size_t i = 0; i < pcm.size(); ++i) {
    const std::uint32_t word = std::uint32_t(bytes[4 * i])
      | (std::uint32_t(bytes[4 * i + 1]) << 8) | (std::uint32_t(bytes[4 * i + 2]) << 16)
      | (std::uint32_t(bytes[4 * i + 3]) << 24);
    std::memcpy(&pcm[i], &word, sizeof(float));
    if (!std::isfinite(pcm[i]))
      throw std::runtime_error("non-finite PCM sample");
  }
  return pcm;
}

std::string transcribe(ctranslate2::models::Whisper& whisper,
                       const ctranslate2::models::WhisperModel& whisper_model,
                       std::string_view requested, std::vector<float> pcm,
                       size_t beam, bool condition) {
  const auto& vocab = whisper_model.get_vocabulary();
  if (!requested.empty() && (requested.size() < 2 || requested.size() > 3
      || !std::all_of(requested.begin(), requested.end(), [](char c) { return c >= 'a' && c <= 'z'; })))
    throw std::runtime_error("invalid Whisper language code");
  const bool vad = vad_enabled();
  if (vad) {
#ifdef WITH_SILERO_VAD
    pcm = silero::filter(pcm);
#else
    throw std::runtime_error("STT_VAD_FILTER requires a Silero-enabled worker build");
#endif
  }
  const bool long_audio = pcm.size() > window_samples;
  const auto requested_token = "<|" + std::string(requested) + "|>";
  if (!requested.empty() && !vocab.contains(requested_token))
    throw std::runtime_error("language token not found in the Whisper model");
  auto lang = requested.empty() ? std::string{} : requested_token;
  float probability = 1.0f;
  if (pcm.empty() && lang.empty()) {
    const auto encoded = whisper.encode(ctranslate2::StorageView({1, bins, frames}, log_mel({})), false).get();
    std::tie(lang, probability) = whisper.detect_language(encoded).at(0).get().at(0);
  }
  std::string text;
  const auto first_special = vocab.to_id("<|endoftext|>");
  const auto first_timestamp = vocab.to_id("<|0.00|>");
  std::vector<size_t> previous;
  unsigned windows = 0;
  for (size_t offset = 0; offset < pcm.size();) {
    if (++windows > max_windows)
      throw UnsafeBoundary("timestamp window budget exhausted");
    if (long_audio && !vad) {
      const auto nonzero = std::find_if(pcm.begin() + offset, pcm.end(), [](float x) { return x != 0; });
      if (nonzero == pcm.end() && (!lang.empty() || offset != 0))
        break;
      const auto zeros = static_cast<size_t>(nonzero - (pcm.begin() + offset));
      if (zeros > sample_rate / 2)
        offset += zeros - sample_rate / 2;
    }
    const size_t size = std::min<size_t>(pcm.size() - offset, window_samples);
    const bool final = offset + size == pcm.size();
    auto begin = pcm.begin() + offset;
    const bool exact_silence = std::all_of(begin, begin + size, [](float x) { return x == 0; });
    const auto mel = log_mel(std::vector<float>(begin, begin + size));
    const auto encoded = whisper.encode(ctranslate2::StorageView({1, bins, frames}, mel), false).get();
    if (lang.empty())
      std::tie(lang, probability) = whisper.detect_language(encoded).at(0).get().at(0);
    std::vector<size_t> prompt;
    if (!previous.empty()) {
      prompt.push_back(vocab.to_id("<|startofprev|>"));
      prompt.insert(prompt.end(), previous.begin(), previous.end());
    }
    prompt.push_back(vocab.to_id("<|startoftranscript|>"));
    prompt.push_back(vocab.to_id(lang));
    prompt.push_back(vocab.to_id("<|transcribe|>"));
    if (final)
      prompt.push_back(vocab.to_id("<|notimestamps|>"));
    if (final && exact_silence)
      break;
    const auto decoded = generate_with_fallback(whisper, encoded, prompt, beam, first_special);
    const auto& result = decoded.result;
    const auto& ids = result.sequences_ids.at(0);
    const bool no_speech = result.no_speech_prob > no_speech_threshold
      && decoded.average_logprob <= min_logprob;
    if (final) {
      if (long_audio && ids.size() >= max_tokens - prompt.size())
        throw UnsafeBoundary("final window reached the token budget");
      if (!no_speech)
        append_text(text, decode_text(result.sequences.at(0), ids, first_special, 0, ids.size()));
      break;
    }
    const auto [advance, committed] = commit_timestamped_prefix(result, first_special, first_timestamp, text);
    offset += advance;
    if (condition && decoded.temperature <= .5f) {
      previous.insert(previous.end(), ids.begin(), ids.begin() + committed);
      if (previous.size() > max_previous_tokens)
        previous.erase(previous.begin(), previous.end() - max_previous_tokens);
    } else {
      previous.clear();
    }
  }
  std::ostringstream response;
  response << lang.substr(2, lang.size() - 4) << '\n' << std::setprecision(9) << probability << '\n' << text;
  return response.str();
}

}  // namespace

#if 0
int main(int argc, char** argv) try {
  using namespace ctranslate2;
  if (argc != 3)
    throw std::runtime_error("usage: whisper-worker MODEL LANGUAGE (empty for auto); PCM on stdin");
  const std::string_view requested(argv[2]);
  if (!requested.empty() && (requested.size() < 2 || requested.size() > 3
      || !std::all_of(requested.begin(), requested.end(), [](char c) { return c >= 'a' && c <= 'z'; })))
    throw std::runtime_error("invalid Whisper language code");

  const auto beam = configured_beam();
  const bool condition = env_enabled("STT_CONDITION_ON_PREVIOUS_TEXT", false);
  auto pcm = read_pcm();
  // CUDA stub diagnostics must not corrupt the stdout wire protocol.
  set_log_level(LogLevel::Warning);
  const bool vad = vad_enabled();
  if (vad) {
#ifdef WITH_SILERO_VAD
    pcm = silero::filter(pcm);
#else
    throw std::runtime_error("STT_VAD_FILTER requires a Silero-enabled worker build");
#endif
  }
  const bool long_audio = pcm.size() > window_samples;

  models::ModelLoader loader(argv[1]);
  loader.device = Device::CUDA;
  loader.device_indices = {0};
  loader.compute_type = ComputeType::FLOAT16;
  const auto model = loader.load().at(0);
  if (model->device() != Device::CUDA || model->effective_compute_type() != ComputeType::FLOAT16)
    throw std::runtime_error("requires CUDA FP16");
  const auto& whisper_model = dynamic_cast<const models::WhisperModel&>(*model);
  const auto& vocab = whisper_model.get_vocabulary();
  models::Whisper whisper(model);
  if (!whisper.is_multilingual() || whisper.n_mels() != bins)
    throw std::runtime_error("requires the pinned multilingual large-v3 model");

  const auto requested_token = "<|" + std::string(requested) + "|>";
  if (!requested.empty() && !vocab.contains(requested_token))
    throw std::runtime_error("language token not found in the Whisper model");
  auto lang = requested.empty() ? std::string{} : requested_token;
  float probability = 1.0f;
  if (pcm.empty() && lang.empty()) {
    // Match automatic metadata on the padded empty post-VAD audio.
    const auto encoded = whisper.encode(StorageView({1, bins, frames}, log_mel({})), false).get();
    std::tie(lang, probability) = whisper.detect_language(encoded).at(0).get().at(0);
  }
  std::string text;
  const auto first_special = vocab.to_id("<|endoftext|>");
  const auto first_timestamp = vocab.to_id("<|0.00|>");
  std::vector<size_t> previous;
  unsigned windows = 0;
  for (size_t offset = 0; offset < pcm.size();) {
    if (++windows > max_windows)
      throw UnsafeBoundary("timestamp window budget exhausted");
    if (long_audio && !vad) {
      // Advance only over verified digital zeros, retaining 0.5 s of lead-in.
      // If the complete input is zero, still obtain the usual auto metadata.
      const auto nonzero = std::find_if(pcm.begin() + offset, pcm.end(), [](float x) { return x != 0; });
      if (nonzero == pcm.end() && (!lang.empty() || offset != 0))
        break;
      const auto zeros = static_cast<size_t>(nonzero - (pcm.begin() + offset));
      if (zeros > sample_rate / 2)
        offset += zeros - sample_rate / 2;
    }
    const size_t size = std::min<size_t>(pcm.size() - offset, window_samples);
    const bool final = offset + size == pcm.size();
    auto begin = pcm.begin() + offset;
    const bool exact_silence = std::all_of(begin, begin + size, [](float x) { return x == 0; });
    const auto mel = log_mel(std::vector<float>(begin, begin + size));
    const auto encoded = whisper.encode(StorageView({1, bins, frames}, mel), false).get();
    if (lang.empty())
      std::tie(lang, probability) = whisper.detect_language(encoded).at(0).get().at(0);

    // Keep the qualified short path (including explicit multilingual prompts)
    // and use timestamps only for windows that have audio beyond their edge.
    std::vector<size_t> prompt;
    if (!previous.empty()) {
      prompt.push_back(vocab.to_id("<|startofprev|>"));
      prompt.insert(prompt.end(), previous.begin(), previous.end());
    }
    prompt.push_back(vocab.to_id("<|startoftranscript|>"));
    prompt.push_back(vocab.to_id(lang));
    prompt.push_back(vocab.to_id("<|transcribe|>"));
    if (final)
      prompt.push_back(vocab.to_id("<|notimestamps|>"));
    if (final && exact_silence)
      break;
    const auto decoded = generate_with_fallback(whisper, encoded, prompt, beam, first_special);
    const auto& result = decoded.result;
    const auto& ids = result.sequences_ids.at(0);
    const bool no_speech = result.no_speech_prob > no_speech_threshold
      && decoded.average_logprob <= min_logprob;
    if (final) {
      if (long_audio && ids.size() >= max_tokens - prompt.size())
        throw UnsafeBoundary("final window reached the token budget");
      if (!no_speech)
        append_text(text, decode_text(result.sequences.at(0), ids, first_special, 0, ids.size()));
      break;
    }
    // A low score is not permission to skip a non-final window: doing so
    // could lose speech clipped at its right edge.
    const auto [advance, committed] = commit_timestamped_prefix(result, first_special, first_timestamp, text);
    offset += advance;
    if (condition && decoded.temperature <= .5f) {
      previous.insert(previous.end(), ids.begin(), ids.begin() + committed);
      if (previous.size() > max_previous_tokens)
        previous.erase(previous.begin(), previous.end() - max_previous_tokens);
    } else {
      previous.clear();
    }
  }
  std::cout << lang.substr(2, lang.size() - 4) << '\n' << std::setprecision(9)
            << probability << '\n' << text;
} catch (const UnsafeBoundary& e) {
  std::cerr << "Whisper native worker: " << e.what() << '\n';
  return 3;
} catch (const InvalidBeam& e) {
  std::cerr << "Whisper native worker: " << e.what() << '\n';
  return 4;
} catch (const std::exception& e) {
  std::cerr << "Whisper native worker: " << e.what() << '\n';
  return 1;
}
#endif

int main(int argc, char** argv) try {
  using namespace ctranslate2;
  const bool server = argc == 3 && std::string_view(argv[1]) == "--server";
  if (!server && argc != 3)
    throw std::runtime_error("usage: whisper-worker MODEL LANGUAGE (empty for auto); PCM on stdin\n"
                             "   or: whisper-worker --server MODEL");
  const std::string model_path = server ? argv[2] : argv[1];
  const auto beam = configured_beam();
  const bool condition = env_enabled("STT_CONDITION_ON_PREVIOUS_TEXT", false);
  set_log_level(LogLevel::Warning);
  models::ModelLoader loader(model_path);
  loader.device = Device::CUDA;
  loader.device_indices = {0};
  loader.compute_type = ComputeType::FLOAT16;
  const auto model = loader.load().at(0);
  if (model->device() != Device::CUDA || model->effective_compute_type() != ComputeType::FLOAT16)
    throw std::runtime_error("requires CUDA FP16");
  const auto& whisper_model = dynamic_cast<const models::WhisperModel&>(*model);
  models::Whisper whisper(model);
  if (!whisper.is_multilingual() || whisper.n_mels() != bins)
    throw std::runtime_error("requires the pinned multilingual large-v3 model");

  if (!server) {
    const auto response = transcribe(whisper, whisper_model, argv[2], read_pcm(), beam, condition);
    std::cout << response;
    return 0;
  }
  while (true) {
    if (std::cin.peek() == std::char_traits<char>::eof()) {
      if (std::cin.eof())
        return 0;
      throw std::runtime_error("failed reading server frame");
    }
    std::array<unsigned char, 4> language_size_bytes;
    if (!read_exact(reinterpret_cast<char*>(language_size_bytes.data()), language_size_bytes.size()))
      throw std::runtime_error("truncated server language length");
    const auto language_size = read_u32(language_size_bytes);
    if (language_size > max_language_bytes)
      throw std::runtime_error("server language frame is oversized");
    std::string language(language_size, '\0');
    if (!read_exact(language.data(), language.size()))
      throw std::runtime_error("truncated server language frame");
    std::array<unsigned char, 8> pcm_size_bytes;
    if (!read_exact(reinterpret_cast<char*>(pcm_size_bytes.data()), pcm_size_bytes.size()))
      throw std::runtime_error("truncated server PCM length");
    const auto pcm_size = read_u64(pcm_size_bytes);
    if (pcm_size == 0 || pcm_size > max_pcm_bytes || pcm_size % sizeof(float) != 0)
      throw std::runtime_error("server PCM frame is oversized or malformed");
    std::vector<unsigned char> pcm_bytes(static_cast<size_t>(pcm_size));
    if (!read_exact(reinterpret_cast<char*>(pcm_bytes.data()), pcm_bytes.size()))
      throw std::runtime_error("truncated server PCM frame");
    const auto response = transcribe(whisper, whisper_model, language,
                                     decode_server_pcm(pcm_bytes), beam, condition);
    if (response.size() > std::numeric_limits<std::uint32_t>::max())
      throw std::runtime_error("server response is oversized");
    write_u32(static_cast<std::uint32_t>(response.size()));
    std::cout.write(response.data(), static_cast<std::streamsize>(response.size()));
    std::cout.flush();
    if (!std::cout)
      throw std::runtime_error("failed writing server response");
  }
} catch (const UnsafeBoundary& e) {
  std::cerr << "Whisper native worker: " << e.what() << '\n';
  return 3;
} catch (const InvalidBeam& e) {
  std::cerr << "Whisper native worker: " << e.what() << '\n';
  return 4;
} catch (const std::exception& e) {
  std::cerr << "Whisper native worker: " << e.what() << '\n';
  return 1;
}
