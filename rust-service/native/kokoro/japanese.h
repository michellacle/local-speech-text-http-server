#ifndef KOKORO_JAPANESE_H
#define KOKORO_JAPANESE_H

#include <filesystem>
#include <string>
#include <string_view>

namespace kokoro::japanese {

// One UTF-8 Japanese chunk. Returns raw Misaki-style phonemes, not token IDs.
// Throws std::invalid_argument for unsupported input, std::runtime_error for
// unavailable/invalid assets or frontend failures. No partial output.
std::string phonemize(const std::filesystem::path& unidic_dir,
                      const std::filesystem::path& tables_dir,
                      std::string_view text);

}  // namespace kokoro::japanese
#endif
