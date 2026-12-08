#include "japanese.h"

#include <array>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: japanese-trace UNIDIC_DIR TABLES_DIR < UTF8_CHUNK\n";
    return 64;
  }
  try {
    std::array<char, 1602> input{};
    std::cin.read(input.data(), input.size());
    auto size = static_cast<std::size_t>(std::cin.gcount());
    if (std::cin.bad()) throw std::runtime_error("could not read stdin");
    if (size == input.size()) throw std::invalid_argument("Japanese chunk too long");
    if (size && input[size - 1] == '\n') --size;
    const auto ipa = kokoro::japanese::phonemize(argv[1], argv[2], {input.data(), size});
    std::cout << ipa << '\n';
    return std::cout ? 0 : 1;
  } catch (const std::invalid_argument& e) {
    std::cerr << "unsupported Japanese input: " << e.what() << '\n';
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "Japanese frontend error: " << e.what() << '\n';
    return 1;
  }
}
