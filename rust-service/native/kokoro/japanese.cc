// Cutlet-compatible subset, adapted from Misaki 0.9.4 (Apache-2.0) and
// Cutlet (MIT, Copyright (c) 2020 Paul O'Leary McCann). See JAPANESE-USAGE.txt.
#include "japanese.h"

#include <mecab.h>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/ustring.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kokoro::japanese {
namespace {
using Text = std::u32string;
using View = std::u32string_view;
constexpr std::size_t max_input_bytes = 1600;
constexpr std::size_t max_input_chars = 400;
constexpr std::size_t max_phonemes = 510;

icu::UnicodeString unicode(std::string_view utf8) {
  // u_strFromUTF8 is strict, unlike UnicodeString::fromUTF8.
  std::vector<UChar> chars(utf8.size() + 1);
  int32_t size = 0;
  UErrorCode error = U_ZERO_ERROR;
  u_strFromUTF8(chars.data(), chars.size(), &size, utf8.data(), utf8.size(), &error);
  if (U_FAILURE(error)) throw std::invalid_argument("invalid UTF-8");
  return icu::UnicodeString(chars.data(), size);
}

Text scalars(const icu::UnicodeString& utf16) {
  Text result;
  for (int32_t i = 0; i < utf16.length();) {
    const auto cp = utf16.char32At(i);
    result += cp;
    i += U16_LENGTH(cp);
  }
  return result;
}

Text decode(std::string_view utf8) { return scalars(unicode(utf8)); }

Text decode_asset(std::string_view utf8) {
  try { return decode(utf8); }
  catch (const std::invalid_argument&) { throw std::runtime_error("invalid UTF-8 in Japanese assets"); }
}

std::string encode(View text) {
  icu::UnicodeString utf16;
  for (const auto cp : text) utf16.append(static_cast<UChar32>(cp));
  std::string utf8;
  return utf16.toUTF8String(utf8);
}

bool has(View chars, char32_t c) { return chars.find(c) != View::npos; }
bool digit(char32_t c) { return c >= U'0' && c <= U'9'; }
bool latin(char32_t c) {
  return (c >= U'A' && c <= U'Z') || (c >= U'a' && c <= U'z');
}
bool kana(char32_t c) {
  return (c >= U'ぁ' && c <= U'ゖ') || (c >= U'ァ' && c <= U'ヺ') || c == U'ー';
}
bool punctuation(char32_t c) { return has(U"!\"(),.:;?—“”…「」『』《》【】«»・〜。、", c); }

Text integer(View digits) {
  if (digits.size() > 4 || (digits.size() > 1 && digits.front() == U'0'))
    throw std::invalid_argument("only integers 0–9999 without leading zeroes are supported");
  constexpr std::array<View, 10> ones{
      U"ゼロ", U"いち", U"に", U"さん", U"よん", U"ご", U"ろく", U"なな", U"はち", U"きゅう"};
  if (digits == U"0") return Text(ones[0]);
  Text result;
  for (std::size_t i = 0; i < digits.size(); ++i) {
    const auto n = digits[i] - U'0';
    if (!n) continue;
    switch (digits.size() - i) {
      case 4:
        if (n == 3) result += U"さんぜん";
        else if (n == 8) result += U"はっせん";
        else { if (n != 1) result += ones[n]; result += U"せん"; }
        break;
      case 3:
        if (n == 3) result += U"さんびゃく";
        else if (n == 6) result += U"ろっぴゃく";
        else if (n == 8) result += U"はっぴゃく";
        else { if (n != 1) result += ones[n]; result += U"ひゃく"; }
        break;
      case 2:
        if (n != 1) result += ones[n];
        result += U"じゅう";
        break;
      case 1: result += ones[n]; break;
    }
  }
  return result;
}

Text normalize(std::string_view input) {
  if (input.size() > max_input_bytes) throw std::invalid_argument("Japanese chunk too long");
  const auto raw = scalars(unicode(input));
  if (raw.size() > max_input_chars) throw std::invalid_argument("Japanese chunk too long");
  icu::UnicodeString width_input;
  for (std::size_t i = 0; i < raw.size(); ++i) {
    auto c = raw[i];
    if (has(U"\n\r\v\f\u0085\u2028\u2029", c) || (u_iscntrl(c) && c != U'\t'))
      throw std::invalid_argument("expected a single line without control characters");
    if (c >= U'ㇰ' && c <= U'ㇿ') c = U"クシストヌハヒフヘホムラリルレロ"[c - U'ㇰ'];
    // Don't turn superscripts, circled digits, or other numeric symbols into integers.
    if (u_getIntPropertyValue(c, UCHAR_NUMERIC_TYPE) != U_NT_NONE &&
        !(digit(c) || (c >= U'０' && c <= U'９') || u_hasBinaryProperty(c, UCHAR_IDEOGRAPHIC)))
      throw std::invalid_argument("unsupported numeric character");
    width_input.append(static_cast<UChar32>(c));
  }
  UErrorCode error = U_ZERO_ERROR;
  const auto* nfkc = icu::Normalizer2::getNFKCInstance(error);
  icu::UnicodeString normalized;
  if (U_SUCCESS(error)) nfkc->normalize(width_input, normalized, error);
  if (U_FAILURE(error)) throw std::runtime_error("ICU normalization failed");
  const auto text = scalars(normalized);
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (!has(U"〜~—", text[i])) continue;
    auto next = i + 1;
    while (next < text.size() && u_isUWhiteSpace(text[next])) ++next;
    if (next < text.size() && digit(text[next]))
      throw std::invalid_argument("numeric ranges are unsupported");
  }
  Text out;
  bool seen_text = false;
  for (std::size_t i = 0; i < text.size();) {
    const auto c = text[i];
    if (u_isUWhiteSpace(c)) { out += U' '; ++i; continue; }
    if (!digit(c)) {
      if (!kana(c) && !u_hasBinaryProperty(c, UCHAR_IDEOGRAPHIC) &&
          !has(U"々", c) && !punctuation(c) && !latin(c))
        throw std::invalid_argument("unsupported character: " + encode(View(&c, 1)));
      out += c;
      seen_text |= !punctuation(c);
      ++i;
      continue;
    }
    std::size_t end = i + 1;
    while (end < text.size() && digit(text[end])) ++end;
    if ((i && latin(text[i - 1])) || (end < text.size() && latin(text[end])) ||
        (i && text[i - 1] == U'.') ||
        (end + 1 < text.size() && has(U".,:", text[end]) && digit(text[end + 1])))
      throw std::invalid_argument("complex numeric notation is unsupported");
    out += U' ';
    out += integer(View(text).substr(i, end - i));
    seen_text = true;
    i = end;
  }
  if (!seen_text) throw std::invalid_argument("no Japanese speech text");
  return out;
}

struct Tables {
  std::unordered_map<Text, Text> kana_to_ipa;
  std::unordered_set<Text> groups;

  explicit Tables(const std::filesystem::path& dir) {
    std::ifstream map(dir / "cutlet-kana.tsv"), words(dir / "ja_words.txt");
    if (!map || !words) throw std::runtime_error("missing Japanese Cutlet tables");
    std::string line;
    while (std::getline(map, line)) {
      const auto tab = line.find('\t');
      if (tab == std::string::npos) throw std::runtime_error("invalid Japanese kana table");
      kana_to_ipa.emplace(decode_asset(line.substr(0, tab)), decode_asset(line.substr(tab + 1)));
    }
    while (std::getline(words, line)) if (!line.empty()) groups.emplace(decode_asset(line));
    if (map.bad() || words.bad() || kana_to_ipa.size() != 164 || groups.size() != 147571)
      throw std::runtime_error("unexpected Misaki 0.9.4 tables");
  }

  const Text* lookup(View key) const {
    const auto it = kana_to_ipa.find(Text(key));
    return it == kana_to_ipa.end() ? nullptr : &it->second;
  }
};

struct Word {
  Text surface;
  Text hira;
  unsigned type;
};

std::string_view feature(std::string_view csv, unsigned index) {
  // Honor commas quoted within preceding fields, even though the target
  // UniDic pron and kana fields are normally unquoted.
  std::size_t start = 0;
  unsigned field = 0;
  bool quoted = false;
  for (std::size_t i = 0; i <= csv.size(); ++i) {
    if (i < csv.size() && csv[i] == '"') quoted = !quoted;
    if (i == csv.size() || (!quoted && csv[i] == ',')) {
      if (field++ == index) {
        auto value = csv.substr(start, i - start);
        if (value.size() >= 2 && value.front() == '"' && value.back() == '"') {
          value.remove_prefix(1);
          value.remove_suffix(1);
        }
        return value;
      }
      start = i + 1;
    }
  }
  return {};
}

std::vector<Word> lex(const std::filesystem::path& dir, const std::string& input) {
  std::string path = dir.string();
  char name[] = "mecab", rc_arg[] = "-r", rc[] = "/dev/null", dir_arg[] = "-d";
  char* argv[] = {name, rc_arg, rc, dir_arg, path.data()};
  std::unique_ptr<mecab_t, decltype(&mecab_destroy)> tagger(mecab_new(5, argv), mecab_destroy);
  if (!tagger) throw std::runtime_error(std::string("MeCab init: ") + mecab_strerror(nullptr));
  const auto* dic = mecab_dictionary_info(tagger.get());
  if (!dic || dic->next || dic->version != 102 || dic->size != 878989 ||
      dic->lsize != 15626 || dic->rsize != 15388 || std::string_view(dic->charset) != "utf8")
    throw std::runtime_error("expected full UniDic 3.1.0 (UTF-8)");
  const auto* node = mecab_sparse_tonode2(tagger.get(), input.data(), input.size());
  if (!node) throw std::runtime_error(std::string("MeCab parse: ") + mecab_strerror(tagger.get()));
  std::vector<Word> result;
  for (; node; node = node->next) {
    if (node->stat == MECAB_BOS_NODE || node->stat == MECAB_EOS_NODE) continue;
    auto surface = decode({node->surface, node->length});
    const bool marks = !surface.empty() &&
        std::all_of(surface.begin(), surface.end(), punctuation);
    const bool ascii = std::all_of(surface.begin(), surface.end(),
                                   [](char32_t c) { return c < 128; });
    if (ascii && !marks && surface != U"AI")
      throw std::invalid_argument("unsupported MeCab word: " + encode(surface));
    Text hira;
    const unsigned type =
        node->stat != MECAB_UNK_NODE || node->char_type == 7 ? 6 : node->char_type;
    if (!marks && !ascii) {
      auto read = feature(node->feature, 9);  // UniDic pron
      if (read.empty()) read = feature(node->feature, 20);  // kana
      if (read == "*")
        throw std::invalid_argument("missing UniDic reading: " + encode(surface));
      hira = read.empty() ? surface : decode_asset(read);
      if (node->stat == MECAB_UNK_NODE &&
          !std::all_of(surface.begin(), surface.end(), kana))
        throw std::invalid_argument("unknown MeCab word: " + encode(surface));
      for (auto& c : hira) if (c >= U'ァ' && c <= U'ヶ') c -= 0x60;
    }
    result.push_back({std::move(surface), std::move(hira), type});
  }
  return result;
}

std::vector<Word> group(const Tables& tables, const std::vector<Word>& nodes) {
  std::vector<Word> words;
  for (std::size_t i = 0; i < nodes.size();) {
    auto j = i + 1, end = j;
    auto word = nodes[i];
    Text key = nodes[i].surface;
    for (; j < nodes.size() && nodes[j].type == word.type; ++j) {
      key += nodes[j].surface;
      if (tables.groups.count(key)) end = j + 1;
    }
    for (std::size_t k = i + 1; k < end; ++k) {
      word.surface += nodes[k].surface;
      word.hira += nodes[k].hira;
    }
    words.push_back(std::move(word));
    i = end;
  }
  return words;
}

Text phonemes(const Tables& tables, const Word& word) {
  if (word.surface == U"AI") return U"AI";  // literal reference passthrough
  if (std::all_of(word.surface.begin(), word.surface.end(), punctuation)) {
    constexpr View source = U"「『」』《》«»・〜。、【】";
    constexpr View mapped = U"““””()“” —.,[]";
    Text result;
    for (const auto c : word.surface) {
      const auto i = source.find(c);
      // Known non-ASCII punctuation has the literal pron "*", which Cutlet drops.
      if (c >= 128 && word.type != 3) continue;
      result += i == View::npos ? c : mapped[i];
    }
    return result;
  }
  if (word.hira.empty() || word.type != 6)
    throw std::invalid_argument("unsupported MeCab word: " + encode(word.surface));
  Text ipa;
  const View hira = word.hira;
  constexpr View small = U"ゃゅょぁぃぅぇぉ";
  for (std::size_t i = 0; i < hira.size(); ++i) {
    const auto c = hira[i];
    const auto next = i + 1 < hira.size() ? hira[i + 1] : U'\0';
    const auto* one = tables.lookup(hira.substr(i, 1));
    const auto* pair = i ? tables.lookup(hira.substr(i - 1, 2)) : nullptr;
    if (pair) {
      ipa += *pair;
    } else if (next && tables.lookup(hira.substr(i, 2))) {
      continue;
    } else if (has(small, next) && c != U'っ') {
      if (!one || one->empty() || !has(U"aeioɯɨ", one->back()))
        throw std::invalid_argument("unsupported small-kana sequence: " + encode(hira));
      ipa += one->substr(0, one->size() - 1) + *tables.lookup(hira.substr(i + 1, 1));
    } else if (has(small, c)) {
      if (!i || hira[i - 1] == U'っ' || has(small, hira[i - 1]))
        throw std::invalid_argument("unsupported small-kana sequence: " + encode(hira));
    } else if (c == U'ー') {
      if (!i) throw std::invalid_argument("leading kana length mark");
      ipa += U'ː';
    } else if (c == U'っ') {
      if (has(small, next)) throw std::invalid_argument("unsupported sokuon sequence");
      ipa += U'ʔ';
    } else if (c == U'ん') {
      const auto* after = next ? tables.lookup(hira.substr(i + 1, 1)) : nullptr;
      const auto onset = after && !after->empty() ? after->front() : U'\0';
      ipa += has(U"mpb", onset) ? U'm' : has(U"kɡ", onset) ? U'ŋ' :
             has(U"ɲʨʥ", onset) ? U'ɲ' : has(U"ntdɾz", onset) ? U'n' : U'ɴ';
    } else if (one) {
      ipa += *one;
    } else {
      throw std::invalid_argument("unsupported UniDic reading: " + encode(hira));
    }
  }
  if (ipa.empty()) throw std::invalid_argument("empty pronunciation: " + encode(word.surface));
  return ipa;
}

Text render(const Tables& tables, const std::vector<Word>& words) {
  struct Token { Text ipa; bool space; };
  std::vector<Token> tokens;
  for (const auto& word : words) {
    auto ipa = phonemes(tables, word);
    bool space = false;
    if ((word.surface.size() == 1 && has(U"「『«", word.surface.front())) ||
        (ipa.size() == 1 && has(U"([", ipa.front()))) {
      if (!tokens.empty()) tokens.back().space = true;
    } else if ((word.surface.size() == 1 && has(U"」』»", word.surface.front())) ||
               (ipa.size() == 1 && has(U"]).,?!:", ipa.front()))) {
      if (!tokens.empty()) tokens.back().space = false;
      space = true;
    } else {
      space = ipa != U" ";
    }
    tokens.push_back({std::move(ipa), space});
  }
  Text joined;
  for (const auto& token : tokens) {
    joined += token.ipa;
    if (token.space) joined += U' ';
  }
  Text collapsed;
  for (auto c : joined) {
    if (c == U' ' && (collapsed.empty() || collapsed.back() == U' ')) continue;
    collapsed += c == U'(' ? U'«' : c == U')' ? U'»' : c;
  }
  if (!collapsed.empty() && collapsed.back() == U' ') collapsed.pop_back();
  Text out;
  for (std::size_t i = 0; i < collapsed.size(); ++i) {
    const auto c = collapsed[i];
    if (c == U' ' && i && i + 1 < collapsed.size() &&
        ((!has(U"!\",.:;?»—…”", collapsed[i - 1]) && collapsed[i + 1] == U'ʔ') ||
         (collapsed[i - 1] == U'ʔ' && !has(U"\"«“", collapsed[i + 1])))) continue;
    out += c;
  }
  return out;
}
}  // namespace

std::string phonemize(const std::filesystem::path& unidic_dir,
                      const std::filesystem::path& tables_dir, std::string_view text) {
  const auto normalized = encode(normalize(text));
  const Tables tables(tables_dir);
  const auto out = render(tables, group(tables, lex(unidic_dir, normalized)));
  if (out.empty() || out.size() > max_phonemes)
    throw std::invalid_argument("expected 1–510 Japanese phoneme scalars in one chunk");
  return encode(out);
}
}  // namespace kokoro::japanese
