#include "tokenizer.h"

#include <cctype>
#include <climits>
#include <fstream>
#include <sstream>
#include <stdexcept>

QwenTokenizer::QwenTokenizer(
    const std::string& vocab_path,
    const std::string& merges_path
  ) {

  load_vocab(vocab_path);
  load_merges(merges_path);
  init_byte_encoder();
}

static std::string utf8_from_codepoint(int cp) {
    std::string out;

    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    }
    else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(
            0xC0 | ((cp >> 6) & 0x1F)
        ));

        out.push_back(static_cast<char>(
            0x80 | (cp & 0x3F)
        ));
    }
    else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(
            0xE0 | ((cp >> 12) & 0x0F)
        ));

        out.push_back(static_cast<char>(
            0x80 | ((cp >> 6) & 0x3F)
        ));

        out.push_back(static_cast<char>(
            0x80 | (cp & 0x3F)
        ));
    }

    return out;
}

void QwenTokenizer::init_byte_encoder() {
    std::vector<int> bs;

    // ! through ~
    for (int i = 33; i <= 126; ++i)
        bs.push_back(i);

    // ¡ through ¬
    for (int i = 161; i <= 172; ++i)
        bs.push_back(i);

    // ® through ÿ
    for (int i = 174; i <= 255; ++i)
        bs.push_back(i);

    std::vector<int> cs = bs;

    int n = 0;

    for (int b = 0; b < 256; ++b) {
        bool exists = false;

        for (int x : bs) {
            if (x == b) {
                exists = true;
                break;
            }
        }

        if (!exists) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }

    for (size_t i = 0; i < bs.size(); ++i) {
        
        std::string encoded = utf8_from_codepoint(cs[i]);
        byte_encoder_[bs[i]] = encoded;
        byte_decoder_[encoded] = static_cast<unsigned char>(bs[i]);
    }
}

std::string QwenTokenizer::byte_encode(
    const std::string& text
) {
    std::string out;

    for (unsigned char byte : text) {
        out += byte_encoder_[byte];
    }

    return out;
}

std::vector<std::string>
QwenTokenizer::split_utf8_chars(
    const std::string& text
) {
    std::vector<std::string> chars;

    size_t i = 0;

    while (i < text.size()) {
        unsigned char c = text[i];

        size_t len;

        if ((c & 0x80) == 0)
            len = 1;
        else if ((c & 0xE0) == 0xC0)
            len = 2;
        else if ((c & 0xF0) == 0xE0)
            len = 3;
        else
            len = 4;

        chars.push_back(text.substr(i, len));
        i += len;
    }

    return chars;
}

std::vector<std::string>
QwenTokenizer::bpe(
    const std::string& token
) {
    std::vector<std::string> word =
        split_utf8_chars(token);

    if (word.size() <= 1)
        return word;

    while (true) {
        int best_rank = INT_MAX;
        size_t best_index = 0;
        bool found = false;

        for (size_t i = 0; i + 1 < word.size(); ++i) {
            std::string key =
                word[i] + "\t" + word[i + 1];

            auto it = merge_ranks_.find(key);

            if (it != merge_ranks_.end() &&
                it->second < best_rank) {

                best_rank = it->second;
                best_index = i;
                found = true;
            }
        }

        if (!found)
            break;

        word[best_index] += word[best_index + 1];

        word.erase(
            word.begin() + best_index + 1
        );
    }

    return word;
}

void QwenTokenizer::load_vocab(
    const std::string& path
  ) {
  std::ifstream file(path);

  if (!file)
    throw std::runtime_error("Cannot open vocab " + path);

  std::string line;

  while (std::getline(file, line)) {
    if (line.empty())
      continue;

    size_t tab = line.find('\t');
    if (tab == std::string::npos)
      continue;

    std::string token = line.substr(0, tab);
    int token_id = std::stoi(line.substr(tab + 1));

    vocab_[token] = token_id;
    id_to_token_[token_id] = token;
  }
}

void QwenTokenizer::load_merges(
    const std::string& path
  ) {
  std::ifstream file(path);

  if (!file)
    throw std::runtime_error("Cannot open merges " + path);

  std::string line;
  int rank = 0;

  while (std::getline(file, line)) {
    if (line.empty())
      continue;

    std::istringstream iss(line);

    std::string left;
    std::string right;

    if (!(iss >> left >> right))
      continue;

    // separator unlikely to occur in tokens
    std::string key = left + "\t" + right;

    merge_ranks_[key] = rank++;
  }
}

static bool is_letter(char c) {
    return std::isalpha(static_cast<unsigned char>(c));
}

static bool is_digit(char c) {
    return std::isdigit(static_cast<unsigned char>(c));
}

static bool is_space(char c) {
    return std::isspace(static_cast<unsigned char>(c));
}

std::vector<std::string>
QwenTokenizer::pretokenize(const std::string& text) {
    std::vector<std::string> pieces;

    size_t i = 0;

    while (i < text.size()) {

        // -------------------------
        // 1. contractions
        // -------------------------
        if (text[i] == '\'') {
            static const std::vector<std::string> contractions = {
                "'s", "'t", "'re", "'ve",
                "'m", "'ll", "'d"
            };

            bool matched = false;

            for (const auto& c : contractions) {
                if (i + c.size() <= text.size()) {
                    std::string sub =
                        text.substr(i, c.size());

                    std::string lower = sub;

                    for (char& ch : lower)
                        ch = std::tolower(
                            static_cast<unsigned char>(ch)
                        );

                    if (lower == c) {
                        pieces.push_back(sub);
                        i += c.size();
                        matched = true;
                        break;
                    }
                }
            }

            if (matched)
                continue;
        }

        // -------------------------
        // 2. optional space + word
        // -------------------------
        if (
            text[i] == ' ' &&
            i + 1 < text.size() &&
            is_letter(text[i + 1])
        ) {
            size_t start = i++;

            while (
                i < text.size() &&
                is_letter(text[i])
            ) {
                ++i;
            }

            pieces.push_back(
                text.substr(start, i - start)
            );

            continue;
        }

        // -------------------------
        // 3. normal word
        // -------------------------
        if (is_letter(text[i])) {
            size_t start = i;

            while (
                i < text.size() &&
                is_letter(text[i])
            ) {
                ++i;
            }

            pieces.push_back(
                text.substr(start, i - start)
            );

            continue;
        }

        // -------------------------
        // 4. numbers
        // Qwen regex matches one
        // number character at a time
        // -------------------------
        if (is_digit(text[i])) {
            pieces.push_back(
                text.substr(i, 1)
            );

            ++i;
            continue;
        }

        // -------------------------
        // 5. newline
        // -------------------------
        if (
            text[i] == '\n' ||
            text[i] == '\r'
        ) {
            size_t start = i;

            while (
                i < text.size() &&
                (text[i] == '\n' ||
                 text[i] == '\r')
            ) {
                ++i;
            }

            pieces.push_back(
                text.substr(start, i - start)
            );

            continue;
        }

        // -------------------------
        // 6. whitespace
        // -------------------------
        if (is_space(text[i])) {
            size_t start = i;

            while (
                i < text.size() &&
                is_space(text[i]) &&
                text[i] != '\n' &&
                text[i] != '\r'
            ) {
                ++i;
            }

            pieces.push_back(
                text.substr(start, i - start)
            );

            continue;
        }

        // -------------------------
        // 7. punctuation
        // -------------------------
        {
            size_t start = i;

            while (
                i < text.size() &&
                !is_letter(text[i]) &&
                !is_digit(text[i]) &&
                !is_space(text[i])
            ) {
                ++i;
            }

            pieces.push_back(
                text.substr(start, i - start)
            );
        }
    }

    return pieces;
}

std::vector<int> QwenTokenizer::encode(const std::string& text) {
  std::vector<int> ids;

  for (const std::string& piece : pretokenize(text)) {
    std::string encoded = byte_encode(piece);

    for (const std::string& s : bpe(encoded)) {
      auto it = vocab_.find(s);
      if (it == vocab_.end())
        throw std::runtime_error("unknown token piece: " + s);
      ids.push_back(it->second);
    }
  }

  return ids;
}

std::string QwenTokenizer::decode(const std::vector<int>& ids) {
  std::string out;

  // 1. IDs -> BPE token strings

  for (int id : ids) {
    auto it = id_to_token_.find(id);
    if (it == id_to_token_.end())
      throw std::runtime_error("unknown token id: " + std::to_string(id));
    out += it->second;

  }
  // 2. Split byte-level Unicode representation
  auto chars = split_utf8_chars(out);

  // 3. Unicode representation -> original bytes
  std::string output;

  for (const auto& ch : chars) {
        auto it = byte_decoder_.find(ch);

        if (it == byte_decoder_.end()) {
            throw std::runtime_error(
                "Unknown byte token during decode"
            );
        }

        output.push_back(
            static_cast<char>(it->second)
        );
    }

  return output;
}
