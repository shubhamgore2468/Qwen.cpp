#pragma once

#include <array>
#include <string>
#include <unordered_map>
#include <vector>

class QwenTokenizer {
public:
    QwenTokenizer(
        const std::string& vocab_path,
        const std::string& merges_path
    );

    std::vector<int> encode(const std::string& text);
    std::string decode(const std::vector<int>& ids);

    std::vector<std::string> pretokenize(
        const std::string& text
    );

private:
    std::unordered_map<std::string, int> vocab_;
    std::unordered_map<int, std::string> id_to_token_;
    std::unordered_map<std::string, int> merge_ranks_;

    // byte value -> unicode representation used by BPE
    std::array<std::string, 256> byte_encoder_;
    std::unordered_map<std::string, unsigned char> byte_decoder_;

    void load_vocab(const std::string& path);
    void load_merges(const std::string& path);

    void init_byte_encoder();

    std::string byte_encode(const std::string& text);

    std::vector<std::string> bpe(const std::string& token);

    std::vector<std::string> split_utf8_chars(
        const std::string& text
    );
};
