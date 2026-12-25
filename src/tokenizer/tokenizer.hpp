#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mge {

class Tokenizer {
public:
    /**
     * @brief Loads a HuggingFace `tokenizer.json` BPE vocabulary, merges, special tokens, and PCRE2 regex.
     * @param tokenizer_json_path Path to `tokenizer.json`.
     */
    explicit Tokenizer(const std::string& tokenizer_json_path);
    ~Tokenizer();

    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    /**
     * @brief Encodes UTF-8 text into model token IDs using PCRE2 JIT pre-tokenization and byte-level BPE.
     * @param text Input text slice.
     * @param add_bos If true, prepends `bos_id()`.
     * @param parse_special If true, matches added/special tokens via longest-match trie before BPE.
     * @return Sequence of token IDs.
     */
    std::vector<int32_t> encode(
        std::string_view text,
        bool add_bos = false,
        bool parse_special = true
    ) const;

    /**
     * @brief Decodes token IDs back into a UTF-8 string.
     * @param ids Sequence of token IDs to decode.
     * @param skip_special If true, omits special tokens (`id >= 200000`).
     * @return Decoded text.
     */
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const;

    /**
     * @brief Returns the raw decoded byte view for a regular vocabulary token.
     * @param id Token ID.
     * @return Raw byte slice for `0 <= id < vocab_size()`, or empty view for special/out-of-range IDs.
     */
    std::string_view token_bytes(int32_t id) const;

    /**
     * @brief Looks up the token ID for a special or regular token string.
     * @param tok Token string to query.
     * @return Matching token ID, or -1 if not found.
     */
    int32_t token_to_id(std::string_view tok) const;
    int vocab_size() const { return static_cast<int>(id_to_bytes_.size()); }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }

private:
    struct TrieNode {
        std::unordered_map<unsigned char, int> next;
        int32_t token_id = -1;
    };
    struct MergeInfo {
        uint32_t rank = 0;
        int32_t merged_id = -1;
    };

    struct TransparentStringHash {
        using is_transparent = void;
        size_t operator()(std::string_view sv) const noexcept {
            return std::hash<std::string_view>{}(sv);
        }
        size_t operator()(const std::string& s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
        size_t operator()(const char* s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };

    std::vector<TrieNode> special_trie_;
    bool special_first_byte_[256]{};
    std::vector<std::string> special_str_;
    std::unordered_map<std::string, int32_t, TransparentStringHash, std::equal_to<>> special_to_id_;
    std::unordered_map<std::string, int32_t, TransparentStringHash, std::equal_to<>> vocab_to_id_;
    std::vector<std::string> id_to_bytes_;
    struct RawVocabSlot {
        std::string_view key;
        int32_t id = -1;
    };
    std::vector<RawVocabSlot> raw_vocab_slots_;
    size_t raw_vocab_mask_ = 0;
    std::unordered_map<uint64_t, MergeInfo> merges_;
    std::string byte_to_utf8_[256];
    int32_t byte_to_id_[256]{};
    std::unordered_map<uint32_t, unsigned char> cp_to_byte_;
    int32_t bos_id_ = 200000;
    int32_t eos_id_ = 200001;
    bool ignore_merges_ = true;

    void* re_code_ = nullptr;
    bool re_jit_ok_ = false;

    void init_byte_level_tables();
    void build_raw_vocab_map();
    int32_t find_raw_vocab(std::string_view raw) const noexcept;
    void encode_plain_span(std::string_view span, std::vector<int32_t>& out) const;
    void bpe_encode_piece(std::string_view byte_level_piece, std::string_view raw_piece, std::vector<int32_t>& out) const;
    std::string decode_byte_level_to_raw(std::string_view bl) const;
    void encode_raw_to_byte_level_into(std::string_view raw, std::string& out) const;
    void insert_special_trie(std::string_view s, int32_t id);
};

}
