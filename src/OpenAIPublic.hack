use namespace HH\Lib\{Dict, Str, Vec};

final class OpenAIPublic {
  // Special tokens
  const string ENDOFTEXT = '<|endoftext|>';
  const string FIM_PREFIX = '<|fim_prefix|>';
  const string FIM_MIDDLE = '<|fim_middle|>';
  const string FIM_SUFFIX = '<|fim_suffix|>';
  const string ENDOFPROMPT = '<|endofprompt|>';

  // GPT-2 compatible pattern
  const string R50K_PAT_STR =
    "'(?:[sdmt]|ll|ve|re)| ?\\p{L}++| ?\\p{N}++| ?[^\\s\\p{L}\\p{N}]++|\\s++$|\\s+(?!\\S)|\\s";

  public static function registerEncodings(): void {
    TokenizerRegistry::registerEncoding('gpt2', () ==> self::gpt2());
    TokenizerRegistry::registerEncoding('r50k_base', () ==> self::r50kBase());
    TokenizerRegistry::registerEncoding('p50k_base', () ==> self::p50kBase());
    TokenizerRegistry::registerEncoding('p50k_edit', () ==> self::p50kEdit());
    TokenizerRegistry::registerEncoding('cl100k_base', () ==> self::cl100kBase());
    TokenizerRegistry::registerEncoding('o200k_base', () ==> self::o200kBase());
    TokenizerRegistry::registerEncoding('o200k_harmony', () ==> self::o200kHarmony());
  }

  public static function gpt2(): encoding_config_t {
    $mergeable_ranks = FileLoader::dataGymToMergeableBpeRanks(
      'https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/vocab.bpe',
      'https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/encoder.json',
      '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5',
      '196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
    );

    return shape(
      'name' => 'gpt2',
      'explicit_n_vocab' => 50257,
      'pat_str' => self::R50K_PAT_STR,
      'mergeable_ranks' => $mergeable_ranks,
      'special_tokens' => dict[self::ENDOFTEXT => 50256],
    );
  }

  public static function r50kBase(): encoding_config_t {
    $mergeable_ranks = FileLoader::loadTiktokenBpe(
      'https://openaipublic.blob.core.windows.net/encodings/r50k_base.tiktoken',
      '306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930',
    );

    return shape(
      'name' => 'r50k_base',
      'explicit_n_vocab' => 50257,
      'pat_str' => self::R50K_PAT_STR,
      'mergeable_ranks' => $mergeable_ranks,
      'special_tokens' => dict[self::ENDOFTEXT => 50256],
    );
  }

  public static function p50kBase(): encoding_config_t {
    $mergeable_ranks = FileLoader::loadTiktokenBpe(
      'https://openaipublic.blob.core.windows.net/encodings/p50k_base.tiktoken',
      '94b5ca7dff4d00767bc256fdd1b27e5b17361d7b8a5f968547f9f23eb70d2069',
    );

    return shape(
      'name' => 'p50k_base',
      'explicit_n_vocab' => 50281,
      'pat_str' => self::R50K_PAT_STR,
      'mergeable_ranks' => $mergeable_ranks,
      'special_tokens' => dict[self::ENDOFTEXT => 50256],
    );
  }

  public static function p50kEdit(): encoding_config_t {
    $mergeable_ranks = FileLoader::loadTiktokenBpe(
      'https://openaipublic.blob.core.windows.net/encodings/p50k_base.tiktoken',
      '94b5ca7dff4d00767bc256fdd1b27e5b17361d7b8a5f968547f9f23eb70d2069',
    );

    $special_tokens = dict[
      self::ENDOFTEXT => 50256,
      self::FIM_PREFIX => 50281,
      self::FIM_MIDDLE => 50282,
      self::FIM_SUFFIX => 50283,
    ];

    return shape(
      'name' => 'p50k_edit',
      'pat_str' => self::R50K_PAT_STR,
      'mergeable_ranks' => $mergeable_ranks,
      'special_tokens' => $special_tokens,
    );
  }

  public static function cl100kBase(): encoding_config_t {
    $mergeable_ranks = FileLoader::loadTiktokenBpe(
      'https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken',
      '223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7',
    );

    $special_tokens = dict[
      self::ENDOFTEXT => 100257,
      self::FIM_PREFIX => 100258,
      self::FIM_MIDDLE => 100259,
      self::FIM_SUFFIX => 100260,
      self::ENDOFPROMPT => 100276,
    ];

    return shape(
      'name' => 'cl100k_base',
      'pat_str' => "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}++|\\p{N}{1,3}+| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*+|\\s++$|\\s*[\\r\\n]|\\s+(?!\\S)|\\s",
      'mergeable_ranks' => $mergeable_ranks,
      'special_tokens' => $special_tokens,
    );
  }

  public static function o200kBase(): encoding_config_t {
    $mergeable_ranks = FileLoader::loadTiktokenBpe(
      'https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken',
      '446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d',
    );

    $special_tokens = dict[
      self::ENDOFTEXT => 199999,
      self::ENDOFPROMPT => 200018,
    ];

    // Complex pattern for o200k_base
    $pat_str = Str\join(vec[
      "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
      "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
      "\\p{N}{1,3}",
      " ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*",
      "\\s*[\\r\\n]+",
      "\\s+(?!\\S)",
      "\\s+",
    ], '|');

    return shape(
      'name' => 'o200k_base',
      'pat_str' => $pat_str,
      'mergeable_ranks' => $mergeable_ranks,
      'special_tokens' => $special_tokens,
    );
  }

  public static function o200kHarmony(): encoding_config_t {
    $base_enc = self::o200kBase();

    // Build extended special tokens dict
    $base_special_tokens = $base_enc['special_tokens'];
    $harmony_special_tokens = Dict\merge(
      $base_special_tokens,
      dict[
        '<|startoftext|>' => 199998,
        '<|endoftext|>' => 199999,
        '<|reserved_200000|>' => 200000,
        '<|reserved_200001|>' => 200001,
        '<|return|>' => 200002,
        '<|constrain|>' => 200003,
        '<|reserved_200004|>' => 200004,
        '<|channel|>' => 200005,
        '<|start|>' => 200006,
        '<|end|>' => 200007,
        '<|message|>' => 200008,
        '<|reserved_200009|>' => 200009,
        '<|reserved_200010|>' => 200010,
        '<|reserved_200011|>' => 200011,
        '<|call|>' => 200012,
      ],
    );

    // Add reserved tokens from 200013 to 201087
    for ($i = 200013; $i <= 201087; $i++) {
      $harmony_special_tokens["<|reserved_{$i}|>"] = $i;
    }

    return shape(
      'name' => 'o200k_harmony',
      'pat_str' => $base_enc['pat_str'],
      'mergeable_ranks' => $base_enc['mergeable_ranks'],
      'special_tokens' => $harmony_special_tokens,
    );
  }
}