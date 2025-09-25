use namespace HH\Lib\{C, Dict, Str};

final class ModelMapping {
  // Model prefix to encoding mappings
  private static dict<string, string> $model_prefix_to_encoding = dict[
    'o1-' => 'o200k_base',
    'o3-' => 'o200k_base',
    'o4-mini-' => 'o200k_base',
    // chat
    'gpt-5-' => 'o200k_base',
    'gpt-4.5-' => 'o200k_base',
    'gpt-4.1-' => 'o200k_base',
    'chatgpt-4o-' => 'o200k_base',
    'gpt-4o-' => 'o200k_base',  // e.g., gpt-4o-2024-05-13
    'gpt-4-' => 'cl100k_base',  // e.g., gpt-4-0314, etc., plus gpt-4-32k
    'gpt-3.5-turbo-' => 'cl100k_base',  // e.g, gpt-3.5-turbo-0301, -0401, etc.
    'gpt-35-turbo-' => 'cl100k_base',  // Azure deployment name
    'gpt-oss-' => 'o200k_harmony',
    // fine-tuned
    'ft:gpt-4o' => 'o200k_base',
    'ft:gpt-4' => 'cl100k_base',
    'ft:gpt-3.5-turbo' => 'cl100k_base',
    'ft:davinci-002' => 'cl100k_base',
    'ft:babbage-002' => 'cl100k_base',
  ];

  // Exact model to encoding mappings
  private static dict<string, string> $model_to_encoding = dict[
    // reasoning
    'o1' => 'o200k_base',
    'o3' => 'o200k_base',
    'o4-mini' => 'o200k_base',
    // chat
    'gpt-4.1' => 'o200k_base',
    'gpt-4o' => 'o200k_base',
    'gpt-4' => 'cl100k_base',
    'gpt-3.5-turbo' => 'cl100k_base',
    'gpt-3.5' => 'cl100k_base',  // Common shorthand
    'gpt-35-turbo' => 'cl100k_base',  // Azure deployment name
    // base
    'davinci-002' => 'cl100k_base',
    'babbage-002' => 'cl100k_base',
    // embeddings
    'text-embedding-ada-002' => 'cl100k_base',
    'text-embedding-3-small' => 'cl100k_base',
    'text-embedding-3-large' => 'cl100k_base',
    // DEPRECATED MODELS
    // text (DEPRECATED)
    'text-davinci-003' => 'p50k_base',
    'text-davinci-002' => 'p50k_base',
    'text-davinci-001' => 'r50k_base',
    'text-curie-001' => 'r50k_base',
    'text-babbage-001' => 'r50k_base',
    'text-ada-001' => 'r50k_base',
    'davinci' => 'r50k_base',
    'curie' => 'r50k_base',
    'babbage' => 'r50k_base',
    'ada' => 'r50k_base',
    // code (DEPRECATED)
    'code-davinci-002' => 'p50k_base',
    'code-davinci-001' => 'p50k_base',
    'code-cushman-002' => 'p50k_base',
    'code-cushman-001' => 'p50k_base',
    'davinci-codex' => 'p50k_base',
    'cushman-codex' => 'p50k_base',
    // edit (DEPRECATED)
    'text-davinci-edit-001' => 'p50k_edit',
    'code-davinci-edit-001' => 'p50k_edit',
    // old embeddings (DEPRECATED)
    'text-similarity-davinci-001' => 'r50k_base',
    'text-similarity-curie-001' => 'r50k_base',
    'text-similarity-babbage-001' => 'r50k_base',
    'text-similarity-ada-001' => 'r50k_base',
    'text-search-davinci-doc-001' => 'r50k_base',
    'text-search-curie-doc-001' => 'r50k_base',
    'text-search-babbage-doc-001' => 'r50k_base',
    'text-search-ada-doc-001' => 'r50k_base',
    'code-search-babbage-code-001' => 'r50k_base',
    'code-search-ada-code-001' => 'r50k_base',
    // open source
    'gpt2' => 'gpt2',
    'gpt-2' => 'gpt2',  // Maintains consistency with gpt-4
  ];

  public static function encodingNameForModel(string $model_name): string {
    // Check exact match first
    if (C\contains_key(self::$model_to_encoding, $model_name)) {
      return self::$model_to_encoding[$model_name];
    }

    // Check prefix matches
    foreach (self::$model_prefix_to_encoding as $prefix => $encoding_name) {
      if (Str\starts_with($model_name, $prefix)) {
        return $encoding_name;
      }
    }

    throw new \InvalidArgumentException(
      "Could not automatically map '{$model_name}' to a tokenizer. ".
      "Please use TokenizerRegistry::getEncoding() to explicitly get the tokenizer you expect.",
    );
  }

  public static function encodingForModel(string $model_name): CoreBPE {
    $encoding_name = self::encodingNameForModel($model_name);
    return TokenizerRegistry::getEncoding($encoding_name);
  }
}