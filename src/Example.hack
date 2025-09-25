use namespace HH\Lib\{C, Str, Vec};

/**
 * Example usage of the Tiktoken library
 */
final class TiktokenUsageExample {
  public static function main(): noreturn {
    try {
      echo "=== Tiktoken Hack Port Example ===\n\n";

      // List available encodings
      echo "Available encodings:\n";
      $encodings = list_encoding_names();
      foreach ($encodings as $name) {
        echo "  - {$name}\n";
      }
      echo "\n";

      // Test basic encoding/decoding
      $text = "Hello, world! This is a test of the tiktoken library.";
      echo "Original text: {$text}\n";

      // Test with different encodings
      $encoding_names = vec['gpt2', 'cl100k_base', 'o200k_base'];

      foreach ($encoding_names as $encoding_name) {
        echo "\n--- Testing with {$encoding_name} ---\n";

        try {
          $enc = get_encoding($encoding_name);
          echo "Encoding name: ".$enc->getName()."\n";
          echo "Max token value: ".$enc->getMaxTokenValue()."\n";
          echo "Vocab size: ".$enc->getNVocab()."\n";

          $tokens = $enc->encodeOrdinary($text);
          echo "Encoded tokens: ".Str\join(Vec\map($tokens, $t ==> (string)$t), ', ')."\n";
          echo "Token count: ".C\count($tokens)."\n";

          $decoded = $enc->decode($tokens);
          echo "Decoded text: {$decoded}\n";
          echo "Round-trip successful: ".($text === $decoded ? 'Yes' : 'No')."\n";

          // Test special tokens
          $special_tokens = $enc->getSpecialTokensSet();
          if (!Keyset\is_empty($special_tokens)) {
            echo "Special tokens: ".Str\join(Vec\values($special_tokens), ', ')."\n";
          }
        } catch (\Exception $e) {
          echo "Error with encoding {$encoding_name}: ".$e->getMessage()."\n";
        }
      }

      // Test model-specific encoding
      echo "\n--- Testing model-specific encoding ---\n";
      try {
        $model_enc = encoding_for_model('gpt-4o');
        echo "Encoding for gpt-4o: ".$model_enc->getName()."\n";

        $token_count = count_tokens($text, 'gpt-4o');
        echo "Token count for gpt-4o: {$token_count}\n";
      } catch (\Exception $e) {
        echo "Error with model encoding: ".$e->getMessage()."\n";
      }

      echo "\n=== Example completed successfully ===\n";

    } catch (\Exception $e) {
      echo "Fatal error: ".$e->getMessage()."\n";
      echo "Stack trace:\n".$e->getTraceAsString()."\n";
      exit(1);
    }

    exit(0);
  }
}