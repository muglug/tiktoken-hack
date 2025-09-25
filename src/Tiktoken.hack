/**
 * Main entry point for the Tiktoken library - Hack port
 *
 * This is the public API of tiktoken, ported from Python to Hack
 */

const string TIKTOKEN_VERSION = '0.11.0';

// Public API functions - equivalent to Python's tiktoken module

function get_encoding(string $encoding_name): CoreBPE {
  return TokenizerRegistry::getEncoding($encoding_name);
}

function list_encoding_names(): vec<string> {
  return TokenizerRegistry::listEncodingNames();
}

function encoding_for_model(string $model_name): CoreBPE {
  return ModelMapping::encodingForModel($model_name);
}

function encoding_name_for_model(string $model_name): string {
  return ModelMapping::encodingNameForModel($model_name);
}

// Utility functions for common operations

function encode_text(string $text, string $encoding_name = 'cl100k_base'): vec<int> {
  $enc = get_encoding($encoding_name);
  return $enc->encodeOrdinary($text);
}

function decode_tokens(vec<int> $tokens, string $encoding_name = 'cl100k_base'): string {
  $enc = get_encoding($encoding_name);
  return $enc->decode($tokens);
}

function count_tokens(string $text, string $model_name = 'gpt-4'): int {
  $enc = encoding_for_model($model_name);
  return C\count($enc->encodeOrdinary($text));
}

// Example usage class for demonstration
final class TiktokenExample {
  public static function runBasicExample(): void {
    echo "Running basic tiktoken example...\n";

    // Get encoding
    $enc = get_encoding('o200k_base');

    // Test encode/decode round trip
    $text = 'hello world';
    $tokens = $enc->encodeOrdinary($text);
    $decoded = $enc->decode($tokens);

    echo "Original: {$text}\n";
    echo "Tokens: ".Str\join(Vec\map($tokens, $t ==> (string)$t), ', ')."\n";
    echo "Decoded: {$decoded}\n";
    echo "Round trip successful: ".($text === $decoded ? 'Yes' : 'No')."\n";

    // Test model-specific encoding
    $model_enc = encoding_for_model('gpt-4o');
    echo "Encoding for gpt-4o: ".$model_enc->getName()."\n";

    // Count tokens
    $token_count = count_tokens($text, 'gpt-4o');
    echo "Token count for '{$text}': {$token_count}\n";
  }

  public static function listAvailableEncodings(): void {
    echo "Available encodings:\n";
    $encodings = list_encoding_names();
    foreach ($encodings as $name) {
      echo "  - {$name}\n";
    }
  }
}