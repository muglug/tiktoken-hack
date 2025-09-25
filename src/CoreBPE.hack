use namespace HH\Lib\{C, Dict, Keyset, Str, Vec, Regex};

type rank_t = int;
type bytes_t = string;
type token_bytes_t = vec<int>;

type encode_result_t = shape(
  'tokens' => vec<rank_t>,
  'last_piece_token_len' => int,
);

type encoding_config_t = shape(
  'name' => string,
  'pat_str' => string,
  'mergeable_ranks' => dict<bytes_t, rank_t>,
  'special_tokens' => dict<string, rank_t>,
  ?'explicit_n_vocab' => int,
);

final class CoreBPE {
  private dict<bytes_t, rank_t> $encoder;
  private dict<string, rank_t> $special_tokens_encoder;
  private dict<rank_t, bytes_t> $decoder;
  private dict<rank_t, bytes_t> $special_tokens_decoder;
  private string $pat_str;
  private string $name;
  private rank_t $max_token_value;
  private keyset<string> $special_tokens_set;
  private vec<bytes_t> $sorted_token_bytes;

  public function __construct(encoding_config_t $config): void {
    $this->name = $config['name'];
    $this->encoder = $config['mergeable_ranks'];
    $this->special_tokens_encoder = $config['special_tokens'];
    $this->pat_str = $config['pat_str'];

    // Build decoder
    $this->decoder = dict[];
    foreach ($this->encoder as $bytes => $rank) {
      $this->decoder[$rank] = $bytes;
    }

    $this->special_tokens_decoder = dict[];
    foreach ($this->special_tokens_encoder as $token => $rank) {
      $this->special_tokens_decoder[$rank] = $token;
    }

    // Calculate max token value
    $mergeable_max = C\reduce(
      Dict\values($this->encoder),
      ($max, $rank) ==> $rank > $max ? $rank : $max,
      -1,
    );
    $special_max = C\reduce(
      Dict\values($this->special_tokens_encoder),
      ($max, $rank) ==> $rank > $max ? $rank : $max,
      -1,
    );
    $this->max_token_value = \max($mergeable_max, $special_max);

    // Validate explicit vocab size if provided
    $explicit_vocab = $config['explicit_n_vocab'] ?? null;
    if ($explicit_vocab is nonnull) {
      $expected_vocab_size = $explicit_vocab;
      $actual_size = C\count($this->encoder) + C\count($this->special_tokens_encoder);
      if ($actual_size !== $expected_vocab_size) {
        throw new \InvalidArgumentException(
          "Vocabulary size mismatch: expected {$expected_vocab_size}, got {$actual_size}",
        );
      }
      if ($this->max_token_value !== $expected_vocab_size - 1) {
        throw new \InvalidArgumentException(
          "Max token value mismatch: expected ".($expected_vocab_size - 1).", got {$this->max_token_value}",
        );
      }
    }

    $this->special_tokens_set = Keyset\keys($this->special_tokens_encoder);

    // Sort token bytes for binary search
    $this->sorted_token_bytes = Vec\sort(Keyset\keys($this->encoder));
  }

  public function getName(): string {
    return $this->name;
  }

  public function getMaxTokenValue(): rank_t {
    return $this->max_token_value;
  }

  public function getNVocab(): int {
    return $this->max_token_value + 1;
  }

  public function getSpecialTokensSet(): keyset<string> {
    return $this->special_tokens_set;
  }

  public function isSpecialToken(rank_t $token): bool {
    return C\contains_key($this->special_tokens_decoder, $token);
  }

  // Core BPE algorithm - byte pair merge (translated from Rust)
  private function bytePairMerge(bytes_t $piece): vec<shape('start' => int, 'rank' => rank_t)> {
    // This is a vector of (start, rank).
    // The rank is of the pair starting at position start.
    $parts = vec[];
    $piece_len = Str\length($piece);

    if ($piece_len < 2) {
      return vec[
        shape('start' => 0, 'rank' => \PHP_INT_MAX),
        shape('start' => $piece_len, 'rank' => \PHP_INT_MAX),
      ];
    }

    // Note that we hash bytes when indexing into ranks, not token pairs
    $min_rank = shape('rank' => (int)\PHP_INT_MAX, 'pos' => (int)\PHP_INT_MAX);

    for ($i = 0; $i < $piece_len - 1; $i++) {
      $byte_pair = Str\slice($piece, $i, 2);
      $rank = $this->encoder[$byte_pair] ?? (int)\PHP_INT_MAX;
      if ($rank < $min_rank['rank']) {
        $min_rank = shape('rank' => $rank, 'pos' => $i);
      }
      $parts[] = shape('start' => $i, 'rank' => $rank);
    }
    $parts[] = shape('start' => $piece_len - 1, 'rank' => (int)\PHP_INT_MAX);
    $parts[] = shape('start' => $piece_len, 'rank' => (int)\PHP_INT_MAX);

    // If you have n parts and m merges, this does O(mn) work.
    while ($min_rank['rank'] !== \PHP_INT_MAX) {
      $i = $min_rank['pos'];

      // Update parts[i] and parts[i - 1] before removing parts[i + 1]
      if ($i > 0) {
        $parts[$i - 1] = shape(
          'start' => $parts[$i - 1]['start'],
          'rank' => $this->getRankAt($parts, $i - 1, $piece),
        );
      }
      $parts[$i] = shape(
        'start' => $parts[$i]['start'],
        'rank' => $this->getRankAt($parts, $i, $piece),
      );

      // Remove parts[i + 1]
      $parts = Vec\concat(
        Vec\take($parts, $i + 1),
        Vec\drop($parts, $i + 2),
      );

      // Find next minimum rank
      $min_rank = shape('rank' => (int)\PHP_INT_MAX, 'pos' => (int)\PHP_INT_MAX);
      for ($j = 0; $j < C\count($parts) - 1; $j++) {
        if ($parts[$j]['rank'] < $min_rank['rank']) {
          $min_rank = shape('rank' => $parts[$j]['rank'], 'pos' => $j);
        }
      }
    }

    return $parts;
  }

  private function getRankAt(
    vec<shape('start' => int, 'rank' => rank_t)> $parts,
    int $i,
    bytes_t $piece,
  ): rank_t {
    if (($i + 3) >= C\count($parts)) {
      return (int)\PHP_INT_MAX;
    }

    // Similar to piece[i..i + 2] in Rust
    $start = $parts[$i]['start'];
    $end = $parts[$i + 3]['start'];
    $segment = Str\slice($piece, $start, $end - $start);
    return $this->encoder[$segment] ?? (int)\PHP_INT_MAX;
  }

  public function bytePairEncode(bytes_t $piece): vec<rank_t> {
    if (Str\length($piece) === 1) {
      $rank = $this->encoder[$piece] ?? null;
      if ($rank is nonnull) {
        return vec[$rank];
      }
      throw new \InvalidArgumentException("Single byte not found in encoder: {$piece}");
    }

    $parts = $this->bytePairMerge($piece);
    $tokens = vec[];

    // Convert parts to tokens using windows(2) approach
    for ($i = 0; $i < C\count($parts) - 1; $i++) {
      $start = $parts[$i]['start'];
      $end = $parts[$i + 1]['start'];
      $segment = Str\slice($piece, $start, $end - $start);
      $rank = $this->encoder[$segment] ?? null;
      if ($rank is nonnull) {
        $tokens[] = $rank;
      } else {
        throw new \InvalidArgumentException("Token segment not found in encoder: {$segment}");
      }
    }

    return $tokens;
  }

  public function encodeOrdinary(string $text): vec<rank_t> {
    $ret = vec[];

    // Use preg_match_all_with_matches for Hack-idiomatic regex matching
    $pattern = '/'.$this->pat_str.'/u';
    $matches = null;

    $match_count = \preg_match_all_with_matches($pattern, $text, inout $matches, \PREG_SET_ORDER);
    if ($match_count !== false && $match_count > 0 && $matches is nonnull) {
      foreach ($matches as $match_set) {
        $piece = $match_set[0];
        // In Hack, strings are UTF-8 encoded bytes

        if (C\contains_key($this->encoder, $piece)) {
          $ret[] = $this->encoder[$piece];
        } else {
          $encoded = $this->bytePairEncode($piece);
          $ret = Vec\concat($ret, $encoded);
        }
      }
    }

    return $ret;
  }

  public function encode(
    string $text,
    keyset<string> $allowed_special = keyset[],
    ?keyset<string> $disallowed_special = null,
  ): encode_result_t {
    if ($disallowed_special === null) {
      $disallowed_special = Keyset\diff($this->special_tokens_set, $allowed_special);
    }

    // Check for disallowed special tokens
    if (!Keyset\is_empty($disallowed_special)) {
      foreach ($disallowed_special as $special_token) {
        if (Str\contains($text, $special_token)) {
          throw new \InvalidArgumentException(
            "Encountered disallowed special token: {$special_token}",
          );
        }
      }
    }

    return $this->encodeImpl($text, $allowed_special);
  }

  private function encodeImpl(string $text, keyset<string> $allowed_special): encode_result_t {
    $ret = vec[];
    $start = 0;
    $last_piece_token_len = 0;
    $text_len = Str\length($text);

    while ($start < $text_len) {
      // Find next special token
      $next_special_pos = $text_len;
      $next_special_token = null;

      foreach ($allowed_special as $special_token) {
        $pos = Str\search($text, $special_token, $start);
        if ($pos is nonnull && $pos < $next_special_pos) {
          $next_special_pos = $pos;
          $next_special_token = $special_token;
        }
      }

      // Encode text before special token
      if ($next_special_pos > $start) {
        $segment = Str\slice($text, $start, $next_special_pos - $start);
        $segment_tokens = $this->encodeOrdinary($segment);
        $last_piece_token_len = C\count($segment_tokens);
        $ret = Vec\concat($ret, $segment_tokens);
      }

      // Add special token if found
      if ($next_special_token is nonnull) {
        $special_rank = $this->special_tokens_encoder[$next_special_token];
        $ret[] = $special_rank;
        $start = $next_special_pos + Str\length($next_special_token);
        $last_piece_token_len = 0;
      } else {
        break;
      }
    }

    return shape(
      'tokens' => $ret,
      'last_piece_token_len' => $last_piece_token_len,
    );
  }

  public function encodeSingleToken(string $text_or_bytes): rank_t {
    // Try as special token first
    if (C\contains_key($this->special_tokens_encoder, $text_or_bytes)) {
      return $this->special_tokens_encoder[$text_or_bytes];
    }

    // Try as bytes
    $bytes = self::stringToUtf8Bytes($text_or_bytes);
    if (C\contains_key($this->encoder, $bytes)) {
      return $this->encoder[$bytes];
    }

    throw new \OutOfBoundsException("Token not found: {$text_or_bytes}");
  }

  public function decodeBytes(vec<rank_t> $tokens): bytes_t {
    $result_bytes = vec[];

    foreach ($tokens as $token) {
      if (C\contains_key($this->decoder, $token)) {
        $token_bytes = $this->decoder[$token];
        $result_bytes = Vec\concat($result_bytes, self::stringToBytes($token_bytes));
      } else if (C\contains_key($this->special_tokens_decoder, $token)) {
        $token_str = $this->special_tokens_decoder[$token];
        $result_bytes = Vec\concat($result_bytes, self::stringToBytes($token_str));
      } else {
        throw new \OutOfBoundsException("Invalid token for decoding: {$token}");
      }
    }

    return self::bytesToString($result_bytes);
  }

  public function decode(vec<rank_t> $tokens, string $errors = 'replace'): string {
    $bytes = $this->decodeBytes($tokens);
    return self::utf8BytesToString($bytes, $errors);
  }

  public function decodeSingleTokenBytes(rank_t $token): bytes_t {
    if (C\contains_key($this->decoder, $token)) {
      return $this->decoder[$token];
    }
    if (C\contains_key($this->special_tokens_decoder, $token)) {
      return $this->special_tokens_decoder[$token];
    }
    throw new \OutOfBoundsException("Invalid token for decoding: {$token}");
  }

  public function decodeTokensBytes(vec<rank_t> $tokens): vec<bytes_t> {
    return Vec\map($tokens, $token ==> $this->decodeSingleTokenBytes($token));
  }

  public function tokenByteValues(): vec<bytes_t> {
    return $this->sorted_token_bytes;
  }

  // Utility methods for byte/string conversion
  private static function stringToBytes(string $str): vec<int> {
    $bytes = vec[];
    for ($i = 0; $i < Str\length($str); $i++) {
      $bytes[] = \ord($str[$i]);
    }
    return $bytes;
  }

  private static function bytesToString(vec<int> $bytes): string {
    return Str\join(Vec\map($bytes, $byte ==> \chr($byte)), '');
  }

  private static function stringToUtf8Bytes(string $str): string {
    // In Hack, strings are already UTF-8 encoded
    return $str;
  }

  private static function utf8BytesToString(string $bytes, string $errors = 'replace'): string {
    // In Hack, we assume input is valid UTF-8
    // For error handling, we could use mb_convert_encoding if needed
    return $bytes;
  }
}