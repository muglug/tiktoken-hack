use namespace HH\Lib\{C, Dict, Str, Vec, Regex};

type bpe_ranks_t = dict<string, int>;
type cache_info_t = shape(
  'cache_dir' => string,
  'user_specified' => bool,
);

final class FileLoader {
  private static dict<string, string> $cache = dict[];

  public static function readFile(string $blob_path): string {
    if (Str\starts_with($blob_path, 'http://') || Str\starts_with($blob_path, 'https://')) {
      return self::readHttpFile($blob_path);
    }

    if (!\file_exists($blob_path)) {
      throw new \InvalidArgumentException("File not found: {$blob_path}");
    }

    $content = \file_get_contents($blob_path);
    if ($content === false) {
      throw new \RuntimeException("Failed to read file: {$blob_path}");
    }

    return $content;
  }

  private static function readHttpFile(string $url): string {
    $context = \stream_context_create(dict[
      'http' => dict[
        'timeout' => 30,
        'user_agent' => 'tiktoken-hack/1.0',
      ],
    ]);

    $content = \file_get_contents($url, false, $context);
    if ($content === false) {
      throw new \RuntimeException("Failed to download file from: {$url}");
    }

    return $content;
  }

  public static function checkHash(string $data, string $expected_hash): bool {
    $actual_hash = \hash('sha256', $data);
    return $actual_hash === $expected_hash;
  }

  public static function readFileCached(
    string $blob_path,
    ?string $expected_hash = null,
  ): string {
    $cache_info = self::getCacheInfo();

    if ($cache_info['cache_dir'] === '') {
      // Caching disabled
      return self::readFile($blob_path);
    }

    $cache_key = \hash('sha1', $blob_path);
    $cache_path = $cache_info['cache_dir'].'/'.$cache_key;

    // Try to read from cache first
    if (\file_exists($cache_path)) {
      $cached_data = \file_get_contents($cache_path);
      if ($cached_data !== false) {
        if ($expected_hash === null || self::checkHash($cached_data, $expected_hash)) {
          return $cached_data;
        }
        // Hash mismatch, remove cached file
        \unlink($cache_path);
      }
    }

    // Download/read the file
    $contents = self::readFile($blob_path);

    // Verify hash if provided
    if ($expected_hash !== null && !self::checkHash($contents, $expected_hash)) {
      throw new \RuntimeException(
        "Hash mismatch for data from {$blob_path} (expected {$expected_hash}). ".
        "This may indicate a corrupted download.",
      );
    }

    // Cache the file
    self::cacheFile($cache_path, $contents, $cache_info['user_specified']);

    return $contents;
  }

  private static function getCacheInfo(): cache_info_t {
    $tiktoken_cache = \getenv('TIKTOKEN_CACHE_DIR');
    if ($tiktoken_cache !== false && !Str\is_empty($tiktoken_cache)) {
      return shape('cache_dir' => $tiktoken_cache, 'user_specified' => true);
    }

    $data_gym_cache = \getenv('DATA_GYM_CACHE_DIR');
    if ($data_gym_cache !== false && !Str\is_empty($data_gym_cache)) {
      return shape('cache_dir' => $data_gym_cache, 'user_specified' => true);
    }

    return shape(
      'cache_dir' => \sys_get_temp_dir().'/data-gym-cache',
      'user_specified' => false,
    );
  }

  private static function cacheFile(
    string $cache_path,
    string $contents,
    bool $user_specified_cache,
  ): void {
    try {
      $cache_dir = \dirname($cache_path);
      if (!\is_dir($cache_dir)) {
        \mkdir($cache_dir, 0755, true);
      }

      $tmp_filename = $cache_path.'.'.\uniqid().'.tmp';
      \file_put_contents($tmp_filename, $contents);
      \rename($tmp_filename, $cache_path);
    } catch (\Exception $e) {
      if ($user_specified_cache) {
        throw $e;
      }
      // Silently fail for default cache directory
    }
  }

  public static function loadTiktokenBpe(
    string $tiktoken_bpe_file,
    ?string $expected_hash = null,
  ): bpe_ranks_t {
    $contents = self::readFileCached($tiktoken_bpe_file, $expected_hash);
    $lines = Str\split($contents, "\n");

    $ret = dict[];
    foreach ($lines as $line) {
      $line = Str\trim($line);
      if ($line === '') {
        continue;
      }

      $parts = Str\split($line, ' ', 2);
      if (C\count($parts) !== 2) {
        throw new \InvalidArgumentException("Error parsing line '{$line}' in {$tiktoken_bpe_file}");
      }

      try {
        $token = \base64_decode($parts[0], true);
        if ($token === false) {
          throw new \InvalidArgumentException("Invalid base64 token in line: {$line}");
        }
        $rank = (int)$parts[1];
        $ret[$token] = $rank;
      } catch (\Exception $e) {
        throw new \InvalidArgumentException(
          "Error parsing line '{$line}' in {$tiktoken_bpe_file}: ".$e->getMessage(),
        );
      }
    }

    return $ret;
  }

  public static function dataGymToMergeableBpeRanks(
    string $vocab_bpe_file,
    string $encoder_json_file,
    ?string $vocab_bpe_hash = null,
    ?string $encoder_json_hash = null,
    bool $clobber_one_byte_tokens = false,
  ): bpe_ranks_t {
    // Create rank to int byte mapping for printable characters
    $rank_to_intbyte = vec[];
    for ($b = 0; $b < 256; $b++) {
      $char = \chr($b);
      if ($char !== ' ' && \ctype_print($char)) {
        $rank_to_intbyte[] = $b;
      }
    }

    $data_gym_byte_to_byte = dict[];
    foreach ($rank_to_intbyte as $b) {
      $data_gym_byte_to_byte[\chr($b)] = $b;
    }

    // Add non-printable characters
    $n = 0;
    for ($b = 0; $b < 256; $b++) {
      if (!C\contains($rank_to_intbyte, $b)) {
        $rank_to_intbyte[] = $b;
        $data_gym_byte_to_byte[\chr(256 + $n)] = $b;
        $n++;
      }
    }

    // Load BPE merges
    $vocab_bpe_contents = self::readFileCached($vocab_bpe_file, $vocab_bpe_hash);
    $lines = Vec\drop(Str\split($vocab_bpe_contents, "\n"), 1);
    $lines = Vec\take($lines, C\count($lines) - 1); // Remove last empty line

    $bpe_merges = vec[];
    foreach ($lines as $line) {
      $parts = Str\split(Str\trim($line), ' ');
      if (C\count($parts) === 2) {
        $bpe_merges[] = tuple($parts[0], $parts[1]);
      }
    }

    // Initialize with single byte tokens
    $bpe_ranks = dict[];
    foreach ($rank_to_intbyte as $i => $b) {
      $bpe_ranks[\chr($b)] = $i;
    }

    // Add merged tokens
    $n = C\count($bpe_ranks);
    foreach ($bpe_merges as list($first, $second)) {
      $first_decoded = self::decodeDataGym($first, $data_gym_byte_to_byte);
      $second_decoded = self::decodeDataGym($second, $data_gym_byte_to_byte);
      $bpe_ranks[$first_decoded.$second_decoded] = $n;
      $n++;
    }

    // Load and validate encoder JSON
    $encoder_json_content = self::readFileCached($encoder_json_file, $encoder_json_hash);
    $encoder_json_parsed = \json_decode($encoder_json_content, true);
    if ($encoder_json_parsed === null) {
      throw new \InvalidArgumentException("Failed to parse JSON from {$encoder_json_file}");
    }
    // Cast to dict since json_decode returns mixed
    $encoder_json = $encoder_json_parsed as dict<_, _>;

    $encoder_json_loaded = dict[];
    foreach ($encoder_json as $k => $v) {
      $decoded_key = self::decodeDataGym($k, $data_gym_byte_to_byte);
      $encoder_json_loaded[$decoded_key] = (int)$v;
    }

    // Remove special tokens that aren't mergeable BPE tokens
    unset($encoder_json_loaded['<|endoftext|>']);
    unset($encoder_json_loaded['<|startoftext|>']);

    if ($clobber_one_byte_tokens) {
      foreach ($encoder_json_loaded as $k => $v) {
        if (Str\length($k) === 1) {
          $bpe_ranks[$k] = $v;
        }
      }
    }

    // Validate that our ranks match the encoder
    if ($bpe_ranks !== $encoder_json_loaded) {
      throw new \RuntimeException("BPE ranks do not match encoder JSON");
    }

    return $bpe_ranks;
  }

  private static function decodeDataGym(
    string $value,
    dict<string, int> $data_gym_byte_to_byte,
  ): string {
    $result = '';
    for ($i = 0; $i < Str\length($value); $i++) {
      $char = $value[$i];
      $byte_val = $data_gym_byte_to_byte[$char] ?? null;
      if ($byte_val is nonnull) {
        $result .= \chr($byte_val);
      }
    }
    return $result;
  }
}