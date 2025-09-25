use namespace HH\Lib\{C, Dict, Str};

type encoding_constructor_t = (function(): encoding_config_t);

final class TokenizerRegistry {
  private static dict<string, CoreBPE> $encodings = dict[];
  private static dict<string, encoding_constructor_t> $encoding_constructors = dict[];
  private static bool $initialized = false;

  public static function registerEncoding(
    string $name,
    encoding_constructor_t $constructor,
  ): void {
    if (C\contains_key(self::$encoding_constructors, $name)) {
      throw new \InvalidArgumentException("Encoding '{$name}' is already registered");
    }
    self::$encoding_constructors[$name] = $constructor;
  }

  public static function getEncoding(string $encoding_name): CoreBPE {
    if (!Str\is_empty($encoding_name) && C\contains_key(self::$encodings, $encoding_name)) {
      return self::$encodings[$encoding_name];
    }

    self::ensureInitialized();

    if (!C\contains_key(self::$encoding_constructors, $encoding_name)) {
      $available = Str\join(Dict\keys(self::$encoding_constructors), ', ');
      throw new \InvalidArgumentException(
        "Unknown encoding '{$encoding_name}'. Available encodings: {$available}",
      );
    }

    $constructor = self::$encoding_constructors[$encoding_name];
    $config = $constructor();
    $encoding = new CoreBPE($config);

    self::$encodings[$encoding_name] = $encoding;
    return $encoding;
  }

  public static function listEncodingNames(): vec<string> {
    self::ensureInitialized();
    return vec(Dict\keys(self::$encoding_constructors));
  }

  private static function ensureInitialized(): void {
    if (self::$initialized) {
      return;
    }

    // Register built-in encodings from OpenAI public
    OpenAIPublic::registerEncodings();

    self::$initialized = true;
  }

  // For testing/cleanup
  public static function clearCache(): void {
    self::$encodings = dict[];
  }
}