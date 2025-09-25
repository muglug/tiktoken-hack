/**
 * AutoLoad.hack - Load all tiktoken components in correct order
 */

// Base types and utilities
require_once __DIR__.'/FileLoader.hack';

// Core BPE implementation
require_once __DIR__.'/CoreBPE.hack';

// Registry and mappings
require_once __DIR__.'/TokenizerRegistry.hack';
require_once __DIR__.'/ModelMapping.hack';
require_once __DIR__.'/OpenAIPublic.hack';

// Main API
require_once __DIR__.'/Tiktoken.hack';

// Optional example
require_once __DIR__.'/Example.hack';