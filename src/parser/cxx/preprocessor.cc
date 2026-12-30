// Copyright (c) 2026 Roberto Raggi <roberto.raggi@gmail.com>
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <cxx/attributes.h>
#include <cxx/control.h>
#include <cxx/diagnostics_client.h>
#include <cxx/lexer.h>
#include <cxx/literals.h>
#include <cxx/memory_layout.h>
#include <cxx/names.h>
#include <cxx/preprocessor.h>
#include <cxx/private/file.h>
#include <cxx/private/path.h>
#include <cxx/private/pp_directives-priv.h>
#include <cxx/private/read_all.h>
#include <cxx/private/utf8.h>
#include <cxx/util.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <compare>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <ranges>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <variant>

namespace {

#include "private/builtins-priv.h"

// clang-format off
std::unordered_set<std::string_view> enabledBuiltins{

#define VISIT_BUILTIN(_, name) name,
    FOR_EACH_BUILTIN_TEMPLATE(VISIT_BUILTIN)
    FOR_EACH_BUILTIN_FUNCTION(VISIT_BUILTIN)
    FOR_EACH_BUILTIN_TYPE_TRAIT(VISIT_BUILTIN)
    FOR_EACH_UNARY_BUILTIN_TYPE_TRAIT(VISIT_BUILTIN)
    FOR_EACH_BINARY_BUILTIN_TYPE_TRAIT(VISIT_BUILTIN)
    FOR_EACH_BUILTIN_KEYWORD_OPERATOR(VISIT_BUILTIN)
#undef VISIT_BUILTIN

};
// clang-format on

enum class FeatureCondition : std::uint8_t {
  kNever,
  kAlways,
  kC,
  kCxx,
  kCxxExceptions,
  kCxxRtti,
  kBlocks,
  kAttribute,
};

struct FeatureTest {
  std::string_view name;
  FeatureCondition feature = FeatureCondition::kNever;
  FeatureCondition extension = FeatureCondition::kNever;
  std::string_view attribute;
};

constexpr FeatureTest featureTests[] = {
    {"attribute_deprecated_with_message", FeatureCondition::kAttribute,
     FeatureCondition::kNever, "deprecated"},
    {"attribute_deprecated_with_replacement", FeatureCondition::kAttribute,
     FeatureCondition::kNever, "deprecated"},
    {"attribute_ext_vector_type", FeatureCondition::kAttribute,
     FeatureCondition::kNever, "ext_vector_type"},
    {"blocks", FeatureCondition::kBlocks},
    {"c_alignas", FeatureCondition::kC, FeatureCondition::kAlways},
    {"c_alignof", FeatureCondition::kC, FeatureCondition::kAlways},
    {"c_atomic", FeatureCondition::kC, FeatureCondition::kAlways},
    {"c_attributes", FeatureCondition::kNever, FeatureCondition::kAlways},
    {"c_fixed_enum", FeatureCondition::kC, FeatureCondition::kAlways},
    {"c_generic_selections", FeatureCondition::kC, FeatureCondition::kAlways},
    {"c_static_assert", FeatureCondition::kC, FeatureCondition::kAlways},
    {"c_thread_local", FeatureCondition::kC},
    {"cxx_access_control_sfinae", FeatureCondition::kCxx},
    {"cxx_aggregate_nsdmi", FeatureCondition::kCxx},
    {"cxx_alias_templates", FeatureCondition::kCxx},
    {"cxx_alignas", FeatureCondition::kCxx},
    {"cxx_alignof", FeatureCondition::kCxx},
    {"cxx_atomic", FeatureCondition::kCxx},
    {"cxx_attributes", FeatureCondition::kCxx},
    {"cxx_attributes_on_using_declarations", FeatureCondition::kNever,
     FeatureCondition::kCxx},
    {"cxx_auto_type", FeatureCondition::kCxx},
    {"cxx_binary_literals", FeatureCondition::kCxx, FeatureCondition::kAlways},
    {"cxx_constexpr", FeatureCondition::kCxx},
    {"cxx_contextual_conversions", FeatureCondition::kCxx},
    {"cxx_constexpr_string_builtins", FeatureCondition::kCxx},
    {"cxx_decltype", FeatureCondition::kCxx},
    {"cxx_decltype_auto", FeatureCondition::kCxx},
    {"cxx_decltype_incomplete_return_types", FeatureCondition::kCxx},
    {"cxx_default_function_template_args", FeatureCondition::kCxx},
    {"cxx_defaulted_functions", FeatureCondition::kCxx},
    {"cxx_delegating_constructors", FeatureCondition::kCxx},
    {"cxx_deleted_functions", FeatureCondition::kCxx},
    {"cxx_exceptions", FeatureCondition::kCxxExceptions},
    {"cxx_explicit_conversions", FeatureCondition::kCxx},
    {"cxx_explicit_this_parameter", FeatureCondition::kNever,
     FeatureCondition::kCxx},
    {"cxx_fixed_enum", FeatureCondition::kNever, FeatureCondition::kAlways},
    {"cxx_generalized_initializers", FeatureCondition::kCxx},
    {"cxx_generalized_nttp", FeatureCondition::kNever, FeatureCondition::kCxx},
    {"cxx_generic_lambdas", FeatureCondition::kCxx},
    {"cxx_implicit_moves", FeatureCondition::kCxx},
    {"cxx_inheriting_constructors", FeatureCondition::kCxx},
    {"cxx_init_captures", FeatureCondition::kCxx},
    {"cxx_inline_namespaces", FeatureCondition::kCxx},
    {"cxx_lambdas", FeatureCondition::kCxx},
    {"cxx_local_type_template_args", FeatureCondition::kCxx},
    {"cxx_noexcept", FeatureCondition::kCxx},
    {"cxx_nonstatic_member_init", FeatureCondition::kCxx},
    {"cxx_nullptr", FeatureCondition::kCxx},
    {"cxx_override_control", FeatureCondition::kCxx},
    {"cxx_range_for", FeatureCondition::kCxx},
    {"cxx_raw_string_literals", FeatureCondition::kCxx},
    {"cxx_reference_qualified_functions", FeatureCondition::kCxx},
    {"cxx_relaxed_constexpr", FeatureCondition::kCxx},
    {"cxx_return_type_deduction", FeatureCondition::kCxx},
    {"cxx_rtti", FeatureCondition::kCxxRtti},
    {"cxx_rvalue_references", FeatureCondition::kCxx},
    {"cxx_static_assert", FeatureCondition::kCxx},
    {"cxx_strong_enums", FeatureCondition::kCxx},
    {"cxx_thread_local", FeatureCondition::kCxx},
    {"cxx_trailing_return", FeatureCondition::kCxx},
    {"cxx_unicode_literals", FeatureCondition::kCxx},
    {"cxx_unrestricted_unions", FeatureCondition::kCxx},
    {"cxx_user_literals", FeatureCondition::kCxx},
    {"cxx_variable_templates", FeatureCondition::kCxx},
    {"cxx_variadic_templates", FeatureCondition::kCxx},
    {"nullability", FeatureCondition::kAlways},
    {"nullability_nullable_result", FeatureCondition::kAlways},
    {"nullability_on_arrays", FeatureCondition::kAlways},
};

inline auto getHeaderName(const cxx::Include& include) -> std::string {
  return std::visit([](const auto& include) { return include.fileName; },
                    include);
}

}  // namespace

namespace cxx {

namespace {

struct SourceFile;

struct Tok {
  std::uint32_t offset = 0;
  std::uint32_t length = 0;
  std::uint32_t textIndex = 0;
  std::uint16_t sourceFile = 0;
  TokenKind kind = TokenKind::T_EOF_SYMBOL;
  std::uint8_t bol : 1 = false;
  std::uint8_t space : 1 = false;
  std::uint8_t generated : 1 = false;
  std::uint8_t isFromMacroBody : 1 = false;
  std::uint8_t noexpand : 1 = false;
  std::uint8_t dirty : 1 = false;

  [[nodiscard]] auto is(TokenKind k) const -> bool { return kind == k; }
  [[nodiscard]] auto isNot(TokenKind k) const -> bool { return kind != k; }
};

static_assert(sizeof(Tok) == 16);

using TokVector = std::vector<Tok>;
using TokSpan = std::span<const Tok>;

struct SourceFile {
  struct LineDirective {
    std::uint32_t physicalLine = 0;
    std::uint32_t presumedLine = 0;
    std::string fileName;
  };
  std::vector<LineDirective> lineDirectives;

  auto getPresumedPosition(unsigned offset) const -> SourcePosition {
    auto position = getTokenStartPosition(offset);
    auto it = std::upper_bound(lineDirectives.begin(), lineDirectives.end(),
                               position.line,
                               [](auto line, const LineDirective& directive) {
                                 return line < directive.physicalLine;
                               });
    if (it != lineDirectives.begin()) {
      --it;
      position.line = it->presumedLine + position.line - it->physicalLine;
      position.fileName = it->fileName;
    }
    return position;
  }

  std::string fileName;
  std::string identity;
  std::string source;
  mutable std::vector<int> lines;
  mutable unsigned lastLineOffset_ = ~0u;
  mutable unsigned lastOffset_ = 0;
  mutable std::uint32_t lastColumn_ = 0;
  enum class HeaderGuardState : std::uint8_t {
    kStart,
    kSawIfndef,
    kActive,
    kClosed,
    kDisqualified,
  };

  mutable bool linesComputed = false;
  std::string headerGuardName;
  HeaderGuardState guardState = HeaderGuardState::kDisqualified;
  int id = 0;
  Token includedFrom;
  bool pragmaOnceProtected = false;
  bool isSystemHeader = false;

  SourceFile() noexcept = default;
  SourceFile(const SourceFile&) = default;
  auto operator=(const SourceFile&) -> SourceFile& = default;
  SourceFile(SourceFile&&) noexcept = default;
  auto operator=(SourceFile&&) noexcept -> SourceFile& = default;

  SourceFile(std::string fileName, std::string source,
             std::uint32_t id) noexcept
      : fileName(std::move(fileName)), source(std::move(source)), id(id) {}

  void ensureLineMap() const {
    if (linesComputed) return;
    linesComputed = true;
    std::size_t offset = 0;
    lines.push_back(0);
    const auto hasCarriageReturns = source.find('\r') != std::string::npos;
    while (offset < source.length()) {
      const auto index = hasCarriageReturns
                             ? source.find_first_of("\r\n", offset)
                             : source.find('\n', offset);
      if (index == std::string::npos) break;
      offset = index + 1;
      if (source[index] == '\r' && offset < source.size() &&
          source[offset] == '\n') {
        ++offset;
      }
      lines.push_back(static_cast<int>(offset));
    }
  }

  [[nodiscard]] auto getTokenStartPosition(unsigned offset) const
      -> SourcePosition {
    ensureLineMap();
    auto it = std::upper_bound(lines.cbegin(), lines.cend(),
                               static_cast<int>(offset));
    if (it != lines.cbegin()) --it;
    assert(*it <= int(offset));
    auto line = std::uint32_t(std::distance(cbegin(lines), it) + 1);
    const auto lineOffset = static_cast<unsigned>(*it);

    // Counting the column means walking the line, so a caller that asks for
    // one position after another - the archive encoder, the code generator
    // building MLIR locations, a diagnostic renderer - would rescan the same
    // prefix every time. Continue from the last answer when it is on the same
    // line and no later than this one.
    std::uint32_t column = 0;

    if (lineOffset == lastLineOffset_ && offset >= lastOffset_) {
      column = lastColumn_ +
               std::uint32_t(utf8::distance(cbegin(source) + lastOffset_,
                                            cbegin(source) + offset));
    } else {
      column = std::uint32_t(utf8::distance(cbegin(source) + lineOffset,
                                            cbegin(source) + offset)) +
               1;
    }

    lastLineOffset_ = lineOffset;
    lastOffset_ = offset;
    lastColumn_ = column;

    return SourcePosition{fileName, line, column};
  }

  [[nodiscard]] auto offsetAt(std::uint32_t line, std::uint32_t column) const
      -> std::uint32_t {
    ensureLineMap();
    if (line == 0 && column == 0) return 0;
    if (line > lines.size()) return static_cast<std::uint32_t>(source.size());
    const auto start = source.data();
    const auto last = start + source.size();
    const auto offsetOfTheLine = lines[line - 1];
    auto it = start + offsetOfTheLine;
    for (std::uint32_t i = 1; i < column; ++i) {
      (void)utf8::next(it, last);
    }
    return static_cast<std::uint32_t>(it - start);
  }
};

struct IdentEntry;

struct ObjectMacro {
  std::string name;
  TokVector body;
  std::vector<IdentEntry*> bodyIdents;
  bool hasPaste = false;

  ObjectMacro(std::string name, TokVector body)
      : name(std::move(name)), body(std::move(body)) {}
};

struct FunctionMacro {
  std::string name;
  std::vector<std::string> formals;
  TokVector body;
  std::vector<IdentEntry*> bodyIdents;
  std::vector<std::int32_t> bodyParamIndex;
  bool variadic = false;
  bool hasSpecial = false;

  FunctionMacro(std::string name, std::vector<std::string> formals,
                TokVector body, bool variadic)
      : name(std::move(name)),
        formals(std::move(formals)),
        body(std::move(body)),
        variadic(variadic) {}
};

[[nodiscard]] auto invocationArgumentCount(const FunctionMacro& macro,
                                           std::size_t parsedArguments)
    -> std::size_t {
  if (parsedArguments > 0) return parsedArguments;
  if (macro.formals.empty() && !macro.variadic) return 0;
  return 1;
}

[[nodiscard]] auto hasValidArgumentCount(const FunctionMacro& macro,
                                         std::size_t argumentCount) -> bool {
  if (macro.variadic) return argumentCount >= macro.formals.size();
  return argumentCount == macro.formals.size();
}

[[nodiscard]] auto argumentCountMismatch(const FunctionMacro& macro,
                                         std::size_t argumentCount)
    -> std::string {
  if (macro.variadic) {
    return std::format(
        "the invocation of function-like macro '{}' has {} arguments; there "
        "shall be at least as many arguments as parameters ({})",
        macro.name, argumentCount, macro.formals.size());
  }
  return std::format(
      "the invocation of function-like macro '{}' has {} arguments; the "
      "number of arguments shall equal the number of parameters ({})",
      macro.name, argumentCount, macro.formals.size());
}

struct MacroExpansionContext {
  const Tok* tok = nullptr;
  const Tok* pos = nullptr;
  const Tok* end = nullptr;
};

struct BuiltinObjectMacro {
  std::string name;
  std::function<auto(MacroExpansionContext)->TokVector> expand;

  BuiltinObjectMacro(
      std::string name,
      std::function<auto(MacroExpansionContext)->TokVector> expand)
      : name(std::move(name)), expand(std::move(expand)) {}
};

struct BuiltinFunctionMacro {
  std::string name;
  std::function<auto(MacroExpansionContext)->TokVector> expand;

  BuiltinFunctionMacro(
      std::string name,
      std::function<auto(MacroExpansionContext)->TokVector> expand)
      : name(std::move(name)), expand(std::move(expand)) {}
};

using Macro = std::variant<ObjectMacro, FunctionMacro, BuiltinObjectMacro,
                           BuiltinFunctionMacro>;

struct TransparentStringHash {
  using is_transparent = void;
  auto operator()(std::string_view s) const noexcept -> std::size_t {
    return std::hash<std::string_view>{}(s);
  }
};

struct TransparentStringEqual {
  using is_transparent = void;
  auto operator()(std::string_view a, std::string_view b) const noexcept
      -> bool {
    return a == b;
  }
};

[[nodiscard]] inline auto getMacroName(const Macro& macro) -> std::string_view {
  return std::visit([](const auto& m) -> std::string_view { return m.name; },
                    macro);
}

[[nodiscard]] inline auto getMacroBody(const Macro& macro) -> const TokVector* {
  struct Visitor {
    auto operator()(const ObjectMacro& m) const -> const TokVector* {
      return &m.body;
    }
    auto operator()(const FunctionMacro& m) const -> const TokVector* {
      return &m.body;
    }
    auto operator()(const BuiltinObjectMacro&) const -> const TokVector* {
      return nullptr;
    }
    auto operator()(const BuiltinFunctionMacro&) const -> const TokVector* {
      return nullptr;
    }
  };
  return std::visit(Visitor{}, macro);
}

[[nodiscard]] inline auto isFunctionLikeMacro(const Macro& macro) -> bool {
  return std::holds_alternative<FunctionMacro>(macro) ||
         std::holds_alternative<BuiltinFunctionMacro>(macro);
}

static auto isSameBody(
    const TokVector& a, const TokVector& b,
    const std::vector<std::string>& texts,
    const std::vector<std::unique_ptr<SourceFile>>& sourceFiles) -> bool {
  if (a.size() != b.size()) return false;
  auto getTextOf = [&](const Tok& tk) -> std::string_view {
    if (tk.dirty && tk.textIndex > 0) return texts[tk.textIndex - 1];
    if (tk.sourceFile > 0 && tk.sourceFile <= sourceFiles.size()) {
      const auto& src = sourceFiles[tk.sourceFile - 1]->source;
      return std::string_view(src).substr(tk.offset, tk.length);
    }
    return {};
  };
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].kind != b[i].kind) return false;
    if (getTextOf(a[i]) != getTextOf(b[i])) return false;
  }
  return true;
}

struct PreprocessingInteger {
  std::uintmax_t bits = 0;
  bool isUnsigned = false;

  [[nodiscard]] static auto makeSigned(std::intmax_t value)
      -> PreprocessingInteger {
    return {static_cast<std::uintmax_t>(value), false};
  }

  [[nodiscard]] static auto makeUnsigned(std::uintmax_t value)
      -> PreprocessingInteger {
    return {value, true};
  }

  [[nodiscard]] static auto makeBoolean(bool value) -> PreprocessingInteger {
    return makeSigned(value ? 1 : 0);
  }

  [[nodiscard]] auto asSigned() const -> std::intmax_t {
    return static_cast<std::intmax_t>(bits);
  }

  [[nodiscard]] auto isTrue() const -> bool { return bits != 0; }

  [[nodiscard]] auto isNegative() const -> bool {
    return !isUnsigned && asSigned() < 0;
  }
};

[[nodiscard]] auto resultIsUnsigned(PreprocessingInteger left,
                                    PreprocessingInteger right) -> bool {
  return left.isUnsigned || right.isUnsigned;
}

[[nodiscard]] auto compareIntegers(PreprocessingInteger left,
                                   PreprocessingInteger right)
    -> std::strong_ordering {
  if (resultIsUnsigned(left, right)) return left.bits <=> right.bits;
  return left.asSigned() <=> right.asSigned();
}

[[nodiscard]] auto withSignedness(std::uintmax_t bits, bool isUnsigned)
    -> PreprocessingInteger {
  return {bits, isUnsigned};
}

[[nodiscard]] auto magnitudeOf(PreprocessingInteger value)
    -> PreprocessingInteger {
  return PreprocessingInteger::makeUnsigned(std::uintmax_t{0} - value.bits);
}

[[nodiscard]] auto shiftLeft(PreprocessingInteger value,
                             PreprocessingInteger count)
    -> PreprocessingInteger;

[[nodiscard]] auto shiftRight(PreprocessingInteger value,
                              PreprocessingInteger count)
    -> PreprocessingInteger {
  if (count.isNegative()) return shiftLeft(value, magnitudeOf(count));
  constexpr std::uintmax_t kWidth = std::numeric_limits<std::uintmax_t>::digits;
  if (count.bits >= kWidth) {
    const auto fill =
        value.isNegative() ? ~std::uintmax_t{0} : std::uintmax_t{0};
    return withSignedness(fill, value.isUnsigned);
  }
  if (value.isUnsigned)
    return PreprocessingInteger::makeUnsigned(value.bits >> count.bits);
  return PreprocessingInteger::makeSigned(value.asSigned() >> count.bits);
}

[[nodiscard]] auto shiftLeft(PreprocessingInteger value,
                             PreprocessingInteger count)
    -> PreprocessingInteger {
  if (count.isNegative()) return shiftRight(value, magnitudeOf(count));
  constexpr std::uintmax_t kWidth = std::numeric_limits<std::uintmax_t>::digits;
  if (count.bits >= kWidth) return withSignedness(0, value.isUnsigned);
  return withSignedness(value.bits << count.bits, value.isUnsigned);
}

[[nodiscard]] auto divideIntegers(PreprocessingInteger left,
                                  PreprocessingInteger right)
    -> PreprocessingInteger {
  if (right.bits == 0) return PreprocessingInteger::makeSigned(0);
  if (resultIsUnsigned(left, right))
    return PreprocessingInteger::makeUnsigned(left.bits / right.bits);
  if (left.asSigned() == std::numeric_limits<std::intmax_t>::min() &&
      right.asSigned() == -1)
    return left;
  return PreprocessingInteger::makeSigned(left.asSigned() / right.asSigned());
}

[[nodiscard]] auto remainderIntegers(PreprocessingInteger left,
                                     PreprocessingInteger right)
    -> PreprocessingInteger {
  if (right.bits == 0) return PreprocessingInteger::makeSigned(0);
  if (resultIsUnsigned(left, right))
    return PreprocessingInteger::makeUnsigned(left.bits % right.bits);
  if (right.asSigned() == -1) return PreprocessingInteger::makeSigned(0);
  return PreprocessingInteger::makeSigned(left.asSigned() % right.asSigned());
}

[[nodiscard]] auto applyBinaryOperator(TokenKind op, PreprocessingInteger left,
                                       PreprocessingInteger right)
    -> PreprocessingInteger {
  const auto isUnsigned = resultIsUnsigned(left, right);
  switch (op) {
    case TokenKind::T_STAR:
      return withSignedness(left.bits * right.bits, isUnsigned);
    case TokenKind::T_SLASH:
      return divideIntegers(left, right);
    case TokenKind::T_PERCENT:
      return remainderIntegers(left, right);
    case TokenKind::T_PLUS:
      return withSignedness(left.bits + right.bits, isUnsigned);
    case TokenKind::T_MINUS:
      return withSignedness(left.bits - right.bits, isUnsigned);
    case TokenKind::T_LESS_LESS:
      return shiftLeft(left, right);
    case TokenKind::T_GREATER_GREATER:
      return shiftRight(left, right);
    case TokenKind::T_LESS_EQUAL:
      return PreprocessingInteger::makeBoolean(compareIntegers(left, right) <=
                                               0);
    case TokenKind::T_GREATER_EQUAL:
      return PreprocessingInteger::makeBoolean(compareIntegers(left, right) >=
                                               0);
    case TokenKind::T_LESS:
      return PreprocessingInteger::makeBoolean(compareIntegers(left, right) <
                                               0);
    case TokenKind::T_GREATER:
      return PreprocessingInteger::makeBoolean(compareIntegers(left, right) >
                                               0);
    case TokenKind::T_EQUAL_EQUAL:
      return PreprocessingInteger::makeBoolean(left.bits == right.bits);
    case TokenKind::T_EXCLAIM_EQUAL:
      return PreprocessingInteger::makeBoolean(left.bits != right.bits);
    case TokenKind::T_AMP:
      return withSignedness(left.bits & right.bits, isUnsigned);
    case TokenKind::T_CARET:
      return withSignedness(left.bits ^ right.bits, isUnsigned);
    case TokenKind::T_BAR:
      return withSignedness(left.bits | right.bits, isUnsigned);
    case TokenKind::T_AMP_AMP:
      return PreprocessingInteger::makeBoolean(left.isTrue() && right.isTrue());
    case TokenKind::T_BAR_BAR:
      return PreprocessingInteger::makeBoolean(left.isTrue() || right.isTrue());
    default:
      cxx_runtime_error(std::format("invalid operator '{}'", Token::spell(op)));
  }
}

struct IdentEntry {
  std::string spelling;
  std::size_t hash = 0;
  const Identifier* ident = nullptr;
  std::unique_ptr<Macro> macro;
  TokenKind keywordKind = TokenKind::T_IDENTIFIER;
  int keywordAliasId = 0;
  std::uint32_t keywordEpoch = 0;
  bool tainted = false;
  bool isPragmaOp = false;
  bool isDefined = false;
};

class IdentTable {
 public:
  IdentTable() { slots_.assign(2048, Slot{}); }

  [[nodiscard]] auto find(std::string_view text) const -> IdentEntry* {
    if (slots_.empty()) return nullptr;
    const auto hash = std::hash<std::string_view>{}(text);
    const auto m = slots_.size() - 1;
    for (auto index = slotOf(hash, m);; index = (index + 1) & m) {
      const auto& slot = slots_[index];
      if (!slot.entry) return nullptr;
      if (slot.hash == hash && slot.entry->spelling == text) return slot.entry;
    }
  }

  [[nodiscard]] auto get(std::string_view text) -> IdentEntry* {
    const auto hash = std::hash<std::string_view>{}(text);
    const auto m = slots_.size() - 1;
    for (auto index = slotOf(hash, m);; index = (index + 1) & m) {
      const auto& slot = slots_[index];
      if (!slot.entry) {
        if ((entries_.size() + 1) * 4 > slots_.size() * 3) {
          grow();
          return insertNew(text, hash);
        }
        auto& entry = entries_.emplace_back();
        entry.spelling.assign(text);
        entry.hash = hash;
        entry.isPragmaOp = (text == "_Pragma");
        entry.isDefined = (text == "defined");
        slots_[index] = Slot{&entry, hash};
        return &entry;
      }
      if (slot.hash == hash && slot.entry->spelling == text) return slot.entry;
    }
  }

  [[nodiscard]] auto entries() -> std::deque<IdentEntry>& { return entries_; }
  [[nodiscard]] auto entries() const -> const std::deque<IdentEntry>& {
    return entries_;
  }

 private:
  struct Slot {
    IdentEntry* entry = nullptr;
    std::size_t hash = 0;
  };

  [[nodiscard]] static auto slotOf(std::size_t hash, std::size_t mask)
      -> std::size_t {
    const auto mixed = static_cast<std::uint64_t>(hash) * 0x9e3779b97f4a7c15ull;
    return static_cast<std::size_t>(mixed >> 16) & mask;
  }

  [[nodiscard]] auto insertNew(std::string_view text, std::size_t hash)
      -> IdentEntry* {
    const auto m = slots_.size() - 1;
    auto index = slotOf(hash, m);
    while (slots_[index].entry) index = (index + 1) & m;
    auto& entry = entries_.emplace_back();
    entry.spelling.assign(text);
    entry.hash = hash;
    entry.isPragmaOp = (text == "_Pragma");
    entry.isDefined = (text == "defined");
    slots_[index] = Slot{&entry, hash};
    return &entry;
  }

  void grow() {
    auto previous = std::move(slots_);
    const auto newSize = std::max<std::size_t>(2048, previous.size() * 2);
    slots_.assign(newSize, Slot{});
    const auto m = newSize - 1;
    for (const auto& slot : previous) {
      if (!slot.entry) continue;
      auto index = slotOf(slot.hash, m);
      while (slots_[index].entry) index = (index + 1) & m;
      slots_[index] = slot;
    }
  }

  std::deque<IdentEntry> entries_;
  std::vector<Slot> slots_;
};

}  // namespace

struct Preprocessor::Private {
  enum class ConditionalBranch { kActive, kSeeking, kSkipped };

  struct ConditionalGroup {
    Tok opening;
    ConditionalBranch branch;
    bool sawElse = false;
  };

  using ConditionalGroups = std::vector<ConditionalGroup>;

  [[nodiscard]] static auto isSkipping(std::span<const ConditionalGroup> groups)
      -> bool {
    return !groups.empty() &&
           groups.back().branch != ConditionalBranch::kActive;
  }

  struct Cursor {
    enum Kind { FileCursor, ExpansionCursor, TokenRangeCursor };
    Kind kind = FileCursor;
    SourceFile* sourceFile = nullptr;
    fs::path currentPath;
    int includeDepth = 0;
    IdentEntry* untaintOnPop = nullptr;
    TokVector ownedTokens;
    ConditionalGroups conditionals;
    std::unique_ptr<Lexer> lexer;
    Tok pendingTok{};
    bool hasPendingTok = false;
    bool lexDone = false;
    const Tok* begin = nullptr;
    const Tok* end = nullptr;
    const Tok* pos = nullptr;

    void initFromSourceFile(LanguageKind lang, bool keepComments) {
      begin = end = pos = nullptr;
      hasPendingTok = false;
      lexDone = false;
      if (sourceFile) {
        lexer = std::make_unique<Lexer>(sourceFile->source, lang);
        lexer->setPreprocessing(true);
        lexer->setKeepComments(keepComments);
      } else {
        lexer.reset();
        lexDone = true;
      }
    }

    void initFromOwned() {
      if (!ownedTokens.empty()) {
        begin = ownedTokens.data();
        end = begin + ownedTokens.size();
        pos = begin;
      } else {
        begin = end = pos = nullptr;
      }
    }

    [[nodiscard]] auto atEnd() const -> bool {
      return pos == nullptr || pos >= end;
    }

    [[nodiscard]] auto current() const -> const Tok& { return *pos; }

    void advance() { ++pos; }
  };

  Preprocessor* preprocessor_ = nullptr;
  Control* control_ = nullptr;
  DiagnosticsClient* diagnosticsClient_ = nullptr;
  CommentHandler* commentHandler_ = nullptr;
  LanguageKind language_ = LanguageKind::kCXX;
  long cplusplusVersion_ = 202400L;
  long stdcVersion_ = 202311L;
  TripleArch targetArch_ = TripleArch::kUnknown;
  bool exceptionsEnabled_ = true;
  bool rttiEnabled_ = true;
  bool blocksEnabled_ = false;
  bool disableCurrentDirSearch_ = false;
  struct PendingConcatenation {
    std::string spelling;
    std::string encodingPrefix;
  };

  std::optional<PendingConcatenation> pendingConcatenation_;
  std::vector<std::string> systemIncludePaths_;
  std::vector<std::string> systemFrameworkPaths_;
  std::vector<std::string> userFrameworkPaths_;
  std::vector<std::string> quoteIncludePaths_;
  std::vector<std::string> userIncludePaths_;
  std::vector<std::pair<std::string, bool>> includedFiles_;
  IdentTable idents_;
  int taintedCount_ = 0;
  std::uint32_t keywordEpoch_ = 1;
  std::unordered_map<std::string, Macro> builtinMacros_;
  std::unordered_map<std::string, std::string> ifndefProtectedFiles_;
  std::unordered_set<std::string> pragmaOnceProtectedFiles_;
  std::vector<std::unique_ptr<SourceFile>> sourceFiles_;
  fs::path currentPath_;
  mutable fs::FileIdentities fileIdentities_;
  std::string date_;
  std::string time_;
  std::function<void(const std::string&, int)> willIncludeHeader_;
  std::deque<Cursor> cursors_;

  struct Dep {
    std::string local;
    Include include;
    bool isIncludeNext = false;
    bool exists = false;
  };
  std::vector<Dep> dependencies_;
  std::function<auto()->std::optional<PreprocessingState>> continuation_;
  std::optional<SourcePosition> codeCompletionLocation_;
  std::uint32_t codeCompletionOffset_ = 0;
  bool hasCodeCompletionRequest_ = false;
  std::optional<IncludeCompletion> includeCompletion_;
  bool includeCompletionOnly_ = false;
  int localCount_ = 0;

  int counter_ = 0;
  int includeDepth_ = 0;
  int builtinsFileId_ = 0;
  int mainSourceFileId_ = 0;
  bool preambleOnly_ = false;
  bool preambleEligible_ = true;
  bool preambleHasInclude_ = false;
  std::size_t preambleDirectiveEnd_ = 0;
  std::optional<std::size_t> preambleSize_;
  std::optional<std::size_t> firstMainInputOffset_;
  std::optional<PreprocessorSnapshot> preambleState_;

  bool omitLineMarkers_ = false;
  std::unordered_map<std::string, SourceFile*> sourceFileIndex_;

  int currentPack_ = 0;
  std::vector<PackStackEntry> packStack_;
  std::vector<std::string> texts_;

  std::vector<TokVector> expansionPool_;

  struct ResolveResult {
    std::string fileName;
    bool isSystemHeader = false;
  };

  struct IncludeCacheKey {
    bool isQuoted = false;
    bool isIncludeNext = false;
    std::string currentPath;
    std::string headerName;

    auto operator<=>(const IncludeCacheKey& other) const = default;
  };

  mutable std::map<IncludeCacheKey, std::optional<ResolveResult>> resolveCache_;

  Private();

  void initialize();

  [[nodiscard]] auto addText(std::string s) -> std::uint32_t {
    texts_.push_back(std::move(s));
    return static_cast<std::uint32_t>(texts_.size());
  }

  [[nodiscard]] auto getText(const Tok& tk) const -> std::string_view {
    if (tk.dirty && tk.textIndex > 0) {
      if (tk.textIndex > texts_.size()) {
        cxx_runtime_error("preprocessor token text was released");
      }
      return texts_[tk.textIndex - 1];
    }
    if (tk.sourceFile > 0 && tk.sourceFile <= sourceFiles_.size()) {
      const auto& src = sourceFiles_[tk.sourceFile - 1]->source;
      return std::string_view(src).substr(tk.offset, tk.length);
    }
    return {};
  }

  [[nodiscard]] auto acquireExpansionBuffer() -> TokVector {
    if (!expansionPool_.empty()) {
      auto buf = std::move(expansionPool_.back());
      expansionPool_.pop_back();
      buf.clear();
      return buf;
    }
    return TokVector{};
  }

  void releaseExpansionBuffer(TokVector buf) {
    buf.clear();
    expansionPool_.push_back(std::move(buf));
  }

  [[nodiscard]] auto makeTok(const Lexer& lex, int sourceFile) -> Tok {
    Tok tk;
    tk.sourceFile = static_cast<std::uint16_t>(sourceFile);
    tk.kind = lex.tokenKind();
    tk.offset = lex.tokenPos();
    tk.length = lex.tokenLength();
    tk.bol = lex.tokenStartOfLine();
    tk.space = lex.tokenLeadingSpace();
    return tk;
  }

  [[nodiscard]] auto genTok(TokenKind kind, const std::string_view& text)
      -> Tok {
    Tok tk;
    tk.kind = kind;
    tk.generated = true;
    tk.dirty = true;
    tk.length = static_cast<std::uint32_t>(text.length());
    tk.textIndex = addText(std::string(text));
    return tk;
  }

  [[nodiscard]] auto copyTok(const Tok& src) -> Tok { return src; }

  [[nodiscard]] auto satisfies(FeatureCondition condition,
                               const FeatureTest& test) const -> bool {
    switch (condition) {
      case FeatureCondition::kNever:
        return false;
      case FeatureCondition::kAlways:
        return true;
      case FeatureCondition::kC:
        return language_ == LanguageKind::kC;
      case FeatureCondition::kCxx:
        return language_ == LanguageKind::kCXX;
      case FeatureCondition::kCxxExceptions:
        return language_ == LanguageKind::kCXX && exceptionsEnabled_;
      case FeatureCondition::kCxxRtti:
        return language_ == LanguageKind::kCXX && rttiEnabled_;
      case FeatureCondition::kBlocks:
        return blocksEnabled_;
      case FeatureCondition::kAttribute:
        return supportsGnuAttribute(test.attribute, *control_->memoryLayout());
    }
    return false;
  }

  [[nodiscard]] static auto featureName(std::string_view id)
      -> std::string_view {
    if (!id.starts_with("__")) return id;
    auto spelled = id.substr(2);
    if (!spelled.ends_with("__")) return id;
    spelled.remove_suffix(2);
    return spelled;
  }

  [[nodiscard]] static auto featureTest(std::string_view id)
      -> const FeatureTest* {
    auto it =
        std::ranges::find(featureTests, featureName(id), &FeatureTest::name);
    if (it == std::ranges::end(featureTests)) return nullptr;
    return &*it;
  }

  [[nodiscard]] auto hasFeature(std::string_view id) const -> bool {
    auto test = featureTest(id);
    return test && satisfies(test->feature, *test);
  }

  [[nodiscard]] auto hasExtension(std::string_view id) const -> bool {
    auto test = featureTest(id);
    if (!test) return false;
    if (satisfies(test->feature, *test)) return true;
    return satisfies(test->extension, *test);
  }

  [[nodiscard]] auto tokenForDiagnostic(const Tok& tk) const -> Token {
    Token token(tk.kind, tk.offset, tk.length);
    token.setFileId(tk.sourceFile);
    token.setLeadingSpace(tk.space);
    token.setStartOfLine(tk.bol);
    return token;
  }

  void error(const Tok* tk, std::string message) const {
    if (!tk) {
      cxx_runtime_error(std::format("no source location: {}", message));
    } else {
      diagnosticsClient_->report(tokenForDiagnostic(*tk), Severity::Error,
                                 std::move(message));
    }
  }

  void warning(const Tok* tk, std::string message) const {
    if (!tk) {
      cxx_runtime_error(std::format("no source location: {}", message));
    } else {
      diagnosticsClient_->report(tokenForDiagnostic(*tk), Severity::Warning,
                                 std::move(message));
    }
  }

  void error(const Token& token, std::string message) const {
    diagnosticsClient_->report(token, Severity::Error, std::move(message));
  }

  void warning(const Token& token, std::string message) const {
    diagnosticsClient_->report(token, Severity::Warning, std::move(message));
  }

  [[nodiscard]] auto findSourceFile(const std::string& fileName)
      -> SourceFile* {
    auto it = sourceFileIndex_.find(fileName);
    if (it != sourceFileIndex_.end()) return it->second;
    return nullptr;
  }

  [[nodiscard]] auto createSourceFile(std::string fileName, std::string source)
      -> SourceFile*;

  void enterIncludedFile(SourceFile* sourceFile, const Token& location,
                         bool isSystemHeader);

  [[nodiscard]] auto fileIdentity(const std::string& fileName) const
      -> const std::string&;

  void finishSourceFile(const Cursor& cursor);

  auto readFileToken(Cursor& cursor, bool sameLine = false) -> bool;
  [[nodiscard]] auto takeFileToken(Cursor& cursor) -> Tok;
  void readFileChunk(Cursor& cursor, Tok first);
  void refillFileCursor(Cursor& cursor, bool skipMode);
  [[nodiscard]] auto appendFileCursorTokens(Cursor& cursor) -> bool;

  [[nodiscard]] auto tokenize(const std::string_view& source, int sourceFile,
                              bool bol) -> TokVector;

  void skipLine(const Tok*& pos, const Tok* end);

  struct ParsedIncludeDirective {
    Include header;
    bool includeNext = false;
    Token location;
  };

  struct ParsedIfDirective {
    TokVector expression;
    Tok keyword;
  };

  using ParsedDirective =
      std::variant<std::monostate, ParsedIncludeDirective, ParsedIfDirective>;

  [[nodiscard]] auto parseDirective(Cursor& cursor, const Tok* directiveLine,
                                    const Tok* directiveEnd,
                                    std::optional<Tok>& pragmaToken)
      -> ParsedDirective;

  [[nodiscard]] auto parseIncludeDirective(const Tok* directive, const Tok* ts,
                                           const Tok* lineEnd)
      -> std::optional<ParsedIncludeDirective>;

  struct IncludeCursor {
    bool inDirective = false;
    std::optional<IncludeCompletionRequest> request;
  };

  [[nodiscard]] auto locateCursorInInclude(const SourceFile* source,
                                           const Tok* directiveLine) const
      -> IncludeCursor;

  [[nodiscard]] auto parseHeaderName(const Tok*& ts, const Tok* lineEnd)
      -> std::optional<Include>;

  [[nodiscard]] auto handlePragma(std::uint32_t fileId, std::uint32_t offset,
                                  const Tok* ts, const Tok* end)
      -> std::optional<Tok>;

  [[nodiscard]] auto destringize(std::string_view spelling) const
      -> std::string;

  template <typename EmitToken>
  [[nodiscard]] auto expandPragmaOperator(Cursor& cursor,
                                          const EmitToken& emitToken) -> bool;

  [[nodiscard]] auto spliceAcrossCursorBoundary(bool requireLeftParen) -> bool;

  template <typename EmitToken>
  [[nodiscard]] auto expand(const EmitToken& emitToken) -> PreprocessingState;

  [[nodiscard]] auto expandTokens(const Tok* begin, const Tok* end,
                                  bool inConditionalExpression) -> TokVector;

  template <typename EmitToken>
  void expandOne(Cursor& cursor, bool inConditionalExpression,
                 const EmitToken& emitToken);

  template <typename EmitToken>
  auto replaceIsDefinedMacro(Cursor& cursor, bool inConditionalExpression,
                             const EmitToken& emitToken) -> bool;

  [[nodiscard]] auto expandMacro(Cursor& cursor, IdentEntry* entry) -> bool;

  [[nodiscard]] auto expandObjectLikeMacro(Cursor& cursor, const Macro* macro,
                                           IdentEntry* entry) -> bool;

  [[nodiscard]] auto expandFunctionLikeMacro(Cursor& cursor, const Macro* macro,
                                             IdentEntry* entry) -> bool;

  [[nodiscard]] auto findMacroInvocation() -> bool;

  struct FilteredArgs {
    TokVector tokens;
    const Tok* rest = nullptr;
  };

  [[nodiscard]] auto filterDirectivesInArgs(Cursor& cursor) -> FilteredArgs;

  auto handleConditionalDirective(ConditionalGroups& groups,
                                  PreprocessorDirectiveKind kind,
                                  const Tok* keyword, const Tok* lineEnd)
      -> bool;
  void reportOpenConditionals(const ConditionalGroups& groups) const;
  void selectConditionalBranch(ConditionalGroup& group,
                               const TokVector& expression, const Tok& keyword);

  using TokRange = std::pair<const Tok*, const Tok*>;

  [[nodiscard]] auto substitute(const Tok& pointOfSubstitution,
                                const Macro* macro,
                                const std::vector<TokRange>& actuals,
                                const std::vector<TokRange>& expandedActuals)
      -> TokVector;

  [[nodiscard]] auto merge(const Tok& left, const Tok& right) -> Tok;

  [[nodiscard]] auto stringize(const Tok& pointOfSubstitution, const Tok* begin,
                               const Tok* end) -> Tok;

  [[nodiscard]] auto findIdent(std::string_view text) const -> IdentEntry* {
    return idents_.find(text);
  }

  [[nodiscard]] auto getIdent(std::string_view text) -> IdentEntry* {
    return idents_.get(text);
  }

  void prepareMacro(Macro& macro) {
    if (auto* obj = std::get_if<ObjectMacro>(&macro)) {
      obj->hasPaste = false;
      obj->bodyIdents.assign(obj->body.size(), nullptr);
      for (std::size_t i = 0; i < obj->body.size(); ++i) {
        if (obj->body[i].is(TokenKind::T_HASH_HASH)) {
          obj->hasPaste = true;
        } else if (obj->body[i].is(TokenKind::T_IDENTIFIER)) {
          obj->bodyIdents[i] = getIdent(getText(obj->body[i]));
        }
      }
    } else if (auto* fn = std::get_if<FunctionMacro>(&macro)) {
      fn->hasSpecial = false;
      fn->bodyIdents.assign(fn->body.size(), nullptr);
      fn->bodyParamIndex.assign(fn->body.size(), -1);
      for (std::size_t i = 0; i < fn->body.size(); ++i) {
        const auto& tok = fn->body[i];
        if (tok.is(TokenKind::T_HASH) || tok.is(TokenKind::T_HASH_HASH)) {
          fn->hasSpecial = true;
        } else if (tok.is(TokenKind::T_IDENTIFIER)) {
          auto text = getText(tok);
          fn->bodyIdents[i] = getIdent(text);
          if (fn->variadic && text == "__VA_OPT__") {
            fn->hasSpecial = true;
          } else if (fn->variadic && text == "__VA_ARGS__") {
            fn->bodyParamIndex[i] =
                static_cast<std::int32_t>(fn->formals.size());
          } else {
            for (std::size_t j = 0; j < fn->formals.size(); ++j) {
              if (fn->formals[j] == text) {
                fn->bodyParamIndex[i] = static_cast<std::int32_t>(j);
                break;
              }
            }
          }
        }
      }
    }
  }

  void setMacro(std::string_view name, Macro macro) {
    prepareMacro(macro);
    auto* entry = getIdent(name);
    if (entry->macro) {
      *entry->macro = std::move(macro);
    } else {
      entry->macro = std::make_unique<Macro>(std::move(macro));
    }
  }

  void eraseMacro(std::string_view name) {
    if (auto* entry = findIdent(name)) {
      entry->macro.reset();
    }
  }

  [[nodiscard]] auto lookupMacroArgument(const Tok*& ts, const Tok* lineEnd,
                                         const Macro* macro,
                                         const std::vector<TokRange>& actuals)
      -> std::optional<TokRange>;

  [[nodiscard]] auto prepareConstantExpression(const Tok* ts,
                                               const Tok* lineEnd) -> TokVector;

  [[nodiscard]] auto evaluateConstantExpression(const Tok*& ts, const Tok* end)
      -> bool;
  [[nodiscard]] auto conditionalExpression(const Tok*& ts, const Tok* end,
                                           bool evaluated)
      -> PreprocessingInteger;
  [[nodiscard]] auto binaryExpression(const Tok*& ts, const Tok* end,
                                      int minPrec, bool evaluated)
      -> PreprocessingInteger;
  [[nodiscard]] auto unaryExpression(const Tok*& ts, const Tok* end,
                                     bool evaluated) -> PreprocessingInteger;
  [[nodiscard]] static auto isNonIntegralLiteral(TokenKind kind) -> bool;

  void reportNonIntegralLiteral(const Tok& tk) const;

  [[nodiscard]] auto primaryExpression(const Tok*& ts, const Tok* end,
                                       bool evaluated) -> PreprocessingInteger;

  struct ParsedArgs {
    std::vector<TokRange> args;
    const Tok* rest = nullptr;
    bool hasDirectives = false;
    bool closed = false;
  };

  [[nodiscard]] auto parseArguments(const Tok* pos, const Tok* end,
                                    std::size_t formalCount, bool ignoreComma)
      -> ParsedArgs;

  [[nodiscard]] auto readMacroArguments(std::size_t formalCount, bool variadic)
      -> ParsedArgs;

  [[nodiscard]] auto parseMacroDefinition(const Tok* ts, const Tok* lineEnd)
      -> Macro;

  void defineMacro(const Tok* ts, const Tok* lineEnd);

  [[nodiscard]] auto fileExists(const fs::path& file) const -> bool {
    std::error_code error;
    const auto status = std::filesystem::status(file, error);
    return !error && std::filesystem::exists(status) &&
           !std::filesystem::is_directory(status);
  }

  [[nodiscard]] auto resolve(const Include& include, bool isIncludeNext) const
      -> std::optional<ResolveResult>;

  [[nodiscard]] auto buildCandidates(const Include& include,
                                     bool isIncludeNext) const
      -> std::vector<IncludeCandidate>;

  [[nodiscard]] auto resolveUncached(const Include& include, bool isIncludeNext,
                                     const std::string& headerName,
                                     bool isQuoted) const
      -> std::optional<ResolveResult>;

  template <typename TryCandidate>
  [[nodiscard]] auto resolveNormal(const TryCandidate& tryCandidate,
                                   const std::string& curDir,
                                   bool isQuoted) const
      -> std::optional<ResolveResult>;

  template <typename TryCandidate>
  [[nodiscard]] auto resolveNext(const TryCandidate& tryCandidate,
                                 const std::string& curDir, bool isQuoted) const
      -> std::optional<ResolveResult>;

  struct SearchDirectory {
    std::string path;
    bool isSystem = false;
    bool isFramework = false;
  };

  [[nodiscard]] auto currentFileIsSystem() const -> bool;

  [[nodiscard]] static auto enclosingFramework(std::string_view directory)
      -> std::string_view;

  static void appendSubframeworkDirs(std::vector<SearchDirectory>& dirs,
                                     std::string_view curDir, bool isSystem);

  [[nodiscard]] auto buildSearchDirs(const std::string& curDir,
                                     bool isQuoted) const
      -> std::vector<SearchDirectory>;

  [[nodiscard]] static auto candidateFileNames(const SearchDirectory& directory,
                                               std::string_view headerName)
      -> std::vector<fs::path>;

  [[nodiscard]] auto isDefined(std::string_view id) const -> bool {
    auto* entry = findIdent(id);
    return entry && entry->macro != nullptr;
  }

  [[nodiscard]] auto isDefined(const Tok& tok) const -> bool {
    return tok.is(TokenKind::T_IDENTIFIER) && isDefined(getText(tok));
  }

  void taint(IdentEntry* entry) {
    if (entry && !entry->tainted) {
      entry->tainted = true;
      ++taintedCount_;
    }
  }
  void untaint(IdentEntry* entry) {
    if (entry && entry->tainted) {
      entry->tainted = false;
      --taintedCount_;
    }
  }
  void clearAllCursorsAndTaints() {
    for (auto& c : cursors_) {
      if (c.untaintOnPop) untaint(c.untaintOnPop);
      if (c.kind == Cursor::ExpansionCursor && !c.ownedTokens.empty()) {
        releaseExpansionBuffer(std::move(c.ownedTokens));
      }
    }
    cursors_.clear();
  }

  [[nodiscard]] auto isStringLiteral(TokenKind kind) const -> bool {
    switch (kind) {
      case TokenKind::T_STRING_LITERAL:
      case TokenKind::T_WIDE_STRING_LITERAL:
      case TokenKind::T_UTF8_STRING_LITERAL:
      case TokenKind::T_UTF16_STRING_LITERAL:
      case TokenKind::T_UTF32_STRING_LITERAL:
      case TokenKind::T_USER_DEFINED_STRING_LITERAL:
        return true;
      default:
        return false;
    }
  }

  [[nodiscard]] static auto encodingPrefixOf(std::string_view text)
      -> std::string_view {
    auto quote = text.find('"');
    if (quote == std::string_view::npos) return {};
    auto prefix = text.substr(0, quote);
    if (prefix.ends_with('R')) prefix.remove_suffix(1);
    return prefix;
  }

  [[nodiscard]] auto internStringLiteral(std::string_view encodingPrefix,
                                         const std::string& text) const
      -> const Literal* {
    if (encodingPrefix.starts_with("L"))
      return control_->wideStringLiteral(text);
    if (encodingPrefix.starts_with("u8"))
      return control_->utf8StringLiteral(text);
    if (encodingPrefix.starts_with("u"))
      return control_->utf16StringLiteral(text);
    if (encodingPrefix.starts_with("U"))
      return control_->utf32StringLiteral(text);
    return control_->stringLiteral(text);
  }

  [[nodiscard]] auto updateStringLiteralValue(std::vector<Token>& tokens,
                                              const Tok& tk) -> bool {
    if (tokens.empty()) return false;
    auto& lastToken = tokens.back();
    if (!isStringLiteral(lastToken.kind())) return false;
    if (!isStringLiteral(tk.kind)) return false;

    const bool concatenatesUserDefined =
        tk.is(TokenKind::T_USER_DEFINED_STRING_LITERAL) ||
        lastToken.kind() == TokenKind::T_USER_DEFINED_STRING_LITERAL;

    const std::string_view lastText =
        pendingConcatenation_
            ? std::string_view(pendingConcatenation_->spelling)
            : std::string_view(lastToken.value().literalValue->value());
    auto tkText = getText(tk);

    const auto lastQuote = lastText.find_last_of('"');
    const auto tkFirstQuote = tkText.find_first_of('"');
    const auto tkLastQuote = tkText.find_last_of('"');

    if (lastQuote == std::string::npos ||
        tkFirstQuote == std::string_view::npos || tkLastQuote <= tkFirstQuote) {
      return false;
    }

    const auto lastPrefix =
        pendingConcatenation_
            ? std::string_view(pendingConcatenation_->encodingPrefix)
            : encodingPrefixOf(lastText);
    const auto tkPrefix = encodingPrefixOf(tkText);

    if (!lastPrefix.empty() && !tkPrefix.empty() && lastPrefix != tkPrefix) {
      return false;
    }

    const auto lastSuffix = std::string(lastText.substr(lastQuote + 1));
    const auto tkSuffix = tkText.substr(tkLastQuote + 1);

    if (!lastSuffix.empty() && !tkSuffix.empty() && lastSuffix != tkSuffix) {
      error(&tk, "concatenating string literals with different ud-suffixes");
    }

    const auto encodingPrefix =
        std::string(lastPrefix.empty() ? tkPrefix : lastPrefix);

    if (!pendingConcatenation_)
      pendingConcatenation_ =
          PendingConcatenation{.spelling = std::string(lastText)};

    auto& pending = *pendingConcatenation_;
    if (pending.encodingPrefix.empty()) pending.encodingPrefix = encodingPrefix;

    pending.spelling.erase(lastQuote + 1);
    pending.spelling += ' ';
    pending.spelling += tkText.substr(0, tkLastQuote + 1);
    pending.spelling += lastSuffix.empty() ? std::string(tkSuffix) : lastSuffix;

    if (concatenatesUserDefined)
      lastToken.setKind(TokenKind::T_USER_DEFINED_STRING_LITERAL);
    else if (lastToken.kind() == TokenKind::T_STRING_LITERAL)
      lastToken.setKind(tk.kind);

    return true;
  }

  void flushStringConcatenation(std::vector<Token>& tokens) {
    if (!pendingConcatenation_) return;
    auto pending = std::move(*pendingConcatenation_);
    pendingConcatenation_.reset();
    if (tokens.empty()) return;

    auto& lastToken = tokens.back();
    TokenValue value = lastToken.value();

    switch (lastToken.kind()) {
      case TokenKind::T_USER_DEFINED_STRING_LITERAL:
        value.literalValue =
            internStringLiteral(pending.encodingPrefix, pending.spelling);
        break;
      case TokenKind::T_STRING_LITERAL:
        value.literalValue = control_->stringLiteral(pending.spelling);
        break;
      case TokenKind::T_WIDE_STRING_LITERAL:
        value.literalValue = control_->wideStringLiteral(pending.spelling);
        break;
      case TokenKind::T_UTF8_STRING_LITERAL:
        value.literalValue = control_->utf8StringLiteral(pending.spelling);
        break;
      case TokenKind::T_UTF16_STRING_LITERAL:
        value.literalValue = control_->utf16StringLiteral(pending.spelling);
        break;
      case TokenKind::T_UTF32_STRING_LITERAL:
        value.literalValue = control_->utf32StringLiteral(pending.spelling);
        break;
      default:
        break;
    }

    lastToken.setValue(value);
  }

  void adddBuiltinMacro(
      std::string_view name,
      std::function<auto(MacroExpansionContext)->TokVector> expand) {
    auto macro = BuiltinObjectMacro(std::string(name), std::move(expand));
    builtinMacros_.insert_or_assign(std::string(name), macro);
    setMacro(name, std::move(macro));
  }

  void adddBuiltinFunctionMacro(
      std::string_view name,
      std::function<auto(MacroExpansionContext)->TokVector> expand) {
    auto macro = BuiltinFunctionMacro(std::string(name), std::move(expand));
    builtinMacros_.insert_or_assign(std::string(name), macro);
    setMacro(name, std::move(macro));
  }

  [[nodiscard]] auto hasCppAttributeExpression(
      const MacroExpansionContext& context) -> long;

  [[nodiscard]] auto shouldInsertCodeCompletionBefore(
      const Tok& tk, std::string_view text) const -> bool;

  void finalizeToken(std::vector<Token>& tokens, const Tok& tk,
                     IdentEntry* entry = nullptr);

  void print(const Tok* begin, const Tok* end,
             std::format_context::iterator& out) const;
  [[nodiscard]] auto lineText(const Tok* begin, const Tok* end) const
      -> std::string;
};

Preprocessor::Private::Private() {
  time_t t;
  time(&t);

  char buffer[32];
  strftime(buffer, sizeof(buffer), "\"%b %e %Y\"", localtime(&t));
  date_ = buffer;

  strftime(buffer, sizeof(buffer), "\"%T\"", localtime(&t));
  time_ = buffer;
}

void Preprocessor::Private::initialize() {
  adddBuiltinMacro(
      "__FILE__", [this](const MacroExpansionContext& context) -> TokVector {
        TokVector result;
        auto tk =
            genTok(TokenKind::T_STRING_LITERAL,
                   quoteStringLiteral(preprocessor_
                                          ->presumedTokenStartPosition(
                                              tokenForDiagnostic(*context.tok))
                                          .fileName));
        tk.space = context.tok->space;
        tk.bol = context.tok->bol;
        tk.offset = context.tok->offset;
        tk.sourceFile = context.tok->sourceFile;
        result.push_back(tk);
        return result;
      });

  adddBuiltinMacro(
      "__LINE__", [this](const MacroExpansionContext& context) -> TokVector {
        TokVector result;
        const auto start = preprocessor_->presumedTokenStartPosition(
            tokenForDiagnostic(*context.tok));
        auto tk =
            genTok(TokenKind::T_INTEGER_LITERAL, std::to_string(start.line));
        tk.sourceFile = context.tok->sourceFile;
        tk.space = context.tok->space;
        tk.bol = context.tok->bol;
        tk.offset = context.tok->offset;
        result.push_back(tk);
        return result;
      });

  adddBuiltinMacro(
      "__COUNTER__", [this](const MacroExpansionContext& context) -> TokVector {
        TokVector result;
        auto tk =
            genTok(TokenKind::T_INTEGER_LITERAL, std::to_string(counter_++));
        tk.sourceFile = context.tok->sourceFile;
        tk.space = context.tok->space;
        tk.bol = context.tok->bol;
        tk.offset = context.tok->offset;
        result.push_back(tk);
        return result;
      });

  adddBuiltinMacro("__DATE__",
                   [this](const MacroExpansionContext& context) -> TokVector {
                     TokVector result;
                     auto tk = genTok(TokenKind::T_STRING_LITERAL, date_);
                     tk.sourceFile = context.tok->sourceFile;
                     tk.space = context.tok->space;
                     tk.bol = context.tok->bol;
                     tk.offset = context.tok->offset;
                     result.push_back(tk);
                     return result;
                   });

  adddBuiltinMacro("__TIME__",
                   [this](const MacroExpansionContext& context) -> TokVector {
                     TokVector result;
                     auto tk = genTok(TokenKind::T_STRING_LITERAL, time_);
                     tk.sourceFile = context.tok->sourceFile;
                     tk.space = context.tok->space;
                     tk.bol = context.tok->bol;
                     tk.offset = context.tok->offset;
                     result.push_back(tk);
                     return result;
                   });

  auto replaceWithIntegerLiteral = [this](const Tok& token,
                                          std::string_view spelling) -> Tok {
    auto tk = genTok(TokenKind::T_INTEGER_LITERAL, spelling);
    tk.sourceFile = token.sourceFile;
    tk.space = token.space;
    tk.bol = token.bol;
    return tk;
  };

  auto replaceWithBoolLiteral = [replaceWithIntegerLiteral](const Tok& token,
                                                            bool value) -> Tok {
    return replaceWithIntegerLiteral(token, value ? "1" : "0");
  };

  auto replaceWithLocal = [this](const Tok& token,
                                 std::string_view local) -> Tok {
    auto tk = genTok(TokenKind::T_PP_INTERNAL_VARIABLE, local);
    tk.sourceFile = token.sourceFile;
    tk.space = token.space;
    tk.bol = token.bol;
    return tk;
  };

  adddBuiltinFunctionMacro(
      "__has_feature",
      [this, replaceWithBoolLiteral](
          const MacroExpansionContext& context) -> TokVector {
        TokVector result;
        auto pos = context.pos;
        auto end = context.end;
        auto macroId = *context.tok;
        if (pos < end && pos->is(TokenKind::T_LPAREN)) ++pos;
        std::string_view id;
        if (pos < end && pos->is(TokenKind::T_IDENTIFIER)) {
          id = getText(*pos);
          ++pos;
        }
        if (pos < end && pos->is(TokenKind::T_RPAREN)) ++pos;
        result.push_back(replaceWithBoolLiteral(macroId, hasFeature(id)));
        return result;
      });

  adddBuiltinFunctionMacro(
      "__has_builtin",
      [this, replaceWithBoolLiteral](
          const MacroExpansionContext& context) -> TokVector {
        TokVector result;
        auto pos = context.pos;
        auto end = context.end;
        auto macroId = *context.tok;
        if (pos < end && pos->is(TokenKind::T_LPAREN)) ++pos;
        std::string_view id;
        if (pos < end && !pos->is(TokenKind::T_RPAREN) &&
            !pos->is(TokenKind::T_EOF_SYMBOL)) {
          id = getText(*pos);
          ++pos;
        }
        if (pos < end && pos->is(TokenKind::T_RPAREN)) ++pos;
        result.push_back(
            replaceWithBoolLiteral(macroId, enabledBuiltins.contains(id)));
        return result;
      });

  adddBuiltinFunctionMacro(
      "__has_extension",
      [this, replaceWithBoolLiteral](
          const MacroExpansionContext& context) -> TokVector {
        TokVector result;
        auto pos = context.pos;
        auto end = context.end;
        auto macroId = *context.tok;
        if (pos < end && pos->is(TokenKind::T_LPAREN)) ++pos;
        std::string_view id;
        if (pos < end && pos->is(TokenKind::T_IDENTIFIER)) {
          id = getText(*pos);
          ++pos;
        }
        if (pos < end && pos->is(TokenKind::T_RPAREN)) ++pos;
        result.push_back(replaceWithBoolLiteral(macroId, hasExtension(id)));
        return result;
      });

  adddBuiltinFunctionMacro(
      "__has_attribute",
      [this, replaceWithBoolLiteral](
          const MacroExpansionContext& context) -> TokVector {
        TokVector result;
        auto pos = context.pos;
        auto end = context.end;
        auto macroId = *context.tok;
        if (pos < end && pos->is(TokenKind::T_LPAREN)) ++pos;
        std::string_view name;
        if (pos < end && pos->is(TokenKind::T_IDENTIFIER)) {
          name = getText(*pos);
          ++pos;
        }
        if (pos < end && pos->is(TokenKind::T_RPAREN)) ++pos;
        result.push_back(replaceWithBoolLiteral(
            macroId, supportsGnuAttribute(name, *control_->memoryLayout())));
        return result;
      });

  adddBuiltinFunctionMacro(
      "__has_cpp_attribute",
      [this, replaceWithIntegerLiteral](
          const MacroExpansionContext& context) -> TokVector {
        return {replaceWithIntegerLiteral(
            *context.tok,
            std::format("{}L", hasCppAttributeExpression(context)))};
      });

  adddBuiltinFunctionMacro(
      "__building_module",
      [this, replaceWithBoolLiteral](
          const MacroExpansionContext& context) -> TokVector {
        const auto count = context.end - context.pos;
        if (count != 3 || context.pos[1].isNot(TokenKind::T_IDENTIFIER))
          error(context.tok,
                "'__building_module' requires one module identifier");
        return {replaceWithBoolLiteral(*context.tok, false)};
      });

  auto hasInclude =
      [this, replaceWithLocal, replaceWithBoolLiteral](
          const MacroExpansionContext& context) mutable -> TokVector {
    TokVector result;
    auto pos = context.pos;
    auto end = context.end;
    auto macroTok = *context.tok;

    const auto isIncludeNext = getText(macroTok) == "__has_include_next";

    if (pos < end && pos->is(TokenKind::T_LPAREN)) ++pos;

    auto argBegin = pos;
    int depth = 0;
    while (pos < end) {
      if (pos->is(TokenKind::T_LPAREN))
        ++depth;
      else if (pos->is(TokenKind::T_RPAREN)) {
        if (depth == 0) break;
        --depth;
      }
      ++pos;
    }
    auto argEnd = pos;
    if (pos < end && pos->is(TokenKind::T_RPAREN)) ++pos;

    auto expandedArg = expandTokens(argBegin, argEnd, false);

    Include include;
    const Tok* ea = expandedArg.data();
    const Tok* eaEnd = ea + expandedArg.size();

    if (ea < eaEnd && ea->is(TokenKind::T_STRING_LITERAL)) {
      auto text = getText(*ea);
      std::string fn(text.substr(1, text.length() - 2));
      include = QuoteInclude(std::move(fn));
    } else if (ea < eaEnd && ea->is(TokenKind::T_LESS)) {
      ++ea;
      std::string fn;
      while (ea < eaEnd && ea->isNot(TokenKind::T_GREATER)) {
        fn += getText(*ea);
        ++ea;
      }
      include = SystemInclude(std::move(fn));
    }

    auto local = std::format("@{}", localCount_++);
    dependencies_.push_back({local, include, isIncludeNext});
    result.push_back(replaceWithLocal(macroTok, local));
    return result;
  };

  adddBuiltinFunctionMacro("__has_include", hasInclude);
  adddBuiltinFunctionMacro("__has_include_next", hasInclude);
}

auto Preprocessor::Private::fileIdentity(const std::string& fileName) const
    -> const std::string& {
  return fileIdentities_.of(fileName);
}

auto Preprocessor::Private::createSourceFile(std::string fileName,
                                             std::string source)
    -> SourceFile* {
  if (sourceFiles_.size() >= 4096) {
    cxx_runtime_error("too many source files");
  }

  const int sourceFileId = static_cast<int>(sourceFiles_.size() + 1);

  SourceFile* sourceFile =
      &*sourceFiles_.emplace_back(std::make_unique<SourceFile>(
          std::move(fileName), std::move(source), sourceFileId));

  sourceFileIndex_[sourceFile->fileName] = sourceFile;
  sourceFile->identity = fileIdentity(sourceFile->fileName);

  return sourceFile;
}

void Preprocessor::Private::enterIncludedFile(SourceFile* sourceFile,
                                              const Token& location,
                                              bool isSystemHeader) {
  if (sourceFile->includedFrom || sourceFile->id == mainSourceFileId_) {
    sourceFile = createSourceFile(sourceFile->fileName, sourceFile->source);
  }
  sourceFile->includedFrom = location;
  sourceFile->isSystemHeader = isSystemHeader;

  Cursor fileCursor;
  fileCursor.kind = Cursor::FileCursor;
  fileCursor.sourceFile = sourceFile;
  fileCursor.currentPath = fs::path(sourceFile->fileName).parent_path();
  fileCursor.includeDepth = includeDepth_ + 1;
  fileCursor.initFromSourceFile(language_, commentHandler_ != nullptr);
  cursors_.push_back(std::move(fileCursor));
  includedFiles_.emplace_back(sourceFile->fileName, isSystemHeader);

  if (willIncludeHeader_)
    willIncludeHeader_(sourceFile->fileName, includeDepth_ + 1);
}

auto Preprocessor::Private::readFileToken(Cursor& cursor, bool sameLine)
    -> bool {
  auto& lex = *cursor.lexer;
  for (;;) {
    if (sameLine) {
      if (!lex.nextOnSameLine()) return false;
    } else {
      lex();
    }
    if (lex.tokenKind() != TokenKind::T_COMMENT) return true;

    TokenValue value{};
    const auto spelling = std::string_view(cursor.sourceFile->source)
                              .substr(lex.tokenPos(), lex.tokenLength());
    value.literalValue = control_->commentLiteral(spelling);
    auto token = tokenForDiagnostic(makeTok(lex, cursor.sourceFile->id));
    token.setValue(value);
    commentHandler_->handleComment(preprocessor_, token);
  }
}

auto Preprocessor::Private::takeFileToken(Cursor& cursor) -> Tok {
  auto& lex = *cursor.lexer;
  auto tok = makeTok(lex, cursor.sourceFile->id);
  if (!lex.tokenIsClean()) {
    tok.dirty = true;
    tok.textIndex = addText(std::move(lex.text()));
  }
  return tok;
}

void Preprocessor::Private::readFileChunk(Cursor& cursor, Tok first) {
  cursor.ownedTokens.push_back(first);
  if (first.is(TokenKind::T_EOF_SYMBOL)) {
    cursor.lexDone = true;
  } else if (first.bol && first.is(TokenKind::T_HASH)) {
    while (readFileToken(cursor, true)) {
      cursor.ownedTokens.push_back(takeFileToken(cursor));
    }
  } else {
    constexpr std::size_t kChunkLimit = 4096;
    const auto targetSize = cursor.ownedTokens.size() + kChunkLimit - 1;
    while (readFileToken(cursor)) {
      auto next = takeFileToken(cursor);
      if (next.is(TokenKind::T_EOF_SYMBOL)) {
        cursor.ownedTokens.push_back(next);
        cursor.lexDone = true;
        break;
      }
      if (next.bol && (next.is(TokenKind::T_HASH) ||
                       cursor.ownedTokens.size() >= targetSize)) {
        cursor.pendingTok = next;
        cursor.hasPendingTok = true;
        break;
      }
      cursor.ownedTokens.push_back(next);
    }
  }
  cursor.initFromOwned();
}

void Preprocessor::Private::refillFileCursor(Cursor& cursor, bool skipMode) {
  if (cursor.lexDone || !cursor.lexer) return;
  if (cursor.ownedTokens.capacity() == 0) {
    cursor.ownedTokens = acquireExpansionBuffer();
  } else {
    cursor.ownedTokens.clear();
  }

  if (cursor.hasPendingTok) {
    cursor.hasPendingTok = false;
    const auto& pending = cursor.pendingTok;
    if (!skipMode || (pending.bol && pending.is(TokenKind::T_HASH))) {
      readFileChunk(cursor, pending);
      return;
    }
  }

  if (skipMode && !cursor.lexer->keepComments()) {
    cursor.lexer->nextDirective();
    readFileChunk(cursor, takeFileToken(cursor));
    return;
  }

  while (readFileToken(cursor)) {
    const auto& lex = *cursor.lexer;
    if (!skipMode || lex.tokenKind() == TokenKind::T_EOF_SYMBOL ||
        (lex.tokenStartOfLine() && lex.tokenKind() == TokenKind::T_HASH)) {
      readFileChunk(cursor, takeFileToken(cursor));
      return;
    }
  }
}

auto Preprocessor::Private::appendFileCursorTokens(Cursor& cursor) -> bool {
  if (cursor.kind != Cursor::FileCursor || cursor.lexDone || !cursor.lexer) {
    return false;
  }
  const auto posOffset = cursor.begin ? cursor.pos - cursor.begin : 0;
  if (posOffset > 0) {
    cursor.ownedTokens.erase(cursor.ownedTokens.begin(),
                             cursor.ownedTokens.begin() + posOffset);
  }

  Tok first;
  if (cursor.hasPendingTok) {
    first = cursor.pendingTok;
    cursor.hasPendingTok = false;
  } else {
    (void)readFileToken(cursor);
    first = takeFileToken(cursor);
  }
  readFileChunk(cursor, first);
  return true;
}

auto Preprocessor::Private::tokenize(const std::string_view& source,
                                     int sourceFile, bool bol) -> TokVector {
  cxx::Lexer lex(source, language_);
  lex.setKeepComments(commentHandler_ != nullptr);
  lex.setPreprocessing(true);

  TokVector tokens;
  tokens.reserve(source.size() / 4);

  do {
    lex();

    if (lex.tokenKind() == TokenKind::T_COMMENT) {
      if (commentHandler_) {
        TokenValue tokenValue{};

        if (sourceFile) {
          const SourceFile* file = sourceFiles_[sourceFile - 1].get();
          auto tokenText =
              file->source.substr(lex.tokenPos(), lex.tokenLength());
          tokenValue.literalValue = control_->commentLiteral(tokenText);
        }

        Token token(lex.tokenKind(), lex.tokenPos(), lex.tokenLength(),
                    tokenValue);
        token.setFileId(sourceFile);
        token.setLeadingSpace(lex.tokenLeadingSpace());
        token.setStartOfLine(lex.tokenStartOfLine());
        commentHandler_->handleComment(preprocessor_, token);
      }
      continue;
    }

    auto tk = makeTok(lex, sourceFile);
    if (sourceFile == 0 || !lex.tokenIsClean()) {
      tk.dirty = true;
      auto text =
          lex.tokenIsClean()
              ? std::string(source.substr(lex.tokenPos(), lex.tokenLength()))
              : std::move(lex.text());
      tk.textIndex = addText(std::move(text));
    }

    tokens.push_back(tk);
  } while (lex.tokenKind() != cxx::TokenKind::T_EOF_SYMBOL);

  return tokens;
}

void Preprocessor::Private::skipLine(const Tok*& pos, const Tok* end) {
  while (pos < end) {
    if (pos->kind == TokenKind::T_EOF_SYMBOL) break;
    if (pos->bol) break;
    ++pos;
  }
}

auto Preprocessor::Private::prepareConstantExpression(const Tok* ts,
                                                      const Tok* lineEnd)
    -> TokVector {
  dependencies_.clear();
  if (ts == lineEnd) return {};

  TokVector line(ts, lineEnd);
  line.emplace_back();
  auto expression = expandTokens(line.data(), line.data() + line.size(), true);
  if (language_ == LanguageKind::kCXX) {
    for (auto& token : expression) {
      if (token.isNot(TokenKind::T_IDENTIFIER)) continue;
      switch (auto kind = Lexer::classifyKeyword(getText(token), language_,
                                                 TripleArch::kUnknown);
              kind) {
        case TokenKind::T_AND:
        case TokenKind::T_AND_EQ:
        case TokenKind::T_BITAND:
        case TokenKind::T_BITOR:
        case TokenKind::T_COMPL:
        case TokenKind::T_NOT:
        case TokenKind::T_NOT_EQ:
        case TokenKind::T_OR:
        case TokenKind::T_OR_EQ:
        case TokenKind::T_XOR:
        case TokenKind::T_XOR_EQ:
          token.kind = kind;
          break;
        default:
          break;
      }
    }
  }
  return expression;
}

auto Preprocessor::Private::evaluateConstantExpression(const Tok*& ts,
                                                       const Tok* end) -> bool {
  const auto value = conditionalExpression(ts, end, true);
  if (ts != end) {
    error(ts, "unexpected token in controlling constant expression");
    return false;
  }
  return value.isTrue();
}

auto Preprocessor::Private::conditionalExpression(const Tok*& ts,
                                                  const Tok* end,
                                                  bool evaluated)
    -> PreprocessingInteger {
  const auto value = binaryExpression(ts, end, 0, evaluated);
  if (ts < end && ts->is(TokenKind::T_QUESTION)) {
    const auto* question = ts++;
    const auto iftrue =
        conditionalExpression(ts, end, evaluated && value.isTrue());
    if (ts == end || ts->isNot(TokenKind::T_COLON)) {
      error(ts == end ? question : ts,
            "expected ':' in controlling constant expression");
      return {};
    }
    ++ts;
    const auto iffalse =
        conditionalExpression(ts, end, evaluated && !value.isTrue());
    auto selected = value.isTrue() ? iftrue : iffalse;
    selected.isUnsigned = resultIsUnsigned(iftrue, iffalse);
    return selected;
  }
  return value;
}

[[nodiscard]] static auto prec(const Tok* ts, const Tok* end) -> int {
  enum Prec {
    kLogicalOr,
    kLogicalAnd,
    kInclusiveOr,
    kExclusiveOr,
    kAnd,
    kEquality,
    kRelational,
    kShift,
    kAdditive,
    kMultiplicative,
  };

  if (ts >= end) return -1;

  switch (ts->kind) {
    case TokenKind::T_STAR:
    case TokenKind::T_SLASH:
    case TokenKind::T_PERCENT:
      return Prec::kMultiplicative;
    case TokenKind::T_PLUS:
    case TokenKind::T_MINUS:
      return Prec::kAdditive;
    case TokenKind::T_LESS_LESS:
    case TokenKind::T_GREATER_GREATER:
      return Prec::kShift;
    case TokenKind::T_LESS_EQUAL:
    case TokenKind::T_GREATER_EQUAL:
    case TokenKind::T_LESS:
    case TokenKind::T_GREATER:
      return Prec::kRelational;
    case TokenKind::T_EQUAL_EQUAL:
    case TokenKind::T_EXCLAIM_EQUAL:
      return Prec::kEquality;
    case TokenKind::T_AMP:
      return Prec::kAnd;
    case TokenKind::T_CARET:
      return Prec::kExclusiveOr;
    case TokenKind::T_BAR:
      return Prec::kInclusiveOr;
    case TokenKind::T_AMP_AMP:
      return Prec::kLogicalAnd;
    case TokenKind::T_BAR_BAR:
      return Prec::kLogicalOr;
    default:
      return -1;
  }
}

auto Preprocessor::Private::binaryExpression(const Tok*& ts, const Tok* end,
                                             int minPrec, bool evaluated)
    -> PreprocessingInteger {
  auto lhs = unaryExpression(ts, end, evaluated);
  for (auto precedence = prec(ts, end); precedence >= minPrec;
       precedence = prec(ts, end)) {
    const auto* op = ts++;
    auto evaluateRhs = evaluated;
    if (op->is(TokenKind::T_AMP_AMP) && !lhs.isTrue()) evaluateRhs = false;
    if (op->is(TokenKind::T_BAR_BAR) && lhs.isTrue()) evaluateRhs = false;
    const auto rhs = binaryExpression(ts, end, precedence + 1, evaluateRhs);
    if (evaluated &&
        (op->is(TokenKind::T_SLASH) || op->is(TokenKind::T_PERCENT)) &&
        !rhs.isTrue()) {
      error(op, "division by zero in controlling constant expression");
    }
    lhs = applyBinaryOperator(op->kind, lhs, rhs);
  }
  return lhs;
}

auto Preprocessor::Private::unaryExpression(const Tok*& ts, const Tok* end,
                                            bool evaluated)
    -> PreprocessingInteger {
  if (ts == end) return primaryExpression(ts, end, evaluated);
  if (ts->is(TokenKind::T_MINUS)) {
    ++ts;
    auto operand = unaryExpression(ts, end, evaluated);
    return withSignedness(std::uintmax_t{0} - operand.bits, operand.isUnsigned);
  }
  if (ts->is(TokenKind::T_PLUS)) {
    ++ts;
    return unaryExpression(ts, end, evaluated);
  }
  if (ts->is(TokenKind::T_TILDE)) {
    ++ts;
    auto operand = unaryExpression(ts, end, evaluated);
    return withSignedness(~operand.bits, operand.isUnsigned);
  }
  if (ts->is(TokenKind::T_EXCLAIM)) {
    ++ts;
    return PreprocessingInteger::makeBoolean(
        !unaryExpression(ts, end, evaluated).isTrue());
  }
  return primaryExpression(ts, end, evaluated);
}

auto Preprocessor::Private::isNonIntegralLiteral(TokenKind kind) -> bool {
  switch (kind) {
    case TokenKind::T_FLOATING_POINT_LITERAL:
    case TokenKind::T_STRING_LITERAL:
    case TokenKind::T_USER_DEFINED_STRING_LITERAL:
    case TokenKind::T_UTF16_STRING_LITERAL:
    case TokenKind::T_UTF32_STRING_LITERAL:
    case TokenKind::T_UTF8_STRING_LITERAL:
    case TokenKind::T_WIDE_STRING_LITERAL:
      return true;
    default:
      return false;
  }
}

void Preprocessor::Private::reportNonIntegralLiteral(const Tok& tk) const {
  const auto* constantExpression = language_ == LanguageKind::kC
                                       ? "an integer constant expression"
                                       : "an integral constant expression";
  error(&tk, std::format("the expression that controls conditional inclusion "
                         "shall be {}",
                         constantExpression));
}

auto Preprocessor::Private::primaryExpression(const Tok*& ts, const Tok* end,
                                              bool evaluated)
    -> PreprocessingInteger {
  if (ts == end) {
    error(ts - 1, "expected an operand in controlling constant expression");
    return {};
  }
  const auto& tk = *ts;
  auto text = getText(tk);

  if (tk.is(TokenKind::T_INTEGER_LITERAL)) {
    ++ts;
    const auto literal = IntegerLiteral::Components::from(text);
    if (!literal.userSuffix.empty()) reportNonIntegralLiteral(tk);
    const auto value = static_cast<std::uintmax_t>(literal.value);
    const auto exceedsSigned =
        value >
        static_cast<std::uintmax_t>(std::numeric_limits<std::intmax_t>::max());
    return withSignedness(value, literal.isUnsigned || exceedsSigned);
  } else if (tk.is(TokenKind::T_CHARACTER_LITERAL)) {
    ++ts;
    const auto literal = control_->charLiteral(text);
    if (!literal->components().userSuffix.empty()) reportNonIntegralLiteral(tk);
    const auto value = literal->charValue();
    const auto codeUnit = static_cast<std::uint32_t>(value);
    switch (literal->encoding()) {
      case StringLiteralEncoding::kNone:
        return PreprocessingInteger::makeSigned(value);
      case StringLiteralEncoding::kWide:
        if (control_->memoryLayout()->isWideCharSigned())
          return PreprocessingInteger::makeSigned(value);
        return PreprocessingInteger::makeUnsigned(codeUnit);
      case StringLiteralEncoding::kUtf8: {
        const auto hasChar8Type = language_ == LanguageKind::kC
                                      ? stdcVersion_ >= 202311L
                                      : cplusplusVersion_ >= 202002L;
        if (!hasChar8Type)
          return PreprocessingInteger::makeSigned(
              static_cast<std::int8_t>(value));
        return PreprocessingInteger::makeUnsigned(codeUnit);
      }
      case StringLiteralEncoding::kUtf16:
      case StringLiteralEncoding::kUtf32:
        return PreprocessingInteger::makeUnsigned(codeUnit);
    }
  } else if (isNonIntegralLiteral(tk.kind)) {
    ++ts;
    reportNonIntegralLiteral(tk);
    return {};
  } else if (tk.is(TokenKind::T_LPAREN)) {
    ++ts;
    auto result = conditionalExpression(ts, end, evaluated);
    if (ts == end || ts->isNot(TokenKind::T_RPAREN)) {
      error(ts == end ? &tk : ts,
            "expected ')' in controlling constant expression");
    } else {
      ++ts;
    }
    return result;
  } else if (tk.is(TokenKind::T_IDENTIFIER) && text == "true") {
    ++ts;
    return PreprocessingInteger::makeBoolean(true);
  } else if (tk.is(TokenKind::T_IDENTIFIER) && text == "false") {
    ++ts;
    return PreprocessingInteger::makeBoolean(false);
  } else if (tk.is(TokenKind::T_PP_INTERNAL_VARIABLE)) {
    for (const auto& dep : dependencies_) {
      if (dep.local == text) {
        ++ts;
        return PreprocessingInteger::makeBoolean(dep.exists);
      }
    }
  }

  ++ts;
  if (tk.isNot(TokenKind::T_IDENTIFIER)) {
    error(&tk, "expected an operand in controlling constant expression");
  }
  return {};
}

auto Preprocessor::Private::hasCppAttributeExpression(
    const MacroExpansionContext& context) -> long {
  auto argumentBegin = context.pos + 1;
  auto argumentEnd = context.end;
  if (argumentEnd > argumentBegin &&
      (argumentEnd - 1)->is(TokenKind::T_RPAREN)) {
    --argumentEnd;
  }

  const auto operand = expandTokens(argumentBegin, argumentEnd, false);

  const auto isIdentifierAt = [&](std::size_t index) {
    return operand[index].is(TokenKind::T_IDENTIFIER);
  };
  const auto isSimple = operand.size() == 1 && isIdentifierAt(0);
  const auto isScoped = operand.size() == 3 && isIdentifierAt(0) &&
                        operand[1].is(TokenKind::T_COLON_COLON) &&
                        isIdentifierAt(2);

  if (!isSimple && !isScoped) {
    error(context.tok,
          "the operand of '__has_cpp_attribute' shall have the form of an "
          "attribute-token");
    return 0;
  }

  return hasCppAttributeValue(isScoped ? getText(operand[0]) : "",
                              getText(operand.back()),
                              *control_->memoryLayout());
}

auto Preprocessor::Private::parseArguments(const Tok* pos, const Tok* end,
                                           std::size_t formalCount,
                                           bool ignoreComma) -> ParsedArgs {
  ParsedArgs result;
  if (pos >= end || pos->isNot(TokenKind::T_LPAREN)) return result;
  ++pos;

  if (pos < end && pos->is(TokenKind::T_RPAREN) && formalCount == 0 &&
      !ignoreComma) {
    ++pos;
    result.rest = pos;
    result.closed = true;
    return result;
  }

  auto skipArg = [&](bool skipComma) -> const Tok* {
    int depth = 0;
    while (pos < end && pos->isNot(TokenKind::T_EOF_SYMBOL)) {
      if (pos->bol && pos->is(TokenKind::T_HASH) && !pos->isFromMacroBody) {
        result.hasDirectives = true;
        result.rest = pos;
        return pos;
      }
      if (pos->is(TokenKind::T_LPAREN)) {
        ++depth;
      } else if (pos->is(TokenKind::T_RPAREN)) {
        if (depth == 0) break;
        --depth;
      } else if (pos->is(TokenKind::T_COMMA)) {
        if (depth == 0 && !skipComma) break;
      }
      ++pos;
    }
    return pos;
  };

  auto startArg = pos;
  skipArg(ignoreComma && formalCount == 0);
  if (result.hasDirectives) return result;
  result.args.push_back({startArg, pos});

  while (pos < end && pos->is(TokenKind::T_COMMA)) {
    ++pos;
    startArg = pos;
    skipArg(ignoreComma && result.args.size() >= formalCount);
    if (result.hasDirectives) return result;
    result.args.push_back({startArg, pos});
  }

  if (pos < end && pos->is(TokenKind::T_RPAREN)) {
    ++pos;
    result.closed = true;
  }

  result.rest = pos;
  return result;
}

auto Preprocessor::Private::stringize(const Tok& pointOfSubstitution,
                                      const Tok* begin, const Tok* end) -> Tok {
  std::string s;
  for (auto it = begin; it != end; ++it) {
    if (!s.empty() && (it->space || it->bol)) s += ' ';
    s += getText(*it);
  }

  std::string o;
  o += '"';
  for (auto c : s) {
    if (c == '\\')
      o += "\\\\";
    else if (c == '"')
      o += "\\\"";
    else
      o += c;
  }
  o += '"';

  auto tk = genTok(TokenKind::T_STRING_LITERAL, o);
  const auto& location = begin != end ? *begin : pointOfSubstitution;
  tk.sourceFile = location.sourceFile;
  tk.offset = location.offset;
  return tk;
}

auto Preprocessor::Private::merge(const Tok& left, const Tok& right) -> Tok {
  auto leftText = getText(left);
  auto rightText = getText(right);
  auto mergedText = std::string(leftText) + std::string(rightText);
  Lexer lex(std::string_view(mergedText), language_);
  lex.setPreprocessing(true);
  lex.next();
  auto tok = genTok(lex.tokenKind(), lex.tokenText());
  tok.sourceFile = left.sourceFile;
  tok.offset = left.offset;
  tok.noexpand = false;
  return tok;
}

auto Preprocessor::Private::lookupMacroArgument(
    const Tok*& ts, const Tok* lineEnd, const Macro* m,
    const std::vector<TokRange>& actuals) -> std::optional<TokRange> {
  if (!isFunctionLikeMacro(*m)) return std::nullopt;
  const auto macro = std::get_if<FunctionMacro>(m);
  if (!macro) return std::nullopt;

  if (ts >= lineEnd || ts->isNot(TokenKind::T_IDENTIFIER)) return std::nullopt;

  auto text = getText(*ts);

  if (macro->variadic) {
    if (text == "__VA_ARGS__") {
      ++ts;
      if (actuals.size() > macro->formals.size()) {
        return actuals.back();
      }
      return TokRange{nullptr, nullptr};
    }

    if (text == "__VA_OPT__" && ts + 1 < lineEnd &&
        (ts + 1)->is(TokenKind::T_LPAREN)) {
      ++ts;
      ++ts;
      int depth = 1;
      while (ts < lineEnd && depth > 0) {
        if (ts->is(TokenKind::T_LPAREN))
          ++depth;
        else if (ts->is(TokenKind::T_RPAREN))
          --depth;
        if (depth > 0) ++ts;
      }
      if (ts < lineEnd && ts->is(TokenKind::T_RPAREN)) ++ts;

      return TokRange{nullptr, nullptr};
    }
  }

  for (std::size_t i = 0; i < macro->formals.size(); ++i) {
    if (macro->formals[i] == text) {
      ++ts;
      if (i < actuals.size()) return actuals[i];
      return TokRange{nullptr, nullptr};
    }
  }

  return std::nullopt;
}

auto Preprocessor::Private::substitute(
    const Tok& pointOfSubstitution, const Macro* macro,
    const std::vector<TokRange>& actuals,
    const std::vector<TokRange>& expandedActuals) -> TokVector {
  TokVector os = acquireExpansionBuffer();

  auto appendToken = [&](const Tok& tk) {
    if (tk.isFromMacroBody) {
      auto copyTk = tk;
      copyTk.sourceFile = pointOfSubstitution.sourceFile;
      copyTk.offset = pointOfSubstitution.offset;
      copyTk.length = pointOfSubstitution.length;
      os.push_back(copyTk);
    } else {
      os.push_back(tk);
    }
  };

  auto appendTokens = [&](const Tok* begin, const Tok* end,
                          const Tok* parameter = nullptr) {
    const auto start = os.size();
    for (auto it = begin; it < end; ++it) appendToken(*it);
    if (parameter && start < os.size()) {
      os[start].space = parameter->space;
      os[start].bol = parameter->bol;
    }
  };

  if (const auto* fn = std::get_if<FunctionMacro>(macro);
      fn && !fn->hasSpecial) {
    const auto count = fn->body.empty() ? 0 : fn->body.size() - 1;
    os.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      const auto pIdx = fn->bodyParamIndex[i];
      if (pIdx >= 0) {
        if (static_cast<std::size_t>(pIdx) < expandedActuals.size()) {
          auto [ab, ae] = expandedActuals[pIdx];
          if (ab && ab < ae) {
            const auto start = os.size();
            for (auto it = ab; it < ae; ++it) {
              auto copyTk = *it;
              if (copyTk.isFromMacroBody) {
                copyTk.sourceFile = pointOfSubstitution.sourceFile;
                copyTk.offset = pointOfSubstitution.offset;
                copyTk.length = pointOfSubstitution.length;
              }
              if (taintedCount_ > 0 && copyTk.is(TokenKind::T_IDENTIFIER) &&
                  !copyTk.noexpand) {
                if (auto* e = findIdent(getText(copyTk));
                    e && e->tainted && e->macro) {
                  copyTk.noexpand = true;
                }
              }
              os.push_back(copyTk);
            }
            if (start < os.size()) {
              os[start].space = fn->body[i].space;
              os[start].bol = fn->body[i].bol;
            }
          }
        }
        continue;
      }
      auto copyTk = fn->body[i];
      copyTk.sourceFile = pointOfSubstitution.sourceFile;
      copyTk.offset = pointOfSubstitution.offset;
      copyTk.length = pointOfSubstitution.length;
      if (taintedCount_ > 0 && !copyTk.noexpand && fn->bodyIdents[i] &&
          fn->bodyIdents[i]->tainted && fn->bodyIdents[i]->macro) {
        copyTk.noexpand = true;
      }
      os.push_back(copyTk);
    }
    return os;
  }

  const TokVector* macroBody = getMacroBody(*macro);
  if (!macroBody) return os;

  const Tok* ts = macroBody->data();
  const Tok* tsEnd = ts + macroBody->size();

  while (ts < tsEnd && ts->isNot(TokenKind::T_EOF_SYMBOL)) {
    if (ts->is(TokenKind::T_HASH) && ts + 1 < tsEnd &&
        (ts + 1)->is(TokenKind::T_IDENTIFIER)) {
      const auto saved = ts;
      ++ts;
      if (auto actual = lookupMacroArgument(ts, tsEnd, macro, actuals)) {
        auto [ab, ae] = *actual;
        appendToken(stringize(pointOfSubstitution, ab, ae));
        continue;
      }
      ts = saved;
    }

    if (ts->is(TokenKind::T_HASH_HASH) && ts + 1 < tsEnd &&
        (ts + 1)->is(TokenKind::T_IDENTIFIER)) {
      const auto saved = ts;
      ++ts;
      if (auto actual = lookupMacroArgument(ts, tsEnd, macro, actuals)) {
        auto [ab, ae] = *actual;
        if (ab && ab < ae && !os.empty()) {
          os.back() = merge(os.back(), *ab);
          for (auto it = ab + 1; it < ae; ++it) appendToken(*it);
        }
        continue;
      }
      ts = saved;
    }

    if (ts->is(TokenKind::T_HASH_HASH) && ts + 1 < tsEnd) {
      if (!os.empty()) {
        os.back() = merge(os.back(), *(ts + 1));
      }
      ts += 2;
      continue;
    }

    if (ts->is(TokenKind::T_COMMA) && ts + 1 < tsEnd &&
        (ts + 1)->is(TokenKind::T_HASH_HASH) && ts + 2 < tsEnd) {
      auto commaText = getText(*(ts + 2));
      if (commaText == "__VA_ARGS__") {
        auto comma = *ts;
        ts += 2;
        if (auto actual = lookupMacroArgument(ts, tsEnd, macro, actuals)) {
          auto [ab, ae] = *actual;
          if (ab && ab < ae) {
            appendToken(comma);
            appendTokens(ab, ae);
          }
          continue;
        }
      }
    }

    if (ts->is(TokenKind::T_IDENTIFIER) && ts + 1 < tsEnd &&
        (ts + 1)->is(TokenKind::T_HASH_HASH)) {
      if (auto actual = lookupMacroArgument(ts, tsEnd, macro, actuals)) {
        auto [ab, ae] = *actual;
        if (ab && ab < ae) {
          appendTokens(ab, ae);
        } else {
          auto emptyTk = genTok(TokenKind::T_IDENTIFIER, "");
          appendToken(emptyTk);
        }
        continue;
      }
    }

    if (ts->is(TokenKind::T_IDENTIFIER) && getText(*ts) == "__VA_OPT__" &&
        ts + 1 < tsEnd && (ts + 1)->is(TokenKind::T_LPAREN)) {
      const auto funcMacro = std::get_if<FunctionMacro>(macro);
      if (funcMacro && funcMacro->variadic) {
        ++ts;
        ++ts;
        auto contentBegin = ts;
        int depth = 1;
        while (ts < tsEnd && depth > 0) {
          if (ts->is(TokenKind::T_LPAREN))
            ++depth;
          else if (ts->is(TokenKind::T_RPAREN))
            --depth;
          if (depth > 0) ++ts;
        }
        auto contentEnd = ts;
        if (ts < tsEnd && ts->is(TokenKind::T_RPAREN)) ++ts;

        bool hasVarArgs = false;
        if (actuals.size() > funcMacro->formals.size()) {
          auto [ab, ae] = actuals.back();
          if (ab != ae && ab != nullptr) hasVarArgs = true;
        }

        if (hasVarArgs) {
          TokVector contentTokens(contentBegin, contentEnd);
          Tok eol;
          eol.kind = TokenKind::T_EOF_SYMBOL;
          contentTokens.push_back(eol);

          const Tok* cTs = contentTokens.data();
          const Tok* cEnd = cTs + contentTokens.size();
          while (cTs < cEnd && cTs->isNot(TokenKind::T_EOF_SYMBOL)) {
            const auto parameter = cTs;
            if (auto actual =
                    lookupMacroArgument(cTs, cEnd, macro, expandedActuals)) {
              auto [ab, ae] = *actual;
              if (ab && ab < ae) appendTokens(ab, ae, parameter);
              continue;
            }
            appendToken(*cTs);
            ++cTs;
          }
        }
        continue;
      }
    }

    const auto parameter = ts;
    if (auto actual = lookupMacroArgument(ts, tsEnd, macro, expandedActuals)) {
      auto [ab, ae] = *actual;
      if (ab && ab < ae) appendTokens(ab, ae, parameter);
      continue;
    }

    appendToken(*ts);
    ++ts;
  }

  if (taintedCount_ > 0) {
    for (auto& tok : os) {
      if (tok.is(TokenKind::T_IDENTIFIER) && !tok.noexpand) {
        auto text = getText(tok);
        if (!text.empty()) {
          if (auto* e = findIdent(text); e && e->tainted && e->macro) {
            tok.noexpand = true;
          }
        }
      }
    }
  }

  return os;
}

auto Preprocessor::Private::expandMacro(Cursor& cursor, IdentEntry* entry)
    -> bool {
  const Macro* macro = entry->macro.get();
  if (!macro) return false;

  struct ExpandMacro {
    Private& self;
    Cursor& cursor;
    const Macro* macro = nullptr;
    IdentEntry* entry = nullptr;

    auto operator()(const ObjectMacro&) -> bool {
      return self.expandObjectLikeMacro(cursor, macro, entry);
    }

    auto operator()(const FunctionMacro&) -> bool {
      if (!self.findMacroInvocation()) return false;
      return self.expandFunctionLikeMacro(self.cursors_.back(), macro, entry);
    }

    auto operator()(const BuiltinObjectMacro& m) -> bool {
      MacroExpansionContext ctx{
          .tok = &cursor.current(),
          .pos = cursor.pos + 1,
          .end = cursor.end,
      };
      auto expanded = m.expand(ctx);
      cursor.advance();

      if (!expanded.empty()) {
        Cursor ec;
        ec.kind = Cursor::ExpansionCursor;
        ec.ownedTokens = std::move(expanded);
        ec.initFromOwned();
        self.cursors_.push_back(std::move(ec));
      }
      return true;
    }

    auto operator()(const BuiltinFunctionMacro& m) -> bool {
      if (!self.findMacroInvocation()) return false;
      const auto tk = self.cursors_.back().current();
      const auto args = self.readMacroArguments(0, true);
      auto& invocation = self.cursors_.back();
      if (!args.closed) {
        self.error(&tk, std::format("unterminated invocation of macro '{}'",
                                    getMacroName(*macro)));
        invocation.pos = args.rest;
        return true;
      }

      MacroExpansionContext ctx{
          .tok = &invocation.current(),
          .pos = invocation.pos + 1,
          .end = args.rest,
      };
      auto expanded = m.expand(ctx);
      invocation.pos = args.rest;

      if (!expanded.empty()) {
        Cursor ec;
        ec.kind = Cursor::ExpansionCursor;
        ec.ownedTokens = std::move(expanded);
        ec.initFromOwned();
        self.cursors_.push_back(std::move(ec));
      }
      return true;
    }
  };

  return std::visit(ExpandMacro{*this, cursor, macro, entry}, *macro);
}

auto Preprocessor::Private::expandObjectLikeMacro(Cursor& cursor,
                                                  const Macro* m,
                                                  IdentEntry* entry) -> bool {
  const auto& tk = cursor.current();
  const auto* obj = std::get_if<ObjectMacro>(m);

  if (obj && obj->body.size() <= 1) {
    cursor.advance();
    return true;
  }

  taint(entry);

  TokVector expanded;
  if (obj && !obj->hasPaste) {
    const auto count = obj->body.size() - 1;
    expanded = acquireExpansionBuffer();
    expanded.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      auto copyTk = obj->body[i];
      copyTk.sourceFile = tk.sourceFile;
      copyTk.offset = tk.offset;
      copyTk.length = tk.length;
      if (!copyTk.noexpand && obj->bodyIdents[i] &&
          obj->bodyIdents[i]->tainted && obj->bodyIdents[i]->macro) {
        copyTk.noexpand = true;
      }
      expanded.push_back(copyTk);
    }
  } else {
    expanded = substitute(tk, m, {}, {});
  }

  if (!expanded.empty()) {
    expanded.front().space = tk.space;
    expanded.front().bol = tk.bol;
  }

  cursor.advance();

  Cursor ec;
  ec.kind = Cursor::ExpansionCursor;
  ec.untaintOnPop = entry;
  ec.ownedTokens = std::move(expanded);
  ec.initFromOwned();
  cursors_.push_back(std::move(ec));

  return true;
}

auto Preprocessor::Private::handleConditionalDirective(
    ConditionalGroups& groups, PreprocessorDirectiveKind kind,
    const Tok* keyword, const Tok* lineEnd) -> bool {
  using enum PreprocessorDirectiveKind;
  const auto* operand = keyword + 1;
  const auto name = getText(*keyword);
  const auto checkTrailing = [&](const Tok* pos) {
    if (pos < lineEnd) {
      warning(pos, std::format("extra tokens at end of #{} directive", name));
    }
  };

  switch (kind) {
    case T_IF:
    case T_IFDEF:
    case T_IFNDEF: {
      const auto outerActive = !isSkipping(groups);
      groups.push_back({
          *keyword,
          outerActive ? ConditionalBranch::kSeeking
                      : ConditionalBranch::kSkipped,
      });
      if (!outerActive) return false;
      break;
    }

    case T_ELIF:
    case T_ELIFDEF:
    case T_ELIFNDEF:
    case T_ELSE: {
      if (groups.empty()) {
        error(keyword, std::format("#{} without #if", name));
        return false;
      }

      auto& group = groups.back();
      if (group.sawElse) {
        error(keyword, std::format("#{} after #else", name));
        group.branch = ConditionalBranch::kSkipped;
        return false;
      }

      const auto seeking = group.branch == ConditionalBranch::kSeeking;
      if (kind == T_ELSE) {
        if (!isSkipping(std::span(groups).first(groups.size() - 1))) {
          checkTrailing(operand);
        }
        group.sawElse = true;
        group.branch =
            seeking ? ConditionalBranch::kActive : ConditionalBranch::kSkipped;
        return false;
      }
      if (!seeking) {
        group.branch = ConditionalBranch::kSkipped;
        return false;
      }
      break;
    }

    case T_ENDIF:
      if (groups.empty()) {
        error(keyword, "#endif without #if");
      } else {
        groups.pop_back();
        if (!isSkipping(groups)) checkTrailing(operand);
      }
      return false;

    default:
      return false;
  }

  if (kind == T_IF || kind == T_ELIF) return true;
  if (operand == lineEnd) {
    error(keyword, std::format("missing macro name after '#{}'", name));
  } else if (operand->isNot(TokenKind::T_IDENTIFIER)) {
    error(operand, "macro name must be an identifier");
  } else {
    checkTrailing(operand + 1);
    const auto negate = kind == T_IFNDEF || kind == T_ELIFNDEF;
    if (isDefined(*operand) != negate) {
      groups.back().branch = ConditionalBranch::kActive;
    }
  }
  return false;
}

void Preprocessor::Private::reportOpenConditionals(
    const ConditionalGroups& groups) const {
  for (auto group = groups.rbegin(); group != groups.rend(); ++group) {
    error(&group->opening, "unterminated conditional directive");
  }
}

void Preprocessor::Private::selectConditionalBranch(ConditionalGroup& group,
                                                    const TokVector& expression,
                                                    const Tok& keyword) {
  if (expression.empty()) {
    error(&keyword, "expected a controlling constant expression");
    return;
  }

  const Tok* pos = expression.data();
  const Tok* end = pos + expression.size();
  if (evaluateConstantExpression(pos, end)) {
    group.branch = ConditionalBranch::kActive;
  }
}

auto Preprocessor::Private::filterDirectivesInArgs(Cursor& cursor)
    -> FilteredArgs {
  FilteredArgs result;
  auto& groups = cursor.conditionals;

  result.tokens.push_back(cursor.pos[1]);
  auto pos = cursor.pos + 2;
  int parenDepth = 0;

  for (;;) {
    if (pos == cursor.end) {
      const auto consumed = pos - cursor.pos;
      if (!appendFileCursorTokens(cursor)) break;
      pos = cursor.pos + consumed;
    }
    if (pos->is(TokenKind::T_EOF_SYMBOL)) break;

    if (pos->bol && pos->is(TokenKind::T_HASH) && !pos->isFromMacroBody) {
      ++pos;
      if (pos == cursor.end || pos->bol) continue;

      const auto* keyword = pos;
      skipLine(pos, cursor.end);
      if (keyword->isNot(TokenKind::T_IDENTIFIER)) continue;

      const auto text = getText(*keyword);
      const auto kind = classifyDirective(text.data(), int(text.length()));
      if (handleConditionalDirective(groups, kind, keyword, pos)) {
        const auto expression = prepareConstantExpression(keyword + 1, pos);
        selectConditionalBranch(groups.back(), expression, *keyword);
      }
      continue;
    }

    if (isSkipping(groups)) {
      ++pos;
      continue;
    }

    result.tokens.push_back(*pos);
    if (pos->is(TokenKind::T_RPAREN) && parenDepth == 0) {
      ++pos;
      break;
    }

    if (pos->is(TokenKind::T_LPAREN))
      ++parenDepth;
    else if (pos->is(TokenKind::T_RPAREN))
      --parenDepth;
    ++pos;
  }

  result.rest = pos;
  return result;
}

auto Preprocessor::Private::expandFunctionLikeMacro(Cursor& cursor,
                                                    const Macro* m,
                                                    IdentEntry* entry) -> bool {
  const auto* macro = std::get_if<FunctionMacro>(m);

  const auto tk = cursor.current();
  auto argsResult = readMacroArguments(macro->formals.size(), macro->variadic);

  const auto cursorIndex = cursors_.size() - 1;
  auto& current = cursors_.back();
  FilteredArgs filteredArgs;
  const Tok* originalRest = nullptr;

  if (argsResult.hasDirectives) {
    filteredArgs = filterDirectivesInArgs(current);
    originalRest = filteredArgs.rest;
    argsResult =
        parseArguments(filteredArgs.tokens.data(),
                       filteredArgs.tokens.data() + filteredArgs.tokens.size(),
                       macro->formals.size(), macro->variadic);
  }

  if (!argsResult.closed) {
    error(&tk,
          std::format("unterminated invocation of macro '{}'", macro->name));
    current.pos = originalRest ? originalRest : argsResult.rest;
    return true;
  }

  auto actuals = std::move(argsResult.args);
  auto rest = originalRest ? originalRest : argsResult.rest;

  const auto argumentCount = invocationArgumentCount(*macro, actuals.size());
  if (!hasValidArgumentCount(*macro, argumentCount)) {
    error(&tk, argumentCountMismatch(*macro, argumentCount));
  }

  std::vector<TokRange> expandedArgs;
  expandedArgs.reserve(actuals.size());

  std::vector<TokVector> expandedArgStorage;
  expandedArgStorage.reserve(actuals.size());
  for (const auto& [ab, ae] : actuals) {
    bool needsExpand = false;
    for (const Tok* p = ab; p < ae; ++p) {
      if (p->is(TokenKind::T_IDENTIFIER) && !p->noexpand) {
        if (auto* e = findIdent(getText(*p));
            e && (e->isPragmaOp || (e->macro && !e->tainted))) {
          needsExpand = true;
          break;
        }
      }
    }
    if (!needsExpand) {
      expandedArgs.push_back({ab, ae});
    } else {
      expandedArgStorage.push_back(expandTokens(ab, ae, false));
      auto& v = expandedArgStorage.back();
      expandedArgs.push_back({v.data(), v.data() + v.size()});
    }
  }

  taint(entry);

  auto expanded = substitute(tk, m, actuals, expandedArgs);

  for (auto& buf : expandedArgStorage) {
    if (buf.capacity() > 0) releaseExpansionBuffer(std::move(buf));
  }

  if (!expanded.empty()) {
    expanded.front().space = tk.space;
    expanded.front().bol = tk.bol;
  }

  cursors_[cursorIndex].pos = rest;

  if (expanded.empty()) {
    untaint(entry);
    releaseExpansionBuffer(std::move(expanded));
    return true;
  }

  Cursor ec;
  ec.kind = Cursor::ExpansionCursor;
  ec.untaintOnPop = entry;
  ec.ownedTokens = std::move(expanded);
  ec.initFromOwned();
  cursors_.push_back(std::move(ec));

  return true;
}

auto Preprocessor::Private::findMacroInvocation() -> bool {
  auto& cursor = cursors_.back();
  while (cursor.pos + 1 == cursor.end && appendFileCursorTokens(cursor)) {
  }
  const auto* next = cursor.pos + 1;
  if (next < cursor.end) return next->is(TokenKind::T_LPAREN);
  return spliceAcrossCursorBoundary(true);
}

auto Preprocessor::Private::readMacroArguments(std::size_t formalCount,
                                               bool variadic) -> ParsedArgs {
  for (;;) {
    auto& cursor = cursors_.back();
    auto args =
        parseArguments(cursor.pos + 1, cursor.end, formalCount, variadic);
    if (args.hasDirectives || args.closed) return args;
    if (appendFileCursorTokens(cursor)) continue;
    if (spliceAcrossCursorBoundary(false)) continue;
    return args;
  }
}

auto Preprocessor::Private::spliceAcrossCursorBoundary(bool requireLeftParen)
    -> bool {
  auto curIdx = cursors_.size() - 1;
  if (curIdx == 0) return false;  // no parent cursor
  if (cursors_[curIdx].kind != Cursor::ExpansionCursor) return false;

  std::size_t parentIdx = curIdx - 1;
  const Tok* parentPeek = nullptr;

  while (true) {
    auto& ancestor = cursors_[parentIdx];
    if (ancestor.kind == Cursor::FileCursor && ancestor.atEnd() &&
        !ancestor.lexDone) {
      refillFileCursor(ancestor, false);
    }
    parentPeek = ancestor.pos;
    if (parentPeek < ancestor.end) break;
    if (parentIdx == 0 || ancestor.kind != Cursor::ExpansionCursor)
      return false;
    --parentIdx;
  }

  if (requireLeftParen && parentPeek->isNot(TokenKind::T_LPAREN)) return false;

  if (!requireLeftParen) {
    auto& parent = cursors_[parentIdx];
    if (parent.kind == Cursor::FileCursor && parentPeek->bol &&
        parentPeek->is(TokenKind::T_HASH)) {
      return false;
    }
  }

  TokVector combined;
  {
    auto& cur = cursors_[curIdx];
    combined.insert(combined.end(), cur.pos, cur.end);
  }

  for (std::size_t i = curIdx - 1; i > parentIdx; --i) {
    auto& mid = cursors_[i];
    combined.insert(combined.end(), mid.pos, mid.end);
  }

  combined.insert(combined.end(), cursors_[parentIdx].pos,
                  cursors_[parentIdx].end);

  while (cursors_.size() > parentIdx + 1) {
    auto untaintId = cursors_.back().untaintOnPop;
    auto owned = std::move(cursors_.back().ownedTokens);
    cursors_.pop_back();
    if (owned.capacity() > 0) releaseExpansionBuffer(std::move(owned));
    if (untaintId) untaint(untaintId);
  }

  auto& target = cursors_.back();
  target.ownedTokens = std::move(combined);
  target.initFromOwned();

  return true;
}

auto Preprocessor::Private::expandTokens(const Tok* begin, const Tok* end,
                                         bool inConditionalExpression)
    -> TokVector {
  TokVector result = acquireExpansionBuffer();

  auto baseDepth = cursors_.size();

  Cursor tempCursor;
  tempCursor.kind = Cursor::TokenRangeCursor;
  tempCursor.begin = begin;
  tempCursor.end = end;
  tempCursor.pos = begin;

  cursors_.push_back(std::move(tempCursor));

  while (cursors_.size() > baseDepth) {
    auto& cur = cursors_.back();
    if (cur.atEnd() || cur.current().is(TokenKind::T_EOF_SYMBOL)) {
      auto id = cur.untaintOnPop;
      auto owned = std::move(cur.ownedTokens);
      cursors_.pop_back();
      if (owned.capacity() > 0) releaseExpansionBuffer(std::move(owned));
      if (id) untaint(id);
      continue;
    }

    expandOne(cursors_.back(), inConditionalExpression,
              [&](const Tok& tok, IdentEntry*) { result.push_back(tok); });
  }

  return result;
}

template <typename EmitToken>
void Preprocessor::Private::expandOne(Cursor& cursor,
                                      bool inConditionalExpression,
                                      const EmitToken& emitToken) {
  if (cursor.atEnd()) return;

  const auto& tok = cursor.current();
  if (tok.is(TokenKind::T_IDENTIFIER)) {
    auto* entry = getIdent(getText(tok));
    if (inConditionalExpression && entry->isDefined) {
      if (replaceIsDefinedMacro(cursor, inConditionalExpression, emitToken))
        return;
    }
    if (!tok.noexpand) {
      if (entry->isPragmaOp && expandPragmaOperator(cursor, emitToken)) return;
      if (entry->macro && !entry->tainted && expandMacro(cursor, entry)) return;
    }
    emitToken(cursor.current(), entry);
    cursor.advance();
    return;
  }

  emitToken(tok, nullptr);
  cursor.advance();
}

template <typename EmitToken>
auto Preprocessor::Private::replaceIsDefinedMacro(Cursor& cursor,
                                                  bool inConditionalExpression,
                                                  const EmitToken& emitToken)
    -> bool {
  if (cursor.atEnd()) return false;
  auto text = getText(cursor.current());
  if (text != "defined") return false;

  auto start = cursor.current();
  cursor.advance();

  bool value = false;

  if (!cursor.atEnd() && cursor.current().is(TokenKind::T_LPAREN)) {
    cursor.advance();
    if (!cursor.atEnd()) {
      value = isDefined(cursor.current());
      cursor.advance();
    }
    if (!cursor.atEnd() && cursor.current().is(TokenKind::T_RPAREN))
      cursor.advance();
  } else if (!cursor.atEnd()) {
    value = isDefined(cursor.current());
    cursor.advance();
  }

  auto tk = genTok(TokenKind::T_INTEGER_LITERAL, value ? "1" : "0");
  tk.sourceFile = start.sourceFile;
  tk.space = start.space;
  tk.bol = start.bol;
  emitToken(tk, nullptr);

  return true;
}

template <typename EmitToken>
auto Preprocessor::Private::expand(const EmitToken& emitToken)
    -> PreprocessingState {
  if (cursors_.empty()) return ProcessingComplete{};

  auto cursor = std::move(cursors_.back());
  cursors_.pop_back();

  if (cursor.kind != Cursor::FileCursor) {
    cursors_.push_back(std::move(cursor));
    while (!cursors_.empty()) {
      auto& cur = cursors_.back();
      if (cur.atEnd() || cur.current().is(TokenKind::T_EOF_SYMBOL)) {
        auto id = cur.untaintOnPop;
        auto owned = std::move(cur.ownedTokens);
        cursors_.pop_back();
        if (owned.capacity() > 0) releaseExpansionBuffer(std::move(owned));
        if (id) untaint(id);
        continue;
      }
      expandOne(cur, false, emitToken);
    }
    return ProcessingComplete{};
  }

  auto source = cursor.sourceFile;
  currentPath_ = cursor.currentPath;
  includeDepth_ = cursor.includeDepth;

  for (;;) {
    if (cursor.atEnd()) {
      if (cursor.lexDone) break;
      refillFileCursor(cursor, isSkipping(cursor.conditionals));
      if (cursor.atEnd()) break;
    }
    if (cursor.current().is(TokenKind::T_EOF_SYMBOL)) break;

    const auto skipping = isSkipping(cursor.conditionals);

    if (cursor.current().bol && cursor.current().is(TokenKind::T_HASH)) {
      if (source->guardState == SourceFile::HeaderGuardState::kClosed) {
        source->guardState = SourceFile::HeaderGuardState::kDisqualified;
      }
      auto directiveStart = cursor.pos;
      const auto inPreamble = source->id == mainSourceFileId_ && !preambleSize_;
      bool isPreambleInclude = false;
      if (inPreamble) {
        auto directive = directiveStart + 1;
        if (directive < cursor.end &&
            directive->kind == TokenKind::T_IDENTIFIER) {
          isPreambleInclude = getText(*directive) == "include";
        }
        if (isPreambleInclude)
          preambleHasInclude_ = true;
        else
          preambleEligible_ = false;
        if (preambleOnly_ && !preambleEligible_) {
          cursors_.clear();
          return ProcessingComplete{};
        }
      }
      cursor.advance();

      auto lineStart = cursor.pos;
      skipLine(cursor.pos, cursor.end);
      auto lineEnd = cursor.pos;

      if (isPreambleInclude && lineEnd != directiveStart) {
        const auto& lastToken = lineEnd[-1];
        preambleDirectiveEnd_ = lastToken.offset + lastToken.length;
      }

      if (!skipping && source->id == mainSourceFileId_) {
        auto includeCursor = locateCursorInInclude(source, directiveStart);

        if (includeCursor.inDirective) codeCompletionLocation_ = std::nullopt;

        if (includeCursor.request) {
          cursors_.clear();
          return PendingIncludeCompletion{
              .preprocessor = *preprocessor_,
              .request = std::move(*includeCursor.request),
          };
        }
      }

      std::optional<Tok> pragmaToken;

      auto parsedDirective =
          parseDirective(cursor, directiveStart, lineEnd, pragmaToken);

      if (pragmaToken.has_value()) emitToken(*pragmaToken, nullptr);

      if (auto pi = std::get_if<ParsedIncludeDirective>(&parsedDirective);
          pi && !includeCompletionOnly_) {
        PendingInclude nextState{
            .preprocessor = *preprocessor_,
            .include = pi->header,
            .isIncludeNext = pi->includeNext,
            .location = pi->location,
            .candidates =
                [this, include = pi->header, isIncludeNext = pi->includeNext] {
                  return buildCandidates(include, isIncludeNext);
                },
        };

        cursors_.push_back(std::move(cursor));

        return nextState;
      } else if (auto pif = std::get_if<ParsedIfDirective>(&parsedDirective)) {
        continuation_ =
            [this,
             pending = std::move(*pif)]() -> std::optional<PreprocessingState> {
          selectConditionalBranch(cursors_.back().conditionals.back(),
                                  pending.expression, pending.keyword);
          return std::nullopt;
        };

        cursors_.push_back(std::move(cursor));

        std::vector<PendingHasIncludes::Request> dependencies;
        for (auto& dep : dependencies_) {
          dependencies.push_back({
              .include = dep.include,
              .isIncludeNext = dep.isIncludeNext,
              .exists = dep.exists,
              .candidates =
                  [this, include = dep.include,
                   isIncludeNext = dep.isIncludeNext] {
                    return buildCandidates(include, isIncludeNext);
                  },
          });
        }

        return PendingHasIncludes{
            .preprocessor = *preprocessor_,
            .requests = dependencies,
        };
      }
    } else if (skipping) {
      if (source->guardState != SourceFile::HeaderGuardState::kActive) {
        source->guardState = SourceFile::HeaderGuardState::kDisqualified;
      }
      cursor.advance();
      skipLine(cursor.pos, cursor.end);
    } else {
      if (source->guardState != SourceFile::HeaderGuardState::kActive) {
        source->guardState = SourceFile::HeaderGuardState::kDisqualified;
      }
      cursors_.push_back(std::move(cursor));

      while (!cursors_.empty()) {
        auto& cur = cursors_.back();
        if (cur.atEnd() && cur.kind == Cursor::FileCursor && !cur.lexDone) {
          refillFileCursor(cur, isSkipping(cur.conditionals));
        }
        if (cur.atEnd() || cur.current().is(TokenKind::T_EOF_SYMBOL)) {
          auto id = cur.untaintOnPop;
          auto kind = cur.kind;
          if (kind == Cursor::FileCursor) finishSourceFile(cur);
          auto owned = std::move(cur.ownedTokens);
          cursors_.pop_back();
          if (owned.capacity() > 0) releaseExpansionBuffer(std::move(owned));
          if (id) untaint(id);
          if (kind == Cursor::FileCursor) break;
          continue;
        }

        if (cur.kind == Cursor::FileCursor && cur.current().bol &&
            cur.current().is(TokenKind::T_HASH)) {
          break;
        }

        if (cur.kind == Cursor::FileCursor && isSkipping(cur.conditionals)) {
          break;
        }

        if (cur.kind == Cursor::FileCursor &&
            cur.sourceFile->id == mainSourceFileId_) {
          if (!firstMainInputOffset_) {
            firstMainInputOffset_ = cur.current().offset;
            if (preambleOnly_) preambleState_ = preprocessor_->snapshot();
          }
        }

        expandOne(cur, false, emitToken);
        if (preambleOnly_ && preambleSize_) {
          clearAllCursorsAndTaints();
          return ProcessingComplete{};
        }
      }

      if (cursors_.empty()) return ProcessingComplete{};

      cursor = std::move(cursors_.back());
      cursors_.pop_back();

      if (cursor.kind != Cursor::FileCursor) {
        cursors_.push_back(std::move(cursor));
        continue;
      }

      source = cursor.sourceFile;
      currentPath_ = cursor.currentPath;
      includeDepth_ = cursor.includeDepth;
    }
  }

  finishSourceFile(cursor);
  if (cursor.ownedTokens.capacity() > 0) {
    releaseExpansionBuffer(std::move(cursor.ownedTokens));
  }

  if (cursors_.empty()) return ProcessingComplete{};
  return CanContinuePreprocessing{};
}

void Preprocessor::Private::finishSourceFile(const Cursor& cursor) {
  reportOpenConditionals(cursor.conditionals);
  const auto* sourceFile = cursor.sourceFile;
  if (sourceFile->guardState == SourceFile::HeaderGuardState::kClosed &&
      !sourceFile->headerGuardName.empty()) {
    ifndefProtectedFiles_.insert_or_assign(sourceFile->identity,
                                           sourceFile->headerGuardName);
  }
}

auto Preprocessor::Private::parseDirective(Cursor& cursor,
                                           const Tok* directiveLine,
                                           const Tok* directiveEnd,
                                           std::optional<Tok>& pragmaToken)
    -> ParsedDirective {
  const auto* keyword = directiveLine + 1;
  if (keyword >= directiveEnd) return std::monostate{};
  const auto skipping = isSkipping(cursor.conditionals);
  if (keyword->isNot(TokenKind::T_IDENTIFIER)) return std::monostate{};

  dependencies_.clear();

  const auto directiveText = getText(*keyword);
  const auto directiveKind =
      classifyDirective(directiveText.data(), int(directiveText.length()));
  const auto* ts = keyword + 1;
  auto* source = cursor.sourceFile;

  if (source->guardState == SourceFile::HeaderGuardState::kStart) {
    if (directiveKind == PreprocessorDirectiveKind::T_IFNDEF &&
        directiveEnd - ts == 1 && ts->is(TokenKind::T_IDENTIFIER)) {
      source->headerGuardName = std::string(getText(*ts));
      source->guardState = isDefined(*ts)
                               ? SourceFile::HeaderGuardState::kActive
                               : SourceFile::HeaderGuardState::kSawIfndef;
    } else {
      source->guardState = SourceFile::HeaderGuardState::kDisqualified;
    }
  } else if (source->guardState == SourceFile::HeaderGuardState::kSawIfndef) {
    if (directiveKind == PreprocessorDirectiveKind::T_DEFINE && !skipping &&
        ts < directiveEnd && ts->is(TokenKind::T_IDENTIFIER) &&
        getText(*ts) == source->headerGuardName) {
      source->guardState = SourceFile::HeaderGuardState::kActive;
    } else {
      source->guardState = SourceFile::HeaderGuardState::kDisqualified;
    }
  } else if (source->guardState == SourceFile::HeaderGuardState::kActive &&
             cursor.conditionals.size() == 1) {
    switch (directiveKind) {
      case PreprocessorDirectiveKind::T_ELSE:
      case PreprocessorDirectiveKind::T_ELIF:
      case PreprocessorDirectiveKind::T_ELIFDEF:
      case PreprocessorDirectiveKind::T_ELIFNDEF:
        source->guardState = SourceFile::HeaderGuardState::kDisqualified;
        break;
      case PreprocessorDirectiveKind::T_ENDIF:
        source->guardState = ts == directiveEnd
                                 ? SourceFile::HeaderGuardState::kClosed
                                 : SourceFile::HeaderGuardState::kDisqualified;
        break;
      default:
        break;
    }
  }

  switch (directiveKind) {
    case PreprocessorDirectiveKind::T_INCLUDE_NEXT:
    case PreprocessorDirectiveKind::T_INCLUDE: {
      if (skipping) break;
      auto includeDirective =
          parseIncludeDirective(directiveLine + 1, ts, directiveEnd);
      if (includeDirective.has_value()) {
        return *includeDirective;
      }
      error(ts < directiveEnd ? ts : directiveLine,
            "expected \"FILENAME\" or <FILENAME>");
      break;
    }

    case PreprocessorDirectiveKind::T_DEFINE: {
      if (skipping) break;
      defineMacro(ts, directiveEnd);
      break;
    }

    case PreprocessorDirectiveKind::T_UNDEF: {
      if (skipping) break;
      if (ts >= directiveEnd || ts->bol) {
        error(ts < directiveEnd ? ts : directiveLine,
              std::format("missing macro name"));
        break;
      }
      if (ts->is(TokenKind::T_IDENTIFIER)) {
        eraseMacro(getText(*ts));
      }
      break;
    }

    case PreprocessorDirectiveKind::T_IF:
    case PreprocessorDirectiveKind::T_IFDEF:
    case PreprocessorDirectiveKind::T_IFNDEF:
    case PreprocessorDirectiveKind::T_ELIF:
    case PreprocessorDirectiveKind::T_ELIFDEF:
    case PreprocessorDirectiveKind::T_ELIFNDEF:
    case PreprocessorDirectiveKind::T_ELSE:
    case PreprocessorDirectiveKind::T_ENDIF: {
      if (!handleConditionalDirective(cursor.conditionals, directiveKind,
                                      keyword, directiveEnd)) {
        break;
      }
      auto expression = prepareConstantExpression(ts, directiveEnd);
      if (!dependencies_.empty()) {
        return ParsedIfDirective{std::move(expression), *keyword};
      }
      selectConditionalBranch(cursor.conditionals.back(), expression, *keyword);
      break;
    }

    case PreprocessorDirectiveKind::T_LINE: {
      if (skipping) break;
      auto tokens = expandTokens(ts, directiveEnd, false);
      if (tokens.empty() ||
          tokens.front().kind != TokenKind::T_INTEGER_LITERAL) {
        error(directiveLine, "expected a line number after '#line'");
        break;
      }
      auto spelling = getText(tokens.front());
      std::uint64_t line = 0;
      auto valid = !spelling.empty();
      for (auto ch : spelling) {
        if (ch < '0' || ch > '9' || line > 2147483647) {
          valid = false;
          break;
        }
        line = line * 10 + ch - '0';
      }
      if (!valid || line == 0 || line > 2147483647) {
        error(directiveLine, "invalid line number in '#line'");
        break;
      }
      auto fileName = std::string(
          source->getPresumedPosition(directiveLine->offset).fileName);
      if (tokens.size() > 1) {
        if (tokens[1].kind != TokenKind::T_STRING_LITERAL ||
            tokens.size() != 2 || !getText(tokens[1]).starts_with('"')) {
          error(directiveLine, "invalid file name in '#line'");
          break;
        }
        fileName = control_->stringLiteral(getText(tokens[1]))->stringValue();
      }
      auto last = directiveEnd - 1;
      auto physical =
          source->getTokenStartPosition(last->offset + last->length).line + 1;
      auto& directives = source->lineDirectives;
      auto position =
          std::lower_bound(directives.begin(), directives.end(), physical,
                           [](const auto& directive, auto line) {
                             return directive.physicalLine < line;
                           });
      SourceFile::LineDirective directive{
          physical, static_cast<std::uint32_t>(line), std::move(fileName)};
      if (position != directives.end() && position->physicalLine == physical)
        *position = std::move(directive);
      else
        directives.insert(position, std::move(directive));
      break;
    }

    case PreprocessorDirectiveKind::T_PRAGMA: {
      if (skipping) break;
      pragmaToken =
          handlePragma(source->id, directiveLine->offset, ts, directiveEnd);
      break;
    }

    case PreprocessorDirectiveKind::T_ERROR: {
      if (skipping) break;
      error(directiveLine + 1, lineText(directiveLine, directiveEnd));
      break;
    }

    case PreprocessorDirectiveKind::T_WARNING: {
      if (skipping) break;
      Diagnostic diagnostic{Severity::Warning,
                            tokenForDiagnostic(directiveLine[1]),
                            lineText(directiveLine, directiveEnd)};
      diagnostic.setShowsInSystemHeader(true);
      diagnosticsClient_->emit(diagnostic);
      break;
    }

    default:
      break;
  }

  return std::monostate{};
}

auto Preprocessor::Private::handlePragma(std::uint32_t fileId,
                                         std::uint32_t offset, const Tok* ts,
                                         const Tok* end) -> std::optional<Tok> {
  if (ts >= end) return std::nullopt;
  if (ts->isNot(TokenKind::T_IDENTIFIER)) return std::nullopt;

  if (getText(*ts) == "once") {
    if (fileId > 0 && fileId <= sourceFiles_.size()) {
      auto sourceFile = sourceFiles_[fileId - 1].get();
      sourceFile->pragmaOnceProtected = true;
      pragmaOnceProtectedFiles_.insert(sourceFile->identity);
    }
    return std::nullopt;
  }

  if (getText(*ts) != "pack") return std::nullopt;

  auto pragmaTok = *ts;
  pragmaTok.sourceFile = fileId;
  pragmaTok.offset = offset;
  pragmaTok.generated = false;

  ++ts;
  if (ts >= end || ts->isNot(TokenKind::T_LPAREN)) return std::nullopt;

  ++ts;

  auto isIdentifier = [&](std::string_view text) {
    return ts < end && ts->is(TokenKind::T_IDENTIFIER) && getText(*ts) == text;
  };

  auto packAlignment = [&]() -> std::optional<int> {
    const auto components = IntegerLiteral::Components::from(getText(*ts));
    switch (components.value) {
      case 0:
      case 1:
      case 2:
      case 4:
      case 8:
      case 16:
        return static_cast<int>(components.value);
      default:
        warning(&pragmaTok,
                "expected #pragma pack parameter to be '1', '2', '4', '8', or "
                "'16'");
        return std::nullopt;
    }
  };

  auto packArgument = [&](int& value) -> bool {
    auto alignment = packAlignment();
    if (!alignment.has_value()) return false;
    value = *alignment;
    ++ts;
    return true;
  };

  auto packLabel = [&]() -> std::string {
    auto label = std::string(getText(*ts));
    ++ts;
    return label;
  };

  if (isIdentifier("push")) {
    ++ts;

    std::string label;
    auto newPack = currentPack_;

    if (ts < end && ts->is(TokenKind::T_COMMA)) {
      ++ts;
      if (ts < end && ts->is(TokenKind::T_IDENTIFIER)) {
        label = packLabel();
        if (ts < end && ts->is(TokenKind::T_COMMA)) {
          ++ts;
          if (ts < end && ts->is(TokenKind::T_INTEGER_LITERAL) &&
              !packArgument(newPack))
            return std::nullopt;
        }
      } else if (ts < end && ts->is(TokenKind::T_INTEGER_LITERAL)) {
        if (!packArgument(newPack)) return std::nullopt;
      }
    }

    packStack_.push_back({std::move(label), currentPack_});
    currentPack_ = newPack;
  } else if (isIdentifier("pop")) {
    ++ts;

    std::string label;
    std::optional<int> requestedPack;

    if (ts < end && ts->is(TokenKind::T_COMMA)) {
      ++ts;
      if (ts < end && ts->is(TokenKind::T_IDENTIFIER)) {
        label = packLabel();
        if (ts < end && ts->is(TokenKind::T_COMMA)) ++ts;
      }
      if (ts < end && ts->is(TokenKind::T_INTEGER_LITERAL)) {
        int value = 0;
        if (!packArgument(value)) return std::nullopt;
        requestedPack = value;
      }
    }

    if (label.empty()) {
      if (packStack_.empty()) {
        warning(&pragmaTok, "#pragma pack(pop, ...) failed: stack empty");
        return std::nullopt;
      }
      currentPack_ = packStack_.back().value;
      packStack_.pop_back();
    } else {
      auto entry = std::ranges::find_if(
          packStack_ | std::views::reverse,
          [&](const auto& candidate) { return candidate.label == label; });

      if (entry == std::ranges::rend(packStack_)) {
        warning(&pragmaTok,
                std::format("#pragma pack(pop, {}) failed: no matching record",
                            label));
        return std::nullopt;
      }

      currentPack_ = entry->value;
      packStack_.erase(entry.base() - 1, packStack_.end());
    }

    if (requestedPack.has_value()) currentPack_ = *requestedPack;
  } else if (ts < end && ts->is(TokenKind::T_INTEGER_LITERAL)) {
    int value = 0;
    if (!packArgument(value)) return std::nullopt;
    currentPack_ = value;
  } else if (ts < end && ts->is(TokenKind::T_RPAREN)) {
    currentPack_ = 0;
  }

  auto token = genTok(TokenKind::T_PRAGMA_PACK, std::to_string(currentPack_));
  token.sourceFile = fileId;
  token.offset = offset;
  token.bol = true;

  return token;
}

auto Preprocessor::Private::destringize(std::string_view spelling) const
    -> std::string {
  const auto openingQuote = spelling.find('"');
  if (openingQuote == std::string_view::npos) return std::string(spelling);

  auto body = spelling.substr(openingQuote + 1);
  if (!body.empty() && body.back() == '"') body.remove_suffix(1);

  std::string text;
  text.reserve(body.length());

  for (std::size_t i = 0; i < body.length(); ++i) {
    const auto ch = body[i];
    if (ch == '\\' && i + 1 < body.length()) {
      const auto escaped = body[i + 1];
      if (escaped == '"' || escaped == '\\') {
        text += escaped;
        ++i;
        continue;
      }
    }
    text += ch;
  }

  return text;
}

template <typename EmitToken>
auto Preprocessor::Private::expandPragmaOperator(Cursor& cursor,
                                                 const EmitToken& emitToken)
    -> bool {
  const auto pragmaToken = cursor.current();
  if (getText(pragmaToken) != "_Pragma") return false;

  const auto reportInvalidOperand = [&] {
    error(&pragmaToken, "'_Pragma' requires a parenthesized string literal");
  };

  while (cursor.pos + 1 >= cursor.end && cursor.kind == Cursor::FileCursor &&
         !cursor.lexDone && appendFileCursorTokens(cursor)) {
  }

  auto pos = cursor.pos + 1;

  if (pos >= cursor.end) {
    if (spliceAcrossCursorBoundary(false)) {
      return expandPragmaOperator(cursors_.back(), emitToken);
    }

    reportInvalidOperand();
    cursor.advance();
    return true;
  }

  if (pos->isNot(TokenKind::T_LPAREN)) {
    reportInvalidOperand();
    cursor.advance();
    return true;
  }

  const Tok* argumentBegin = nullptr;
  const Tok* argumentEnd = nullptr;
  for (;;) {
    argumentBegin = cursor.pos + 2;
    argumentEnd = argumentBegin;
    int depth = 1;

    while (argumentEnd < cursor.end &&
           argumentEnd->isNot(TokenKind::T_EOF_SYMBOL)) {
      if (argumentEnd->is(TokenKind::T_LPAREN)) ++depth;
      if (argumentEnd->is(TokenKind::T_RPAREN)) {
        --depth;
        if (!depth) break;
      }
      ++argumentEnd;
    }

    if (argumentEnd < cursor.end && argumentEnd->is(TokenKind::T_RPAREN)) break;
    if (cursor.kind != Cursor::FileCursor || cursor.lexDone ||
        !appendFileCursorTokens(cursor)) {
      break;
    }
  }

  if (argumentEnd >= cursor.end || argumentEnd->isNot(TokenKind::T_RPAREN)) {
    if (spliceAcrossCursorBoundary(false)) {
      return expandPragmaOperator(cursors_.back(), emitToken);
    }

    reportInvalidOperand();
    cursor.pos = argumentEnd;
    return true;
  }

  const auto sourceFile = pragmaToken.sourceFile;
  const auto offset = pragmaToken.offset;
  const auto operand = expandTokens(argumentBegin, argumentEnd, false);

  cursor.pos = argumentEnd + 1;

  if (operand.size() != 1 || !isStringLiteral(operand.front().kind)) {
    reportInvalidOperand();
    return true;
  }

  const auto text = destringize(getText(operand.front()));
  const auto tokens = tokenize(text, 0, true);

  auto pragma = handlePragma(sourceFile, offset, tokens.data(),
                             tokens.data() + tokens.size());

  if (pragma.has_value()) emitToken(*pragma, nullptr);

  return true;
}

auto Preprocessor::Private::parseIncludeDirective(const Tok* directive,
                                                  const Tok* ts,
                                                  const Tok* lineEnd)
    -> std::optional<ParsedIncludeDirective> {
  if (ts < lineEnd && ts->is(TokenKind::T_IDENTIFIER)) {
    auto expanded = expandTokens(ts, lineEnd, false);
    if (!expanded.empty()) {
      const Tok* ep = expanded.data();
      const Tok* ee = ep + expanded.size();

      auto directiveText = getText(*directive);
      const bool isIncludeNext = directiveText == "include_next";

      const Tok* loc = (ep < ee) ? ep : directive;

      if (auto headerFile = parseHeaderName(ep, ee); headerFile.has_value()) {
        return ParsedIncludeDirective{
            .header = *headerFile,
            .includeNext = isIncludeNext,
            .location = tokenForDiagnostic(*loc),
        };
      }
      return std::nullopt;
    }
  }

  const Tok* loc = ts;
  if (ts >= lineEnd || ts->is(TokenKind::T_EOF_SYMBOL)) loc = directive;

  auto directiveText = getText(*directive);
  const bool isIncludeNext = directiveText == "include_next";

  if (auto headerFile = parseHeaderName(ts, lineEnd); headerFile.has_value()) {
    return ParsedIncludeDirective{
        .header = *headerFile,
        .includeNext = isIncludeNext,
        .location = tokenForDiagnostic(*loc),
    };
  }

  return std::nullopt;
}

namespace {

[[nodiscard]] auto includeKeywordEnd(std::string_view text, std::size_t offset)
    -> std::optional<std::size_t> {
  if (offset > text.size()) return std::nullopt;

  const auto newline =
      offset == 0 ? std::string_view::npos : text.rfind('\n', offset - 1);
  auto position = newline == std::string_view::npos ? 0 : newline + 1;

  const auto skipBlanks = [&] {
    while (position < text.size() &&
           (text[position] == ' ' || text[position] == '\t')) {
      ++position;
    }
  };

  skipBlanks();
  if (position >= text.size() || text[position] != '#') return std::nullopt;
  ++position;
  skipBlanks();

  for (const std::string_view keyword : {"include_next", "include"}) {
    if (!text.substr(position).starts_with(keyword)) continue;
    const auto end = position + keyword.size();
    if (end < text.size() &&
        (std::isalnum(static_cast<unsigned char>(text[end])) ||
         text[end] == '_')) {
      continue;
    }
    return end;
  }

  return std::nullopt;
}

}  // namespace

auto Preprocessor::isInsideIncludeDirective(std::string_view source,
                                            std::size_t offset) -> bool {
  const auto keywordEnd = includeKeywordEnd(source, offset);
  return keywordEnd.has_value() && offset >= *keywordEnd;
}

auto Preprocessor::Private::locateCursorInInclude(
    const SourceFile* source, const Tok* directiveLine) const -> IncludeCursor {
  if (!codeCompletionLocation_.has_value()) return {};

  const std::string_view text = source->source;

  const auto directiveOffset = std::size_t(directiveLine->offset);
  if (directiveOffset > codeCompletionOffset_) return {};

  const auto cursorLine =
      text.substr(directiveOffset, codeCompletionOffset_ - directiveOffset);
  if (cursorLine.find('\n') != std::string_view::npos) return {};

  const auto keywordEnd = includeKeywordEnd(text, codeCompletionOffset_);
  if (!keywordEnd.has_value()) return {};
  if (codeCompletionOffset_ < *keywordEnd) return {};

  auto lineEndOffset = text.find('\n', *keywordEnd);
  if (lineEndOffset == std::string_view::npos) lineEndOffset = text.size();

  IncludeCursor cursor{.inDirective = true};

  auto before = text.substr(*keywordEnd, codeCompletionOffset_ - *keywordEnd);
  const auto after =
      text.substr(codeCompletionOffset_, lineEndOffset - codeCompletionOffset_);

  const auto firstNonBlank = before.find_first_not_of(" \t");
  if (firstNonBlank == std::string_view::npos) return cursor;
  before.remove_prefix(firstNonBlank);

  if (before.front() != '<' && before.front() != '"') return cursor;

  const bool isQuoted = before.front() == '"';
  const char closing = isQuoted ? '"' : '>';
  const auto typed = before.substr(1);
  if (typed.find(closing) != std::string_view::npos) return cursor;

  const auto slash = typed.rfind('/');
  const auto directoryPart = slash == std::string_view::npos
                                 ? std::string_view{}
                                 : typed.substr(0, slash + 1);

  cursor.request = IncludeCompletionRequest{
      .isQuoted = isQuoted,
      .hasClosingDelimiter = after.find(closing) != std::string_view::npos,
      .namePrefix = std::string(typed.substr(directoryPart.size())),
  };

  for (const auto& directory :
       buildSearchDirs(currentPath_.string(), isQuoted)) {
    for (const auto& candidate : candidateFileNames(directory, directoryPart))
      cursor.request->directories.push_back(candidate.string());
  }

  return cursor;
}

auto Preprocessor::Private::parseHeaderName(const Tok*& ts, const Tok* lineEnd)
    -> std::optional<Include> {
  if (ts < lineEnd && ts->is(TokenKind::T_STRING_LITERAL)) {
    auto text = getText(*ts);
    auto file = text.substr(1, text.length() - 2);
    if (file.empty()) return std::nullopt;
    ++ts;
    return QuoteInclude(std::string(file));
  }

  if (ts < lineEnd && ts->is(TokenKind::T_LESS)) {
    auto cursor = ts + 1;
    std::string file;
    while (cursor < lineEnd && cursor->isNot(TokenKind::T_EOF_SYMBOL) &&
           !cursor->bol) {
      if (cursor->is(TokenKind::T_GREATER)) {
        if (file.empty()) return std::nullopt;
        ts = cursor + 1;
        return SystemInclude(file);
      }
      file += getText(*cursor);
      ++cursor;
    }
    return std::nullopt;
  }

  return std::nullopt;
}

auto Preprocessor::Private::shouldInsertCodeCompletionBefore(
    const Tok& tk, std::string_view text) const -> bool {
  if (tk.sourceFile != 1) return false;
  if (!codeCompletionLocation_.has_value()) return false;

  if (codeCompletionOffset_ < tk.offset) return true;

  const auto tokenEnd = tk.offset + tk.length;
  if (codeCompletionOffset_ < tokenEnd) return true;
  if (codeCompletionOffset_ != tokenEnd) return false;

  if (tk.kind != TokenKind::T_IDENTIFIER) return false;
  return Lexer::classifyKeyword(text, language_, targetArch_) ==
         TokenKind::T_IDENTIFIER;
}

void Preprocessor::Private::finalizeToken(std::vector<Token>& tokens,
                                          const Tok& tk, IdentEntry* entry) {
  if (tk.sourceFile == mainSourceFileId_ &&
      tk.kind != TokenKind::T_PRAGMA_PACK) {
    if (!preambleSize_) {
      preambleSize_ = preambleDirectiveEnd_;
      if (firstMainInputOffset_ && *firstMainInputOffset_ != tk.offset)
        preambleEligible_ = false;
    }
    if (preambleOnly_) return;
  }
  auto kind = tk.kind;
  const auto fileId = tk.sourceFile;
  TokenValue value{};

  if (codeCompletionLocation_.has_value()) {
    auto text = entry ? std::string_view(entry->spelling) : getText(tk);
    if (shouldInsertCodeCompletionBefore(tk, text)) {
      auto& completionToken =
          tokens.emplace_back(TokenKind::T_CODE_COMPLETION, tk.offset, 0);
      completionToken.setFileId(fileId);
      codeCompletionLocation_ = std::nullopt;
    }
  }

  switch (tk.kind) {
    case TokenKind::T_IDENTIFIER: {
      if (!entry) entry = getIdent(getText(tk));
      if (entry->keywordEpoch != keywordEpoch_) {
        entry->keywordKind = Lexer::classifyKeyword(
            entry->spelling, language_, targetArch_, &entry->keywordAliasId);
        entry->keywordEpoch = keywordEpoch_;
        if (entry->keywordKind == TokenKind::T_IDENTIFIER && !entry->ident) {
          entry->ident = control_->getIdentifier(entry->spelling);
        }
      }
      kind = entry->keywordKind;
      if (kind == TokenKind::T_IDENTIFIER) {
        value.idValue = entry->ident;
      } else {
        value.intValue = entry->keywordAliasId;
      }
      break;
    }

    case TokenKind::T_CHARACTER_LITERAL:
      value.literalValue = control_->charLiteral(getText(tk));
      break;

    case TokenKind::T_WIDE_STRING_LITERAL:
      if (updateStringLiteralValue(tokens, tk)) return;
      value.literalValue = control_->wideStringLiteral(getText(tk));
      break;

    case TokenKind::T_UTF8_STRING_LITERAL:
      if (updateStringLiteralValue(tokens, tk)) return;
      value.literalValue = control_->utf8StringLiteral(getText(tk));
      break;

    case TokenKind::T_UTF16_STRING_LITERAL:
      if (updateStringLiteralValue(tokens, tk)) return;
      value.literalValue = control_->utf16StringLiteral(getText(tk));
      break;

    case TokenKind::T_UTF32_STRING_LITERAL:
      if (updateStringLiteralValue(tokens, tk)) return;
      value.literalValue = control_->utf32StringLiteral(getText(tk));
      break;

    case TokenKind::T_STRING_LITERAL:
      if (updateStringLiteralValue(tokens, tk)) return;
      value.literalValue = control_->stringLiteral(getText(tk));
      break;

    case TokenKind::T_USER_DEFINED_STRING_LITERAL: {
      if (updateStringLiteralValue(tokens, tk)) return;
      auto text = getText(tk);
      value.literalValue =
          internStringLiteral(encodingPrefixOf(text), std::string(text));
      break;
    }

    case TokenKind::T_INTEGER_LITERAL:
      value.literalValue = control_->integerLiteral(getText(tk));
      break;

    case TokenKind::T_FLOATING_POINT_LITERAL:
      value.literalValue = control_->floatLiteral(getText(tk));
      break;

    case TokenKind::T_PRAGMA_PACK:
      value.intValue = std::stoi(std::string(getText(tk)));
      break;

    default:
      break;
  }

  flushStringConcatenation(tokens);

  if (tk.kind == TokenKind::T_GREATER_GREATER) {
    value.tokenKindValue = tk.kind;

    Token token(TokenKind::T_GREATER, tk.offset, 1, value);
    token.setFileId(fileId);
    token.setLeadingSpace(tk.space);
    token.setStartOfLine(tk.bol);
    tokens.push_back(token);

    token = Token(TokenKind::T_GREATER, tk.offset + 1, 1);
    token.setFileId(fileId);
    token.setLeadingSpace(false);
    token.setStartOfLine(false);
    tokens.push_back(token);
  } else {
    Token token(kind, tk.offset, tk.length, value);
    token.setFileId(fileId);
    token.setLeadingSpace(tk.space);
    token.setStartOfLine(tk.bol);
    tokens.push_back(token);
  }
}

auto Preprocessor::Private::resolve(const Include& include,
                                    bool isIncludeNext) const
    -> std::optional<ResolveResult> {
  const auto headerName = getHeaderName(include);
  const bool isQuoted = std::holds_alternative<QuoteInclude>(include);

  auto currentPath = currentPath_.string();
  const auto searchDependsOnCurrentPath =
      isQuoted || isIncludeNext || !enclosingFramework(currentPath).empty();
  if (!searchDependsOnCurrentPath) currentPath.clear();

  auto cacheKey = IncludeCacheKey{
      .isQuoted = isQuoted,
      .isIncludeNext = isIncludeNext,
      .currentPath = std::move(currentPath),
      .headerName = headerName,
  };

  if (auto cacheIt = resolveCache_.find(cacheKey);
      cacheIt != resolveCache_.end()) {
    return cacheIt->second;
  }

  auto result = resolveUncached(include, isIncludeNext, headerName, isQuoted);
  resolveCache_.emplace(std::move(cacheKey), result);
  return result;
}

auto Preprocessor::Private::resolveUncached(const Include& include,
                                            bool isIncludeNext,
                                            const std::string& headerName,
                                            bool isQuoted) const
    -> std::optional<ResolveResult> {
  auto tryCandidate =
      [&](const SearchDirectory& dir) -> std::optional<std::string> {
    for (const auto& candidate : candidateFileNames(dir, headerName)) {
      if (fileExists(candidate)) return candidate.string();
    }
    return std::nullopt;
  };

  auto curDir = currentPath_.string();

  if (!isIncludeNext) {
    if (auto r = resolveNormal(tryCandidate, curDir, isQuoted)) return r;
  } else {
    if (auto r = resolveNext(tryCandidate, curDir, isQuoted)) return r;
  }

  return std::nullopt;
}

auto Preprocessor::Private::currentFileIsSystem() const -> bool {
  for (auto it = cursors_.rbegin(); it != cursors_.rend(); ++it) {
    if (it->sourceFile) return it->sourceFile->isSystemHeader;
  }
  return false;
}

auto Preprocessor::Private::enclosingFramework(std::string_view directory)
    -> std::string_view {
  while (!directory.ends_with(".framework")) {
    const auto separator = directory.rfind('/');
    if (separator == std::string_view::npos) return {};
    directory = directory.substr(0, separator);
  }
  return directory;
}

void Preprocessor::Private::appendSubframeworkDirs(
    std::vector<SearchDirectory>& dirs, std::string_view curDir,
    bool isSystem) {
  for (auto framework = enclosingFramework(curDir); !framework.empty();) {
    dirs.push_back({.path = std::format("{}/Frameworks", framework),
                    .isSystem = isSystem,
                    .isFramework = true});
    const auto separator = framework.rfind('/');
    if (separator == std::string_view::npos) return;
    framework = enclosingFramework(framework.substr(0, separator));
  }
}

auto Preprocessor::Private::buildSearchDirs(const std::string& curDir,
                                            bool isQuoted) const
    -> std::vector<SearchDirectory> {
  std::vector<SearchDirectory> dirs;
  if (isQuoted) {
    if (!disableCurrentDirSearch_ && !curDir.empty())
      dirs.push_back({.path = curDir});
    for (const auto& path : quoteIncludePaths_) dirs.push_back({.path = path});
  }
  for (const auto& path : userFrameworkPaths_)
    dirs.push_back({.path = path, .isFramework = true});
  for (const auto& path : userIncludePaths_) dirs.push_back({.path = path});
  for (const auto& path : systemIncludePaths_)
    dirs.push_back({.path = path, .isSystem = true});
  for (const auto& path : systemFrameworkPaths_)
    dirs.push_back({.path = path, .isSystem = true, .isFramework = true});
  appendSubframeworkDirs(dirs, curDir, currentFileIsSystem());
  return dirs;
}

auto Preprocessor::Private::candidateFileNames(const SearchDirectory& directory,
                                               std::string_view headerName)
    -> std::vector<fs::path> {
  if (!directory.isFramework) return {fs::path(directory.path) / headerName};

  const auto slash = headerName.find('/');
  if (slash == std::string_view::npos || slash == 0) return {};

  const auto framework =
      fs::path(directory.path) /
      std::format("{}.framework", headerName.substr(0, slash));
  const auto file = headerName.substr(slash + 1);
  return {framework / "Headers" / file, framework / "PrivateHeaders" / file};
}

auto Preprocessor::Private::buildCandidates(const Include& include,
                                            bool isIncludeNext) const
    -> std::vector<IncludeCandidate> {
  const auto headerName = getHeaderName(include);
  const bool isQuoted = std::holds_alternative<QuoteInclude>(include);
  const auto curDir = currentPath_.string();
  auto dirs = buildSearchDirs(curDir, isQuoted);

  std::size_t startIndex = 0;

  if (isIncludeNext) {
    for (std::size_t i = 0; i < dirs.size(); ++i) {
      if (dirs[i].path == curDir) {
        startIndex = i + 1;
        break;
      }
    }
  }

  std::vector<IncludeCandidate> candidates;
  if (startIndex >= dirs.size()) return candidates;

  candidates.reserve(dirs.size() - startIndex);

  for (std::size_t i = startIndex; i < dirs.size(); ++i) {
    for (const auto& fileName : candidateFileNames(dirs[i], headerName)) {
      candidates.push_back({
          .fileName = fileName.string(),
          .isSystemHeader = dirs[i].isSystem,
      });
    }
  }

  return candidates;
}

template <typename TryCandidate>
auto Preprocessor::Private::resolveNormal(const TryCandidate& tryCandidate,
                                          const std::string& curDir,
                                          bool isQuoted) const
    -> std::optional<ResolveResult> {
  for (const auto& dir : buildSearchDirs(curDir, isQuoted)) {
    if (auto r = tryCandidate(dir))
      return ResolveResult{std::move(*r), dir.isSystem};
  }
  return std::nullopt;
}

template <typename TryCandidate>
auto Preprocessor::Private::resolveNext(const TryCandidate& tryCandidate,
                                        const std::string& curDir,
                                        bool isQuoted) const
    -> std::optional<ResolveResult> {
  auto dirs = buildSearchDirs(curDir, isQuoted);

  std::size_t startIndex = 0;
  for (std::size_t i = 0; i < dirs.size(); ++i) {
    if (dirs[i].path == curDir) {
      startIndex = i + 1;
      break;
    }
  }

  for (std::size_t i = startIndex; i < dirs.size(); ++i) {
    if (auto r = tryCandidate(dirs[i]))
      return ResolveResult{std::move(*r), dirs[i].isSystem};
  }
  return std::nullopt;
}

auto Preprocessor::Private::parseMacroDefinition(const Tok* ts,
                                                 const Tok* lineEnd) -> Macro {
  auto name = std::string(getText(*ts));
  ++ts;

  if (ts < lineEnd && ts->is(TokenKind::T_LPAREN) && !ts->space) {
    ++ts;

    std::vector<std::string> formals;
    bool variadic = false;

    if (ts < lineEnd && ts->isNot(TokenKind::T_RPAREN)) {
      if (ts->is(TokenKind::T_DOT_DOT_DOT)) {
        variadic = true;
        ++ts;
      } else {
        if (ts->is(TokenKind::T_IDENTIFIER)) {
          formals.push_back(std::string(getText(*ts)));
          ++ts;
        }
        while (ts < lineEnd && ts->is(TokenKind::T_COMMA)) {
          ++ts;
          if (ts < lineEnd && ts->is(TokenKind::T_DOT_DOT_DOT)) {
            variadic = true;
            ++ts;
            break;
          }
          if (ts < lineEnd && ts->is(TokenKind::T_IDENTIFIER)) {
            formals.push_back(std::string(getText(*ts)));
            ++ts;
          }
        }
        if (!variadic && ts < lineEnd && ts->is(TokenKind::T_DOT_DOT_DOT)) {
          variadic = true;
          ++ts;
        }
      }
      if (ts < lineEnd && ts->is(TokenKind::T_RPAREN)) ++ts;
    } else if (ts < lineEnd && ts->is(TokenKind::T_RPAREN)) {
      ++ts;
    }

    TokVector body;
    while (ts < lineEnd && ts->isNot(TokenKind::T_EOF_SYMBOL) && !ts->bol) {
      auto tok = *ts;
      tok.isFromMacroBody = true;
      if (!tok.dirty) {
        tok.dirty = true;
        tok.textIndex = addText(std::string(getText(*ts)));
      }
      body.push_back(tok);
      ++ts;
    }
    Tok eol;
    eol.kind = TokenKind::T_EOF_SYMBOL;
    body.push_back(eol);

    return FunctionMacro(name, std::move(formals), std::move(body), variadic);
  }

  TokVector body;
  while (ts < lineEnd && ts->isNot(TokenKind::T_EOF_SYMBOL) && !ts->bol) {
    auto tok = *ts;
    tok.isFromMacroBody = true;
    if (!tok.dirty) {
      tok.dirty = true;
      tok.textIndex = addText(std::string(getText(*ts)));
    }
    body.push_back(tok);
    ++ts;
  }
  Tok eol;
  eol.kind = TokenKind::T_EOF_SYMBOL;
  body.push_back(eol);

  return ObjectMacro(name, std::move(body));
}

void Preprocessor::Private::defineMacro(const Tok* ts, const Tok* lineEnd) {
  if (ts >= lineEnd || ts->isNot(TokenKind::T_IDENTIFIER)) return;

  auto macro = parseMacroDefinition(ts, lineEnd);
  auto name = std::string(getMacroName(macro));

  auto* entry = getIdent(name);
  if (entry->macro) {
    auto previousBody = getMacroBody(*entry->macro);
    auto newBody = getMacroBody(macro);
    if (previousBody && newBody &&
        !isSameBody(*newBody, *previousBody, texts_, sourceFiles_)) {
      warning(ts, std::format("'{}' macro redefined", name));
    }
  }

  prepareMacro(macro);
  if (entry->macro) {
    *entry->macro = std::move(macro);
  } else {
    entry->macro = std::make_unique<Macro>(std::move(macro));
  }
}

static auto wantSpace(TokenKind kind) -> bool {
  switch (kind) {
    case TokenKind::T_IDENTIFIER:
    case TokenKind::T_INTEGER_LITERAL:
    case TokenKind::T_FLOATING_POINT_LITERAL:
    case TokenKind::T_CHARACTER_LITERAL:
    case TokenKind::T_STRING_LITERAL:
    case TokenKind::T_WIDE_STRING_LITERAL:
    case TokenKind::T_UTF8_STRING_LITERAL:
    case TokenKind::T_UTF16_STRING_LITERAL:
    case TokenKind::T_UTF32_STRING_LITERAL:
    case TokenKind::T_USER_DEFINED_STRING_LITERAL:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] static auto needsTokenSeparator(std::string_view left,
                                              std::string_view right,
                                              LanguageKind language,
                                              bool precedingDot) -> bool {
  if (precedingDot && left == "." && right.starts_with('.')) return true;
  if (left == "R" && right.starts_with('\'')) return true;

  std::string text(left);
  text += right;
  if (left.size() == 1) {
    for (auto digraph : {"<:", "<%", ":>", "%>", "%:", "#%"}) {
      if (text.starts_with(digraph)) return true;
    }
  }

  Lexer lexer(text, language);
  lexer.setPreprocessing(true);
  lexer.next();
  if (lexer.tokenPos() != 0) return true;
  while (lexer.tokenKind() != TokenKind::T_EOF_SYMBOL &&
         lexer.tokenPos() + lexer.tokenLength() < left.size()) {
    lexer.next();
  }
  if (lexer.tokenPos() + lexer.tokenLength() != left.size()) return true;
  if (lexer.tokenKind() == TokenKind::T_INTEGER_LITERAL ||
      lexer.tokenKind() == TokenKind::T_FLOATING_POINT_LITERAL) {
    return right.starts_with('+') || right.starts_with('-');
  }
  return false;
}

static auto needSpace(const Tok* prev, const Tok& current) -> bool {
  if (!prev || current.space) return current.space;
  return wantSpace(prev->kind) && wantSpace(current.kind);
}

void Preprocessor::Private::print(const Tok* begin, const Tok* end,
                                  std::format_context::iterator& out) const {
  bool first = true;
  const Tok* prevTk = nullptr;
  for (auto it = begin; it < end; ++it) {
    auto text = getText(*it);
    if (text.empty()) continue;
    if (it->bol) {
      out = std::format_to(out, "{}", "\n");
    } else if (!first && needSpace(prevTk, *it)) {
      out = std::format_to(out, "{}", " ");
    }
    out = std::format_to(out, "{}", text);
    prevTk = it;
    first = false;
  }
}

auto Preprocessor::Private::lineText(const Tok* begin, const Tok* end) const
    -> std::string {
  std::string text;
  const Tok* previous = nullptr;
  for (auto it = begin; it < end; ++it) {
    auto spelling = getText(*it);
    if (spelling.empty()) continue;
    if (previous && needSpace(previous, *it)) text += ' ';
    text += spelling;
    previous = it;
    if (it + 1 < end && (it + 1)->bol) break;
  }
  return text;
}

Preprocessor::Preprocessor(Control* control,
                           DiagnosticsClient* diagnosticsClient)
    : d(std::make_unique<Private>()) {
  d->preprocessor_ = this;
  d->control_ = control;
  d->diagnosticsClient_ = diagnosticsClient;
  d->initialize();
}

Preprocessor::~Preprocessor() = default;

auto Preprocessor::control() const -> Control* { return d->control_; }

auto Preprocessor::diagnosticsClient() const -> DiagnosticsClient* {
  return d->diagnosticsClient_;
}

auto Preprocessor::language() const -> LanguageKind { return d->language_; }

void Preprocessor::setLanguage(LanguageKind lang) {
  if (d->language_ != lang) {
    d->language_ = lang;
    ++d->keywordEpoch_;
  }
}

auto Preprocessor::isIdentifier(std::string_view spelling) const -> bool {
  if (spelling.find('$') != std::string_view::npos) return false;
  Lexer lexer{spelling, d->language_};
  lexer.setPreprocessing(true);
  if (lexer.next() != TokenKind::T_IDENTIFIER) return false;
  if (lexer.tokenPos() != 0 || lexer.tokenLength() != spelling.size())
    return false;
  if (!lexer.tokenIsClean()) return false;
  return Lexer::classifyKeyword(spelling, d->language_, d->targetArch_) ==
         TokenKind::T_IDENTIFIER;
}

auto Preprocessor::cplusplusVersion() const -> long {
  return d->cplusplusVersion_;
}

void Preprocessor::setCplusplusVersion(long version) {
  d->cplusplusVersion_ = version;
}

auto Preprocessor::stdcVersion() const -> long { return d->stdcVersion_; }

void Preprocessor::setStdcVersion(long version) { d->stdcVersion_ = version; }

auto Preprocessor::targetArch() const -> TripleArch { return d->targetArch_; }

void Preprocessor::setTargetArch(TripleArch arch) {
  if (d->targetArch_ != arch) {
    d->targetArch_ = arch;
    ++d->keywordEpoch_;
  }
}

void Preprocessor::setExceptionsEnabled(bool exceptionsEnabled) {
  d->exceptionsEnabled_ = exceptionsEnabled;
}

void Preprocessor::setRttiEnabled(bool rttiEnabled) {
  d->rttiEnabled_ = rttiEnabled;
}

void Preprocessor::setBlocksEnabled(bool blocksEnabled) {
  d->blocksEnabled_ = blocksEnabled;
}

auto Preprocessor::preprocessorDelegate() const -> PreprocessorDelegate* {
  return nullptr;
}

auto Preprocessor::commentHandler() const -> CommentHandler* {
  return d->commentHandler_;
}

void Preprocessor::setCommentHandler(CommentHandler* commentHandler) {
  d->commentHandler_ = commentHandler;
}

auto Preprocessor::currentPath() const -> std::string {
  return d->currentPath_.string();
}

void Preprocessor::setCurrentPath(std::string currentPath) {
  d->currentPath_ = std::move(currentPath);
}

auto Preprocessor::omitLineMarkers() const -> bool {
  return d->omitLineMarkers_;
}

void Preprocessor::setOmitLineMarkers(bool omitLineMarkers) {
  d->omitLineMarkers_ = omitLineMarkers;
}

void Preprocessor::setOnWillIncludeHeader(
    std::function<void(const std::string&, int)> willIncludeHeader) {
  d->willIncludeHeader_ = std::move(willIncludeHeader);
}

void Preprocessor::squeeze() {
  d->texts_.clear();
  d->texts_.shrink_to_fit();
  d->expansionPool_.clear();
  d->expansionPool_.shrink_to_fit();
}

auto Preprocessor::sourceFileName(uint32_t sourceFileId) const
    -> const std::string& {
  assert(sourceFileId > 0);
  return d->sourceFiles_[sourceFileId - 1]->fileName;
}

auto Preprocessor::source(uint32_t sourceFileId) const -> const std::string& {
  assert(sourceFileId > 0);
  return d->sourceFiles_[sourceFileId - 1]->source;
}

void Preprocessor::preprocess(std::string source, std::string fileName,
                              std::vector<Token>& tokens) {
  beginPreprocessing(std::move(source), std::move(fileName), tokens);

  DefaultPreprocessorState state{*this};

  while (state) {
    std::visit(state, continuePreprocessing(tokens));
  }

  endPreprocessing(tokens);
}

void Preprocessor::beginPreprocessing(std::string source, std::string fileName,
                                      std::vector<Token>& tokens) {
  assert(!d->findSourceFile(fileName));

  auto sourceFile = d->createSourceFile(std::move(fileName), std::move(source));

  d->mainSourceFileId_ = sourceFile->id;

  auto dirpath = fs::path(sourceFile->fileName).parent_path();
  if (dirpath.empty()) {
    dirpath = ".";
  }

  Private::Cursor mainCursor;
  mainCursor.kind = Private::Cursor::FileCursor;
  mainCursor.sourceFile = sourceFile;
  mainCursor.currentPath = dirpath;
  mainCursor.includeDepth = d->includeDepth_;
  mainCursor.initFromSourceFile(d->language_, d->commentHandler_ != nullptr);
  d->cursors_.push_back(std::move(mainCursor));

  {
    auto builtinsSourceFile = d->createSourceFile(
        std::string(kBuiltinsFileName), std::string(builtinsSource));

    d->builtinsFileId_ = builtinsSourceFile->id;

    Private::Cursor builtinsCursor;
    builtinsCursor.kind = Private::Cursor::FileCursor;
    builtinsCursor.sourceFile = builtinsSourceFile;
    builtinsCursor.currentPath = fs::path{};
    builtinsCursor.includeDepth = d->includeDepth_;
    builtinsCursor.initFromSourceFile(d->language_, false);
    d->cursors_.push_back(std::move(builtinsCursor));
  }

  if (!tokens.empty()) {
    assert(tokens.back().is(TokenKind::T_EOF_SYMBOL));
    tokens.pop_back();
  }

  d->flushStringConcatenation(tokens);

  if (tokens.empty()) {
    tokens.emplace_back(TokenKind::T_ERROR);
  }

  if (d->currentPack_) {
    auto pragma =
        d->genTok(TokenKind::T_PRAGMA_PACK, std::to_string(d->currentPack_));
    pragma.sourceFile = sourceFile->id;
    pragma.bol = true;
    d->finalizeToken(tokens, pragma);
  }

  if (auto loc = d->codeCompletionLocation_) {
    d->codeCompletionOffset_ = sourceFile->offsetAt(loc->line, loc->column);
    d->includeCompletionOnly_ =
        isInsideIncludeDirective(sourceFile->source, d->codeCompletionOffset_);
  }
}

void Preprocessor::endPreprocessing(std::vector<Token>& tokens) {
  std::function<auto()->std::optional<PreprocessingState>> continuation;
  std::swap(continuation, d->continuation_);
  if (continuation) continuation();

  if (tokens.empty()) return;

  const auto mainSourceFileId = d->mainSourceFileId_;
  if (mainSourceFileId == 0) return;

  auto offset = d->sourceFiles_[mainSourceFileId - 1]->source.size();
  if (d->preambleOnly_) {
    if (!d->preambleState_) d->preambleState_ = snapshot();
    if (d->preambleSize_) offset = *d->preambleSize_;
  }

  if (d->codeCompletionLocation_.has_value()) {
    auto& tk = tokens.emplace_back(TokenKind::T_CODE_COMPLETION,
                                   static_cast<unsigned>(offset), 0);
    tk.setFileId(mainSourceFileId);
    d->codeCompletionLocation_ = std::nullopt;
  }

  auto& tk = tokens.emplace_back(TokenKind::T_EOF_SYMBOL,
                                 static_cast<unsigned>(offset));
  tk.setFileId(mainSourceFileId);
}

auto Preprocessor::builtinsFileId() const -> int { return d->builtinsFileId_; }

auto Preprocessor::mainSourceFileId() const -> int {
  return d->mainSourceFileId_;
}

auto Preprocessor::continuePreprocessing(std::vector<Token>& tokens)
    -> PreprocessingState {
  std::function<std::optional<PreprocessingState>()> continuation;
  std::swap(continuation, d->continuation_);
  if (continuation) {
    auto next = continuation();
    if (next) {
      d->flushStringConcatenation(tokens);
      return *next;
    }
  }

  auto emitToken = [&](const Tok& tk, IdentEntry* entry) {
    d->finalizeToken(tokens, tk, entry);
  };

  auto state = d->expand(emitToken);
  d->flushStringConcatenation(tokens);
  return state;
}

namespace {
struct PreprocessedTextPrinter {
  const Preprocessor& self;
  std::format_context::iterator out;
  std::vector<std::uint32_t> fileStack;
  std::uint32_t lastFileId = std::numeric_limits<std::uint32_t>::max();
  bool atStartOfLine = true;
  std::string_view previousSpelling;
  bool precedingDot = false;

  void emitLineMarker(const Token& token, std::uint32_t fileId) {
    if (lastFileId != std::numeric_limits<std::uint32_t>::max())
      out = std::format_to(out, "{}", '\n');
    const auto pos = self.tokenStartPosition(token);
    const bool isSys = self.isSystemHeader(fileId);
    std::string flags;

    if (fileStack.empty() || fileStack.back() != fileId) {
      bool returning = false;
      for (int i = static_cast<int>(fileStack.size()) - 1; i >= 0; --i) {
        if (fileStack[i] == fileId) {
          fileStack.resize(i + 1);
          returning = true;
          break;
        }
      }
      if (returning) {
        flags += " 2";
      } else {
        flags += " 1";
        fileStack.push_back(fileId);
      }
    }

    if (isSys) flags += " 3";
    out = std::format_to(out, "# {} \"{}\"{}\n", pos.line, pos.fileName, flags);
    lastFileId = fileId;
    atStartOfLine = true;
  }
  void emitTokenSpacing(const Token& token, std::string_view spelling) {
    if (token.startOfLine()) {
      if (!atStartOfLine) out = std::format_to(out, "{}", '\n');
      atStartOfLine = true;
      return;
    }
    if (atStartOfLine) return;
    if (token.leadingSpace() ||
        needsTokenSeparator(previousSpelling, spelling, self.language(),
                            precedingDot)) {
      out = std::format_to(out, "{}", ' ');
    }
  }
  void emitColumnPadding(const Token& token) {
    if (!atStartOfLine) return;
    const auto pos = self.tokenStartPosition(token);
    if (pos.column > 0) {
      out = std::format_to(out, "{:{}}", "", pos.column - 1);
    }
    atStartOfLine = false;
  }
  auto print(const std::vector<Token>& tokens,
             const std::vector<std::pair<unsigned, int>>& packChanges)
      -> std::format_context::iterator {
    if (self.mainSourceFileId())
      fileStack.push_back(static_cast<std::uint32_t>(self.mainSourceFileId()));

    auto nextPackChange = packChanges.begin();

    std::size_t index = 1;
    while (index + 1 < tokens.size()) {
      const auto& token = tokens[index++];

      while (nextPackChange != packChanges.end() &&
             nextPackChange->first < index) {
        if (nextPackChange->second)
          out = std::format_to(out, "\n#pragma pack({})\n",
                               nextPackChange->second);
        else
          out = std::format_to(out, "{}", "\n#pragma pack()\n");
        atStartOfLine = true;
        ++nextPackChange;
      }
      if (self.builtinsFileId() && token.fileId() == self.builtinsFileId())
        continue;

      std::string_view spelling = token.spell();
      if (token.is(TokenKind::T_GREATER) &&
          token.value().tokenKindValue == TokenKind::T_GREATER_GREATER) {
        spelling = Token::spell(TokenKind::T_GREATER_GREATER);
        ++index;
      }

      const auto fileId = token.fileId();
      if (!self.omitLineMarkers() && fileId && fileId != lastFileId) {
        emitLineMarker(token, fileId);
      } else {
        emitTokenSpacing(token, spelling);
      }

      emitColumnPadding(token);

      out = std::format_to(out, "{}", spelling);
      precedingDot = previousSpelling == ".";
      previousSpelling = spelling;
    }

    out = std::format_to(out, "{}", '\n');
    return out;
  }
};
}  // namespace

auto Preprocessor::preprocessedText(
    const std::vector<Token>& tokens,
    const std::vector<std::pair<unsigned, int>>& packChanges) const -> Text {
  return {*this, tokens, packChanges};
}

auto Preprocessor::Text::formatTo(std::format_context::iterator out) const
    -> std::format_context::iterator {
  return PreprocessedTextPrinter{preprocessor, out}.print(tokens, packChanges);
}

auto Preprocessor::systemIncludePaths() const
    -> const std::vector<std::string>& {
  return d->systemIncludePaths_;
}

static void stripTrailingSep(std::string& path) {
  while (path.length() > 1 && path.ends_with(fs::path::preferred_separator)) {
    path.pop_back();
  }
}

void Preprocessor::addSystemIncludePath(std::string path) {
  stripTrailingSep(path);
  d->systemIncludePaths_.push_back(std::move(path));
}

auto Preprocessor::systemFrameworkPaths() const
    -> const std::vector<std::string>& {
  return d->systemFrameworkPaths_;
}

void Preprocessor::addSystemFrameworkPath(std::string path) {
  stripTrailingSep(path);
  d->systemFrameworkPaths_.push_back(std::move(path));
}

auto Preprocessor::userFrameworkPaths() const
    -> const std::vector<std::string>& {
  return d->userFrameworkPaths_;
}

void Preprocessor::addUserFrameworkPath(std::string path) {
  stripTrailingSep(path);
  d->userFrameworkPaths_.push_back(std::move(path));
}

void Preprocessor::addQuoteIncludePath(std::string path) {
  stripTrailingSep(path);
  d->quoteIncludePaths_.push_back(std::move(path));
}

auto Preprocessor::quoteIncludePaths() const
    -> const std::vector<std::string>& {
  return d->quoteIncludePaths_;
}

void Preprocessor::addUserIncludePath(std::string path) {
  stripTrailingSep(path);
  d->userIncludePaths_.push_back(std::move(path));
}

auto Preprocessor::userIncludePaths() const -> const std::vector<std::string>& {
  return d->userIncludePaths_;
}

auto Preprocessor::includedFiles() const
    -> const std::vector<std::pair<std::string, bool>>& {
  return d->includedFiles_;
}

auto Preprocessor::isSystemHeader(std::uint32_t sourceFileId) const -> bool {
  if (sourceFileId == 0 || sourceFileId > d->sourceFiles_.size()) return false;
  return d->sourceFiles_[sourceFileId - 1]->isSystemHeader;
}

void Preprocessor::setDisableCurrentDirSearch(bool disable) {
  d->disableCurrentDirSearch_ = disable;
}

void Preprocessor::setPreambleOnly(bool enabled) { d->preambleOnly_ = enabled; }

auto Preprocessor::preambleOnly() const -> bool { return d->preambleOnly_; }

auto Preprocessor::preambleSize() const -> std::optional<std::size_t> {
  if (!d->preambleEligible_) return {};
  if (!d->preambleHasInclude_) return {};
  return d->preambleSize_;
}

auto Preprocessor::preambleState() const -> PreprocessorSnapshot {
  if (d->preambleState_) return *d->preambleState_;
  return snapshot();
}

auto Preprocessor::canSnapshot() const -> bool {
  return snapshotBlocker().empty();
}

auto Preprocessor::snapshotBlocker() const -> std::string_view {
  if (!d->cursors_.empty()) return "a file or macro expansion is still open";
  if (d->continuation_) return "a directive is waiting to be resumed";
  if (d->taintedCount_ > 0) return "a macro expansion is in progress";
  return {};
}

auto Preprocessor::snapshot() const -> PreprocessorSnapshot {
  PreprocessorSnapshot snapshot;

  snapshot.date = d->date_;
  snapshot.time = d->time_;
  snapshot.counter = d->counter_;
  snapshot.currentPack = d->currentPack_;
  snapshot.packStack = d->packStack_;
  snapshot.includedFiles = d->includedFiles_;

  for (const auto& entry : d->idents_.entries()) {
    if (!entry.macro) continue;
    const auto& name = entry.spelling;
    const auto& macro = *entry.macro;
    if (std::holds_alternative<BuiltinObjectMacro>(macro)) continue;
    if (std::holds_alternative<BuiltinFunctionMacro>(macro)) continue;

    MacroRecord record;
    record.name = name;

    if (auto fn = std::get_if<FunctionMacro>(&macro)) {
      record.isFunctionLike = true;
      record.isVariadic = fn->variadic;
      record.formals = fn->formals;
    }

    if (auto body = getMacroBody(macro)) {
      for (const auto& tok : *body) {
        PreprocessingTokenRecord token;
        token.kind = tok.kind;
        token.spelling = std::string(d->getText(tok));
        token.startOfLine = tok.bol;
        token.leadingSpace = tok.space;
        token.isFromMacroBody = tok.isFromMacroBody;
        token.noexpand = tok.noexpand;
        record.body.push_back(std::move(token));
      }
    }

    snapshot.macros.push_back(std::move(record));
  }

  std::sort(snapshot.macros.begin(), snapshot.macros.end(),
            [](const MacroRecord& lhs, const MacroRecord& rhs) {
              return lhs.name < rhs.name;
            });

  for (const auto& [name, macro] : d->builtinMacros_) {
    if (!d->isDefined(name)) snapshot.undefinedBuiltins.push_back(name);
  }

  std::ranges::sort(snapshot.undefinedBuiltins);

  std::map<std::string, ProtectedFileRecord> protectedFiles;

  for (const auto& [fileName, headerGuardName] : d->ifndefProtectedFiles_) {
    auto& record = protectedFiles[fileName];
    record.fileName = fileName;
    record.headerGuardName = headerGuardName;
  }

  for (const auto& fileName : d->pragmaOnceProtectedFiles_) {
    auto& record = protectedFiles[fileName];
    record.fileName = fileName;
    record.pragmaOnceProtected = true;
  }

  for (const auto& sourceFile : d->sourceFiles_) {
    auto it = protectedFiles.find(sourceFile->identity);
    if (it == protectedFiles.end()) continue;
    it->second.isSystemHeader = sourceFile->isSystemHeader;
  }

  for (const auto& [fileName, isSystemHeader] : d->includedFiles_) {
    auto it = protectedFiles.find(d->fileIdentity(fileName));
    if (it == protectedFiles.end()) continue;
    if (isSystemHeader) it->second.isSystemHeader = true;
  }

  for (auto& [fileName, record] : protectedFiles) {
    snapshot.protectedFiles.push_back(std::move(record));
  }

  return snapshot;
}

void Preprocessor::restore(const PreprocessorSnapshot& snapshot) {
  d->date_ = snapshot.date;
  d->time_ = snapshot.time;
  d->counter_ = snapshot.counter;
  d->currentPack_ = snapshot.currentPack;
  d->packStack_ = snapshot.packStack;
  d->includedFiles_ = snapshot.includedFiles;
  d->ifndefProtectedFiles_.clear();
  d->pragmaOnceProtectedFiles_.clear();

  for (auto& entry : d->idents_.entries()) {
    if (!entry.macro) continue;
    const auto isBuiltin =
        std::holds_alternative<BuiltinObjectMacro>(*entry.macro) ||
        std::holds_alternative<BuiltinFunctionMacro>(*entry.macro);
    if (!isBuiltin) {
      entry.macro.reset();
    }
  }

  for (const auto& [name, macro] : d->builtinMacros_) {
    d->setMacro(name, macro);
  }

  for (const auto& name : snapshot.undefinedBuiltins) d->eraseMacro(name);

  for (const auto& record : snapshot.macros) {
    TokVector body;

    for (const auto& token : record.body) {
      auto tok = d->genTok(token.kind, token.spelling);
      tok.bol = token.startOfLine;
      tok.space = token.leadingSpace;
      tok.isFromMacroBody = token.isFromMacroBody;
      tok.noexpand = token.noexpand;
      body.push_back(tok);
    }

    if (record.isFunctionLike) {
      d->setMacro(record.name,
                  FunctionMacro(record.name, record.formals, std::move(body),
                                record.isVariadic));
    } else {
      d->setMacro(record.name, ObjectMacro(record.name, std::move(body)));
    }
  }

  for (const auto& record : snapshot.protectedFiles) {
    if (!record.headerGuardName.empty()) {
      d->ifndefProtectedFiles_.insert_or_assign(record.fileName,
                                                record.headerGuardName);
    }

    if (record.pragmaOnceProtected) {
      d->pragmaOnceProtectedFiles_.insert(record.fileName);
    }
  }
}

void Preprocessor::defineMacro(const std::string& name,
                               const std::string& body) {
  auto s = name + " " + body;
  auto tokens = d->tokenize(s, 0, false);
  for (auto& tok : tokens) {
    tok.isFromMacroBody = true;
  }
  const Tok* begin = tokens.data();
  const Tok* end = begin + tokens.size();
  d->defineMacro(begin, end);
}

void Preprocessor::undefMacro(const std::string& name) { d->eraseMacro(name); }

auto Preprocessor::macros() const -> Macros { return {*this}; }

auto Preprocessor::Macros::formatTo(std::format_context::iterator out) const
    -> std::format_context::iterator {
  struct {
    const Preprocessor& self;
    std::format_context::iterator& out;

    void operator()(const FunctionMacro& macro) {
      out = std::format_to(out, "#define {}", macro.name);
      out = std::format_to(out, "{}", "(");
      for (std::size_t i = 0; i < macro.formals.size(); ++i) {
        if (i > 0) out = std::format_to(out, "{}", ",");
        out = std::format_to(out, "{}", macro.formals[i]);
      }
      if (macro.variadic) {
        if (!macro.formals.empty()) out = std::format_to(out, "{}", ",");
        out = std::format_to(out, "{}", "...");
      }
      out = std::format_to(out, "{}", ")");
      if (!macro.body.empty()) {
        out = std::format_to(out, "{}", " ");
        auto d = self.d.get();
        d->print(macro.body.data(), macro.body.data() + macro.body.size(), out);
      }
      out = std::format_to(out, "{}", "\n");
    }

    void operator()(const ObjectMacro& macro) {
      out = std::format_to(out, "#define {}", macro.name);
      if (!macro.body.empty()) {
        out = std::format_to(out, "{}", " ");
        auto d = self.d.get();
        d->print(macro.body.data(), macro.body.data() + macro.body.size(), out);
      }
      out = std::format_to(out, "{}", "\n");
    }

    void operator()(const BuiltinObjectMacro&) {}
    void operator()(const BuiltinFunctionMacro&) {}

  } printMacro{preprocessor, out};

  for (const auto& entry : preprocessor.d->idents_.entries()) {
    if (!entry.macro) continue;
    std::visit(printMacro, *entry.macro);
  }
  return printMacro.out;
}
auto Preprocessor::sources() const -> std::vector<Source> {
  std::vector<Source> sources;
  for (const auto& sourceFile : d->sourceFiles_) {
    sourceFile->ensureLineMap();
    sources.push_back(Source{.fileName = sourceFile->fileName,
                             .lineOffsets = sourceFile->lines});
  }
  return sources;
}

auto Preprocessor::presumedTokenStartPosition(const Token& token) const
    -> SourcePosition {
  if (token.fileId() == 0) return {};
  return d->sourceFiles_[token.fileId() - 1]->getPresumedPosition(
      token.offset());
}

auto Preprocessor::tokenStartPosition(const Token& token) const
    -> SourcePosition {
  if (token.fileId() == 0) return {};
  auto& sourceFile = *d->sourceFiles_[token.fileId() - 1];
  return sourceFile.getTokenStartPosition(token.offset());
}

auto Preprocessor::tokenEndPosition(const Token& token) const
    -> SourcePosition {
  if (token.fileId() == 0) return {};
  auto& sourceFile = *d->sourceFiles_[token.fileId() - 1];
  return sourceFile.getTokenStartPosition(token.offset() + token.length());
}

auto Preprocessor::includeStack(const Token& token) const
    -> std::vector<SourcePosition> {
  std::vector<SourcePosition> stack;
  auto fileId = token.fileId();
  while (fileId && fileId <= d->sourceFiles_.size()) {
    const auto& includedFrom = d->sourceFiles_[fileId - 1]->includedFrom;
    if (!includedFrom.fileId()) break;
    stack.push_back(tokenStartPosition(includedFrom));
    fileId = includedFrom.fileId();
  }
  return stack;
}

auto Preprocessor::getTextLine(const Token& token) const -> std::string_view {
  if (token.fileId() == 0) return {};
  const SourceFile* file = d->sourceFiles_[token.fileId() - 1].get();
  file->ensureLineMap();
  const auto pos = tokenStartPosition(token);
  std::string_view source = file->source;
  const auto& lines = file->lines;
  const auto start = lines.at(pos.line - 1);
  const auto end =
      pos.line < lines.size() ? lines.at(pos.line) : source.length();
  auto textLine = source.substr(start, end - start);
  while (!textLine.empty()) {
    auto ch = textLine.back();
    if (!std::isspace(ch)) break;
    textLine.remove_suffix(1);
  }
  return textLine;
}

auto Preprocessor::getTokenText(const Token& token) const -> std::string_view {
  if (token.fileId() == 0) return {};
  const SourceFile* file = d->sourceFiles_[token.fileId() - 1].get();
  std::string_view source = file->source;
  return source.substr(token.offset(), token.length());
}

auto Preprocessor::resolve(const Include& include, bool isIncludeNext) const
    -> std::optional<std::string> {
  auto result = d->resolve(include, isIncludeNext);
  if (!result) return std::nullopt;
  return result->fileName;
}

void Preprocessor::requestCodeCompletionAt(std::uint32_t line,
                                           std::uint32_t column) {
  d->codeCompletionLocation_ = SourcePosition{{}, line, column};
  d->hasCodeCompletionRequest_ = true;
}

auto Preprocessor::includeCompletion() const -> const IncludeCompletion* {
  if (!d->includeCompletion_.has_value()) return nullptr;
  return &*d->includeCompletion_;
}

auto Preprocessor::hasCodeCompletionRequest() const -> bool {
  return d->hasCodeCompletionRequest_;
}

void PendingIncludeCompletion::setEntries(
    std::vector<DirectoryEntry> entries) const {
  preprocessor.d->includeCompletion_ =
      IncludeCompletion{.request = request, .entries = std::move(entries)};
}

void PendingInclude::resolveWith(std::optional<std::string> resolvedFileName,
                                 bool isSystemHeader) const {
  auto d = preprocessor.d.get();

  if (!resolvedFileName.has_value()) {
    const auto& header = getHeaderName(include);
    d->error(location, std::format("file '{}' not found", header));
    return;
  }

  auto fileName = resolvedFileName.value();

  auto resume = [=, this]() -> std::optional<PreprocessingState> {
    const auto& identity = d->fileIdentity(fileName);
    if (d->pragmaOnceProtectedFiles_.contains(identity)) return std::nullopt;

    if (auto it = d->ifndefProtectedFiles_.find(identity);
        it != d->ifndefProtectedFiles_.end() && d->isDefined(it->second)) {
      return std::nullopt;
    }

    auto sourceFile = d->findSourceFile(fileName);
    if (!sourceFile) {
      PendingFileContent request{
          .preprocessor = preprocessor,
          .fileName = fileName,
          .isSystemHeader = isSystemHeader,
          .location = location,
      };
      return request;
    }

    d->enterIncludedFile(sourceFile, location, isSystemHeader);

    return std::nullopt;
  };

  auto sourceFile = d->findSourceFile(fileName);
  if (sourceFile) {
    resume();
    return;
  }

  d->continuation_ = std::move(resume);
}

void PendingFileContent::setContent(std::optional<std::string> content) const {
  auto d = preprocessor.d.get();

  if (!content.has_value()) {
    d->error(location, std::format("cannot read file '{}'", fileName));
    return;
  }

  auto sourceFile = d->createSourceFile(fileName, std::move(*content));
  sourceFile->isSystemHeader = isSystemHeader;
  sourceFile->guardState = SourceFile::HeaderGuardState::kStart;

  d->enterIncludedFile(sourceFile, location, isSystemHeader);
}

void DefaultPreprocessorState::operator()(const ProcessingComplete&) {
  done = true;
}

void DefaultPreprocessorState::operator()(const CanContinuePreprocessing&) {}

void DefaultPreprocessorState::operator()(const PendingInclude& status) {
  auto d = self.d.get();
  auto result = d->resolve(status.include, status.isIncludeNext);
  if (result) {
    status.resolveWith(result->fileName, result->isSystemHeader);
  } else {
    status.resolveWith(std::nullopt);
  }
}

void DefaultPreprocessorState::operator()(const PendingHasIncludes& status) {
  using Request = PendingHasIncludes::Request;

  std::ranges::for_each(status.requests, [&](const Request& dep) {
    auto resolved = self.resolve(dep.include, dep.isIncludeNext);
    dep.setExists(resolved.has_value());
  });
}

void DefaultPreprocessorState::operator()(const PendingFileContent& request) {
  detail::File file(std::fopen(request.fileName.c_str(), "rb"));
  if (!file) {
    request.setContent(std::nullopt);
    return;
  }
  request.setContent(detail::readAll(file.get()));
}

void DefaultPreprocessorState::operator()(
    const PendingIncludeCompletion& status) {
  std::vector<DirectoryEntry> entries;

  for (const auto& directory : status.request.directories) {
    std::error_code error;
    for (std::filesystem::directory_iterator it(directory, error), end;
         !error && it != end; it.increment(error)) {
      std::error_code statusError;
      entries.push_back(DirectoryEntry{
          .name = it->path().filename().string(),
          .isDirectory = it->is_directory(statusError),
      });
    }
  }

  status.setEntries(std::move(entries));
}

void DefaultPreprocessorState::operator()(const EnteringFile&) {}

void DefaultPreprocessorState::operator()(const LeavingFile&) {}

}  // namespace cxx
