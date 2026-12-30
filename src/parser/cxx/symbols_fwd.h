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

#pragma once

#include <cxx/cxx_fwd.h>
#include <cxx/token_fwd.h>
#include <cxx/types_fwd.h>

#include <array>
#include <cstddef>

namespace cxx {

enum class ThreadLocalKind { None, Cxx, Gnu };
enum class StructuredBindingKind : unsigned { kNone, kReference, kAlias };
enum class PlaceholderDeduction : unsigned { kNone, kDeduced, kFailed };
enum class TryBlockScope : unsigned {
  kNone,
  kTryBlock,
  kFunctionTryBlockHandler
};

#define CXX_FOR_EACH_SYMBOL(V) \
  V(Namespace)                 \
  V(NamespaceAlias)            \
  V(Concept)                   \
  V(DeductionGuide)            \
  V(Class)                     \
  V(Enum)                      \
  V(ScopedEnum)                \
  V(Function)                  \
  V(TypeAlias)                 \
  V(Variable)                  \
  V(Field)                     \
  V(Parameter)                 \
  V(ParameterPack)             \
  V(Enumerator)                \
  V(FunctionParameters)        \
  V(TemplateParameters)        \
  V(Block)                     \
  V(Lambda)                    \
  V(BlockLiteral)              \
  V(TypeParameter)             \
  V(NonTypeParameter)          \
  V(TemplateTypeParameter)     \
  V(ConstraintTypeParameter)   \
  V(OverloadSet)               \
  V(BaseClass)                 \
  V(InjectedClassName)         \
  V(Unresolved)                \
  V(UsingDeclaration)

class Symbol;
class ScopeSymbol;
class ScopeSymbol;

class TemplateSpecialization;
class TemplateInfo;

#define PROCESS_SYMBOL(S) class S##Symbol;
CXX_FOR_EACH_SYMBOL(PROCESS_SYMBOL)
#undef PROCESS_SYMBOL

#define PROCESS_SYMBOL(S) k##S,
enum class SymbolKind { CXX_FOR_EACH_SYMBOL(PROCESS_SYMBOL) };
#undef PROCESS_SYMBOL

#define PROCESS_SYMBOL(S) +1
inline constexpr std::size_t kSymbolKindCount =
    0 CXX_FOR_EACH_SYMBOL(PROCESS_SYMBOL);
#undef PROCESS_SYMBOL

using SymbolCounts = std::array<std::size_t, kSymbolKindCount>;

enum class AccessSpecifier {
  kPublic,
  kProtected,
  kPrivate,
};

[[nodiscard]] auto toAccessSpecifier(TokenKind accessSpecifierToken,
                                     AccessSpecifier defaultAccessSpecifier)
    -> AccessSpecifier;

[[nodiscard]] auto defaultAccessSpecifierOfClassKey(TokenKind classKey)
    -> AccessSpecifier;

[[nodiscard]] auto to_string(Symbol* symbol, TypePrintOptions options = {})
    -> std::string;
[[nodiscard]] auto to_pretty_string(Symbol* symbol,
                                    TypePrintOptions options = {})
    -> std::string;
[[nodiscard]] auto to_diag_string(Symbol* symbol, TypePrintOptions options = {})
    -> std::string;

}  // namespace cxx
