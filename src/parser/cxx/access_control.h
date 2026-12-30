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
#include <cxx/source_location.h>
#include <cxx/symbols_fwd.h>

#include <cstddef>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cxx {

[[nodiscard]] auto declaringClassOf(Symbol* member) -> ClassSymbol*;

[[nodiscard]] auto implicitObjectClassOf(TranslationUnit* unit, Symbol* member,
                                         ScopeSymbol* accessingScope)
    -> ClassSymbol*;

[[nodiscard]] auto checkMemberAccess(TranslationUnit* unit,
                                     ScopeSymbol* accessingScope,
                                     Symbol* member,
                                     ClassSymbol* designatingClass,
                                     ClassSymbol* objectClass,
                                     SourceLocation loc) -> bool;

struct DeferredAccessCheck {
  Symbol* member = nullptr;
  ClassSymbol* designatingClass = nullptr;
  SourceLocation loc;
  ClassSymbol* objectClass = nullptr;
};

void checkDeferredAccess(TranslationUnit* unit, ScopeSymbol* accessingScope,
                         std::span<const DeferredAccessCheck> checks);

class AccessContext {
 public:
  AccessContext(TranslationUnit* unit, ScopeSymbol* accessingScope);

  AccessContext(const AccessContext&) = delete;
  auto operator=(const AccessContext&) -> AccessContext& = delete;

  [[nodiscard]] auto isAccessible(Symbol* member, ClassSymbol* designatingClass,
                                  ClassSymbol* objectClass) const -> bool;

  [[nodiscard]] auto isAccessibleDeclaration(
      Symbol* member, ClassSymbol* designatingClass) const -> bool;

  [[nodiscard]] auto isAccessibleBaseClass(ClassSymbol* derived,
                                           ClassSymbol* base) const -> bool;

  [[nodiscard]] auto isUnknownSpecialization(ClassSymbol* namingClass) const
      -> bool;

 private:
  enum class Result {
    kInaccessible,
    kAccessible,
    kDependent,
  };

  struct BaseClassAccessKey {
    ClassSymbol* derived = nullptr;
    ClassSymbol* base = nullptr;
    ClassSymbol* object = nullptr;

    [[nodiscard]] auto operator==(const BaseClassAccessKey&) const
        -> bool = default;
  };

  struct BaseClassAccessKeyHash {
    [[nodiscard]] auto operator()(const BaseClassAccessKey& key) const
        -> std::size_t {
      auto h = std::hash<ClassSymbol*>{}(key.derived);
      h ^= std::hash<ClassSymbol*>{}(key.base) + 0x9e3779b9 + (h << 6) +
           (h >> 2);
      h ^= std::hash<ClassSymbol*>{}(key.object) + 0x9e3779b9 + (h << 6) +
           (h >> 2);
      return h;
    }
  };

  class FriendMatcher;
  class Query;

  void materialize() const;

  [[nodiscard]] auto baseClassAccess(ClassSymbol* derived, ClassSymbol* base,
                                     ClassSymbol* objectClass) const -> Result;

  TranslationUnit* unit_;
  ScopeSymbol* accessingScope_;
  mutable std::vector<ClassSymbol*> memberClasses_;
  mutable std::vector<FunctionSymbol*> enclosingFunctions_;
  mutable std::unordered_map<BaseClassAccessKey, Result, BaseClassAccessKeyHash>
      baseClassAccess_;
  mutable bool materialized_ = false;
};

}  // namespace cxx
