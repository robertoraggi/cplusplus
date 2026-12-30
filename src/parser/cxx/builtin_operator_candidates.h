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

#include <cxx/standard_conversion.h>
#include <cxx/token_fwd.h>
#include <cxx/type_traits.h>

#include <vector>

namespace cxx {

struct BuiltinOperatorParameters {
  const Type* left = nullptr;
  const Type* right = nullptr;
};

class BuiltinOperatorCandidates {
 public:
  explicit BuiltinOperatorCandidates(TranslationUnit* unit);

  [[nodiscard]] auto unary(TokenKind op, const Type* type)
      -> std::vector<BuiltinOperatorParameters>;

  [[nodiscard]] auto binary(TokenKind op, const Type* left, const Type* right)
      -> std::vector<BuiltinOperatorParameters>;

  [[nodiscard]] auto conditional(const Type* left, const Type* right)
      -> std::vector<BuiltinOperatorParameters>;

 private:
  struct Operand {
    std::vector<const Type*> types;
    bool isClass = false;
    bool convertsToDeducedType = false;
    bool convertsToAnyArithmeticType = false;

    [[nodiscard]] auto convertsToBuiltinType() const -> bool {
      return !types.empty() || convertsToDeducedType;
    }
  };

  enum class Arithmetic { kAny, kIntegral };
  enum class Pointer { kAny, kToObject, kToObjectOrFunction };
  enum class Enumeration { kAny, kScoped };

  [[nodiscard]] auto operandOf(const Type* type) -> Operand;

  [[nodiscard]] auto promotedTypes(const Operand& operand, Arithmetic kind)
      -> std::vector<const Type*>;
  [[nodiscard]] auto pointerTypes(const Operand& operand, Pointer kind)
      -> std::vector<const Type*>;
  [[nodiscard]] auto memberPointerTypes(const Operand& operand)
      -> std::vector<const Type*>;
  [[nodiscard]] auto vectorTypes(const Operand& operand)
      -> std::vector<const Type*>;
  [[nodiscard]] auto modifiableReferences(const Operand& operand)
      -> std::vector<const Type*>;

  [[nodiscard]] static auto isCompoundAssignment(TokenKind op) -> bool;

  void addArithmetic(const Operand& left, const Operand& right,
                     Arithmetic kind);
  void addPointerArithmetic(const Operand& left, const Operand& right,
                            TokenKind op);
  void addComparison(const Operand& left, const Operand& right, TokenKind op);
  void addMemberAccess(const Operand& left, const Operand& right);
  void addCompoundAssignment(const Operand& left, const Operand& right,
                             TokenKind op);
  void addIncrement(const Operand& operand, const Type* postfixArgument);
  void addEnumerations(const Operand& left, const Operand& right,
                       Enumeration kind);
  void addSameTypes(const std::vector<const Type*>& left,
                    const std::vector<const Type*>& right);

  void add(const Type* left, const Type* right = nullptr);
  void include(std::vector<const Type*>& types, const Type* type) const;

  TranslationUnit* unit_;
  Control* control_;
  TypeTraits traits;
  StandardConversion conversions_;
  std::vector<BuiltinOperatorParameters> candidates_;
};

}  // namespace cxx
