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

#include <cxx/ast_fwd.h>
#include <cxx/names_fwd.h>
#include <cxx/source_location.h>
#include <cxx/symbols_fwd.h>
#include <cxx/token_fwd.h>
#include <cxx/types_fwd.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

namespace cxx {
enum class Dependence : std::uint8_t {
  kUnexamined,
  kNonDependent,
  kDependent,
};

class Type {
 public:
  explicit Type(TypeKind kind) : kind_(kind) {}

  [[nodiscard]] auto kind() const -> TypeKind { return kind_; }

  [[nodiscard]] auto dependence() const -> Dependence { return dependence_; }
  void setDependence(Dependence dependence) const { dependence_ = dependence; }

  [[nodiscard]] auto isComparedByIdentity() const -> bool {
    return comparedByIdentity_;
  }
  void setComparedByIdentity(bool comparedByIdentity) {
    comparedByIdentity_ = comparedByIdentity;
  }

 private:
  TypeKind kind_;
  mutable Dependence dependence_ = Dependence::kUnexamined;
  bool comparedByIdentity_ = true;
};

class BuiltinVaListType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kBuiltinVaList;
  BuiltinVaListType() : Type(Kind) {}
};

class BuiltinMetaInfoType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kBuiltinMetaInfo;
  BuiltinMetaInfoType() : Type(Kind) {}
};

class VoidType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kVoid;
  VoidType() : Type(Kind) {}
};

class NullptrType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kNullptr;
  NullptrType() : Type(Kind) {}
};

class DecltypeAutoType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kDecltypeAuto;
  DecltypeAutoType() : Type(Kind) {}
};

class AutoType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kAuto;
  AutoType() : Type(Kind) {}
};

class BoolType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kBool;
  BoolType() : Type(Kind) {}
};

class SignedCharType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kSignedChar;
  SignedCharType() : Type(Kind) {}
};

class ShortIntType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kShortInt;
  ShortIntType() : Type(Kind) {}
};

class IntType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kInt;
  IntType() : Type(Kind) {}
};

class LongIntType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kLongInt;
  LongIntType() : Type(Kind) {}
};

class LongLongIntType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kLongLongInt;
  LongLongIntType() : Type(Kind) {}
};

class Int128Type final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kInt128;
  Int128Type() : Type(Kind) {}
};

class UnsignedCharType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnsignedChar;
  UnsignedCharType() : Type(Kind) {}
};

class UnsignedShortIntType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnsignedShortInt;
  UnsignedShortIntType() : Type(Kind) {}
};

class UnsignedIntType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnsignedInt;
  UnsignedIntType() : Type(Kind) {}
};

class UnsignedLongIntType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnsignedLongInt;
  UnsignedLongIntType() : Type(Kind) {}
};

class UnsignedLongLongIntType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnsignedLongLongInt;
  UnsignedLongLongIntType() : Type(Kind) {}
};

class UnsignedInt128Type final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnsignedInt128;
  UnsignedInt128Type() : Type(Kind) {}
};

class CharType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kChar;
  CharType() : Type(Kind) {}
};

class Char8Type final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kChar8;
  Char8Type() : Type(Kind) {}
};

class Char16Type final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kChar16;
  Char16Type() : Type(Kind) {}
};

class Char32Type final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kChar32;
  Char32Type() : Type(Kind) {}
};

class WideCharType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kWideChar;
  WideCharType() : Type(Kind) {}
};

class FloatType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kFloat;
  FloatType() : Type(Kind) {}
};

class DoubleType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kDouble;
  DoubleType() : Type(Kind) {}
};

class LongDoubleType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kLongDouble;
  LongDoubleType() : Type(Kind) {}
};

class HalfType final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kHalf;
  HalfType() : Type(Kind) {}
};

class Float16Type final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kFloat16;
  Float16Type() : Type(Kind) {}
};

class Float128Type final : public Type {
 public:
  static constexpr TypeKind Kind = TypeKind::kFloat128;
  Float128Type() : Type(Kind) {}
};

class QualType final : public Type,
                       public std::tuple<const Type*, std::uint32_t> {
 public:
  static constexpr TypeKind Kind = TypeKind::kQual;
  static constexpr std::uint32_t MaxAddressSpace = 0x00ffffff;

  QualType(const Type* elementType, CvQualifiers cvQualifiers,
           std::optional<std::uint32_t> addressSpace = std::nullopt)
      : Type(Kind),
        tuple(elementType, std::uint32_t(std::to_underlying(cvQualifiers)) |
                               (addressSpace ? (*addressSpace + 1) << 4 : 0)) {
    if (addressSpace && *addressSpace > MaxAddressSpace)
      cxx_runtime_error("address space must be between 0 and 16777215");
  }

  [[nodiscard]] auto elementType() const -> const Type* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto cvQualifiers() const -> CvQualifiers {
    return CvQualifiers(std::get<1>(*this) & 15);
  }

  [[nodiscard]] auto addressSpace() const -> std::optional<std::uint32_t> {
    const auto encoded = std::get<1>(*this) >> 4;
    if (!encoded) return std::nullopt;
    return encoded - 1;
  }

  [[nodiscard]] auto isConst() const -> bool {
    return has_const(cvQualifiers());
  }

  [[nodiscard]] auto isVolatile() const -> bool {
    return has_volatile(cvQualifiers());
  }
};

class BoundedArrayType final : public Type,
                               public std::tuple<const Type*, std::size_t> {
 public:
  static constexpr TypeKind Kind = TypeKind::kBoundedArray;

  BoundedArrayType(const Type* elementType, std::size_t size)
      : Type(Kind), tuple(elementType, size) {}

  [[nodiscard]] auto elementType() const -> const Type* {
    return std::get<0>(*this);
  }
  [[nodiscard]] auto size() const -> std::size_t { return std::get<1>(*this); }
};

class UnboundedArrayType final : public Type, public std::tuple<const Type*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnboundedArray;

  explicit UnboundedArrayType(const Type* elementType)
      : Type(Kind), tuple(elementType) {}

  [[nodiscard]] auto elementType() const -> const Type* {
    return std::get<0>(*this);
  }
};

class PointerType final : public Type, public std::tuple<const Type*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kPointer;

  explicit PointerType(const Type* elementType)
      : Type(Kind), tuple(elementType) {}

  [[nodiscard]] auto elementType() const -> const Type* {
    return std::get<0>(*this);
  }
};

class LvalueReferenceType final : public Type, public std::tuple<const Type*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kLvalueReference;

  explicit LvalueReferenceType(const Type* elementType)
      : Type(Kind), tuple(elementType) {}

  [[nodiscard]] auto elementType() const -> const Type* {
    return std::get<0>(*this);
  }
};

class RvalueReferenceType final : public Type, public std::tuple<const Type*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kRvalueReference;

  explicit RvalueReferenceType(const Type* elementType)
      : Type(Kind), tuple(elementType) {}

  [[nodiscard]] auto elementType() const -> const Type* {
    return std::get<0>(*this);
  }
};

class OverloadSetType final : public Type,
                              public std::tuple<OverloadSetSymbol*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kOverloadSet;

  explicit OverloadSetType(OverloadSetSymbol* symbol)
      : Type(Kind), tuple(symbol) {}

  [[nodiscard]] auto symbol() const -> OverloadSetSymbol* {
    return std::get<0>(*this);
  }
};

class FunctionType final
    : public Type,
      public std::tuple<const Type*, std::vector<const Type*>, bool,
                        CvQualifiers, RefQualifier, ExceptionSpecification> {
 public:
  static constexpr TypeKind Kind = TypeKind::kFunction;

  FunctionType(const Type* returnType, std::vector<const Type*> parameterTypes,
               bool isVariadic, CvQualifiers cvQualifiers,
               RefQualifier refQualifier,
               ExceptionSpecification exceptionSpecification)
      : Type(Kind),
        tuple(returnType, std::move(parameterTypes), isVariadic, cvQualifiers,
              refQualifier, exceptionSpecification) {}

  [[nodiscard]] auto returnType() const -> const Type* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto parameterTypes() const -> const std::vector<const Type*>& {
    return std::get<1>(*this);
  }

  [[nodiscard]] auto isVariadic() const -> bool { return std::get<2>(*this); }

  [[nodiscard]] auto isEllipsisOnly() const -> bool {
    return parameterTypes().empty() && isVariadic();
  }

  [[nodiscard]] auto cvQualifiers() const -> CvQualifiers {
    return std::get<3>(*this);
  }

  [[nodiscard]] auto refQualifier() const -> RefQualifier {
    return std::get<4>(*this);
  }

  [[nodiscard]] auto exceptionSpecification() const
      -> const ExceptionSpecification& {
    return std::get<5>(*this);
  }

  [[nodiscard]] auto isNoexcept() const -> bool {
    auto value = std::get_if<bool>(&exceptionSpecification());
    return value && *value;
  }

  [[nodiscard]] auto noexceptExpression() const -> ExpressionAST* {
    auto expression = std::get_if<ExpressionAST*>(&exceptionSpecification());
    return expression ? *expression : nullptr;
  }
};

class ClassType final : public Type, public std::tuple<ClassSymbol*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kClass;

  explicit ClassType(ClassSymbol* symbol) : Type(Kind), tuple(symbol) {}

  [[nodiscard]] auto symbol() const -> ClassSymbol* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto definition() const -> ClassSymbol*;
  [[nodiscard]] auto isComplete() const -> bool;
  [[nodiscard]] auto isUnion() const -> bool;
};

class EnumType final : public Type, public std::tuple<EnumSymbol*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kEnum;

  explicit EnumType(EnumSymbol* symbol) : Type(Kind), tuple(symbol) {}

  [[nodiscard]] auto symbol() const -> EnumSymbol* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto underlyingType() const -> const Type*;
};

class ScopedEnumType final : public Type, public std::tuple<ScopedEnumSymbol*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kScopedEnum;

  explicit ScopedEnumType(ScopedEnumSymbol* symbol)
      : Type(Kind), tuple(symbol) {}

  [[nodiscard]] auto symbol() const -> ScopedEnumSymbol* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto underlyingType() const -> const Type*;
};

class MemberObjectPointerType final
    : public Type,
      public std::tuple<const Type*, const Type*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kMemberObjectPointer;

  MemberObjectPointerType(const Type* classType, const Type* elementType)
      : Type(Kind), tuple(classType, elementType) {}

  [[nodiscard]] auto classType() const -> const Type* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto elementType() const -> const Type* {
    return std::get<1>(*this);
  }
};

class MemberFunctionPointerType final
    : public Type,
      public std::tuple<const Type*, const FunctionType*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kMemberFunctionPointer;

  MemberFunctionPointerType(const Type* classType,
                            const FunctionType* functionType)
      : Type(Kind), tuple(classType, functionType) {}

  [[nodiscard]] auto classType() const -> const Type* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto functionType() const -> const FunctionType* {
    return std::get<1>(*this);
  }
};

class NamespaceType final : public Type, public std::tuple<NamespaceSymbol*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kNamespace;

  explicit NamespaceType(NamespaceSymbol* symbol) : Type(Kind), tuple(symbol) {}

  [[nodiscard]] auto symbol() const -> NamespaceSymbol* {
    return std::get<0>(*this);
  }
};

class TypeParameterType final : public Type, public std::tuple<int, int, bool> {
 public:
  static constexpr TypeKind Kind = TypeKind::kTypeParameter;

  explicit TypeParameterType(int index, int depth, bool isPack)
      : Type(Kind), tuple(index, depth, isPack) {}

  [[nodiscard]] auto index() const -> int { return std::get<0>(*this); }
  [[nodiscard]] auto depth() const -> int { return std::get<1>(*this); }
  [[nodiscard]] auto isParameterPack() const -> bool {
    return std::get<2>(*this);
  }
};

class TemplateTypeParameterType final
    : public Type,
      public std::tuple<int, int, bool, std::vector<const Type*>> {
 public:
  static constexpr TypeKind Kind = TypeKind::kTemplateTypeParameter;

  explicit TemplateTypeParameterType(
      int index, int depth, bool isPack,
      std::vector<const Type*> templateParameters)
      : Type(Kind),
        tuple(index, depth, isPack, std::move(templateParameters)) {}

  [[nodiscard]] auto index() const -> int { return std::get<0>(*this); }
  [[nodiscard]] auto depth() const -> int { return std::get<1>(*this); }
  [[nodiscard]] auto isParameterPack() const -> bool {
    return std::get<2>(*this);
  }
  [[nodiscard]] auto templateParameters() const
      -> const std::vector<const Type*>& {
    return std::get<3>(*this);
  }
};

class TemplateTypeParameterSpecializationType final
    : public Type,
      public std::tuple<TranslationUnit*, const TemplateTypeParameterType*,
                        std::vector<TemplateArgument>> {
 public:
  static constexpr TypeKind Kind =
      TypeKind::kTemplateTypeParameterSpecialization;

  TemplateTypeParameterSpecializationType(
      TranslationUnit* unit, const TemplateTypeParameterType* templateParameter,
      std::vector<TemplateArgument> templateArguments)
      : Type(Kind),
        tuple(unit, templateParameter, std::move(templateArguments)) {}

  [[nodiscard]] auto translationUnit() const -> TranslationUnit* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto templateParameter() const
      -> const TemplateTypeParameterType* {
    return std::get<1>(*this);
  }

  [[nodiscard]] auto templateArguments() const
      -> const std::vector<TemplateArgument>& {
    return std::get<2>(*this);
  }
};

class PackExpansionType final : public Type, public std::tuple<const Type*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kPackExpansion;

  explicit PackExpansionType(const Type* pattern)
      : Type(Kind), tuple(pattern) {}

  [[nodiscard]] auto pattern() const -> const Type* {
    return std::get<0>(*this);
  }
};

class DecltypeType final : public Type,
                           public std::tuple<TranslationUnit*, ExpressionAST*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kDecltype;

  DecltypeType(TranslationUnit* unit, ExpressionAST* expression)
      : Type(Kind), tuple(unit, expression) {}

  [[nodiscard]] auto translationUnit() const -> TranslationUnit* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto expression() const -> ExpressionAST* {
    return std::get<1>(*this);
  }
};

class UnresolvedNameType final
    : public Type,
      public std::tuple<TranslationUnit*, NestedNameSpecifierAST*,
                        UnqualifiedIdAST*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnresolvedName;

  UnresolvedNameType(TranslationUnit* unit,
                     NestedNameSpecifierAST* nestedNameSpecifier,
                     UnqualifiedIdAST* unqualifiedId)
      : Type(Kind), tuple(unit, nestedNameSpecifier, unqualifiedId) {}

  [[nodiscard]] auto translationUnit() const -> TranslationUnit* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto nestedNameSpecifier() const -> NestedNameSpecifierAST* {
    return std::get<1>(*this);
  }

  [[nodiscard]] auto unqualifiedId() const -> UnqualifiedIdAST* {
    return std::get<2>(*this);
  }

  /**
   * The spelling of an unresolved name is recovered from a snippet, so the
   * factory that captures it and the printer that reads it back must agree on
   * one range (6.8).
   */
  [[nodiscard]] auto sourceLocationRange() const -> SourceLocationRange;
};

class UnresolvedBoundedArrayType final
    : public Type,
      public std::tuple<TranslationUnit*, const Type*, ExpressionAST*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnresolvedBoundedArray;

  UnresolvedBoundedArrayType(TranslationUnit* unit, const Type* elementType,
                             ExpressionAST* size)
      : Type(Kind), tuple(unit, elementType, size) {}

  [[nodiscard]] auto translationUnit() const -> TranslationUnit* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto elementType() const -> const Type* {
    return std::get<1>(*this);
  }

  [[nodiscard]] auto size() const -> ExpressionAST* {
    return std::get<2>(*this);
  }
};

class UnresolvedUnderlyingType final
    : public Type,
      public std::tuple<TranslationUnit*, TypeIdAST*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnresolvedUnderlying;

  UnresolvedUnderlyingType(TranslationUnit* unit, TypeIdAST* typeId)
      : Type(Kind), tuple(unit, typeId) {}

  [[nodiscard]] auto translationUnit() const -> TranslationUnit* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto typeId() const -> TypeIdAST* { return std::get<1>(*this); }
};

class UnresolvedPackIndexType final
    : public Type,
      public std::tuple<TranslationUnit*, const Type*, ExpressionAST*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnresolvedPackIndex;

  UnresolvedPackIndexType(TranslationUnit* unit, const Type* pack,
                          ExpressionAST* index)
      : Type(Kind), tuple(unit, pack, index) {}

  [[nodiscard]] auto translationUnit() const -> TranslationUnit* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto pack() const -> const Type* { return std::get<1>(*this); }

  [[nodiscard]] auto index() const -> ExpressionAST* {
    return std::get<2>(*this);
  }
};

class UnresolvedBuiltinType final
    : public Type,
      public std::tuple<TranslationUnit*, UnaryBuiltinTypeKind, TypeIdAST*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnresolvedBuiltin;

  UnresolvedBuiltinType(TranslationUnit* unit, UnaryBuiltinTypeKind builtinKind,
                        TypeIdAST* typeId)
      : Type(Kind), tuple(unit, builtinKind, typeId) {}

  [[nodiscard]] auto translationUnit() const -> TranslationUnit* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto builtinKind() const -> UnaryBuiltinTypeKind {
    return std::get<1>(*this);
  }

  [[nodiscard]] auto typeId() const -> TypeIdAST* { return std::get<2>(*this); }
};

class BitIntType final : public Type, public std::tuple<int> {
 public:
  static constexpr TypeKind Kind = TypeKind::kBitInt;

  explicit BitIntType(int numBits) : Type(Kind), tuple(numBits) {}

  [[nodiscard]] auto numBits() const -> int { return std::get<0>(*this); }
};

class UnsignedBitIntType final : public Type, public std::tuple<int> {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnsignedBitInt;

  explicit UnsignedBitIntType(int numBits) : Type(Kind), tuple(numBits) {}

  [[nodiscard]] auto numBits() const -> int { return std::get<0>(*this); }
};

class UnresolvedBitIntType final
    : public Type,
      public std::tuple<TranslationUnit*, ExpressionAST*, bool> {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnresolvedBitInt;

  UnresolvedBitIntType(TranslationUnit* unit, ExpressionAST* sizeExpression,
                       bool isUnsigned)
      : Type(Kind), tuple(unit, sizeExpression, isUnsigned) {}

  [[nodiscard]] auto translationUnit() const -> TranslationUnit* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto sizeExpression() const -> ExpressionAST* {
    return std::get<1>(*this);
  }

  [[nodiscard]] auto isUnsigned() const -> bool { return std::get<2>(*this); }
};

class VectorType final
    : public Type,
      public std::tuple<const Type*, std::size_t, VectorKind> {
 public:
  static constexpr TypeKind Kind = TypeKind::kVector;

  VectorType(const Type* elementType, std::size_t elementCount,
             VectorKind vectorKind)
      : Type(Kind), tuple(elementType, elementCount, vectorKind) {}

  [[nodiscard]] auto elementType() const -> const Type* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto elementCount() const -> std::size_t {
    return std::get<1>(*this);
  }

  [[nodiscard]] auto vectorKind() const -> VectorKind {
    return std::get<2>(*this);
  }
};

class UnresolvedVectorType final
    : public Type,
      public std::tuple<TranslationUnit*, const Type*, ExpressionAST*,
                        VectorKind, VectorSizeKind> {
 public:
  static constexpr TypeKind Kind = TypeKind::kUnresolvedVector;

  UnresolvedVectorType(TranslationUnit* unit, const Type* elementType,
                       ExpressionAST* sizeExpression, VectorKind vectorKind,
                       VectorSizeKind sizeKind)
      : Type(Kind),
        tuple(unit, elementType, sizeExpression, vectorKind, sizeKind) {}

  [[nodiscard]] auto translationUnit() const -> TranslationUnit* {
    return std::get<0>(*this);
  }

  [[nodiscard]] auto elementType() const -> const Type* {
    return std::get<1>(*this);
  }

  [[nodiscard]] auto sizeExpression() const -> ExpressionAST* {
    return std::get<2>(*this);
  }

  [[nodiscard]] auto vectorKind() const -> VectorKind {
    return std::get<3>(*this);
  }

  [[nodiscard]] auto sizeKind() const -> VectorSizeKind {
    return std::get<4>(*this);
  }
};

class ComplexType final : public Type, public std::tuple<const Type*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kComplex;

  explicit ComplexType(const Type* elementType)
      : Type(Kind), tuple(elementType) {}

  [[nodiscard]] auto elementType() const -> const Type* {
    return std::get<0>(*this);
  }
};

class AtomicType final : public Type, public std::tuple<const Type*> {
 public:
  static constexpr TypeKind Kind = TypeKind::kAtomic;

  explicit AtomicType(const Type* elementType)
      : Type(Kind), tuple(elementType) {}

  [[nodiscard]] auto elementType() const -> const Type* {
    return std::get<0>(*this);
  }
};

class SveType final : public Type, public std::tuple<SveTypeKind> {
 public:
  static constexpr TypeKind Kind = TypeKind::kSve;

  explicit SveType(SveTypeKind sveKind) : Type(Kind), tuple(sveKind) {}

  [[nodiscard]] auto sveKind() const -> SveTypeKind {
    return std::get<0>(*this);
  }
};

template <typename Visitor>
auto visit(Visitor&& visitor, const Type* type) {
#define PROCESS_TYPE(K) \
  case TypeKind::k##K:  \
    return std::forward<Visitor>(visitor)(static_cast<const K##Type*>(type));

  switch (type->kind()) {
    CXX_FOR_EACH_TYPE_KIND(PROCESS_TYPE)
    default:
      cxx_runtime_error("invalid type kind");
  }

#undef PROCESS_TYPE
}

template <typename T>
[[nodiscard]] auto type_cast(const Type* type) -> const T* {
  return type && type->kind() == T::Kind ? static_cast<const T*>(type)
                                         : nullptr;
}

[[nodiscard]] inline auto isPlaceholderType(const Type* type) -> bool {
  return type_cast<AutoType>(type) || type_cast<DecltypeAutoType>(type);
}

[[nodiscard]] auto containsPlaceholderType(const Type* type) -> bool;

[[nodiscard]] auto unqualified_type(const Type* type) -> const Type*;

[[nodiscard]] auto cv_qualifiers(const Type* type) -> CvQualifiers;

[[nodiscard]] auto address_space(const Type* type)
    -> std::optional<std::uint32_t>;

[[nodiscard]] auto residual_cv_qualifiers(CvQualifiers argumentCv,
                                          CvQualifiers parameterCv)
    -> CvQualifiers;

template <typename T>
[[nodiscard]] auto unqualified_cast(const Type* type) -> const T* {
  return type_cast<T>(unqualified_type(type));
}

struct MemberPointerParts {
  const Type* classType = nullptr;
  const Type* pointeeType = nullptr;

  [[nodiscard]] explicit operator bool() const { return classType; }
};

[[nodiscard]] auto decomposeMemberPointer(const Type* type)
    -> MemberPointerParts;

[[nodiscard]] auto classSubobjectOffset(const Type* derivedClassType,
                                        const Type* baseClassType)
    -> std::optional<std::int64_t>;

[[nodiscard]] auto memberPointerBaseAdjustment(
    const MemberObjectPointerType* sourceType,
    const MemberObjectPointerType* targetType) -> std::optional<std::int64_t>;

[[nodiscard]] auto memberPointerBaseAdjustment(
    const MemberFunctionPointerType* sourceType,
    const MemberFunctionPointerType* targetType) -> std::optional<std::int64_t>;

[[nodiscard]] inline auto getTypeParamInfo(const Type* type)
    -> std::optional<TypeParamInfo> {
  if (auto t = type_cast<TypeParameterType>(type))
    return TypeParamInfo{t->index(), t->depth(), t->isParameterPack()};
  if (auto t = type_cast<TemplateTypeParameterType>(type))
    return TypeParamInfo{t->index(), t->depth(), t->isParameterPack()};
  return std::nullopt;
}

struct IsNonDeducedContextType {
  auto operator()(const UnresolvedNameType*) const -> bool { return true; }
  auto operator()(const UnresolvedUnderlyingType*) const -> bool {
    return true;
  }
  auto operator()(const UnresolvedPackIndexType*) const -> bool { return true; }
  auto operator()(const UnresolvedBuiltinType*) const -> bool { return true; }
  auto operator()(const UnresolvedBitIntType*) const -> bool { return true; }
  auto operator()(const Type*) const -> bool { return false; }
};

[[nodiscard]] inline auto is_non_deduced_context_type(const Type* type)
    -> bool {
  if (!type) return false;
  return visit(IsNonDeducedContextType{}, type);
}

}  // namespace cxx
