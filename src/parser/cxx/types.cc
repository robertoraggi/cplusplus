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

#include <cxx/ast.h>
#include <cxx/symbols.h>
#include <cxx/types.h>

#include <algorithm>
#include <utility>

namespace cxx {

auto UnresolvedNameType::sourceLocationRange() const -> SourceLocationRange {
  auto [first, last] = unqualifiedId() ? unqualifiedId()->sourceLocationRange()
                                       : SourceLocationRange{};

  if (nestedNameSpecifier()) {
    auto [qualifierFirst, qualifierLast] =
        nestedNameSpecifier()->sourceLocationRange();
    if (qualifierFirst) first = qualifierFirst;
    if (!last) last = qualifierLast;
  }

  return {first, last};
}
namespace {

struct ContainsPlaceholderType {
  mutable std::vector<const FunctionType*> visited;

  [[nodiscard]] auto operator()(const Type* type) const -> bool {
    return type && visit(*this, type);
  }

  auto operator()(const AutoType*) const -> bool { return true; }
  auto operator()(const DecltypeAutoType*) const -> bool { return true; }

  auto operator()(const QualType* type) const -> bool {
    return (*this)(type->elementType());
  }

  auto operator()(const BoundedArrayType* type) const -> bool {
    return (*this)(type->elementType());
  }

  auto operator()(const UnboundedArrayType* type) const -> bool {
    return (*this)(type->elementType());
  }

  auto operator()(const UnresolvedBoundedArrayType* type) const -> bool {
    return (*this)(type->elementType());
  }

  auto operator()(const PointerType* type) const -> bool {
    return (*this)(type->elementType());
  }

  auto operator()(const LvalueReferenceType* type) const -> bool {
    return (*this)(type->elementType());
  }

  auto operator()(const RvalueReferenceType* type) const -> bool {
    return (*this)(type->elementType());
  }

  auto operator()(const FunctionType* type) const -> bool {
    if (std::ranges::find(visited, type) != visited.end()) return false;
    visited.push_back(type);
    if ((*this)(type->returnType())) return true;
    for (auto parameterType : type->parameterTypes()) {
      if ((*this)(parameterType)) return true;
    }
    return false;
  }

  auto operator()(const MemberObjectPointerType* type) const -> bool {
    return (*this)(type->elementType());
  }

  auto operator()(const MemberFunctionPointerType* type) const -> bool {
    return (*this)(type->functionType());
  }

  auto operator()(const BlockPointerType* type) const -> bool {
    return (*this)(type->functionType());
  }

  template <typename T>
  auto operator()(const T*) const -> bool {
    return false;
  }
};

}  // namespace

auto containsPlaceholderType(const Type* type) -> bool {
  if (!type) return false;
  return visit(ContainsPlaceholderType{}, type);
}

auto unqualified_type(const Type* type) -> const Type* {
  while (auto qualType = type_cast<QualType>(type)) {
    type = qualType->elementType();
  }
  return type;
}

namespace {
struct ObjectQualifiers {
  CvQualifiers cv = CvQualifiers::kNone;
  std::optional<std::uint32_t> addressSpace;

  [[nodiscard]] auto operator()(const QualType* type) -> const Type* {
    cv |= type->cvQualifiers();
    if (!addressSpace) addressSpace = type->addressSpace();
    return type->elementType();
  }

  [[nodiscard]] auto operator()(const BoundedArrayType* type) -> const Type* {
    return type->elementType();
  }

  [[nodiscard]] auto operator()(const UnboundedArrayType* type) -> const Type* {
    return type->elementType();
  }

  [[nodiscard]] auto operator()(const UnresolvedBoundedArrayType* type)
      -> const Type* {
    return type->elementType();
  }

  [[nodiscard]] auto operator()(const Type*) -> const Type* { return nullptr; }
};

[[nodiscard]] auto objectQualifiers(const Type* type) -> ObjectQualifiers {
  ObjectQualifiers result;
  while (type) type = visit(result, type);
  return result;
}
}  // namespace

auto address_space(const Type* type) -> std::optional<std::uint32_t> {
  return objectQualifiers(type).addressSpace;
}

auto cv_qualifiers(const Type* type) -> CvQualifiers {
  return objectQualifiers(type).cv;
}

namespace {
struct DecomposeMemberPointer {
  auto operator()(const MemberObjectPointerType* type) const
      -> MemberPointerParts {
    return {type->classType(), type->elementType()};
  }

  auto operator()(const MemberFunctionPointerType* type) const
      -> MemberPointerParts {
    return {type->classType(), type->functionType()};
  }

  auto operator()(const Type*) const -> MemberPointerParts { return {}; }
};
}  // namespace

auto decomposeMemberPointer(const Type* type) -> MemberPointerParts {
  if (!type) return {};
  return visit(DecomposeMemberPointer{}, type);
}

auto residual_cv_qualifiers(CvQualifiers argumentCv, CvQualifiers parameterCv)
    -> CvQualifiers {
  return argumentCv & ~parameterCv;
}

auto EnumType::underlyingType() const -> const Type* {
  return symbol()->underlyingType();
}

auto ScopedEnumType::underlyingType() const -> const Type* {
  return symbol()->underlyingType();
}

auto ClassType::definition() const -> ClassSymbol* {
  return symbol()->resolvedDefinition();
}

auto ClassType::isComplete() const -> bool {
  return definition()->isComplete();
}

auto ClassType::isUnion() const -> bool { return definition()->isUnion(); }

auto classSubobjectOffset(const Type* derivedClassType,
                          const Type* baseClassType)
    -> std::optional<std::int64_t> {
  auto derived = unqualified_cast<ClassType>(derivedClassType);
  auto base = unqualified_cast<ClassType>(baseClassType);
  if (!derived || !base) return std::nullopt;

  auto derivedClass = derived->symbol();
  auto baseClass = base->symbol();
  if (!derivedClass || !baseClass) return std::nullopt;

  auto offset = derivedClass->resolvedDefinition()->baseClassOffset(baseClass);
  if (!offset.has_value()) return std::nullopt;
  if (!std::in_range<std::int64_t>(*offset)) return std::nullopt;

  return static_cast<std::int64_t>(*offset);
}

auto memberPointerBaseAdjustment(const MemberObjectPointerType* sourceType,
                                 const MemberObjectPointerType* targetType)
    -> std::optional<std::int64_t> {
  if (!sourceType || !targetType) return std::nullopt;
  if (auto offset = classSubobjectOffset(targetType->classType(),
                                         sourceType->classType()))
    return offset;
  if (auto offset = classSubobjectOffset(sourceType->classType(),
                                         targetType->classType()))
    return -*offset;
  return std::nullopt;
}

auto memberPointerBaseAdjustment(const MemberFunctionPointerType* sourceType,
                                 const MemberFunctionPointerType* targetType)
    -> std::optional<std::int64_t> {
  if (!sourceType || !targetType) return std::nullopt;
  if (auto offset = classSubobjectOffset(targetType->classType(),
                                         sourceType->classType()))
    return offset;
  if (auto offset = classSubobjectOffset(sourceType->classType(),
                                         targetType->classType()))
    return -*offset;
  return std::nullopt;
}
}  // namespace cxx
