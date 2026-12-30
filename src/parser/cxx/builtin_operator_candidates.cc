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

#include <cxx/builtin_operator_candidates.h>

// cxx
#include <cxx/control.h>
#include <cxx/dependent_types.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/types.h>

#include <algorithm>
#include <utility>

namespace cxx {

BuiltinOperatorCandidates::BuiltinOperatorCandidates(TranslationUnit* unit)
    : unit_(unit),
      control_(unit->control()),
      traits(unit),
      conversions_(unit) {}

auto BuiltinOperatorCandidates::unary(TokenKind op, const Type* type)
    -> std::vector<BuiltinOperatorParameters> {
  if (op == TokenKind::T_EXCLAIM) {
    add(control_->getBoolType());
    return std::exchange(candidates_, {});
  }

  if (op == TokenKind::T_AMP || op == TokenKind::T_MINUS_GREATER) return {};

  const auto operand = operandOf(type);

  switch (op) {
    case TokenKind::T_STAR:
      for (auto pointer : pointerTypes(operand, Pointer::kToObjectOrFunction))
        add(pointer);
      break;

    case TokenKind::T_PLUS:
      for (auto pointer : pointerTypes(operand, Pointer::kAny)) add(pointer);
      [[fallthrough]];

    case TokenKind::T_MINUS:
      for (auto arithmetic : promotedTypes(operand, Arithmetic::kAny))
        add(arithmetic);
      for (auto vector : vectorTypes(operand)) add(vector);
      break;

    case TokenKind::T_TILDE:
      for (auto integral : promotedTypes(operand, Arithmetic::kIntegral))
        add(integral);
      for (auto vector : vectorTypes(operand)) add(vector);
      break;

    case TokenKind::T_PLUS_PLUS:
    case TokenKind::T_MINUS_MINUS:
      addIncrement(operand, nullptr);
      break;

    default:
      break;
  }

  return std::exchange(candidates_, {});
}

auto BuiltinOperatorCandidates::binary(TokenKind op, const Type* left,
                                       const Type* right)
    -> std::vector<BuiltinOperatorParameters> {
  if (op == TokenKind::T_AMP_AMP || op == TokenKind::T_BAR_BAR) {
    add(control_->getBoolType(), control_->getBoolType());
    return std::exchange(candidates_, {});
  }

  if (op == TokenKind::T_EQUAL || op == TokenKind::T_COMMA) return {};

  const auto leftOperand = operandOf(left);
  if (!leftOperand.convertsToBuiltinType()) return {};
  const auto rightOperand = operandOf(right);
  if (!rightOperand.convertsToBuiltinType()) return {};

  switch (op) {
    case TokenKind::T_LBRACKET:
      addPointerArithmetic(leftOperand, rightOperand, TokenKind::T_PLUS);
      break;

    case TokenKind::T_PLUS:
    case TokenKind::T_MINUS:
      addPointerArithmetic(leftOperand, rightOperand, op);
      [[fallthrough]];

    case TokenKind::T_STAR:
    case TokenKind::T_SLASH:
      addArithmetic(leftOperand, rightOperand, Arithmetic::kAny);
      break;

    case TokenKind::T_PERCENT:
    case TokenKind::T_AMP:
    case TokenKind::T_BAR:
    case TokenKind::T_CARET:
    case TokenKind::T_LESS_LESS:
    case TokenKind::T_GREATER_GREATER:
      addArithmetic(leftOperand, rightOperand, Arithmetic::kIntegral);
      break;

    case TokenKind::T_EQUAL_EQUAL:
    case TokenKind::T_EXCLAIM_EQUAL:
    case TokenKind::T_LESS:
    case TokenKind::T_LESS_EQUAL:
    case TokenKind::T_GREATER:
    case TokenKind::T_GREATER_EQUAL:
    case TokenKind::T_LESS_EQUAL_GREATER:
      addComparison(leftOperand, rightOperand, op);
      break;

    case TokenKind::T_MINUS_GREATER_STAR:
      addMemberAccess(leftOperand, rightOperand);
      break;

    case TokenKind::T_PLUS_PLUS:
    case TokenKind::T_MINUS_MINUS:
      addIncrement(leftOperand, control_->getIntType());
      break;

    default:
      if (isCompoundAssignment(op))
        addCompoundAssignment(leftOperand, rightOperand, op);
      break;
  }

  return std::exchange(candidates_, {});
}

auto BuiltinOperatorCandidates::conditional(const Type* left, const Type* right)
    -> std::vector<BuiltinOperatorParameters> {
  const auto leftOperand = operandOf(left);
  const auto rightOperand = operandOf(right);
  if (!leftOperand.convertsToBuiltinType() ||
      !rightOperand.convertsToBuiltinType())
    return {};

  addArithmetic(leftOperand, rightOperand, Arithmetic::kAny);
  addSameTypes(pointerTypes(leftOperand, Pointer::kAny),
               pointerTypes(rightOperand, Pointer::kAny));
  addSameTypes(memberPointerTypes(leftOperand),
               memberPointerTypes(rightOperand));
  addEnumerations(leftOperand, rightOperand, Enumeration::kScoped);
  return std::exchange(candidates_, {});
}

auto BuiltinOperatorCandidates::operandOf(const Type* type) -> Operand {
  Operand operand;
  auto classType = unqualified_cast<ClassType>(traits.remove_reference(type));
  if (!classType) {
    operand.types.push_back(type);
    return operand;
  }

  operand.isClass = true;
  traits.require_complete_class(classType);
  auto definition = classType->definition();
  if (!definition) return operand;

  for (auto function : definition->visibleConversionFunctions()) {
    if (function->isExplicit()) continue;
    auto functionType = type_cast<FunctionType>(function->type());
    auto result = functionType ? functionType->returnType() : nullptr;
    if (!result) continue;
    if (!isDependent(unit_, result)) {
      include(operand.types, result);
      continue;
    }
    operand.convertsToDeducedType = true;
    auto value = traits.remove_cvref(result);
    if (!traits.is_pointer(value) && !traits.is_member_pointer(value))
      operand.convertsToAnyArithmeticType = true;
  }

  std::vector<const Type*> arithmeticTypes;
  for (auto type : operand.types) {
    auto value = traits.decay(type);
    if (traits.is_arithmetic_or_unscoped_enum(value))
      include(arithmeticTypes, value);
  }
  if (arithmeticTypes.size() > 1) operand.convertsToAnyArithmeticType = true;

  return operand;
}

auto BuiltinOperatorCandidates::promotedTypes(const Operand& operand,
                                              Arithmetic kind)
    -> std::vector<const Type*> {
  std::vector<const Type*> types;

  const auto includePromoted = [&](const Type* type) {
    if (!traits.is_complex(type)) type = traits.promoted_arithmetic_type(type);
    if (kind == Arithmetic::kIntegral && !traits.is_integral(type)) return;
    include(types, type);
  };

  for (auto type : operand.types) {
    auto value = traits.decay(type);
    if (traits.is_arithmetic_or_unscoped_enum(value)) includePromoted(value);
  }

  if (operand.convertsToAnyArithmeticType)
    for (auto type : traits.arithmetic_types()) includePromoted(type);

  return types;
}

auto BuiltinOperatorCandidates::pointerTypes(const Operand& operand,
                                             Pointer kind)
    -> std::vector<const Type*> {
  std::vector<const Type*> types;
  for (auto type : operand.types) {
    auto value = traits.decay(type);
    if (!traits.is_pointer(value)) continue;
    const auto pointee = traits.remove_pointer(value);
    const auto admitted =
        kind == Pointer::kAny || traits.is_object(pointee) ||
        (kind == Pointer::kToObjectOrFunction && traits.is_function(pointee));
    if (admitted) include(types, value);
  }
  return types;
}

auto BuiltinOperatorCandidates::memberPointerTypes(const Operand& operand)
    -> std::vector<const Type*> {
  std::vector<const Type*> types;
  for (auto type : operand.types) {
    auto value = traits.decay(type);
    if (traits.is_member_pointer(value)) include(types, value);
  }
  return types;
}

auto BuiltinOperatorCandidates::vectorTypes(const Operand& operand)
    -> std::vector<const Type*> {
  std::vector<const Type*> types;
  for (auto type : operand.types) {
    auto value = traits.remove_cvref(type);
    if (traits.is_vector(value)) include(types, value);
  }
  return types;
}

auto BuiltinOperatorCandidates::modifiableReferences(const Operand& operand)
    -> std::vector<const Type*> {
  std::vector<const Type*> types;

  for (auto type : operand.types) {
    if (operand.isClass && !traits.is_lvalue_reference(type)) continue;
    auto object = traits.remove_reference(type);
    if (traits.is_const(object)) continue;
    auto value = traits.remove_cv(object);
    if (!traits.is_arithmetic(value) && !traits.is_pointer(value) &&
        !traits.is_vector(value))
      continue;
    include(types, traits.add_lvalue_reference(object));
  }

  if (operand.convertsToAnyArithmeticType)
    for (auto type : traits.arithmetic_types())
      include(types, traits.add_lvalue_reference(type));

  return types;
}

auto BuiltinOperatorCandidates::isCompoundAssignment(TokenKind op) -> bool {
  switch (op) {
    case TokenKind::T_STAR_EQUAL:
    case TokenKind::T_SLASH_EQUAL:
    case TokenKind::T_PERCENT_EQUAL:
    case TokenKind::T_PLUS_EQUAL:
    case TokenKind::T_MINUS_EQUAL:
    case TokenKind::T_LESS_LESS_EQUAL:
    case TokenKind::T_GREATER_GREATER_EQUAL:
    case TokenKind::T_AMP_EQUAL:
    case TokenKind::T_CARET_EQUAL:
    case TokenKind::T_BAR_EQUAL:
      return true;
    default:
      return false;
  }
}

void BuiltinOperatorCandidates::addArithmetic(const Operand& left,
                                              const Operand& right,
                                              Arithmetic kind) {
  const auto leftTypes = promotedTypes(left, kind);
  const auto rightTypes = promotedTypes(right, kind);
  for (auto leftType : leftTypes)
    for (auto rightType : rightTypes) add(leftType, rightType);
  if (kind == Arithmetic::kIntegral) return;
  const auto rightVectors = vectorTypes(right);
  for (auto leftVector : vectorTypes(left))
    for (auto rightVector : rightVectors) add(leftVector, rightVector);
}

void BuiltinOperatorCandidates::addPointerArithmetic(const Operand& left,
                                                     const Operand& right,
                                                     TokenKind op) {
  const auto differenceType = traits.make_signed(control_->getSizeType());
  const auto leftTypes = pointerTypes(left, Pointer::kToObject);
  const auto rightTypes = pointerTypes(right, Pointer::kToObject);
  for (auto pointer : leftTypes) add(pointer, differenceType);
  if (op == TokenKind::T_PLUS)
    for (auto pointer : rightTypes) add(differenceType, pointer);
  else
    addSameTypes(leftTypes, rightTypes);
}

void BuiltinOperatorCandidates::addComparison(const Operand& left,
                                              const Operand& right,
                                              TokenKind op) {
  addArithmetic(left, right, Arithmetic::kAny);
  addEnumerations(left, right, Enumeration::kAny);

  auto leftPointers = pointerTypes(left, Pointer::kAny);
  auto rightPointers = pointerTypes(right, Pointer::kAny);
  if (op == TokenKind::T_LESS_EQUAL_GREATER) {
    const auto isUnordered = [&](const Type* pointer) {
      return !traits.is_object_pointer(pointer);
    };
    std::erase_if(leftPointers, isUnordered);
    std::erase_if(rightPointers, isUnordered);
  }
  addSameTypes(leftPointers, rightPointers);

  if (op != TokenKind::T_EQUAL_EQUAL && op != TokenKind::T_EXCLAIM_EQUAL)
    return;

  addSameTypes(memberPointerTypes(left), memberPointerTypes(right));

  const Type* comparableTypes[] = {control_->getNullptrType(),
                                   control_->getBuiltinMetaInfoType()};
  for (auto type : comparableTypes) {
    const auto isType = [&](const Type* other) {
      return traits.is_same(traits.remove_cvref(other), type);
    };
    if (std::ranges::any_of(left.types, isType) ||
        std::ranges::any_of(right.types, isType))
      add(type, type);
  }
}

void BuiltinOperatorCandidates::addMemberAccess(const Operand& left,
                                                const Operand& right) {
  const auto memberPointers = memberPointerTypes(right);
  for (auto pointer : pointerTypes(left, Pointer::kToObject)) {
    auto objectType = traits.remove_cv(traits.remove_pointer(pointer));
    if (!traits.is_class_or_union(objectType)) continue;
    for (auto memberPointer : memberPointers) {
      const Type* classType = nullptr;
      if (auto object = type_cast<MemberObjectPointerType>(memberPointer))
        classType = object->classType();
      else if (auto function =
                   type_cast<MemberFunctionPointerType>(memberPointer))
        classType = function->classType();
      if (traits.is_same(classType, objectType) ||
          traits.is_base_of(classType, objectType))
        add(pointer, memberPointer);
    }
  }
}

void BuiltinOperatorCandidates::addCompoundAssignment(const Operand& left,
                                                      const Operand& right,
                                                      TokenKind op) {
  const auto addsPointers =
      op == TokenKind::T_PLUS_EQUAL || op == TokenKind::T_MINUS_EQUAL;
  const auto admitsFloatingPoint = addsPointers ||
                                   op == TokenKind::T_STAR_EQUAL ||
                                   op == TokenKind::T_SLASH_EQUAL;
  const auto rightTypes = promotedTypes(
      right, admitsFloatingPoint ? Arithmetic::kAny : Arithmetic::kIntegral);
  const auto rightVectors = vectorTypes(right);

  for (auto reference : modifiableReferences(left)) {
    auto value = traits.remove_cvref(reference);
    if (traits.is_pointer(value)) {
      if (addsPointers && traits.is_object(traits.remove_pointer(value)))
        add(reference, traits.make_signed(control_->getSizeType()));
      continue;
    }
    if (!admitsFloatingPoint && !traits.is_integral(value)) continue;
    if (traits.is_vector(value)) {
      for (auto rightType : rightVectors) add(reference, rightType);
      continue;
    }
    for (auto rightType : rightTypes) add(reference, rightType);
  }
}

void BuiltinOperatorCandidates::addIncrement(const Operand& operand,
                                             const Type* postfixArgument) {
  for (auto reference : modifiableReferences(operand)) {
    auto value = traits.remove_cvref(reference);
    if (traits.is_same(value, control_->getBoolType())) continue;
    if (traits.is_pointer(value) &&
        !traits.is_object(traits.remove_pointer(value)))
      continue;
    add(reference, postfixArgument);
  }
}

void BuiltinOperatorCandidates::addEnumerations(const Operand& left,
                                                const Operand& right,
                                                Enumeration kind) {
  std::vector<const Type*> enumerations;
  for (auto operand : {&left, &right}) {
    for (auto type : operand->types) {
      auto value = traits.remove_cvref(type);
      const auto admitted = kind == Enumeration::kScoped
                                ? traits.is_scoped_enum(value)
                                : traits.is_enum(value);
      if (admitted) include(enumerations, value);
    }
  }
  for (auto enumeration : enumerations) add(enumeration, enumeration);
}

void BuiltinOperatorCandidates::addSameTypes(
    const std::vector<const Type*>& left,
    const std::vector<const Type*>& right) {
  auto types = left;
  for (auto type : right) include(types, type);
  for (auto leftType : left) {
    for (auto rightType : right) {
      if (auto type = conversions_.compositePointerType(leftType, rightType))
        include(types, type);
    }
  }
  for (auto type : types) add(type, type);
}

void BuiltinOperatorCandidates::add(const Type* left, const Type* right) {
  const auto isKnown = [&](const BuiltinOperatorParameters& known) {
    if (!traits.is_same(known.left, left)) return false;
    return !right || traits.is_same(known.right, right);
  };
  if (std::ranges::any_of(candidates_, isKnown)) return;
  candidates_.push_back({left, right});
}

void BuiltinOperatorCandidates::include(std::vector<const Type*>& types,
                                        const Type* type) const {
  const auto isKnown = [&](const Type* known) {
    return traits.is_same(known, type);
  };
  if (std::ranges::none_of(types, isKnown)) types.push_back(type);
}

}  // namespace cxx
