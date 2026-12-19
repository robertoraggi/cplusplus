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
#include <cxx/ast_interpreter.h>
#include <cxx/ast_rewriter.h>
#include <cxx/binder.h>
#include <cxx/control.h>
#include <cxx/literals.h>
#include <cxx/name_lookup.h>
#include <cxx/names.h>
#include <cxx/overload_resolution.h>
#include <cxx/symbols.h>
#include <cxx/template_argument_deduction.h>
#include <cxx/template_equivalence.h>
#include <cxx/translation_unit.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/views/symbols.h>

#include <algorithm>
#include <format>
#include <memory_resource>
#include <span>

namespace cxx {

auto failedArgumentConversion(ExpressionAST* argument, const Type* destination,
                              std::size_t argumentIndex)
    -> FailedArgumentConversion {
  Symbol* declaration = nullptr;
  if (auto id = ast_cast<IdExpressionAST>(argument))
    declaration = id->symbol;
  else if (auto member = ast_cast<MemberExpressionAST>(argument))
    declaration = member->symbol;
  return {argument->type, destination, argumentIndex,
          ast_cast<BracedInitListAST>(argument) != nullptr, declaration};
}

auto deductionFailureRejection(const DeductionFailure& failure,
                               std::string substitutionReason)
    -> CandidateRejection {
  switch (failure.kind) {
    case DeductionFailureKind::kNonDependentParameter:
      return failedArgumentConversion(failure.argument, failure.parameterType,
                                      failure.parameterIndex);
    case DeductionFailureKind::kSubstitution:
    case DeductionFailureKind::kConstraints:
      return substitutionReason;
    case DeductionFailureKind::kDeduction:
      break;
  }
  return std::string{"template argument deduction failed"};
}

namespace {
struct CandidateRejectionPrinter {
  TypePrintOptions sourceOptions;
  TypePrintOptions targetOptions;
  [[nodiscard]] auto operator()(const std::string& reason) const
      -> std::string {
    return reason;
  }

  [[nodiscard]] auto operator()(const ArgumentCountMismatch& reason) const
      -> std::string {
    return std::format(
        "requires {} argument{}, but {} {} provided", reason.parameterCount,
        reason.parameterCount == 1 ? "" : "s", reason.argumentCount,
        reason.argumentCount == 1 ? "was" : "were");
  }

  [[nodiscard]] auto operator()(const FailedArgumentConversion& reason) const
      -> std::string {
    auto source = sourceOptions;
    source.declaration = reason.sourceDeclaration;
    auto target = targetOptions;
    target.declaration = nullptr;
    if (auto function = symbol_cast<FunctionSymbol>(target.declarationScope)) {
      auto parameters = function->parameters();
      if (reason.argumentIndex < parameters.size())
        target.declaration = parameters[reason.argumentIndex];
    }
    if (reason.fromInitializerList)
      return std::format(
          "no known conversion from initializer list to '{}' for argument {}",
          to_diag_string(reason.destination, "", target),
          reason.argumentIndex + 1);
    return std::format("no known conversion from '{}' to '{}' for argument {}",
                       to_diag_string(reason.source, "", source),
                       to_diag_string(reason.destination, "", target),
                       reason.argumentIndex + 1);
  }
};

[[nodiscard]] auto callArgumentCount(const Candidate& candidate)
    -> std::size_t {
  auto count = candidate.conversions.size();
  if (candidate.objectConversion ||
      (candidate.symbol && candidate.symbol->hasImplicitObjectParameter()))
    ++count;
  return count;
}

[[nodiscard]] auto functionTemplateHasPackParameter(FunctionSymbol* pattern)
    -> bool {
  auto type = type_cast<FunctionType>(pattern->type());
  if (!type) return false;
  return std::ranges::any_of(type->parameterTypes(), [](const Type* param) {
    return type_cast<PackExpansionType>(param) != nullptr;
  });
}

[[nodiscard]] auto hasClassOrEnumerationOperand(
    const TypeTraits& traits, std::span<const Type* const> operandTypes)
    -> bool {
  return std::ranges::any_of(operandTypes, [&](const Type* type) {
    auto operandType = traits.remove_cvref(type);
    return traits.is_class_or_union(operandType) || traits.is_enum(operandType);
  });
}

[[nodiscard]] auto isOverloadableOnlyByMember(TokenKind op) -> bool {
  switch (op) {
    case TokenKind::T_EQUAL:
    case TokenKind::T_LBRACKET:
    case TokenKind::T_MINUS_GREATER:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] auto isParameterForEnumerationOperand(const TypeTraits& traits,
                                                    const Type* parameterType,
                                                    const Type* operandType)
    -> bool {
  if (!operandType) return false;
  auto enumeration = traits.remove_cvref(operandType);
  if (!traits.is_enum(enumeration)) return false;
  return traits.is_same(traits.remove_cvref(parameterType), enumeration);
}

[[nodiscard]] auto acceptsEnumerationOperands(
    const TypeTraits& traits, std::span<const Type* const> parameterTypes,
    const Type* leftType, const Type* rightType) -> bool {
  if (!parameterTypes.empty() &&
      isParameterForEnumerationOperand(traits, parameterTypes[0], leftType))
    return true;
  if (parameterTypes.size() > 1 &&
      isParameterForEnumerationOperand(traits, parameterTypes[1], rightType))
    return true;
  return false;
}

[[nodiscard]] auto hasClassOperand(const TypeTraits& traits,
                                   const Type* leftType, const Type* rightType)
    -> bool {
  if (traits.is_class_or_union(traits.remove_cvref(leftType))) return true;
  return rightType && traits.is_class_or_union(traits.remove_cvref(rightType));
}
}  // namespace

auto to_diag_string(const CandidateRejection& rejection,
                    TypePrintOptions sourceOptions, Symbol* candidateScope)
    -> std::string {
  auto targetOptions = sourceOptions;
  targetOptions.declarationScope = candidateScope;
  return std::visit(CandidateRejectionPrinter{sourceOptions, targetOptions},
                    rejection);
}

auto compareNonTemplateConstraints(TranslationUnit* unit,
                                   FunctionSymbol* candidate,
                                   FunctionSymbol* other) -> int {
  if (ASTRewriter::isMorePartialOrderingConstrained(unit, candidate, other))
    return 1;
  if (ASTRewriter::isMorePartialOrderingConstrained(unit, other, candidate))
    return -1;
  return 0;
}

namespace {
[[nodiscard]] auto orderedFunction(FunctionSymbol* function)
    -> FunctionSymbol* {
  if (auto origin = function->inheritedConstructorOrigin()) return origin;
  return function;
}
}  // namespace

auto hasConstantTrueEnableIfConditions(TranslationUnit* unit,
                                       FunctionSymbol* function) -> bool {
  if (function->enableIfConditions().empty()) return true;
  ASTInterpreter interpreter{unit};
  for (auto condition : function->enableIfConditions()) {
    auto value = interpreter.evaluate(condition);
    if (!value || interpreter.toBool(*value) != true) return false;
  }
  return true;
}

auto haveSameEnableIfConditions(TranslationUnit* unit, FunctionSymbol* lhs,
                                FunctionSymbol* rhs) -> bool {
  const auto& left = lhs->enableIfConditions();
  const auto& right = rhs->enableIfConditions();
  if (left.size() != right.size()) return false;
  for (std::size_t index = 0; index < left.size(); ++index)
    if (!TemplateEquivalence{unit}.same(left[index], right[index]))
      return false;
  return true;
}

auto compareCandidateOrdering(TranslationUnit* unit, FunctionSymbol* candidate,
                              bool candidateFromTemplate, FunctionSymbol* other,
                              bool otherFromTemplate, bool preferNonTemplate,
                              const PartialOrderingContext& context) -> int {
  if (!candidate || !other) {
    if (preferNonTemplate && candidateFromTemplate != otherFromTemplate)
      return candidateFromTemplate ? -1 : 1;
    return 0;
  }
  candidate = orderedFunction(candidate);
  other = orderedFunction(other);

  const auto& leftConditions = candidate->enableIfConditions();
  const auto& rightConditions = other->enableIfConditions();
  for (std::size_t index = 0;
       index < std::min(leftConditions.size(), rightConditions.size()); ++index)
    if (!TemplateEquivalence{unit}.same(leftConditions[index],
                                        rightConditions[index]))
      return 0;
  if (leftConditions.size() != rightConditions.size())
    return leftConditions.size() > rightConditions.size() ? 1 : -1;

  if (preferNonTemplate && candidateFromTemplate != otherFromTemplate)
    return candidateFromTemplate ? -1 : 1;

  if (candidateFromTemplate && otherFromTemplate)
    return compareFunctionTemplateSpecializations(unit, candidate, other,
                                                  context);

  if (!candidateFromTemplate && !otherFromTemplate)
    return compareNonTemplateConstraints(unit, candidate, other);

  return 0;
}

auto templateCandidateArityRejects(FunctionSymbol* pattern, int argCount)
    -> bool {
  auto type = type_cast<FunctionType>(pattern->type());
  if (!type) return false;

  auto params = type->parameterTypes();
  auto paramCount = static_cast<int>(params.size());
  const bool hasPack = functionTemplateHasPackParameter(pattern);

  if (hasPack) {
    int requiredNonPack = 0;
    if (auto scope = pattern->functionParameters()) {
      for (auto parameter : views::members(scope) | views::parameters) {
        if (!parameter->isParameterPack() && !parameter->hasDefaultArgument())
          ++requiredNonPack;
      }
    }
    return argCount < requiredNonPack;
  }

  if (argCount < paramCount &&
      argCount < required_parameter_count(pattern, paramCount)) {
    return true;
  }

  if (type->isVariadic()) return false;
  return argCount > paramCount;
}

OverloadResolution::OverloadResolution(TranslationUnit* unit)
    : unit_(unit),
      traits(unit),
      control_(unit->control()),
      arena_(unit->arena()),
      stdconv_(unit) {}

using ReferenceBinding = ImplicitConversionSequence::ReferenceBinding;

auto OverloadResolution::implicitObjectParameterClass(FunctionSymbol* function,
                                                      const Type* objectType,
                                                      ScopeSymbol* lookupScope)
    -> const Type* {
  if (name_cast<ConversionFunctionId>(function->name()))
    return traits.remove_cvref(objectType);
  if (auto nominatingClass = symbol_cast<ClassSymbol>(lookupScope))
    return nominatingClass->type();
  if (auto classSymbol = symbol_cast<ClassSymbol>(function->parent()))
    return classSymbol->type();
  return traits.remove_cvref(objectType);
}

auto OverloadResolution::implicitObjectArgumentConversion(
    FunctionSymbol* function, ExpressionAST* object, ScopeSymbol* lookupScope)
    -> std::expected<ImplicitConversionSequence, std::string> {
  if (!object || !object->type)
    return std::unexpected("no typed object argument");

  auto objectType = traits.remove_reference(object->type);
  const auto objectCv = cv_qualifiers(objectType);

  ImplicitConversionSequence conversion;
  conversion.form = ConversionSequenceForm::kStandard;
  conversion.sourceType = object->type;
  conversion.destinationType = object->type;
  conversion.steps.push_back({ImplicitCastKind::kIdentity, object->type});

  if (!function->isImplicitObjectMemberFunction()) {
    conversion.isStaticMemberObjectParameter = function->isStatic() &&
                                               function->parent() &&
                                               function->parent()->isClass();
    return conversion;
  }

  auto functionType = type_cast<FunctionType>(function->type());
  if (!functionType) return conversion;

  if (address_space(objectType)) {
    if (!traits.is_address_space_generic_member(function))
      return std::unexpected(
          "implicit object argument has an address space qualifier");
    objectType = traits.remove_address_space(objectType);
    conversion.steps.push_back(
        {ImplicitCastKind::kAddressSpaceConversion, objectType});
  }

  const auto functionCv = functionType->cvQualifiers();
  const auto functionRef = functionType->refQualifier();
  if (!is_at_least_as_cv_qualified(functionCv, objectCv)) {
    return std::unexpected(
        std::format("'this' argument has type '{}', but function is not "
                    "marked {}",
                    to_diag_string(objectType),
                    has_const(objectCv) ? "const" : "volatile"));
  }

  const bool objectIsLvalue = object->valueCategory == ValueCategory::kLValue;

  if (functionRef == RefQualifier::kRvalue && objectIsLvalue) {
    return std::unexpected(
        "expects an rvalue for the implicit object argument");
  }

  if (functionRef == RefQualifier::kLvalue && !objectIsLvalue &&
      !(has_const(functionCv) && !has_volatile(functionCv))) {
    return std::unexpected(
        "expects an lvalue for the implicit object argument");
  }

  auto implicitObjectClass =
      implicitObjectParameterClass(function, objectType, lookupScope);

  conversion.binding.kind = objectIsLvalue
                                ? ReferenceBinding::Kind::kDirectToLvalue
                                : ReferenceBinding::Kind::kDirectToXvalue;
  conversion.binding.isDirect = true;
  conversion.binding.referencedType =
      traits.add_cv(implicitObjectClass, functionCv);
  conversion.binding.cv = functionCv;
  conversion.destinationType =
      control_->getLvalueReferenceType(conversion.binding.referencedType);
  conversion.binding.isRvalueRef = functionRef == RefQualifier::kRvalue;
  conversion.binding.isUnqualifiedImplicitObjectParameter =
      functionRef == RefQualifier::kNone;

  if (stdconv_.classAdjustment(objectType, implicitObjectClass) ==
      ClassAdjustment::kDerivedToBase) {
    conversion.steps.push_back({ImplicitCastKind::kDerivedToBaseConversion,
                                conversion.binding.referencedType});
  }

  return conversion;
}

auto nonObjectParameterTypes(FunctionSymbol* function)
    -> std::span<const Type* const> {
  auto functionType = type_cast<FunctionType>(function->type());
  if (!functionType) return {};
  std::span<const Type* const> parameterTypes{functionType->parameterTypes()};
  if (function->hasExplicitObjectParameter() && !parameterTypes.empty())
    parameterTypes = parameterTypes.subspan(1);
  return parameterTypes;
}

auto haveSameParameterTypes(FunctionSymbol* lhs, FunctionSymbol* rhs) -> bool {
  auto lhsType = type_cast<FunctionType>(lhs->type());
  auto rhsType = type_cast<FunctionType>(rhs->type());
  if (!lhsType || !rhsType) return false;
  if (lhsType->isVariadic() != rhsType->isVariadic()) return false;
  return std::ranges::equal(nonObjectParameterTypes(lhs),
                            nonObjectParameterTypes(rhs));
}

namespace {

[[nodiscard]] auto isInheritedConstructorCandidate(const Candidate& candidate)
    -> bool {
  if (candidate.deduction.fromInheritedConstructor) return true;
  return candidate.symbol &&
         candidate.symbol->inheritedConstructorOrigin() != nullptr;
}

}  // namespace

auto OverloadResolution::haveSameParametersForArguments(const Candidate& lhs,
                                                        const Candidate& rhs)
    -> bool {
  if (!lhs.symbol || !rhs.symbol) return false;
  auto lhsType = type_cast<FunctionType>(lhs.symbol->type());
  auto rhsType = type_cast<FunctionType>(rhs.symbol->type());
  if (!lhsType || !rhsType) return false;
  auto lhsParameters = nonObjectParameterTypes(lhs.symbol);
  auto rhsParameters = nonObjectParameterTypes(rhs.symbol);
  for (std::size_t index = 0; index < lhs.conversions.size(); ++index) {
    const auto lhsEllipsis = index >= lhsParameters.size();
    const auto rhsEllipsis = index >= rhsParameters.size();
    if (lhsEllipsis != rhsEllipsis) return false;
    if (lhsEllipsis) continue;
    if (!traits.is_same(lhsParameters[index], rhsParameters[index]))
      return false;
  }
  return true;
}

auto OverloadResolution::compareInheritedConstructors(const Candidate& lhs,
                                                      const Candidate& rhs)
    -> int {
  const auto lhsInherited = isInheritedConstructorCandidate(lhs);
  if (lhsInherited == isInheritedConstructorCandidate(rhs)) return 0;
  if (!haveSameParametersForArguments(lhs, rhs)) return 0;
  return lhsInherited ? -1 : 1;
}

auto compareDeductionCandidates(const DeductionCandidateInfo& lhs,
                                const DeductionCandidateInfo& rhs) -> int {
  if (lhs.fromDeductionGuide != rhs.fromDeductionGuide)
    return lhs.fromDeductionGuide ? 1 : -1;

  if (lhs.isCopyDeductionCandidate != rhs.isCopyDeductionCandidate)
    return lhs.isCopyDeductionCandidate ? 1 : -1;

  if (lhs.fromConstructorTemplate != rhs.fromConstructorTemplate)
    return lhs.fromConstructorTemplate ? -1 : 1;

  return 0;
}

auto OverloadResolution::selectBestViableFunction(
    std::vector<Candidate>& candidates, bool preferNonTemplate)
    -> OverloadResult {
  if (candidates.empty()) return {};

  std::vector<Candidate*> best;
  best.push_back(&candidates[0]);

  for (size_t i = 1; i < candidates.size(); ++i) {
    auto& curr = candidates[i];
    auto& ref = *best[0];

    bool currBetter = false;
    bool refBetter = false;

    if (curr.objectConversion && ref.objectConversion) {
      if (curr.objectConversion->isBetterThan(*ref.objectConversion, traits))
        currBetter = true;
      if (ref.objectConversion->isBetterThan(*curr.objectConversion, traits))
        refBetter = true;
    }

    auto n = std::min(curr.conversions.size(), ref.conversions.size());
    for (size_t j = 0; j < n; ++j) {
      if (curr.conversions[j].isBetterThan(ref.conversions[j], traits))
        currBetter = true;
      if (ref.conversions[j].isBetterThan(curr.conversions[j], traits))
        refBetter = true;
    }

    if (currBetter == refBetter && curr.resultConversion &&
        ref.resultConversion) {
      currBetter =
          curr.resultConversion->isBetterThan(*ref.resultConversion, traits);
      refBetter =
          ref.resultConversion->isBetterThan(*curr.resultConversion, traits);
    }

    if (currBetter && !refBetter) {
      best.clear();
      best.push_back(&curr);
    } else if (refBetter && !currBetter) {
    } else if (int order = compareCandidateOrdering(
                   unit_, curr.symbol, curr.fromTemplate, ref.symbol,
                   ref.fromTemplate, preferNonTemplate,
                   PartialOrderingContext::call(callArgumentCount(curr)));
               order != 0) {
      if (order > 0) {
        best.clear();
        best.push_back(&curr);
      }
    } else if (int order = compareInheritedConstructors(curr, ref);
               order != 0) {
      if (order > 0) {
        best.clear();
        best.push_back(&curr);
      }
    } else if (int order =
                   compareDeductionCandidates(curr.deduction, ref.deduction);
               order != 0) {
      if (order > 0) {
        best.clear();
        best.push_back(&curr);
      }
    } else {
      best.push_back(&curr);
    }
  }

  if (best.empty()) return {};
  if (best.size() > 1) return {best[0], true};

  return {best[0], false};
}

auto isExcludedInheritedConstructor(TypeTraits& traits,
                                    FunctionSymbol* constructor,
                                    ClassSymbol* classSymbol, int argCount)
    -> bool {
  if (argCount != 1) return false;

  auto origin = constructor->inheritedConstructorOrigin();
  if (!origin) return false;

  return classSymbol->excludesInheritedConstructorForOneArgument(origin);
}

auto OverloadResolution::resolveConstructor(
    ClassSymbol* classSymbol, const std::vector<ExpressionAST*>& args,
    InitializationKind initializationKind) -> ConstructorResult {
  return resolveConstructor(classSymbol, args, initializationKind, false);
}

auto OverloadResolution::hasDefaultConstructor(ClassSymbol* classSymbol)
    -> bool {
  return bool(resolveConstructor(classSymbol, {},
                                 InitializationKind::kDirectInitialization));
}

auto OverloadResolution::selectListConstructor(
    ClassSymbol* classSymbol, BracedInitListAST* bracedInitList,
    const std::vector<ExpressionAST*>& elements,
    InitializationKind initializationKind) -> ConstructorResult {
  const auto listInitializationKind = asListInitialization(initializationKind);

  const bool emptyListSelectsDefaultConstructor =
      elements.empty() && hasDefaultConstructor(classSymbol);

  if (!emptyListSelectsDefaultConstructor) {
    std::vector<ExpressionAST*> wholeList = {bracedInitList};
    auto result = resolveConstructor(classSymbol, wholeList,
                                     listInitializationKind, true);
    if (result.best) {
      result.fromInitializerListConstructor = true;
      return result;
    }
  }

  if (auto element = sameClassPrvalueElement(classSymbol, elements)) {
    ConstructorResult result;
    result.initializingElement = element;
    return result;
  }

  return resolveConstructor(classSymbol, elements, listInitializationKind,
                            false);
}

auto OverloadResolution::sameClassPrvalueElement(
    ClassSymbol* classSymbol, const std::vector<ExpressionAST*>& elements)
    -> ExpressionAST* {
  if (elements.size() != 1) return nullptr;
  auto element = elements.front();
  if (!element || !element->type || !is_prvalue(element)) return nullptr;
  if (ast_cast<DesignatedInitializerClauseAST>(element)) return nullptr;
  if (!traits.is_same(traits.remove_cv(element->type), classSymbol->type()))
    return nullptr;
  return element;
}

auto OverloadResolution::resolveConstructor(
    ClassSymbol* classSymbol, const std::vector<ExpressionAST*>& args,
    InitializationKind initializationKind, bool initializerListConstructorsOnly)
    -> ConstructorResult {
  ConstructorResult result;

  auto argCount = static_cast<int>(args.size());

  const bool excludesExplicitConstructors =
      initializationKind == InitializationKind::kCopyInitialization;

  const auto constructors = classSymbol->constructors();

  auto reject = [&](FunctionSymbol* ctor, CandidateRejection reason) {
    result.rejected.push_back({ctor, std::move(reason)});
  };

  auto rejectArity = [&](FunctionSymbol* ctor, int paramCount) {
    reject(ctor, ArgumentCountMismatch{paramCount, argCount});
  };

  auto bindsReferenceToInitializedClass = [&](const Type* parameterType) {
    auto referencedType = traits.remove_reference(parameterType);
    if (referencedType == parameterType) return false;
    return traits.is_same(traits.remove_cv(referencedType),
                          classSymbol->type());
  };

  const bool singleNestedBracedElement =
      isListInitialization(initializationKind) &&
      !initializerListConstructorsOnly && args.size() == 1 &&
      ast_cast<BracedInitListAST>(args.front()) != nullptr;

  const FirstArgumentConversion firstArgumentConversion{
      .context = excludesExplicitConstructors ? ConversionContext::kStandardOnly
                                              : ConversionContext::kImplicit,
      .nestedListClassType =
          singleNestedBracedElement ? classSymbol->type() : nullptr,
  };

  auto isInitializerListConstructor = [&](FunctionSymbol* ctor) {
    if (!is_callable_with_one_argument(ctor)) return false;
    auto type = type_cast<FunctionType>(ctor->type());
    return traits.initializer_list_element_type(
               type->parameterTypes().front()) != nullptr;
  };

  for (auto ctor : constructors) {
    if (ctor->canonical() != ctor) continue;
    if (ctor->isSpecialization()) continue;
    if (auto origin = ctor->inheritedConstructorOrigin();
        origin && origin->isSpecialization())
      continue;
    if (excludesExplicitConstructors && ctor->isExplicit()) continue;
    if (initializerListConstructorsOnly &&
        !isInitializerListConstructor(ctor)) {
      continue;
    }

    const bool templateCandidate =
        ctor->templateDeclaration() != nullptr && !ctor->isSpecialization();
    List<TemplateArgumentAST*>* deducedArgsForCandidate = nullptr;

    if (templateCandidate) {
      if (templateCandidateArityRejects(ctor, argCount)) {
        auto templateType = type_cast<FunctionType>(ctor->type());
        rejectArity(
            ctor, templateType
                      ? static_cast<int>(templateType->parameterTypes().size())
                      : argCount);
        continue;
      }

      const auto loc = args.empty() ? classSymbol->location()
                                    : args.front()->firstSourceLocation();

      auto deduced =
          deduceTemplateCandidate(ctor, args, loc, firstArgumentConversion);
      if (!deduced) {
        reject(ctor, std::move(deduced.error()));
        continue;
      }

      ctor = deduced->specialization;
      deducedArgsForCandidate = deduced->templateArguments;

      if (excludesExplicitConstructors) {
        if (ctor->isExplicit()) continue;
      }
    }

    auto type = type_cast<FunctionType>(ctor->type());
    if (!type) continue;

    auto paramCount = static_cast<int>(type->parameterTypes().size());
    if (argCount > paramCount && !type->isVariadic()) {
      rejectArity(ctor, paramCount);
      continue;
    }
    if (argCount < paramCount) {
      if (argCount < required_parameter_count(ctor, paramCount)) {
        rejectArity(ctor, paramCount);
        continue;
      }
    }

    if (ASTRewriter::evaluateAssociatedConstraints(unit_, ctor) == false) {
      reject(ctor, "constraints not satisfied");
      continue;
    }

    if (auto owner = symbol_cast<ClassSymbol>(ctor->parent());
        owner && owner->resolvedDefinition() != classSymbol) {
      Binder binder{unit_};
      binder.setReportErrors(!unit_->diagnosticsClient()->isSfinae());
      auto thunk = binder.inheritedConstructorFor(classSymbol, ctor);
      if (!thunk) continue;
      ctor = thunk;
      type = type_cast<FunctionType>(ctor->type());
      if (!type) continue;
    }

    if (isExcludedInheritedConstructor(traits, ctor, classSymbol, argCount)) {
      reject(ctor, "inherited constructor is excluded by a derived signature");
      continue;
    }

    Candidate cand{ctor};
    cand.viable = true;
    cand.fromTemplate = templateCandidate;
    cand.deducedTemplateArgs = deducedArgsForCandidate;

    auto paramIt = type->parameterTypes().begin();
    auto paramEnd = type->parameterTypes().end();
    for (size_t i = 0; i < args.size() && paramIt != paramEnd; ++i, ++paramIt) {
      const auto admitsExplicitConversionFunctions =
          i == 0 && args.size() == 1 &&
          isDirectInitialization(initializationKind) &&
          bindsReferenceToInitializedClass(*paramIt);

      auto conv = stdconv_.parameterConversionSequence(
          ctor, args[i], *paramIt,
          admitsExplicitConversionFunctions
              ? InitializationKind::kDirectInitialization
              : InitializationKind::kCopyInitialization,
          i == 0 ? firstArgumentConversion.contextFor(traits, *paramIt)
                 : ConversionContext::kImplicit);
      if (!conv) {
        cand.viable = false;
        reject(ctor, failedArgumentConversion(args[i], *paramIt, i));
        break;
      }
      cand.conversions.push_back(std::move(conv));
    }

    if (cand.viable && type->isVariadic()) {
      for (int i = paramCount; i < argCount; ++i) {
        ImplicitConversionSequence ellipsisConv;
        ellipsisConv.form = ConversionSequenceForm::kEllipsis;
        cand.conversions.push_back(ellipsisConv);
      }
    }

    if (!cand.viable) continue;
    if (unit_->typeTraits().is_excluded_defaulted_move_member(ctor)) continue;

    result.candidates.push_back(std::move(cand));
  }

  auto [bestPtr, ambiguous] =
      selectBestViableFunction(result.candidates, /*preferNonTemplate=*/true);
  result.best = bestPtr;
  result.ambiguous = ambiguous;

  if (!result.best) {
    result.failure = ConstructorSelectionFailure::kNoViableConstructor;
  } else if (ambiguous) {
    result.failure = ConstructorSelectionFailure::kAmbiguous;
  } else if (initializationKind ==
                 InitializationKind::kCopyListInitialization &&
             result.best->symbol->isExplicit()) {
    result.failure = ConstructorSelectionFailure::kExplicitInCopyInitialization;
  }

  return result;
}

auto OverloadResolution::computeImplicitConversionSequence(
    ExpressionAST* expr, const Type* targetType, FunctionSymbol* function)
    -> ImplicitConversionSequence {
  return stdconv_.parameterConversionSequence(function, expr, targetType);
}

void OverloadResolution::applyImplicitConversion(
    const ImplicitConversionSequence& sequence, ExpressionAST*& expr) {
  stdconv_.applyConversionSequence(sequence, expr);
}

auto OverloadResolution::findCandidates(ScopeSymbol* scope,
                                        const Name* name) const
    -> FoundCandidates {
  FoundCandidates result;

  if (!scope || !name) return result;

  auto symbol = qualifiedLookup(scope, name);
  if (!symbol) return result;

  result.lookupScope = symbol->parent();
  addLookupCandidates(result.functions, symbol);
  return result;
}

auto OverloadResolution::buildCallCandidate(
    FunctionSymbol* function, const FunctionType* type,
    std::span<ExpressionAST* const> args,
    std::vector<RejectedCandidate>* rejected) -> std::optional<Candidate> {
  const auto argCount = static_cast<int>(args.size());
  const auto paramCount = static_cast<int>(type->parameterTypes().size());

  auto reject = [&](CandidateRejection reason) {
    if (rejected) rejected->push_back({function, std::move(reason)});
  };

  auto rejectArity = [&] {
    reject(ArgumentCountMismatch{paramCount, argCount});
  };

  if (argCount > paramCount && !type->isVariadic()) {
    rejectArity();
    return std::nullopt;
  }

  if (argCount < paramCount &&
      argCount < required_parameter_count(function, paramCount)) {
    rejectArity();
    return std::nullopt;
  }

  if (ASTRewriter::evaluateAssociatedConstraints(unit_, function) == false) {
    reject("constraints not satisfied");
    return std::nullopt;
  }

  Candidate cand{function};
  cand.viable = true;

  auto paramIt = type->parameterTypes().begin();
  auto paramEnd = type->parameterTypes().end();
  for (int i = 0; i < argCount && paramIt != paramEnd; ++i, ++paramIt) {
    auto conv = computeImplicitConversionSequence(args[i], *paramIt, function);
    if (!conv) {
      reject(failedArgumentConversion(args[i], *paramIt,
                                      static_cast<std::size_t>(i)));
      return std::nullopt;
    }
    cand.conversions.push_back(std::move(conv));
  }

  if (type->isVariadic()) {
    for (int i = paramCount; i < argCount; ++i) {
      ImplicitConversionSequence ellipsisConv;
      ellipsisConv.form = ConversionSequenceForm::kEllipsis;
      cand.conversions.push_back(ellipsisConv);
    }
  }

  if (!enableIfConditionsSatisfied(cand, args)) {
    reject("enable_if condition is not satisfied");
    return std::nullopt;
  }

  if (unit_->typeTraits().is_excluded_defaulted_move_member(function))
    return std::nullopt;

  return cand;
}

auto OverloadResolution::enableIfConditionsSatisfied(
    const Candidate& candidate, std::span<ExpressionAST* const> arguments)
    -> bool {
  auto function = candidate.symbol;
  if (function->enableIfConditions().empty()) return true;
  std::vector<ExpressionAST*> converted(arguments.begin(), arguments.end());
  for (std::size_t index = 0; index < candidate.conversions.size(); ++index)
    applyImplicitConversion(candidate.conversions[index], converted[index]);
  ASTInterpreter interpreter{unit_};
  for (auto condition : function->enableIfConditions()) {
    auto value =
        interpreter.evaluateWithParameters(function, converted, condition);
    if (!value || interpreter.toBool(*value) != true) return false;
  }
  return true;
}

auto OverloadResolution::buildCallCandidate(
    FunctionSymbol* pattern, std::span<ExpressionAST* const> args,
    SourceLocation location) -> std::optional<Candidate> {
  auto function = pattern;
  List<TemplateArgumentAST*>* deducedArgs = nullptr;
  if (pattern->isTemplatePattern()) {
    if (templateCandidateArityRejects(pattern, args.size()))
      return std::nullopt;
    auto deduced = deduceTemplateCandidate(pattern, args, location);
    if (!deduced) return std::nullopt;
    function = deduced->specialization;
    deducedArgs = deduced->templateArguments;
  }
  auto type = type_cast<FunctionType>(function->type());
  if (!type) return std::nullopt;
  auto candidate = buildCallCandidate(function, type, args);
  if (!candidate) return std::nullopt;
  candidate->fromTemplate = pattern->isTemplatePattern();
  candidate->deducedTemplateArgs = deducedArgs;
  return candidate;
}

auto OverloadResolution::deduceTemplateCandidate(
    FunctionSymbol* pattern, std::span<ExpressionAST* const> args,
    SourceLocation location, FirstArgumentConversion firstArgumentConversion)
    -> std::expected<DeducedCandidate, CandidateRejection> {
  List<ExpressionAST*>* expressionList = nullptr;
  auto tail = &expressionList;
  for (auto arg : args) {
    *tail = make_list_node(arena_, arg);
    tail = &(*tail)->next;
  }

  TemplateArgumentDeduction deduction(unit_);
  auto deducedArgs =
      deduction.deduce(pattern, expressionList, {}, firstArgumentConversion);
  if (!deducedArgs.has_value())
    return std::unexpected(deductionFailureRejection(
        deduction.failure(), "substitution failed for the deduced arguments"));

  auto specialization = ASTRewriter::instantiateOverloadCandidate(
      unit_, *deducedArgs, pattern, location, /*argsComplete=*/true);
  if (!specialization)
    return std::unexpected(CandidateRejection{
        std::string{"substitution failed for the deduced arguments"}});

  return DeducedCandidate{specialization, *deducedArgs};
}

auto OverloadResolution::collectCandidates(Symbol* symbol) const
    -> std::vector<FunctionSymbol*> {
  auto functions = views::each_function(symbol);
  return {functions.begin(), functions.end()};
}

auto OverloadResolution::enumerationTypesOf(const Type* type)
    -> std::vector<const Type*> {
  if (traits.is_enum(type)) return {type};

  std::vector<const Type*> types;
  auto classType = type_cast<ClassType>(type);
  if (!classType) return types;

  auto classSymbol = classType->definition();
  traits.require_complete_class(classSymbol);
  for (auto function : classSymbol->visibleConversionFunctions()) {
    if (function->isExplicit()) continue;
    auto functionType = type_cast<FunctionType>(function->type());
    if (!functionType) continue;
    auto result = traits.remove_cvref(functionType->returnType());
    if (!traits.is_enum(result)) continue;
    if (std::ranges::find(types, result) == types.end())
      types.push_back(result);
  }
  return types;
}

auto OverloadResolution::commonEnumerationType(const Type* left,
                                               const Type* right)
    -> const Type* {
  auto rightTypes = enumerationTypesOf(right);
  for (auto candidate : enumerationTypesOf(left)) {
    for (auto other : rightTypes) {
      if (traits.is_same(candidate, other)) return candidate;
    }
  }
  return nullptr;
}

auto OverloadResolution::builtinBinaryOperatorParameterTypes(
    TokenKind op, const Type* leftType, const Type* rightType)
    -> std::vector<const Type*> {
  if (!leftType || !rightType) return {};

  const auto isComparison = [op] {
    switch (op) {
      case TokenKind::T_EQUAL_EQUAL:
      case TokenKind::T_EXCLAIM_EQUAL:
      case TokenKind::T_LESS:
      case TokenKind::T_LESS_EQUAL:
      case TokenKind::T_GREATER:
      case TokenKind::T_GREATER_EQUAL:
      case TokenKind::T_LESS_EQUAL_GREATER:
        return true;
      default:
        return false;
    }
  }();

  const auto isArithmetic = [op] {
    switch (op) {
      case TokenKind::T_PLUS:
      case TokenKind::T_MINUS:
      case TokenKind::T_STAR:
      case TokenKind::T_SLASH:
      case TokenKind::T_PERCENT:
      case TokenKind::T_AMP:
      case TokenKind::T_BAR:
      case TokenKind::T_CARET:
        return true;
      default:
        return false;
    }
  }();

  if (!isComparison && !isArithmetic) return {};

  auto left = traits.remove_cvref(leftType);
  auto right = traits.remove_cvref(rightType);

  if (isComparison) {
    auto leftTypes = builtinPointerOperandTypes(left, false);
    auto rightTypes = builtinPointerOperandTypes(right, false);
    auto types = leftTypes;
    for (auto pointer : rightTypes) {
      if (!std::ranges::contains(types, pointer)) types.push_back(pointer);
    }
    for (auto lhs : leftTypes) {
      for (auto rhs : rightTypes) {
        auto composite = stdconv_.compositePointerType(lhs, rhs);
        if (composite && !std::ranges::contains(types, composite))
          types.push_back(composite);
      }
    }
    if (op == TokenKind::T_LESS_EQUAL_GREATER) {
      std::erase_if(types, [&](const Type* pointer) {
        return !traits.is_object_pointer(pointer);
      });
    }
    if (auto enumeration = commonEnumerationType(left, right))
      types.push_back(enumeration);
    if (!types.empty()) return types;
  }

  if (!traits.is_arithmetic_or_unscoped_enum(left) ||
      !traits.is_arithmetic_or_unscoped_enum(right))
    return {};

  if (auto common = stdconv_.commonArithmeticType(left, right)) return {common};
  return {};
}

auto OverloadResolution::builtinUnaryOperatorParameterTypes(
    TokenKind op, const Type* operandType) -> std::vector<const Type*> {
  switch (op) {
    case TokenKind::T_EXCLAIM:
      return {control_->getBoolType()};
    case TokenKind::T_STAR:
    case TokenKind::T_PLUS:
    case TokenKind::T_MINUS:
    case TokenKind::T_TILDE:
    case TokenKind::T_PLUS_PLUS:
    case TokenKind::T_MINUS_MINUS:
      break;
    default:
      return {};
  }

  std::vector<const Type*> types;
  auto classType = type_cast<ClassType>(traits.remove_cvref(operandType));
  if (!classType) return types;
  auto classSymbol = classType->definition();
  traits.require_complete_class(classSymbol);
  const auto modifies =
      op == TokenKind::T_PLUS_PLUS || op == TokenKind::T_MINUS_MINUS;

  for (auto function : classSymbol->visibleConversionFunctions()) {
    if (function->isExplicit()) continue;
    auto functionType = type_cast<FunctionType>(function->type());
    if (!functionType) continue;
    auto result = functionType->returnType();
    auto type = traits.remove_cvref(result);
    if (!traits.is_pointer(type)) continue;
    if (op == TokenKind::T_MINUS || op == TokenKind::T_TILDE) continue;
    auto pointee = traits.remove_pointer(type);
    if (op == TokenKind::T_STAR && traits.is_void(pointee)) continue;
    if (modifies) {
      if (!traits.is_object(pointee)) continue;
      if (!traits.is_lvalue_reference(result)) continue;
      if (traits.is_const(traits.remove_reference(result))) continue;
      type = result;
    }
    if (std::ranges::find(types, type) == types.end()) types.push_back(type);
  }

  if (op == TokenKind::T_STAR) return types;

  for (auto type : traits.arithmetic_types()) {
    if (traits.is_same(type, control_->getBoolType())) continue;
    if (modifies) {
      types.push_back(traits.add_lvalue_reference(type));
      types.push_back(traits.add_lvalue_reference(traits.add_volatile(type)));
      continue;
    }
    if (op == TokenKind::T_TILDE && !traits.is_integral(type)) continue;
    if (traits.is_integral(type) && traits.promoted_integer_type(type) != type)
      continue;
    types.push_back(type);
  }
  return types;
}

namespace {

[[nodiscard]] auto hasMatchingNonMemberCandidate(
    TypeTraits& traits, const std::vector<BinaryOperatorCandidate>& candidates,
    std::span<const Type* const> builtinParams) -> bool {
  for (const auto& entry : candidates) {
    auto symbol = entry.symbol;
    if (!symbol || symbol->isImplicitObjectMemberFunction()) continue;
    if (symbol->isTemplatePattern() || symbol->isSpecialization()) continue;
    auto funcType = type_cast<FunctionType>(symbol->type());
    if (!funcType) continue;
    const auto& params = funcType->parameterTypes();
    if (params.size() != builtinParams.size()) continue;
    bool matched = true;
    for (std::size_t i = 0; i < params.size(); ++i) {
      const auto paramIndex =
          (entry.reversed && params.size() == 2) ? 1 - i : i;
      if (!traits.is_same(traits.remove_cv(params[paramIndex]),
                          traits.remove_cv(builtinParams[i]))) {
        matched = false;
        break;
      }
    }
    if (matched) return true;
  }
  return false;
}

}  // namespace

auto OverloadResolution::resolveBinaryOperator(
    TokenKind op, const std::vector<BinaryOperatorCandidate>& candidates,
    const Type* leftType, const Type* rightType, bool* ambiguous,
    ExpressionAST* leftExpr, ExpressionAST* rightExpr,
    BuiltinOperatorConversions* builtinConversions) -> FunctionSymbol* {
  if (builtinConversions) *builtinConversions = {};
  if (ambiguous) *ambiguous = false;

  struct ViableCandidate {
    FunctionSymbol* symbol;
    ImplicitConversionSequence left;
    std::optional<ImplicitConversionSequence> right;
    List<TemplateArgumentAST*>* deducedTemplateArgs = nullptr;
    bool rewritten = false;
    bool reversed = false;
  };

  auto remove_cvref = [&](const Type* type) {
    if (!type) return type;
    return traits.remove_cvref(type);
  };

  auto candidateBetterThan = [&](const ViableCandidate& lhs,
                                 const ViableCandidate& rhs) -> bool {
    bool lhsBetter = false;

    if (lhs.left.isBetterThan(rhs.left, traits)) {
      lhsBetter = true;
    } else if (rhs.left.isBetterThan(lhs.left, traits)) {
      return false;
    }

    if (lhs.right.has_value() != rhs.right.has_value()) return false;

    if (lhs.right) {
      if (lhs.right->isBetterThan(*rhs.right, traits)) {
        lhsBetter = true;
      } else if (rhs.right->isBetterThan(*lhs.right, traits)) {
        return false;
      }
    }

    if (lhsBetter) return true;
    if (lhs.rewritten != rhs.rewritten) return !lhs.rewritten;
    if (lhs.rewritten && lhs.reversed != rhs.reversed) return !lhs.reversed;
    return false;
  };

  std::vector<ViableCandidate> viable;

  const auto operandsHaveClassType =
      hasClassOperand(traits, leftType, rightType);

  for (auto operatorCandidate : candidates) {
    auto candidate = operatorCandidate.symbol;
    auto candidateLeftType = operatorCandidate.reversed ? rightType : leftType;
    auto candidateRightType = operatorCandidate.reversed ? leftType : rightType;
    auto candidateLeftExpr = operatorCandidate.reversed ? rightExpr : leftExpr;
    auto candidateRightExpr = operatorCandidate.reversed ? leftExpr : rightExpr;

    if (!candidateLeftExpr) continue;
    if (candidateRightType && !candidateRightExpr) continue;

    bool isMember = candidate->isImplicitObjectMemberFunction();
    List<TemplateArgumentAST*>* deducedArgsForCandidate = nullptr;

    if (candidate->isTemplatePattern()) {
      int operandCount = rightExpr ? (isMember ? 1 : 2) : (isMember ? 0 : 1);
      if (templateCandidateArityRejects(candidate, operandCount)) continue;

      std::vector<ExpressionAST*> arguments;
      if (!isMember) arguments.push_back(candidateLeftExpr);
      if (candidateRightExpr) arguments.push_back(candidateRightExpr);

      auto deduced = deduceTemplateCandidate(
          candidate, arguments, candidateLeftExpr->firstSourceLocation());
      if (!deduced) continue;

      candidate = deduced->specialization;
      deducedArgsForCandidate = deduced->templateArguments;
    }

    bool alreadyViable = false;
    for (const auto& v : viable) {
      if (v.symbol == candidate && v.rewritten == operatorCandidate.rewritten &&
          v.reversed == operatorCandidate.reversed) {
        alreadyViable = true;
        break;
      }
    }
    if (alreadyViable) continue;

    auto funcType = type_cast<FunctionType>(candidate->type());
    if (!funcType) continue;

    if (ASTRewriter::evaluateAssociatedConstraints(unit_, candidate) == false)
      continue;

    auto params = funcType->parameterTypes();

    const bool isFilteredByEnumerationOperands =
        !isMember && !operandsHaveClassType;
    if (isFilteredByEnumerationOperands &&
        !acceptsEnumerationOperands(traits, params, candidateLeftType,
                                    candidateRightType))
      continue;

    ImplicitConversionSequence left;
    std::optional<ImplicitConversionSequence> right;

    if (candidateRightExpr) {
      if (isMember) {
        if (params.size() != 1) continue;
        auto classType =
            type_cast<ClassType>(remove_cvref(candidate->parent()->type()));
        if (!classType ||
            !traits.is_base_of(classType, remove_cvref(candidateLeftType))) {
          continue;
        }
        auto objectConversion = implicitObjectArgumentConversion(
            candidate, candidateLeftExpr, operatorCandidate.lookupScope);
        if (!objectConversion) continue;
        left = *objectConversion;
        right = stdconv_.parameterConversionSequence(
            candidate, candidateRightExpr, params[0]);
      } else {
        if (params.size() != 2) continue;
        left = stdconv_.computeConversionSequence(candidateLeftExpr, params[0]);
        if (!left) continue;
        right =
            stdconv_.computeConversionSequence(candidateRightExpr, params[1]);
      }
    } else {
      if (isMember) {
        if (!params.empty()) continue;
        auto classType =
            type_cast<ClassType>(remove_cvref(candidate->parent()->type()));
        if (!classType ||
            !traits.is_base_of(classType, remove_cvref(candidateLeftType))) {
          continue;
        }
        auto objectConversion = implicitObjectArgumentConversion(
            candidate, candidateLeftExpr, operatorCandidate.lookupScope);
        if (!objectConversion) continue;
        left = *objectConversion;
      } else {
        if (params.size() != 1) continue;
        left = stdconv_.computeConversionSequence(candidateLeftExpr, params[0]);
      }
    }

    if (!left) continue;
    if (candidateRightExpr && (!right || !*right)) continue;
    if (unit_->typeTraits().is_excluded_defaulted_move_member(candidate))
      continue;

    if (operatorCandidate.reversed && right) std::swap(left, *right);
    viable.push_back({candidate, left, right, deducedArgsForCandidate,
                      operatorCandidate.rewritten, operatorCandidate.reversed});
  }

  if (!rightExpr && leftExpr) {
    for (auto parameterType :
         builtinUnaryOperatorParameterTypes(op, leftType)) {
      const Type* builtinParams[] = {parameterType};
      if (hasMatchingNonMemberCandidate(traits, candidates, builtinParams))
        continue;
      auto initializationKind = InitializationKind::kCopyInitialization;
      if (op == TokenKind::T_EXCLAIM)
        initializationKind = InitializationKind::kDirectInitialization;
      auto conversion = stdconv_.computeConversionSequence(
          leftExpr, parameterType, initializationKind);
      if (conversion) viable.push_back({nullptr, conversion, std::nullopt});
    }
  }

  if (rightExpr) {
    auto parameters =
        builtinBinaryOperatorParameterTypes(op, leftType, rightType);
    for (auto parameterType : parameters) {
      const Type* builtinParams[] = {parameterType, parameterType};
      if (!hasMatchingNonMemberCandidate(traits, candidates, builtinParams)) {
        auto left = stdconv_.computeConversionSequence(leftExpr, parameterType);
        auto right =
            stdconv_.computeConversionSequence(rightExpr, parameterType);
        if (left && right)
          viable.push_back({nullptr, left, right, nullptr, false, false});
      }
    }

    const auto admitsArithmeticOperand = [&](const Type* operand) {
      return traits.is_class_or_union(operand) ||
             traits.is_arithmetic_or_unscoped_enum(operand);
    };
    if (std::ranges::any_of(parameters,
                            [&](const Type* parameter) {
                              return traits.is_pointer(parameter);
                            }) &&
        admitsArithmeticOperand(leftType) &&
        admitsArithmeticOperand(rightType)) {
      struct ArithmeticConversion {
        const Type* type;
        ImplicitConversionSequence conversion;
      };
      std::pmr::vector<ArithmeticConversion> left{control_->scratchMemory()};
      std::pmr::vector<ArithmeticConversion> right{control_->scratchMemory()};
      const auto isThreeWay = op == TokenKind::T_LESS_EQUAL_GREATER;
      for (auto type : traits.arithmetic_types()) {
        if (!isThreeWay && traits.is_integral(type) &&
            traits.promoted_integer_type(type) != type)
          continue;
        if (auto conversion =
                stdconv_.computeConversionSequence(leftExpr, type))
          left.push_back({type, std::move(conversion)});
        if (auto conversion =
                stdconv_.computeConversionSequence(rightExpr, type))
          right.push_back({type, std::move(conversion)});
      }
      for (const auto& lhs : left) {
        for (const auto& rhs : right) {
          if (isThreeWay && lhs.type != rhs.type &&
              (!traits.is_floating_point(lhs.type) ||
               !traits.is_floating_point(rhs.type)))
            continue;
          const Type* builtinParams[] = {lhs.type, rhs.type};
          if (!hasMatchingNonMemberCandidate(traits, candidates, builtinParams))
            viable.push_back({nullptr, lhs.conversion, rhs.conversion});
        }
      }
    }
  }

  if (viable.empty()) return nullptr;

  auto best = &viable[0];
  bool foundEquivalent = false;

  for (size_t i = 1; i < viable.size(); ++i) {
    if (candidateBetterThan(viable[i], *best)) {
      best = &viable[i];
      foundEquivalent = false;
      continue;
    }

    if (candidateBetterThan(*best, viable[i])) {
      continue;
    }

    if (!viable[i].symbol || !best->symbol) {
      const bool candidateIsTemplate =
          viable[i].symbol && viable[i].symbol->isSpecialization();
      const bool bestIsTemplate =
          best->symbol && best->symbol->isSpecialization();
      if (!candidateIsTemplate && bestIsTemplate) {
        best = &viable[i];
        foundEquivalent = false;
        continue;
      }
      if (candidateIsTemplate && !bestIsTemplate) continue;
      foundEquivalent = true;
      continue;
    }

    auto order = compareCandidateOrdering(
        unit_, viable[i].symbol, viable[i].symbol->isSpecialization(),
        best->symbol, best->symbol->isSpecialization(),
        /*preferNonTemplate=*/true,
        PartialOrderingContext::call(rightExpr ? 2 : 1, viable[i].reversed,
                                     best->reversed));
    if (order > 0) {
      best = &viable[i];
      foundEquivalent = false;
      continue;
    }
    if (order < 0) continue;

    foundEquivalent = true;
  }

  if (foundEquivalent) {
    if (ambiguous) *ambiguous = true;
    return nullptr;
  }

  if (!best->symbol) {
    if (best->left.form == ConversionSequenceForm::kAmbiguous ||
        (best->right &&
         best->right->form == ConversionSequenceForm::kAmbiguous)) {
      if (ambiguous) *ambiguous = true;
      return nullptr;
    }
    if (builtinConversions) {
      builtinConversions->left = std::move(best->left);
      if (best->right) builtinConversions->right = std::move(*best->right);
    }
    return nullptr;
  }

  ASTRewriter::instantiateSelectedSpecializationDefinition(
      unit_, best->symbol, best->deducedTemplateArgs);
  lastOperatorRewritten_ = best->rewritten;
  lastOperatorReversed_ = best->reversed;
  return best->symbol;
}

auto OverloadResolution::isRewriteTarget(FunctionSymbol* equalityOperator,
                                         const Type* firstOperandType) -> bool {
  if (!equalityOperator) return false;

  auto equalityType = type_cast<FunctionType>(equalityOperator->type());
  if (!equalityType) return false;

  ScopeSymbol* searchScope = nullptr;

  if (equalityOperator->parent() && equalityOperator->parent()->isClass()) {
    auto classType =
        type_cast<ClassType>(traits.remove_cvref(firstOperandType));
    searchScope = classType ? classType->symbol() : nullptr;
  } else {
    searchScope = equalityOperator->enclosingNamespace();
  }

  if (!searchScope) return true;

  auto notEqualName = control_->getOperatorId(TokenKind::T_EXCLAIM_EQUAL);
  if (!notEqualName) return true;

  for (auto candidate : findCandidates(searchScope, notEqualName).functions) {
    if (isExcludedCandidate(candidate)) continue;
    auto candidateType = type_cast<FunctionType>(candidate->type());
    if (!candidateType) continue;

    if (candidateType->parameterTypes() != equalityType->parameterTypes())
      continue;
    if (candidateType->cvQualifiers() != equalityType->cvQualifiers()) continue;
    if (candidateType->refQualifier() != equalityType->refQualifier()) continue;
    if (candidate->parent() != equalityOperator->parent()) continue;
    if (!TemplateEquivalence{unit_}.same(
            candidate->trailingRequiresClause(),
            equalityOperator->trailingRequiresClause()))
      continue;

    return false;
  }

  return true;
}

auto OverloadResolution::nonMemberOperatorCandidates(
    ScopeSymbol* scope, const Name* name,
    std::span<const Type* const> operandTypes) const
    -> std::vector<FunctionSymbol*> {
  OverloadCandidateSet candidates;

  addLookupCandidates(candidates,
                      unqualifiedNonMemberLookup(control_, scope, name));

  for (auto function : argumentDependentLookup(unit_, name, operandTypes))
    addOverloadCandidate(candidates, function);

  return std::move(candidates).take();
}

auto OverloadResolution::isExcludedCandidate(FunctionSymbol* function) const
    -> bool {
  if (!excludedCandidate_) return false;
  return function->canonical() == excludedCandidate_->canonical();
}

auto OverloadResolution::builtinPointerOperandTypes(const Type* type,
                                                    bool objectPointersOnly)
    -> std::vector<const Type*> {
  std::vector<const Type*> targets{traits.remove_cvref(type)};
  if (auto cls = type_cast<ClassType>(targets.front())) {
    traits.require_complete_class(cls);
    for (auto function : cls->definition()->visibleConversionFunctions()) {
      if (function->isExplicit()) continue;
      auto functionType = type_cast<FunctionType>(function->type());
      if (functionType)
        targets.push_back(traits.remove_cvref(functionType->returnType()));
    }
  }
  std::vector<const Type*> pointers;
  for (auto target : targets) {
    if (traits.is_array(target))
      target = traits.add_pointer(traits.get_element_type(target));
    if (!traits.is_pointer(target)) continue;
    auto element = traits.get_element_type(target);
    if (!traits.is_object(element)) {
      if (!objectPointersOnly && !std::ranges::contains(pointers, target))
        pointers.push_back(target);
      continue;
    }
    for (auto cv : {CvQualifiers::kNone, CvQualifiers::kConst,
                    CvQualifiers::kVolatile, CvQualifiers::kConstVolatile}) {
      auto pointer = traits.add_pointer(traits.add_cv(element, cv));
      if (!std::ranges::contains(pointers, pointer))
        pointers.push_back(pointer);
    }
  }
  return pointers;
}

auto OverloadResolution::subscriptCandidates(
    ExpressionAST* object, std::span<ExpressionAST* const> arguments)
    -> std::vector<Candidate> {
  lastLookupAmbiguous_ = false;
  std::vector<Candidate> candidates;
  if (auto cls = type_cast<ClassType>(traits.remove_cvref(object->type))) {
    traits.require_complete_class(cls);
    bool ambiguous = false;
    auto found = qualifiedLookupIncludingInlineNamespaces(
        control_, cls->symbol(), control_->getOperatorId(TokenKind::T_LBRACKET),
        &ambiguous);
    if (ambiguous) {
      lastLookupAmbiguous_ = true;
      return {};
    }
    for (auto pattern : views::each_function(found)) {
      std::vector<ExpressionAST*> args;
      if (pattern->hasExplicitObjectParameter()) args.push_back(object);
      args.insert(args.end(), arguments.begin(), arguments.end());
      auto candidate =
          buildCallCandidate(pattern, args, object->firstSourceLocation());
      if (!candidate) continue;
      auto function = candidate->symbol;
      if (function->isImplicitObjectMemberFunction()) {
        auto conversion =
            implicitObjectArgumentConversion(function, object, found->parent());
        if (!conversion) continue;
        candidate->objectConversion = std::move(*conversion);
      } else if (function->hasExplicitObjectParameter()) {
        candidate->objectConversion = std::move(candidate->conversions.front());
        candidate->conversions.erase(candidate->conversions.begin());
      }
      candidates.push_back(std::move(*candidate));
    }
  }
  if (arguments.size() != 1 || ast_cast<BracedInitListAST>(arguments.front()))
    return candidates;
  auto index = arguments.front();
  const Type* operandTypes[] = {object->type, index->type};
  if (!hasClassOrEnumerationOperand(traits, operandTypes)) return candidates;
  auto differenceType = traits.make_signed(control_->getSizeType());
  for (auto reversed : {false, true}) {
    auto pointerOperand = reversed ? index : object;
    for (auto pointerType :
         builtinPointerOperandTypes(pointerOperand->type, true)) {
      auto objectType = reversed ? differenceType : pointerType;
      auto indexType = reversed ? pointerType : differenceType;
      auto left = stdconv_.computeConversionSequence(object, objectType);
      auto right = stdconv_.computeConversionSequence(index, indexType);
      if (!left || !right) continue;
      Candidate candidate;
      candidate.viable = true;
      candidate.objectConversion = std::move(left);
      candidate.conversions.push_back(std::move(right));
      candidates.push_back(std::move(candidate));
    }
  }
  return candidates;
}

auto OverloadResolution::lookupOperator(
    ScopeSymbol* scope, const Type* type, TokenKind op, const Type* rightType,
    ExpressionAST* leftExpr, ExpressionAST* rightExpr,
    BuiltinOperatorConversions* builtinConversions) -> FunctionSymbol* {
  lastLookupAmbiguous_ = false;
  lastOperatorRewritten_ = false;
  lastOperatorReversed_ = false;

  std::vector<const Type*> operandTypes{type};
  if (rightType) operandTypes.push_back(rightType);

  if (!hasClassOrEnumerationOperand(traits, operandTypes)) return nullptr;

  auto name = control_->getOperatorId(op);
  if (!name) return nullptr;

  std::vector<BinaryOperatorCandidate> candidates;

  auto addCandidate = [&](FunctionSymbol* function, ScopeSymbol* lookupScope,
                          bool rewritten, bool reversed) {
    if (isExcludedCandidate(function)) return;
    BinaryOperatorCandidate candidate{function, lookupScope, rewritten,
                                      reversed};
    for (const auto& existing : candidates) {
      if (existing.symbol == function && existing.rewritten == rewritten &&
          existing.reversed == reversed)
        return;
    }
    candidates.push_back(candidate);
  };

  auto addMemberCandidates = [&](const Type* operandType,
                                 const Name* operatorName, bool rewritten,
                                 bool reversed) {
    auto classType =
        unqualified_cast<ClassType>(traits.remove_reference(operandType));
    if (!classType) return;
    if (auto classSymbol = classType->symbol()) {
      traits.require_complete_class(classSymbol);
      auto found = findCandidates(classSymbol, operatorName);
      for (auto function : found.functions)
        addCandidate(function, found.lookupScope, rewritten, reversed);
    }
  };

  addMemberCandidates(type, name, false, false);

  if (!isOverloadableOnlyByMember(op)) {
    for (auto function : nonMemberOperatorCandidates(scope, name, operandTypes))
      addCandidate(function, nullptr, false, false);
  }

  auto addRewrittenCandidates = [&](TokenKind rewrittenOp,
                                    const Type* firstOperandType,
                                    const Type* secondOperandType,
                                    bool reversed) {
    auto rewrittenName = control_->getOperatorId(rewrittenOp);
    if (!rewrittenName) return;

    const bool requiresRewriteTarget = rewrittenOp == TokenKind::T_EQUAL_EQUAL;

    auto accept = [&](FunctionSymbol* function, ScopeSymbol* lookupScope) {
      if (requiresRewriteTarget && !isRewriteTarget(function, firstOperandType))
        return;
      addCandidate(function, lookupScope, true, reversed);
    };

    if (auto classType =
            type_cast<ClassType>(traits.remove_cvref(firstOperandType))) {
      if (auto classSymbol = classType->symbol()) {
        traits.require_complete_class(classSymbol);
        auto found = findCandidates(classSymbol, rewrittenName);
        for (auto function : found.functions)
          accept(function, found.lookupScope);
      }
    }

    const Type* rewrittenOperandTypes[] = {firstOperandType, secondOperandType};
    for (auto function : nonMemberOperatorCandidates(scope, rewrittenName,
                                                     rewrittenOperandTypes))
      accept(function, nullptr);
  };

  const bool isRelational =
      op == TokenKind::T_LESS || op == TokenKind::T_LESS_EQUAL ||
      op == TokenKind::T_GREATER || op == TokenKind::T_GREATER_EQUAL;
  const bool isThreeWay = op == TokenKind::T_LESS_EQUAL_GREATER;
  const bool isEquality =
      op == TokenKind::T_EQUAL_EQUAL || op == TokenKind::T_EXCLAIM_EQUAL;

  if (rightType && unit_->hasRewrittenComparisonCandidates()) {
    if (isRelational) {
      addRewrittenCandidates(TokenKind::T_LESS_EQUAL_GREATER, type, rightType,
                             false);
    }

    if (isRelational || isThreeWay) {
      addRewrittenCandidates(TokenKind::T_LESS_EQUAL_GREATER, rightType, type,
                             true);
    }

    if (op == TokenKind::T_EXCLAIM_EQUAL) {
      addRewrittenCandidates(TokenKind::T_EQUAL_EQUAL, type, rightType, false);
    }

    if (isEquality) {
      addRewrittenCandidates(TokenKind::T_EQUAL_EQUAL, rightType, type, true);
    }
  }

  bool ambiguous = false;
  auto selected =
      resolveBinaryOperator(op, candidates, type, rightType, &ambiguous,
                            leftExpr, rightExpr, builtinConversions);
  lastLookupAmbiguous_ = ambiguous;
  return selected;
}
}  // namespace cxx
