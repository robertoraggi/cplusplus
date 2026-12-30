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

#include <cxx/access_control.h>
#include <cxx/ast.h>
#include <cxx/ast_interpreter.h>
#include <cxx/ast_rewriter.h>
#include <cxx/binder.h>
#include <cxx/class_template_deduction.h>
#include <cxx/control.h>
#include <cxx/dependent_types.h>
#include <cxx/initialization.h>
#include <cxx/literals.h>
#include <cxx/memory_layout.h>
#include <cxx/name_lookup.h>
#include <cxx/names.h>
#include <cxx/standard_conversion.h>
#include <cxx/symbols.h>
#include <cxx/template_argument_deduction.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/views/symbols.h>

#include <cmath>
#include <format>
#include <optional>
#include <unordered_set>

namespace cxx {
namespace {

struct TypeDeducer {
  InitContext& ctx;

  template <typename S>
  void deduceArraySize(S* var);

  template <typename S>
  [[nodiscard]] auto initializedArrayType(S* var) -> const Type*;

  [[nodiscard]] auto initializedArrayType(const Type* type,
                                          Initializer initializer,
                                          bool allowEmptyBraced = false)
      -> const Type*;

  template <typename S>
  [[nodiscard]] auto deduceAutoType(S* var) -> const Type*;

  template <typename S>
  [[nodiscard]] auto deduceClassTemplateArguments(S* var,
                                                  SpecifierAST* typeSpecifier)
      -> const Type*;

 private:
  [[nodiscard]] auto boundFromBraced(const UnboundedArrayType* ty,
                                     BracedInitListAST* braced,
                                     bool allowEmptyBraced)
      -> std::optional<size_t>;
  [[nodiscard]] auto boundFromInitializer(const UnboundedArrayType* ty,
                                          Initializer initializer,
                                          bool allowEmptyBraced)
      -> std::optional<size_t>;
};

template <typename S>
void TypeDeducer::deduceArraySize(S* var) {
  var->setType(initializedArrayType(var));
}

template <typename S>
auto TypeDeducer::initializedArrayType(S* var) -> const Type* {
  return initializedArrayType(var->type(), Initializer{var->initializer()});
}

auto TypeDeducer::initializedArrayType(const Type* type,
                                       Initializer initializer,
                                       bool allowEmptyBraced) -> const Type* {
  if (!type) return type;
  const auto cv = cv_qualifiers(type);
  auto ty = type_cast<UnboundedArrayType>(ctx.traits.remove_cv(type));
  if (!ty || isDependent(ctx.unit, ty)) return type;
  auto bound = boundFromInitializer(ty, initializer, allowEmptyBraced);
  if (!bound) return type;
  return ctx.traits.add_cv(
      ctx.control->getBoundedArrayType(ty->elementType(), *bound), cv);
}

auto TypeDeducer::boundFromInitializer(const UnboundedArrayType* ty,
                                       Initializer initializer,
                                       bool allowEmptyBraced)
    -> std::optional<size_t> {
  if (initializer.form() == InitializerForm::kNone) return std::nullopt;

  if (auto bracedInitList = initializer.bracedInitList())
    return boundFromBraced(ty, bracedInitList, allowEmptyBraced);

  if (auto stringInit = stringLiteralInitialization(
          ctx.traits, ty, initializer.singleExpression());
      stringInit && stringInit->compatible)
    return stringInit->elementCount;

  if (initializer.form() == InitializerForm::kParen) {
    size_t elementCount = 0;
    for (auto arg : ListView{initializer.expressionList()}) {
      if (ast_cast<PackExpansionExpressionAST>(arg)) return std::nullopt;
      ++elementCount;
    }
    if (!elementCount) return std::nullopt;
    return elementCount;
  }

  auto initExpr = initializer.singleExpression();
  if (!initExpr) return std::nullopt;
  auto bounded = type_cast<BoundedArrayType>(initExpr->type);
  if (!bounded) return std::nullopt;
  return bounded->size();
}

auto TypeDeducer::boundFromBraced(const UnboundedArrayType* ty,
                                  BracedInitListAST* braced,
                                  bool allowEmptyBraced)
    -> std::optional<size_t> {
  if (auto stringInit = stringLiteralInitialization(
          ctx.traits, ty, singleInitializerClause(braced));
      stringInit && stringInit->compatible)
    return stringInit->elementCount;

  if (!braced->expressionList)
    return allowEmptyBraced ? std::optional<size_t>{0} : std::nullopt;

  if (auto plan = planAggregateInitialization(ctx.unit, ty, braced))
    return plan->elementCount;

  size_t currentIndex = 0;
  size_t maxIndex = 0;
  bool hasElements = false;
  for (auto node : ListView{braced->expressionList}) {
    if (auto designated = ast_cast<DesignatedInitializerClauseAST>(node);
        designated && designated->designatorList) {
      auto subscript =
          ast_cast<SubscriptDesignatorAST>(designated->designatorList->value);
      if (auto range = designatedArrayRange(ctx.unit, subscript))
        currentIndex = *range->end - 1;
    }
    if (!hasElements || currentIndex > maxIndex) maxIndex = currentIndex;
    hasElements = true;
    ++currentIndex;
  }

  if (!hasElements) return std::nullopt;
  return maxIndex + 1;
}

static auto deduceAutoReplacement(InitContext& ctx, const Type* P,
                                  const Type* A) -> const Type* {
  if (!A) return nullptr;

  if (type_cast<AutoType>(P)) return A;

  if (auto qual = type_cast<QualType>(P)) {
    auto remaining =
        residual_cv_qualifiers(cv_qualifiers(A), qual->cvQualifiers());
    auto strippedA = ctx.traits.add_cv(unqualified_type(A), remaining);
    return deduceAutoReplacement(ctx, qual->elementType(), strippedA);
  }

  if (auto array = type_cast<BoundedArrayType>(P)) {
    auto aArray = type_cast<BoundedArrayType>(A);
    if (!aArray) return nullptr;
    return deduceAutoReplacement(ctx, array->elementType(),
                                 aArray->elementType());
  }

  if (auto array = type_cast<UnboundedArrayType>(P)) {
    auto aArray = type_cast<UnboundedArrayType>(A);
    if (!aArray) return nullptr;
    return deduceAutoReplacement(ctx, array->elementType(),
                                 aArray->elementType());
  }

  if (auto array = type_cast<UnresolvedBoundedArrayType>(P)) {
    auto aArray = type_cast<BoundedArrayType>(A);
    if (!aArray) return nullptr;
    return deduceAutoReplacement(ctx, array->elementType(),
                                 aArray->elementType());
  }

  if (auto ptr = type_cast<PointerType>(P)) {
    auto aPtr = type_cast<PointerType>(A);
    if (!aPtr) return nullptr;
    return deduceAutoReplacement(ctx, ptr->elementType(), aPtr->elementType());
  }

  if (auto block = type_cast<BlockPointerType>(P)) {
    auto aBlock = type_cast<BlockPointerType>(A);
    if (!aBlock) return nullptr;
    return deduceAutoReplacement(ctx, block->functionType(),
                                 aBlock->functionType());
  }

  if (auto ref = type_cast<LvalueReferenceType>(P)) {
    return deduceAutoReplacement(ctx, ref->elementType(),
                                 ctx.traits.remove_reference(A));
  }

  if (auto ref = type_cast<RvalueReferenceType>(P)) {
    if (type_cast<LvalueReferenceType>(A)) {
      return deduceAutoReplacement(ctx, ref->elementType(), A);
    }
    return deduceAutoReplacement(ctx, ref->elementType(),
                                 ctx.traits.remove_reference(A));
  }

  if (auto function = type_cast<FunctionType>(P)) {
    auto aFunction = type_cast<FunctionType>(A);
    if (!aFunction) return nullptr;

    if (containsPlaceholderType(function->returnType())) {
      return deduceAutoReplacement(ctx, function->returnType(),
                                   aFunction->returnType());
    }

    if (function->parameterTypes().size() != aFunction->parameterTypes().size())
      return nullptr;

    for (std::size_t i = 0; i < function->parameterTypes().size(); ++i) {
      auto parameterType = function->parameterTypes()[i];
      if (!containsPlaceholderType(parameterType)) continue;
      return deduceAutoReplacement(ctx, parameterType,
                                   aFunction->parameterTypes()[i]);
    }
    return nullptr;
  }

  if (auto pointer = type_cast<MemberObjectPointerType>(P)) {
    auto aPointer = type_cast<MemberObjectPointerType>(A);
    if (!aPointer) return nullptr;
    return deduceAutoReplacement(ctx, pointer->elementType(),
                                 aPointer->elementType());
  }

  if (auto pointer = type_cast<MemberFunctionPointerType>(P)) {
    auto aPointer = type_cast<MemberFunctionPointerType>(A);
    if (!aPointer) return nullptr;
    return deduceAutoReplacement(ctx, pointer->functionType(),
                                 aPointer->functionType());
  }

  return nullptr;
}

template <typename S>
auto TypeDeducer::deduceClassTemplateArguments(S* var,
                                               SpecifierAST* typeSpecifier)
    -> const Type* {
  if (!ClassTemplateArgumentDeduction::placeholderClassTemplate(
          typeSpecifier, ctx.checker.scope()))
    return nullptr;

  auto initializer = var->initializer();

  const auto initializationKind = Initializer{initializer}.initializationKind();

  auto deduced = ctx.checker.deduceClassTemplateSpecialization(
      typeSpecifier, Initializer{initializer}.arguments(),
      Initializer{initializer}.bracedInitList() != nullptr,
      initializationKind == InitializationKind::kCopyInitialization ||
          initializationKind == InitializationKind::kCopyListInitialization,
      var->location());

  if (!deduced) return nullptr;

  var->setType(ctx.traits.add_cv(deduced, cv_qualifiers(var->type())));
  return deduced;
}

template <typename S>
auto TypeDeducer::deduceAutoType(S* var) -> const Type* {
  auto declType = var->type();
  if (!containsPlaceholderType(declType)) return nullptr;

  if (!var->initializer()) {
    ctx.error(var->location(), "variable with 'auto' type must be initialized");
    var->setPlaceholderDeduction(PlaceholderDeduction::kFailed);
    return nullptr;
  }

  auto replacement = ctx.checker.deduceDeclaredPlaceholderReplacement(
      declType, var->initializer(), var->location());
  if (!replacement) {
    var->setPlaceholderDeduction(PlaceholderDeduction::kFailed);
    return nullptr;
  }
  var->setType(ctx.traits.replace_placeholder_types(declType, replacement));

  if (auto classType =
          type_cast<ClassType>(ctx.traits.remove_cvref(var->type()))) {
    ctx.traits.require_complete_class(classType->symbol());
  }
  return replacement;
}

struct InitDeclaratorChecker {
  InitContext ctx;
  TypeDeducer typeDeducer;
  ArrayCopyPolicy arrayCopyPolicy;
  PlaceholderReplacement* listReplacement = nullptr;

  explicit InitDeclaratorChecker(
      TypeChecker& checker,
      ArrayCopyPolicy arrayCopyPolicy = ArrayCopyPolicy::kBracedInitializerOnly,
      PlaceholderReplacement* listReplacement = nullptr)
      : ctx(checker),
        typeDeducer{ctx},
        arrayCopyPolicy(arrayCopyPolicy),
        listReplacement(listReplacement) {}

  void checkInitDeclarator(InitDeclaratorAST* ast, SpecifierAST* typeSpecifier);
  template <typename S>
  void checkVariable(S* var, ExpressionAST*& initializer,
                     SourceLocation location,
                     SpecifierAST* typeSpecifier = nullptr);
  void checkFieldInitializer(FieldSymbol* field);
  void evaluateFieldConstValue(FieldSymbol* field);
  template <typename S>
  [[nodiscard]] auto checkInitialization(S* var, ExpressionAST*& initializer,
                                         SourceLocation location) -> bool;

 private:
  template <typename S>
  void deducePlaceholderType(S* var, SpecifierAST* typeSpecifier,
                             SourceLocation location);
  void checkListPlaceholderReplacement(Symbol* declaration,
                                       const Type* replacement,
                                       SourceLocation location);
  void evaluateConstValue(VariableSymbol* var, ExpressionAST*& initializer);
  [[nodiscard]] auto isTentativeDefinition(VariableSymbol* var) const -> bool;
  [[nodiscard]] auto requireCompleteObjectType(VariableSymbol* var,
                                               SourceLocation location) -> bool;
  template <typename S>
  void recordConstantInitializer(S* var, ExpressionAST*& initializer);
  template <typename S>
  [[nodiscard]] auto checkThreadgroupVariable(S* var,
                                              ExpressionAST* initializer,
                                              SourceLocation location) -> bool;
};

auto InitDeclaratorChecker::isTentativeDefinition(VariableSymbol* var) const
    -> bool {
  if (ctx.isCxx()) return false;
  if (!var->parent() || !var->parent()->isNamespace()) return false;
  if (var->isExtern() || var->isThreadLocal()) return false;
  return !var->initializer();
}

auto InitDeclaratorChecker::requireCompleteObjectType(VariableSymbol* var,
                                                      SourceLocation location)
    -> bool {
  auto type = var->type();
  if (!type || ctx.traits.is_reference(type)) return true;
  if (isDependent(ctx.unit, type)) return true;
  if (type_cast<UnboundedArrayType>(ctx.traits.remove_cv(type)) &&
      isDependent(ctx.unit, var->initializer()))
    return true;
  if (auto classType = type_cast<ClassType>(
          ctx.traits.remove_cv(ctx.traits.remove_all_extents(type))))
    ctx.traits.require_complete_class(classType->symbol());
  if (ctx.traits.is_complete(type)) return true;
  if (isTentativeDefinition(var)) return false;
  ctx.error(location,
            std::format("variable has incomplete type '{}'",
                        to_diag_string(type, "",
                                       ctx.checker.diagnosticPrintOptions())));
  return false;
}

template <typename S>
auto InitDeclaratorChecker::checkThreadgroupVariable(S* var,
                                                     ExpressionAST* initializer,
                                                     SourceLocation location)
    -> bool {
  if (initializer) {
    ctx.error(location, "threadgroup variable cannot have an initializer");
    return false;
  }
  if (isDependent(ctx.unit, var->type())) return true;
  auto size = ctx.unit->control()->memoryLayout()->sizeOf(var->type());
  if (!size) {
    ctx.error(location, "threadgroup storage requires a fixed-size object");
    return false;
  }
  if (!*size) {
    ctx.error(location, "threadgroup storage requires a nonzero size");
    return false;
  }
  auto element = ctx.traits.remove_atomic(
      unqualified_type(ctx.traits.remove_all_extents(var->type())));
  if (!ctx.traits.has_trivial_default_constructor(element) ||
      !ctx.traits.is_trivially_destructible(element)) {
    ctx.error(location,
              "threadgroup storage requires a type with a trivial default "
              "constructor and a trivial destructor");
    return false;
  }
  return true;
}

void InitDeclaratorChecker::checkInitDeclarator(InitDeclaratorAST* ast,
                                                SpecifierAST* typeSpecifier) {
  auto initializer = ast->initializer;
  if (auto field = symbol_cast<FieldSymbol>(ast->symbol);
      field && field->isStatic()) {
    if (field->initializer()) initializer = field->initializer();
    checkVariable(field, initializer, field->location(), typeSpecifier);
    return;
  }

  auto var = symbol_cast<VariableSymbol>(ast->symbol);
  if (!var) return;
  if (var->initializer()) initializer = var->initializer();

  checkVariable(var, initializer,
                ctx.checker.getInitDeclaratorLocation(ast, var), typeSpecifier);
}

template <typename S>
void InitDeclaratorChecker::deducePlaceholderType(S* var,
                                                  SpecifierAST* typeSpecifier,
                                                  SourceLocation location) {
  if (auto replacement =
          typeDeducer.deduceClassTemplateArguments(var, typeSpecifier)) {
    checkListPlaceholderReplacement(var, replacement, location);
    return;
  }

  auto replacement = typeDeducer.deduceAutoType(var);
  checkListPlaceholderReplacement(var, replacement, location);
}

void InitDeclaratorChecker::checkListPlaceholderReplacement(
    Symbol* declaration, const Type* replacement, SourceLocation location) {
  if (!listReplacement || !replacement) return;
  if (isDependent(ctx.unit, replacement)) return;

  if (!listReplacement->type) {
    *listReplacement = {.declaration = declaration, .type = replacement};
    return;
  }

  if (ctx.traits.is_same(listReplacement->type, replacement)) return;

  ctx.error(location,
            std::format("the type that replaces the placeholder type is '{}' "
                        "in the declaration of '{}' but '{}' in the "
                        "declaration of '{}'",
                        to_diag_string(listReplacement->type),
                        to_diag_string(listReplacement->declaration->name()),
                        to_diag_string(replacement),
                        to_diag_string(declaration->name())));
}

template <typename S>
void InitDeclaratorChecker::checkVariable(S* var, ExpressionAST*& initializer,
                                          SourceLocation location,
                                          SpecifierAST* typeSpecifier) {
  if (initializer) var->setInitializer(initializer);

  if (!namesTypeDependentVariable(ctx.unit, var))
    typeDeducer.deduceArraySize(var);
  deducePlaceholderType(var, typeSpecifier, location);

  if (var->isConstexpr()) var->setType(ctx.traits.add_const(var->type()));

  if constexpr (std::is_same_v<S, VariableSymbol>) {
    if (!initializer && var->isConstexpr() && var->isExtern())
      ctx.error(location,
                "constexpr shall be applied only to the definition of a "
                "variable");
  }

  if (!initializer && !Binder::declaresVariableDefinition(var)) return;

  if constexpr (std::is_same_v<S, VariableSymbol>) {
    if (!requireCompleteObjectType(var, location)) return;
  }

  ctx.checker.checkPotentiallyInvokedDestructor(var->type(), location);

  const auto initializationEnd =
      initializer ? initializer->lastSourceLocation() : location;

  auto initializedInClass = false;
  if constexpr (std::is_same_v<S, VariableSymbol>)
    initializedInClass = Binder::isInitializedInClass(var);
  else
    initializedInClass = var->hasInitializer();
  const auto initializesHere = initializer || !initializedInClass;
  if (initializesHere && !checkInitialization(var, initializer, location))
    return;

  if constexpr (std::is_same_v<S, VariableSymbol>)
    evaluateConstValue(var, initializer);
  else
    evaluateFieldConstValue(var);

  if (var->constValue()) recordConstantInitializer(var, initializer);

  if (ctx.traits.has_manifestly_constant_evaluated_initializer(var))
    ctx.unit->dischargeImmediateEscalations(location, initializationEnd);
  else
    ctx.checker.evaluateImmediateInitializer(initializer);

  if (!var->isConstexpr() && var->constValue() &&
      isImmediateObject(*var->constValue())) {
    auto function = var->enclosingFunction();
    auto constantContext = ctx.unit->isImmediateFunctionContext() ||
                           (function && function->isConstexpr());
    if (ctx.traits.has_static_storage_duration(var) ||
        ctx.traits.has_thread_storage_duration(var))
      constantContext = false;
    if (!constantContext)
      ctx.error(
          location,
          "immediate object must be associated with a constexpr variable");
  }

  if (var->constValue()) return;
  if constexpr (std::is_same_v<S, VariableSymbol>)
    if (var->templateParameters()) return;
  if (isDependent(ctx.unit, var->type())) return;
  if (isDependent(ctx.unit, var->initializer())) return;
  if (isUntypedAfterError(var->initializer())) return;
  if (var->isConstexpr())
    ctx.error(location, "constexpr variable must be initialized");
  if (var->isConstinit() && (initializer || var->constructor()))
    ctx.error(location, "constinit variable must have static initialization");
}

template <typename S>
auto InitDeclaratorChecker::checkInitialization(S* var,
                                                ExpressionAST*& initializer,
                                                SourceLocation location)
    -> bool {
  if (is_threadgroup_variable(var))
    return checkThreadgroupVariable(var, initializer, location);

  if (auto constant = ast_cast<ConstExpressionAST>(initializer);
      constant && constant->constValue && is_prvalue(constant) &&
      constant->evaluationKind != ConstantEvaluationKind::kNone) {
    if (ctx.traits.is_same(ctx.traits.remove_cv(var->type()),
                           ctx.traits.remove_cv(constant->type)))
      return true;
  }

  auto entity = InitializedEntity::variable(var->type(), var, location);
  entity.setArrayCopyPolicy(arrayCopyPolicy);
  auto result = initialize(
      ctx, entity, Initializer{initializer}.initializationKind(), initializer);
  if (result.status != InitializationStatus::kComplete)
    return result.status != InitializationStatus::kFailed;

  if (result.constructor) var->setConstructor(result.constructor);
  if (initializer) var->setInitializer(initializer);

  if (var->constructor() &&
      ctx.checker.evaluateImmediateConstruction(
          &initializer, var->constructor(), var->type(), location, var)) {
    var->setConstructor(nullptr);
    var->setInitializer(initializer);
  }

  return true;
}

void InitDeclaratorChecker::checkFieldInitializer(FieldSymbol* field) {
  if (field->isStatic()) {
    auto initializer = field->initializer();
    checkVariable(field, initializer, field->location());
    return;
  }
  auto targetType = ctx.traits.remove_cv(field->type());
  if (ctx.isTargetTypeUnresolved(targetType)) return;

  if (auto classType = type_cast<ClassType>(targetType)) {
    if (!classType->symbol()->resolvedDefinition()->isComplete()) return;
  }

  auto initializer = field->initializer();
  if (isDependent(ctx.unit, initializer)) return;

  if (auto constructor = ctx.checker.check_member_initialization(
          field, initializer, Initializer{initializer}.initializationKind()))
    field->setConstructor(constructor);
  field->setInitializer(initializer);
}

void InitDeclaratorChecker::evaluateFieldConstValue(FieldSymbol* field) {
  if (!field->isStatic()) return;
  if (isDependent(ctx.unit, field->type())) return;

  auto interp = ASTInterpreter{ctx.unit, ctx.checker.scope()};

  field->setConstValue(interp.initializationValue(field, field->constructor(),
                                                  field->initializer()));
}

void InitDeclaratorChecker::evaluateConstValue(VariableSymbol* var,
                                               ExpressionAST*& initializer) {
  const auto hasStaticStorage = ctx.traits.has_static_storage_duration(var) ||
                                ctx.traits.has_thread_storage_duration(var);
  auto interp = ASTInterpreter{ctx.unit, ctx.checker.scope()};
  var->setConstValue(
      interp.initializationValue(var, var->constructor(), var->initializer()));

  if (!ctx.isCxx() && !var->constValue() && hasStaticStorage && initializer) {
    ctx.error(var->location(),
              "initializer for an object with static or thread storage "
              "duration must be constant");
  }
}

template <typename S>
void InitDeclaratorChecker::recordConstantInitializer(
    S* var, ExpressionAST*& initializer) {
  if (isDependent(ctx.unit, var->type()) ||
      isDependent(ctx.unit, var->initializer()))
    return;
  const auto array = ctx.traits.is_array(var->type());
  VariableSymbol* temporary = nullptr;
  if constexpr (std::is_same_v<S, VariableSymbol>)
    temporary = lifetime_extended_temporary(var);
  auto target = temporary
                    ? materializedTemporaryInitializer(ctx.traits, initializer)
                    : constantExpressionTarget(initializer);
  const auto initializesObject =
      array || (!target && !ctx.traits.is_reference(var->type()));
  if (!target && initializesObject) target = &initializer;
  if (!target || !*target) return;
  auto folded = ast_cast<ConstExpressionAST>(*target);
  const auto constantObject = ctx.isCxx() &&
                              !ctx.traits.is_reference(var->type()) &&
                              ctx.traits.is_potentially_constant(var);
  if (!var->isConstexpr() && !constantObject && !folded && !temporary) return;

  auto expression = *target;
  if (!temporary && ctx.traits.is_reference(var->type()))
    (void)StandardConversion{ctx.unit}.temporaryMaterialization(expression);
  auto value = temporary ? *temporary->constValue() : *var->constValue();
  if (!initializesObject && is_glvalue(expression) &&
      !ctx.traits.is_reference(var->type())) {
    auto interpreter = ASTInterpreter{ctx.unit, ctx.checker.scope()};
    auto address = interpreter.evaluateAddress(expression);
    if (!address) return;
    value = std::move(*address);
  }

  auto origin = expression;
  if (auto constant = ast_cast<ConstExpressionAST>(origin))
    origin = constant->expression;
  auto constant = ConstExpressionAST::create(ctx.unit->arena());
  constant->expression = origin;
  constant->constValue = ctx.unit->arena()->make<ConstValue>(std::move(value));
  constant->type = initializesObject ? typeDeducer.initializedArrayType(var)
                                     : expression->type;
  constant->valueCategory = initializesObject ? ValueCategory::kPrValue
                                              : expression->valueCategory;
  if (ctx.traits.has_manifestly_constant_evaluated_initializer(var)) {
    constant->evaluationScope = ctx.checker.scope();
    constant->evaluationKind =
        ConstantEvaluationKind::kManifestlyConstantEvaluated;
  }
  if (temporary)
    *target = constant;
  else
    initializer = constant;
  var->setInitializer(initializer);
}

[[nodiscard]] auto bindsLvalueToForwardingPlaceholder(
    const Type* declaredType, ExpressionAST* initializer) -> bool {
  if (initializer->valueCategory != ValueCategory::kLValue) return false;
  auto reference = type_cast<RvalueReferenceType>(declaredType);
  return reference && type_cast<AutoType>(reference->elementType());
}

}  // namespace

void TypeChecker::check_init_declarator(InitDeclaratorAST* ast,
                                        SpecifierAST* typeSpecifier,
                                        PlaceholderReplacement* listReplacement,
                                        ArrayCopyPolicy arrayCopyPolicy) {
  InitDeclaratorChecker{*this, arrayCopyPolicy, listReplacement}
      .checkInitDeclarator(ast, typeSpecifier);
}

auto TypeChecker::deduceArrayType(const Type* type, Initializer initializer,
                                  bool allowEmptyBraced) -> const Type* {
  InitContext ctx{*this};
  return TypeDeducer{ctx}.initializedArrayType(type, initializer,
                                               allowEmptyBraced);
}

void TypeChecker::check_variable_initializer(VariableSymbol* var,
                                             ExpressionAST*& initializer,
                                             SourceLocation location,
                                             ArrayCopyPolicy arrayCopyPolicy) {
  if (!var || !var->type()) return;
  checkPotentiallyInvokedDestructor(var->type(), location);
  (void)InitDeclaratorChecker{*this, arrayCopyPolicy}.checkInitialization(
      var, initializer, location);
}

void TypeChecker::check_exception_initializer(
    TypeExceptionDeclarationAST* ast) {
  auto type = ast->symbol->type();
  auto traits = unit_->typeTraits();
  if (!traits.is_class_or_union(type) || isDependent(unit_, type)) return;

  auto location = ast->firstSourceLocation();
  auto objectType = traits.remove_cv(type);
  auto object = unit_->control()->newVariableSymbol(scope_, location);
  object->setName(unit_->control()->newAnonymousId("exception"));
  object->setType(objectType);
  ast->exceptionObject = object;
  auto source = IdExpressionAST::create(unit_->arena());
  source->unqualifiedId =
      NameIdAST::create(unit_->arena(), name_cast<Identifier>(object->name()));
  source->symbol = object;
  source->type = objectType;
  source->valueCategory = ValueCategory::kLValue;
  auto initializer = EqualInitializerAST::create(unit_->arena());
  initializer->equalLoc = location;
  initializer->expression = source;
  ExpressionAST* checkedInitializer = initializer;
  check_variable_initializer(ast->symbol, checkedInitializer, location);
  object->setInitializer(checkedInitializer);
  ast->symbol->setInitializer(nullptr);
  ASTRewriter::requireDestructorOfType(unit_, type);
}

auto TypeChecker::check_member_initialization(FieldSymbol* field,
                                              ExpressionAST*& initializer,
                                              InitializationKind kind,
                                              ArrayCopyPolicy arrayCopyPolicy)
    -> FunctionSymbol* {
  if (!field || !field->type() || !initializer) return nullptr;

  InitContext ctx{*this};
  auto entity =
      InitializedEntity::member(field->type(), field, field->location());
  entity.setArrayCopyPolicy(arrayCopyPolicy);
  return initialize(ctx, entity, kind, initializer).constructor;
}

void TypeChecker::check_condition_declaration(ConditionExpressionAST* ast) {
  auto var = ast->symbol;
  if (!var) return;
  InitDeclaratorChecker{*this}.checkVariable(
      var, ast->initializer, var->location(), var->typeSpecifier());

  ast->type = unit_->typeTraits().remove_reference(var->type());
  ast->valueCategory = ValueCategory::kLValue;
}

auto TypeChecker::check_default_argument(ParameterSymbol* parameter)
    -> ExpressionAST* {
  if (!parameter || !parameter->type()) return nullptr;
  auto defaultArgument = parameter->defaultArgument();
  if (!defaultArgument || isUntypedAfterError(defaultArgument)) return nullptr;
  if (isDependent(unit_, parameter->type())) return nullptr;
  if (isDependent(unit_, defaultArgument)) return nullptr;

  auto initializer = defaultArgument->clone(unit_->arena());
  TranslationUnit::DeferredInitializerScope deferredInitializer{unit_,
                                                                parameter};
  InitContext ctx{*this};
  auto entity = InitializedEntity::parameter(
      parameter->type(), parameter, defaultArgument->firstSourceLocation());
  CapturingDiagnosticsScope diagnostics{unit_};
  diagnostics.forwardToPreviousClient();
  auto result = initialize(ctx, entity, InitializationKind::kCopyInitialization,
                           initializer);
  diagnostics.finish();
  auto isError = [](const Diagnostic& diagnostic) {
    return diagnostic.severity() == Severity::Error;
  };
  if (result.status != InitializationStatus::kFailed &&
      !std::ranges::any_of(diagnostics.diagnostics(), isError))
    return initializer;
  parameter->setIllFormedDefaultArgument(true);
  return nullptr;
}

void TypeChecker::check_field_initializer(FieldSymbol* field) {
  if (!field || !field->initializer()) return;
  if (field->isStatic()) {
    InitDeclaratorChecker{*this}.checkFieldInitializer(field);
    return;
  }
  TranslationUnit::DeferredInitializerScope deferredInitializer{unit_, field};
  InitDeclaratorChecker{*this}.checkFieldInitializer(field);
  Binder binder{unit_};
  binder.setScope(field->parent());
  binder.setReportErrors(reportErrors_);
  binder.checkLocalClassMember(field, field->initializer());
}

auto TypeChecker::deduceDeclaredPlaceholderReplacement(
    const Type* declaredType, ExpressionAST* initializer,
    SourceLocation location) -> const Type* {
  auto deducedExpr = Initializer{initializer}.singleExpression();
  if (auto braced = Initializer{initializer}.bracedInitList()) {
    if (Initializer{initializer}.initializationKind() ==
        InitializationKind::kCopyListInitialization) {
      deducedExpr = braced;
    } else {
      if (!braced->expressionList || braced->expressionList->next) {
        error(location,
              "direct-list-initialization of auto requires one element");
        return nullptr;
      }
      deducedExpr = braced->expressionList->value;
    }
  }

  const bool inTemplate = isEnclosedInDependentTemplate(
      unit_, scope(), /*stopAtConcreteSpecialization=*/true);
  if (inTemplate && (!deducedExpr || !deducedExpr->type ||
                     isTypeDependent(unit_, deducedExpr))) {
    return unit_->control()->getDependentType();
  }

  if (!deducedExpr) return nullptr;

  return deducePlaceholderReplacement(declaredType, deducedExpr);
}

auto TypeChecker::deducePlaceholderType(const Type* declaredType,
                                        ExpressionAST* initializer)
    -> const Type* {
  return unit_->typeTraits().replace_placeholder_types(
      declaredType, deducePlaceholderReplacement(declaredType, initializer));
}

auto TypeChecker::deducePlaceholderReplacement(const Type* declaredType,
                                               ExpressionAST* initializer)
    -> const Type* {
  if (!initializer) return nullptr;
  if (auto braced = ast_cast<BracedInitListAST>(initializer)) {
    if (type_cast<DecltypeAutoType>(declaredType)) {
      error(braced->firstSourceLocation(),
            "cannot deduce decltype(auto) from an initializer list");
      return nullptr;
    }
    const Type* elementType = nullptr;
    const auto traits = unit_->typeTraits();
    for (auto element : ListView{braced->expressionList}) {
      if (!element) return nullptr;
      if (ast_cast<BracedInitListAST>(element)) continue;
      if (!element->type) return nullptr;
      auto candidate = traits.decay(element->type);
      if (elementType && !traits.is_same(elementType, candidate)) {
        error(braced->firstSourceLocation(),
              "cannot deduce a consistent initializer_list element type");
        return nullptr;
      }
      elementType = candidate;
    }
    if (!elementType) {
      error(braced->firstSourceLocation(),
            "cannot deduce auto from an empty initializer list");
      return nullptr;
    }
    auto primary =
        lookupStandardLibraryType(unit_, WellKnownName::T_INITIALIZER_LIST);
    if (!primary) {
      error(braced->firstSourceLocation(),
            "include <initializer_list> before deducing auto from a list");
      return nullptr;
    }
    auto typeId = TypeIdAST::create(unit_->arena());
    typeId->type = elementType;
    auto argument = TypeTemplateArgumentAST::create(unit_->arena(), typeId);
    auto arguments =
        make_list_node<TemplateArgumentAST>(unit_->arena(), argument);
    auto instance = ASTRewriter::instantiate(unit_, arguments, primary,
                                             braced->firstSourceLocation());
    if (!instance) return nullptr;
    braced->type = instance->type();
  }
  auto traits = unit_->typeTraits();
  if (auto operand = traits.overload_set_operand(initializer->type);
      operand.type) {
    if (type_cast<DecltypeAutoType>(declaredType)) {
      if (auto type = traits.decltype_of(initializer)) return type;
    } else if (auto function = StandardConversion{unit_}.resolveOverloadSet(
                   initializer, nullptr, OverloadSetUse::kDeduction)) {
      auto type = operand.takesAddress ? traits.address_of_function(function)
                                       : function->type();
      return deduceReplacementFromType(
          declaredType, type,
          bindsLvalueToForwardingPlaceholder(declaredType, initializer));
    }
    error(initializer->firstSourceLocation(),
          std::format("cannot deduce '{}' from an overload set",
                      to_diag_string(declaredType)));
    return nullptr;
  }
  if (type_cast<DecltypeAutoType>(declaredType))
    return traits.decltype_of(initializer);
  return deduceReplacementFromType(
      declaredType, initializer->type,
      bindsLvalueToForwardingPlaceholder(declaredType, initializer));
}

auto TypeChecker::deduceAutoType(const Type* declaredType,
                                 const Type* initializerType) -> const Type* {
  return unit_->typeTraits().replace_placeholder_types(
      declaredType, deduceReplacementFromType(declaredType, initializerType,
                                              /*forwardsLvalue=*/false));
}

auto TypeChecker::deduceReplacementFromType(const Type* declaredType,
                                            const Type* initializerType,
                                            bool forwardsLvalue)
    -> const Type* {
  if (!initializerType) return nullptr;

  InitContext ctx{*this};

  auto P = call_deduction_parameter_type(ctx.traits, declaredType);
  auto A = call_deduction_argument_type(ctx.traits, declaredType,
                                        initializerType, forwardsLvalue);

  return deduceAutoReplacement(ctx, P, A);
}

auto TypeChecker::enterAggregateInitialization(ClassSymbol* classSymbol)
    -> bool {
  return aggregatesBeingInitialized_.insert(classSymbol).second;
}

void TypeChecker::leaveAggregateInitialization(ClassSymbol* classSymbol) {
  aggregatesBeingInitialized_.erase(classSymbol);
}

void TypeChecker::checkConstructorAccess(FunctionSymbol* constructor,
                                         ClassSymbol* objectClass,
                                         SourceLocation location) {
  checkSpecialMemberAccess(constructor, objectClass, "constructor", location);
}

void TypeChecker::checkDestructorAccess(FunctionSymbol* destructor,
                                        ClassSymbol* objectClass,
                                        SourceLocation location) {
  checkSpecialMemberAccess(destructor, objectClass, "destructor", location);
}

void TypeChecker::checkPotentiallyInvokedDestructor(const Type* type,
                                                    SourceLocation location,
                                                    ClassSymbol* objectClass) {
  ASTRewriter::requireDestructorOfType(unit_, type);

  auto traits = unit_->typeTraits();
  auto classType =
      type_cast<ClassType>(traits.remove_cv(traits.remove_all_extents(type)));
  if (!classType || !classType->symbol()) return;

  auto classSymbol = classType->symbol()->resolvedDefinition();
  auto destructor = classSymbol->destructor();

  if (destructor && unit_->typeTraits().is_deleted_function(destructor)) {
    error(location, "attempt to use a deleted destructor");
    return;
  }

  checkDestructorAccess(destructor, objectClass ? objectClass : classSymbol,
                        location);
}

void TypeChecker::checkTemporaryBoundToMember(FieldSymbol* field,
                                              ExpressionAST* initializer,
                                              std::string_view initializerKind,
                                              SourceLocation location) {
  if (!field || !initializer) return;
  auto clause = Initializer{initializer}.clause();
  if (auto paren = ast_cast<ParenInitializerAST>(clause)) {
    auto arguments = Initializer{paren}.arguments();
    if (arguments.size() != 1) return;
    clause = arguments.front();
  }
  if (isDependent(unit_, field->type()) || isDependent(unit_, clause)) return;

  auto traits = unit_->typeTraits();
  const auto bindsReference = traits.is_reference(field->type());
  if (!bindsReference &&
      !traits.is_aggregate(traits.remove_cv(field->type())) &&
      !traits.initializer_list_element_type(field->type()))
    return;
  const auto bindsTemporary =
      bindsReference
          ? !materializedTemporaries(traits, clause).empty()
          : !lifetimeExtendedObjects(traits, clause).backingArrays.empty();
  if (!bindsTemporary) return;

  unit_->error(location,
               std::format("a temporary expression bound to member '{}' {} "
                           "is ill-formed",
                           to_string(field->name()), initializerKind));
}

void TypeChecker::checkSpecialMemberAccess(FunctionSymbol* function,
                                           ClassSymbol* objectClass,
                                           std::string_view kind,
                                           SourceLocation location) {
  if (!function) return;
  if (auto inherited = function->inheritedConstructorOrigin())
    function = inherited;

  auto declaringClass = declaringClassOf(function);
  if (!declaringClass) return;

  AccessContext accessContext{unit_, scope_};
  if (accessContext.isAccessible(function, declaringClass, objectClass)) return;

  auto accessKind = std::string_view{"private"};
  if (function->accessSpecifier() == AccessSpecifier::kProtected)
    accessKind = "protected";

  error(location, std::format("calling a {} {} of class '{}'", accessKind, kind,
                              to_diag_string(declaringClass->type())));
}

auto TypeChecker::deduceClassTemplateSpecialization(
    SpecifierAST* typeSpecifier, const std::vector<ExpressionAST*>& arguments,
    bool isListInitialization, bool isCopyInitialization,
    SourceLocation location) -> const Type* {
  auto primaryTemplate =
      ClassTemplateArgumentDeduction::placeholderClassTemplate(typeSpecifier,
                                                               scope_);
  if (!primaryTemplate) return nullptr;

  for (auto argument : arguments) {
    if (!hasConcreteType(unit_, argument)) return nullptr;
  }

  ClassTemplateArgumentDeduction::Initializer initializer{
      .arguments = arguments,
      .isListInitialization = isListInitialization,
      .isCopyInitialization = isCopyInitialization};

  ClassTemplateArgumentDeduction deduction{unit_};
  auto deduced =
      deduction.deduce(primaryTemplate, initializer, location, scope_);

  if (!deduced) {
    if (deduction.selectedExplicitOnly()) {
      error(
          location,
          std::format("class template argument deduction for '{}' selected an "
                      "explicit deduction guide for copy-list-initialization",
                      to_diag_string(primaryTemplate->name())));
    } else {
      error(location,
            std::format("no viable constructor or deduction guide for "
                        "deduction of template arguments of '{}'",
                        to_diag_string(primaryTemplate->name())));
    }
    return nullptr;
  }

  return deduced->type();
}
}  // namespace cxx
