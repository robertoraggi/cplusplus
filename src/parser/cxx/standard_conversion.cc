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
#include <cxx/control.h>
#include <cxx/dependent_types.h>
#include <cxx/literals.h>
#include <cxx/memory_layout.h>
#include <cxx/name_lookup.h>
#include <cxx/names.h>
#include <cxx/overload_resolution.h>
#include <cxx/standard_conversion.h>
#include <cxx/substitution.h>
#include <cxx/symbols.h>
#include <cxx/template_argument_deduction.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/vector_components.h>
#include <cxx/views/symbols.h>

#include <algorithm>
#include <format>
#include <optional>

namespace cxx {
namespace {
using ReferenceBinding = ImplicitConversionSequence::ReferenceBinding;

void bindResultToReference(ImplicitConversionSequence& seq,
                           const Type* targetType,
                           ValueCategory sourceValueCategory) {
  const Type* referencedType = nullptr;
  if (auto rvalueRef = type_cast<RvalueReferenceType>(targetType)) {
    seq.binding.isRvalueRef = true;
    referencedType = rvalueRef->elementType();
  } else if (auto lvalueRef = type_cast<LvalueReferenceType>(targetType)) {
    referencedType = lvalueRef->elementType();
  }

  if (!referencedType) return;

  switch (sourceValueCategory) {
    case ValueCategory::kLValue:
      seq.binding.kind = ReferenceBinding::Kind::kDirectToLvalue;
      break;
    case ValueCategory::kPrValue:
      seq.binding.kind = ReferenceBinding::Kind::kToTemporary;
      break;
    default:
      seq.binding.kind = ReferenceBinding::Kind::kDirectToXvalue;
      break;
  }
  seq.binding.referencedType = referencedType;
  seq.binding.cv = cv_qualifiers(referencedType);
  seq.binding.referencesFunctionType =
      unqualified_cast<FunctionType>(referencedType) != nullptr;
}

[[nodiscard]] auto completedSequence(ImplicitConversionSequence sequence,
                                     ImplicitCastKind kind, const Type* type)
    -> ImplicitConversionSequence {
  if (sequence.form == ConversionSequenceForm::kNone)
    sequence.form = ConversionSequenceForm::kStandard;
  sequence.steps.push_back({kind, type});
  return sequence;
}

struct OverloadSetTarget {
  const FunctionType* functionType = nullptr;
  bool isMemberPointer = false;
};

[[nodiscard]] auto overloadSetTargetOf(TranslationUnit* unit,
                                       const Type* targetType)
    -> std::optional<OverloadSetTarget> {
  auto traits = unit->typeTraits();
  auto target = traits.remove_cv(traits.remove_reference(targetType));
  if (auto function = type_cast<FunctionType>(target))
    return OverloadSetTarget{.functionType = function};
  if (auto pointer = type_cast<PointerType>(target)) {
    auto function = type_cast<FunctionType>(pointer->elementType());
    if (function) return OverloadSetTarget{.functionType = function};
  }
  if (auto pointer = type_cast<MemberFunctionPointerType>(target))
    return OverloadSetTarget{.functionType = pointer->functionType(),
                             .isMemberPointer = true};
  return std::nullopt;
}

struct SelectedFunction {
  FunctionSymbol* function = nullptr;
  List<TemplateArgumentAST*>* deducedArguments = nullptr;
  bool isTemplateSpecialization = false;
};

[[nodiscard]] auto selectedFunctionFor(
    TranslationUnit* unit, FunctionSymbol* function,
    const std::optional<OverloadSetTarget>& target,
    UnqualifiedIdAST* writtenTemplateId, SourceLocation loc)
    -> std::optional<SelectedFunction> {
  if (function->isSpecialization() && !function->isTemplatePattern())
    return std::nullopt;
  if (target &&
      function->isImplicitObjectMemberFunction() != target->isMemberPointer)
    return std::nullopt;
  if (writtenTemplateId && !function->templateDeclaration())
    return std::nullopt;

  SelectedFunction selected{.function = function};

  if (function->templateDeclaration()) {
    auto arguments = get_template_arguments(writtenTemplateId);
    if (target) {
      TemplateArgumentDeduction deduction(unit);
      auto deducedArguments = deduction.deduceFromTargetType(
          function, target->functionType, arguments);
      if (!deducedArguments.has_value()) return std::nullopt;
      selected.function = ASTRewriter::instantiateOverloadCandidate(
          unit, *deducedArguments, function, loc, /*argsComplete=*/true);
      selected.deducedArguments = *deducedArguments;
    } else {
      auto declaration = function->templateDeclaration();
      if (!TemplateArity::matches(declaration, arguments)) return std::nullopt;
      if (!isTemplateArgumentKindMatch(declaration, arguments))
        return std::nullopt;
      selected.function = ASTRewriter::instantiateOverloadCandidate(
          unit, arguments, function, loc, false);
    }
    if (!selected.function) return std::nullopt;
    selected.isTemplateSpecialization = true;
  }

  if (ASTRewriter::evaluateAssociatedConstraints(unit, selected.function) ==
      false)
    return std::nullopt;

  ASTRewriter::completeDeducedReturnType(unit, selected.function);
  auto type = type_cast<FunctionType>(selected.function->type());
  if (!type) return std::nullopt;
  if (target &&
      !unit->typeTraits().is_reference_compatible(target->functionType, type))
    return std::nullopt;

  return selected;
}

struct OverloadSetDesignator {
  ExpressionAST* expression = nullptr;
  bool takesAddress = false;
};

[[nodiscard]] auto overloadSetDesignatorOf(ExpressionAST* expr)
    -> OverloadSetDesignator {
  auto designator = stripParentheses(expr);
  auto address = ast_cast<UnaryExpressionAST>(designator);
  if (!address || address->op != TokenKind::T_AMP)
    return {.expression = designator};
  return {.expression = stripParentheses(address->expression),
          .takesAddress = true};
}

[[nodiscard]] auto writtenTemplateIdOf(Control* control,
                                       ExpressionAST* designator)
    -> UnqualifiedIdAST* {
  UnqualifiedIdAST* name = nullptr;
  if (auto id = ast_cast<IdExpressionAST>(designator))
    name = id->unqualifiedId;
  else if (auto member = ast_cast<MemberExpressionAST>(designator))
    name = member->unqualifiedId;
  return name_cast<TemplateId>(get_name(control, name)) ? name : nullptr;
}

[[nodiscard]] auto referencedFunctions(TranslationUnit* unit,
                                       ExpressionAST* expr) -> Symbol* {
  auto operand = unit->typeTraits().overload_set_operand(expr->type);
  if (operand.type) return operand.type->symbol();
  auto designator = overloadSetDesignatorOf(expr);
  auto symbol = StandardConversion::namedEntity(designator.expression);
  if (auto overloadSet = symbol_cast<OverloadSetSymbol>(symbol))
    return overloadSet;
  if (!writtenTemplateIdOf(unit->control(), designator.expression))
    return nullptr;
  auto function = symbol_cast<FunctionSymbol>(symbol);
  if (!function) return nullptr;
  if (auto primary = function->primaryTemplateSymbol()) return primary;
  if (function->isTemplatePattern()) return function;
  return nullptr;
}

struct DiscardedValueRead {
  [[nodiscard]] auto reads(ExpressionAST* expr) -> bool {
    return expr && visit(*this, expr);
  }

  [[nodiscard]] auto operator()(ExpressionAST*) -> bool { return false; }

  [[nodiscard]] auto operator()(NestedExpressionAST* ast) -> bool {
    return reads(ast->expression);
  }

  [[nodiscard]] auto operator()(IdExpressionAST*) -> bool { return true; }

  [[nodiscard]] auto operator()(SpliceExpressionAST*) -> bool { return true; }

  [[nodiscard]] auto operator()(MemberExpressionAST*) -> bool { return true; }

  [[nodiscard]] auto operator()(SubscriptExpressionAST* ast) -> bool {
    return !ast->symbol;
  }

  [[nodiscard]] auto operator()(UnaryExpressionAST* ast) -> bool {
    if (ast->symbol) return false;
    return ast->op == TokenKind::T_STAR;
  }

  [[nodiscard]] auto operator()(ConditionalExpressionAST* ast) -> bool {
    if (!reads(ast->iftrueExpression)) return false;
    return reads(ast->iffalseExpression);
  }

  [[nodiscard]] auto operator()(BinaryExpressionAST* ast) -> bool {
    if (ast->symbol) return false;
    if (ast->op == TokenKind::T_COMMA) return reads(ast->rightExpression);
    return ast->op == TokenKind::T_DOT_STAR ||
           ast->op == TokenKind::T_MINUS_GREATER_STAR;
  }
};

}  // namespace

StandardConversion::StandardConversion(TranslationUnit* unit, bool isC)
    : unit_(unit),
      traits(unit),
      control_(unit->control()),
      arena_(unit->arena()),
      isC_(isC) {}

auto StandardConversion::instantiateConversionFunctionTemplate(
    FunctionSymbol* convFunc, const Type* targetType, ExpressionAST* expr)
    -> FunctionSymbol* {
  TemplateArgumentDeduction deduction(unit_);
  auto deducedArgs = deduction.deduceFromConversionTarget(convFunc, targetType);
  if (!deducedArgs.has_value()) return nullptr;

  return ASTRewriter::instantiateOverloadCandidate(
      unit_, *deducedArgs, convFunc, expr->firstSourceLocation(),
      /*argsComplete=*/true);
}

auto StandardConversion::hasUniqueNonVirtualBase(const ClassType* derived,
                                                 const ClassType* base)
    -> bool {
  if (!derived || !base) return false;

  auto derivedClass = derived->symbol();
  auto baseClass = base->symbol();
  if (!derivedClass || !baseClass) return false;

  auto derivedDefinition = derivedClass->resolvedDefinition();
  traits.require_complete_class(derivedDefinition);

  auto baseDefinition = baseClass->resolvedDefinition();
  if (!derivedDefinition->baseSubobjectInfo(baseDefinition).isUniqueSubobject())
    return false;
  return !derivedDefinition->hasVirtualBasePath(baseDefinition);
}

auto StandardConversion::isMemberPointeeConvertible(const Type* source,
                                                    const Type* target)
    -> bool {
  if (traits.is_function(source))
    return traits.is_reference_compatible(target, source);

  return traits.is_qualification_convertible(control_->getPointerType(source),
                                             control_->getPointerType(target));
}

auto StandardConversion::isNullPointerConstant(ExpressionAST* expr) const
    -> bool {
  if (!expr) return false;

  for (;;) {
    if (traits.is_null_pointer(expr->type)) return true;

    if (auto nestedExpr = ast_cast<NestedExpressionAST>(expr)) {
      expr = nestedExpr->expression;
      if (!expr) return false;
      continue;
    }

    if (ast_cast<EqualInitializerAST>(expr) ||
        ast_cast<ParenInitializerAST>(expr)) {
      expr = Initializer{expr}.singleExpression();
      if (!expr) return false;
      continue;
    }

    break;
  }

  if (auto integerLiteral = ast_cast<IntLiteralExpressionAST>(expr))
    return traits.is_integral(integerLiteral->type) &&
           integerLiteral->literal->integerValue() == 0;

  if (!isC_) return false;

  if (auto cast = ast_cast<CastExpressionAST>(expr)) {
    auto pointer = type_cast<PointerType>(cast->type);
    if (pointer &&
        traits.is_same(pointer->elementType(), control_->getVoidType())) {
      expr = cast->expression;
      if (auto conversion = ast_cast<ImplicitCastExpressionAST>(expr);
          conversion &&
          conversion->castKind == ImplicitCastKind::kPointerConversion)
        expr = conversion->expression;
    }
  }

  if (!expr || !traits.is_integral_or_unscoped_enum(expr->type)) return false;
  ASTInterpreter interpreter{unit_};
  auto value = interpreter.evaluate(expr);
  if (!value) return false;
  auto integer = interpreter.toIntegralType(*value, expr->type);
  return integer && std::get<ConstInt>(*integer).isZero();
}

auto StandardConversion::readsValueDirectly(const Type* type) const -> bool {
  if (isC_) return true;
  return !traits.is_class_or_union(
      traits.remove_cv(traits.remove_reference(type)));
}

auto StandardConversion::valueTransformation(ExpressionAST* expr)
    -> std::optional<ImplicitConversionSequence::Step> {
  auto type = traits.remove_reference(expr->type);
  if (traits.is_array(type)) {
    auto kind = type_cast<UnresolvedBoundedArrayType>(type)
                    ? ImplicitCastKind::kLValueToRValueConversion
                    : ImplicitCastKind::kArrayToPointerConversion;
    return ImplicitConversionSequence::Step{
        kind, traits.add_pointer(traits.remove_extent(type))};
  }
  if (traits.is_function(type)) {
    if (is_prvalue(expr)) return std::nullopt;
    return ImplicitConversionSequence::Step{
        ImplicitCastKind::kFunctionToPointerConversion,
        traits.add_pointer(type)};
  }
  if (!is_glvalue(expr)) return std::nullopt;
  if (!traits.is_complete(type)) return std::nullopt;
  if (!readsValueDirectly(type)) return std::nullopt;
  return ImplicitConversionSequence::Step{
      ImplicitCastKind::kLValueToRValueConversion,
      traits.adjusted_cv_type(type)};
}

void StandardConversion::atomicToNonAtomic(ExpressionAST*& expr) {
  if (!traits.is_atomic(expr->type)) return;

  auto cast = ImplicitCastExpressionAST::create(arena_);
  cast->castKind = ImplicitCastKind::kAtomicToNonAtomic;
  cast->expression = expr;
  cast->type = traits.remove_atomic(expr->type);
  cast->valueCategory = ValueCategory::kPrValue;
  adjustCv(cast);
  expr = cast;
}

auto StandardConversion::readsConstantVariable(ImplicitCastExpressionAST* read,
                                               Symbol* variable) -> bool {
  if (traits.is_class_or_union(read->type) || traits.is_volatile(read->type))
    return false;
  return traits.is_usable_in_non_odr_read(variable);
}

void StandardConversion::foldConstantReference(ExpressionAST*& expression) {
  auto id = ast_cast<IdExpressionAST>(expression);
  if (!id) return;
  auto variable = symbol_cast<VariableSymbol>(id->symbol);
  if (!variable || !traits.is_reference(variable->type())) return;
  if (!variable->constValue() || traits.has_static_storage_duration(variable))
    return;

  auto scope = accessingScope();
  auto function = scope ? scope->enclosingFunctionOrSelf() : nullptr;
  if (!function || function == variable->enclosingFunction()) return;
  if (!traits.is_closure_type(function->parent())) return;
  if (!traits.is_usable_in_constant_expressions(variable, function)) return;

  auto address =
      arena_->make<ConstValue>(*traits.constant_initialized_value(variable));
  expression = ConstExpressionAST::create(
      arena_, expression, address, false, ConstantEvaluationKind::kNone,
      nullptr, expression->valueCategory, expression->type);
}

void StandardConversion::foldConstantRead(ExpressionAST*& expression) {
  auto cast = ast_cast<ImplicitCastExpressionAST>(expression);
  if (!cast) return;
  if (cast->castKind != ImplicitCastKind::kLValueToRValueConversion) return;
  if (isDependent(unit_, cast)) return;

  auto operand = stripParentheses(cast->expression);

  if (auto conditional = ast_cast<ConditionalExpressionAST>(operand)) {
    foldConditionalRead(expression, cast, conditional);
    return;
  }

  if (auto comma = ast_cast<BinaryExpressionAST>(operand);
      comma && comma->op == TokenKind::T_COMMA) {
    foldCommaRead(expression, cast, comma);
    return;
  }

  if (auto member = ast_cast<MemberExpressionAST>(operand)) {
    foldStaticMemberRead(expression, cast, member);
    return;
  }

  auto id = ast_cast<IdExpressionAST>(operand);
  if (!id || !readsConstantVariable(cast, id->symbol)) return;

  auto value = ASTInterpreter{unit_}.evaluate(cast);
  if (!value) return;

  auto constExpression = ConstExpressionAST::create(arena_);
  constExpression->expression = cast;
  constExpression->constValue =
      unit_->arena()->make<ConstValue>(std::move(*value));
  constExpression->type = cast->type;
  constExpression->valueCategory = cast->valueCategory;
  expression = constExpression;
}

void StandardConversion::foldStaticMemberRead(ExpressionAST*& expression,
                                              ImplicitCastExpressionAST* read,
                                              MemberExpressionAST* member) {
  auto field = symbol_cast<FieldSymbol>(member->symbol);
  if (!field || !field->isStatic()) return;

  auto id = IdExpressionAST::create(arena_);
  id->unqualifiedId = member->unqualifiedId;
  id->symbol = field;
  id->type = member->type;
  id->valueCategory = member->valueCategory;

  auto value = readOfPotentialResult(read, id);
  if (!ast_cast<ConstExpressionAST>(value)) return;

  auto comma = BinaryExpressionAST::create(arena_);
  comma->leftExpression = member->baseExpression;
  comma->rightExpression = value;
  comma->op = TokenKind::T_COMMA;
  comma->type = value->type;
  comma->valueCategory = value->valueCategory;
  expression = comma;
}

auto StandardConversion::readOfPotentialResult(ImplicitCastExpressionAST* read,
                                               ExpressionAST* operand)
    -> ExpressionAST* {
  auto cast = ImplicitCastExpressionAST::create(arena_);
  cast->castKind = ImplicitCastKind::kLValueToRValueConversion;
  cast->expression = operand;
  cast->type = read->type;
  cast->valueCategory = read->valueCategory;
  ExpressionAST* result = cast;
  foldConstantRead(result);
  return result;
}

void StandardConversion::foldConditionalRead(
    ExpressionAST*& expression, ImplicitCastExpressionAST* read,
    ConditionalExpressionAST* conditional) {
  if (!is_glvalue(conditional->iftrueExpression)) return;
  if (!is_glvalue(conditional->iffalseExpression)) return;

  auto iftrue = readOfPotentialResult(read, conditional->iftrueExpression);
  auto iffalse = readOfPotentialResult(read, conditional->iffalseExpression);
  if (designatesAddressableStorage(conditional)) {
    if (ast_cast<ImplicitCastExpressionAST>(iftrue) &&
        ast_cast<ImplicitCastExpressionAST>(iffalse))
      return;
  }

  auto copy = ConditionalExpressionAST::create(arena_);
  copy->condition = conditional->condition;
  copy->questionLoc = conditional->questionLoc;
  copy->iftrueExpression = iftrue;
  copy->colonLoc = conditional->colonLoc;
  copy->iffalseExpression = iffalse;
  copy->type = read->type;
  copy->valueCategory = read->valueCategory;
  expression = copy;
}

void StandardConversion::foldCommaRead(ExpressionAST*& expression,
                                       ImplicitCastExpressionAST* read,
                                       BinaryExpressionAST* comma) {
  if (!is_glvalue(comma->rightExpression)) return;

  auto right = readOfPotentialResult(read, comma->rightExpression);
  if (designatesAddressableStorage(comma) &&
      ast_cast<ImplicitCastExpressionAST>(right))
    return;

  auto copy = BinaryExpressionAST::create(arena_);
  copy->leftExpression = comma->leftExpression;
  copy->opLoc = comma->opLoc;
  copy->rightExpression = right;
  copy->op = TokenKind::T_COMMA;
  copy->type = read->type;
  copy->valueCategory = read->valueCategory;
  expression = copy;
}

auto StandardConversion::arithmeticPromotion(ExpressionAST*& expr) -> bool {
  if (!is_prvalue(expr)) return false;
  if (!expr->type) return false;

  auto promotedType = traits.promoted_arithmetic_type(expr->type);
  if (traits.is_same(promotedType, expr->type)) return false;

  auto kind = traits.is_floating_point(expr->type)
                  ? ImplicitCastKind::kFloatingPointPromotion
                  : ImplicitCastKind::kIntegralPromotion;
  wrapWithImplicitCast(kind, promotedType, expr);
  return true;
}

auto StandardConversion::floatingPointPromotion(ExpressionAST*& expr) -> bool {
  if (!is_prvalue(expr)) return false;
  if (!traits.is_floating_point(expr->type)) return false;
  auto destinationType = control_->getDoubleType();
  if (!traits.is_floating_point_promotion(expr->type, destinationType))
    return false;
  wrapWithImplicitCast(ImplicitCastKind::kFloatingPointPromotion,
                       destinationType, expr);
  return true;
}

auto StandardConversion::arithmeticConversionKind(const Type* source,
                                                  const Type* target) const
    -> std::optional<ImplicitCastKind> {
  if (!traits.is_arithmetic_or_unscoped_enum(source)) return std::nullopt;
  if (!traits.is_arithmetic(target)) return std::nullopt;
  if (traits.is_same(source, target)) return ImplicitCastKind::kIdentity;
  if (traits.is_same(target, control_->getBoolType()))
    return ImplicitCastKind::kBooleanConversion;
  if (traits.is_integral_promotion(source, target))
    return ImplicitCastKind::kIntegralPromotion;
  if (traits.is_floating_point_promotion(source, target))
    return ImplicitCastKind::kFloatingPointPromotion;
  if (traits.is_integral_or_unscoped_enum(source) && traits.is_integral(target))
    return ImplicitCastKind::kIntegralConversion;
  if (traits.is_floating_point(source) && traits.is_floating_point(target))
    return ImplicitCastKind::kFloatingPointConversion;
  return ImplicitCastKind::kFloatingIntegralConversion;
}

void StandardConversion::adjustCv(ExpressionAST* expr) {
  if (!is_prvalue(expr)) return;
  expr->type = traits.adjusted_cv_type(expr->type);
}

auto StandardConversion::bindDesignatedFunction(ExpressionAST* expr) -> bool {
  if (!expr) return true;
  auto overloadSet = symbol_cast<OverloadSetSymbol>(namedEntity(expr));
  if (auto function = designatedFunction(overloadSet)) {
    setResolvedFunction(expr, function);
    return true;
  }
  auto operand = traits.overload_set_operand(expr->type);
  if (!operand.type) return true;
  if (auto function = resolveOverloadSet(expr)) {
    applyResolvedFunction(expr, function);
    if (checker_)
      checker_->deferImmediateReference(
          overloadSetDesignatorOf(expr).expression);
    return true;
  }
  error(get_name_location(overloadSetDesignatorOf(expr).expression),
        std::format("overload set '{}' does not select exactly one function",
                    to_diag_string(operand.type->symbol()->name())));
  expr->type = nullptr;
  return false;
}

void StandardConversion::error(SourceLocation loc, std::string message) {
  if (checker_) {
    checker_->error(loc, std::move(message));
    return;
  }
  unit_->error(loc, std::move(message));
}

void StandardConversion::prepareOperand(ExpressionAST*& expr) {
  if (!bindDesignatedFunction(expr)) return;
  if (auto step = valueTransformation(expr)) {
    if (step->kind == ImplicitCastKind::kFunctionToPointerConversion) {
      auto function = designatedFunction(namedEntity(expr));
      if (function && !hasConstantTrueEnableIfConditions(unit_, function)) {
        error(expr->firstSourceLocation(),
              "cannot take the address of a function whose enable_if "
              "conditions are not constant true");
        return;
      }
      requireNamedFunction(expr);
    }
    wrapWithImplicitCast(step->kind, step->type, expr);
    atomicToNonAtomic(expr);
  }
  adjustCv(expr);
}

void StandardConversion::prepareConstantValueOperand(ExpressionAST*& expr) {
  if (unit_->language() != LanguageKind::kCXX) return;
  if (!expr || !expr->type || isDependent(unit_, expr->type)) return;
  prepareOperand(expr);
}

void StandardConversion::promoteOperand(ExpressionAST*& expr) {
  prepareOperand(expr);
  (void)arithmeticPromotion(expr);
  (void)floatingPointPromotion(expr);
}

void StandardConversion::discardedValue(ExpressionAST*& expr) {
  if (!expr || !expr->type) return;
  if (isDependent(unit_, expr)) return;
  if (!bindDesignatedFunction(expr)) return;
  checkTemporaryObject(expr);
  if (!traits.is_volatile(expr->type)) return;
  if (!DiscardedValueRead{}.reads(expr)) return;
  if (traits.is_class_or_union(traits.remove_reference(expr->type))) {
    copyDiscardedClass(expr);
    return;
  }
  auto step = valueTransformation(expr);
  if (!step || step->kind != ImplicitCastKind::kLValueToRValueConversion)
    return;
  wrapWithImplicitCast(step->kind, step->type, expr);
  atomicToNonAtomic(expr);
}

void StandardConversion::checkTemporaryObject(ExpressionAST* expr) {
  if (!checker_ || !is_prvalue(expr) || isDependent(unit_, expr)) return;
  checker_->checkPotentiallyInvokedDestructor(expr->type,
                                              expr->firstSourceLocation());
}

void StandardConversion::checkInitializedObject(
    const ImplicitConversionSequence& conversion, ExpressionAST* initializer) {
  if (conversion.binding.bindsToTemporary()) {
    checkTemporaryObject(initializer);
    return;
  }
  if (!checker_) return;
  checker_->checkPotentiallyInvokedDestructor(
      conversion.destinationType, initializer->firstSourceLocation());
}

void StandardConversion::passThroughEllipsis(ExpressionAST*& argument) {
  promoteOperand(argument);
  if (!checker_) return;
  checker_->checkPotentiallyInvokedDestructor(argument->type,
                                              argument->firstSourceLocation());
}

void StandardConversion::copyDiscardedClass(ExpressionAST*& expr) {
  auto sequence =
      computeConversionSequence(expr, traits.remove_reference(expr->type));
  if (!sequence.copyConstructor) return;
  applyConversionSequence(sequence, expr);
  (void)temporaryMaterialization(expr);
}

void StandardConversion::decayOperand(ExpressionAST*& expr) {
  auto type = traits.remove_reference(expr->type);
  if (!traits.is_array(type) && !traits.is_function(type)) return;
  prepareOperand(expr);
}

auto StandardConversion::temporaryMaterialization(ExpressionAST*& expr)
    -> bool {
  if (!is_prvalue(expr)) return false;

  checkTemporaryObject(expr);

  auto cast = ImplicitCastExpressionAST::create(arena_);
  cast->castKind = ImplicitCastKind::kTemporaryMaterializationConversion;
  cast->expression = expr;
  cast->type = traits.remove_reference(expr->type);
  cast->valueCategory = ValueCategory::kXValue;
  expr = cast;

  ASTRewriter::requireDestructorOfType(unit_, cast->type);

  return true;
}

auto StandardConversion::convertImplicitly(
    ExpressionAST*& expr, const Type* destinationType,
    InitializationKind initializationKind) -> bool {
  if (!expr || !expr->type) return false;
  if (!destinationType) return false;

  auto seq =
      computeConversionSequence(expr, destinationType, initializationKind);
  if (!seq) return false;
  if (seq.form == ConversionSequenceForm::kAmbiguous) return false;
  if (seq.requiresCopyConstruction && !seq.copyConstructor) return false;

  applyConversionSequence(seq, expr);
  if (seq.binding.bindsToTemporary()) checkTemporaryObject(expr);
  adjustCv(expr);
  if (checker_) checker_->evaluateImmediateInvocation(&expr);
  return true;
}

auto StandardConversion::constructClassByDirectInitialization(
    ExpressionAST*& expr, const Type* classType) -> bool {
  if (!expr || !expr->type) return false;

  auto target = unqualified_cast<ClassType>(traits.remove_cv(classType));
  if (!target || !target->symbol()) return false;

  auto classSymbol = target->symbol()->resolvedDefinition();
  traits.require_complete_class(classSymbol);

  OverloadResolution resolution{unit_};
  auto resolved = resolution.resolveConstructor(
      classSymbol, {expr}, InitializationKind::kDirectInitialization);
  if (!resolved) return false;

  wrapWithImplicitCast(ImplicitCastKind::kUserDefinedConversion,
                       traits.remove_cv(classType), expr);
  recordUserDefinedConversion(ast_cast<ImplicitCastExpressionAST>(expr),
                              resolved.selected());
  ASTRewriter::requireDestructorOfType(unit_, classType);
  return true;
}

auto StandardConversion::convertClassOperand(ExpressionAST*& expr,
                                             ClassOperandTarget target)
    -> bool {
  if (!expr || !expr->type) return false;

  auto classType = type_cast<ClassType>(traits.remove_cvref(expr->type));
  if (!classType || !classType->symbol()) return false;

  auto classSymbol = classType->symbol();
  traits.require_complete_class(classSymbol);

  auto allowed = [&](const Type* declared) -> const Type* {
    switch (target) {
      case ClassOperandTarget::kIntegralOrEnumeration: {
        auto value = traits.remove_cvref(declared);
        if (traits.is_integral_or_enum(value)) return value;
        return nullptr;
      }
      case ClassOperandTarget::kIntegralOrUnscopedEnumeration: {
        auto value = traits.remove_cvref(declared);
        if (traits.is_integral_or_unscoped_enum(value)) return value;
        return nullptr;
      }
      case ClassOperandTarget::kPointerToObject: {
        auto value = traits.remove_cvref(declared);
        auto pointer = type_cast<PointerType>(value);
        if (pointer && traits.is_object(pointer->elementType())) return value;
        return nullptr;
      }
    }
    return nullptr;
  };

  std::vector<const Type*> targets;
  for (auto function : classSymbol->visibleConversionFunctions()) {
    if (function->isExplicit()) continue;
    auto functionType = type_cast<FunctionType>(function->type());
    if (!functionType || !functionType->returnType()) continue;
    if (function->isTemplatePattern()) continue;
    auto candidate = allowed(functionType->returnType());
    if (!candidate) continue;
    const auto known = std::ranges::any_of(targets, [&](auto existing) {
      return traits.is_same(existing, candidate);
    });
    if (!known) targets.push_back(candidate);
  }

  if (targets.size() != 1) return false;
  return convertImplicitly(expr, targets.front());
}

auto StandardConversion::canSplatIntoVector(ExpressionAST* expr,
                                            const VectorType* vectorType)
    -> bool {
  if (vectorType->vectorKind() == VectorKind::kExt)
    return canSplatIntoExtVector(traits.remove_cv(expr->type),
                                 traits.remove_cv(vectorType->elementType()));
  return canSplatIntoGnuVector(expr,
                               traits.remove_cv(vectorType->elementType()));
}

auto StandardConversion::canSplatIntoExtVector(const Type* scalarType,
                                               const Type* elementType)
    -> bool {
  if (traits.is_integral(elementType)) return traits.is_integral(scalarType);
  if (traits.is_floating_point(elementType))
    return traits.is_integral(scalarType) ||
           traits.is_floating_point(scalarType);
  return false;
}

auto StandardConversion::integerTypeOrder(const Type* a, const Type* b) -> int {
  a = traits.remove_cv(a);
  b = traits.remove_cv(b);
  if (traits.is_same(a, b)) return 0;
  auto rankA = traits.integer_conversion_rank(a);
  auto rankB = traits.integer_conversion_rank(b);
  const auto unsignedA = !traits.is_signed(a);
  const auto unsignedB = !traits.is_signed(b);
  if (unsignedA == unsignedB)
    return rankA == rankB ? 0 : rankA > rankB ? 1 : -1;
  if (unsignedA) return rankA >= rankB ? 1 : -1;
  return rankB >= rankA ? -1 : 1;
}

auto StandardConversion::canSplatIntoGnuVector(ExpressionAST* expr,
                                               const Type* elementType)
    -> bool {
  auto scalarType = traits.remove_cv(expr->type);
  if (!traits.is_arithmetic(scalarType) || !traits.is_arithmetic(elementType))
    return false;

  auto layout = control_->memoryLayout();
  auto bitsOf = [&](const Type* type) -> std::uint64_t {
    return layout->sizeOf(type).value_or(0) * 8;
  };
  auto value = isDependent(unit_, expr) ? std::nullopt
                                        : ASTInterpreter{unit_}.evaluate(expr);

  if (traits.is_integral(elementType) && traits.is_integral(scalarType)) {
    auto order = integerTypeOrder(elementType, scalarType);
    if (order == 0) return true;
    auto integer = value ? std::get_if<ConstInt>(&*value) : nullptr;
    if (!integer) return order > 0;
    auto significantBits = [](const ConstInt& number) -> std::uint64_t {
      auto magnitude = number.isNegative()
                           ? ~static_cast<ConstInt::UWide>(number.toWide())
                           : number.toUWide();
      std::uint64_t bits = 0;
      while (magnitude) {
        ++bits;
        magnitude >>= 1;
      }
      return number.isNegative() ? bits + 1 : bits;
    };
    const auto bits = significantBits(*integer);
    const auto elementBits = bitsOf(elementType);
    if (order < 0 && elementBits < bits) return false;
    return traits.is_signed(scalarType) == traits.is_signed(elementType) ||
           bits <= elementBits;
  }

  if (traits.is_integral(elementType))
    return bitsOf(elementType) == bitsOf(scalarType);

  auto format = layout->floatingPointFormat(elementType);
  if (!format) return false;

  if (traits.is_floating_point(scalarType)) {
    auto real = value ? ASTInterpreter{unit_}.toDouble(*value) : std::nullopt;
    if (!real)
      return traits.floating_point_conversion_order(elementType, scalarType) !=
             std::partial_ordering::less;
    return format->value(format->representation(*real)) == *real;
  }

  auto integer = value ? std::get_if<ConstInt>(&*value) : nullptr;
  if (!integer)
    return bitsOf(scalarType) <=
           static_cast<std::uint64_t>(format->significandDigits);
  return integer->magnitudeFitsInUIntMax() &&
         format->representsInteger(integer->toIntMax());
}

auto StandardConversion::vectorOperandConversion(ExpressionAST*& expr,
                                                 ExpressionAST*& other)
    -> std::optional<const Type*> {
  auto leftVector = unqualified_cast<VectorType>(expr->type);
  auto rightVector = unqualified_cast<VectorType>(other->type);

  if (!leftVector && !rightVector) return std::nullopt;

  if (leftVector && rightVector) {
    if (traits.is_same(unqualified_type(expr->type),
                       unqualified_type(other->type)))
      return static_cast<const Type*>(leftVector);

    const auto width = traits.vector_width_in_bytes(leftVector);
    if (!width || width != traits.vector_width_in_bytes(rightVector))
      return nullptr;

    const bool leftIsExt = leftVector->vectorKind() == VectorKind::kExt;
    const bool rightIsExt = rightVector->vectorKind() == VectorKind::kExt;

    const VectorType* common =
        rightIsExt && !leftIsExt ? rightVector : leftVector;

    wrapWithImplicitCast(ImplicitCastKind::kVectorConversion, common, expr);
    wrapWithImplicitCast(ImplicitCastKind::kVectorConversion, common, other);

    return static_cast<const Type*>(common);
  }

  auto vectorType = leftVector ? leftVector : rightVector;
  auto& scalar = leftVector ? other : expr;

  if (!canSplatIntoVector(scalar, vectorType)) return nullptr;
  if (!splatOperand(scalar, vectorType)) return nullptr;
  return static_cast<const Type*>(vectorType);
}

auto StandardConversion::isVectorBooleanConversion(const VectorType* source,
                                                   const VectorType* target)
    -> bool {
  return source->elementCount() == target->elementCount() &&
         traits.is_bool(target->elementType()) &&
         !traits.is_bool(source->elementType()) &&
         traits.is_integral(source->elementType());
}

auto StandardConversion::splatOperand(ExpressionAST*& expr,
                                      const VectorType* vectorType) -> bool {
  if (!convertArithmetic(expr, vectorType->elementType())) return false;
  wrapWithImplicitCast(ImplicitCastKind::kVectorSplat, vectorType, expr);
  return true;
}

auto StandardConversion::usualArithmeticConversion(ExpressionAST*& expr,
                                                   ExpressionAST*& other)
    -> const Type* {
  prepareOperand(expr);
  prepareOperand(other);

  if (auto vectorType = vectorOperandConversion(expr, other))
    return *vectorType;

  auto common = commonArithmeticType(expr->type, other->type);
  if (!common) return nullptr;

  const auto operandType = [&](ExpressionAST* operand) {
    if (traits.is_complex(operand->type)) return common;
    return traits.is_complex(common) ? traits.complex_element_type(common)
                                     : common;
  };

  if (!convertArithmetic(expr, operandType(expr))) return nullptr;
  if (!convertArithmetic(other, operandType(other))) return nullptr;

  return common;
}

auto StandardConversion::commonFloatingPointType(const Type* a, const Type* b)
    -> const Type* {
  if (traits.is_same(a, b)) return a;
  if (!traits.is_floating_point(a)) return b;
  if (!traits.is_floating_point(b)) return a;

  const auto order = traits.floating_point_conversion_order(a, b);
  if (order == std::partial_ordering::unordered) return nullptr;
  if (order == std::partial_ordering::greater) return a;
  if (order == std::partial_ordering::less) return b;

  const auto subrankA = traits.floating_point_conversion_subrank(a);
  const auto subrankB = traits.floating_point_conversion_subrank(b);
  return subrankA >= subrankB ? a : b;
}

auto StandardConversion::commonArithmeticType(const Type* a, const Type* b)
    -> const Type* {
  a = traits.remove_cv(a);
  b = traits.remove_cv(b);
  if (!traits.is_arithmetic_or_unscoped_enum(a)) return nullptr;
  if (!traits.is_arithmetic_or_unscoped_enum(b)) return nullptr;

  if (!isC_ && unit_->rejectsEnumerationArithmeticConversions()) {
    if (traits.is_enum(a) && !traits.is_same(a, b)) {
      if (traits.is_enum(b) || traits.is_floating_point(b)) return nullptr;
    }
    if (traits.is_enum(b) && traits.is_floating_point(a)) return nullptr;
  }

  if (traits.is_complex(a) || traits.is_complex(b)) {
    auto commonReal = commonArithmeticType(traits.complex_element_type(a),
                                           traits.complex_element_type(b));
    if (!commonReal) return nullptr;
    return control_->getComplexType(commonReal);
  }
  a = traits.promoted_arithmetic_type(a);
  b = traits.promoted_arithmetic_type(b);
  if (traits.is_floating_point(a) || traits.is_floating_point(b))
    return commonFloatingPointType(a, b);
  if (traits.is_same(a, b)) return a;
  auto rankA = traits.integer_conversion_rank(a);
  auto rankB = traits.integer_conversion_rank(b);
  if (traits.is_unsigned(a) == traits.is_unsigned(b))
    return rankA >= rankB ? a : b;
  auto unsignedType = traits.is_unsigned(a) ? a : b;
  auto signedType = traits.is_unsigned(a) ? b : a;
  if (traits.integer_conversion_rank(unsignedType) >=
      traits.integer_conversion_rank(signedType))
    return unsignedType;
  if (traits.represents_all_values_of(signedType, unsignedType))
    return signedType;
  return traits.make_unsigned(signedType);
}

auto StandardConversion::convertArithmetic(ExpressionAST*& expr,
                                           const Type* destinationType)
    -> bool {
  if (traits.is_same(expr->type, destinationType)) return true;

  if (traits.is_complex(destinationType)) {
    if (traits.is_complex(expr->type)) {
      wrapWithImplicitCast(ImplicitCastKind::kComplexConversion,
                           destinationType, expr);
      return true;
    }
    wrapWithImplicitCast(ImplicitCastKind::kRealToComplexConversion,
                         destinationType, expr);
    return true;
  }

  if (traits.is_complex(expr->type)) {
    wrapWithImplicitCast(ImplicitCastKind::kComplexToRealConversion,
                         destinationType, expr);
    return true;
  }

  auto kind = arithmeticConversionKind(expr->type, destinationType);
  if (!kind || !is_prvalue(expr)) return false;
  wrapWithImplicitCast(*kind, destinationType, expr);
  return true;
}

auto StandardConversion::compositeBlockPointerType(const Type* left,
                                                   const Type* right)
    -> const Type* {
  auto leftBlock = traits.remove_cv(left);
  auto rightBlock = traits.remove_cv(right);
  if (traits.is_block_pointer(leftBlock) &&
      traits.is_block_pointer(rightBlock)) {
    if (traits.is_same(leftBlock, rightBlock)) return leftBlock;
    if (isC_ && traits.is_compatible(leftBlock, rightBlock)) return leftBlock;
    return nullptr;
  }
  if (!isC_) return nullptr;
  auto pointer = unqualified_cast<PointerType>(
      traits.is_block_pointer(leftBlock) ? rightBlock : leftBlock);
  if (!pointer || !traits.is_void(pointer->elementType())) return nullptr;
  return control_->getPointerType(control_->getVoidType());
}

auto StandardConversion::compositeVoidPointerType(const Type* left,
                                                  const Type* right)
    -> const Type* {
  auto leftPointer = type_cast<PointerType>(left);
  auto rightPointer = type_cast<PointerType>(right);
  if (!leftPointer || !rightPointer) return nullptr;

  auto leftElement = leftPointer->elementType();
  auto rightElement = rightPointer->elementType();
  if (address_space(leftElement) != address_space(rightElement)) return nullptr;

  auto leftIsVoid = traits.is_void(leftElement);
  auto rightIsVoid = traits.is_void(rightElement);
  if (!leftIsVoid && !rightIsVoid) return nullptr;

  auto otherElement = leftIsVoid ? rightElement : leftElement;
  if (!traits.is_void(otherElement) && !traits.is_object(otherElement))
    return nullptr;

  auto cv = cv_qualifiers(leftElement) | cv_qualifiers(rightElement);
  return control_->getPointerType(traits.add_qualifiers(
      control_->getVoidType(), cv, address_space(leftElement)));
}

auto StandardConversion::compositeFunctionPointerType(const Type* left,
                                                      const Type* right)
    -> const Type* {
  auto leftPointer = type_cast<PointerType>(left);
  auto rightPointer = type_cast<PointerType>(right);
  if (leftPointer && rightPointer) {
    auto leftFunction = type_cast<FunctionType>(leftPointer->elementType());
    auto rightFunction = type_cast<FunctionType>(rightPointer->elementType());
    if (!leftFunction || !rightFunction) return nullptr;
    auto functionType = traits.remove_noexcept(leftFunction);
    if (!traits.is_same(functionType, traits.remove_noexcept(rightFunction)))
      return nullptr;
    return control_->getPointerType(functionType);
  }

  auto leftMember = decomposeMemberPointer(traits.remove_cv(left));
  auto rightMember = decomposeMemberPointer(traits.remove_cv(right));
  if (!leftMember || !rightMember) return nullptr;

  auto leftFunction = type_cast<FunctionType>(leftMember.pointeeType);
  auto rightFunction = type_cast<FunctionType>(rightMember.pointeeType);
  if (!leftFunction || !rightFunction) return nullptr;
  if (!traits.is_same(leftMember.classType, rightMember.classType))
    return nullptr;

  auto functionType =
      type_cast<FunctionType>(traits.remove_noexcept(leftFunction));
  if (!traits.is_same(functionType, traits.remove_noexcept(rightFunction)))
    return nullptr;

  return control_->getMemberFunctionPointerType(leftMember.classType,
                                                functionType);
}

auto StandardConversion::compositeClassAdjustedType(const Type* type,
                                                    const Type* classType)
    -> const Type* {
  if (auto pointerType = type_cast<PointerType>(type)) {
    auto element = pointerType->elementType();
    return control_->getPointerType(traits.add_qualifiers(
        classType, cv_qualifiers(element), address_space(element)));
  }

  auto member = decomposeMemberPointer(traits.remove_cv(type));
  if (!member) return type;

  return control_->getMemberPointerType(classType, member.pointeeType);
}

auto StandardConversion::compositePointerClassType(const Type* left,
                                                   const Type* right,
                                                   bool contravariant)
    -> const Type* {
  auto leftUnqualified = traits.remove_cv(left);
  auto rightUnqualified = traits.remove_cv(right);

  if (traits.is_same(leftUnqualified, rightUnqualified)) return nullptr;

  auto base = leftUnqualified;
  auto derived = rightUnqualified;
  if (traits.is_base_of(rightUnqualified, leftUnqualified)) {
    base = rightUnqualified;
    derived = leftUnqualified;
  } else if (!traits.is_base_of(leftUnqualified, rightUnqualified)) {
    return nullptr;
  }

  return contravariant ? derived : base;
}

void StandardConversion::normalizeCompositePointerClass(const Type*& left,
                                                        const Type*& right) {
  auto leftPointer = type_cast<PointerType>(left);
  auto rightPointer = type_cast<PointerType>(right);

  if (leftPointer && rightPointer) {
    auto classType = compositePointerClassType(leftPointer->elementType(),
                                               rightPointer->elementType(),
                                               /*contravariant=*/false);
    if (!classType) return;
    left = compositeClassAdjustedType(left, classType);
    right = compositeClassAdjustedType(right, classType);
    return;
  }

  auto leftMember = decomposeMemberPointer(traits.remove_cv(left));
  auto rightMember = decomposeMemberPointer(traits.remove_cv(right));
  if (!leftMember || !rightMember) return;

  auto classType =
      compositePointerClassType(leftMember.classType, rightMember.classType,
                                /*contravariant=*/true);
  if (!classType) return;
  left = compositeClassAdjustedType(left, classType);
  right = compositeClassAdjustedType(right, classType);
}

auto StandardConversion::compositePointerType(ExpressionAST*& expr,
                                              ExpressionAST*& other)
    -> const Type* {
  if (traits.is_null_pointer(expr->type) && traits.is_null_pointer(other->type))
    return control_->getNullptrType();

  if (isNullPointerConstant(expr)) return other->type;
  if (isNullPointerConstant(other)) return expr->type;

  return compositePointerType(expr->type, other->type);
}

auto StandardConversion::compositePointerType(const Type* left,
                                              const Type* right)
    -> const Type* {
  if (traits.is_block_pointer(left) || traits.is_block_pointer(right))
    return compositeBlockPointerType(left, right);

  if (auto type = compositeVoidPointerType(left, right)) return type;

  normalizeCompositePointerClass(left, right);

  if (auto type = compositeFunctionPointerType(left, right)) return type;

  if (!traits.is_similar(left, right)) return nullptr;

  return traits.qualification_combined_type(left, right);
}

auto StandardConversion::computeConversionSequence(
    ExpressionAST* expr, const Type* targetType,
    InitializationKind initializationKind, ConversionContext context)
    -> ImplicitConversionSequence {
  auto sequence = computeConversionSequenceSteps(expr, targetType,
                                                 initializationKind, context);
  sequence.initializationKind = initializationKind;

  if (!sequence) return sequence;

  if (sequence.form == ConversionSequenceForm::kStandard &&
      !sequence.binding.binds())
    bindResultToReference(sequence, targetType, ValueCategory::kPrValue);

  appendTemporaryMaterialization(sequence);

  return sequence;
}

void StandardConversion::appendTemporaryMaterialization(
    ImplicitConversionSequence& sequence) {
  if (!sequence.binding.bindsToTemporary()) return;
  if (sequence.udc.secondTarget) return;

  auto referencedType = sequence.binding.referencedType;
  if (!referencedType) return;
  if (traits.is_class_or_union(referencedType) ||
      traits.is_array(referencedType))
    return;

  sequence.steps.push_back(
      {ImplicitCastKind::kTemporaryMaterializationConversion, referencedType});
}

auto StandardConversion::directReferenceBindingCastKind(
    const Type* referencedType, const Type* sourceType) -> ImplicitCastKind {
  auto target = traits.remove_cv(referencedType);
  auto source = traits.remove_cv(sourceType);

  if (traits.is_same(source, target)) {
    if (cv_qualifiers(referencedType) == cv_qualifiers(sourceType))
      return ImplicitCastKind::kIdentity;
    return ImplicitCastKind::kQualificationConversion;
  }

  if (traits.is_base_of(target, source))
    return ImplicitCastKind::kDerivedToBaseConversion;

  if (traits.is_function(target))
    return ImplicitCastKind::kFunctionPointerConversion;
  return ImplicitCastKind::kQualificationConversion;
}

void StandardConversion::appendDirectBindingSteps(
    ImplicitConversionSequence& seq, const Type* referencedType,
    const Type* sourceType, ValueCategory sourceValueCategory) {
  auto castKind = directReferenceBindingCastKind(referencedType, sourceType);

  if (sourceValueCategory != ValueCategory::kPrValue) {
    seq.steps.push_back({castKind, referencedType});
    return;
  }

  if (castKind != ImplicitCastKind::kDerivedToBaseConversion) {
    seq.steps.push_back({ImplicitCastKind::kIdentity, referencedType});
    return;
  }

  seq.steps.push_back(
      {ImplicitCastKind::kTemporaryMaterializationConversion, sourceType});
  seq.steps.push_back({castKind, referencedType});
}

auto StandardConversion::directReferenceBinding(
    ImplicitConversionSequence sequence, ValueCategory category)
    -> ImplicitConversionSequence {
  bindResultToReference(sequence, sequence.destinationType, category);
  sequence.binding.isDirect = true;
  sequence.form = ConversionSequenceForm::kStandard;
  appendDirectBindingSteps(sequence, sequence.binding.referencedType,
                           traits.remove_reference(sequence.sourceType),
                           category);
  return sequence;
}

auto StandardConversion::referenceBinding(const Type* targetType,
                                          const Type* sourceUnadjustedType,
                                          ValueCategory valueCategory,
                                          NonAddressableDesignation designation)
    -> std::optional<ImplicitConversionSequence> {
  const Type* referencedType = nullptr;
  bool isRvalueReference = false;

  if (auto rvalueRef = type_cast<RvalueReferenceType>(targetType)) {
    referencedType = rvalueRef->elementType();
    isRvalueReference = true;
  } else if (auto lvalueRef = type_cast<LvalueReferenceType>(targetType)) {
    referencedType = lvalueRef->elementType();
  } else {
    return std::nullopt;
  }

  auto sourceType = traits.remove_reference(sourceUnadjustedType);
  const bool sourceIsLvalue = valueCategory == ValueCategory::kLValue;
  const bool referenceCompatible =
      traits.is_reference_compatible(referencedType, sourceType);
  const bool bindsDirectly =
      referenceCompatible && designation == NonAddressableDesignation::kNone;

  ImplicitConversionSequence seq;
  seq.sourceType = sourceUnadjustedType;
  seq.destinationType = targetType;
  seq.binding.isRvalueRef = isRvalueReference;

  if (!isRvalueReference && sourceIsLvalue && bindsDirectly)
    return directReferenceBinding(seq, ValueCategory::kLValue);

  const bool convertsThroughConversionFunction =
      traits.is_class_or_union(traits.remove_cv(sourceType)) &&
      !traits.is_reference_related(referencedType, sourceType);

  if (convertsThroughConversionFunction) return std::nullopt;

  const auto referencedCv = cv_qualifiers(referencedType);

  if (!isRvalueReference &&
      (!has_const(referencedCv) || has_volatile(referencedCv)))
    return seq;

  if (bindsDirectly && (!sourceIsLvalue || traits.is_function(sourceType)))
    return directReferenceBinding(seq, valueCategory);

  if (traits.is_reference_related(referencedType, sourceType)) {
    if (isRvalueReference && sourceIsLvalue) return seq;
    if (!is_at_least_as_cv_qualified(referencedCv, cv_qualifiers(sourceType)))
      return seq;
    if (address_space(referencedType) != address_space(sourceType)) return seq;
  }

  return std::nullopt;
}

auto StandardConversion::addressSpaceGenericBinding(FunctionSymbol* function,
                                                    ExpressionAST* argument,
                                                    const Type* parameterType)
    -> ImplicitConversionSequence {
  auto referencedType = traits.remove_reference(parameterType);
  if (referencedType == parameterType || !is_glvalue(argument)) return {};
  auto sourceType = traits.remove_reference(argument->type);
  if (address_space(sourceType) == address_space(referencedType)) return {};
  if (!traits.is_address_space_generic_member(function)) return {};
  auto converted =
      traits.add_qualifiers(traits.remove_address_space(sourceType),
                            CvQualifiers::kNone, address_space(referencedType));
  auto binding =
      referenceBinding(parameterType, converted, argument->valueCategory,
                       nonAddressableDesignation(argument));
  if (!binding || !*binding) return {};
  binding->sourceType = argument->type;
  binding->steps.insert(binding->steps.begin(),
                        {ImplicitCastKind::kAddressSpaceConversion, converted});
  return *binding;
}

auto StandardConversion::parameterConversionSequence(
    FunctionSymbol* function, ExpressionAST* argument,
    const Type* parameterType, InitializationKind initializationKind,
    ConversionContext context) -> ImplicitConversionSequence {
  auto sequence = computeConversionSequence(argument, parameterType,
                                            initializationKind, context);
  if (sequence) return sequence;
  return addressSpaceGenericBinding(function, argument, parameterType);
}

void StandardConversion::convertObjectAddressSpace(ExpressionAST*& object,
                                                   FunctionSymbol* function) {
  if (!object || !is_glvalue(object)) return;
  if (!address_space(object->type) ||
      !traits.is_address_space_generic_member(function))
    return;
  wrapWithImplicitCast(ImplicitCastKind::kAddressSpaceConversion,
                       traits.remove_address_space(object->type), object);
}

auto StandardConversion::isDesignatedInitializerList(
    BracedInitListAST* bracedInitList) const -> bool {
  for (auto it = bracedInitList->expressionList; it; it = it->next) {
    if (ast_cast<DesignatedInitializerClauseAST>(it->value)) return true;
  }
  return false;
}

auto StandardConversion::classListInitializationSequence(
    ImplicitConversionSequence sequence, const Type* targetType)
    -> ImplicitConversionSequence {
  auto type = traits.remove_cvref(targetType);
  sequence.form = ConversionSequenceForm::kUserDefined;
  sequence.udc.aggregateInitializedClass = type;
  return completedSequence(std::move(sequence), ImplicitCastKind::kIdentity,
                           type);
}

auto StandardConversion::aggregateListInitializationSequence(
    ImplicitConversionSequence sequence, BracedInitListAST* initializer,
    const Type* targetType) -> ImplicitConversionSequence {
  auto conversion =
      aggregateListConversion(initializer, traits.remove_cvref(targetType));
  if (!conversion.viable) return sequence;
  sequence.list.narrowsElement = conversion.narrows;
  return classListInitializationSequence(sequence, targetType);
}

auto StandardConversion::listElementSequence(
    ExpressionAST* element, const Type* targetType,
    InitializationKind initializationKind) -> ImplicitConversionSequence {
  auto sequence =
      computeConversionSequence(element, targetType, initializationKind);
  sequence.list.isListInitialization = true;
  sequence.list.fromSingleElement = bool(sequence);
  sequence.list.elementCount = 1;
  sequence.list.narrowsElement = traits.is_narrowing_list_element(
      element, traits.remove_cvref(targetType));
  return sequence;
}

auto StandardConversion::listInitializationSequence(
    BracedInitListAST* bracedInitList, const Type* targetType,
    InitializationKind initializationKind, ConversionContext context)
    -> ImplicitConversionSequence {
  ImplicitConversionSequence seq;
  seq.destinationType = targetType;
  seq.list.isListInitialization = true;

  auto referencedType = traits.remove_reference(targetType);
  if (referencedType != targetType) {
    if (auto element =
            listReferenceBindingElement(traits, referencedType, bracedInitList))
      return listElementSequence(element, targetType, initializationKind);

    auto binding =
        referenceBinding(targetType, referencedType, ValueCategory::kPrValue,
                         NonAddressableDesignation::kNone);
    if (!binding || !*binding) return seq;

    auto temporary = listInitializationSequence(
        bracedInitList, referencedType,
        InitializationKind::kCopyListInitialization, context);
    if (!temporary) return seq;
    temporary.destinationType = targetType;
    bindResultToReference(temporary, targetType, ValueCategory::kPrValue);
    return temporary;
  }

  auto listTarget = traits.remove_cv(targetType);

  if (isDesignatedInitializerList(bracedInitList)) {
    if (!traits.is_aggregate(listTarget)) return seq;
    return aggregateListInitializationSequence(seq, bracedInitList, targetType);
  }

  if (traits.is_class_or_union(listTarget) && traits.is_aggregate(listTarget)) {
    if (auto element = singleInitializerClause(bracedInitList);
        element && element->type) {
      auto elementType =
          traits.remove_cv(traits.remove_reference(element->type));
      if (traits.is_same(elementType, listTarget) ||
          traits.is_base_of(listTarget, elementType))
        return listElementSequence(element, targetType, initializationKind);
    }
  }

  if (auto stringInit = stringLiteralInitialization(
          traits, listTarget, singleInitializerClause(bracedInitList));
      stringInit && stringInit->compatible) {
    return completedSequence(std::move(seq), ImplicitCastKind::kIdentity,
                             listTarget);
  }

  if (auto elemType = traits.initializer_list_element_type(targetType)) {
    auto worstRank = ConversionRank::kExactMatch;
    std::size_t elementCount = 0;
    for (auto it = bracedInitList->expressionList; it; it = it->next) {
      if (!it->value) return seq;
      auto elemSeq = computeConversionSequence(it->value, elemType);
      if (!elemSeq) return seq;
      if (traits.is_narrowing_list_element(it->value, elemType))
        seq.list.narrowsElement = true;
      worstRank = std::min(worstRank, elemSeq.rank());
      ++elementCount;
    }

    seq.list.initializerListElementType = elemType;
    seq.list.elementCount = elementCount;
    seq.list.elementRank = worstRank;
    return completedSequence(std::move(seq), ImplicitCastKind::kIdentity,
                             targetType);
  }

  if (traits.is_array(listTarget)) {
    auto conversion = aggregateListConversion(bracedInitList, listTarget);
    if (!conversion.viable) return seq;

    seq.list.narrowsElement = conversion.narrows;
    seq.list.elementCount = conversion.elementCount;
    seq.list.elementRank = conversion.elementRank;
    seq.list.targetIsUnboundedArray = traits.is_unbounded_array(listTarget);
    return completedSequence(std::move(seq), ImplicitCastKind::kIdentity,
                             listTarget);
  }

  if (traits.is_class_or_union(listTarget)) {
    if (context == ConversionContext::kStandardOnly) return seq;
    if (traits.is_aggregate(listTarget))
      return aggregateListInitializationSequence(seq, bracedInitList,
                                                 targetType);
    auto selection = selectListInitializationConstructor(
        bracedInitList, listTarget, initializationKind);
    if (selection.initializingElement)
      return listElementSequence(selection.initializingElement, targetType,
                                 initializationKind);
    if (selection.ambiguous) {
      seq.form = ConversionSequenceForm::kAmbiguous;
      return seq;
    }
    if (!selection) return seq;
    if (!selection.fromInitializerListConstructor) {
      if (auto element = singleInitializerClause(bracedInitList);
          element && element->type) {
        auto elementType =
            traits.remove_cv(traits.remove_reference(element->type));
        if (traits.is_same(elementType, listTarget) ||
            traits.is_base_of(listTarget, elementType))
          return listElementSequence(element, targetType, initializationKind);
      }
    }
    return classListInitializationSequence(seq, targetType);
  }

  if (auto element = singleInitializerClause(bracedInitList)) {
    if (ast_cast<BracedInitListAST>(element)) return seq;
    return listElementSequence(element, targetType, initializationKind);
  }

  if (!bracedInitList->expressionList) {
    return completedSequence(std::move(seq), ImplicitCastKind::kIdentity,
                             listTarget);
  }

  return seq;
}

auto StandardConversion::resolveOverloadSet(ExpressionAST* expr,
                                            const Type* targetType,
                                            OverloadSetUse use)
    -> FunctionSymbol* {
  auto functions = referencedFunctions(unit_, expr);
  if (!functions) return nullptr;
  auto designator = overloadSetDesignatorOf(expr);
  auto templateId =
      writtenTemplateIdOf(unit_->control(), designator.expression);
  auto target = overloadSetTargetOf(unit_, targetType);
  if (targetType && !target) return nullptr;
  const auto deducing = !target && use == OverloadSetUse::kDeduction;

  std::vector<SelectedFunction> selected;
  for (auto function : views::each_function(functions)) {
    if (deducing && function->templateDeclaration() && !templateId)
      return nullptr;
    auto candidate = selectedFunctionFor(unit_, function, target, templateId,
                                         expr->firstSourceLocation());
    if (!candidate) continue;
    if (!hasConstantTrueEnableIfConditions(unit_, candidate->function))
      continue;
    if (std::ranges::contains(selected, candidate->function,
                              &SelectedFunction::function))
      continue;
    if (deducing && !selected.empty() &&
        !traits.is_same(selected.front().function->type(),
                        candidate->function->type()))
      return nullptr;
    selected.push_back(*candidate);
  }

  auto survivors = selected;
  std::erase_if(survivors, [&](const SelectedFunction& function) {
    return std::ranges::any_of(selected, [&](const SelectedFunction& other) {
      if (function.function == other.function) return false;
      return compareCandidateOrdering(
                 unit_, other.function, other.isTemplateSpecialization,
                 function.function, function.isTemplateSpecialization, true,
                 {}) > 0;
    });
  });

  if (survivors.size() != 1) return nullptr;

  auto match = survivors.front();
  if (target)
    ASTRewriter::instantiateSelectedSpecializationDefinition(
        unit_, match.function, match.deducedArguments);

  return match.function;
}

auto StandardConversion::overloadSetConversionSequence(ExpressionAST* expr,
                                                       const Type* targetType)
    -> std::optional<ImplicitConversionSequence> {
  if (!referencedFunctions(unit_, expr)) return std::nullopt;
  ImplicitConversionSequence seq;
  seq.sourceType = expr->type;
  seq.destinationType = targetType;
  const auto operand = traits.overload_set_operand(expr->type);
  auto sourceIsAddressOfOverloadSet = operand.takesAddress;

  const auto designator = overloadSetDesignatorOf(expr);

  OverloadSetSymbol* overloadSet =
      operand.type ? operand.type->symbol() : nullptr;
  if (!overloadSet) {
    if (designator.takesAddress) sourceIsAddressOfOverloadSet = true;
    if (auto id = ast_cast<IdExpressionAST>(designator.expression))
      overloadSet = symbol_cast<OverloadSetSymbol>(id->symbol);
    else if (auto member = ast_cast<MemberExpressionAST>(designator.expression))
      overloadSet = symbol_cast<OverloadSetSymbol>(member->symbol);
  }
  auto target = overloadSetTargetOf(unit_, targetType);
  FunctionSymbol* resolved = nullptr;
  if (target) {
    if (target->isMemberPointer && !sourceIsAddressOfOverloadSet) return seq;
    if (traits.is_function(traits.remove_reference(targetType)) &&
        sourceIsAddressOfOverloadSet)
      return seq;
    resolved = resolveOverloadSet(expr, targetType);
    if (!resolved) return seq;
  } else if (traits.is_bool(targetType)) {
    resolved = designatedFunction(overloadSet);
  }
  if (!resolved) return std::nullopt;
  if (!hasConstantTrueEnableIfConditions(unit_, resolved)) return seq;
  auto source = IdExpressionAST::create(arena_);
  source->type = resolved->type();
  source->valueCategory = ValueCategory::kLValue;
  if (sourceIsAddressOfOverloadSet) {
    source->type = traits.address_of_function(resolved);
    source->valueCategory = ValueCategory::kPrValue;
  }
  seq = computeConversionSequence(source, targetType,
                                  InitializationKind::kCopyInitialization,
                                  ConversionContext::kStandardOnly);
  seq.sourceType = expr->type;
  seq.resolvedFunction = resolved;
  return seq;
}

auto StandardConversion::pointerConversionSequence(
    ImplicitConversionSequence sequence, const Type* sourceType,
    const Type* targetType) -> std::optional<ImplicitConversionSequence> {
  auto source = type_cast<PointerType>(sourceType);
  auto target = unqualified_cast<PointerType>(targetType);
  if (!source || !target) return std::nullopt;
  auto sourceElement = source->elementType();
  auto targetElement = target->elementType();
  if (address_space(sourceElement) != address_space(targetElement))
    return sequence;
  auto sourceCv = cv_qualifiers(sourceElement);
  auto targetCv = cv_qualifiers(targetElement);
  if (!isC_ && !is_at_least_as_cv_qualified(targetCv, sourceCv))
    return sequence;
  auto sourceUnqualified = traits.remove_cv(sourceElement);
  auto targetUnqualified = traits.remove_cv(targetElement);
  sequence.pointeeUnqual = targetUnqualified;
  sequence.pointeeCv = targetCv;
  if (traits.is_qualification_convertible(sourceType,
                                          traits.remove_cv(targetType)))
    return completedSequence(std::move(sequence),
                             ImplicitCastKind::kQualificationConversion,
                             targetType);
  if (traits.is_void(targetUnqualified) && traits.is_object(sourceUnqualified))
    return completedSequence(std::move(sequence),
                             ImplicitCastKind::kPointerConversion, targetType);
  if (pointeeClassAdjustment(sourceType, targetType) ==
      ClassAdjustment::kDerivedToBase)
    return completedSequence(std::move(sequence),
                             ImplicitCastKind::kDerivedToBaseConversion,
                             targetType);
  if (traits.is_function(sourceElement) && traits.is_function(targetElement) &&
      traits.is_reference_compatible(targetElement, sourceElement))
    return completedSequence(std::move(sequence),
                             ImplicitCastKind::kFunctionPointerConversion,
                             targetType);
  if (!isC_) return sequence;
  if (traits.is_void(sourceUnqualified) || traits.is_void(targetUnqualified))
    return completedSequence(std::move(sequence),
                             ImplicitCastKind::kPointerConversion, targetType);
  if (traits.is_compatible(sourceUnqualified, targetUnqualified))
    return completedSequence(std::move(sequence),
                             ImplicitCastKind::kPointerConversion, targetType);
  if (traits.differ_only_in_signedness(sourceUnqualified, targetUnqualified))
    return completedSequence(std::move(sequence),
                             ImplicitCastKind::kPointerConversion, targetType);
  return sequence;
}

auto StandardConversion::memberPointerConversionSequence(
    ImplicitConversionSequence sequence, const Type* sourceType,
    const Type* targetType) -> std::optional<ImplicitConversionSequence> {
  auto source = decomposeMemberPointer(sourceType);
  auto target = decomposeMemberPointer(traits.remove_cv(targetType));
  if (!source || !target) return std::nullopt;
  if (!isMemberPointeeConvertible(source.pointeeType, target.pointeeType))
    return sequence;
  if (!traits.is_same(source.classType, target.classType)) {
    auto targetClass = type_cast<ClassType>(target.classType);
    auto sourceClass = type_cast<ClassType>(source.classType);
    if (!hasUniqueNonVirtualBase(targetClass, sourceClass)) return sequence;
    auto adjusted =
        control_->getMemberPointerType(target.classType, source.pointeeType);
    sequence.steps.push_back(
        {ImplicitCastKind::kPointerToMemberConversion, adjusted});
    if (traits.is_same(adjusted, traits.remove_cv(targetType))) {
      sequence.form = ConversionSequenceForm::kStandard;
      return sequence;
    }
  }
  auto kind = traits.is_function(source.pointeeType)
                  ? ImplicitCastKind::kFunctionPointerConversion
                  : ImplicitCastKind::kQualificationConversion;
  return completedSequence(std::move(sequence), kind, targetType);
}

auto StandardConversion::hasBooleanConversion(
    const Type* sourceType, InitializationKind initializationKind) const
    -> bool {
  if (traits.is_arithmetic_or_unscoped_enum(sourceType)) return true;
  if (traits.is_pointer(sourceType)) return true;
  if (traits.is_member_pointer(sourceType)) return true;
  if (!traits.is_block_pointer(sourceType)) return false;
  return !isC_ || isDirectInitialization(initializationKind);
}

auto StandardConversion::blockPointerConversionSequence(
    ImplicitConversionSequence sequence, ExpressionAST* expr,
    const Type* sourceType, const Type* targetType)
    -> std::optional<ImplicitConversionSequence> {
  auto targetUnqualified = traits.remove_cv(targetType);
  auto sourceVoidPointer = unqualified_cast<PointerType>(sourceType);
  auto targetVoidPointer = unqualified_cast<PointerType>(targetUnqualified);
  if (traits.is_block_pointer(targetUnqualified)) {
    if (traits.is_block_pointer_convertible(sourceType, targetUnqualified))
      return completedSequence(std::move(sequence),
                               ImplicitCastKind::kBlockPointerConversion,
                               targetType);
    if (traits.is_null_pointer(sourceType) || isNullPointerConstant(expr))
      return completedSequence(std::move(sequence),
                               ImplicitCastKind::kPointerConversion,
                               targetType);
    if (isC_ && sourceVoidPointer &&
        traits.is_void(sourceVoidPointer->elementType()))
      return completedSequence(std::move(sequence),
                               ImplicitCastKind::kPointerConversion,
                               targetType);
    return sequence;
  }
  if (!traits.is_block_pointer(sourceType)) return std::nullopt;
  if (targetVoidPointer && traits.is_void(targetVoidPointer->elementType()))
    return completedSequence(std::move(sequence),
                             ImplicitCastKind::kPointerConversion, targetType);
  return std::nullopt;
}

auto StandardConversion::computeConversionSequenceSteps(
    ExpressionAST* expr, const Type* targetType,
    InitializationKind initializationKind, ConversionContext context)
    -> ImplicitConversionSequence {
  ImplicitConversionSequence seq;
  if (!expr || !targetType) return seq;

  seq.sourceType = expr->type;
  seq.destinationType = targetType;

  auto sourceObjectType = traits.remove_cvref(expr->type);
  auto targetObjectType = traits.remove_cvref(targetType);

  if (!traits.is_reference(targetType) ||
      !traits.is_same(sourceObjectType, targetObjectType)) {
    traits.require_complete_class(sourceObjectType);
    traits.require_complete_class(targetObjectType);
  }

  const Type* currentType = expr->type;
  ValueCategory currentValCat = expr->valueCategory;

  if (auto overload = overloadSetConversionSequence(expr, targetType))
    return *overload;

  if (traits.is_function(sourceObjectType)) {
    auto function = designatedFunction(namedEntity(expr));
    if (function && !hasConstantTrueEnableIfConditions(unit_, function))
      return seq;
  }

  if (auto bracedInitList = ast_cast<BracedInitListAST>(expr)) {
    return listInitializationSequence(bracedInitList, targetType,
                                      initializationKind, context);
  }

  if (auto referenceSequence =
          referenceBinding(targetType, expr->type, expr->valueCategory,
                           nonAddressableDesignation(expr)))
    return *referenceSequence;

  if (auto step = valueTransformation(expr)) {
    currentType = step->type;
    currentValCat = ValueCategory::kPrValue;
    seq.steps.push_back(*step);
  }

  auto comparisonTargetType = traits.remove_reference(targetType);

  if (currentValCat == ValueCategory::kPrValue &&
      traits.is_atomic(currentType) &&
      !traits.is_atomic(comparisonTargetType)) {
    currentType = traits.adjusted_cv_type(traits.remove_atomic(currentType));
    seq.steps.push_back({ImplicitCastKind::kAtomicToNonAtomic, currentType});
  }

  auto unqualFrom = traits.remove_cv(currentType);
  auto unqualTo = traits.remove_cv(comparisonTargetType);

  if (isDirectInitialization(initializationKind) &&
      traits.is_null_pointer(unqualFrom) &&
      traits.is_same(unqualTo, control_->getBoolType())) {
    return completedSequence(std::move(seq),
                             ImplicitCastKind::kBooleanConversion,
                             comparisonTargetType);
  }

  if (traits.is_same(objectClassType(unqualFrom), objectClassType(unqualTo))) {
    seq.requiresCopyConstruction = requiresCopyConstruction(expr, targetType);
    seq.copyConstructor =
        selectCopyConstructor(expr, targetType, initializationKind);
    bindResultToReference(seq, targetType, currentValCat);
    return completedSequence(std::move(seq), ImplicitCastKind::kIdentity,
                             comparisonTargetType);
  }

  if (auto targetAtomic = type_cast<AtomicType>(unqualTo)) {
    auto valueSequence = computeConversionSequence(
        expr, targetAtomic->elementType(), initializationKind, context);
    if (valueSequence.form != ConversionSequenceForm::kStandard) return seq;
    valueSequence.destinationType = targetType;
    valueSequence.steps.push_back(
        {ImplicitCastKind::kNonAtomicToAtomic, comparisonTargetType});
    return valueSequence;
  }

  if (traits.is_class_or_union(unqualFrom) ||
      traits.is_class_or_union(unqualTo)) {
    if (isC_) return seq;
    if (classAdjustment(unqualFrom, unqualTo) ==
        ClassAdjustment::kDerivedToBase) {
      seq.requiresCopyConstruction = requiresCopyConstruction(expr, targetType);
      seq.copyConstructor =
          selectCopyConstructor(expr, targetType, initializationKind);
      bindResultToReference(seq, targetType, currentValCat);
      return completedSequence(std::move(seq),
                               ImplicitCastKind::kDerivedToBaseConversion,
                               comparisonTargetType);
    }
    if (context == ConversionContext::kStandardOnly) return seq;
    return userDefinedConversionSequence(expr, targetType, initializationKind);
  }

  if (traits.is_complex(unqualFrom) || traits.is_complex(unqualTo)) {
    if (traits.is_complex(unqualFrom) && traits.is_complex(unqualTo)) {
      return completedSequence(std::move(seq),
                               ImplicitCastKind::kComplexConversion,
                               comparisonTargetType);
    }

    if (traits.is_complex(unqualTo)) {
      if (!traits.is_arithmetic(unqualFrom)) return seq;
      return completedSequence(std::move(seq),
                               ImplicitCastKind::kRealToComplexConversion,
                               comparisonTargetType);
    }

    auto realTo = unqualTo;
    if (isC_ && traits.is_enum(realTo)) realTo = traits.underlying_type(realTo);

    if (traits.is_bool(realTo)) {
      return completedSequence(std::move(seq),
                               ImplicitCastKind::kBooleanConversion,
                               comparisonTargetType);
    }

    if (!isC_ && context != ConversionContext::kStandardOnly) return seq;
    if (!traits.is_arithmetic(realTo)) return seq;
    return completedSequence(std::move(seq),
                             ImplicitCastKind::kComplexToRealConversion,
                             comparisonTargetType);
  }

  if (auto targetVector = unqualified_cast<VectorType>(unqualTo)) {
    if (auto sourceVector = unqualified_cast<VectorType>(unqualFrom)) {
      const bool bothExt = sourceVector->vectorKind() == VectorKind::kExt &&
                           targetVector->vectorKind() == VectorKind::kExt;
      if (bothExt && isVectorBooleanConversion(sourceVector, targetVector)) {
        return completedSequence(std::move(seq),
                                 ImplicitCastKind::kBooleanConversion,
                                 comparisonTargetType);
      }
      const auto width = traits.vector_width_in_bytes(sourceVector);
      if (!bothExt && width &&
          width == traits.vector_width_in_bytes(targetVector)) {
        return completedSequence(std::move(seq),
                                 ImplicitCastKind::kVectorConversion,
                                 comparisonTargetType);
      }
      return seq;
    }

    if (targetVector->vectorKind() == VectorKind::kExt &&
        canSplatIntoVector(expr, targetVector)) {
      auto element = traits.remove_cv(targetVector->elementType());
      auto elementConversion = arithmeticConversionKind(unqualFrom, element);
      if (!elementConversion) return seq;
      if (*elementConversion != ImplicitCastKind::kIdentity)
        seq = completedSequence(std::move(seq), *elementConversion, element);
      return completedSequence(std::move(seq), ImplicitCastKind::kVectorSplat,
                               comparisonTargetType);
    }

    return seq;
  }

  if (unqualified_cast<VectorType>(unqualFrom)) return seq;

  if (auto block = blockPointerConversionSequence(seq, expr, unqualFrom,
                                                  comparisonTargetType))
    return *block;

  if (isNullPointerConstant(expr) && traits.is_null_pointer(unqualTo)) {
    return completedSequence(std::move(seq),
                             ImplicitCastKind::kPointerConversion,
                             comparisonTargetType);
  }

  if (traits.is_null_pointer(unqualFrom) && traits.is_pointer(unqualTo)) {
    return completedSequence(std::move(seq),
                             ImplicitCastKind::kPointerConversion,
                             comparisonTargetType);
  }

  if (traits.is_pointer(unqualTo) && isNullPointerConstant(expr)) {
    return completedSequence(std::move(seq),
                             ImplicitCastKind::kPointerConversion,
                             comparisonTargetType);
  }

  if (auto pointer =
          pointerConversionSequence(seq, unqualFrom, comparisonTargetType))
    return *pointer;

  if (traits.is_same(unqualTo, control_->getBoolType()) &&
      hasBooleanConversion(unqualFrom, initializationKind)) {
    return completedSequence(std::move(seq),
                             ImplicitCastKind::kBooleanConversion,
                             comparisonTargetType);
  }

  if (auto kind = arithmeticConversionKind(unqualFrom, unqualTo))
    return completedSequence(std::move(seq), *kind, comparisonTargetType);

  if (auto member = memberPointerConversionSequence(seq, unqualFrom,
                                                    comparisonTargetType))
    return *member;

  if (traits.is_member_pointer(unqualTo) && isNullPointerConstant(expr)) {
    return completedSequence(std::move(seq),
                             ImplicitCastKind::kPointerToMemberConversion,
                             comparisonTargetType);
  }

  if (isC_ && traits.is_enum(unqualTo) && !traits.is_scoped_enum(unqualTo)) {
    auto kind =
        arithmeticConversionKind(unqualFrom, traits.underlying_type(unqualTo));
    if (kind == ImplicitCastKind::kIdentity ||
        kind == ImplicitCastKind::kIntegralPromotion)
      kind = ImplicitCastKind::kIntegralConversion;
    if (kind)
      return completedSequence(std::move(seq), *kind, comparisonTargetType);
  }

  return seq;
}

auto StandardConversion::conversionFunctionResultType(
    FunctionSymbol* function, const Type* targetType) const -> const Type* {
  if (function->isConstructor()) return traits.remove_reference(targetType);
  auto type = type_cast<FunctionType>(function->type());
  return type ? type->returnType() : nullptr;
}

auto StandardConversion::userDefinedSequence(const Candidate& candidate,
                                             ExpressionAST* expr,
                                             const Type* targetType)
    -> ImplicitConversionSequence {
  ImplicitConversionSequence sequence;
  sequence.form = ConversionSequenceForm::kUserDefined;
  sequence.sourceType = expr->type;
  sequence.destinationType = targetType;
  sequence.udc.function = candidate.symbol;
  sequence.udc.secondRank = candidate.resultConversion->rank();
  sequence.udc.secondSteps = candidate.resultConversion->steps;
  sequence.copyConstructor = candidate.resultConversion->copyConstructor;
  sequence.requiresCopyConstruction =
      candidate.resultConversion->requiresCopyConstruction;
  if (!candidate.conversions.empty() &&
      candidate.conversions.front().form !=
          ConversionSequenceForm::kUserDefined) {
    const auto& first = candidate.conversions.front();
    sequence.udc.firstSteps = first.steps;
    sequence.resolvedFunction = first.resolvedFunction;
  }
  sequence.binding = candidate.resultConversion->binding;
  sequence.steps.push_back(
      {ImplicitCastKind::kUserDefinedConversion,
       conversionFunctionResultType(candidate.symbol, targetType)});
  if (!sequence.udc.secondSteps.empty())
    sequence.udc.secondTarget = traits.remove_reference(targetType);
  return sequence;
}

auto StandardConversion::objectArgumentConversion(FunctionSymbol* function,
                                                  ExpressionAST* expr)
    -> std::optional<ImplicitConversionSequence> {
  if (!function->isImplicitObjectMemberFunction()) return std::nullopt;
  OverloadResolution resolution{unit_};
  auto conversion =
      resolution.implicitObjectArgumentConversion(function, expr, nullptr);
  if (!conversion) return std::nullopt;
  return *conversion;
}

void StandardConversion::addUserDefinedCandidate(
    std::vector<Candidate>& candidates, FunctionSymbol* function,
    std::optional<ImplicitConversionSequence> argumentConversion,
    ImplicitConversionSequence resultConversion,
    std::optional<ImplicitConversionSequence> objectConversion) {
  if (std::ranges::contains(candidates, function, &Candidate::symbol)) return;
  Candidate candidate;
  candidate.symbol = function;
  candidate.objectConversion = std::move(objectConversion);
  if (argumentConversion)
    candidate.conversions.push_back(std::move(*argumentConversion));
  candidate.resultConversion = std::move(resultConversion);
  candidate.viable = true;
  candidate.fromTemplate = function->isSpecialization();
  candidates.push_back(std::move(candidate));
}

void StandardConversion::addConstructorCandidates(
    std::vector<Candidate>& candidates, ExpressionAST* expr,
    const Type* targetType, InitializationKind initializationKind) {
  auto lvalueRef = type_cast<LvalueReferenceType>(targetType);
  if (lvalueRef && !traits.is_const(lvalueRef->elementType())) return;
  auto classType = type_cast<ClassType>(traits.remove_cvref(targetType));
  if (!classType || !classType->symbol()) return;
  auto classSymbol = classType->symbol()->resolvedDefinition();
  traits.require_complete_class(classSymbol);
  const auto initializesObjectDirectly =
      isDirectInitialization(initializationKind) &&
      !traits.is_reference(targetType);
  for (auto constructor : classSymbol->constructors()) {
    if (constructor->canonical() != constructor) continue;
    if (constructor->isSpecialization()) continue;
    if (auto origin = constructor->inheritedConstructorOrigin();
        origin && origin->isSpecialization())
      continue;
    if (!initializesObjectDirectly &&
        !classSymbol->isConvertingConstructor(constructor))
      continue;
    addConstructorCandidate(candidates, constructor, classSymbol, expr,
                            targetType);
  }
}

auto StandardConversion::constructorArgumentConversion(
    ExpressionAST* expr, const FunctionType* constructorType)
    -> ImplicitConversionSequence {
  if (constructorType->isEllipsisOnly()) {
    ImplicitConversionSequence ellipsisConversion;
    ellipsisConversion.form = ConversionSequenceForm::kEllipsis;
    return ellipsisConversion;
  }
  return computeConversionSequence(expr,
                                   constructorType->parameterTypes().front(),
                                   InitializationKind::kCopyInitialization,
                                   ConversionContext::kStandardOnly);
}

void StandardConversion::addConstructorCandidate(
    std::vector<Candidate>& candidates, FunctionSymbol* constructor,
    ClassSymbol* classSymbol, ExpressionAST* expr, const Type* targetType) {
  if (isExcludedInheritedConstructor(traits, constructor, classSymbol, 1))
    return;
  if (constructor->isTemplatePattern()) {
    if (templateCandidateArityRejects(constructor, 1)) return;
    auto args = make_list_node<ExpressionAST>(arena_, expr);
    TemplateArgumentDeduction deduction(unit_);
    auto deducedArgs = deduction.deduce(constructor, args, nullptr,
                                        {ConversionContext::kStandardOnly});
    if (!deducedArgs) return;
    constructor = ASTRewriter::instantiateOverloadCandidate(
        unit_, *deducedArgs, constructor, expr->firstSourceLocation(), false);
    if (!constructor) return;
  }
  auto functionType = type_cast<FunctionType>(constructor->type());
  if (!functionType) return;
  if (!functionType->isEllipsisOnly() &&
      !is_callable_with_one_argument(constructor))
    return;
  if (ASTRewriter::evaluateAssociatedConstraints(unit_, constructor) == false)
    return;
  auto argument = constructorArgumentConversion(expr, functionType);
  if (!argument) return;
  auto resultType = traits.remove_reference(targetType);
  auto result = IdExpressionAST::create(arena_);
  result->type = resultType;
  result->valueCategory = ValueCategory::kPrValue;
  auto resultSequence = computeConversionSequence(
      result, targetType, InitializationKind::kCopyInitialization,
      ConversionContext::kStandardOnly);
  if (!resultSequence) return;
  if (unit_->typeTraits().is_excluded_defaulted_move_member(constructor))
    return;
  addUserDefinedCandidate(candidates, constructor, std::move(argument),
                          std::move(resultSequence), std::nullopt);
}

void StandardConversion::addConversionFunctionCandidates(
    std::vector<Candidate>& candidates, ExpressionAST* expr,
    const Type* targetType, InitializationKind initializationKind) {
  auto classType = type_cast<ClassType>(traits.remove_cvref(expr->type));
  if (!classType || !classType->symbol()) return;
  auto classSymbol = classType->symbol()->resolvedDefinition();
  traits.require_complete_class(classSymbol);
  materializeClosureConversion(classSymbol, traits.remove_cvref(targetType));
  for (auto function : classSymbol->visibleConversionFunctions()) {
    if (function->isSpecialization()) continue;
    addConversionFunctionCandidate(candidates, function, expr, targetType,
                                   initializationKind);
  }
}

void StandardConversion::addConversionFunctionCandidate(
    std::vector<Candidate>& candidates, FunctionSymbol* function,
    ExpressionAST* expr, const Type* targetType,
    InitializationKind initializationKind) {
  if (function->isExplicit() && !isDirectInitialization(initializationKind))
    return;
  if (function->isTemplatePattern()) {
    function = instantiateConversionFunctionTemplate(
        function, traits.remove_cvref(targetType), expr);
    if (!function) return;
  }
  auto functionType = type_cast<FunctionType>(function->type());
  if (!functionType) return;
  if (ASTRewriter::evaluateAssociatedConstraints(unit_, function) == false)
    return;
  auto objectConversion = objectArgumentConversion(function, expr);
  if (function->isImplicitObjectMemberFunction() && !objectConversion) return;
  auto returnType = functionType->returnType();
  if (!returnType) return;
  auto resultType = traits.remove_reference(returnType);
  if (traits.is_rvalue_reference(targetType) &&
      traits.is_lvalue_reference(returnType) && !traits.is_function(resultType))
    return;
  if (function->isExplicit() &&
      !traits.is_qualification_convertible(traits.remove_cv(resultType),
                                           traits.remove_cvref(targetType)))
    return;
  auto result = IdExpressionAST::create(arena_);
  result->type = resultType;
  result->valueCategory = traits.value_category_of(returnType);
  auto second = computeConversionSequence(
      result, targetType, InitializationKind::kCopyInitialization,
      ConversionContext::kStandardOnly);
  if (!second) return;
  addUserDefinedCandidate(candidates, function, std::nullopt, std::move(second),
                          std::move(objectConversion));
}

auto StandardConversion::conversionFunctionSequence(ExpressionAST* expr,
                                                    FunctionSymbol* function)
    -> ImplicitConversionSequence {
  auto functionType = type_cast<FunctionType>(function->type());
  if (!functionType) return {};
  auto targetType = functionType->returnType();
  std::vector<Candidate> candidates;
  addConversionFunctionCandidate(candidates, function, expr, targetType,
                                 InitializationKind::kCopyInitialization);
  if (candidates.empty()) return {};
  return userDefinedSequence(candidates.front(), expr, targetType);
}

auto StandardConversion::userDefinedConversionSequence(
    ExpressionAST* expr, const Type* targetType,
    InitializationKind initializationKind) -> ImplicitConversionSequence {
  std::vector<Candidate> candidates;
  addConstructorCandidates(candidates, expr, targetType, initializationKind);
  addConversionFunctionCandidates(candidates, expr, targetType,
                                  initializationKind);
  OverloadResolution resolution{unit_};
  auto best = resolution.selectBestViableFunction(candidates, true);
  if (!best.best) return {};
  auto sequence = userDefinedSequence(*best.best, expr, targetType);
  if (best.ambiguous) sequence.form = ConversionSequenceForm::kAmbiguous;
  return sequence;
}

void StandardConversion::materializeClosureConversion(ClassSymbol* srcClass,
                                                      const Type* targetType) {
  auto pointerType = unqualified_cast<PointerType>(targetType);
  if (!pointerType) return;

  auto functionType =
      type_cast<FunctionType>(traits.remove_cv(pointerType->elementType()));
  if (!functionType) return;

  Binder binder{unit_};
  (void)binder.materializeClosureFunctionPointerConversion(srcClass,
                                                           functionType);
}

auto StandardConversion::convertedClassSymbol(const Type* type) const
    -> ClassSymbol* {
  if (!type) return nullptr;
  type = traits.remove_cvref(type);
  if (auto pointerType = unqualified_cast<PointerType>(type))
    type = traits.remove_cv(pointerType->elementType());
  auto classType = unqualified_cast<ClassType>(type);
  if (!classType) return nullptr;
  return classType->symbol();
}

auto StandardConversion::accessingScope() const -> ScopeSymbol* {
  if (accessingScope_) return accessingScope_;
  if (checker_) return checker_->scope();
  return unit_->globalScope();
}

auto checkBaseClassConversion(TranslationUnit* unit,
                              ScopeSymbol* accessingScope, ClassSymbol* derived,
                              ClassSymbol* base, SourceLocation loc,
                              bool checkAccess) -> bool {
  if (derived == base) return true;
  if (isDependent(unit, derived->type())) return true;

  if (!derived->baseSubobjectInfo(base).isUniqueSubobject()) {
    unit->error(loc, std::format("'{}' is an ambiguous base class of '{}'",
                                 to_diag_string(base->type()),
                                 to_diag_string(derived->type())));
    return false;
  }

  if (!checkAccess) return true;

  AccessContext accessContext{unit, accessingScope};
  if (accessContext.isAccessibleBaseClass(derived, base)) return true;

  unit->error(loc, std::format("'{}' is an inaccessible base class of '{}'",
                               to_diag_string(base->type()),
                               to_diag_string(derived->type())));
  return false;
}

auto StandardConversion::baseConversionClasses(const Type* sourceType,
                                               const Type* targetType,
                                               ImplicitCastKind kind) const
    -> std::pair<ClassSymbol*, ClassSymbol*> {
  if (kind == ImplicitCastKind::kDerivedToBaseConversion)
    return {convertedClassSymbol(sourceType), convertedClassSymbol(targetType)};
  if (kind != ImplicitCastKind::kPointerToMemberConversion) return {};
  auto source = decomposeMemberPointer(traits.remove_cv(sourceType));
  auto target = decomposeMemberPointer(traits.remove_cv(targetType));
  if (!source || !target) return {};
  if (traits.is_same(source.classType, target.classType)) return {};
  return {convertedClassSymbol(target.classType),
          convertedClassSymbol(source.classType)};
}

auto StandardConversion::isAccessibleBaseConversion(const Type* sourceType,
                                                    const Type* targetType,
                                                    ImplicitCastKind kind) const
    -> bool {
  auto [derived, base] = baseConversionClasses(sourceType, targetType, kind);
  if (!derived || !base) return true;
  derived = derived->resolvedDefinition();
  base = base->resolvedDefinition();
  if (!derived->baseSubobjectInfo(base).isUniqueSubobject()) return false;
  return AccessContext{unit_, accessingScope()}.isAccessibleBaseClass(derived,
                                                                      base);
}

auto StandardConversion::isAccessible(
    const ImplicitConversionSequence& sequence) -> bool {
  if (!sequence || sequence.form == ConversionSequenceForm::kAmbiguous)
    return false;
  if (sequence.requiresCopyConstruction && !sequence.copyConstructor)
    return false;
  AccessContext access{unit_, accessingScope()};
  for (auto function : {sequence.udc.function, sequence.copyConstructor}) {
    if (!function) continue;
    if (unit_->typeTraits().is_deleted_function(function)) return false;
    auto declaringClass = declaringClassOf(function);
    if (!declaringClass) continue;
    auto sourceClass = convertedClassSymbol(sequence.sourceType);
    auto designatingClass = declaringClass;
    auto objectClass = sourceClass;
    if (function->isConstructor())
      objectClass = function->enclosingClass();
    else if (sourceClass)
      designatingClass = sourceClass;
    if (!access.isAccessible(function, designatingClass, objectClass))
      return false;
  }
  auto sourceType = sequence.sourceType;
  if (sequence.resolvedFunction)
    sourceType = traits.address_of_function(sequence.resolvedFunction);
  for (const auto* steps :
       {&sequence.udc.firstSteps, &sequence.steps, &sequence.udc.secondSteps}) {
    for (const auto& step : *steps) {
      if (!isAccessibleBaseConversion(sourceType, step.type, step.kind))
        return false;
      sourceType = step.type;
    }
  }
  return true;
}

void StandardConversion::checkBaseConversion(const Type* sourceType,
                                             const Type* targetType,
                                             ImplicitCastKind kind,
                                             SourceLocation loc) {
  auto [derived, base] = baseConversionClasses(sourceType, targetType, kind);
  if (!derived || !base) return;
  (void)checkBaseClassConversion(
      unit_, accessingScope(), derived->resolvedDefinition(),
      base->resolvedDefinition(), loc, checkBaseAccess_);
}

void StandardConversion::checkUserDefinedConversionAccess(
    const ImplicitConversionSequence& sequence, ExpressionAST* expr) {
  auto function = sequence.udc.function;
  if (!function) return;
  if (!function->name()) return;
  if (function->name()->kind() != NameKind::kConversionFunctionId) return;

  auto declaringClass = declaringClassOf(function);
  if (!declaringClass) return;

  auto sourceClass = convertedClassSymbol(expr->type);
  auto designatingClass = sourceClass ? sourceClass : declaringClass;

  (void)checkMemberAccess(unit_, accessingScope(), function, designatingClass,
                          sourceClass, expr->firstSourceLocation());
}

void StandardConversion::warnPointerConversion(ExpressionAST* expr,
                                               const Type* targetType) {
  auto source = unqualified_cast<PointerType>(expr->type);
  auto target = unqualified_cast<PointerType>(targetType);
  if (!source || !target) return;
  if (!is_at_least_as_cv_qualified(cv_qualifiers(target->elementType()),
                                   cv_qualifiers(source->elementType()))) {
    unit_->warning(
        expr->firstSourceLocation(),
        std::format("converting '{}' to '{}' discards qualifiers of the "
                    "pointed-to type",
                    to_diag_string(expr->type), to_diag_string(targetType)));
    return;
  }
  if (!traits.differ_only_in_signedness(source->elementType(),
                                        target->elementType()))
    return;
  unit_->warning(
      expr->firstSourceLocation(),
      std::format("converting '{}' to '{}' changes the signedness "
                  "of the pointed-to type",
                  to_diag_string(expr->type), to_diag_string(targetType)));
}

void StandardConversion::applyStep(const ImplicitConversionSequence& sequence,
                                   const ImplicitConversionSequence::Step& step,
                                   ExpressionAST*& expr) {
  if (step.kind == ImplicitCastKind::kIdentity) {
    if (auto braced = ast_cast<BracedInitListAST>(expr);
        braced && !braced->type && step.type) {
      braced->type = step.type;
      braced->valueCategory = ValueCategory::kPrValue;
    }
    return;
  }

  if (step.kind == ImplicitCastKind::kTemporaryMaterializationConversion) {
    (void)temporaryMaterialization(expr);
    return;
  }

  checkBaseConversion(expr->type, step.type, step.kind,
                      expr->firstSourceLocation());
  if (step.kind == ImplicitCastKind::kUserDefinedConversion) {
    checkUserDefinedConversionAccess(sequence, expr);
  }

  const bool foldsNullPointer =
      isC_ && step.kind == ImplicitCastKind::kPointerConversion &&
      traits.is_pointer(expr->type) && traits.is_pointer(step.type) &&
      isNullPointerConstant(expr);

  if (isC_ && step.kind == ImplicitCastKind::kPointerConversion &&
      !isDirectInitialization(sequence.initializationKind))
    warnPointerConversion(expr, step.type);

  wrapWithImplicitCast(step.kind, step.type, expr);

  if (foldsNullPointer) {
    auto constant = ConstExpressionAST::create(arena_);
    constant->expression = expr;
    constant->constValue =
        arena_->make<ConstValue>(std::make_shared<ConstAddress>());
    constant->type = step.type;
    constant->valueCategory = ValueCategory::kPrValue;
    expr = constant;
  }

  if (step.kind != ImplicitCastKind::kUserDefinedConversion) return;
  if (auto cast = ast_cast<ImplicitCastExpressionAST>(expr))
    recordUserDefinedConversion(cast, sequence.udc.function);
}

void StandardConversion::applyConversionFunctionObjectSteps(
    const ImplicitConversionSequence& sequence, ExpressionAST*& expr) {
  if (sequence.udc.function && sequence.udc.function->isConstructor()) return;
  for (const auto& step : sequence.udc.firstSteps)
    applyStep(sequence, step, expr);
  if (sequence.udc.function) checkTemporaryObject(expr);
}

void StandardConversion::applyConversionSequence(
    const ImplicitConversionSequence& sequence, ExpressionAST*& expr) {
  if (!sequence) return;

  if (sequence.resolvedFunction)
    applyResolvedFunction(expr, sequence.resolvedFunction);

  if (sequence.list.fromSingleElement) {
    if (auto braced = ast_cast<BracedInitListAST>(expr);
        braced && braced->expressionList && !braced->expressionList->next) {
      expr = braced->expressionList->value;
    }
  }

  applyConversionFunctionObjectSteps(sequence, expr);

  if (sequence.form != ConversionSequenceForm::kStandard ||
      !sequence.copyConstructor) {
    for (const auto& step : sequence.steps) applyStep(sequence, step, expr);
    for (const auto& step : sequence.udc.secondSteps)
      applyStep(sequence, step, expr);
  }

  if (sequence.copyConstructor) applyCopyConstruction(sequence, expr);

  if (sequence.binding.bindsToTemporary())
    ASTRewriter::requireDestructorOfType(unit_,
                                         sequence.binding.referencedType);

  ASTRewriter::requireDestructorOfType(unit_, sequence.destinationType);

  requireDefinitionOfDesignatedField(expr);
  requireNamedFunction(expr);
}

void StandardConversion::applyCopyConstruction(
    const ImplicitConversionSequence& sequence, ExpressionAST*& expr) {
  auto objectType = traits.remove_cv(sequence.destinationType);

  auto cast = ImplicitCastExpressionAST::create(arena_);
  cast->castKind = ImplicitCastKind::kUserDefinedConversion;
  cast->expression = expr;
  cast->type = traits.remove_atomic(objectType);
  cast->valueCategory = ValueCategory::kPrValue;
  expr = cast;

  recordUserDefinedConversion(cast, sequence.copyConstructor);

  if (traits.is_atomic(objectType))
    wrapWithImplicitCast(ImplicitCastKind::kNonAtomicToAtomic, objectType,
                         expr);
}

void StandardConversion::recordConversionFunction(
    ImplicitCastExpressionAST* cast,
    const ImplicitConversionSequence& sequence) {
  auto function = sequence.form == ConversionSequenceForm::kUserDefined
                      ? sequence.udc.function
                      : sequence.copyConstructor;
  if (!function) return;
  if (sequence.resolvedFunction)
    applyResolvedFunction(cast->expression, sequence.resolvedFunction);
  applyConversionFunctionObjectSteps(sequence, cast->expression);
  recordUserDefinedConversion(cast, function);
}

auto StandardConversion::requiresCopyConstruction(
    ExpressionAST* expr, const Type* destinationType) const -> bool {
  if (isC_ || !expr || !expr->type || !destinationType) return false;
  if (traits.is_reference(destinationType)) return false;

  auto classType = unqualified_cast<ClassType>(destinationType);
  if (!classType || !classType->symbol()) return false;

  auto classSymbol = classType->symbol()->resolvedDefinition();
  if (!classSymbol->isComplete()) return false;

  if (!classSymbol->copyConstructor() && !classSymbol->moveConstructor())
    return false;

  auto sourceType = traits.remove_cvref(expr->type);
  if (traits.is_same(sourceType, classType)) return is_glvalue(expr);
  auto typeTraits = traits;
  return typeTraits.is_base_of(classType, sourceType);
}

auto StandardConversion::selectCopyConstructor(
    ExpressionAST* expr, const Type* destinationType,
    InitializationKind initializationKind) -> FunctionSymbol* {
  if (!requiresCopyConstruction(expr, destinationType)) return nullptr;

  auto classType = unqualified_cast<ClassType>(destinationType);
  auto classSymbol = classType->symbol()->resolvedDefinition();

  if (!control_->beginCopyConstructorSelection(classSymbol)) return nullptr;

  OverloadResolution resolution(unit_);
  auto resolved =
      resolution.resolveConstructor(classSymbol, {expr}, initializationKind);

  control_->endCopyConstructorSelection(classSymbol);

  return resolved.selected();
}

void StandardConversion::materializeConstructorArguments(
    ImplicitCastExpressionAST* cast, FunctionSymbol* constructor) {
  if (ast_cast<ParenInitializerAST>(cast->expression)) return;

  auto functionType = type_cast<FunctionType>(constructor->type());
  if (!functionType) return;
  auto parameterTypes = functionType->parameterTypes();
  if (parameterTypes.empty() && !functionType->isVariadic()) return;

  auto arguments = make_list_node<ExpressionAST>(arena_, cast->expression);

  if (functionType->isEllipsisOnly()) {
    passThroughEllipsis(arguments->value);
  } else {
    auto sequence = parameterConversionSequence(constructor, arguments->value,
                                                parameterTypes[0]);
    applyConversionSequence(sequence, arguments->value);
    checkInitializedObject(sequence, arguments->value);

    if (!appendDefaultArguments(constructor, &arguments,
                                cast->firstSourceLocation())) {
      cast->type = nullptr;
      return;
    }
  }

  auto paren = ParenInitializerAST::create(
      arena_, cast->firstSourceLocation(), arguments,
      cast->firstSourceLocation(), {}, ValueCategory::kPrValue,
      traits.remove_atomic(cast->type));
  cast->expression = paren;
}

auto StandardConversion::aggregateListConversion(
    BracedInitListAST* bracedInitList, const Type* aggregateType)
    -> AggregateListConversion {
  rankedAggregates_.push_back(traits.remove_cv(aggregateType));
  auto result = rankAggregateElements(bracedInitList, aggregateType);
  rankedAggregates_.pop_back();
  return result;
}

auto StandardConversion::rankAggregateElements(
    BracedInitListAST* bracedInitList, const Type* aggregateType)
    -> AggregateListConversion {
  AggregateListConversion result;

  auto plan = planAggregateInitialization(unit_, aggregateType, bracedInitList);
  if (!plan || !plan->valid) return result;

  for (const auto& initialized : plan->initializedElements) {
    if (!initialized.type || !initialized.initializer) return result;

    if (initialized.elided &&
        std::ranges::contains(rankedAggregates_,
                              traits.remove_cv(initialized.type)))
      return result;

    if (auto stringInit = stringLiteralInitialization(traits, initialized.type,
                                                      initialized.initializer);
        stringInit && stringInit->compatible)
      continue;

    auto elementSeq =
        computeConversionSequence(initialized.initializer, initialized.type);
    if (!elementSeq) return result;

    if (elementSeq.list.narrowsElement ||
        traits.is_narrowing_list_element(initialized.initializer,
                                         initialized.type))
      result.narrows = true;

    result.elementRank = std::min(result.elementRank, elementSeq.rank());
  }

  if (!rankImplicitElements(*plan, bracedInitList, result)) return result;

  result.elementCount = plan->initializedElements.size();
  result.viable = true;
  return result;
}

auto StandardConversion::rankImplicitElement(
    const Type* elementType, BracedInitListAST* bracedInitList,
    AggregateListConversion& conversion) -> bool {
  if (!elementType || traits.is_reference(elementType)) return false;
  auto emptyList = BracedInitListAST::create(arena_);
  emptyList->lbraceLoc = bracedInitList->lbraceLoc;
  emptyList->rbraceLoc = bracedInitList->rbraceLoc;
  auto sequence = computeConversionSequence(emptyList, elementType);
  if (!sequence) return false;
  conversion.elementRank = std::min(conversion.elementRank, sequence.rank());
  return true;
}

auto StandardConversion::rankImplicitElements(
    const AggregateInitializerPlan& plan, BracedInitListAST* bracedInitList,
    AggregateListConversion& conversion) -> bool {
  if (isC_) return true;

  if (plan.arrayElementType) {
    if (implicitlyInitializedElements(unit_, bracedInitList, plan.elementCount)
            .empty())
      return true;
    return rankImplicitElement(plan.arrayElementType, bracedInitList,
                               conversion);
  }

  auto implicitElements = plan.elements;
  for (const auto& initialized : plan.initializedElements)
    implicitElements[initialized.index] = nullptr;

  auto hasDefaultMemberInitializer = [](Symbol* element) {
    auto field = symbol_cast<FieldSymbol>(element);
    return field && field->hasInitializer();
  };

  if (plan.isUnion) {
    if (implicitElements.empty() || !plan.initializedElements.empty())
      return true;
    if (std::ranges::any_of(implicitElements, hasDefaultMemberInitializer))
      return true;
    implicitElements.resize(1);
  }

  return std::ranges::all_of(implicitElements, [&](Symbol* element) {
    if (!element || hasDefaultMemberInitializer(element)) return true;
    return rankImplicitElement(traits.aggregate_element_type(element),
                               bracedInitList, conversion);
  });
}

auto StandardConversion::selectListInitializationConstructor(
    BracedInitListAST* bracedInitList, const Type* targetType,
    InitializationKind initializationKind) -> ConstructorResult {
  auto classType = unqualified_cast<ClassType>(targetType);
  if (!classType || !classType->symbol()) return {};

  auto classSymbol = classType->symbol()->resolvedDefinition();
  traits.require_complete_class(classSymbol);
  if (!classSymbol->isComplete()) return {};

  std::vector<ExpressionAST*> elements;
  for (auto it = bracedInitList->expressionList; it; it = it->next) {
    if (!it->value) return {};
    if (!it->value->type && !ast_cast<BracedInitListAST>(it->value) &&
        !ast_cast<DesignatedInitializerClauseAST>(it->value))
      return {};
    elements.push_back(it->value);
  }

  OverloadResolution resolution(unit_);
  return resolution.selectListConstructor(classSymbol, bracedInitList, elements,
                                          initializationKind);
}

auto StandardConversion::appendDefaultArguments(FunctionSymbol* function,
                                                List<ExpressionAST*>** list,
                                                SourceLocation location)
    -> bool {
  auto params = function->parameters();
  if (params.empty() || !list) return true;

  auto tail = list;
  std::size_t argCount = 0;
  while (*tail) {
    tail = &(*tail)->next;
    ++argCount;
  }

  for (auto i = argCount; i < params.size(); ++i) {
    if (auto outermostClass =
            unit_->outermostClassOfUnparsedDefaultArgument(params[i])) {
      error(location,
            std::format("default argument of '{}' is used before the end of "
                        "the class-specifier of '{}'",
                        to_diag_string(function->name()),
                        to_diag_string(outermostClass->name())));
      return false;
    }
    auto defaultArgument =
        ASTRewriter::requireDefaultArgument(unit_, params[i]);
    if (!defaultArgument) break;
    if (params[i]->hasIllFormedDefaultArgument()) return false;
    if (isUntypedAfterError(defaultArgument) &&
        !isDependent(unit_, defaultArgument))
      return false;
    *tail =
        make_list_node<ExpressionAST>(arena_, defaultArgument->clone(arena_));
    auto savedScope = std::exchange(accessingScope_, function);
    ScopeSymbol* savedCheckerScope = checker_ ? checker_->scope() : nullptr;
    if (checker_) checker_->setScope(function);
    auto sequence =
        computeConversionSequence((*tail)->value, params[i]->type());
    TypeChecker bracedChecker{unit_};
    bracedChecker.setScope(function);
    bracedChecker.initializeBracedArgument((*tail)->value, params[i]->type());
    applyConversionSequence(sequence, (*tail)->value);
    if (checker_) checker_->setScope(savedCheckerScope);
    accessingScope_ = savedScope;
    (*tail)->value = makeDefaultInitializer(
        unit_, (*tail)->value,
        {.location = location, .scope = accessingScope_, .entity = params[i]});
    if (checker_) checker_->evaluateDefaultInitializer((*tail)->value);
    tail = &(*tail)->next;
  }
  return true;
}

auto StandardConversion::nonAddressableDesignation(ExpressionAST* expr)
    -> NonAddressableDesignation {
  expr = stripParentheses(expr);

  if (auto conditional = ast_cast<ConditionalExpressionAST>(expr)) {
    if (!is_glvalue(conditional)) return NonAddressableDesignation::kNone;
    auto iftrue = nonAddressableDesignation(conditional->iftrueExpression);
    if (iftrue != NonAddressableDesignation::kNone) return iftrue;
    return nonAddressableDesignation(conditional->iffalseExpression);
  }

  if (auto binary = ast_cast<BinaryExpressionAST>(expr)) {
    if (binary->op != TokenKind::T_COMMA || binary->symbol)
      return NonAddressableDesignation::kNone;
    return nonAddressableDesignation(binary->rightExpression);
  }

  if (auto assignment = ast_cast<AssignmentExpressionAST>(expr)) {
    if (assignment->symbol) return NonAddressableDesignation::kNone;
    return nonAddressableDesignation(assignment->leftExpression);
  }

  if (auto compound = ast_cast<CompoundAssignmentExpressionAST>(expr)) {
    if (compound->symbol) return NonAddressableDesignation::kNone;
    return nonAddressableDesignation(compound->targetExpression);
  }

  if (auto unary = ast_cast<UnaryExpressionAST>(expr)) {
    if (unary->symbol) return NonAddressableDesignation::kNone;
    if (unary->op != TokenKind::T_PLUS_PLUS &&
        unary->op != TokenKind::T_MINUS_MINUS)
      return NonAddressableDesignation::kNone;
    return nonAddressableDesignation(unary->expression);
  }

  if (auto subscript = ast_cast<SubscriptExpressionAST>(expr)) {
    if (!is_glvalue(subscript) || subscript->symbol)
      return NonAddressableDesignation::kNone;
    auto base = subscript->baseExpression;
    if (base && type_cast<VectorType>(unqualified_type(base->type)))
      return NonAddressableDesignation::kVectorElement;
    return NonAddressableDesignation::kNone;
  }

  Symbol* designated = nullptr;
  if (auto id = ast_cast<IdExpressionAST>(expr)) designated = id->symbol;

  if (auto binding = symbol_cast<VariableSymbol>(designated);
      binding && binding->isStructuredBindingAlias())
    return nonAddressableDesignation(binding->initializer());
  if (auto member = ast_cast<MemberExpressionAST>(expr)) {
    if (is_glvalue(member) && vectorComponentAccess(member))
      return NonAddressableDesignation::kVectorElement;
    designated = member->symbol;
  }

  auto field = symbol_cast<FieldSymbol>(designated);
  if (field && field->isBitField()) return NonAddressableDesignation::kBitField;
  return NonAddressableDesignation::kNone;
}

auto StandardConversion::designatesAddressableStorage(ExpressionAST* expr)
    -> bool {
  return nonAddressableDesignation(expr) == NonAddressableDesignation::kNone;
}

auto StandardConversion::namedExpression(ExpressionAST* expr)
    -> ExpressionAST* {
  while (expr) {
    if (auto nested = ast_cast<NestedExpressionAST>(expr)) {
      expr = nested->expression;
      continue;
    }
    if (auto cast = ast_cast<ImplicitCastExpressionAST>(expr)) {
      expr = cast->expression;
      continue;
    }
    break;
  }
  return expr;
}

auto StandardConversion::namedEntity(ExpressionAST* expr) -> Symbol* {
  expr = loweredSplice(namedExpression(expr));
  if (auto id = ast_cast<IdExpressionAST>(expr)) return id->symbol;
  if (auto member = ast_cast<MemberExpressionAST>(expr)) return member->symbol;
  return nullptr;
}

void StandardConversion::requireDefinitionOfDesignatedField(
    ExpressionAST* expr) {
  ASTRewriter::requireFieldDefinition(
      unit_, symbol_cast<FieldSymbol>(namedEntity(expr)));
}

void StandardConversion::requireNamedFunction(ExpressionAST* expr) {
  ASTRewriter::requireFunctionDefinition(
      unit_, symbol_cast<FunctionSymbol>(namedEntity(expr)));
}

void StandardConversion::recordUserDefinedConversion(
    ImplicitCastExpressionAST* cast, FunctionSymbol* function) {
  if (!function) return;

  cast->conversionFunction = function;
  ASTRewriter::requireFunctionDefinition(unit_, function);

  if (function->isConstructor()) {
    if (checker_)
      checker_->checkConstructorAccess(function, function->enclosingClass(),
                                       cast->firstSourceLocation());
    materializeConstructorArguments(cast, function);
    return;
  }

  auto classSymbol = symbol_cast<ClassSymbol>(function->parent());
  if (!classSymbol) return;

  auto& objectExpression = cast->expression;
  if (objectExpression && is_glvalue(objectExpression))
    (void)convertToBaseClass(objectExpression, classSymbol->type());

  cast->isVirtualDispatch =
      traits.is_virtual_member_dispatch(function, objectExpression);
}

auto StandardConversion::objectClassType(const Type* type) const
    -> const Type* {
  if (!traits.is_class_or_union(type)) return type;
  return traits.remove_address_space(type);
}

auto StandardConversion::classAdjustment(const Type* sourceType,
                                         const Type* targetType)
    -> ClassAdjustment {
  auto source = traits.remove_cv(traits.remove_reference(sourceType));
  auto target = traits.remove_cv(traits.remove_reference(targetType));

  if (!traits.is_class_or_union(source) || !traits.is_class_or_union(target))
    return ClassAdjustment::kNone;
  if (traits.is_same(source, target)) return ClassAdjustment::kNone;
  if (traits.is_base_of(target, source)) return ClassAdjustment::kDerivedToBase;
  if (traits.is_base_of(source, target)) return ClassAdjustment::kBaseToDerived;

  return ClassAdjustment::kNone;
}

auto StandardConversion::pointeeClassAdjustment(const Type* sourceType,
                                                const Type* targetType)
    -> ClassAdjustment {
  auto sourcePointer = unqualified_cast<PointerType>(sourceType);
  auto targetPointer = unqualified_cast<PointerType>(targetType);
  if (!sourcePointer || !targetPointer) return ClassAdjustment::kNone;

  return classAdjustment(sourcePointer->elementType(),
                         targetPointer->elementType());
}

auto StandardConversion::convertToBaseClass(ExpressionAST*& expr,
                                            const Type* baseType) -> bool {
  if (!expr || !expr->type) return false;
  if (classAdjustment(expr->type, baseType) != ClassAdjustment::kDerivedToBase)
    return false;

  wrapWithImplicitCast(ImplicitCastKind::kDerivedToBaseConversion, baseType,
                       expr);
  return true;
}

auto StandardConversion::convertToDerivedClass(ExpressionAST*& expr,
                                               const Type* derivedType)
    -> bool {
  if (!expr || !expr->type) return false;
  if (classAdjustment(expr->type, derivedType) !=
      ClassAdjustment::kBaseToDerived)
    return false;

  wrapWithImplicitCast(ImplicitCastKind::kBaseToDerivedConversion, derivedType,
                       expr);
  return true;
}

auto StandardConversion::pointerConversionCastKind(const Type* sourceType,
                                                   const Type* targetType)
    -> ImplicitCastKind {
  switch (pointeeClassAdjustment(sourceType, targetType)) {
    case ClassAdjustment::kDerivedToBase:
      return ImplicitCastKind::kDerivedToBaseConversion;
    case ClassAdjustment::kBaseToDerived:
      return ImplicitCastKind::kBaseToDerivedConversion;
    case ClassAdjustment::kNone:
      return ImplicitCastKind::kPointerConversion;
    default:
      return ImplicitCastKind::kPointerConversion;
  }
}

void StandardConversion::convertPointer(ExpressionAST*& expr,
                                        const Type* targetType) {
  wrapWithImplicitCast(pointerConversionCastKind(expr->type, targetType),
                       targetType, expr);
}

void StandardConversion::checkResolvedFunctionAccess(ExpressionAST* expr,
                                                     FunctionSymbol* function,
                                                     bool takesAddress) {
  if (!function) return;
  if (auto idExpr = ast_cast<IdExpressionAST>(expr)) {
    auto objectClass = implicitObjectClassOf(unit_, function, accessingScope());
    auto designatingClass = objectClass;
    if (idExpr->nestedNameSpecifier) {
      designatingClass =
          symbol_cast<ClassSymbol>(idExpr->nestedNameSpecifier->symbol);
      if (!designatingClass && idExpr->nestedNameSpecifier->symbol) return;
    }
    if (takesAddress && function->isImplicitObjectMemberFunction() &&
        designatingClass) {
      objectClass = designatingClass;
    }
    (void)checkMemberAccess(unit_, accessingScope(), function, designatingClass,
                            objectClass, get_name_location(idExpr));
    return;
  }
  if (auto memberExpr = ast_cast<MemberExpressionAST>(expr)) {
    if (!memberExpr->baseExpression) return;
    auto objectClass = convertedClassSymbol(memberExpr->baseExpression->type);
    auto designatingClass = objectClass;
    if (memberExpr->nestedNameSpecifier) {
      auto symbol = memberExpr->nestedNameSpecifier->symbol;
      if (!symbol) return;
      if (auto classType = unqualified_cast<ClassType>(symbol->type()))
        designatingClass = classType->symbol();
      else if (auto enumeration = symbol_cast<EnumSymbol>(symbol))
        designatingClass = declaringClassOf(enumeration);
      else
        return;
    }
    if (!designatingClass) return;
    (void)checkMemberAccess(unit_, accessingScope(), function, designatingClass,
                            objectClass, get_name_location(memberExpr));
  }
}

void StandardConversion::setResolvedFunction(ExpressionAST* expr,
                                             FunctionSymbol* function,
                                             bool takesAddress) {
  if (auto nested = ast_cast<NestedExpressionAST>(expr)) {
    setResolvedFunction(nested->expression, function, false);
    nested->type = nested->expression->type;
    nested->valueCategory = nested->expression->valueCategory;
    return;
  }
  if (auto idExpr = ast_cast<IdExpressionAST>(expr)) {
    const auto wasUnresolved = idExpr->symbol != function;
    idExpr->symbol = function;
    idExpr->type = function->type();
    if (wasUnresolved)
      checkResolvedFunctionAccess(idExpr, function, takesAddress);
  } else if (auto memberExpr = ast_cast<MemberExpressionAST>(expr)) {
    const auto wasUnresolved = memberExpr->symbol != function;
    memberExpr->symbol = function;
    memberExpr->type = function->type();
    if (wasUnresolved)
      checkResolvedFunctionAccess(memberExpr, function, takesAddress);
  }
}

void StandardConversion::applyResolvedFunction(ExpressionAST* expr,
                                               FunctionSymbol* function) {
  if (auto nested = ast_cast<NestedExpressionAST>(expr)) {
    applyResolvedFunction(nested->expression, function);
    nested->type = nested->expression->type;
    nested->valueCategory = nested->expression->valueCategory;
    return;
  }
  if (checker_) {
    (void)checker_->useFunction(function, expr->firstSourceLocation());
  } else {
    ASTRewriter::requireFunctionDefinition(unit_, function);
  }
  auto stripped = stripParentheses(expr);
  auto addressOf = ast_cast<UnaryExpressionAST>(stripped);
  if (addressOf && addressOf->op == TokenKind::T_AMP) {
    setResolvedFunction(addressOf->expression, function, true);
    addressOf->type = traits.address_of_function(function);
    return;
  }
  setResolvedFunction(stripped, function, false);
}

void StandardConversion::wrapWithImplicitCast(ImplicitCastKind castKind,
                                              const Type* type,
                                              ExpressionAST*& expr) {
  auto cast = ImplicitCastExpressionAST::create(arena_);
  cast->castKind = castKind;
  cast->expression = expr;
  cast->type = type;
  cast->valueCategory = ValueCategory::kPrValue;
  switch (castKind) {
    case ImplicitCastKind::kQualificationConversion:
      cast->valueCategory = expr->valueCategory;
      break;
    case ImplicitCastKind::kFunctionPointerConversion:
      if (traits.is_function(type)) cast->valueCategory = expr->valueCategory;
      break;
    case ImplicitCastKind::kUserDefinedConversion:
      if (traits.is_reference(type)) {
        cast->type = traits.remove_reference(type);
        cast->valueCategory = traits.value_category_of(type);
      }
      break;
    case ImplicitCastKind::kDerivedToBaseConversion:
    case ImplicitCastKind::kBaseToDerivedConversion:
    case ImplicitCastKind::kAddressSpaceConversion:
      if (!traits.is_pointer(type) && is_glvalue(expr))
        cast->valueCategory = expr->valueCategory;
      break;
    default:
      break;
  }

  expr = cast;
  foldConstantRead(expr);
}

auto isConvertedConstantSequence(ExpressionAST* converted,
                                 const TypeTraits& traits) -> bool {
  while (auto cast = ast_cast<ImplicitCastExpressionAST>(converted)) {
    converted = cast->expression;
    switch (cast->castKind) {
      case ImplicitCastKind::kIdentity:
      case ImplicitCastKind::kLValueToRValueConversion:
      case ImplicitCastKind::kArrayToPointerConversion:
      case ImplicitCastKind::kFunctionToPointerConversion:
      case ImplicitCastKind::kQualificationConversion:
      case ImplicitCastKind::kIntegralPromotion:
      case ImplicitCastKind::kIntegralConversion:
      case ImplicitCastKind::kFloatingPointPromotion:
      case ImplicitCastKind::kFloatingPointConversion:
      case ImplicitCastKind::kFunctionPointerConversion:
      case ImplicitCastKind::kUserDefinedConversion:
      case ImplicitCastKind::kTemporaryMaterializationConversion:
      case ImplicitCastKind::kAddressSpaceConversion:
        continue;
      case ImplicitCastKind::kPointerConversion:
      case ImplicitCastKind::kPointerToMemberConversion:
        if (traits.is_null_pointer(converted->type)) continue;
        return false;
      case ImplicitCastKind::kBooleanConversion:
        if (traits.is_integral_or_enum(converted->type)) continue;
        return false;
      default:
        return false;
    }
  }
  return true;
}

auto StandardConversion::convertedConstantExpression(ExpressionAST* expression,
                                                     const Type* targetType)
    -> std::expected<ExpressionAST*, ConvertedConstantFailure> {
  auto converted = expression;
  if (!convertImplicitly(converted, targetType))
    return std::unexpected(ConvertedConstantFailure::kNoConversion);
  if (traits.is_arithmetic_or_unscoped_enum(expression->type) &&
      traits.is_narrowing_list_element(expression, targetType))
    return std::unexpected(ConvertedConstantFailure::kNarrowing);
  if (!isConvertedConstantSequence(converted, traits))
    return std::unexpected(ConvertedConstantFailure::kDisallowedConversion);
  return converted;
}

}  // namespace cxx
