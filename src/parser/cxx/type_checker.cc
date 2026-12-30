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
#include <cxx/ast_visitor.h>
#include <cxx/binder.h>
#include <cxx/builtin_signature.h>
#include <cxx/class_template_deduction.h>
#include <cxx/class_value_abi.h>
#include <cxx/control.h>
#include <cxx/decl_specs.h>
#include <cxx/dependent_types.h>
#include <cxx/device_profile_limits.h>
#include <cxx/function_body.h>
#include <cxx/implicit_conversion_sequence.h>
#include <cxx/initialization.h>
#include <cxx/literals.h>
#include <cxx/memory_layout.h>
#include <cxx/memory_order.h>
#include <cxx/name_lookup.h>
#include <cxx/names.h>
#include <cxx/overload_resolution.h>
#include <cxx/preprocessor.h>
#include <cxx/reflection.h>
#include <cxx/standard_conversion.h>
#include <cxx/symbols.h>
#include <cxx/template_argument_deduction.h>
#include <cxx/token.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/vector_components.h>
#include <cxx/views/symbols.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <format>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace cxx {

namespace {

[[nodiscard]] auto yieldsTruthValue(ExpressionAST* expr) -> bool {
  if (!expr || !type_cast<BoolType>(expr->type)) return false;
  if (auto unary = ast_cast<UnaryExpressionAST>(expr))
    return !unary->symbol && unary->op == TokenKind::T_EXCLAIM;
  auto binary = ast_cast<BinaryExpressionAST>(expr);
  if (!binary || binary->symbol) return false;
  switch (binary->op) {
    case TokenKind::T_LESS:
    case TokenKind::T_GREATER:
    case TokenKind::T_LESS_EQUAL:
    case TokenKind::T_GREATER_EQUAL:
    case TokenKind::T_EQUAL_EQUAL:
    case TokenKind::T_EXCLAIM_EQUAL:
    case TokenKind::T_AMP_AMP:
    case TokenKind::T_BAR_BAR:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] auto changesAddressSpace(const TypeTraits& traits,
                                       const Type* source, const Type* target,
                                       ValueCategory targetCategory) -> bool {
  if (targetCategory != ValueCategory::kPrValue)
    return address_space(source) != address_space(target);
  auto targetPointer = unqualified_cast<PointerType>(target);
  if (!targetPointer) return false;
  auto sourcePointer = unqualified_cast<PointerType>(traits.decay(source));
  if (!sourcePointer) return false;
  return address_space(sourcePointer->elementType()) !=
         address_space(targetPointer->elementType());
}

}  // namespace

namespace {
constexpr std::uintmax_t kMaximumAlignment = 1ULL << 32;

struct IsPotentiallyThrowing {
  TranslationUnit* unit = nullptr;

  struct CalleeFunctionType {
    [[nodiscard]] auto operator()(const FunctionType* type) const
        -> const FunctionType* {
      return type;
    }

    [[nodiscard]] auto operator()(const PointerType* type) const
        -> const FunctionType* {
      return type_cast<FunctionType>(type->elementType());
    }

    [[nodiscard]] auto operator()(const BlockPointerType* type) const
        -> const FunctionType* {
      return type->functionType();
    }

    [[nodiscard]] auto operator()(const Type*) const -> const FunctionType* {
      return nullptr;
    }
  };

  auto operator()(ExpressionAST*) -> bool { return false; }

  auto operator()(ThrowExpressionAST*) -> bool { return true; }

  auto operator()(NoexceptExpressionAST*) -> bool { return false; }

  auto operator()(CallExpressionAST* ast) -> bool {
    auto base = ast->baseExpression;
    if (!base) return true;

    FunctionSymbol* function = nullptr;
    if (auto id = ast_cast<IdExpressionAST>(base))
      function = symbol_cast<FunctionSymbol>(id->symbol);
    else if (auto member = ast_cast<MemberExpressionAST>(base))
      function = symbol_cast<FunctionSymbol>(member->symbol);

    const FunctionType* ft = nullptr;
    if (function) {
      if (unit)
        ASTRewriter::completePendingExceptionSpecification(unit, function);
      ft = type_cast<FunctionType>(function->type());
    }
    if (!ft && base->type) ft = visit(CalleeFunctionType{}, base->type);
    if (!ft || !ft->isNoexcept()) return true;
    for (auto it = ast->expressionList; it; it = it->next)
      if (apply(it->value)) return true;
    return apply(ast->baseExpression);
  }

  auto operator()(TypeConstructionAST* ast) -> bool {
    if (initializationIsPotentiallyThrowing(ast->type, ast->constructorSymbol))
      return true;
    return applyAll(ast->expressionList);
  }

  auto operator()(BinaryExpressionAST* ast) -> bool {
    if (ast->symbol && functionIsPotentiallyThrowing(ast->symbol)) return true;
    return apply(ast->leftExpression) || apply(ast->rightExpression);
  }

  auto operator()(ThreeWayComparisonExpressionAST* ast) -> bool {
    return apply(ast->comparison);
  }

  auto operator()(UnaryExpressionAST* ast) -> bool {
    if (ast->symbol && functionIsPotentiallyThrowing(ast->symbol)) return true;
    return apply(ast->expression);
  }

  auto operator()(AssignmentExpressionAST* ast) -> bool {
    if (ast->symbol && functionIsPotentiallyThrowing(ast->symbol)) return true;
    return apply(ast->leftExpression) || apply(ast->rightExpression);
  }

  auto operator()(CompoundAssignmentExpressionAST* ast) -> bool {
    if (ast->symbol && functionIsPotentiallyThrowing(ast->symbol)) return true;
    return apply(ast->targetExpression) || apply(ast->rightExpression);
  }

  auto operator()(SubscriptExpressionAST* ast) -> bool {
    if (ast->symbol && functionIsPotentiallyThrowing(ast->symbol)) return true;
    return apply(ast->baseExpression) || applyAll(ast->expressionList);
  }

  auto operator()(DeleteExpressionAST*) -> bool { return true; }

  auto operator()(CppCastExpressionAST* ast) -> bool {
    if (ast->castOp == TokenKind::T_DYNAMIC_CAST) {
      if (!ast->type || !type_cast<PointerType>(ast->type)) return true;
    }
    return apply(ast->expression);
  }

  auto operator()(CastExpressionAST* ast) -> bool {
    return apply(ast->expression);
  }

  auto operator()(PostIncrExpressionAST* ast) -> bool {
    if (!ast->baseExpression) return false;
    auto baseType = ast->baseExpression->type;
    if (unqualified_cast<ClassType>(baseType)) return true;
    return false;
  }

  auto operator()(BracedTypeConstructionAST* ast) -> bool {
    if (initializationIsPotentiallyThrowing(ast->type, ast->constructorSymbol))
      return true;
    return apply(ast->bracedInitList);
  }

  auto operator()(EqualInitializerAST* ast) -> bool {
    return apply(ast->expression);
  }

  auto operator()(BracedInitListAST* ast) -> bool {
    return applyAll(ast->expressionList);
  }

  auto operator()(ParenInitializerAST* ast) -> bool {
    return applyAll(ast->expressionList);
  }

  auto operator()(DesignatedInitializerClauseAST* ast) -> bool {
    return apply(ast->initializer);
  }

  auto operator()(ConditionExpressionAST* ast) -> bool {
    return apply(ast->initializer);
  }

  auto operator()(PackExpansionExpressionAST* ast) -> bool {
    return apply(ast->expression);
  }

  auto operator()(MemberExpressionAST* ast) -> bool {
    return apply(ast->baseExpression);
  }

  auto operator()(GenericSelectionExpressionAST* ast) -> bool {
    return apply(ast->expression);
  }

  auto operator()(BuiltinBitCastExpressionAST* ast) -> bool {
    return apply(ast->expression);
  }

  auto operator()(BuiltinConvertVectorExpressionAST* ast) -> bool {
    return apply(ast->expression);
  }

  auto operator()(VaArgExpressionAST* ast) -> bool {
    return apply(ast->expression);
  }

  auto operator()(NestedStatementExpressionAST*) -> bool { return true; }

  auto operator()(AwaitExpressionAST*) -> bool { return true; }

  auto operator()(YieldExpressionAST*) -> bool { return true; }

  auto operator()(TypeidExpressionAST* ast) -> bool {
    auto unary =
        ast_cast<UnaryExpressionAST>(stripParentheses(ast->expression));
    if (!unary || unary->op != TokenKind::T_STAR) return false;
    if (unary->symbol) return true;

    auto operand = unary->expression ? unary->expression->type : nullptr;
    auto pointerType = type_cast<PointerType>(operand);
    if (!pointerType) return false;

    auto classType = unqualified_cast<ClassType>(pointerType->elementType());
    if (!classType) return false;

    auto cls = classType->definition();
    return !cls || cls->isPolymorphic();
  }

  auto operator()(NewExpressionAST*) -> bool { return true; }

  auto operator()(ImplicitCastExpressionAST* ast) -> bool {
    if (ast->castKind == ImplicitCastKind::kUserDefinedConversion &&
        ast->conversionFunction &&
        functionIsPotentiallyThrowing(ast->conversionFunction))
      return true;
    return apply(ast->expression);
  }

  auto operator()(ConstExpressionAST* ast) -> bool {
    return apply(ast->expression);
  }

  auto operator()(DefaultInitializerExpressionAST* ast) -> bool {
    return apply(ast->expression);
  }

  auto operator()(NestedExpressionAST* ast) -> bool {
    return apply(ast->expression);
  }

  auto operator()(ConditionalExpressionAST* ast) -> bool {
    return apply(ast->condition) || apply(ast->iftrueExpression) ||
           apply(ast->iffalseExpression);
  }

  auto apply(ExpressionAST* expr) -> bool {
    if (!expr) return false;
    if (is_prvalue(expr)) {
      auto classType = unqualified_cast<ClassType>(expr->type);
      auto cls = classType ? classType->definition() : nullptr;
      auto destructor = cls ? cls->destructor() : nullptr;
      if (destructor && functionIsPotentiallyThrowing(destructor)) return true;
    }
    return visit(*this, expr);
  }

  auto applyAll(List<ExpressionAST*>* expressions) -> bool {
    for (auto expr : ListView{expressions})
      if (apply(expr)) return true;
    return false;
  }

  auto functionIsPotentiallyThrowing(FunctionSymbol* symbol) -> bool {
    if (unit) ASTRewriter::completePendingExceptionSpecification(unit, symbol);
    auto funcType = type_cast<FunctionType>(symbol->type());
    return !funcType || !funcType->isNoexcept();
  }

  auto initializationIsPotentiallyThrowing(const Type* type,
                                           FunctionSymbol* constructorSymbol)
      -> bool {
    if (constructorSymbol)
      return functionIsPotentiallyThrowing(constructorSymbol);

    auto classType = unqualified_cast<ClassType>(type);
    if (!classType) return false;

    auto cls = classType->definition();
    if (!cls || !cls->isComplete()) return true;

    auto defaultConstructor = unit->typeTraits().select_constructor(cls, {});
    if (!defaultConstructor) return cls->hasUserDeclaredConstructors();

    return functionIsPotentiallyThrowing(defaultConstructor);
  }
};

}  // namespace

auto TypeChecker::isPotentiallyThrowing(ExpressionAST* expr,
                                        TranslationUnit* unit) -> bool {
  return IsPotentiallyThrowing{unit}.apply(expr);
}

struct SpliceableEntity {
  const TypeTraits& traits;

  [[nodiscard]] auto operator()(FunctionSymbol* function) const -> bool {
    return !function->isConstructor() && !function->isDestructor();
  }

  [[nodiscard]] auto operator()(FieldSymbol* field) const -> bool {
    return field->isStatic() || traits.is_nonstatic_data_member(field);
  }

  [[nodiscard]] auto operator()(VariableSymbol*) const -> bool { return true; }
  [[nodiscard]] auto operator()(ParameterSymbol*) const -> bool { return true; }
  [[nodiscard]] auto operator()(EnumeratorSymbol*) const -> bool {
    return true;
  }
  [[nodiscard]] auto operator()(Symbol*) const -> bool { return false; }
};

struct TypeChecker::Visitor {
  TypeChecker& check;
  TypeTraits traits;

  explicit Visitor(TypeChecker& check) : check(check), traits(check.unit_) {
    stdconv_.setTypeChecker(&check);
  }

  [[nodiscard]] auto arena() const -> Arena* { return check.unit_->arena(); }

  [[nodiscard]] auto globalScope() const -> ScopeSymbol* {
    return check.unit_->globalScope();
  }

  [[nodiscard]] auto scope() const -> ScopeSymbol* { return check.scope_; }

  [[nodiscard]] auto control() const -> Control* {
    return check.unit_->control();
  }

  [[nodiscard]] auto isC() const {
    return check.unit_->language() == LanguageKind::kC;
  }

  [[nodiscard]] auto isCxx() const {
    return check.unit_->language() == LanguageKind::kCXX;
  }

  void error(SourceLocation loc, std::string message) {
    check.error(loc, std::move(message));
  }

  [[nodiscard]] auto is_dependent_type(const Type* type) const -> bool {
    return type && isDependent(check.unit_, type);
  }

  [[nodiscard]] auto is_dependent_object_expression(const Type* type) const
      -> bool {
    if (!is_dependent_type(type)) return false;
    return !isCurrentInstantiation(scope(), traits.remove_cv(type));
  }

  [[nodiscard]] auto dependent_type() const -> const Type* {
    return control()->getDependentType();
  }

  [[nodiscard]] auto in_template() const -> bool {
    return check.unit_->isTemplatedContext() ||
           isEnclosedInDependentTemplate(check.unit_, scope(), true);
  }

  template <typename SizeofAST>
  void check_sizeof_operand(SizeofAST* ast, const Type* operandType) {
    if (!operandType || is_dependent_type(operandType)) return;
    if (!require_complete_for_sizeof(ast->firstSourceLocation(), operandType)) {
      ast->type = nullptr;
      return;
    }
    ast->value = traits.size_of(operandType);
  }

  [[nodiscard]] auto require_complete_for_sizeof(SourceLocation loc,
                                                 const Type* type) -> bool {
    auto operand = traits.remove_cvref(type);
    if (auto classType = type_cast<ClassType>(
            traits.remove_cv(traits.remove_all_extents(operand))))
      traits.require_complete_class(classType->symbol());
    if (traits.is_void(operand) || traits.is_complete(operand)) return true;
    error(loc, std::format(
                   "invalid application of 'sizeof' to an "
                   "incomplete type '{}'",
                   to_diag_string(type, "", check.diagnosticPrintOptions())));
    return false;
  }

  void warning(SourceLocation loc, std::string message) {
    check.warning(loc, std::move(message));
  }

  void report_unresolved_id(IdExpressionAST* ast);

  void report_unresolved_qualified_id(IdExpressionAST* ast);

  [[nodiscard]] auto callsThroughImplicitThis(CallExpressionAST* ast,
                                              FunctionSymbol* function) -> bool;
  [[nodiscard]] auto check_this_odr_use(SourceLocation loc) -> bool;
  [[nodiscard]] auto callsWithoutImplicitObject(CallExpressionAST* ast,
                                                FunctionSymbol* function)
      -> bool;

  [[nodiscard]] auto check_non_static_data_member_use(IdExpressionAST* ast,
                                                      FieldSymbol* field)
      -> bool;

  [[nodiscard]] auto add_implicit_object_cv(const Type* fieldType,
                                            FieldSymbol* field) -> const Type*;

  [[nodiscard]] auto base_symbol(ExpressionAST* base) -> Symbol*;

  [[nodiscard]] auto overload_set_of(ExpressionAST* base) -> OverloadSetSymbol*;

  [[nodiscard]] auto designated_function_type(OverloadSetSymbol* overloadSet)
      -> const Type*;

  [[nodiscard]] auto use_named_entity(ExpressionAST* ast, SourceLocation loc)
      -> bool;

  [[nodiscard]] auto named_symbol_type(Symbol* symbol) -> const Type*;
  void setNamedSymbolResult(ExpressionAST* ast, Symbol* symbol);

  [[nodiscard]] auto explicit_template_arguments(ExpressionAST* base)
      -> std::optional<List<TemplateArgumentAST*>*>;

  [[nodiscard]] auto enclosing_function() -> FunctionSymbol*;

  [[nodiscard]] auto type_info_type(SourceLocation loc) -> const Type*;

  [[nodiscard]] auto comparison_category_type(SourceLocation loc,
                                              WellKnownName name)
      -> const Type*;

  void set_three_way_comparison_results(
      ThreeWayComparisonExpressionAST* ast, WellKnownName equalName,
      WellKnownName unorderedName = WellKnownName::T_NONE);

  StandardConversion stdconv_{check.unit_,
                              check.unit_->language() == LanguageKind::kC};

  void setResultTypeAndValueCategory(ExpressionAST* ast, const Type* type);
  void setResultTypeAndValueCategory(ExpressionAST* ast,
                                     FunctionSymbol* function);

  [[nodiscard]] auto implicit_conversion(
      ExpressionAST*& expr, const Type* destinationType,
      InitializationKind initializationKind =
          InitializationKind::kCopyInitialization) -> bool;

  [[nodiscard]] auto contextual_conversion_to_bool(ExpressionAST*& expr)
      -> bool;

  void emit_implicit_cast(ExpressionAST*& outer, ExpressionAST* inner,
                          const Type* type, ImplicitCastKind kind) {
    auto cast = ImplicitCastExpressionAST::create(arena());
    cast->castKind = kind;
    cast->expression = inner;
    cast->type = type;
    cast->valueCategory = ValueCategory::kPrValue;
    outer = cast;
  }

  [[nodiscard]] auto with_implied_object_argument(
      ExpressionAST* object, List<ExpressionAST*>* arguments)
      -> List<ExpressionAST*>* {
    auto head = make_list_node<ExpressionAST>(arena(), object);
    head->next = arguments;
    return head;
  }

  [[nodiscard]] auto make_dereference(ExpressionAST* pointer,
                                      const Type* objectType)
      -> ExpressionAST* {
    auto deref = UnaryExpressionAST::create(arena());
    deref->opLoc = pointer->firstSourceLocation();
    deref->op = TokenKind::T_STAR;
    deref->expression = pointer;
    deref->type = objectType;
    deref->valueCategory = ValueCategory::kLValue;
    return deref;
  }

  [[nodiscard]] auto make_implied_this_object(SourceLocation loc)
      -> ExpressionAST* {
    auto thisExpr = ThisExpressionAST::create(arena());
    thisExpr->thisLoc = loc;
    thisExpr->valueCategory = ValueCategory::kPrValue;
    thisExpr->type = Binder{check.unit_}.enclosingThisType(check.scope_);
    auto pointerType = unqualified_cast<PointerType>(thisExpr->type);
    if (!pointerType) return nullptr;
    return make_dereference(thisExpr, pointerType->elementType());
  }

  void check_cpp_cast_expression(CppCastExpressionAST* ast);

  enum class StaticCastMode {
    kExplicit,
    kCStyle,
  };

  [[nodiscard]] auto check_static_cast(ExpressionAST*& expression,
                                       const Type* targetType,
                                       ValueCategory targetVC) -> bool;

  [[nodiscard]] auto check_static_cast_to_derived_ref(
      ExpressionAST*& expression, const Type* targetType,
      ValueCategory targetVC, StaticCastMode mode = StaticCastMode::kExplicit)
      -> bool;

  [[nodiscard]] auto requireRuntimeTypeInformation(SourceLocation location,
                                                   std::string_view construct)
      -> bool;
  [[nodiscard]] auto check_dynamic_cast(ExpressionAST*& expression,
                                        const Type* targetType,
                                        ValueCategory targetVC) -> bool;

  [[nodiscard]] auto objectClassOf(MemberExpressionAST* ast) -> ClassSymbol*;
  [[nodiscard]] auto designatingClassOf(MemberExpressionAST* ast)
      -> ClassSymbol*;
  [[nodiscard]] auto checkMemberSelection(MemberExpressionAST* ast,
                                          Symbol* member) -> bool;
  void convertMemberObject(MemberExpressionAST* ast, ClassSymbol* target);

  [[nodiscard]] auto checkCalleeConstraints(CallExpressionAST* ast) -> bool;

  [[nodiscard]] auto checkExpressionAccessible(ExpressionAST* callee,
                                               Symbol* function) -> bool;

  [[nodiscard]] auto checkIdExpressionAccessible(IdExpressionAST* ast) -> bool;
  [[nodiscard]] auto checkTemplateKeywordName(IdExpressionAST* ast) -> bool;
  [[nodiscard]] auto checkNamedMemberAccessible(IdExpressionAST* ast,
                                                Symbol* member) -> bool;
  [[nodiscard]] auto checkMemberPointerAccessible(IdExpressionAST* ast) -> bool;

  [[nodiscard]] auto checkUnambiguousMemberLookup(ClassSymbol* classSymbol,
                                                  const Name* memberName,
                                                  Symbol* member,
                                                  SourceLocation loc) -> bool;

  [[nodiscard]] auto checkMemberAccessible(Symbol* member,
                                           ClassSymbol* designatingClass,
                                           ClassSymbol* objectClass,
                                           SourceLocation loc) -> bool;

  [[nodiscard]] auto checkOperatorAccessible(FunctionSymbol* operatorFunc,
                                             const Type* objectType,
                                             SourceLocation loc) -> bool;

  enum class BaseConversionKind {
    kDerivedToBase,
    kBaseToDerived,
    kPointerToMember,
  };

  [[nodiscard]] auto requireValidBaseConversion(
      ClassSymbol* derived, ClassSymbol* base, BaseConversionKind kind,
      SourceLocation location, bool checkAccess = true) -> bool;

  [[nodiscard]] auto requireCompleteTypeidOperand(const Type* type,
                                                  SourceLocation loc) -> bool;

  [[nodiscard]] auto binds_reference(
      ExpressionAST*& expression, const Type* targetType,
      ValueCategory targetVC, StaticCastMode mode = StaticCastMode::kExplicit)
      -> bool;

  [[nodiscard]] auto check_const_cast(ExpressionAST*& expression,
                                      const Type* targetType,
                                      ValueCategory valueCategory) -> bool;

  [[nodiscard]] auto are_similar_types(const Type* T1, const Type* T2) -> bool;

  [[nodiscard]] auto check_reinterpret_cast(ExpressionAST*& expression,
                                            const Type* targetType,
                                            ValueCategory targetVC) -> bool;

  [[nodiscard]] auto reinterpret_cast_conversion(ExpressionAST*& expression,
                                                 const Type* targetType,
                                                 ValueCategory targetVC,
                                                 bool castsAwayConstness)
      -> bool;

  [[nodiscard]] auto casts_away_constness(const Type* sourceType,
                                          const Type* targetType) -> bool;

  [[nodiscard]] auto check_cast_to_derived(ExpressionAST* expression,
                                           const Type* targetType) -> bool;

  void classify_reference_type(ExpressionAST* ast, const Type* fullType);
  void check_address_of(UnaryExpressionAST* ast);
  [[nodiscard]] auto check_addressable_storage(ExpressionAST* expression,
                                               SourceLocation loc) -> bool;
  [[nodiscard]] auto check_function_address(ExpressionAST* expression,
                                            SourceLocation loc) -> bool;
  void check_unary_promote(UnaryExpressionAST* ast);
  void report_invalid_unary_operand(UnaryExpressionAST* ast,
                                    ExpressionAST* operand);
  void check_relational(BinaryExpressionAST* ast);
  [[nodiscard]] auto vector_comparison_type(const Type* type) -> const Type*;
  [[nodiscard]] auto element_type_of(const Type* type) -> const Type*;
  [[nodiscard]] auto check_builtin_operands(TokenKind op, ExpressionAST*& left,
                                            ExpressionAST*& right,
                                            SourceLocation loc) -> const Type*;
  [[nodiscard]] auto builtin_additive_type(TokenKind op, ExpressionAST*& left,
                                           ExpressionAST*& right,
                                           SourceLocation loc) -> const Type*;
  [[nodiscard]] auto builtin_vector_shift_type(TokenKind op,
                                               ExpressionAST*& left,
                                               ExpressionAST*& right,
                                               SourceLocation loc)
      -> const Type*;
  [[nodiscard]] auto builtin_shift_type(TokenKind op, ExpressionAST*& left,
                                        ExpressionAST*& right,
                                        SourceLocation loc) -> const Type*;
  void report_invalid_operands(TokenKind op, SourceLocation loc,
                               ExpressionAST* left, ExpressionAST* right);
  void check_three_way_comparison(BinaryExpressionAST* ast);
  [[nodiscard]] auto rewrite_not_equal_as_negated_equal(
      BinaryExpressionAST* ast) -> bool;
  void check_equality(BinaryExpressionAST* ast);
  [[nodiscard]] auto prepare_comparison_operands(BinaryExpressionAST* ast)
      -> bool;
  void adjust_result_type(ExpressionAST* ast);
  void set_base_symbol(ExpressionAST* base, Symbol* sym);
  enum class CallResolution { kNoOverloadSet, kResolved, kFailed };

  struct CallCandidateSelection;
  struct ResolveCallOverload;
  struct CheckConditionalExpression;
  struct ResolveAllocationFunction;
  struct ResolveFailureDeallocation;
  struct CheckBuiltinAtomic;
  struct ResolveCallOperator;
  struct CheckMemberAccess;
  struct CheckStaticCast;

  [[nodiscard]] auto resolve_call_overload(
      CallExpressionAST* ast, const std::vector<const Type*>& argTypes)
      -> CallResolution;
  [[nodiscard]] auto resolve_function_type(CallExpressionAST* ast,
                                           bool& diagnosed)
      -> const FunctionType*;
  void diagnoseNarrowingListElement(const ImplicitConversionSequence& sequence,
                                    ExpressionAST* expr);
  [[nodiscard]] auto resolve_call_operator(CallExpressionAST* ast,
                                           bool& diagnosed)
      -> const FunctionType*;
  enum class ArrowResolution { kNotFound, kFailed, kResolved };

  [[nodiscard]] auto resolve_arrow_operator(MemberExpressionAST* ast)
      -> ArrowResolution;
  void check_function_arguments(List<ExpressionAST*>* arguments,
                                SourceLocation callLoc,
                                const FunctionType* functionType,
                                FunctionSymbol* function = nullptr);
  [[nodiscard]] auto typeCheckBuiltinDispatch(CallExpressionAST* ast,
                                              BuiltinFunctionKind kind) -> bool;
  void validateBuiltinArguments(CallExpressionAST* ast,
                                BuiltinFunctionKind kind);
  [[nodiscard]] auto checkBuiltinArithmeticOverflow(CallExpressionAST* ast)
      -> bool;
  [[nodiscard]] auto checkBuiltinSaturatingArithmetic(CallExpressionAST* ast)
      -> bool;
  [[nodiscard]] auto checkBuiltinFloatComparison(CallExpressionAST* ast)
      -> bool;

  [[nodiscard]] auto checkBuiltinInvoke(CallExpressionAST* ast) -> bool;
  [[nodiscard]] auto invokeObjectExpression(const Type* classType,
                                            ExpressionAST* object,
                                            SourceLocation loc)
      -> ExpressionAST*;
  [[nodiscard]] auto checkBuiltinAddressof(CallExpressionAST* ast) -> bool;
  void validateBuiltinAssumeAligned(CallExpressionAST* ast);
  void validateBuiltinCFStringMakeConstantString(CallExpressionAST* ast);
  void validateBuiltinAllocaWithAlign(CallExpressionAST* ast);
  void validateBuiltinStackFrameLevel(CallExpressionAST* ast);
  void validateBuiltinDeviceBarrier(CallExpressionAST* ast);
  void validateBuiltinAtomicOrders(CallExpressionAST* ast);
  void foldAtomicOrderOperands(CallExpressionAST* ast,
                               BuiltinFunctionKind kind);
  [[nodiscard]] auto foldIntegerConstant(ExpressionAST*& expression)
      -> std::optional<std::intmax_t>;
  [[nodiscard]] auto checkBuiltinVectorReduce(CallExpressionAST* ast) -> bool;
  [[nodiscard]] auto checkBuiltinShuffleVector(CallExpressionAST* ast) -> bool;
  [[nodiscard]] auto shuffleVectorResultType(const VectorType* source,
                                             std::size_t elementCount)
      -> const Type*;
  void check_member_pointer_access(BinaryExpressionAST* ast);
  [[nodiscard]] auto checkBuiltinAtomic(CallExpressionAST* ast) -> bool;
  void resolveBuiltinLibcall(CallExpressionAST* ast);
  [[nodiscard]] auto has_concrete_cast_types(ExpressionAST* expression,
                                             const Type* targetType) -> bool;
  void report_invalid_cast(SourceLocation loc, std::string_view cast,
                           const Type* sourceType, const Type* targetType);
  [[nodiscard]] auto check_c_style_cast(ExpressionAST*& expr,
                                        const Type* targetType,
                                        ValueCategory targetVC) -> bool;

  void check_prefix_increment_decrement(UnaryExpressionAST* ast,
                                        std::string_view opWord);
  [[nodiscard]] auto check_increment_operand(ExpressionAST* operand,
                                             SourceLocation opLoc,
                                             std::string_view opWord) -> bool;
  [[nodiscard]] auto check_pointer_arithmetic_operand(const Type* pointerType,
                                                      SourceLocation loc)
      -> bool;
  void check_real_imag(UnaryExpressionAST* ast);

  [[nodiscard]] auto resolve_operator_overload(
      const Type* leftType, TokenKind op, SourceLocation opLoc,
      const Type* rightType, FunctionSymbol*& symbolOut,
      ExpressionAST* leftExpr, ExpressionAST* rightExpr,
      BuiltinOperatorConversions* builtinConversions = nullptr) -> bool;

  [[nodiscard]] auto make_postfix_operator_argument() -> ExpressionAST*;

  [[nodiscard]] auto resolve_unary_overload(UnaryExpressionAST* ast) -> bool;

  void apply_operator_argument_conversions(FunctionSymbol* operatorFunc,
                                           ExpressionAST*& leftExpression,
                                           ExpressionAST*& rightExpression);

  void apply_unary_operator_argument_conversion(FunctionSymbol* operatorFunc,
                                                ExpressionAST*& expression);

  void adjust_member_operator_object_argument(FunctionSymbol* operatorFunc,
                                              ExpressionAST*& objectExpression);

  void mark_virtual_dispatch(CallExpressionAST* ast);

  [[nodiscard]] auto require_builtin_operands(BinaryExpressionAST* ast) -> bool;

  void convert_class_operand(ImplicitConversionSequence conversion,
                             ExpressionAST*& operand);

  [[nodiscard]] auto resolve_binary_overload(BinaryExpressionAST* ast) -> bool;

  [[nodiscard]] auto resolve_assignment_overload(AssignmentExpressionAST* ast)
      -> bool;

  [[nodiscard]] auto assignsAcrossAddressSpaces(const Type* left) -> bool {
    if (!traits.is_class_or_union(left) || !address_space(left)) return true;
    return traits.select_assignment_operator(
               control()->getLvalueReferenceType(left),
               assignedValueType(left)) != nullptr;
  }

  [[nodiscard]] auto assignedValueType(const Type* left) const -> const Type* {
    auto type = traits.adjusted_cv_type(left);
    if (!traits.is_class_or_union(type)) return type;
    return traits.remove_address_space(type);
  }

  [[nodiscard]] auto resolve_compound_assignment_overload(
      CompoundAssignmentExpressionAST* ast) -> bool;

  void requireStaticFieldValue(FieldSymbol* field);

  [[nodiscard]] auto check_member_access(MemberExpressionAST* ast) -> bool;
  [[nodiscard]] auto is_modifiable_lvalue(ExpressionAST* expr) -> bool;
  [[nodiscard]] auto isDeviceConstantStorage(const Type* type) -> bool;
  [[nodiscard]] auto check_modifiable_lvalue(ExpressionAST* expr,
                                             SourceLocation loc,
                                             std::string_view action) -> bool;
  [[nodiscard]] auto check_vector_component_access(MemberExpressionAST* ast,
                                                   const Type* objectType)
      -> bool;
  [[nodiscard]] auto check_pseudo_destructor_access(MemberExpressionAST* ast)
      -> bool;

  void reportDestroyedTypeMismatch(DestructorIdAST* dtor);
  [[nodiscard]] auto namesDestroyedType(MemberExpressionAST* ast,
                                        DestructorIdAST* dtor,
                                        const Type* destroyedType) -> bool;

  void check_static_assert(StaticAssertDeclarationAST* ast);

  [[nodiscard]] auto appendDefaultArguments(CallExpressionAST* ast,
                                            FunctionSymbol* func, int argCount,
                                            int totalParams) -> bool {
    if (argCount >= totalParams) return true;
    if (check.append_default_arguments(func, &ast->expressionList,
                                       ast->firstSourceLocation()))
      return true;
    ast->type = nullptr;
    return false;
  }

  auto deduceTemplateArguments(
      FunctionSymbol* func, List<ExpressionAST*>* expressionList,
      List<TemplateArgumentAST*>* explicitTemplateArgumentList = nullptr,
      DeductionFailure* failure = nullptr)
      -> std::optional<List<TemplateArgumentAST*>*> {
    TemplateArgumentDeduction deduction(check.unit_);
    auto deduced =
        deduction.deduce(func, expressionList, explicitTemplateArgumentList);
    if (!deduced && failure) *failure = deduction.failure();
    return deduced;
  }

  auto checkBuiltinSourceLocation(CallExpressionAST* ast) -> bool;

  void operator()(CharLiteralExpressionAST* ast);
  void operator()(BoolLiteralExpressionAST* ast);
  void operator()(IntLiteralExpressionAST* ast);
  void operator()(FloatLiteralExpressionAST* ast);
  void operator()(NullptrLiteralExpressionAST* ast);
  void operator()(StringLiteralExpressionAST* ast);
  void operator()(UserDefinedStringLiteralExpressionAST* ast);
  void operator()(ObjectLiteralExpressionAST* ast);
  void operator()(ThisExpressionAST* ast);
  void operator()(PackIndexExpressionAST* ast);
  void operator()(GenericSelectionExpressionAST* ast);
  void operator()(NestedStatementExpressionAST* ast);
  void convert_statement_expression_result(ExpressionAST*& expr);
  void operator()(DefaultInitializerExpressionAST* ast);
  void operator()(NestedExpressionAST* ast);
  void operator()(IdExpressionAST* ast);
  void operator()(LambdaExpressionAST* ast);
  void operator()(BlockLiteralExpressionAST* ast);
  void operator()(FoldExpressionAST* ast);
  void operator()(RightFoldExpressionAST* ast);
  void operator()(LeftFoldExpressionAST* ast);
  void operator()(RequiresExpressionAST* ast);
  void operator()(VaArgExpressionAST* ast);
  void operator()(SubscriptExpressionAST* ast);
  auto check_subscript_operator(SubscriptExpressionAST* ast) -> bool;
  void check_subscript_element(SubscriptExpressionAST* ast);
  void operator()(CallExpressionAST* ast);
  [[nodiscard]] auto deduceConstructedPlaceholderType(
      const Type* declaredType, List<ExpressionAST*>* expressionList,
      SourceLocation location) -> const Type*;
  void operator()(TypeConstructionAST* ast);
  void operator()(BracedTypeConstructionAST* ast);
  void operator()(SpliceMemberExpressionAST* ast);
  void operator()(MemberExpressionAST* ast);
  void operator()(PostIncrExpressionAST* ast);
  void operator()(CppCastExpressionAST* ast);
  void operator()(BuiltinBitCastExpressionAST* ast);
  void operator()(BuiltinConvertVectorExpressionAST* ast);
  void operator()(BuiltinOffsetofExpressionAST* ast);
  [[nodiscard]] auto resolveOffsetofDesignator(DesignatorAST* designator,
                                               const Type*& designatedType)
      -> bool;
  void operator()(TypeidExpressionAST* ast);
  void operator()(TypeidOfTypeExpressionAST* ast);
  void operator()(SpliceExpressionAST* ast);
  [[nodiscard]] auto splicedMeta(SplicerAST* splicer) -> std::shared_ptr<Meta>;
  [[nodiscard]] auto splicedConstruct(const Meta& meta) -> ExpressionAST*;
  [[nodiscard]] auto splicedMember(SpliceMemberExpressionAST* ast)
      -> ExpressionAST*;
  [[nodiscard]] auto splicedBaseSubobject(MemberExpressionAST* member,
                                          BaseClassSymbol* base,
                                          ClassSymbol* objectClass)
      -> ExpressionAST*;
  [[nodiscard]] auto splicedSymbol(SplicerAST* splicer) -> Symbol*;
  void operator()(GlobalScopeReflectExpressionAST* ast);
  void operator()(NamespaceReflectExpressionAST* ast);
  void operator()(TypeIdReflectExpressionAST* ast);
  void operator()(ReflectExpressionAST* ast);
  void operator()(LabelAddressExpressionAST* ast);
  void operator()(UnaryExpressionAST* ast);
  void operator()(AwaitExpressionAST* ast);
  void operator()(SizeofExpressionAST* ast);
  void operator()(SizeofTypeExpressionAST* ast);
  void operator()(SizeofPackExpressionAST* ast);
  void operator()(AlignofTypeExpressionAST* ast);
  void operator()(AlignofExpressionAST* ast);
  void operator()(NoexceptExpressionAST* ast);
  void operator()(NewExpressionAST* ast);

  void resolveAllocationFunctions(NewExpressionAST* ast,
                                  const Type* elementType, bool isArrayNew);
  void operator()(DeleteExpressionAST* ast);
  void operator()(CastExpressionAST* ast);
  void operator()(ImplicitCastExpressionAST* ast);
  void operator()(ConstExpressionAST* ast);
  void operator()(BinaryExpressionAST* ast);
  void operator()(ThreeWayComparisonExpressionAST* ast);
  void operator()(ConditionalExpressionAST* ast);
  void operator()(YieldExpressionAST* ast);
  void operator()(ThrowExpressionAST* ast);
  void operator()(AssignmentExpressionAST* ast);
  void operator()(TargetExpressionAST* ast);
  void operator()(RightExpressionAST* ast);
  void operator()(CompoundAssignmentExpressionAST* ast);
  void operator()(PackExpansionExpressionAST* ast);
  void operator()(DesignatedInitializerClauseAST* ast);
  void operator()(TypeTraitExpressionAST* ast);
  void operator()(ConditionExpressionAST* ast);
  void operator()(EqualInitializerAST* ast);
  void operator()(BracedInitListAST* ast);
  void operator()(ParenInitializerAST* ast);
};

void TypeChecker::Visitor::operator()(CharLiteralExpressionAST* ast) {
  ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(BoolLiteralExpressionAST* ast) {
  if (!ast->type) ast->type = control()->getBoolType();
  ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(IntLiteralExpressionAST* ast) {
  ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(FloatLiteralExpressionAST* ast) {
  ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(NullptrLiteralExpressionAST* ast) {
  if (!ast->type) ast->type = control()->getNullptrType();
  ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(StringLiteralExpressionAST* ast) {
  ast->valueCategory = ValueCategory::kLValue;
}

void TypeChecker::Visitor::operator()(
    UserDefinedStringLiteralExpressionAST* ast) {}

void TypeChecker::Visitor::operator()(ObjectLiteralExpressionAST* ast) {
  if (ast->typeId) {
    ast->type = ast->typeId->type;
  }
  ast->valueCategory = ValueCategory::kLValue;

  if (ast->type && ast->bracedInitList) {
    check.check_braced_init_list(ast->type, ast->bracedInitList,
                                 InitializationKind::kDirectListInitialization);
  }

  if (auto unbounded = type_cast<UnboundedArrayType>(ast->type)) {
    if (ast->bracedInitList) {
      auto elementType = unbounded->elementType();
      if (auto stringInit = stringLiteralInitialization(
              traits, unbounded, singleInitializerClause(ast->bracedInitList));
          stringInit && stringInit->compatible)
        ast->type = control()->getBoundedArrayType(elementType,
                                                   stringInit->elementCount);

      if (type_cast<UnboundedArrayType>(ast->type)) {
        size_t count = 0;
        for (auto it = ast->bracedInitList->expressionList; it; it = it->next)
          ++count;
        if (count > 0) {
          ast->type = control()->getBoundedArrayType(elementType, count);
        }
      }

      ast->bracedInitList->type = ast->type;
    }
  }

  if (ast->type) {
    auto symbol =
        control()->newVariableSymbol(scope(), ast->firstSourceLocation());
    symbol->setType(ast->type);
    symbol->setStatic(true);
    ast->symbol = symbol;

    if (ast->bracedInitList) {
      auto interp = ASTInterpreter{check.unit_, check.scope_};
      auto value = interp.evaluate(ast->bracedInitList);
      symbol->setConstValue(value);
    }
  }
}

void TypeChecker::Visitor::operator()(ThisExpressionAST* ast) {
  Binder binder{check.unit_};
  ast->type = binder.enclosingThisType(check.scope_);
  if (!ast->type) {
    error(ast->thisLoc, "'this' outside an implicit object member function");
    return;
  }
  (void)check_this_odr_use(ast->thisLoc);
}

void TypeChecker::Visitor::operator()(PackIndexExpressionAST* ast) {
  if (!ast->indexExpression) {
    error(ast->firstSourceLocation(), "missing index expression in pack index");
    return;
  }

  if (in_template()) {
    ast->valueCategory = ValueCategory::kLValue;
    ast->type = dependent_type();
  }
}

void TypeChecker::Visitor::operator()(GenericSelectionExpressionAST* ast) {
  if (in_template() && isDependent(check.unit_, ast)) {
    ast->matchedAssocIndex = -1;
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  struct {
    Visitor& self;
    GenericSelectionExpressionAST* ast;
    DefaultGenericAssociationAST* defaultAssoc = nullptr;
    const Type* selectorType = nullptr;
    int index = 0;
    int defaultAssocIndex = -1;

    [[nodiscard]] auto control() -> Control* { return self.control(); }

    void operator()(DefaultGenericAssociationAST* assoc) {
      if (defaultAssoc) {
        self.error(ast->firstSourceLocation(),
                   "multiple default associations in _Generic selection");
        return;
      }

      defaultAssoc = assoc;
      defaultAssocIndex = index;
    }

    void operator()(TypeGenericAssociationAST* assoc) {
      if (!self.traits.is_compatible(selectorType, assoc->typeId->type)) {
        return;
      }

      if (ast->matchedAssocIndex != -1) {
        self.error(
            ast->firstSourceLocation(),
            std::format("multiple matching types for _Generic selector "
                        "of type '{}'",
                        to_diag_string(selectorType, "",
                                       self.check.diagnosticPrintOptions())));
        return;
      }

      ast->type = assoc->expression->type;
      ast->valueCategory = assoc->expression->valueCategory;
      ast->matchedAssocIndex = index;
    }

    void check() {
      ast->matchedAssocIndex = -1;

      if (!ast->expression) {
        self.error(ast->firstSourceLocation(),
                   "generic selection expression without selector");
        return;
      }

      selectorType = self.traits.decay(ast->expression->type);

      if (!selectorType) {
        self.error(ast->firstSourceLocation(),
                   "generic selection expression with invalid selector type");
        return;
      }

      for (auto assoc : ListView{ast->genericAssociationList}) {
        visit(*this, assoc);
        ++index;
      }

      if (ast->matchedAssocIndex == -1 && defaultAssoc) {
        ast->type = defaultAssoc->expression->type;
        ast->valueCategory = defaultAssoc->expression->valueCategory;
        ast->matchedAssocIndex = defaultAssocIndex;
      }

      if (ast->matchedAssocIndex == -1) {
        self.error(
            ast->firstSourceLocation(),
            std::format("no matching type for _Generic selector of type '{}'",
                        to_diag_string(selectorType, "",
                                       self.check.diagnosticPrintOptions())));
      }
    }
  } v{*this, ast};

  v.check();
}

void TypeChecker::Visitor::operator()(NestedStatementExpressionAST* ast) {
  if (!ast->statement) {
    error(ast->firstSourceLocation(), "expected a compound statement");
    return;
  }

  ast->type = control()->getVoidType();
  ast->valueCategory = ValueCategory::kPrValue;

  StatementAST* lastStatement = nullptr;
  for (auto node : ListView{ast->statement->statementList})
    lastStatement = node;

  auto result = ast_cast<ExpressionStatementAST>(lastStatement);
  if (!result || !result->expression) return;
  convert_statement_expression_result(result->expression);
  ast->type = result->expression->type;
}

void TypeChecker::Visitor::convert_statement_expression_result(
    ExpressionAST*& expr) {
  if (!expr->type || is_dependent_type(expr->type)) return;

  stdconv_.decayOperand(expr);
  if (!is_glvalue(expr)) return;

  if (!isCxx() || !traits.is_class_or_union(expr->type)) {
    stdconv_.prepareOperand(expr);
    return;
  }

  if (!implicit_conversion(expr, traits.remove_cv(expr->type))) {
    error(expr->firstSourceLocation(),
          std::format("the value of type '{}' of a statement expression cannot "
                      "be copied",
                      to_diag_string(expr->type, "",
                                     check.diagnosticPrintOptions())));
    return;
  }
  check.useConversionFunction(expr);
}

void TypeChecker::Visitor::operator()(DefaultInitializerExpressionAST* ast) {
  if (!ast->expression) return;
  ast->type = ast->expression->type;
  ast->valueCategory = ast->expression->valueCategory;
}

void TypeChecker::Visitor::operator()(NestedExpressionAST* ast) {
  if (!ast->expression) {
    error(ast->firstSourceLocation(), "expected an expression");
    return;
  }

  if (!ast->expression->type) return;

  ast->type = ast->expression->type;
  ast->valueCategory = ast->expression->valueCategory;
}

auto TypeChecker::Visitor::check_non_static_data_member_use(
    IdExpressionAST* ast, FieldSymbol* field) -> bool {
  if (!check.unit_->isPotentiallyEvaluated()) return true;
  if (check.unit_->isInstantiatedUse()) return true;
  if (field->capturedEntity()) return true;
  if (ast->nestedNameSpecifier &&
      check.expressionPosition_ == ExpressionPosition::kAddressOfOperand)
    return true;
  auto owner = field->parent();
  for (auto unnamed = symbol_cast<ClassSymbol>(owner);
       unnamed && !unnamed->name(); unnamed = symbol_cast<ClassSymbol>(owner))
    owner = unnamed->parent();
  if (!symbol_cast<ClassSymbol>(owner)) return true;
  auto thisType = Binder{check.unit_}.enclosingThisType(scope());
  if (thisType && is_dependent_type(thisType)) return true;
  if (thisType &&
      traits.is_member_of_object_type(traits.remove_pointer(thisType), field)) {
    if (check_this_odr_use(get_name_location(ast))) return true;
    ast->type = nullptr;
    return false;
  }
  error(get_name_location(ast),
        std::format("invalid use of non-static data member '{}'",
                    to_diag_string(field->name())));
  ast->type = nullptr;
  return false;
}

auto TypeChecker::Visitor::check_this_odr_use(SourceLocation loc) -> bool {
  if (!check.unit_->isPotentiallyEvaluated()) return true;
  if (Binder{check.unit_}.isThisOdrUsable(scope())) return true;
  error(loc,
        "'*this' cannot be implicitly captured in a lambda with no "
        "capture-default specified");
  return false;
}

auto TypeChecker::Visitor::callsThroughImplicitThis(CallExpressionAST* ast,
                                                    FunctionSymbol* function)
    -> bool {
  if (!function->isImplicitObjectMemberFunction()) return false;
  return ast_cast<IdExpressionAST>(stripParentheses(ast->baseExpression)) !=
         nullptr;
}

auto TypeChecker::Visitor::callsWithoutImplicitObject(CallExpressionAST* ast,
                                                      FunctionSymbol* function)
    -> bool {
  if (!callsThroughImplicitThis(ast, function)) return false;
  auto thisType = Binder{check.unit_}.enclosingThisType(scope());
  if (!thisType) return true;
  if (is_dependent_type(thisType)) return false;
  return !traits.is_member_of_object_type(traits.remove_pointer(thisType),
                                          function);
}

auto TypeChecker::Visitor::add_implicit_object_cv(const Type* fieldType,
                                                  FieldSymbol* field)
    -> const Type* {
  if (traits.is_reference(field->type())) return fieldType;

  auto fieldClass = symbol_cast<ClassSymbol>(field->parent());
  if (!fieldClass) return fieldType;

  auto binder = Binder{check.unit_};
  auto thisType = binder.enclosingThisType(scope());
  if (!thisType) return fieldType;

  auto objectType = traits.remove_pointer(thisType);
  auto objectClass = type_cast<ClassType>(traits.remove_cv(objectType));
  if (!objectClass) return fieldType;
  auto definition = objectClass->definition();
  if (definition != fieldClass && !definition->hasBaseClass(fieldClass))
    return fieldType;

  auto cv = cv_qualifiers(objectType);
  if (field->isMutable()) cv &= ~CvQualifiers::kConst;

  return traits.add_cv(fieldType, cv);
}

void TypeChecker::Visitor::operator()(IdExpressionAST* ast) {
  if (!ast->symbol) {
    if (!ast->nestedNameSpecifier) {
      report_unresolved_id(ast);
      return;
    }

    if (!isDependent(check.unit_, ast->nestedNameSpecifier)) {
      report_unresolved_qualified_id(ast);
    } else if (in_template()) {
      ast->type = dependent_type();
      ast->valueCategory = ValueCategory::kPrValue;
    }

    return;
  }

  if (!checkIdExpressionAccessible(ast)) return;
  if (!checkTemplateKeywordName(ast)) return;

  if (auto usingDecl = symbol_cast<UsingDeclarationSymbol>(ast->symbol)) {
    if (usingDecl->target()) {
      ast->symbol = resolve_using_declaration(ast->symbol);
    } else if (usingDecl->isUsingIfExists() || !in_template()) {
      error(get_name_location(ast),
            "reference to unresolved using declaration");
      return;
    } else {
      ast->type = dependent_type();
      ast->valueCategory = ValueCategory::kLValue;
      return;
    }
  }

  if (symbol_cast<ConceptSymbol>(ast->symbol)) {
    ast->type = control()->getBoolType();
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  if (auto overloadSet = symbol_cast<OverloadSetSymbol>(ast->symbol)) {
    if (in_template() &&
        hasDependentTemplateArguments(check.unit_, ast->unqualifiedId)) {
      ast->type = dependent_type();
      ast->valueCategory = ValueCategory::kPrValue;
      return;
    }

    ast->type = designated_function_type(overloadSet);
    ast->valueCategory = ValueCategory::kLValue;
    if (use_named_entity(ast, get_name_location(ast))) ast->type = nullptr;
    return;
  }

  if (namesTypeDependentVariable(check.unit_, ast->symbol)) {
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kLValue;
    return;
  }

  setNamedSymbolResult(ast, ast->symbol);
  if (use_named_entity(ast, get_name_location(ast))) {
    ast->type = nullptr;
    return;
  }
  ASTRewriter::requireVariableValue(check.unit_,
                                    symbol_cast<VariableSymbol>(ast->symbol),
                                    get_name_location(ast));
  if (ast->valueCategory == ValueCategory::kPrValue) return;

  if (!ast->nestedNameSpecifier) {
    if (auto type = Binder{check.unit_}.copyCaptureAccessType(
            ast->symbol, scope(), get_name_location(ast))) {
      ast->type = type;
      return;
    }
  }

  auto field = symbol_cast<FieldSymbol>(ast->symbol);
  if (!field) return;

  if (field->isStatic()) {
    requireStaticFieldValue(field);
    return;
  }

  if (!check_non_static_data_member_use(ast, field)) return;

  if (ast->nestedNameSpecifier) return;

  ast->type = add_implicit_object_cv(ast->type, field);
}

void TypeChecker::Visitor::operator()(LambdaExpressionAST* ast) {
  ast->valueCategory = ValueCategory::kPrValue;

  if (!ast->symbol || ast->type) return;

  if (in_template()) {
    ast->type = dependent_type();
    return;
  }

  error(ast->lbracketLoc, "closure type was not built for this lambda");
  ast->type = nullptr;
}

void TypeChecker::Visitor::operator()(BlockLiteralExpressionAST* ast) {
  ast->valueCategory = ValueCategory::kPrValue;
  if (ast->type || !in_template()) return;
  ast->type = dependent_type();
}

void TypeChecker::Visitor::operator()(FoldExpressionAST* ast) {
  if (!ast->leftExpression && !ast->rightExpression) {
    error(ast->firstSourceLocation(), "expected a fold operand");
    return;
  }

  if (ast->op == TokenKind::T_EOF_SYMBOL ||
      ast->foldOp == TokenKind::T_EOF_SYMBOL) {
    error(ast->firstSourceLocation(), "expected a fold operator");
    return;
  }

  if (ast->op != ast->foldOp) {
    error(ast->firstSourceLocation(),
          std::format("mismatched fold operators '{}' and '{}'",
                      Token::spell(ast->op), Token::spell(ast->foldOp)));
    return;
  }

  if (!ast->type) {
    if (ast->leftExpression && ast->leftExpression->type) {
      ast->type = ast->leftExpression->type;
    } else if (ast->rightExpression && ast->rightExpression->type) {
      ast->type = ast->rightExpression->type;
    }
  }

  if (!ast->type && (ast->leftExpression || ast->rightExpression)) {
    error(ast->firstSourceLocation(), "invalid fold expression operand");
    return;
  }

  if (ast->valueCategory == ValueCategory::kNone)
    ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(RightFoldExpressionAST* ast) {
  if (!ast->expression) {
    error(ast->firstSourceLocation(), "expected a fold operand");
    return;
  }

  if (ast->op == TokenKind::T_EOF_SYMBOL) {
    error(ast->firstSourceLocation(), "expected a fold operator");
    return;
  }

  if (!ast->type && ast->expression) ast->type = ast->expression->type;

  if (!ast->type) {
    error(ast->firstSourceLocation(), "invalid fold expression operand");
    return;
  }

  if (ast->valueCategory == ValueCategory::kNone)
    ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(LeftFoldExpressionAST* ast) {
  if (!ast->expression) {
    error(ast->firstSourceLocation(), "expected a fold operand");
    return;
  }

  if (ast->op == TokenKind::T_EOF_SYMBOL) {
    error(ast->firstSourceLocation(), "expected a fold operator");
    return;
  }

  if (!ast->type && ast->expression) ast->type = ast->expression->type;

  if (!ast->type) {
    error(ast->firstSourceLocation(), "invalid fold expression operand");
    return;
  }

  if (ast->valueCategory == ValueCategory::kNone)
    ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(RequiresExpressionAST* ast) {
  ast->type = control()->getBoolType();
  ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(VaArgExpressionAST* ast) {
  if (!ast->expression) {
    error(ast->firstSourceLocation(), "expected an expression");
    return;
  }

  if (!ast->typeId || !ast->typeId->type) {
    error(ast->firstSourceLocation(), "expected a type");
    return;
  }

  ast->type = ast->typeId->type;
  ast->valueCategory = ValueCategory::kPrValue;
}

auto TypeChecker::Visitor::check_subscript_operator(SubscriptExpressionAST* ast)
    -> bool {
  if (!isCxx()) return false;
  std::vector<ExpressionAST*> arguments;
  for (auto argument : ListView{ast->expressionList})
    arguments.push_back(argument);
  OverloadResolution resolution{check.unit_};
  resolution.setAccessingScope(scope());
  auto candidates =
      resolution.subscriptCandidates(ast->baseExpression, arguments);
  if (resolution.wasLastLookupAmbiguous()) {
    error(ast->lbracketLoc, "member 'operator[]' is ambiguous");
    return true;
  }
  auto [best, ambiguous] =
      resolution.selectBestViableFunction(candidates, true);
  if (ambiguous) {
    error(ast->lbracketLoc, "call to overloaded operator '[]' is ambiguous");
    return true;
  }
  if (!best) return false;
  if (!best->symbol) {
    if (!traits.is_array(ast->baseExpression->type))
      check.applyImplicitConversion(*best->objectConversion,
                                    ast->baseExpression);
    auto& index = ast->expressionList->value;
    if (!traits.is_array(index->type))
      check.applyImplicitConversion(best->conversions.front(), index);
    return false;
  }
  auto function = best->symbol;
  (void)check.useFunction(function, ast->lbracketLoc);
  (void)checkOperatorAccessible(function, ast->baseExpression->type,
                                ast->lbracketLoc);
  ASTRewriter::instantiateSelectedSpecializationDefinition(
      check.unit_, function, best->deducedTemplateArgs);
  ast->symbol = function;
  if (function->isImplicitObjectMemberFunction()) {
    check.applyImplicitConversion(*best->objectConversion, ast->baseExpression);
    adjust_member_operator_object_argument(function, ast->baseExpression);
  }
  auto type = type_cast<FunctionType>(function->type());
  if (function->hasExplicitObjectParameter()) {
    auto args = make_list_node(arena(), ast->baseExpression);
    args->next = ast->expressionList;
    if (!check.append_default_arguments(function, &args, ast->lbracketLoc)) {
      ast->type = nullptr;
      return true;
    }
    check_function_arguments(args, ast->lbracketLoc, type, function);
    ast->baseExpression = args->value;
    ast->expressionList = args->next;
  } else {
    if (!check.append_default_arguments(function, &ast->expressionList,
                                        ast->lbracketLoc)) {
      ast->type = nullptr;
      return true;
    }
    check_function_arguments(ast->expressionList, ast->lbracketLoc, type,
                             function);
  }
  ast->isVirtualDispatch =
      traits.is_virtual_member_dispatch(function, ast->baseExpression);
  setResultTypeAndValueCategory(ast, function);
  return true;
}

void TypeChecker::Visitor::check_subscript_element(
    SubscriptExpressionAST* ast) {
  if (!isCxx()) return;
  (void)traits.require_complete_class(ast->type);
  if (traits.is_object(ast->type) && traits.is_complete(ast->type)) return;
  error(ast->lbracketLoc,
        std::format(
            "subscript requires a completely-defined object type, "
            "not '{}'",
            to_diag_string(ast->type, "", check.diagnosticPrintOptions())));
  ast->type = nullptr;
}

void TypeChecker::Visitor::operator()(SubscriptExpressionAST* ast) {
  if (!ast->baseExpression) {
    error(ast->firstSourceLocation(), "expected an expression before '['");
    return;
  }
  if (!ast->baseExpression->type) return;
  bool dependent = is_dependent_type(ast->baseExpression->type);
  for (auto argument : ListView{ast->expressionList})
    dependent = dependent || !hasConcreteType(check.unit_, argument);
  if (in_template() && dependent) {
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kLValue;
    return;
  }
  ast->type = nullptr;
  for (auto argument : ListView{ast->expressionList}) {
    if (!argument->type && !ast_cast<BracedInitListAST>(argument)) return;
  }
  if (check_subscript_operator(ast)) return;
  if (!ast->expressionList || ast->expressionList->next) {
    error(ast->lbracketLoc, "built-in subscript requires exactly one argument");
    return;
  }
  auto& indexExpression = ast->expressionList->value;
  if (ast_cast<BracedInitListAST>(indexExpression)) {
    error(ast->lbracketLoc,
          "built-in subscript argument must be an assignment-expression");
    return;
  }
  auto array_subscript = [this](ExpressionAST* ast, ExpressionAST*& base,
                                ExpressionAST*& index) {
    if (!traits.is_array(base->type)) return false;
    if (!traits.is_integral_or_unscoped_enum(index->type)) return false;

    (void)stdconv_.temporaryMaterialization(base);
    stdconv_.promoteOperand(index);

    ast->type = traits.get_element_type(base->type);
    ast->valueCategory = base->valueCategory;
    return true;
  };

  auto pointer_subscript = [this](ExpressionAST* ast, ExpressionAST*& base,
                                  ExpressionAST*& index) {
    if (!traits.is_pointer(base->type)) return false;
    if (!traits.is_integral_or_unscoped_enum(index->type)) return false;

    stdconv_.prepareOperand(base);

    stdconv_.promoteOperand(index);

    ast->type = traits.get_element_type(base->type);
    ast->valueCategory = ValueCategory::kLValue;
    return true;
  };

  auto vector_subscript = [this](ExpressionAST* ast, ExpressionAST*& base,
                                 ExpressionAST*& index) {
    if (!traits.is_vector(base->type)) return false;
    if (!traits.is_integral_or_unscoped_enum(index->type)) return false;

    stdconv_.promoteOperand(index);

    ast->type = traits.add_qualifiers(traits.get_element_type(base->type),
                                      cv_qualifiers(base->type),
                                      address_space(base->type));
    ast->valueCategory = base->valueCategory;
    return true;
  };

  if (array_subscript(ast, ast->baseExpression, indexExpression))
    return check_subscript_element(ast);
  if (array_subscript(ast, indexExpression, ast->baseExpression))
    return check_subscript_element(ast);
  if (pointer_subscript(ast, ast->baseExpression, indexExpression))
    return check_subscript_element(ast);
  if (pointer_subscript(ast, indexExpression, ast->baseExpression))
    return check_subscript_element(ast);
  if (vector_subscript(ast, ast->baseExpression, indexExpression))
    return check_subscript_element(ast);

  error(ast->firstSourceLocation(),
        std::format("invalid subscript of type '{}' with index type '{}'",
                    to_diag_string(ast->baseExpression->type, "",
                                   check.diagnosticPrintOptions()),
                    to_diag_string(indexExpression->type, "",
                                   check.diagnosticPrintOptions())));
}

void TypeChecker::Visitor::set_base_symbol(ExpressionAST* base, Symbol* sym) {
  base = stripParentheses(base);
  if (auto id = ast_cast<IdExpressionAST>(base))
    id->symbol = sym;
  else if (auto member = ast_cast<MemberExpressionAST>(base))
    member->symbol = sym;
}

auto TypeChecker::Visitor::designated_function_type(
    OverloadSetSymbol* overloadSet) -> const Type* {
  if (overloadSet->hasUnresolvedUsingDeclaration()) return dependent_type();
  if (auto function = designatedFunction(overloadSet))
    return named_symbol_type(function);
  return overloadSet->type();
}

auto TypeChecker::Visitor::use_named_entity(ExpressionAST* ast,
                                            SourceLocation loc) -> bool {
  auto symbol = base_symbol(ast);
  if (traits.is_variable(symbol))
    return check.rejectsUndeducedPlaceholder(symbol, loc);

  auto function = designatedFunction(symbol);
  if (!function || function->isTemplatePattern()) return false;
  if (check.expressionPosition_ == ExpressionPosition::kCallee) return false;
  if (in_template() && isTypeDependent(check.unit_, ast)) return false;
  if (check.expressionPosition_ == ExpressionPosition::kReflectOperand)
    return check.rejectsUndeducedPlaceholder(function, loc);
  return check.useFunction(function, loc);
}

auto TypeChecker::Visitor::named_symbol_type(Symbol* symbol) -> const Type* {
  if (auto parameter = symbol_cast<NonTypeParameterSymbol>(symbol))
    return traits.constant_template_parameter_type(parameter);
  return ASTRewriter::completedSymbolType(check.unit_, symbol);
}

void TypeChecker::Visitor::setNamedSymbolResult(ExpressionAST* ast,
                                                Symbol* symbol) {
  auto type = named_symbol_type(symbol);
  ast->type = traits.remove_reference(type);
  ast->valueCategory = ValueCategory::kLValue;
  if (symbol->isNonTypeParameter()) {
    if (traits.is_reference(type)) return;
    if (traits.is_class_or_union(type)) {
      ast->type = traits.add_const(type);
      return;
    }
  } else if (!symbol->isEnumerator()) {
    return;
  }
  ast->valueCategory = ValueCategory::kPrValue;
  adjust_result_type(ast);
}

auto TypeChecker::Visitor::overload_set_of(ExpressionAST* base)
    -> OverloadSetSymbol* {
  if (auto ovl = type_cast<OverloadSetType>(base->type)) return ovl->symbol();
  return symbol_cast<OverloadSetSymbol>(base_symbol(base));
}

auto TypeChecker::Visitor::base_symbol(ExpressionAST* base) -> Symbol* {
  base = stripParentheses(base);
  if (auto id = ast_cast<IdExpressionAST>(base)) return id->symbol;
  if (auto member = ast_cast<MemberExpressionAST>(base)) return member->symbol;
  return nullptr;
}

auto TypeChecker::Visitor::explicit_template_arguments(ExpressionAST* base)
    -> std::optional<List<TemplateArgumentAST*>*> {
  base = stripParentheses(base);
  auto unqualifiedId = [&]() -> UnqualifiedIdAST* {
    if (auto id = ast_cast<IdExpressionAST>(base)) return id->unqualifiedId;
    if (auto member = ast_cast<MemberExpressionAST>(base))
      return member->unqualifiedId;
    return nullptr;
  }();

  if (!name_cast<TemplateId>(get_name(control(), unqualifiedId)))
    return std::nullopt;
  return get_template_arguments(unqualifiedId);
}

auto TypeChecker::Visitor::enclosing_function() -> FunctionSymbol* {
  if (!check.scope_) return nullptr;
  if (auto func = symbol_cast<FunctionSymbol>(check.scope_)) return func;
  return check.scope_->enclosingFunction();
}

struct TypeChecker::Visitor::CallCandidateSelection {
  Visitor& visitor;
  TypeChecker& check;
  TypeTraits traits;
  OverloadResolution resolution;

  explicit CallCandidateSelection(Visitor& visitor)
      : visitor(visitor),
        check(visitor.check),
        traits(visitor.traits),
        resolution(visitor.check.unit_) {
    resolution.setAccessingScope(visitor.scope());
  }

  List<ExpressionAST*>* arguments = nullptr;
  SourceLocation location;
  ScopeSymbol* lookupScope = nullptr;
  std::vector<Candidate> candidates;
  std::vector<RejectedCandidate> rejected;

  int argCount = 0;
  bool hasDependentTemplateCandidate = false;
  bool hasUndecidedCandidate = false;
  ExpressionAST* impliedObjectArgument = nullptr;
  std::optional<List<TemplateArgumentAST*>*> explicitTemplateArguments;

  void setArguments(List<ExpressionAST*>* argumentList) {
    arguments = argumentList;
    argCount = static_cast<int>(std::ranges::distance(ListView{arguments}));
  }

  void deferCandidate() {
    hasDependentTemplateCandidate = true;
    hasUndecidedCandidate = true;
  }

  void buildViableCandidates(std::span<FunctionSymbol* const> functions);
  [[nodiscard]] auto buildCandidate(FunctionSymbol* function)
      -> std::optional<Candidate>;
  [[nodiscard]] auto instantiateCandidate(
      FunctionSymbol*& function, const FunctionType*& functionType,
      List<ExpressionAST*>* arguments, int candidateArgCount,
      int objectParamCount, List<TemplateArgumentAST*>*& deduced) -> bool;
  void noteRejectedCandidates();
  void noteViableCandidates();

  void reject(FunctionSymbol* function, CandidateRejection reason) {
    rejected.emplace_back(function, std::move(reason));
  }

  void rejectArity(FunctionSymbol* function, int parameterCount) {
    reject(function, ArgumentCountMismatch{parameterCount, argCount});
  }

  void rejectSubstitutionFailure(FunctionSymbol* function,
                                 std::span<const Diagnostic> diagnostics);
  void rejectDeductionFailure(FunctionSymbol* function,
                              const DeductionFailure& failure);
};

struct TypeChecker::Visitor::ResolveCallOverload : CallCandidateSelection {
  CallExpressionAST* ast;
  const std::vector<const Type*>& argumentTypes;

  ResolveCallOverload(Visitor& visitor, CallExpressionAST* ast,
                      const std::vector<const Type*>& argumentTypes)
      : CallCandidateSelection(visitor),
        ast(ast),
        argumentTypes(argumentTypes) {}

  OverloadSetSymbol* overloadSet = nullptr;
  std::vector<FunctionSymbol*> allFunctions;

  [[nodiscard]] auto operator()() -> CallResolution;

  void bindImpliedObjectArgument();
  void collectCandidates();
  void adoptEnclosingObjectArgument();
  [[nodiscard]] auto applySelection(const Candidate& best) -> CallResolution;
  [[nodiscard]] auto reportNoMatch() -> CallResolution;
  [[nodiscard]] auto reportAmbiguous() -> CallResolution;
};

auto TypeChecker::Visitor::ResolveCallOverload::operator()() -> CallResolution {
  overloadSet = visitor.overload_set_of(ast->baseExpression);
  if (!overloadSet) return CallResolution::kNoOverloadSet;

  setArguments(ast->expressionList);
  location = ast->baseExpression->firstSourceLocation();
  lookupScope = overloadSet->parent();
  if (auto member =
          ast_cast<MemberExpressionAST>(stripParentheses(ast->baseExpression)))
    lookupScope = visitor.designatingClassOf(member);

  bindImpliedObjectArgument();

  collectCandidates();

  if (auto idExpr = ast_cast<IdExpressionAST>(ast->baseExpression);
      idExpr && !idExpr->nestedNameSpecifier && allFunctions.empty() &&
      isArgumentDependentCallee(overloadSet)) {
    visitor.report_unresolved_id(idExpr);
    return CallResolution::kFailed;
  }

  adoptEnclosingObjectArgument();

  explicitTemplateArguments =
      visitor.explicit_template_arguments(ast->baseExpression);

  const auto hasDependentArgument = std::ranges::any_of(
      ListView{ast->expressionList}, [&](ExpressionAST* argument) {
        return argument->type && isDependent(check.unit_, argument->type);
      });
  hasDependentTemplateCandidate = hasDependentArgument;

  buildViableCandidates(allFunctions);

  if (hasUndecidedCandidate && !hasDependentArgument)
    return reportNoMatch();

  auto [best, ambiguous] =
      resolution.selectBestViableFunction(candidates, true);

  if (!best) return reportNoMatch();
  if (ambiguous) return reportAmbiguous();

  return applySelection(*best);
}

void TypeChecker::Visitor::ResolveCallOverload::bindImpliedObjectArgument() {
  auto access =
      ast_cast<MemberExpressionAST>(stripParentheses(ast->baseExpression));
  if (!access) return;

  impliedObjectArgument = access->baseExpression;

  if (access->accessOp == TokenKind::T_MINUS_GREATER) {
    if (auto pointerType =
            unqualified_cast<PointerType>(impliedObjectArgument->type)) {
      impliedObjectArgument = visitor.make_dereference(
          access->baseExpression, pointerType->elementType());
    }
  }
}

void TypeChecker::Visitor::ResolveCallOverload::collectCandidates() {
  addLookupCandidates(allFunctions, overloadSet);

  auto idExpr = ast_cast<IdExpressionAST>(ast->baseExpression);
  if (!idExpr || idExpr->nestedNameSpecifier) return;

  const auto isClassMember = [](FunctionSymbol* function) {
    return !function->isFriend() && function->parent() &&
           function->parent()->isClass();
  };

  if (std::ranges::any_of(allFunctions, isClassMember)) return;

  OverloadCandidateSet candidates{std::move(allFunctions)};
  for (auto function :
       argumentDependentLookup(check.unit_, overloadSet->name(), argumentTypes))
    candidates.insert(function);
  allFunctions = std::move(candidates).take();
}

void TypeChecker::Visitor::ResolveCallOverload::adoptEnclosingObjectArgument() {
  if (impliedObjectArgument) return;
  if (!std::ranges::any_of(allFunctions,
                           &FunctionSymbol::isNonStaticMemberFunction))
    return;
  impliedObjectArgument =
      visitor.make_implied_this_object(ast->firstSourceLocation());
}

auto TypeChecker::Visitor::CallCandidateSelection::instantiateCandidate(
    FunctionSymbol*& function, const FunctionType*& functionType,
    List<ExpressionAST*>* arguments, int candidateArgCount,
    int objectParamCount, List<TemplateArgumentAST*>*& deduced) -> bool {
  if (templateCandidateArityRejects(function, candidateArgCount)) {
    rejectArity(function,
                static_cast<int>(functionType->parameterTypes().size()) -
                    objectParamCount);
    return false;
  }

  DeductionFailure failure;
  auto deducedArgs = visitor.deduceTemplateArguments(
      function, arguments, explicitTemplateArguments.value_or(nullptr),
      &failure);
  if (!deducedArgs.has_value()) {
    rejectDeductionFailure(function, failure);
    return false;
  }

  if (visitor.in_template() &&
      std::ranges::any_of(
          ListView{*deducedArgs}, [&](TemplateArgumentAST* argument) {
            return isDependentTemplateArgument(check.unit_, argument);
          })) {
    deferCandidate();
    return false;
  }

  std::vector<Diagnostic> substitutionFailure;
  auto instantiated = ASTRewriter::instantiateOverloadCandidate(
      check.unit_, *deducedArgs, function, location, /*argsComplete=*/true,
      &substitutionFailure);

  if (!instantiated) {
    rejectSubstitutionFailure(function, substitutionFailure);
    return false;
  }

  function = instantiated;
  functionType = type_cast<FunctionType>(function->type());
  if (!functionType) return false;

  deduced = *deducedArgs;
  return true;
}

void TypeChecker::Visitor::CallCandidateSelection::rejectSubstitutionFailure(
    FunctionSymbol* function, std::span<const Diagnostic> diagnostics) {
  if (visitor.in_template())
    hasDependentTemplateCandidate = true;
  else if (diagnostics.empty())
    reject(function, "substitution failure");
  else
    reject(function, std::format("substitution failure: {}",
                                 diagnostics.front().message()));
}

void TypeChecker::Visitor::CallCandidateSelection::rejectDeductionFailure(
    FunctionSymbol* function, const DeductionFailure& failure) {
  switch (failure.kind) {
    case DeductionFailureKind::kNonDependentParameter:
      reject(function,
             failedArgumentConversion(failure.argument, failure.parameterType,
                                      failure.parameterIndex));
      return;
    case DeductionFailureKind::kSubstitution:
    case DeductionFailureKind::kConstraints:
      rejectSubstitutionFailure(function, failure.diagnostics);
      return;
    case DeductionFailureKind::kDeduction:
      if (visitor.in_template())
        hasDependentTemplateCandidate = true;
      else
        reject(function, "template argument deduction failed");
      return;
  }
}

auto TypeChecker::Visitor::CallCandidateSelection::buildCandidate(
    FunctionSymbol* function) -> std::optional<Candidate> {
  auto functionType = type_cast<FunctionType>(function->type());
  if (!functionType) return std::nullopt;

  const bool takesImpliedObjectArgument =
      function->hasExplicitObjectParameter();
  if (takesImpliedObjectArgument && !impliedObjectArgument) {
    reject(function, "no object argument for the explicit object parameter");
    return std::nullopt;
  }

  auto arguments = this->arguments;
  auto candidateArgCount = argCount;
  const int objectParamCount = takesImpliedObjectArgument ? 1 : 0;
  if (takesImpliedObjectArgument) {
    arguments =
        visitor.with_implied_object_argument(impliedObjectArgument, arguments);
    ++candidateArgCount;
  }

  const bool templateCandidate = function->isTemplatePattern();

  if (explicitTemplateArguments.has_value() && !templateCandidate) {
    reject(function, "not a function template");
    return std::nullopt;
  }

  List<TemplateArgumentAST*>* deducedArgsForCandidate = nullptr;

  if (templateCandidate &&
      !instantiateCandidate(function, functionType, arguments,
                            candidateArgCount, objectParamCount,
                            deducedArgsForCandidate))
    return std::nullopt;

  const auto paramCount =
      static_cast<int>(functionType->parameterTypes().size());

  if (candidateArgCount > paramCount && !functionType->isVariadic()) {
    rejectArity(function, paramCount - objectParamCount);
    return std::nullopt;
  }

  if (candidateArgCount < paramCount &&
      candidateArgCount < required_parameter_count(function, paramCount)) {
    rejectArity(function, paramCount - objectParamCount);
    return std::nullopt;
  }

  auto constraintsSatisfied =
      ASTRewriter::evaluateAssociatedConstraints(check.unit_, function);
  if (!constraintsSatisfied.has_value()) {
    deferCandidate();
    return std::nullopt;
  }
  if (!*constraintsSatisfied) {
    reject(function, "constraints not satisfied");
    return std::nullopt;
  }

  Candidate candidate{function};
  candidate.viable = true;
  candidate.fromTemplate = templateCandidate;
  candidate.deducedTemplateArgs = deducedArgsForCandidate;

  if (impliedObjectArgument && !takesImpliedObjectArgument) {
    auto objectConversion = resolution.implicitObjectArgumentConversion(
        function, impliedObjectArgument, lookupScope);
    if (!objectConversion) {
      reject(function, objectConversion.error());
      return std::nullopt;
    }
    candidate.objectConversion = std::move(*objectConversion);
  }

  auto parameterIt = functionType->parameterTypes().begin();
  const auto parameterEnd = functionType->parameterTypes().end();

  for (auto argumentIt = arguments; argumentIt && parameterIt != parameterEnd;
       argumentIt = argumentIt->next, ++parameterIt) {
    if (visitor.in_template() && visitor.is_dependent_type(*parameterIt)) {
      deferCandidate();
      return std::nullopt;
    }

    auto conversion = resolution.computeImplicitConversionSequence(
        argumentIt->value, *parameterIt);

    if (!conversion) {
      reject(function,
             failedArgumentConversion(
                 argumentIt->value, *parameterIt,
                 static_cast<std::size_t>(std::distance(
                     functionType->parameterTypes().begin(), parameterIt))));
      return std::nullopt;
    }

    candidate.conversions.push_back(std::move(conversion));
  }

  if (functionType->isVariadic()) {
    ImplicitConversionSequence ellipsisConversion;
    ellipsisConversion.form = ConversionSequenceForm::kEllipsis;

    for (auto i = paramCount; i < candidateArgCount; ++i)
      candidate.conversions.push_back(ellipsisConversion);
  }

  std::vector<ExpressionAST*> argumentExpressions;
  for (auto argument : ListView{arguments})
    argumentExpressions.push_back(argument);
  if (!resolution.enableIfConditionsSatisfied(candidate, argumentExpressions)) {
    reject(function, "enable_if condition is not satisfied");
    return std::nullopt;
  }
  return candidate;
}

void TypeChecker::Visitor::CallCandidateSelection::buildViableCandidates(
    std::span<FunctionSymbol* const> functions) {
  for (auto function : functions) {
    if (auto candidate = buildCandidate(function))
      candidates.push_back(std::move(*candidate));
  }
}

void TypeChecker::Visitor::CallCandidateSelection::noteRejectedCandidates() {
  for (auto& [function, reason] : rejected) {
    if (!function->location()) continue;
    check.note(
        function->location(),
        std::format(
            "candidate function not viable: {}",
            to_diag_string(reason, check.diagnosticPrintOptions(), function)));
  }
}

void TypeChecker::Visitor::CallCandidateSelection::noteViableCandidates() {
  for (auto& candidate : candidates) {
    if (!candidate.symbol->location()) continue;
    check.note(candidate.symbol->location(), "candidate function");
  }
}

auto TypeChecker::Visitor::ResolveCallOverload::reportNoMatch()
    -> CallResolution {
  if (hasDependentTemplateCandidate) {
    ast->type = visitor.dependent_type();
    ast->valueCategory = ValueCategory::kPrValue;
    return CallResolution::kFailed;
  }

  visitor.error(get_name_location(ast->baseExpression),
                std::format("no matching function for call to '{}'",
                            to_diag_string(overloadSet->name())));

  noteRejectedCandidates();

  ast->type = nullptr;

  return CallResolution::kFailed;
}

auto TypeChecker::Visitor::ResolveCallOverload::reportAmbiguous()
    -> CallResolution {
  visitor.error(ast->firstSourceLocation(), "call to function is ambiguous");

  noteViableCandidates();

  ast->type = nullptr;

  return CallResolution::kFailed;
}

auto TypeChecker::Visitor::ResolveCallOverload::applySelection(
    const Candidate& best) -> CallResolution {
  auto function = best.symbol;
  ASTRewriter::instantiateSelectedSpecializationDefinition(
      check.unit_, function, best.deducedTemplateArgs);

  if (!visitor.checkExpressionAccessible(ast->baseExpression, function))
    return CallResolution::kFailed;

  if (function->hasExplicitObjectParameter()) {
    ast->expressionList = visitor.with_implied_object_argument(
        impliedObjectArgument, ast->expressionList);
  }

  if (function->isSpecialization()) {
    ASTRewriter::reportPendingInstantiationErrors(
        check.unit_, function->primaryTemplateSymbol(), function,
        ast->baseExpression->firstSourceLocation());
  }

  ast->baseExpression->type = visitor.named_symbol_type(function);
  visitor.set_base_symbol(ast->baseExpression, function);

  int argumentIndex = 0;
  for (auto it = ast->expressionList;
       it && argumentIndex < static_cast<int>(best.conversions.size());
       it = it->next, ++argumentIndex) {
    const auto& conversion = best.conversions[argumentIndex];
    if (conversion.form == ConversionSequenceForm::kEllipsis) continue;
    if (conversion.form == ConversionSequenceForm::kAmbiguous &&
        ast_cast<BracedInitListAST>(it->value))
      continue;
    visitor.diagnoseNarrowingListElement(conversion, it->value);
    check.diagnoseAmbiguousConversion(conversion, it->value);
    check.applyImplicitConversion(conversion, it->value);
  }

  return CallResolution::kResolved;
}

auto TypeChecker::Visitor::resolve_call_overload(
    CallExpressionAST* ast, const std::vector<const Type*>& argumentTypes)
    -> CallResolution {
  return ResolveCallOverload{*this, ast, argumentTypes}();
}

void TypeChecker::diagnoseAmbiguousConversion(
    const ImplicitConversionSequence& sequence, ExpressionAST* expr) {
  if (sequence.form != ConversionSequenceForm::kAmbiguous) return;
  if (!expr) return;

  error(expr->firstSourceLocation(),
        std::format("conversion from '{}' to '{}' is ambiguous",
                    to_diag_string(expr->type, "", diagnosticPrintOptions()),
                    to_diag_string(sequence.destinationType, "",
                                   diagnosticPrintOptions())));
}

void TypeChecker::Visitor::diagnoseNarrowingListElement(
    const ImplicitConversionSequence& sequence, ExpressionAST* expr) {
  if (!sequence.list.narrowsElement) return;

  auto elementType = sequence.list.initializerListElementType;
  if (!elementType && sequence.list.fromSingleElement)
    elementType = traits.remove_cvref(sequence.destinationType);
  if (!elementType) return;

  auto bracedInitList = Initializer{expr}.bracedInitList();
  if (!bracedInitList) return;

  InitContext ctx{check};

  for (auto it = bracedInitList->expressionList; it; it = it->next) {
    if (!traits.is_narrowing_list_element(it->value, elementType)) continue;
    cxx::diagnoseNarrowingListElement(ctx, it->value, elementType);
    return;
  }
}

auto TypeChecker::Visitor::resolve_function_type(CallExpressionAST* ast,
                                                 bool& diagnosed)
    -> const FunctionType* {
  auto functionType = type_cast<FunctionType>(ast->baseExpression->type);

  if (functionType) {
    auto stripped = stripParentheses(ast->baseExpression);

    bool isDirectCall = false;

    if (auto idExpr = ast_cast<IdExpressionAST>(stripped))
      isDirectCall = symbol_cast<FunctionSymbol>(idExpr->symbol) != nullptr;
    else if (auto memberExpr = ast_cast<MemberExpressionAST>(stripped))
      isDirectCall = symbol_cast<FunctionSymbol>(memberExpr->symbol) != nullptr;

    if (!isDirectCall) {
      stdconv_.decayOperand(ast->baseExpression);
    }
  }

  if (!functionType && traits.is_pointer(ast->baseExpression->type)) {
    functionType = type_cast<FunctionType>(
        traits.get_element_type(ast->baseExpression->type));
    if (functionType) stdconv_.prepareOperand(ast->baseExpression);
  }

  if (auto block =
          unqualified_cast<BlockPointerType>(ast->baseExpression->type);
      !functionType && block) {
    functionType = block->functionType();
    stdconv_.prepareOperand(ast->baseExpression);
  }

  if (!functionType) functionType = resolve_call_operator(ast, diagnosed);

  return functionType;
}

struct TypeChecker::Visitor::ResolveCallOperator {
  Visitor& visitor;
  CallExpressionAST* ast;
  bool& diagnosed;

  TypeChecker& check;
  TypeTraits traits;
  OverloadResolution resolution;

  ClassSymbol* classSymbol = nullptr;
  std::vector<FunctionSymbol*> allFunctions;
  std::vector<FunctionSymbol*> surrogateConversions;
  ScopeSymbol* lookupScope = nullptr;
  std::vector<ExpressionAST*> args;
  std::vector<RejectedCandidate> rejected;
  std::vector<Candidate> viableCandidates;

  int argCount = 0;
  bool anyDeductionSucceeded = false;

  ResolveCallOperator(Visitor& visitor, CallExpressionAST* ast, bool& diagnosed)
      : visitor(visitor),
        ast(ast),
        diagnosed(diagnosed),
        check(visitor.check),
        traits(visitor.traits),
        resolution(visitor.check.unit_) {}

  [[nodiscard]] auto operator()() -> const FunctionType*;

  [[nodiscard]] auto bindObjectOperand() -> bool;
  void collectSurrogateConversions();
  [[nodiscard]] auto surrogateCallType(FunctionSymbol* conversion) const
      -> const FunctionType*;
  [[nodiscard]] auto isSurrogate(FunctionSymbol* function) const -> bool;
  [[nodiscard]] auto buildSurrogateCandidate(FunctionSymbol* conversion)
      -> std::optional<Candidate>;
  [[nodiscard]] auto applySurrogateSelection(FunctionSymbol* conversion)
      -> const FunctionType*;
  void buildViableCandidates();
  [[nodiscard]] auto buildCandidate(FunctionSymbol* pattern)
      -> std::optional<Candidate>;
  void instantiateFailedTemplateCandidates();
  void reportNoViableCallOperator();
  [[nodiscard]] auto applySelection(FunctionSymbol* operatorFunction)
      -> const FunctionType*;

  void reject(FunctionSymbol* function, CandidateRejection reason) {
    rejected.push_back({function, std::move(reason)});
  }
};

auto TypeChecker::Visitor::resolve_call_operator(CallExpressionAST* ast,
                                                 bool& diagnosed)
    -> const FunctionType* {
  return ResolveCallOperator{*this, ast, diagnosed}();
}

auto TypeChecker::Visitor::ResolveCallOperator::operator()()
    -> const FunctionType* {
  if (!bindObjectOperand()) return nullptr;

  for (auto it = ast->expressionList; it; it = it->next) ++argCount;

  for (auto it = ast->expressionList; it; it = it->next)
    args.push_back(it->value);

  buildViableCandidates();

  if (viableCandidates.empty() && anyDeductionSucceeded) {
    instantiateFailedTemplateCandidates();
    reportNoViableCallOperator();
    return nullptr;
  }

  auto [best, ambiguous] =
      resolution.selectBestViableFunction(viableCandidates, true);

  if (!best) {
    reportNoViableCallOperator();
    return nullptr;
  }

  if (ambiguous) {
    visitor.error(ast->firstSourceLocation(),
                  "call to overloaded operator() is ambiguous");
    return nullptr;
  }

  if (isSurrogate(best->symbol)) return applySurrogateSelection(best->symbol);
  ASTRewriter::instantiateSelectedSpecializationDefinition(
      check.unit_, best->symbol, best->deducedTemplateArgs);
  return applySelection(best->symbol);
}

auto TypeChecker::Visitor::ResolveCallOperator::bindObjectOperand() -> bool {
  auto classType =
      type_cast<ClassType>(traits.remove_cvref(ast->baseExpression->type));
  if (!classType) return false;

  classSymbol = classType->symbol();
  if (!classSymbol) return false;

  traits.require_complete_class(classSymbol);
  classSymbol = classSymbol->resolvedDefinition();

  resolution.setAccessingScope(visitor.scope());

  auto found = resolution.findCandidates(
      classSymbol, visitor.control()->getOperatorId(TokenKind::T_LPAREN));
  allFunctions = std::move(found.functions);
  lookupScope = found.lookupScope;

  collectSurrogateConversions();

  if (allFunctions.empty() && surrogateConversions.empty()) return false;

  return true;
}

auto TypeChecker::Visitor::ResolveCallOperator::buildCandidate(
    FunctionSymbol* pattern) -> std::optional<Candidate> {
  auto function = pattern;
  List<TemplateArgumentAST*>* deducedArgsForCandidate = nullptr;

  const bool fromTemplate = pattern->isTemplatePattern();

  const bool takesImpliedObjectArgument = pattern->hasExplicitObjectParameter();

  auto candidateArguments = ast->expressionList;
  std::vector<ExpressionAST*> candidateArgs;
  if (takesImpliedObjectArgument) {
    candidateArguments = visitor.with_implied_object_argument(
        ast->baseExpression, candidateArguments);
    candidateArgs.push_back(ast->baseExpression);
  }
  candidateArgs.insert(candidateArgs.end(), args.begin(), args.end());

  if (fromTemplate) {
    DeductionFailure failure;
    auto deducedArgs = visitor.deduceTemplateArguments(
        pattern, candidateArguments, nullptr, &failure);
    if (!deducedArgs.has_value()) {
      reject(pattern,
             deductionFailureRejection(failure, "substitution failure"));
      return std::nullopt;
    }

    anyDeductionSucceeded = true;

    function = ASTRewriter::instantiateOverloadCandidate(
        check.unit_, *deducedArgs, pattern,
        ast->baseExpression->firstSourceLocation(), /*argsComplete=*/false);

    if (!function) {
      reject(pattern, "substitution failure");
      return std::nullopt;
    }

    deducedArgsForCandidate = *deducedArgs;
  }

  auto functionType = type_cast<FunctionType>(function->type());
  if (!functionType) return std::nullopt;

  std::optional<ImplicitConversionSequence> objectConversion;
  if (!takesImpliedObjectArgument) {
    auto conversion = resolution.implicitObjectArgumentConversion(
        function, ast->baseExpression, lookupScope);
    if (!conversion) {
      reject(pattern, conversion.error());
      return std::nullopt;
    }
    objectConversion = std::move(*conversion);
  }

  auto candidate = resolution.buildCallCandidate(function, functionType,
                                                 candidateArgs, &rejected);
  if (!candidate) return std::nullopt;

  candidate->fromTemplate = fromTemplate;
  candidate->objectConversion = objectConversion;
  candidate->deducedTemplateArgs = deducedArgsForCandidate;

  return candidate;
}

void TypeChecker::Visitor::ResolveCallOperator::buildViableCandidates() {
  for (auto pattern : allFunctions) {
    if (auto candidate = buildCandidate(pattern))
      viableCandidates.push_back(std::move(*candidate));
  }
  for (auto conversion : surrogateConversions) {
    if (auto candidate = buildSurrogateCandidate(conversion))
      viableCandidates.push_back(std::move(*candidate));
  }
}

void TypeChecker::Visitor::ResolveCallOperator::collectSurrogateConversions() {
  for (auto conversion : classSymbol->visibleConversionFunctions()) {
    if (conversion->isExplicit()) continue;
    if (conversion->isTemplatePattern()) continue;
    if (surrogateCallType(conversion))
      surrogateConversions.push_back(conversion);
  }
}

auto TypeChecker::Visitor::ResolveCallOperator::surrogateCallType(
    FunctionSymbol* conversion) const -> const FunctionType* {
  auto conversionType = type_cast<FunctionType>(conversion->type());
  if (!conversionType) return nullptr;
  auto target = traits.remove_reference(conversionType->returnType());
  if (auto function = type_cast<FunctionType>(target)) return function;
  auto pointer = unqualified_cast<PointerType>(target);
  if (!pointer) return nullptr;
  return type_cast<FunctionType>(traits.remove_cv(pointer->elementType()));
}

auto TypeChecker::Visitor::ResolveCallOperator::isSurrogate(
    FunctionSymbol* function) const -> bool {
  return std::ranges::contains(surrogateConversions, function);
}

auto TypeChecker::Visitor::ResolveCallOperator::buildSurrogateCandidate(
    FunctionSymbol* conversion) -> std::optional<Candidate> {
  auto objectConversion = visitor.stdconv_.conversionFunctionSequence(
      ast->baseExpression, conversion);
  if (!objectConversion) {
    reject(conversion, "no conversion of the object to the surrogate");
    return std::nullopt;
  }

  auto candidate = resolution.buildCallCandidate(
      conversion, surrogateCallType(conversion), args, &rejected);
  if (!candidate) return std::nullopt;

  candidate->objectConversion = std::move(objectConversion);
  return candidate;
}

auto TypeChecker::Visitor::ResolveCallOperator::applySurrogateSelection(
    FunctionSymbol* conversion) -> const FunctionType* {
  visitor.stdconv_.setAccessingScope(visitor.scope());
  visitor.stdconv_.applyConversionSequence(
      visitor.stdconv_.conversionFunctionSequence(ast->baseExpression,
                                                  conversion),
      ast->baseExpression);

  auto calledType = surrogateCallType(conversion);
  if (type_cast<FunctionType>(ast->baseExpression->type)) {
    visitor.stdconv_.decayOperand(ast->baseExpression);
  } else {
    visitor.stdconv_.prepareOperand(ast->baseExpression);
  }
  return calledType;
}

void TypeChecker::Visitor::ResolveCallOperator::
    instantiateFailedTemplateCandidates() {
  for (auto function : allFunctions) {
    if (!function->templateDeclaration() || function->isSpecialization())
      continue;

    auto arguments = ast->expressionList;
    if (function->hasExplicitObjectParameter())
      arguments =
          visitor.with_implied_object_argument(ast->baseExpression, arguments);

    auto deducedArgs =
        visitor.deduceTemplateArguments(function, arguments, nullptr);
    if (!deducedArgs.has_value()) continue;

    (void)ASTRewriter::instantiate(check.unit_, *deducedArgs, function,
                                   ast->baseExpression->firstSourceLocation(),
                                   false);
  }
}

void TypeChecker::Visitor::ResolveCallOperator::reportNoViableCallOperator() {
  visitor.error(
      ast->baseExpression->firstSourceLocation(),
      std::format("no matching function for call to object of type '{}'",
                  to_diag_string(ast->baseExpression->type, "",
                                 check.diagnosticPrintOptions())));

  for (auto& [function, reason] : rejected) {
    check.note(
        function->location(),
        std::format(
            "candidate function not viable: {}",
            to_diag_string(reason, check.diagnosticPrintOptions(), function)));
  }

  diagnosed = true;
}

auto TypeChecker::Visitor::ResolveCallOperator::applySelection(
    FunctionSymbol* operatorFunction) -> const FunctionType* {
  (void)visitor.checkOperatorAccessible(
      operatorFunction, ast->baseExpression->type, ast->lparenLoc);
  if (operatorFunction->isSpecialization()) {
    ASTRewriter::reportPendingInstantiationErrors(
        check.unit_, operatorFunction->primaryTemplateSymbol(),
        operatorFunction, ast->baseExpression->firstSourceLocation());
  }

  auto functionType =
      type_cast<FunctionType>(visitor.named_symbol_type(operatorFunction));
  if (!functionType) return nullptr;

  if (operatorFunction->hasExplicitObjectParameter()) {
    ast->expressionList = visitor.with_implied_object_argument(
        ast->baseExpression, ast->expressionList);
    ++argCount;
  }

  const auto totalParams =
      static_cast<int>(functionType->parameterTypes().size());
  if (!visitor.appendDefaultArguments(ast, operatorFunction, argCount,
                                      totalParams)) {
    diagnosed = true;
    return nullptr;
  }

  visitor.adjust_member_operator_object_argument(operatorFunction,
                                                 ast->baseExpression);

  auto arena = visitor.arena();
  auto operatorId = OperatorFunctionIdAST::create(arena, TokenKind::T_LPAREN);

  ast->baseExpression = MemberExpressionAST::create(
      arena, ast->baseExpression, nullptr, operatorId, operatorFunction,
      TokenKind::T_DOT, false, ValueCategory::kLValue, functionType);

  return functionType;
}

auto TypeChecker::Visitor::resolve_arrow_operator(MemberExpressionAST* ast)
    -> ArrowResolution {
  FunctionSymbol* operatorFunc = nullptr;
  if (!resolve_operator_overload(
          ast->baseExpression->type, TokenKind::T_MINUS_GREATER, ast->accessLoc,
          nullptr, operatorFunc, ast->baseExpression, nullptr))
    return ArrowResolution::kNotFound;
  if (!operatorFunc) return ArrowResolution::kFailed;

  auto functionType = type_cast<FunctionType>(named_symbol_type(operatorFunc));
  if (!functionType) return ArrowResolution::kNotFound;

  apply_unary_operator_argument_conversion(operatorFunc, ast->baseExpression);

  auto ar = arena();
  auto opId = OperatorFunctionIdAST::create(ar, TokenKind::T_MINUS_GREATER);

  auto memberAccess = MemberExpressionAST::create(
      ar, ast->baseExpression, nullptr, opId, operatorFunc, TokenKind::T_DOT,
      false, ValueCategory::kLValue, functionType);

  List<ExpressionAST*>* arguments = nullptr;
  if (operatorFunc->hasExplicitObjectParameter())
    arguments = with_implied_object_argument(ast->baseExpression, nullptr);

  auto callExpr = CallExpressionAST::create(
      ar, memberAccess, arguments,
      traits.is_virtual_member_dispatch(operatorFunc, ast->baseExpression),
      /*constructorSymbol=*/nullptr, nullptr, ValueCategory::kPrValue,
      functionType->returnType());
  classify_reference_type(callExpr, functionType->returnType());

  ast->baseExpression = callExpr;
  return ArrowResolution::kResolved;
}

void TypeChecker::Visitor::check_function_arguments(
    List<ExpressionAST*>* arguments, SourceLocation callLoc,
    const FunctionType* functionType, FunctionSymbol* function) {
  const auto& parameterTypes = functionType->parameterTypes();

  OverloadResolution resolution(check.unit_);
  resolution.setAccessingScope(scope());

  int argc = 0;
  for (auto it = arguments; it; it = it->next) {
    if (!it->value) {
      error(callLoc, "invalid call with null argument expression");
      continue;
    }

    if (argc >= static_cast<int>(parameterTypes.size())) {
      if (functionType->isVariadic()) {
        stdconv_.passThroughEllipsis(it->value);
        continue;
      }
      error(it->value->firstSourceLocation(),
            std::format("too many arguments for function of type '{}'",
                        to_diag_string(functionType, "",
                                       check.diagnosticPrintOptions())));
      break;
    }

    auto targetType = parameterTypes[argc];
    ++argc;

    if (in_template() && !targetType) continue;
    if (isUntypedAfterError(it->value)) continue;

    if (!traits.is_reference(targetType) && !is_dependent_type(targetType))
      check.checkPotentiallyInvokedDestructor(targetType,
                                              it->value->firstSourceLocation());

    if (auto bracedInitList = ast_cast<BracedInitListAST>(it->value)) {
      auto seq =
          resolution.computeImplicitConversionSequence(it->value, targetType);
      if (!seq) {
        error(it->value->firstSourceLocation(),
              std::format("invalid initializer list for parameter of type '{}'",
                          to_diag_string(targetType, "",
                                         check.diagnosticPrintOptions())));
        continue;
      }

      if (seq.form == ConversionSequenceForm::kAmbiguous &&
          seq.list.fromSingleElement) {
        check.diagnoseAmbiguousConversion(
            seq, singleInitializerClause(bracedInitList));
        continue;
      }

      check.initializeBracedArgument(it->value, targetType);
      check.applyImplicitConversion(seq, it->value);
      continue;
    }

    if (isCxx() && traits.is_reference(targetType)) {
      auto seq = resolution.computeImplicitConversionSequence(
          it->value, targetType, function);
      if (!seq) {
        error(it->value->firstSourceLocation(),
              std::format("invalid argument of type '{}' for parameter of "
                          "type '{}'",
                          to_diag_string(it->value->type, "",
                                         check.diagnosticPrintOptions()),
                          to_diag_string(targetType, "",
                                         check.diagnosticPrintOptions())));
      } else {
        check.convertInitializer(seq, it->value);
      }
      continue;
    }

    if (!implicit_conversion(it->value, targetType)) {
      error(it->value->firstSourceLocation(),
            std::format("invalid argument of type '{}' for parameter of type "
                        "'{}'",
                        to_diag_string(it->value->type, "",
                                       check.diagnosticPrintOptions()),
                        to_diag_string(targetType, "",
                                       check.diagnosticPrintOptions())));
      continue;
    }

    check.useConversionFunction(it->value);
  }
}

auto TypeChecker::Visitor::checkBuiltinInvoke(CallExpressionAST* ast) -> bool {
  std::vector<ExpressionAST*> args;
  for (auto it = ast->expressionList; it; it = it->next) {
    if (!it->value || !it->value->type) return true;
    args.push_back(it->value);
  }

  if (args.empty()) {
    error(ast->firstSourceLocation(),
          "too few arguments to '__builtin_invoke'");
    return true;
  }

  auto restArgs = [&](std::size_t from) -> List<ExpressionAST*>* {
    List<ExpressionAST*>* result = nullptr;
    auto tail = &result;
    for (auto i = from; i < args.size(); ++i) {
      *tail = make_list_node<ExpressionAST>(arena(), args[i]);
      tail = &(*tail)->next;
    }
    return result;
  };

  auto fExpr = args[0];
  auto decayedF = traits.decay(fExpr->type);

  auto memberPointerAccess = [&](const Type* classType,
                                 ExpressionAST* object) -> ExpressionAST* {
    auto invokedObject =
        invokeObjectExpression(classType, object, ast->firstSourceLocation());
    if (!invokedObject) return nullptr;

    auto access = BinaryExpressionAST::create(arena());
    access->leftExpression = invokedObject;
    access->opLoc = ast->firstSourceLocation();
    access->op = TokenKind::T_DOT_STAR;
    access->rightExpression = fExpr;
    check_member_pointer_access(access);
    return access;
  };

  if (auto mfp = type_cast<MemberFunctionPointerType>(decayedF)) {
    if (args.size() < 2) {
      error(ast->firstSourceLocation(),
            "too few arguments to '__builtin_invoke'");
      return true;
    }

    auto access = memberPointerAccess(mfp->classType(), args[1]);
    if (!access) {
      error(ast->firstSourceLocation(),
            "no matching function for call to '__builtin_invoke'");
      return true;
    }

    ast->baseExpression = access;
    ast->expressionList = restArgs(2);
    ast->type = nullptr;
    ast->valueCategory = ValueCategory::kNone;
    (*this)(ast);
    return true;
  }

  if (auto mop = type_cast<MemberObjectPointerType>(decayedF)) {
    if (args.size() != 2) {
      error(ast->firstSourceLocation(),
            "'__builtin_invoke' on a pointer to member object takes exactly "
            "one object argument");
      return true;
    }

    auto access = memberPointerAccess(mop->classType(), args[1]);
    if (!access) {
      error(ast->firstSourceLocation(),
            "no matching function for call to '__builtin_invoke'");
      return true;
    }

    ast->baseExpression = access;
    ast->expressionList = nullptr;
    ast->type = access->type;
    ast->valueCategory = access->valueCategory;
    return true;
  }

  ast->baseExpression = fExpr;
  ast->expressionList = restArgs(1);
  ast->type = nullptr;
  ast->valueCategory = ValueCategory::kNone;
  (*this)(ast);
  return true;
}

auto TypeChecker::Visitor::invokeObjectExpression(const Type* classType,
                                                  ExpressionAST* object,
                                                  SourceLocation loc)
    -> ExpressionAST* {
  auto objectType = traits.decay(object->type);
  if (traits.is_base_of(classType, objectType)) return object;

  ExpressionAST* result = nullptr;

  if (traits.is_std_type(objectType, WellKnownName::T_REFERENCE_WRAPPER)) {
    auto get = MemberExpressionAST::create(arena());
    get->baseExpression = object;
    get->accessOp = TokenKind::T_DOT;
    get->accessLoc = loc;
    auto name = NameIdAST::create(arena(), control()->getIdentifier("get"));
    name->identifierLoc = loc;
    get->unqualifiedId = name;

    auto call = CallExpressionAST::create(arena());
    call->baseExpression = get;
    call->lparenLoc = loc;
    call->rparenLoc = loc;
    check.check(&call->baseExpression);
    result = call;
  } else {
    auto dereference = UnaryExpressionAST::create(arena());
    dereference->opLoc = loc;
    dereference->op = TokenKind::T_STAR;
    dereference->expression = object;
    result = dereference;
  }

  check.check(&result);
  if (!result || !result->type) return nullptr;
  return result;
}

auto TypeChecker::Visitor::checkBuiltinFloatComparison(CallExpressionAST* ast)
    -> bool {
  std::vector<ExpressionAST*> arguments;
  for (auto node : ListView{ast->expressionList}) arguments.push_back(node);

  ast->type = control()->getIntType();
  ast->valueCategory = ValueCategory::kPrValue;

  if (arguments.size() != 2) {
    error(ast->firstSourceLocation(),
          std::format("'{}' requires two arguments",
                      check.unit_->tokenText(ast->firstSourceLocation())));
    return true;
  }

  for (auto argument : arguments) {
    if (isDependent(check.unit_, argument)) return true;
  }

  auto node = ast->expressionList;
  auto commonType =
      stdconv_.usualArithmeticConversion(node->value, node->next->value);

  if (!commonType || !traits.is_floating_point(commonType)) {
    error(ast->firstSourceLocation(),
          std::format("'{}' requires real floating-point arguments",
                      check.unit_->tokenText(ast->firstSourceLocation())));
  }

  return true;
}

auto TypeChecker::Visitor::checkBuiltinSaturatingArithmetic(
    CallExpressionAST* ast) -> bool {
  std::vector<ExpressionAST*> arguments;
  for (auto node : ListView{ast->expressionList}) arguments.push_back(node);
  ast->valueCategory = ValueCategory::kPrValue;
  if (arguments.size() != 2) {
    error(ast->firstSourceLocation(),
          std::format("'{}' requires two arguments",
                      check.unit_->tokenText(ast->firstSourceLocation())));
    return true;
  }
  for (auto argument : arguments) {
    if (isDependent(check.unit_, argument)) {
      ast->type = dependent_type();
      return true;
    }
  }
  for (auto node = ast->expressionList; node; node = node->next)
    stdconv_.prepareOperand(node->value);
  auto type = traits.remove_cv(ast->expressionList->value->type);
  auto second = traits.remove_cv(ast->expressionList->next->value->type);
  if (!traits.is_integral(type) ||
      traits.is_same(type, control()->getBoolType()) ||
      !traits.is_same(type, second)) {
    error(ast->firstSourceLocation(),
          "saturating arithmetic requires two operands of the same integer "
          "type");
    return true;
  }
  ast->type = type;
  return true;
}

auto TypeChecker::Visitor::checkBuiltinArithmeticOverflow(
    CallExpressionAST* ast) -> bool {
  std::vector<ExpressionAST*> arguments;
  for (auto node : ListView{ast->expressionList}) arguments.push_back(node);
  ast->type = control()->getBoolType();
  ast->valueCategory = ValueCategory::kPrValue;
  if (arguments.size() != 3) {
    error(ast->firstSourceLocation(),
          std::format("'{}' requires three arguments",
                      check.unit_->tokenText(ast->firstSourceLocation())));
    return true;
  }
  for (auto argument : arguments) {
    if (isDependent(check.unit_, argument)) return true;
  }
  for (int index = 0; index < 2; ++index) {
    if (!traits.is_integral(traits.remove_cvref(arguments[index]->type))) {
      error(arguments[index]->firstSourceLocation(),
            "overflow arithmetic requires integer operands");
      return true;
    }
  }
  auto pointer = type_cast<PointerType>(traits.decay(arguments[2]->type));
  auto validResult = false;
  if (pointer) {
    auto element = pointer->elementType();
    validResult = traits.is_integral(element) && !traits.is_const(element);
  }
  if (!validResult) {
    error(arguments[2]->firstSourceLocation(),
          "overflow result must point to a non-const integer");
    return true;
  }
  for (auto node = ast->expressionList; node; node = node->next)
    stdconv_.prepareOperand(node->value);
  return true;
}

auto TypeChecker::Visitor::checkBuiltinAddressof(CallExpressionAST* ast)
    -> bool {
  auto args = ListView{ast->expressionList};
  auto it = args.begin();

  if (it == args.end() || !(*it)->type) {
    error(ast->firstSourceLocation(),
          "too few arguments to '__builtin_addressof'");
    return true;
  }

  auto arg = *it;
  if (!check_function_address(arg, arg->firstSourceLocation())) return true;

  if (arg->valueCategory == ValueCategory::kPrValue) {
    error(arg->firstSourceLocation(),
          std::format(
              "cannot take the address of an rvalue of type '{}'",
              to_diag_string(arg->type, "", check.diagnosticPrintOptions())));
  } else {
    (void)check_addressable_storage(arg, arg->firstSourceLocation());
  }

  ast->type = control()->getPointerType(arg->type);
  ast->valueCategory = ValueCategory::kPrValue;
  return true;
}

void TypeChecker::Visitor::check_member_pointer_access(
    BinaryExpressionAST* ast) {
  auto& object = ast->leftExpression;
  auto& memberPointer = ast->rightExpression;

  stdconv_.prepareOperand(memberPointer);

  const auto throughPointer = ast->op == TokenKind::T_MINUS_GREATER_STAR;
  if (throughPointer) stdconv_.prepareOperand(object);

  auto objectType = traits.remove_reference(object->type);
  if (throughPointer) {
    auto pointerType = type_cast<PointerType>(objectType);
    if (!pointerType) {
      error(ast->firstSourceLocation(),
            std::format("left operand of '->*' must be a pointer to class "
                        "(was '{}')",
                        to_diag_string(object->type, "",
                                       check.diagnosticPrintOptions())));
      return;
    }
    objectType = pointerType->elementType();
  }

  const auto objectQualifiers = cv_qualifiers(objectType);

  auto pointer = decomposeMemberPointer(memberPointer->type);
  if (pointer) {
    auto objectClass = unqualified_cast<ClassType>(objectType);
    auto memberClass = unqualified_cast<ClassType>(pointer.classType);
    if (!objectClass || !traits.is_base_of(pointer.classType, objectType)) {
      error(ast->opLoc,
            "left operand does not designate an object of the member's class "
            "or a derived class");
      return;
    }
    if (!requireValidBaseConversion(
            objectClass->symbol(), memberClass->symbol(),
            BaseConversionKind::kDerivedToBase, ast->opLoc))
      return;
    auto baseType = traits.add_qualifiers(pointer.classType, objectQualifiers,
                                          address_space(objectType));
    if (throughPointer) {
      stdconv_.convertPointer(object, control()->getPointerType(baseType));
    } else {
      (void)stdconv_.temporaryMaterialization(object);
      (void)stdconv_.convertToBaseClass(object, baseType);
    }
  }

  const auto qualified = [&](const Type* memberType) {
    const auto memberQualifiers = cv_qualifiers(memberType);
    const auto combined = objectQualifiers | memberQualifiers;
    return traits.add_cv(memberType, combined);
  };

  if (auto dataPointer =
          type_cast<MemberObjectPointerType>(memberPointer->type)) {
    ast->type = qualified(dataPointer->elementType());
    ast->valueCategory = throughPointer || is_lvalue(object)
                             ? ValueCategory::kLValue
                             : ValueCategory::kXValue;
    return;
  }

  if (auto functionPointer =
          type_cast<MemberFunctionPointerType>(memberPointer->type)) {
    auto functionType =
        type_cast<FunctionType>(functionPointer->functionType());
    OverloadResolution resolution{check.unit_};
    if (auto mismatch = resolution.objectArgumentMismatch(
            functionType, objectType, throughPointer || is_lvalue(object))) {
      error(ast->opLoc, std::move(*mismatch));
      return;
    }
    ast->type = functionType;
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  error(ast->firstSourceLocation(),
        std::format("right operand of '{}' must be a pointer to member "
                    "(was '{}')",
                    Token::spell(ast->op),
                    to_diag_string(memberPointer->type, "",
                                   check.diagnosticPrintOptions())));
}

void TypeChecker::Visitor::validateBuiltinAllocaWithAlign(
    CallExpressionAST* ast) {
  auto sizeArg = ast->expressionList;
  auto alignmentArg = sizeArg ? sizeArg->next : nullptr;
  if (!alignmentArg || alignmentArg->next) return;
  if (!alignmentArg->value) return;
  if (isDependent(check.unit_, alignmentArg->value)) return;

  auto sizeType = control()->getSizeType();
  if (alignmentArg->value->type != sizeType) return;

  auto interp = ASTInterpreter{check.unit_, check.scope_};
  auto loc = alignmentArg->value->firstSourceLocation();
  auto value = interp.evaluate(alignmentArg->value);
  auto alignment = value ? interp.toUInt(*value) : std::nullopt;
  if (!alignment) {
    error(
        loc,
        "argument to '__builtin_alloca_with_align' must be a constant integer");
    return;
  }
  if (!std::has_single_bit(*alignment)) {
    error(loc, "requested alignment is not a power of 2");
    return;
  }
  if (*alignment < 8) {
    error(loc, "requested alignment must be 8 bits or greater");
    return;
  }
  if (*alignment > 2147483647) {
    error(loc, "requested alignment must be 2147483647 bits or smaller");
    return;
  }

  alignmentArg->value = ConstExpressionAST::create(
      check.unit_->arena(), alignmentArg->value,
      check.unit_->arena()->make<ConstValue>(std::move(*value)), false,
      ConstantEvaluationKind::kNone, nullptr, ValueCategory::kPrValue,
      sizeType);
}

void TypeChecker::Visitor::validateBuiltinCFStringMakeConstantString(
    CallExpressionAST* ast) {
  if (!ast->expressionList || !ast->expressionList->value) return;
  auto argument = ast->expressionList->value;
  auto literal = ast_cast<StringLiteralExpressionAST>(
      stripParentheses(stripImplicitCasts(argument)));
  if (literal) return;
  if (isDependent(check.unit_, argument)) return;
  error(argument->firstSourceLocation(),
        "CFString literal is not a string constant");
}

void TypeChecker::Visitor::validateBuiltinAssumeAligned(
    CallExpressionAST* ast) {
  auto pointerArg = ast->expressionList;
  auto alignmentArg = pointerArg ? pointerArg->next : nullptr;
  if (!alignmentArg || !alignmentArg->value) return;
  if (alignmentArg->value->type != control()->getSizeType()) return;

  auto interp = ASTInterpreter{check.unit_, check.scope_};
  auto alignmentLoc = alignmentArg->value->firstSourceLocation();
  auto value = interp.evaluate(stripImplicitCasts(alignmentArg->value));
  auto alignment = value.has_value() ? interp.toUInt(*value) : std::nullopt;

  if (!alignment.has_value()) {
    if (isDependent(check.unit_, alignmentArg->value)) return;
    error(alignmentLoc,
          "argument to '__builtin_assume_aligned' must be a constant integer");
    return;
  }

  if (!std::has_single_bit(*alignment)) {
    error(alignmentLoc, "requested alignment is not a power of 2");
    return;
  }

  if (*alignment > kMaximumAlignment) {
    warning(alignmentLoc,
            std::format("requested alignment must be {} bytes or smaller; "
                        "maximum alignment assumed",
                        kMaximumAlignment));
    alignment = kMaximumAlignment;
  }

  alignmentArg->value = ConstExpressionAST::create(
      check.unit_->arena(), alignmentArg->value,
      check.unit_->arena()->make<ConstValue>(
          static_cast<std::intmax_t>(*alignment)),
      false, ConstantEvaluationKind::kNone, nullptr, ValueCategory::kPrValue,
      alignmentArg->value->type);
}

auto TypeChecker::Visitor::foldIntegerConstant(ExpressionAST*& expression)
    -> std::optional<std::intmax_t> {
  ASTInterpreter interpreter{check.unit_, check.scope_};
  auto value = interpreter.evaluate(expression);
  auto integer = value ? interpreter.toInt(*value) : std::nullopt;
  if (!integer) return std::nullopt;
  expression = ConstExpressionAST::create(
      check.unit_->arena(), expression,
      check.unit_->arena()->make<ConstValue>(*integer), false,
      ConstantEvaluationKind::kNone, nullptr, ValueCategory::kPrValue,
      expression->type);
  return integer;
}

void TypeChecker::Visitor::foldAtomicOrderOperands(CallExpressionAST* ast,
                                                   BuiltinFunctionKind kind) {
  std::vector<unsigned> orders;
  switch (kind) {
    case BuiltinFunctionKind::T___ATOMIC_THREAD_FENCE:
    case BuiltinFunctionKind::T___ATOMIC_SIGNAL_FENCE:
    case BuiltinFunctionKind::T___C11_ATOMIC_THREAD_FENCE:
    case BuiltinFunctionKind::T___C11_ATOMIC_SIGNAL_FENCE:
      orders = {0};
      break;
    case BuiltinFunctionKind::T___ATOMIC_LOAD_N:
    case BuiltinFunctionKind::T___C11_ATOMIC_LOAD:
    case BuiltinFunctionKind::T___ATOMIC_TEST_AND_SET:
    case BuiltinFunctionKind::T___ATOMIC_CLEAR:
      orders = {1};
      break;
    case BuiltinFunctionKind::T___ATOMIC_LOAD:
    case BuiltinFunctionKind::T___ATOMIC_STORE_N:
    case BuiltinFunctionKind::T___ATOMIC_STORE:
    case BuiltinFunctionKind::T___C11_ATOMIC_STORE:
    case BuiltinFunctionKind::T___ATOMIC_EXCHANGE_N:
    case BuiltinFunctionKind::T___C11_ATOMIC_EXCHANGE:
    case BuiltinFunctionKind::T___ATOMIC_ADD_FETCH:
    case BuiltinFunctionKind::T___ATOMIC_SUB_FETCH:
    case BuiltinFunctionKind::T___ATOMIC_AND_FETCH:
    case BuiltinFunctionKind::T___ATOMIC_OR_FETCH:
    case BuiltinFunctionKind::T___ATOMIC_XOR_FETCH:
    case BuiltinFunctionKind::T___ATOMIC_NAND_FETCH:
    case BuiltinFunctionKind::T___ATOMIC_FETCH_ADD:
    case BuiltinFunctionKind::T___ATOMIC_FETCH_SUB:
    case BuiltinFunctionKind::T___ATOMIC_FETCH_AND:
    case BuiltinFunctionKind::T___ATOMIC_FETCH_OR:
    case BuiltinFunctionKind::T___ATOMIC_FETCH_XOR:
    case BuiltinFunctionKind::T___ATOMIC_FETCH_NAND:
    case BuiltinFunctionKind::T___C11_ATOMIC_FETCH_ADD:
    case BuiltinFunctionKind::T___C11_ATOMIC_FETCH_SUB:
    case BuiltinFunctionKind::T___C11_ATOMIC_FETCH_AND:
    case BuiltinFunctionKind::T___C11_ATOMIC_FETCH_OR:
    case BuiltinFunctionKind::T___C11_ATOMIC_FETCH_XOR:
    case BuiltinFunctionKind::T___C11_ATOMIC_FETCH_NAND:
      orders = {2};
      break;
    case BuiltinFunctionKind::T___ATOMIC_EXCHANGE:
    case BuiltinFunctionKind::T___C11_ATOMIC_COMPARE_EXCHANGE_STRONG:
    case BuiltinFunctionKind::T___C11_ATOMIC_COMPARE_EXCHANGE_WEAK:
      orders = {3, 4};
      break;
    case BuiltinFunctionKind::T___ATOMIC_COMPARE_EXCHANGE_N:
    case BuiltinFunctionKind::T___ATOMIC_COMPARE_EXCHANGE:
      orders = {4, 5};
      break;
    default:
      break;
  }
  unsigned index = 0;
  for (auto argument = ast->expressionList; argument;
       argument = argument->next, ++index) {
    auto& expression = argument->value;
    if (!expression || isDependent(check.unit_, expression)) continue;
    if (index == 3 &&
        (kind == BuiltinFunctionKind::T___ATOMIC_COMPARE_EXCHANGE_N ||
         kind == BuiltinFunctionKind::T___ATOMIC_COMPARE_EXCHANGE)) {
      (void)foldIntegerConstant(expression);
      continue;
    }
    if (!std::ranges::contains(orders, index)) continue;
    if (foldIntegerConstant(expression)) continue;
    if (control()->memoryLayout()->deviceProfile() !=
        DeviceProfile::kVulkan11F32)
      continue;
    error(expression->firstSourceLocation(),
          "device atomic memory order must be a constant expression");
  }
}

void TypeChecker::Visitor::validateBuiltinAtomicOrders(CallExpressionAST* ast) {
  foldAtomicOrderOperands(ast,
                          resolveBuiltinFunctionKind(
                              ast_cast<IdExpressionAST>(ast->baseExpression)));
}

void TypeChecker::Visitor::validateBuiltinDeviceBarrier(
    CallExpressionAST* ast) {
  if (control()->memoryLayout()->deviceProfile() !=
      DeviceProfile::kVulkan11F32) {
    error(ast->firstSourceLocation(), "device barrier requires a GPU target");
    return;
  }
  auto kind = resolveBuiltinFunctionKind(
      ast_cast<IdExpressionAST>(ast->baseExpression));
  auto isControlBarrier =
      kind == BuiltinFunctionKind::T___BUILTIN_CXX_CONTROL_BARRIER;
  std::vector<std::intmax_t> operands;
  for (auto argument = ast->expressionList; argument;
       argument = argument->next) {
    if (!argument->value || isDependent(check.unit_, argument->value)) return;
    auto value = foldIntegerConstant(argument->value);
    if (!value) {
      error(argument->value->firstSourceLocation(),
            "device barrier operands must be constant expressions");
      return;
    }
    operands.push_back(*value);
  }
  auto scopes = isControlBarrier ? 2u : 1u;
  if (operands.size() != scopes + 2) return;
  for (unsigned index = 0; index < scopes; ++index) {
    if (memoryScopeOf(operands[index])) continue;
    error(ast->firstSourceLocation(),
          "device barrier scope must be a __MEMORY_SCOPE_ value");
    return;
  }
  auto order = memoryOrderOf(operands[scopes]);
  if (!order) {
    error(ast->firstSourceLocation(),
          "device barrier memory order must be an __ATOMIC_ value");
    return;
  }
  auto spaces = operands[scopes + 1];
  constexpr std::intmax_t supportedSpaces =
      (std::intmax_t{1} << kDeviceAddressSpace) |
      (std::intmax_t{1} << kThreadgroupAddressSpace);
  if ((spaces & ~supportedSpaces) != 0) {
    error(ast->firstSourceLocation(),
          "device barrier address spaces must name device (1) and/or "
          "threadgroup (3) storage");
    return;
  }
  auto relaxed = *order == MemoryOrder::kRelaxed;
  if (relaxed != (spaces == 0)) {
    error(ast->firstSourceLocation(),
          "an ordered device barrier requires address spaces and a relaxed "
          "one requires none");
    return;
  }
  if (!isControlBarrier && relaxed)
    error(ast->firstSourceLocation(),
          "a relaxed memory barrier has no effects");
}

void TypeChecker::Visitor::validateBuiltinStackFrameLevel(
    CallExpressionAST* ast) {
  auto levelArg = ast->expressionList;
  if (!levelArg || levelArg->next || !levelArg->value) return;
  if (isDependent(check.unit_, levelArg->value)) return;

  auto operand = stripImplicitCasts(levelArg->value);

  auto interp = ASTInterpreter{check.unit_, check.scope_};
  auto value = interp.evaluate(operand);
  auto level = value ? interp.toUInt(*value) : std::nullopt;
  if (!level) {
    auto idExpr = ast_cast<IdExpressionAST>(ast->baseExpression);
    error(levelArg->value->firstSourceLocation(),
          std::format("argument to '{}' must be a constant integer",
                      to_diag_string(idExpr->symbol->name())));
    return;
  }

  levelArg->value = ConstExpressionAST::create(
      check.unit_->arena(), levelArg->value,
      check.unit_->arena()->make<ConstValue>(
          static_cast<std::intmax_t>(*level)),
      false, ConstantEvaluationKind::kNone, nullptr, ValueCategory::kPrValue,
      levelArg->value->type);
}

struct TypeChecker::Visitor::CheckBuiltinAtomic {
  Visitor& visitor;
  CallExpressionAST* ast;

  TypeChecker& check;
  TypeTraits traits;

  BuiltinFunctionKind kind;
  ExpressionAST* pointerArg = nullptr;
  const PointerType* pointerType = nullptr;
  const Type* elementType = nullptr;

  CheckBuiltinAtomic(Visitor& visitor, CallExpressionAST* ast)
      : visitor(visitor),
        ast(ast),
        check(visitor.check),
        traits(visitor.traits),
        kind(resolveBuiltinFunctionKind(
            ast_cast<IdExpressionAST>(ast->baseExpression))) {}

  [[nodiscard]] auto operator()() -> bool;

  [[nodiscard]] auto bindPointerOperand() -> bool;

  [[nodiscard]] auto requireSyncPointee() -> bool;
  [[nodiscard]] auto requireAtomicPointee() -> bool;
  [[nodiscard]] auto requireSupportedAtomicSize() -> bool;
  [[nodiscard]] auto requireIntegralOrEnum() -> bool;
  [[nodiscard]] auto requireIntegerEnumOrPointer() -> bool;
  [[nodiscard]] auto requireAddSubOperandType() -> bool;
  [[nodiscard]] auto requireCompletePointerArithmeticPointee() -> bool;

  [[nodiscard]] auto control() const -> Control* { return visitor.control(); }

  [[nodiscard]] auto addendType() -> const Type* {
    return type_cast<PointerType>(elementType) ? control()->getSizeType()
                                               : elementType;
  }

  [[nodiscard]] auto finish(const Type* returnType,
                            std::vector<const Type*> parameterTypes,
                            bool ignoreTrailingArguments = false) -> bool {
    auto parameterCount = parameterTypes.size();
    auto functionType = control()->getFunctionType(
        returnType, std::move(parameterTypes), ignoreTrailingArguments);
    visitor.check_function_arguments(ast->expressionList,
                                     ast->firstSourceLocation(), functionType);
    visitor.foldAtomicOrderOperands(ast, kind);
    visitor.setResultTypeAndValueCategory(ast, functionType);
    if (ignoreTrailingArguments) {
      auto argument = &ast->expressionList;
      for (std::size_t index = 0; index < parameterCount && *argument; ++index)
        argument = &(*argument)->next;
      *argument = nullptr;
    }
    return true;
  }
};

auto TypeChecker::Visitor::checkBuiltinAtomic(CallExpressionAST* ast) -> bool {
  return CheckBuiltinAtomic{*this, ast}();
}

auto TypeChecker::Visitor::CheckBuiltinAtomic::bindPointerOperand() -> bool {
  pointerArg = ast->expressionList ? ast->expressionList->value : nullptr;

  if (!pointerArg || !pointerArg->type) {
    visitor.error(
        ast->firstSourceLocation(),
        std::format("too few arguments to '{}'",
                    check.unit_->tokenText(ast->firstSourceLocation())));
    return false;
  }

  pointerType = type_cast<PointerType>(traits.decay(pointerArg->type));

  if (!pointerType) {
    visitor.error(pointerArg->firstSourceLocation(),
                  std::format("first argument to atomic builtin must be a "
                              "pointer (was '{}')",
                              to_diag_string(pointerArg->type, "",
                                             check.diagnosticPrintOptions())));
    return false;
  }

  elementType =
      traits.remove_atomic(unqualified_type(pointerType->elementType()));

  return true;
}

auto TypeChecker::Visitor::CheckBuiltinAtomic::requireSyncPointee() -> bool {
  if (!requireIntegerEnumOrPointer()) return false;
  if (!requireSupportedAtomicSize()) return false;
  if (traits.is_const(pointerType->elementType()) ||
      traits.is_same(elementType, control()->getBoolType())) {
    visitor.error(pointerArg->firstSourceLocation(),
                  "address argument to sync operation must point to a "
                  "non-const integer or pointer type other than bool");
    return false;
  }
  return true;
}

auto TypeChecker::Visitor::CheckBuiltinAtomic::requireAtomicPointee() -> bool {
  if (traits.is_atomic(pointerType->elementType())) return true;
  visitor.error(
      pointerArg->firstSourceLocation(),
      "address argument to atomic operation must be a pointer to _Atomic type");
  return false;
}

auto TypeChecker::Visitor::CheckBuiltinAtomic::requireSupportedAtomicSize()
    -> bool {
  auto size = control()->memoryLayout()->sizeOf(elementType);
  if (size == 1 || size == 2 || size == 4 || size == 8 || size == 16)
    return true;
  visitor.error(pointerArg->firstSourceLocation(),
                std::format("atomic operation on type '{}' of unsupported size",
                            to_diag_string(elementType, "",
                                           check.diagnosticPrintOptions())));
  return false;
}

auto TypeChecker::Visitor::CheckBuiltinAtomic::requireIntegralOrEnum() -> bool {
  if (traits.is_integral(elementType) || traits.is_enum(elementType))
    return true;
  visitor.error(
      pointerArg->firstSourceLocation(),
      std::format(
          "atomic operation on non-integral, non-enum type '{}'",
          to_diag_string(elementType, "", check.diagnosticPrintOptions())));
  return false;
}

auto TypeChecker::Visitor::CheckBuiltinAtomic::requireIntegerEnumOrPointer()
    -> bool {
  if (traits.is_integral(elementType) || traits.is_enum(elementType) ||
      type_cast<PointerType>(elementType))
    return true;
  visitor.error(pointerArg->firstSourceLocation(),
                std::format("atomic operation on non-integral, non-enum, "
                            "non-pointer type '{}'",
                            to_diag_string(elementType, "",
                                           check.diagnosticPrintOptions())));
  return false;
}

auto TypeChecker::Visitor::CheckBuiltinAtomic::requireAddSubOperandType()
    -> bool {
  if (traits.is_integral(elementType) || traits.is_enum(elementType) ||
      traits.is_floating_point(elementType) ||
      type_cast<PointerType>(elementType))
    return true;
  visitor.error(
      pointerArg->firstSourceLocation(),
      std::format(
          "atomic operation on non-integral, non-enum, non-pointer, "
          "non-floating-point type '{}'",
          to_diag_string(elementType, "", check.diagnosticPrintOptions())));
  return false;
}

auto TypeChecker::Visitor::CheckBuiltinAtomic::
    requireCompletePointerArithmeticPointee() -> bool {
  auto atomicPointerType = type_cast<PointerType>(elementType);
  if (!atomicPointerType) return true;
  auto pointeeType = traits.remove_cv(atomicPointerType->elementType());
  if (traits.is_function(pointeeType) || traits.is_complete(pointeeType))
    return true;
  visitor.error(
      pointerArg->firstSourceLocation(),
      std::format(
          "incomplete type '{}' where a complete type is required",
          to_diag_string(pointeeType, "", check.diagnosticPrintOptions())));
  return false;
}

auto TypeChecker::Visitor::CheckBuiltinAtomic::operator()() -> bool {
  if (!bindPointerOperand()) return true;

  auto voidPointerType = control()->getPointerType(control()->getVoidType());
  auto intType = control()->getIntType();
  auto boolType = control()->getBoolType();

  switch (kind) {
    case BuiltinFunctionKind::T___SYNC_FETCH_AND_ADD:
    case BuiltinFunctionKind::T___SYNC_ADD_AND_FETCH:
    case BuiltinFunctionKind::T___SYNC_FETCH_AND_SUB:
    case BuiltinFunctionKind::T___SYNC_SUB_AND_FETCH:
    case BuiltinFunctionKind::T___SYNC_FETCH_AND_AND:
    case BuiltinFunctionKind::T___SYNC_AND_AND_FETCH:
    case BuiltinFunctionKind::T___SYNC_FETCH_AND_OR:
    case BuiltinFunctionKind::T___SYNC_OR_AND_FETCH:
    case BuiltinFunctionKind::T___SYNC_FETCH_AND_XOR:
    case BuiltinFunctionKind::T___SYNC_XOR_AND_FETCH:
    case BuiltinFunctionKind::T___SYNC_FETCH_AND_NAND:
    case BuiltinFunctionKind::T___SYNC_NAND_AND_FETCH:
    case BuiltinFunctionKind::T___SYNC_LOCK_TEST_AND_SET:
      if (!requireSyncPointee()) return true;
      return finish(elementType, {pointerArg->type, elementType}, true);

    case BuiltinFunctionKind::T___SYNC_LOCK_RELEASE:
      if (!requireSyncPointee()) return true;
      return finish(control()->getVoidType(), {pointerArg->type}, true);

    case BuiltinFunctionKind::T___SYNC_BOOL_COMPARE_AND_SWAP:
    case BuiltinFunctionKind::T___SYNC_VAL_COMPARE_AND_SWAP:
      if (!requireSyncPointee()) return true;
      return finish(kind == BuiltinFunctionKind::T___SYNC_BOOL_COMPARE_AND_SWAP
                        ? boolType
                        : elementType,
                    {pointerArg->type, elementType, elementType}, true);

    case BuiltinFunctionKind::T___ATOMIC_TEST_AND_SET:
      return finish(boolType, {pointerArg->type, intType});

    case BuiltinFunctionKind::T___ATOMIC_CLEAR:
      return finish(control()->getVoidType(), {pointerArg->type, intType});

    case BuiltinFunctionKind::T___C11_ATOMIC_INIT:
      if (!requireAtomicPointee()) return true;
      if (!requireSupportedAtomicSize()) return true;
      return finish(control()->getVoidType(), {pointerArg->type, elementType});

    case BuiltinFunctionKind::T___ATOMIC_LOAD_N:
      if (!requireIntegerEnumOrPointer()) return true;
      return finish(elementType, {pointerArg->type, intType});

    case BuiltinFunctionKind::T___C11_ATOMIC_LOAD:
      if (!requireAtomicPointee()) return true;
      if (!requireSupportedAtomicSize()) return true;
      return finish(elementType, {pointerArg->type, intType});

    case BuiltinFunctionKind::T___ATOMIC_LOAD:
      if (!requireSupportedAtomicSize()) return true;
      return finish(control()->getVoidType(),
                    {pointerArg->type, voidPointerType, intType});

    case BuiltinFunctionKind::T___ATOMIC_STORE_N:
      if (!requireIntegerEnumOrPointer()) return true;
      return finish(control()->getVoidType(),
                    {pointerArg->type, elementType, intType});

    case BuiltinFunctionKind::T___C11_ATOMIC_STORE:
      if (!requireAtomicPointee()) return true;
      if (!requireSupportedAtomicSize()) return true;
      return finish(control()->getVoidType(),
                    {pointerArg->type, elementType, intType});

    case BuiltinFunctionKind::T___ATOMIC_STORE:
      if (!requireSupportedAtomicSize()) return true;
      return finish(control()->getVoidType(),
                    {pointerArg->type, voidPointerType, intType});

    case BuiltinFunctionKind::T___ATOMIC_EXCHANGE_N:
      if (!requireIntegerEnumOrPointer()) return true;
      return finish(elementType, {pointerArg->type, elementType, intType});

    case BuiltinFunctionKind::T___C11_ATOMIC_EXCHANGE:
      if (!requireAtomicPointee()) return true;
      if (!requireSupportedAtomicSize()) return true;
      return finish(elementType, {pointerArg->type, elementType, intType});

    case BuiltinFunctionKind::T___ATOMIC_EXCHANGE:
      if (!requireSupportedAtomicSize()) return true;
      return finish(
          control()->getVoidType(),
          {pointerArg->type, voidPointerType, voidPointerType, intType});

    case BuiltinFunctionKind::T___ATOMIC_COMPARE_EXCHANGE_N:
      if (!requireIntegerEnumOrPointer()) return true;
      return finish(boolType,
                    {pointerArg->type, control()->getPointerType(elementType),
                     elementType, boolType, intType, intType});

    case BuiltinFunctionKind::T___ATOMIC_COMPARE_EXCHANGE:
      if (!requireSupportedAtomicSize()) return true;
      return finish(boolType, {pointerArg->type, voidPointerType,
                               voidPointerType, boolType, intType, intType});

    case BuiltinFunctionKind::T___C11_ATOMIC_COMPARE_EXCHANGE_STRONG:
    case BuiltinFunctionKind::T___C11_ATOMIC_COMPARE_EXCHANGE_WEAK:
      if (!requireAtomicPointee()) return true;
      if (!requireSupportedAtomicSize()) return true;
      return finish(boolType,
                    {pointerArg->type, control()->getPointerType(elementType),
                     elementType, intType, intType});

    case BuiltinFunctionKind::T___ATOMIC_ADD_FETCH:
    case BuiltinFunctionKind::T___ATOMIC_SUB_FETCH:
    case BuiltinFunctionKind::T___ATOMIC_FETCH_ADD:
    case BuiltinFunctionKind::T___ATOMIC_FETCH_SUB:
      if (!requireAddSubOperandType()) return true;
      return finish(elementType, {pointerArg->type, addendType(), intType});

    case BuiltinFunctionKind::T___C11_ATOMIC_FETCH_ADD:
    case BuiltinFunctionKind::T___C11_ATOMIC_FETCH_SUB:
      if (!requireAtomicPointee()) return true;
      if (!requireAddSubOperandType() ||
          !requireCompletePointerArithmeticPointee())
        return true;
      return finish(elementType, {pointerArg->type, addendType(), intType});

    case BuiltinFunctionKind::T___ATOMIC_AND_FETCH:
    case BuiltinFunctionKind::T___ATOMIC_OR_FETCH:
    case BuiltinFunctionKind::T___ATOMIC_XOR_FETCH:
    case BuiltinFunctionKind::T___ATOMIC_NAND_FETCH:
    case BuiltinFunctionKind::T___ATOMIC_FETCH_AND:
    case BuiltinFunctionKind::T___ATOMIC_FETCH_OR:
    case BuiltinFunctionKind::T___ATOMIC_FETCH_XOR:
    case BuiltinFunctionKind::T___ATOMIC_FETCH_NAND:
      if (!requireIntegralOrEnum()) return true;
      return finish(elementType, {pointerArg->type, elementType, intType});

    case BuiltinFunctionKind::T___C11_ATOMIC_FETCH_AND:
    case BuiltinFunctionKind::T___C11_ATOMIC_FETCH_OR:
    case BuiltinFunctionKind::T___C11_ATOMIC_FETCH_XOR:
    case BuiltinFunctionKind::T___C11_ATOMIC_FETCH_NAND:
      if (!requireAtomicPointee()) return true;
      if (!requireIntegralOrEnum()) return true;
      return finish(elementType, {pointerArg->type, elementType, intType});

    default:
      return false;
  }
}

void TypeChecker::Visitor::mark_virtual_dispatch(CallExpressionAST* ast) {
  if (auto member =
          ast_cast<MemberExpressionAST>(loweredSplice(ast->baseExpression))) {
    auto function = symbol_cast<FunctionSymbol>(member->symbol);
    if (!function || !function->isVirtual()) return;
    if (!function->isImplicitObjectMemberFunction()) return;
    if (member->nestedNameSpecifier) return;

    if (member->accessOp == TokenKind::T_MINUS_GREATER) {
      ast->isVirtualDispatch = true;
      return;
    }

    if (!is_glvalue(member->baseExpression)) return;
    ast->isVirtualDispatch =
        !traits.is_known_complete_object(member->baseExpression);
    return;
  }

  if (auto id = ast_cast<IdExpressionAST>(ast->baseExpression)) {
    auto function = symbol_cast<FunctionSymbol>(id->symbol);
    if (!function || !function->isVirtual()) return;
    if (!function->isImplicitObjectMemberFunction()) return;
    if (id->nestedNameSpecifier) return;
    ast->isVirtualDispatch = true;
  }
}

auto TypeChecker::Visitor::checkBuiltinSourceLocation(CallExpressionAST* ast)
    -> bool {
  auto sourceLocation =
      lookupStandardLibraryType(check.unit_, WellKnownName::T_SOURCE_LOCATION);
  auto implementation = symbol_cast<ClassSymbol>(
      qualifiedLookup(sourceLocation, control()->getIdentifier("__impl")));
  if (!implementation || !implementation->isComplete()) {
    error(ast->firstSourceLocation(),
          "'std::source_location::__impl' must be defined before "
          "'__builtin_source_location' is used");
    return true;
  }
  auto fields = 0;
  auto valid = true;
  for (auto member : implementation->members()) {
    auto field = symbol_cast<FieldSymbol>(member);
    if (!field || field->isStatic()) continue;
    ++fields;
    auto name = to_diag_string(field->name());
    if (name == "_M_line" || name == "_M_column")
      valid &= traits.is_integral(field->type());
    else if (name == "_M_file_name" || name == "_M_function_name")
      valid &= traits.is_same(field->type(),
                              control()->getPointerType(
                                  traits.add_const(control()->getCharType())));
    else
      valid = false;
  }
  if (!valid || fields != 4) {
    error(ast->firstSourceLocation(),
          "invalid 'std::source_location::__impl' layout");
    return true;
  }
  if (ast->expressionList)
    error(ast->firstSourceLocation(),
          "too many arguments to '__builtin_source_location', expected 0");
  ast->type =
      control()->getPointerType(traits.add_const(implementation->type()));
  ast->valueCategory = ValueCategory::kPrValue;
  return true;
}

void TypeChecker::Visitor::operator()(CallExpressionAST* ast) {
  if (!ast->baseExpression) return;

  if (isUntypedAfterError(ast->baseExpression)) {
    ast->type = nullptr;
    return;
  }

  if (auto idExpr = ast_cast<IdExpressionAST>(ast->baseExpression)) {
    if (auto classSym = symbol_cast<ClassSymbol>(idExpr->symbol)) {
      ast->type = classSym->type();
      ast->valueCategory = ValueCategory::kPrValue;

      traits.require_complete_class(classSym);

      ExpressionAST* initializer = nullptr;
      ast->constructorSymbol = check.check_class_initializer(
          ast->type, initializer, ast->lparenLoc, &ast->expressionList);
      return;
    }
  }

  bool calleeIsDependent = false;
  if (in_template()) {
    calleeIsDependent = isTypeDependent(check.unit_, ast->baseExpression);
    if (!calleeIsDependent)
      calleeIsDependent = type_cast<AutoType>(ast->baseExpression->type);
  }

  if (calleeIsDependent) {
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  std::vector<const Type*> argumentTypes;
  for (auto it = ast->expressionList; it; it = it->next)
    argumentTypes.push_back(it->value ? it->value->type : nullptr);

  const auto hasUntypedArgument = std::ranges::any_of(
      ListView{ast->expressionList}, [&](ExpressionAST* argument) {
        if (argument && argument->type) return false;
        return !hasConcreteType(check.unit_, argument);
      });

  auto isUndeducedType = [&](const Type* argType) {
    return is_dependent_type(argType) ||
           (in_template() && unqualified_cast<AutoType>(argType));
  };

  if (std::ranges::any_of(argumentTypes, isUndeducedType) ||
      (in_template() && hasUntypedArgument)) {
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  if (std::ranges::any_of(ListView{ast->expressionList}, isUntypedAfterError)) {
    ast->type = nullptr;
    return;
  }

  if (auto access = ast_cast<MemberExpressionAST>(ast->baseExpression)) {
    if (ast_cast<DestructorIdAST>(access->unqualifiedId)) {
      if (ast->expressionList)
        error(ast->expressionList->value->firstSourceLocation(),
              "too many arguments to destructor, expected 0");
      if (auto destructor = symbol_cast<FunctionSymbol>(access->symbol))
        (void)check.useFunction(destructor, ast->firstSourceLocation());
      mark_virtual_dispatch(ast);
      ast->type = control()->getVoidType();
      return;
    }
  }

  if (auto idExpr = ast_cast<IdExpressionAST>(ast->baseExpression)) {
    auto builtinKind = resolveBuiltinFunctionKind(idExpr);
    if (builtinKind != BuiltinFunctionKind::T_NONE) {
      declareBuiltinBitIntOverloads(check.unit_, builtinKind, argumentTypes);
      if (typeCheckBuiltinDispatch(ast, builtinKind)) return;
    }
  }

  const auto callResolution = resolve_call_overload(ast, argumentTypes);
  if (callResolution == CallResolution::kFailed) return;

  if (callResolution == CallResolution::kNoOverloadSet &&
      !checkCalleeConstraints(ast))
    return;

  auto member =
      ast_cast<MemberExpressionAST>(stripParentheses(ast->baseExpression));
  auto function =
      member ? symbol_cast<FunctionSymbol>(member->symbol) : nullptr;
  if (function) {
    if (!checkMemberSelection(member, function)) {
      ast->type = nullptr;
      return;
    }
    if (function->isImplicitObjectMemberFunction())
      convertMemberObject(member, member->unqualifiedId
                                      ? designatingClassOf(member)
                                      : function->enclosingClass());
  }

  bool diagnosed = false;
  auto functionType = resolve_function_type(ast, diagnosed);

  if (functionType) {
    if (auto overloadSet =
            symbol_cast<OverloadSetSymbol>(base_symbol(ast->baseExpression))) {
      if (auto function = designatedFunction(overloadSet))
        set_base_symbol(ast->baseExpression, function);
    }
  }

  if (!functionType) {
    if (diagnosed) return;
    if (type_cast<OverloadSetType>(ast->baseExpression->type)) return;

    if (ast->baseExpression->type) {
      error(ast->baseExpression->firstSourceLocation(),
            std::format("called object of type '{}' is not a function or "
                        "function pointer",
                        to_diag_string(ast->baseExpression->type, "",
                                       check.diagnosticPrintOptions())));
      if (is_dependent_type(ast->baseExpression->type)) {
        if (auto symbol = base_symbol(ast->baseExpression);
            symbol && symbol->name() && symbol->location())
          check.note(symbol->location(),
                     std::format("called object '{}' declared here",
                                 to_diag_string(symbol->name())));
      }
    }

    return;
  }

  int argCount = 0;
  for (auto it = ast->expressionList; it; it = it->next) ++argCount;
  const int totalParams =
      static_cast<int>(functionType->parameterTypes().size());

  if (auto funcSym =
          symbol_cast<FunctionSymbol>(base_symbol(ast->baseExpression))) {
    if (callsWithoutImplicitObject(ast, funcSym)) {
      error(get_name_location(ast->baseExpression),
            std::format("call to implicit object member function '{}' without "
                        "an object",
                        to_diag_string(funcSym->name())));
      ast->type = nullptr;
      return;
    }

    if (callsThroughImplicitThis(ast, funcSym) &&
        !check_this_odr_use(get_name_location(ast->baseExpression))) {
      ast->type = nullptr;
      return;
    }

    if (check.useFunction(funcSym, get_name_location(ast->baseExpression))) {
      ast->type = nullptr;
      return;
    }

    if (argCount < required_parameter_count(funcSym, totalParams)) {
      error(ast->firstSourceLocation(),
            std::format("too few arguments for function of type '{}'",
                        to_diag_string(functionType, "",
                                       check.diagnosticPrintOptions())));
    }
    if (!appendDefaultArguments(ast, funcSym, argCount, totalParams)) return;
  } else if (argCount < totalParams && !is_dependent_type(functionType)) {
    error(ast->firstSourceLocation(),
          std::format("too few arguments for function of type '{}'",
                      to_diag_string(functionType, "",
                                     check.diagnosticPrintOptions())));
  }

  check_function_arguments(
      ast->expressionList, ast->firstSourceLocation(), functionType,
      symbol_cast<FunctionSymbol>(base_symbol(ast->baseExpression)));

  auto builtinKind = resolveBuiltinFunctionKind(
      ast_cast<IdExpressionAST>(ast->baseExpression));
  if (builtinKind != BuiltinFunctionKind::T_NONE)
    validateBuiltinArguments(ast, builtinKind);

  mark_virtual_dispatch(ast);

  setResultTypeAndValueCategory(ast, functionType);

  if (auto function = designatedFunction(base_symbol(ast->baseExpression))) {
    if (Reflection::isScopeQuery(Reflection{check.unit_}.builtin(function)))
      ast->reflectionScope = Reflection::scope(scope());
  }
  resolveBuiltinLibcall(ast);
}

void TypeChecker::Visitor::resolveBuiltinLibcall(CallExpressionAST* ast) {
  auto idExpr = ast_cast<IdExpressionAST>(ast->baseExpression);
  auto kind = resolveBuiltinFunctionKind(idExpr);
  if (kind == BuiltinFunctionKind::T_NONE) return;

  auto funcType = type_cast<FunctionType>(idExpr->type);
  if (!funcType && idExpr->symbol)
    funcType = type_cast<FunctionType>(idExpr->symbol->type());
  if (!funcType) return;

  if (auto op = builtinLibcallOperator(kind); op != TokenKind::T_EOF_SYMBOL) {
    ast->constructorSymbol =
        resolveBuiltinLibcallOperator(check.unit_, op, funcType);
    if (ast->constructorSymbol) return;
    error(ast->firstSourceLocation(),
          std::format(
              "'{}' requires a declaration of the replaceable global "
              "function '{}'",
              Token::spell(kind),
              to_diag_string(funcType, "", check.diagnosticPrintOptions())));
    return;
  }

  if (!isBuiltinLibcall(kind)) return;

  const std::string_view spelling = Token::spell(kind);
  const std::string_view prefix = "__builtin_";
  const auto libcName = std::string(spelling.substr(prefix.size()));

  ast->constructorSymbol =
      resolveBuiltinLibcallSymbol(check.unit_, libcName.c_str(), funcType);
}

void TypeChecker::Visitor::setResultTypeAndValueCategory(
    ExpressionAST* ast, FunctionSymbol* function) {
  setResultTypeAndValueCategory(ast, named_symbol_type(function));
}

void TypeChecker::Visitor::setResultTypeAndValueCategory(ExpressionAST* ast,
                                                         const Type* type) {
  auto functionType = type_cast<FunctionType>(type);
  if (!functionType) return;
  classify_reference_type(ast, functionType->returnType());
}

auto TypeChecker::Visitor::deduceConstructedPlaceholderType(
    const Type* declaredType, List<ExpressionAST*>* expressionList,
    SourceLocation location) -> const Type* {
  if (!type_cast<AutoType>(declaredType) &&
      !type_cast<DecltypeAutoType>(declaredType))
    return declaredType;

  if (!expressionList || expressionList->next) {
    error(location,
          "a placeholder type requires exactly one initializer operand");
    return nullptr;
  }

  auto initializer = expressionList->value;
  if (!initializer) return nullptr;

  if (!initializer->type || is_dependent_type(initializer->type)) {
    if (in_template()) return dependent_type();
    return nullptr;
  }

  auto deduced = check.deducePlaceholderType(declaredType, initializer);
  if (deduced) return deduced;

  error(location, std::format("cannot deduce '{}' from an operand of type '{}'",
                              to_diag_string(declaredType, "",
                                             check.diagnosticPrintOptions()),
                              to_diag_string(initializer->type, "",
                                             check.diagnosticPrintOptions())));

  return nullptr;
}

void TypeChecker::Visitor::operator()(TypeConstructionAST* ast) {
  if (!ast->typeSpecifier) {
    error(ast->firstSourceLocation(), "expected a type specifier");
    return;
  }

  if (std::ranges::any_of(ListView{ast->expressionList}, isUntypedAfterError)) {
    ast->type = nullptr;
    return;
  }

  auto recordedType = ast->type;

  DeclSpecs specs(check.unit_);
  specs.accept(ast->typeSpecifier);
  specs.finish();

  if (!specs.type()) {
    if (in_template()) {
      ast->type = dependent_type();
      ast->valueCategory = ValueCategory::kPrValue;
      return;
    }
    error(ast->firstSourceLocation(), "invalid type construction");
    return;
  }

  auto constructedType = deduceConstructedPlaceholderType(
      specs.type(), ast->expressionList, ast->lparenLoc);
  if (!constructedType) return;

  classify_reference_type(ast, constructedType);

  if (traits.is_void(constructedType)) {
    if (ast->expressionList && ast->expressionList->next) {
      error(ast->expressionList->next->value->firstSourceLocation(),
            "excess elements in 'void' initializer");
    }
    return;
  }

  if (traits.is_array(constructedType)) {
    error(ast->lparenLoc,
          std::format(
              "array type '{}' cannot be initialized with a "
              "parenthesized expression list in a functional "
              "type conversion",
              to_diag_string(ast->type, "", check.diagnosticPrintOptions())));
    return;
  }

  const auto isReference = traits.is_reference(constructedType);

  if (isReference && !ast->expressionList) {
    error(ast->lparenLoc,
          std::format(
              "reference to type '{}' requires an initializer",
              to_diag_string(ast->type, "", check.diagnosticPrintOptions())));
    return;
  }

  if (isReference && ast->expressionList->next) {
    error(ast->expressionList->next->value->firstSourceLocation(),
          "reference cannot be initialized with multiple values");
    return;
  }

  if (auto primaryTemplate =
          ClassTemplateArgumentDeduction::placeholderClassTemplate(
              ast->typeSpecifier, check.scope())) {
    auto deduced = ClassTemplateArgumentDeduction::alreadyDeducedSpecialization(
        primaryTemplate, recordedType);

    if (!deduced) {
      std::vector<ExpressionAST*> arguments;
      for (auto argument : ListView{ast->expressionList})
        arguments.push_back(argument);

      deduced = check.deduceClassTemplateSpecialization(
          ast->typeSpecifier, arguments, /*isListInitialization=*/false,
          /*isCopyInitialization=*/false, ast->lparenLoc);
    }

    if (!deduced) return;
    ast->type = deduced;
  }

  auto classType = unqualified_cast<ClassType>(ast->type);
  if (classType && !isReference) {
    traits.require_complete_class(classType->symbol());

    if (!classType->symbol()) return;

    ExpressionAST* initializer = nullptr;
    ast->constructorSymbol = check.check_class_initializer(
        ast->type, initializer, ast->lparenLoc, &ast->expressionList);
    return;
  }

  if (!ast->expressionList || ast->expressionList->next) return;
  auto& initializer = ast->expressionList->value;
  if (!has_concrete_cast_types(initializer, ast->type)) return;
  if (check_c_style_cast(initializer, ast->type, ast->valueCategory)) return;
  report_invalid_cast(ast->lparenLoc, "functional cast", initializer->type,
                      constructedType);
}

void TypeChecker::Visitor::operator()(BracedTypeConstructionAST* ast) {
  if (!ast->typeSpecifier) {
    error(ast->firstSourceLocation(), "expected a type specifier");
    return;
  }

  if (!ast->bracedInitList) {
    error(ast->firstSourceLocation(), "expected a braced initializer");
    return;
  }

  if (std::ranges::any_of(ListView{ast->bracedInitList->expressionList},
                          isUntypedAfterError)) {
    ast->type = nullptr;
    return;
  }

  auto recordedType = ast->type;

  DeclSpecs specs(check.unit_);
  specs.accept(ast->typeSpecifier);
  specs.finish();

  if (!specs.type()) {
    if (in_template()) {
      ast->type = dependent_type();
      ast->valueCategory = ValueCategory::kPrValue;
      return;
    }
    error(ast->firstSourceLocation(), "invalid braced type construction");
    return;
  }

  auto constructedType = deduceConstructedPlaceholderType(
      specs.type(), ast->bracedInitList->expressionList,
      ast->bracedInitList->lbraceLoc);
  if (!constructedType) return;

  classify_reference_type(ast, constructedType);

  if (traits.is_void(constructedType)) {
    if (auto elements = ast->bracedInitList->expressionList) {
      error(elements->value->firstSourceLocation(),
            "excess elements in 'void' initializer");
    }
    return;
  }

  if (traits.is_reference(constructedType)) {
    ExpressionAST* initializer = ast->bracedInitList;
    check.check_list_initialization(
        constructedType, initializer,
        InitializationKind::kDirectListInitialization);
    ast->initialization.expression = initializer;
    return;
  }

  if (auto primaryTemplate =
          ClassTemplateArgumentDeduction::placeholderClassTemplate(
              ast->typeSpecifier, check.scope())) {
    auto deduced = ClassTemplateArgumentDeduction::alreadyDeducedSpecialization(
        primaryTemplate, recordedType);

    if (!deduced) {
      std::vector<ExpressionAST*> arguments;
      for (auto argument : ListView{ast->bracedInitList->expressionList})
        arguments.push_back(argument);

      deduced = check.deduceClassTemplateSpecialization(
          ast->typeSpecifier, arguments, /*isListInitialization=*/true,
          /*isCopyInitialization=*/false, ast->bracedInitList->lbraceLoc);
    }

    if (!deduced) return;
    ast->type = deduced;
  }

  if (auto classType = unqualified_cast<ClassType>(ast->type)) {
    traits.require_complete_class(classType->symbol());

    if (!classType->symbol()) return;

    ExpressionAST* initializer = ast->bracedInitList;
    check.check_list_initialization(
        ast->type, initializer, InitializationKind::kDirectListInitialization);
    ast->constructorSymbol = nullptr;
    if (auto construction = ast_cast<BracedTypeConstructionAST>(initializer)) {
      ast->constructorSymbol = construction->constructorSymbol;
      ast->initialization.expression =
          construction->initialization.expression
              ? construction->initialization.expression
              : construction->bracedInitList;
    }
    return;
  }

  if (is_dependent_type(ast->type)) {
    ast->bracedInitList->type = ast->type;
    return;
  }

  check.check_braced_init_list(ast->type, ast->bracedInitList,
                               InitializationKind::kDirectListInitialization);
}

void TypeChecker::Visitor::operator()(SpliceMemberExpressionAST* ast) {
  if (!ast->baseExpression) {
    error(ast->firstSourceLocation(), "expected a base expression");
    return;
  }

  if (!ast->splicer) {
    error(ast->firstSourceLocation(), "expected a splicer");
    return;
  }

  if (!ast->baseExpression->type) return;

  if (ast->splice.expression) {
    ast->type = ast->splice.expression->type;
    ast->valueCategory = ast->splice.expression->valueCategory;
    return;
  }

  auto objectType = ast->baseExpression->type;
  if (ast->accessOp == TokenKind::T_MINUS_GREATER)
    if (auto pointerType = type_cast<PointerType>(objectType))
      objectType = pointerType->elementType();
  if (is_dependent_object_expression(objectType) ||
      isDependent(check.unit_, ast->splicer->expression)) {
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kLValue;
    return;
  }

  ast->symbol = splicedSymbol(ast->splicer);
  if (ast->symbol) ast->splice.expression = splicedMember(ast);
  if (!ast->splice.expression || !ast->splice.expression->type) {
    error(ast->firstSourceLocation(),
          "reflection does not designate a member of the object expression");
    return;
  }
  ast->type = ast->splice.expression->type;
  ast->valueCategory = ast->splice.expression->valueCategory;
}

auto TypeChecker::Visitor::splicedBaseSubobject(MemberExpressionAST* member,
                                                BaseClassSymbol* base,
                                                ClassSymbol* objectClass)
    -> ExpressionAST* {
  auto derived = base->enclosingClass();
  auto baseClass = resolved_base_class(base);
  if (!derived || !baseClass) return nullptr;
  if (!traits.is_base_of(derived->type(), objectClass->type())) return nullptr;
  ExpressionAST* object = member->baseExpression;
  if (member->accessOp == TokenKind::T_MINUS_GREATER) {
    auto deref = UnaryExpressionAST::create(check.unit_->arena());
    deref->op = TokenKind::T_STAR;
    deref->expression = object;
    deref->type = traits.remove_pointer(object->type);
    deref->valueCategory = ValueCategory::kLValue;
    object = deref;
  }
  auto cv = cv_qualifiers(object->type);
  if (!traits.is_same(traits.remove_cv(object->type), derived->type()) &&
      !stdconv_.convertToBaseClass(object, traits.add_cv(derived->type(), cv)))
    return nullptr;
  if (!stdconv_.convertToBaseClass(object,
                                   traits.add_cv(baseClass->type(), cv)))
    return nullptr;
  return object;
}

void TypeChecker::Visitor::operator()(MemberExpressionAST* ast) {
  if (!ast->baseExpression) {
    error(ast->firstSourceLocation(), "expected a base expression");
    return;
  }

  if (!ast->baseExpression->type) return;
  if (!stdconv_.bindDesignatedFunction(ast->baseExpression)) return;

  auto objectExpressionType = ast->baseExpression->type;
  if (ast->accessOp == TokenKind::T_MINUS_GREATER) {
    if (auto pointerType = type_cast<PointerType>(objectExpressionType))
      objectExpressionType = pointerType->elementType();
  }

  if (is_dependent_object_expression(objectExpressionType)) {
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kLValue;
    return;
  }

  if (ast->accessOp == TokenKind::T_DOT &&
      traits.is_class_or_union(ast->baseExpression->type)) {
    (void)stdconv_.temporaryMaterialization(ast->baseExpression);
  }

  if (check_pseudo_destructor_access(ast)) return;
  if (check_member_access(ast)) {
    if (use_named_entity(ast, get_name_location(ast))) ast->type = nullptr;
    return;
  }
  if (check_vector_component_access(ast, objectExpressionType)) return;

  auto objectName = to_diag_string(ast->baseExpression->type, "",
                                   check.diagnosticPrintOptions());

  if (ast->accessOp == TokenKind::T_DOT &&
      traits.is_pointer(ast->baseExpression->type)) {
    error(ast->firstSourceLocation(),
          std::format("member reference type '{}' is a pointer; did you mean "
                      "to use '->'?",
                      objectName));
    return;
  }

  error(ast->firstSourceLocation(),
        std::format("invalid member access into expression of type '{}'",
                    objectName));
}

auto TypeChecker::Visitor::check_vector_component_access(
    MemberExpressionAST* ast, const Type* objectType) -> bool {
  if (ast->accessOp == TokenKind::T_MINUS_GREATER &&
      !traits.is_pointer(ast->baseExpression->type))
    return false;
  auto vector = unqualified_cast<VectorType>(objectType);
  if (!vector || vector->vectorKind() != VectorKind::kExt) return false;
  auto name = ast_cast<NameIdAST>(ast->unqualifiedId);
  if (!name || !name->identifier) return false;
  const auto& spelling = name->identifier->name();

  if (traits.is_bool(vector->elementType())) {
    error(name->identifierLoc,
          std::format(
              "'{}' has no components",
              to_diag_string(objectType, "", check.diagnosticPrintOptions())));
    return true;
  }

  auto components = vectorComponents(vector, spelling);
  if (!components) {
    if (components.error().kind == VectorComponentErrorKind::kOutOfRange)
      error(name->identifierLoc,
            std::format("vector component '{}' is out of range for '{}'",
                        components.error().component,
                        to_diag_string(objectType, "",
                                       check.diagnosticPrintOptions())));
    else
      error(name->identifierLoc,
            std::format("invalid vector component '{}' in '{}'",
                        components.error().component, spelling));
    return true;
  }

  const auto count = components->lanes.size();
  const Type* type = vector->elementType();
  if (count > 1)
    type = control()->getVectorType(vector->elementType(), count,
                                    VectorKind::kExt);
  ast->symbol = nullptr;
  ast->type = traits.add_qualifiers(type, cv_qualifiers(objectType),
                                    address_space(objectType));
  if (ast->accessOp == TokenKind::T_MINUS_GREATER)
    ast->valueCategory = ValueCategory::kLValue;
  else
    ast->valueCategory = ast->baseExpression->valueCategory;
  if (count > 1 && components->hasRepeatedLane)
    ast->valueCategory = ValueCategory::kPrValue;
  return true;
}

void TypeChecker::Visitor::operator()(PostIncrExpressionAST* ast) {
  if (in_template() && is_dependent_type(ast->baseExpression->type)) {
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  if (isCxx()) {
    auto zero = make_postfix_operator_argument();
    FunctionSymbol* operatorFunc = nullptr;
    BuiltinOperatorConversions builtinConversions;
    if (resolve_operator_overload(
            ast->baseExpression->type, ast->op, ast->opLoc, zero->type,
            operatorFunc, ast->baseExpression, zero, &builtinConversions)) {
      if (!operatorFunc) return;
      ast->symbol = operatorFunc;
      apply_operator_argument_conversions(operatorFunc, ast->baseExpression,
                                          zero);
      ast->isVirtualDispatch =
          traits.is_virtual_member_dispatch(operatorFunc, ast->baseExpression);
      setResultTypeAndValueCategory(ast, operatorFunc);
      return;
    }
    convert_class_operand(std::move(builtinConversions.left),
                          ast->baseExpression);
  }

  const std::string_view op =
      ast->op == TokenKind::T_PLUS_PLUS ? "increment" : "decrement";

  if (!check_modifiable_lvalue(ast->baseExpression, ast->opLoc, op)) return;

  if (!check_increment_operand(ast->baseExpression, ast->opLoc, op)) return;

  ast->type = traits.remove_cv(traits.remove_atomic(ast->baseExpression->type));
  ast->valueCategory = ValueCategory::kPrValue;
}

auto TypeChecker::Visitor::check_increment_operand(ExpressionAST* operand,
                                                   SourceLocation opLoc,
                                                   std::string_view opWord)
    -> bool {
  auto valueType = traits.remove_atomic(operand->type);

  if (traits.is_pointer(valueType))
    return check_pointer_arithmetic_operand(valueType, opLoc);

  if (isC() && traits.is_arithmetic_or_unscoped_enum(valueType)) return true;

  if (isCxx() && traits.is_arithmetic(valueType) && !traits.is_bool(valueType))
    return true;

  error(opLoc, std::format("cannot {} a value of type '{}'", opWord,
                           to_diag_string(operand->type, "",
                                          check.diagnosticPrintOptions())));
  return false;
}

auto TypeChecker::Visitor::check_pointer_arithmetic_operand(
    const Type* pointerType, SourceLocation loc) -> bool {
  auto pointee = traits.remove_cv(traits.get_element_type(pointerType));
  (void)traits.require_complete_class(pointee);

  if (!traits.is_object(pointee) && isC()) return true;

  if (traits.is_object(pointee) && traits.is_complete(pointee)) return true;

  error(loc,
        std::format(
            "'{}' is not a pointer to a completely-defined object type",
            to_diag_string(pointerType, "", check.diagnosticPrintOptions())));
  return false;
}

void TypeChecker::Visitor::classify_reference_type(ExpressionAST* ast,
                                                   const Type* fullType) {
  ast->type = traits.remove_reference(fullType);
  ast->valueCategory = traits.value_category_of(fullType);
  adjust_result_type(ast);
}

void TypeChecker::Visitor::operator()(CppCastExpressionAST* ast) {
  if (!ast->typeId) return;

  auto fullTargetType = ast->typeId->type;
  classify_reference_type(ast, fullTargetType);

  if (is_dependent_type(ast->type) ||
      (ast->expression && is_dependent_type(ast->expression->type))) {
    return;
  }

  if (!ast->type || !ast->expression || !ast->expression->type) return;

  using CastCheck =
      bool (Visitor::*)(ExpressionAST*&, const Type*, ValueCategory);
  struct CastInfo {
    TokenKind op;
    CastCheck fn;
    const char* name;
  };

  CastInfo casts[] = {
      {TokenKind::T_STATIC_CAST, &Visitor::check_static_cast, "static_cast"},
      {TokenKind::T_CONST_CAST, &Visitor::check_const_cast, "const_cast"},
      {TokenKind::T_REINTERPRET_CAST, &Visitor::check_reinterpret_cast,
       "reinterpret_cast"},
      {TokenKind::T_DYNAMIC_CAST, &Visitor::check_dynamic_cast, "dynamic_cast"},
  };

  for (auto& [op, fn, name] : casts) {
    if (ast->castOp != op) continue;
    if ((this->*fn)(ast->expression, ast->type, ast->valueCategory)) break;
    error(ast->firstSourceLocation(),
          std::format("invalid {} of '{}' to '{}'", name,
                      to_diag_string(ast->expression->type, "",
                                     check.diagnosticPrintOptions()),
                      to_diag_string(fullTargetType, "",
                                     check.diagnosticPrintOptions())));
    break;
  }
}

struct TypeChecker::Visitor::CheckStaticCast {
  Visitor& visitor;
  ExpressionAST*& expression;
  const Type* targetType;
  ValueCategory targetVC;
  StaticCastMode mode;

  TypeTraits traits;

  ExpressionAST* source = nullptr;
  const Type* sourceType = nullptr;

  CheckStaticCast(Visitor& visitor, ExpressionAST*& expression,
                  const Type* targetType, ValueCategory targetVC,
                  StaticCastMode mode = StaticCastMode::kExplicit)
      : visitor(visitor),
        expression(expression),
        targetType(targetType),
        targetVC(targetVC),
        mode(mode),
        traits(visitor.traits) {}

  [[nodiscard]] auto operator()() -> bool;

  [[nodiscard]] auto castsToReference() -> bool;
  [[nodiscard]] auto bindReference() -> bool;
  [[nodiscard]] auto castsToPrvalue() -> bool;
  [[nodiscard]] auto initializesAggregateFromParens() -> bool;
  [[nodiscard]] auto convertsToFirstAggregateElement(ClassSymbol* classSymbol)
      -> bool;
  [[nodiscard]] auto castsBetweenScalars() -> bool;
  [[nodiscard]] auto castsPointerToDerived() -> bool;
  [[nodiscard]] auto castsVoidPointerToObject() -> bool;
  [[nodiscard]] auto castsMemberPointer() -> bool;

  [[nodiscard]] auto targetIsReference() const -> bool {
    return targetVC == ValueCategory::kLValue ||
           targetVC == ValueCategory::kXValue;
  }

  [[nodiscard]] auto checkBaseAccess() const -> bool {
    return mode != StaticCastMode::kCStyle;
  }

  [[nodiscard]] auto allowsConstCast() const -> bool {
    return mode == StaticCastMode::kCStyle;
  }

  [[nodiscard]] auto allowsInaccessibleBaseForTarget() const -> bool {
    if (mode != StaticCastMode::kCStyle) return false;
    if (targetIsReference()) return true;
    auto target = traits.remove_cv(targetType);
    return traits.is_pointer(target) || traits.is_member_pointer(target);
  }
};

auto TypeChecker::Visitor::check_static_cast(ExpressionAST*& expression,
                                             const Type* targetType,
                                             ValueCategory targetVC) -> bool {
  return CheckStaticCast{*this, expression, targetType, targetVC,
                         StaticCastMode::kExplicit}();
}

auto TypeChecker::Visitor::CheckStaticCast::operator()() -> bool {
  if (!expression || !expression->type) return false;
  if (changesAddressSpace(traits, expression->type, targetType, targetVC))
    return false;

  if (traits.is_void(targetType)) {
    visitor.stdconv_.discardedValue(expression);
    return true;
  }

  if (castsToReference()) return true;

  if (castsToPrvalue()) return true;

  if (visitor.binds_reference(expression, targetType, targetVC, mode))
    return true;

  source = expression;
  visitor.stdconv_.prepareOperand(source);
  sourceType = source->type;

  if (castsBetweenScalars()) return true;
  if (castsPointerToDerived()) return true;
  if (castsVoidPointerToObject()) return true;
  if (castsMemberPointer()) return true;

  return false;
}

auto TypeChecker::Visitor::CheckStaticCast::bindReference() -> bool {
  if (traits.is_function(targetType)) {
    (void)visitor.check_function_address(expression,
                                         expression->firstSourceLocation());
    return true;
  }
  auto target = traits.remove_cv(targetType);
  auto sourceUnqualified = traits.remove_cv(expression->type);

  if (!traits.is_same(target, sourceUnqualified) &&
      traits.is_class_or_union(target) &&
      traits.is_class_or_union(sourceUnqualified)) {
    auto derivedClass = unqualified_cast<ClassType>(sourceUnqualified);
    auto baseClass = unqualified_cast<ClassType>(target);
    if (!visitor.requireValidBaseConversion(
            derivedClass->definition(), baseClass->definition(),
            BaseConversionKind::kDerivedToBase,
            expression->firstSourceLocation(), checkBaseAccess()))
      return true;
    (void)visitor.stdconv_.convertToBaseClass(expression, targetType);
  }

  return true;
}

auto TypeChecker::Visitor::CheckStaticCast::castsToReference() -> bool {
  if (!targetIsReference()) return false;

  if (traits.is_function(targetType) &&
      !traits.is_reference_compatible(targetType, expression->type)) {
    const Type* referenceType =
        visitor.control()->getLvalueReferenceType(targetType);
    if (targetVC == ValueCategory::kXValue)
      referenceType = visitor.control()->getRvalueReferenceType(targetType);
    return visitor.implicit_conversion(expression, referenceType);
  }

  if (visitor.check_static_cast_to_derived_ref(expression, targetType, targetVC,
                                               mode))
    return true;

  const bool referenceCompatible =
      traits.is_reference_compatible(targetType, expression->type) ||
      (allowsConstCast() &&
       traits.is_reference_related(targetType, expression->type));

  if (targetVC == ValueCategory::kXValue && is_lvalue(expression) &&
      referenceCompatible)
    return bindReference();

  if (is_glvalue(expression) && referenceCompatible) return bindReference();

  return false;
}

auto TypeChecker::Visitor::CheckStaticCast::castsToPrvalue() -> bool {
  if (targetVC != ValueCategory::kPrValue) return false;

  auto sourcePointer =
      unqualified_cast<PointerType>(traits.decay(expression->type));
  auto targetPointer =
      unqualified_cast<PointerType>(traits.remove_cv(targetType));

  if (sourcePointer && targetPointer) {
    auto sourceClass =
        unqualified_cast<ClassType>(sourcePointer->elementType());
    auto targetClass =
        unqualified_cast<ClassType>(targetPointer->elementType());
    if (sourceClass && targetClass &&
        !traits.is_same(traits.remove_cv(sourceClass),
                        traits.remove_cv(targetClass)) &&
        traits.is_base_of(targetClass, sourceClass)) {
      const auto sourceCv = cv_qualifiers(sourcePointer->elementType());
      const auto targetCv = cv_qualifiers(targetPointer->elementType());
      if (allowsConstCast() ||
          is_at_least_as_cv_qualified(targetCv, sourceCv)) {
        if (!visitor.requireValidBaseConversion(
                sourceClass->definition(), targetClass->definition(),
                BaseConversionKind::kDerivedToBase,
                expression->firstSourceLocation(), checkBaseAccess()))
          return true;
        auto operand = expression;
        visitor.stdconv_.prepareOperand(operand);
        visitor.emit_implicit_cast(expression, operand, targetType,
                                   ImplicitCastKind::kDerivedToBaseConversion);
        return true;
      }
    }
  }

  const bool prevCheckBaseAccess = visitor.stdconv_.checkBaseAccess();
  if (allowsInaccessibleBaseForTarget())
    visitor.stdconv_.setCheckBaseAccess(false);
  const bool converted = visitor.implicit_conversion(
      expression, targetType, InitializationKind::kDirectInitialization);
  visitor.stdconv_.setCheckBaseAccess(prevCheckBaseAccess);
  if (converted) return true;

  if (!traits.is_class_or_union(traits.remove_cv(targetType))) return false;

  visitor.stdconv_.setAccessingScope(visitor.scope());
  if (visitor.stdconv_.constructClassByDirectInitialization(expression,
                                                            targetType))
    return true;

  return initializesAggregateFromParens();
}

auto TypeChecker::Visitor::CheckStaticCast::initializesAggregateFromParens()
    -> bool {
  auto unit = visitor.check.unit_;
  auto classType = unqualified_cast<ClassType>(traits.remove_cv(targetType));
  if (!classType || !classType->symbol()) return false;
  if (!traits.is_aggregate(classType)) return false;
  if (!convertsToFirstAggregateElement(classType->definition())) return false;

  auto arena = unit->arena();
  auto loc = expression->firstSourceLocation();
  ExpressionAST* initializer = ParenInitializerAST::create(
      arena, loc, make_list_node<ExpressionAST>(arena, expression), loc, {},
      ValueCategory::kPrValue, nullptr);
  (void)visitor.check.check_class_initializer(targetType, initializer, loc);
  expression = initializer;
  return true;
}

auto TypeChecker::Visitor::CheckStaticCast::convertsToFirstAggregateElement(
    ClassSymbol* classSymbol) -> bool {
  auto elements = traits.aggregate_elements(classSymbol);
  if (elements.empty()) return false;
  auto sequence = visitor.stdconv_.computeConversionSequence(
      expression, traits.aggregate_element_type(elements.front()));
  return sequence.form == ConversionSequenceForm::kStandard ||
         sequence.form == ConversionSequenceForm::kUserDefined;
}

auto TypeChecker::Visitor::CheckStaticCast::castsBetweenScalars() -> bool {
  if (traits.is_complex(sourceType) && traits.is_arithmetic(targetType) &&
      !traits.is_complex(targetType)) {
    visitor.emit_implicit_cast(expression, source, targetType,
                               ImplicitCastKind::kComplexToRealConversion);
    return true;
  }

  if (traits.is_scoped_enum(sourceType) &&
      (traits.is_integral(targetType) ||
       traits.is_floating_point(targetType))) {
    visitor.emit_implicit_cast(
        expression, source, targetType,
        traits.is_integral(targetType)
            ? ImplicitCastKind::kIntegralConversion
            : ImplicitCastKind::kFloatingIntegralConversion);
    return true;
  }

  if ((traits.is_integral(sourceType) || traits.is_enum(sourceType) ||
       traits.is_scoped_enum(sourceType)) &&
      (traits.is_enum(targetType) || traits.is_scoped_enum(targetType))) {
    visitor.emit_implicit_cast(expression, source, targetType,
                               ImplicitCastKind::kIntegralConversion);
    return true;
  }

  if (traits.is_floating_point(sourceType) &&
      (traits.is_enum(targetType) || traits.is_scoped_enum(targetType))) {
    visitor.emit_implicit_cast(expression, source, targetType,
                               ImplicitCastKind::kFloatingIntegralConversion);
    return true;
  }

  if (traits.is_floating_point(sourceType) &&
      traits.is_floating_point(targetType)) {
    visitor.emit_implicit_cast(expression, source, targetType,
                               ImplicitCastKind::kFloatingPointConversion);
    return true;
  }

  return false;
}

auto TypeChecker::Visitor::CheckStaticCast::castsPointerToDerived() -> bool {
  auto sourcePointer = unqualified_cast<PointerType>(sourceType);
  if (!sourcePointer) return false;

  auto targetPointer = unqualified_cast<PointerType>(targetType);
  if (!targetPointer) return false;

  auto sourceElement = traits.remove_cv(sourcePointer->elementType());
  auto targetElement = traits.remove_cv(targetPointer->elementType());
  auto sourceCv = cv_qualifiers(sourcePointer->elementType());
  auto targetCv = cv_qualifiers(targetPointer->elementType());

  if (traits.is_same(sourceElement, targetElement)) return false;
  if (!traits.is_base_of(sourceElement, targetElement)) return false;
  if (!allowsConstCast() && !is_at_least_as_cv_qualified(targetCv, sourceCv))
    return false;

  auto derivedClass = unqualified_cast<ClassType>(targetElement);
  auto baseClass = unqualified_cast<ClassType>(sourceElement);
  if (!derivedClass || !baseClass) return false;

  if (!visitor.requireValidBaseConversion(
          derivedClass->definition(), baseClass->definition(),
          BaseConversionKind::kBaseToDerived, expression->firstSourceLocation(),
          checkBaseAccess()))
    return true;

  visitor.emit_implicit_cast(expression, source, targetType,
                             ImplicitCastKind::kBaseToDerivedConversion);

  return true;
}

auto TypeChecker::Visitor::CheckStaticCast::castsVoidPointerToObject() -> bool {
  auto sourcePointer = unqualified_cast<PointerType>(sourceType);
  if (!sourcePointer) return false;
  if (!traits.is_void(traits.remove_cv(sourcePointer->elementType())))
    return false;

  auto targetPointer = unqualified_cast<PointerType>(targetType);
  if (!targetPointer) return false;
  if (!traits.is_object(traits.remove_cv(targetPointer->elementType())))
    return false;

  auto sourceCv = cv_qualifiers(sourcePointer->elementType());
  auto targetCv = cv_qualifiers(targetPointer->elementType());
  if (!is_at_least_as_cv_qualified(targetCv, sourceCv)) return false;

  visitor.emit_implicit_cast(expression, source, targetType,
                             ImplicitCastKind::kPointerConversion);

  return true;
}

auto TypeChecker::Visitor::CheckStaticCast::castsMemberPointer() -> bool {
  auto sourceMember = decomposeMemberPointer(sourceType);
  auto targetMember = decomposeMemberPointer(traits.remove_cv(targetType));
  if (!sourceMember || !targetMember) return false;
  if (traits.is_function(sourceMember.pointeeType) !=
      traits.is_function(targetMember.pointeeType))
    return false;

  if (traits.is_function(sourceMember.pointeeType)) {
    if (!traits.is_same(sourceMember.pointeeType, targetMember.pointeeType) &&
        !traits.is_reference_compatible(targetMember.pointeeType,
                                        sourceMember.pointeeType))
      return false;
  } else {
    auto sourcePtr =
        visitor.control()->getPointerType(sourceMember.pointeeType);
    auto targetPtr =
        visitor.control()->getPointerType(targetMember.pointeeType);
    if (!traits.is_qualification_convertible(sourcePtr, targetPtr) &&
        (!allowsConstCast() ||
         !visitor.are_similar_types(sourceMember.pointeeType,
                                    targetMember.pointeeType)))
      return false;
  }

  auto sourceClass = unqualified_cast<ClassType>(sourceMember.classType);
  auto targetClass = unqualified_cast<ClassType>(targetMember.classType);
  if (!sourceClass || !targetClass) return false;
  if (traits.is_same(sourceClass, targetClass)) return false;

  ClassSymbol* derived = nullptr;
  ClassSymbol* base = nullptr;
  if (traits.is_base_of(targetClass, sourceClass)) {
    derived = sourceClass->definition();
    base = targetClass->definition();
  } else if (traits.is_base_of(sourceClass, targetClass)) {
    derived = targetClass->definition();
    base = sourceClass->definition();
  } else {
    return false;
  }

  if (!visitor.requireValidBaseConversion(
          derived, base, BaseConversionKind::kPointerToMember,
          expression->firstSourceLocation(), checkBaseAccess()))
    return true;

  visitor.emit_implicit_cast(expression, source, targetType,
                             ImplicitCastKind::kPointerToMemberConversion);

  return true;
}

auto TypeChecker::Visitor::binds_reference(ExpressionAST*& expression,
                                           const Type* targetType,
                                           ValueCategory targetVC,
                                           StaticCastMode mode) -> bool {
  if (targetVC != ValueCategory::kLValue && targetVC != ValueCategory::kXValue)
    return false;

  auto referenceType = targetVC == ValueCategory::kLValue
                           ? control()->getLvalueReferenceType(targetType)
                           : static_cast<const Type*>(
                                 control()->getRvalueReferenceType(targetType));

  const bool prevCheckBaseAccess = stdconv_.checkBaseAccess();
  if (mode == StaticCastMode::kCStyle) stdconv_.setCheckBaseAccess(false);
  auto restoreBaseAccess = [&] {
    stdconv_.setCheckBaseAccess(prevCheckBaseAccess);
  };

  auto binding = stdconv_.referenceBinding(
      referenceType, expression->type, expression->valueCategory,
      StandardConversion::nonAddressableDesignation(expression));
  if (!binding) {
    auto converted = expression;
    const bool ok = implicit_conversion(
        converted, referenceType, InitializationKind::kCopyInitialization);
    restoreBaseAccess();
    if (!ok) return false;
    expression = converted;
    return true;
  }

  if (!*binding || !binding->binding.bindsToTemporary()) {
    restoreBaseAccess();
    return false;
  }

  auto materialized = expression;
  stdconv_.setAccessingScope(scope());
  stdconv_.applyConversionSequence(*binding, materialized);
  stdconv_.checkTemporaryObject(materialized);
  restoreBaseAccess();
  expression = materialized;
  return true;
}

auto TypeChecker::Visitor::check_static_cast_to_derived_ref(
    ExpressionAST*& expression, const Type* targetType, ValueCategory targetVC,
    StaticCastMode mode) -> bool {
  if (!is_glvalue(expression)) return false;

  if (targetVC == ValueCategory::kLValue && !is_lvalue(expression))
    return false;

  auto sourceType = expression->type;
  auto srcCV = cv_qualifiers(sourceType);
  sourceType = traits.remove_cv(sourceType);

  auto tgtCV = cv_qualifiers(targetType);
  auto tgtBase = traits.remove_cv(targetType);

  if (mode != StaticCastMode::kCStyle &&
      !is_at_least_as_cv_qualified(tgtCV, srcCV))
    return false;

  if (traits.is_same(sourceType, tgtBase)) return false;
  if (!traits.is_base_of(sourceType, tgtBase)) return false;

  auto derivedClass = unqualified_cast<ClassType>(tgtBase);
  auto baseClass = unqualified_cast<ClassType>(sourceType);
  if (!derivedClass || !baseClass) return false;
  if (!requireValidBaseConversion(
          derivedClass->definition(), baseClass->definition(),
          BaseConversionKind::kBaseToDerived, expression->firstSourceLocation(),
          mode != StaticCastMode::kCStyle))
    return true;

  (void)stdconv_.convertToDerivedClass(expression, targetType);

  return true;
}

auto TypeChecker::Visitor::check_dynamic_cast(ExpressionAST*& expression,
                                              const Type* targetType,
                                              ValueCategory targetVC) -> bool {
  if (!expression || !expression->type || !targetType) return false;
  if (changesAddressSpace(traits, expression->type, targetType, targetVC))
    return false;

  const Type* targetObjectType = nullptr;

  if (targetVC == ValueCategory::kPrValue) {
    auto targetPointer =
        unqualified_cast<PointerType>(traits.remove_cv(targetType));
    if (!targetPointer) return false;
    targetObjectType = targetPointer->elementType();
    if (!traits.is_void(traits.remove_cv(targetObjectType)) &&
        !unqualified_cast<ClassType>(targetObjectType))
      return false;
    stdconv_.prepareOperand(expression);
  } else {
    targetObjectType = targetType;
    if (!unqualified_cast<ClassType>(targetObjectType)) return false;
    if (!is_glvalue(expression)) return false;
    if (targetVC == ValueCategory::kLValue && !is_lvalue(expression))
      return false;
  }

  const Type* sourceObjectType = expression->type;

  if (targetVC == ValueCategory::kPrValue) {
    auto sourcePointer =
        unqualified_cast<PointerType>(traits.remove_cv(sourceObjectType));
    if (!sourcePointer) return false;
    sourceObjectType = sourcePointer->elementType();
  }

  auto sourceClass = unqualified_cast<ClassType>(sourceObjectType);
  if (!sourceClass) return false;

  if (casts_away_constness(sourceObjectType, targetObjectType)) return false;

  for (auto objectType : {targetObjectType, sourceObjectType}) {
    auto classType = unqualified_cast<ClassType>(objectType);
    if (!classType || traits.require_complete_class(classType)) continue;
    error(expression->firstSourceLocation(),
          std::format(
              "'{}' is an incomplete class type",
              to_diag_string(classType, "", check.diagnosticPrintOptions())));
    return true;
  }

  if (auto targetClass = unqualified_cast<ClassType>(targetObjectType)) {
    auto target = traits.remove_cv(targetClass);
    auto source = traits.remove_cv(sourceClass);

    if (traits.is_same(target, source))
      return check_static_cast(expression, targetType, targetVC);

    if (traits.is_base_of(target, source)) {
      auto sourceDefinition = type_cast<ClassType>(source)->definition();
      auto targetDefinition = type_cast<ClassType>(target)->definition();
      if (!requireValidBaseConversion(sourceDefinition, targetDefinition,
                                      BaseConversionKind::kDerivedToBase,
                                      expression->firstSourceLocation()))
        return true;
      return check_static_cast(expression, targetType, targetVC);
    }
  }

  if (!traits.is_polymorphic(sourceClass)) {
    error(expression->firstSourceLocation(),
          std::format(
              "'{}' is not a polymorphic class type",
              to_diag_string(sourceClass, "", check.diagnosticPrintOptions())));
    return true;
  }

  if (!traits.is_void(traits.remove_cv(targetObjectType)))
    (void)requireRuntimeTypeInformation(expression->firstSourceLocation(),
                                        "dynamic_cast");

  return true;
}

auto TypeChecker::Visitor::requireRuntimeTypeInformation(
    SourceLocation location, std::string_view construct) -> bool {
  if (check.unit_->config().rttiEnabled) return true;
  error(location,
        std::format("{} requires run-time type information", construct));
  return false;
}

auto TypeChecker::Visitor::requireValidBaseConversion(
    ClassSymbol* derived, ClassSymbol* base, BaseConversionKind kind,
    SourceLocation location, bool checkAccess) -> bool {
  if (!derived || !base) return false;
  derived = derived->resolvedDefinition();
  base = base->resolvedDefinition();

  if (!checkBaseClassConversion(check.unit_, scope(), derived, base, location,
                                checkAccess))
    return false;

  if (kind == BaseConversionKind::kDerivedToBase) return true;

  if (derived->baseSubobjectInfo(base).nonVirtualSubobjectCount == 0) {
    error(location,
          std::format(
              "'{}' is a virtual base class of '{}'",
              to_diag_string(base->type(), "", check.diagnosticPrintOptions()),
              to_diag_string(derived->type(), "",
                             check.diagnosticPrintOptions())));
    return false;
  }

  return true;
}

auto TypeChecker::Visitor::requireCompleteTypeidOperand(const Type* type,
                                                        SourceLocation loc)
    -> bool {
  auto objectType = traits.remove_cv(traits.remove_reference(type));
  if (is_dependent_type(objectType)) return true;
  auto classType = unqualified_cast<ClassType>(objectType);
  if (!classType || traits.require_complete_class(classType)) return true;

  error(loc, std::format("'{}' is an incomplete class type",
                         to_diag_string(classType, "",
                                        check.diagnosticPrintOptions())));
  return false;
}

auto TypeChecker::Visitor::check_const_cast(ExpressionAST*& expression,
                                            const Type* targetType,
                                            ValueCategory targetVC) -> bool {
  if (!targetType) return false;

  const auto decaysOperand = targetVC == ValueCategory::kPrValue;

  auto sourceType = expression->type;
  if (decaysOperand) sourceType = traits.decay(sourceType);

  const Type* T1 = nullptr;
  const Type* T2 = nullptr;
  bool prepareOperand = false;

  if (auto targetPtr = unqualified_cast<PointerType>(targetType);
      targetPtr && decaysOperand) {
    auto sourcePtr = unqualified_cast<PointerType>(sourceType);
    if (!sourcePtr) return false;

    prepareOperand = true;

    T1 = sourcePtr->elementType();
    T2 = targetPtr->elementType();
  } else if (auto targetPtrm =
                 unqualified_cast<MemberObjectPointerType>(targetType);
             targetPtrm && decaysOperand) {
    auto sourcePtrm = unqualified_cast<MemberObjectPointerType>(sourceType);
    if (!sourcePtrm) return false;

    if (!traits.is_same(sourcePtrm->classType(), targetPtrm->classType()))
      return false;

    prepareOperand = true;

    T1 = sourcePtrm->elementType();
    T2 = targetPtrm->elementType();
  } else if (targetVC == ValueCategory::kLValue) {
    if (!is_lvalue(expression)) return false;
    T1 = sourceType;
    T2 = targetType;
  } else if (targetVC == ValueCategory::kXValue) {
    if (is_glvalue(expression)) {
      T1 = sourceType;
      T2 = targetType;
    } else if (is_prvalue(expression) &&
               (traits.is_class_or_union(sourceType) ||
                traits.is_array(sourceType))) {
      (void)stdconv_.temporaryMaterialization(expression);
      T1 = expression->type;
      T2 = targetType;
    } else {
      return false;
    }
  } else {
    return false;
  }

  if (!T1 || !T2) return false;

  if (traits.is_function(T1) || traits.is_function(T2)) return false;

  if (!are_similar_types(T1, T2)) return false;

  if (control()->memoryLayout()->deviceProfile() ==
          DeviceProfile::kVulkan11F32 &&
      address_space(T1) == kDeviceAddressSpace && traits.is_const(T1) &&
      !traits.is_const(T2))
    error(expression->firstSourceLocation(),
          "the device profile does not permit removing const from a storage "
          "resource");

  if (prepareOperand) stdconv_.prepareOperand(expression);

  return true;
}

auto TypeChecker::Visitor::are_similar_types(const Type* T1, const Type* T2)
    -> bool {
  const Type* curr1 = T1;
  const Type* curr2 = T2;

  while (true) {
    if (address_space(curr1) != address_space(curr2)) return false;
    if (traits.is_same(traits.remove_cv(curr1), traits.remove_cv(curr2))) {
      return true;
    }

    auto u1 = traits.remove_cv(curr1);
    auto u2 = traits.remove_cv(curr2);

    if (auto p1 = unqualified_cast<PointerType>(u1)) {
      if (auto p2 = unqualified_cast<PointerType>(u2)) {
        curr1 = p1->elementType();
        curr2 = p2->elementType();
        continue;
      }
    }

    if (auto m1 = type_cast<MemberObjectPointerType>(u1)) {
      if (auto m2 = type_cast<MemberObjectPointerType>(u2)) {
        if (!traits.is_same(m1->classType(), m2->classType())) return false;
        curr1 = m1->elementType();
        curr2 = m2->elementType();
        continue;
      }
    }

    return false;
  }
}

auto TypeChecker::Visitor::check_reinterpret_cast(ExpressionAST*& expression,
                                                  const Type* targetType,
                                                  ValueCategory targetVC)
    -> bool {
  return reinterpret_cast_conversion(expression, targetType, targetVC,
                                     /*castsAwayConstness=*/false);
}

auto TypeChecker::Visitor::reinterpret_cast_conversion(
    ExpressionAST*& expression, const Type* targetType, ValueCategory targetVC,
    bool castsAwayConstness) -> bool {
  if (!expression || !expression->type) return false;
  if (changesAddressSpace(traits, expression->type, targetType, targetVC))
    return false;

  auto sourceType = expression->type;

  if (targetVC == ValueCategory::kLValue ||
      targetVC == ValueCategory::kXValue) {
    if (!is_glvalue(expression)) return false;
    if ((traits.is_object(traits.remove_cv(sourceType)) &&
         traits.is_object(traits.remove_cv(targetType))) ||
        (traits.is_function(sourceType) && traits.is_function(targetType))) {
      if (castsAwayConstness) return true;
      return !casts_away_constness(sourceType, targetType);
    }
    return false;
  }

  stdconv_.prepareOperand(expression);
  sourceType = expression->type;

  if (traits.is_same(traits.remove_cv(sourceType),
                     traits.remove_cv(targetType)))
    return true;

  auto isPointer = [this](const Type* type) {
    return traits.is_pointer(type) || traits.is_block_pointer(type);
  };

  auto holdsPointerValues = [this, sourceType](const Type* type) {
    if (isC()) return true;
    auto memoryLayout = control()->memoryLayout();
    return memoryLayout->sizeOf(type) >= memoryLayout->sizeOf(sourceType);
  };

  if (isPointer(sourceType) && traits.is_integral(targetType)) {
    if (!holdsPointerValues(targetType)) return false;
    emit_implicit_cast(expression, expression, targetType,
                       ImplicitCastKind::kIntegralConversion);
    return true;
  }

  if ((traits.is_integral(sourceType) || traits.is_enum(sourceType) ||
       traits.is_scoped_enum(sourceType)) &&
      isPointer(targetType)) {
    emit_implicit_cast(expression, expression, targetType,
                       ImplicitCastKind::kPointerConversion);
    return true;
  }

  if (isPointer(sourceType) && isPointer(targetType)) {
    auto srcPtr = unqualified_cast<PointerType>(sourceType);
    auto tgtPtr = unqualified_cast<PointerType>(targetType);
    if (!castsAwayConstness && srcPtr && tgtPtr &&
        casts_away_constness(srcPtr->elementType(), tgtPtr->elementType()))
      return false;
    if (!traits.is_same(traits.remove_cv(sourceType),
                        traits.remove_cv(targetType)))
      emit_implicit_cast(expression, expression, targetType,
                         ImplicitCastKind::kPointerConversion);
    return true;
  }

  if (traits.is_member_pointer(sourceType) &&
      traits.is_member_pointer(targetType)) {
    return true;
  }

  if (traits.is_null_pointer(sourceType) && traits.is_integral(targetType))
    return holdsPointerValues(targetType);

  if (traits.is_vector(sourceType) && traits.is_vector(targetType)) {
    const auto width = traits.vector_width_in_bytes(sourceType);
    if (!width || width != traits.vector_width_in_bytes(targetType))
      return false;
    emit_implicit_cast(expression, expression, targetType,
                       ImplicitCastKind::kVectorConversion);
    return true;
  }

  return false;
}

auto TypeChecker::Visitor::casts_away_constness(const Type* sourceType,
                                                const Type* targetType)
    -> bool {
  auto srcCV = cv_qualifiers(sourceType);
  auto tgtCV = cv_qualifiers(targetType);

  if (!is_at_least_as_cv_qualified(tgtCV, srcCV)) return true;

  auto srcPtr = unqualified_cast<PointerType>(traits.remove_cv(sourceType));
  auto tgtPtr = unqualified_cast<PointerType>(traits.remove_cv(targetType));
  if (srcPtr && tgtPtr) {
    return casts_away_constness(srcPtr->elementType(), tgtPtr->elementType());
  }

  return false;
}

auto TypeChecker::Visitor::check_cast_to_derived(ExpressionAST* expression,
                                                 const Type* targetType)
    -> bool {
  return check_static_cast_to_derived_ref(expression, targetType,
                                          ValueCategory::kLValue);
}

auto TypeChecker::Visitor::resolveOffsetofDesignator(
    DesignatorAST* designator, const Type*& designatedType) -> bool {
  if (auto dot = ast_cast<DotDesignatorAST>(designator)) {
    if (!dot->identifier) return false;

    auto classType = type_cast<ClassType>(traits.remove_cvref(designatedType));
    if (!classType) {
      error(designator->firstSourceLocation(),
            std::format("expected a class or union type, but got '{}'",
                        to_diag_string(designatedType, "",
                                       check.diagnosticPrintOptions())));
      return false;
    }

    auto classSymbol = classType->symbol();
    traits.require_complete_class(classSymbol);
    classSymbol = classSymbol->resolvedDefinition();

    auto field =
        symbol_cast<FieldSymbol>(qualifiedLookup(classSymbol, dot->identifier));
    if (!field) {
      error(dot->firstSourceLocation(),
            std::format("no member named '{}' in class '{}'",
                        dot->identifier->name(),
                        to_diag_string(classSymbol->name())));
      return false;
    }

    dot->symbol = field;
    designatedType = field->type();
    return true;
  }

  if (auto subscript = ast_cast<SubscriptDesignatorAST>(designator)) {
    if (!traits.is_array(designatedType)) {
      error(subscript->firstSourceLocation(),
            std::format("cannot subscript a member of type '{}'",
                        to_diag_string(designatedType, "",
                                       check.diagnosticPrintOptions())));
      return false;
    }

    designatedType = traits.remove_extent(designatedType);
    return true;
  }

  return false;
}

void TypeChecker::Visitor::operator()(BuiltinOffsetofExpressionAST* ast) {
  ast->type = control()->getSizeType();
  if (isDependent(check.unit_, ast->typeId)) return;

  auto classType =
      ast->typeId ? unqualified_cast<ClassType>(ast->typeId->type) : nullptr;

  if (!classType) {
    error(ast->firstSourceLocation(), "expected a type");
    return;
  }

  if (!ast->identifier) {
    return;
  }

  auto symbol = classType->symbol();
  traits.require_complete_class(symbol);
  symbol = symbol->resolvedDefinition();
  auto member = qualifiedLookup(symbol, ast->identifier);

  auto field = symbol_cast<FieldSymbol>(member);
  if (!field) {
    error(ast->firstSourceLocation(),
          std::format("no member named '{}'", ast->identifier->name()));
    return;
  }

  auto designatedType = field->type();
  for (auto designator : ListView{ast->designatorList}) {
    if (!resolveOffsetofDesignator(designator, designatedType)) break;
  }

  ast->symbol = field;
}

void TypeChecker::Visitor::operator()(BuiltinBitCastExpressionAST* ast) {
  if (!ast->typeId || !ast->typeId->type) {
    error(ast->firstSourceLocation(), "expected a type");
    return;
  }

  if (!ast->expression || !ast->expression->type) return;

  auto targetType = traits.remove_cv(ast->typeId->type);
  auto sourceType = traits.remove_cv(ast->expression->type);

  if (is_dependent_type(targetType) || is_dependent_type(sourceType)) {
    ast->type = ast->typeId->type;
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  if (traits.is_reference(targetType) || traits.is_reference(sourceType)) {
    error(ast->firstSourceLocation(),
          "__builtin_bit_cast does not support reference types");
    return;
  }

  auto sourceSize = control()->memoryLayout()->sizeOf(sourceType);
  auto targetSize = control()->memoryLayout()->sizeOf(targetType);
  if (!sourceSize || !targetSize || *sourceSize != *targetSize) {
    error(ast->firstSourceLocation(),
          "__builtin_bit_cast requires source and destination to have the same "
          "size");
    return;
  }

  ast->type = ast->typeId->type;
  ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(BuiltinConvertVectorExpressionAST* ast) {
  if (!ast->typeId || !ast->typeId->type) {
    error(ast->firstSourceLocation(), "expected a type");
    return;
  }

  if (!ast->expression || !ast->expression->type) return;

  stdconv_.prepareOperand(ast->expression);

  auto targetType = ast->typeId->type;
  auto sourceType = ast->expression->type;

  if (is_dependent_type(targetType) || is_dependent_type(sourceType)) {
    ast->type = targetType;
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  auto source = unqualified_cast<VectorType>(sourceType);
  if (!source) {
    error(ast->expression->firstSourceLocation(),
          std::format(
              "the operand of '__builtin_convertvector' must be a "
              "vector (was '{}')",
              to_diag_string(sourceType, "", check.diagnosticPrintOptions())));
    return;
  }

  auto target = unqualified_cast<VectorType>(targetType);
  if (!target) {
    error(ast->typeId->firstSourceLocation(),
          std::format(
              "the target of '__builtin_convertvector' must be a "
              "vector type (was '{}')",
              to_diag_string(targetType, "", check.diagnosticPrintOptions())));
    return;
  }

  if (source->elementCount() != target->elementCount()) {
    error(ast->firstSourceLocation(),
          std::format(
              "'__builtin_convertvector' requires vectors with the "
              "same number of elements ('{}' and '{}')",
              to_diag_string(sourceType, "", check.diagnosticPrintOptions()),
              to_diag_string(targetType, "", check.diagnosticPrintOptions())));
    return;
  }

  ast->type = targetType;
  ast->valueCategory = ValueCategory::kPrValue;
}

auto TypeChecker::Visitor::checkBuiltinVectorReduce(CallExpressionAST* ast)
    -> bool {
  auto idExpression = ast_cast<IdExpressionAST>(ast->baseExpression);
  const std::string_view name =
      Token::spell(resolveBuiltinFunctionKind(idExpression));

  auto argument = ast->expressionList;

  if (!argument || argument->next) {
    error(ast->firstSourceLocation(),
          std::format("'{}' takes exactly one argument", name));
    return true;
  }

  if (!argument->value || !argument->value->type) return false;

  stdconv_.prepareOperand(argument->value);

  if (is_dependent_type(argument->value->type)) {
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kPrValue;
    return true;
  }

  auto vector = unqualified_cast<VectorType>(argument->value->type);

  if (!vector || !traits.is_integral(vector->elementType())) {
    error(argument->value->firstSourceLocation(),
          std::format("the operand of '{}' must be a vector of integers (was "
                      "'{}')",
                      name,
                      to_diag_string(argument->value->type, "",
                                     check.diagnosticPrintOptions())));
    return true;
  }

  ast->type = traits.remove_cv(vector->elementType());
  ast->valueCategory = ValueCategory::kPrValue;
  return true;
}

auto TypeChecker::Visitor::shuffleVectorResultType(const VectorType* source,
                                                   std::size_t elementCount)
    -> const Type* {
  if (elementCount == source->elementCount()) return source;
  auto kind = source->vectorKind() == VectorKind::kExt ? VectorKind::kExt
                                                       : VectorKind::kGnu;
  return control()->getVectorType(traits.remove_cv(source->elementType()),
                                  elementCount, kind);
}

auto TypeChecker::Visitor::checkBuiltinShuffleVector(CallExpressionAST* ast)
    -> bool {
  constexpr std::string_view name = "__builtin_shufflevector";
  ast->valueCategory = ValueCategory::kPrValue;

  std::vector<ExpressionAST**> arguments;
  for (auto node = ast->expressionList; node; node = node->next)
    arguments.push_back(&node->value);

  if (arguments.size() < 2) {
    error(ast->firstSourceLocation(),
          std::format("'{}' requires at least two arguments", name));
    return true;
  }

  for (auto argument : arguments) {
    if (!*argument || !(*argument)->type) return true;
    if (isDependent(check.unit_, *argument)) {
      ast->type = dependent_type();
      return true;
    }
  }

  auto& first = *arguments[0];
  auto& second = *arguments[1];
  stdconv_.prepareOperand(first);
  stdconv_.prepareOperand(second);

  auto source = unqualified_cast<VectorType>(first->type);
  if (!source || !unqualified_cast<VectorType>(second->type)) {
    error(first->firstSourceLocation(),
          std::format("the first two arguments to '{}' must be vectors", name));
    return true;
  }

  if (!traits.is_same(traits.remove_cv(first->type),
                      traits.remove_cv(second->type))) {
    error(first->firstSourceLocation(),
          std::format("the first two arguments to '{}' must have the same "
                      "type",
                      name));
    return true;
  }

  if (arguments.size() == 2) {
    if (!traits.is_integral(source->elementType())) {
      error(second->firstSourceLocation(),
            std::format("the mask of '{}' must be a vector of integers", name));
      return true;
    }
    ast->type = traits.remove_cv(first->type);
    return true;
  }

  const auto lanes = static_cast<std::intmax_t>(2 * source->elementCount());
  for (auto argument : arguments | std::views::drop(2)) {
    auto& index = *argument;
    auto loc = index->firstSourceLocation();
    auto value = foldIntegerConstant(index);
    if (!value) {
      error(loc, std::format("an index of '{}' must be an integral constant "
                             "expression",
                             name));
      return true;
    }
    if (*value >= -1 && *value < lanes) continue;
    error(loc, std::format("index {} of '{}' is outside the range [-1, {}]",
                           *value, name, lanes - 1));
    return true;
  }

  ast->type = shuffleVectorResultType(source, arguments.size() - 2);
  return true;
}

auto TypeChecker::Visitor::comparison_category_type(SourceLocation loc,
                                                    WellKnownName name)
    -> const Type* {
  auto categorySymbol = lookupStandardLibraryType(check.unit_, name);

  const ClassType* categoryType = nullptr;
  if (categorySymbol)
    categoryType = unqualified_cast<ClassType>(categorySymbol->type());

  if (!categoryType) {
    error(loc, "you need to include <compare> before using the '<=>' operator");
    return nullptr;
  }

  return categoryType;
}

void TypeChecker::Visitor::set_three_way_comparison_results(
    ThreeWayComparisonExpressionAST* ast, WellKnownName equalName,
    WellKnownName unorderedName) {
  auto categoryType = unqualified_cast<ClassType>(ast->type);
  if (!categoryType) return;

  auto categoryClass = categoryType->definition();
  auto categoryValue = [&](WellKnownName valueName) -> Symbol* {
    return qualifiedLookup(categoryClass, control()->getIdentifier(valueName));
  };

  ast->lessResult = categoryValue(WellKnownName::T_LESS);
  ast->equalResult = categoryValue(equalName);
  ast->greaterResult = categoryValue(WellKnownName::T_GREATER);
  if (unorderedName != WellKnownName::T_NONE)
    ast->unorderedResult = categoryValue(unorderedName);

  bool hasOrderedValues = ast->lessResult != nullptr;
  if (!ast->equalResult) hasOrderedValues = false;
  if (!ast->greaterResult) hasOrderedValues = false;

  bool hasUnorderedValue = unorderedName == WellKnownName::T_NONE;
  if (ast->unorderedResult) hasUnorderedValue = true;
  bool hasAllValues = hasOrderedValues;
  if (!hasUnorderedValue) hasAllValues = false;
  if (!hasAllValues) {
    error(ast->comparison->opLoc,
          "you need to include <compare> before using the '<=>' operator");
  }
}

void TypeChecker::Visitor::check_three_way_comparison(
    BinaryExpressionAST* ast) {
  ast->valueCategory = ValueCategory::kPrValue;

  auto rejectOperands = [&, left = ast->leftExpression->type,
                         right = ast->rightExpression->type] {
    error(
        ast->firstSourceLocation(),
        std::format("invalid operands to binary expression ('{}' and '{}')",
                    to_diag_string(left, "", check.diagnosticPrintOptions()),
                    to_diag_string(right, "", check.diagnosticPrintOptions())));
  };

  const auto mixesBool =
      traits.is_bool(traits.remove_cv(ast->leftExpression->type)) !=
      traits.is_bool(traits.remove_cv(ast->rightExpression->type));
  if (mixesBool) return rejectOperands();

  if (!prepare_comparison_operands(ast)) return;

  auto leftType = traits.remove_cvref(ast->leftExpression->type);
  auto rightType = traits.remove_cvref(ast->rightExpression->type);

  if (traits.is_object_pointer(leftType) &&
      traits.is_object_pointer(rightType)) {
    auto compositeType = stdconv_.compositePointerType(ast->leftExpression,
                                                       ast->rightExpression);
    if (compositeType) {
      (void)implicit_conversion(ast->leftExpression, compositeType);
      (void)implicit_conversion(ast->rightExpression, compositeType);
      ast->type = comparison_category_type(ast->opLoc,
                                           WellKnownName::T_STRONG_ORDERING);
      return;
    }
  }

  if (traits.is_scoped_enum(leftType) && traits.is_same(leftType, rightType)) {
    ast->type =
        comparison_category_type(ast->opLoc, WellKnownName::T_STRONG_ORDERING);
    return;
  }

  ExpressionAST* operands[] = {ast->leftExpression, ast->rightExpression};
  auto commonType = stdconv_.usualArithmeticConversion(ast->leftExpression,
                                                       ast->rightExpression);

  if (!commonType) return rejectOperands();

  for (auto operand : operands) {
    while (auto cast = ast_cast<ImplicitCastExpressionAST>(operand)) {
      if (cast->conversionFunction) break;
      operand = cast->expression;
    }
    if (traits.is_floating_point(commonType) &&
        traits.is_integral_or_unscoped_enum(operand->type))
      continue;
    if (!traits.is_narrowing_list_element(operand, commonType)) continue;
    error(operand->firstSourceLocation(),
          std::format(
              "operand of '<=>' of type '{}' cannot be narrowed to "
              "type '{}'",
              to_diag_string(operand->type, "", check.diagnosticPrintOptions()),
              to_diag_string(commonType, "", check.diagnosticPrintOptions())));
    return;
  }

  if (traits.is_floating_point(commonType)) {
    ast->type =
        comparison_category_type(ast->opLoc, WellKnownName::T_PARTIAL_ORDERING);
    return;
  }

  ast->type =
      comparison_category_type(ast->opLoc, WellKnownName::T_STRONG_ORDERING);
}

auto TypeChecker::Visitor::type_info_type(SourceLocation loc) -> const Type* {
  auto typeInfoSymbol =
      lookupStandardLibraryType(check.unit_, WellKnownName::T_TYPE_INFO);

  const Type* typeInfoType = nullptr;
  if (typeInfoSymbol) {
    typeInfoType = unqualified_cast<ClassType>(typeInfoSymbol->type());
  }

  if (!typeInfoType) {
    error(loc,
          "you need to include <typeinfo> before using the 'typeid' operator");
    return nullptr;
  }

  return traits.add_const(typeInfoType);
}

void TypeChecker::Visitor::operator()(TypeidExpressionAST* ast) {
  if (!ast->expression) {
    error(ast->firstSourceLocation(), "expected an expression");
    return;
  }

  if (!ast->expression->type) return;
  if (!stdconv_.bindDesignatedFunction(ast->expression)) return;
  stdconv_.checkTemporaryObject(ast->expression);

  if (!requireRuntimeTypeInformation(ast->firstSourceLocation(), "typeid"))
    return;

  if (!requireCompleteTypeidOperand(ast->expression->type,
                                    ast->expression->firstSourceLocation()))
    return;

  if (auto typeInfoType = type_info_type(ast->firstSourceLocation())) {
    ast->type = typeInfoType;
    ast->valueCategory = ValueCategory::kLValue;
  }
}

void TypeChecker::Visitor::operator()(TypeidOfTypeExpressionAST* ast) {
  if (!ast->typeId || !ast->typeId->type) {
    error(ast->firstSourceLocation(), "expected a type");
    return;
  }

  if (!requireRuntimeTypeInformation(ast->firstSourceLocation(), "typeid"))
    return;

  if (!requireCompleteTypeidOperand(ast->typeId->type,
                                    ast->typeId->firstSourceLocation()))
    return;

  if (auto typeInfoType = type_info_type(ast->firstSourceLocation())) {
    ast->type = typeInfoType;
    ast->valueCategory = ValueCategory::kLValue;
  }
}

void TypeChecker::Visitor::operator()(SpliceExpressionAST* ast) {
  if (!ast->splicer) {
    error(ast->firstSourceLocation(), "expected a splicer");
    return;
  }

  if (!ast->splicer->expression) {
    error(ast->firstSourceLocation(), "expected an expression");
    return;
  }

  if (!ast->splicer->expression->type) return;

  if (ast->splice.expression) {
    ast->type = ast->splice.expression->type;
    ast->valueCategory = ast->splice.expression->valueCategory;
    return;
  }
  if (isDependent(check.unit_, ast->splicer->expression)) {
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }
  auto meta = splicedMeta(ast->splicer);
  if (!meta) {
    error(ast->firstSourceLocation(),
          "splicer must designate a constant reflection");
    return;
  }
  ast->splice.expression = splicedConstruct(*meta);
  if (!ast->splice.expression || !ast->splice.expression->type) {
    error(ast->firstSourceLocation(),
          "reflection cannot be spliced as an expression");
    return;
  }
  ast->type = ast->splice.expression->type;
  ast->valueCategory = ast->splice.expression->valueCategory;
  if (use_named_entity(ast->splice.expression, ast->firstSourceLocation()))
    ast->type = nullptr;
}

auto TypeChecker::Visitor::splicedConstruct(const Meta& meta)
    -> ExpressionAST* {
  auto arena = check.unit_->arena();
  if (auto value = std::get_if<Meta::ConstExpr>(&meta.value))
    return ConstExpressionAST::create(
        arena, nullptr, arena->make<ConstValue>(value->value), false,
        ConstantEvaluationKind::kNone, nullptr, ValueCategory::kPrValue,
        value->type);
  if (auto object = std::get_if<std::shared_ptr<ConstAddress>>(&meta.value)) {
    if (!*object) return nullptr;
    return ConstExpressionAST::create(
        arena, nullptr, arena->make<ConstValue>(*object), false,
        ConstantEvaluationKind::kNone, nullptr, ValueCategory::kLValue,
        (*object)->objectType(traits));
  }
  auto entity = std::get_if<const Symbol*>(&meta.value);
  if (!entity || !*entity) return nullptr;
  auto symbol = const_cast<Symbol*>(*entity);
  if (!visit(SpliceableEntity{traits}, symbol)) return nullptr;
  if (check.unit_->isPotentiallyEvaluated() &&
      traits.has_intervening_lambda_scope(symbol, check.scope_))
    return nullptr;
  auto id = IdExpressionAST::create(arena);
  id->symbol = symbol;
  setNamedSymbolResult(id, symbol);
  return id;
}

auto TypeChecker::Visitor::splicedMeta(SplicerAST* splicer)
    -> std::shared_ptr<Meta> {
  if (!splicer || !splicer->expression) return nullptr;
  if (is_dependent_type(splicer->expression->type)) return nullptr;

  auto interp = ASTInterpreter{check.unit_, check.scope_};
  auto value = interp.evaluate(splicer->expression);
  if (!value.has_value()) return nullptr;

  auto metaPtr = std::get_if<std::shared_ptr<Meta>>(&*value);
  if (!metaPtr) return nullptr;

  return *metaPtr;
}

auto TypeChecker::Visitor::splicedSymbol(SplicerAST* splicer) -> Symbol* {
  auto meta = splicedMeta(splicer);
  if (!meta) return nullptr;

  auto symbol = std::get_if<const Symbol*>(&meta->value);
  if (!symbol) return nullptr;

  return const_cast<Symbol*>(*symbol);
}

void TypeChecker::Visitor::operator()(GlobalScopeReflectExpressionAST* ast) {
  Reflection{check.unit_}.check(ast);
  check.deferImmediateConstantExpression(ast);
}

void TypeChecker::Visitor::operator()(NamespaceReflectExpressionAST* ast) {
  Reflection{check.unit_}.check(ast);
  check.deferImmediateConstantExpression(ast);
}

void TypeChecker::Visitor::operator()(TypeIdReflectExpressionAST* ast) {
  Reflection{check.unit_}.check(ast);
  check.deferImmediateConstantExpression(ast);
}

void TypeChecker::Visitor::operator()(ReflectExpressionAST* ast) {
  Reflection{check.unit_}.check(ast);
  if (auto id = ast_cast<IdExpressionAST>(ast->expression);
      id && traits.has_intervening_lambda_scope(id->symbol, check.scope_))
    error(ast->firstSourceLocation(),
          "reflection names a local entity across a lambda scope");
  check.deferImmediateConstantExpression(ast);
}

void TypeChecker::Visitor::operator()(LabelAddressExpressionAST* ast) {
  if (!ast->identifier) {
    error(ast->firstSourceLocation(), "expected a label identifier");
    return;
  }

  ast->type = control()->getPointerType(control()->getVoidType());
  ast->valueCategory = ValueCategory::kPrValue;
}

auto TypeChecker::Visitor::check_addressable_storage(ExpressionAST* expression,
                                                     SourceLocation loc)
    -> bool {
  switch (StandardConversion::nonAddressableDesignation(expression)) {
    case NonAddressableDesignation::kNone:
      return true;
    case NonAddressableDesignation::kBitField:
      error(loc, "cannot take the address of a bit-field");
      return false;
    case NonAddressableDesignation::kVectorElement:
      error(loc, "cannot take the address of a vector element");
      return false;
  }
  return true;
}

auto TypeChecker::Visitor::check_function_address(ExpressionAST* expression,
                                                  SourceLocation loc) -> bool {
  if (auto function = designatedFunction(base_symbol(expression));
      function &&
      Reflection::isScopeQuery(Reflection{check.unit_}.builtin(function))) {
    error(loc, "reflection scope query is not an addressable function");
    check.unit_->dischargeImmediateEscalations(
        expression->firstSourceLocation(), expression->lastSourceLocation());
    return false;
  }
  if (auto function = designatedFunction(base_symbol(expression));
      function && !hasConstantTrueEnableIfConditions(check.unit_, function)) {
    error(loc,
          "cannot take the address of a function whose enable_if conditions "
          "are not constant true");
    return false;
  }
  return true;
}

void TypeChecker::Visitor::check_address_of(UnaryExpressionAST* ast) {
  if (!ast->expression->type) return;
  if (!check_function_address(ast->expression, ast->opLoc)) return;

  if (!is_lvalue(ast->expression)) {
    error(ast->opLoc,
          std::format("cannot take the address of an rvalue of type '{}'",
                      to_diag_string(ast->expression->type, "",
                                     check.diagnosticPrintOptions())));
    return;
  }

  if (!check_addressable_storage(ast->expression, ast->opLoc)) return;

  auto lowered = loweredSplice(ast->expression);
  const auto splice = lowered != ast->expression;
  auto idExpr = ast_cast<IdExpressionAST>(lowered);
  if (idExpr) {
    if (auto function = designatedFunction(idExpr->symbol)) {
      idExpr->symbol = function;
      check.deferImmediateReference(idExpr);
      if (!splice && !function->isImplicitObjectMemberFunction() &&
          !checkNamedMemberAccessible(idExpr, function))
        return;
    }
    ASTRewriter::requireFieldDefinition(
        check.unit_, symbol_cast<FieldSymbol>(idExpr->symbol));
  } else if (auto stripped =
                 ast_cast<IdExpressionAST>(stripParentheses(lowered))) {
    if (auto function = designatedFunction(stripped->symbol);
        function && !function->isImplicitObjectMemberFunction()) {
      stripped->symbol = function;
      check.deferImmediateReference(stripped);
      if (!splice && !checkNamedMemberAccessible(stripped, function)) return;
    }
  }
  if (idExpr && (splice || idExpr->nestedNameSpecifier)) {
    auto symbol = idExpr->symbol;

    if (auto field = symbol_cast<FieldSymbol>(symbol);
        field && is_non_static_member(field)) {
      if (!splice && !checkMemberPointerAccessible(idExpr)) return;
      auto fieldClass = symbol_cast<ClassSymbol>(field->parent());
      auto classType =
          type_cast<ClassType>(fieldClass->variantMemberClass()->type());
      ast->type =
          control()->getMemberObjectPointerType(classType, field->type());
      ast->valueCategory = ValueCategory::kPrValue;
      return;
    }

    if (auto function = designatedFunction(symbol);
        function && function->isImplicitObjectMemberFunction()) {
      if (!splice && !checkMemberPointerAccessible(idExpr)) return;
      auto functionType = type_cast<FunctionType>(named_symbol_type(function));
      auto classType = type_cast<ClassType>(function->parent()->type());
      ast->type =
          control()->getMemberFunctionPointerType(classType, functionType);
      ast->valueCategory = ValueCategory::kPrValue;
      return;
    }
  }

  ast->type = control()->getPointerType(ast->expression->type);
  ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::check_unary_promote(UnaryExpressionAST* ast) {
  ExpressionAST* expr = ast->expression;
  stdconv_.prepareOperand(expr);

  if (auto vectorType = unqualified_cast<VectorType>(expr->type)) {
    auto elementType = vectorType->elementType();
    const bool valid = ast->op == TokenKind::T_TILDE
                           ? traits.is_integral(elementType)
                           : traits.is_arithmetic(elementType);
    if (!valid) {
      report_invalid_unary_operand(ast, expr);
      return;
    }
    ast->expression = expr;
    ast->type = vectorType;
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  bool valid = false;
  switch (ast->op) {
    case TokenKind::T_PLUS:
      valid = traits.is_arithmetic_or_unscoped_enum(expr->type) ||
              traits.is_pointer(expr->type);
      break;
    case TokenKind::T_MINUS:
      valid = traits.is_arithmetic_or_unscoped_enum(expr->type);
      break;
    case TokenKind::T_TILDE:
      valid = traits.is_integral_or_unscoped_enum(expr->type) ||
              traits.is_complex(expr->type);
      break;
    default:
      return;
  }

  if (!valid) {
    report_invalid_unary_operand(ast, expr);
    return;
  }

  (void)stdconv_.arithmeticPromotion(expr);

  ast->expression = expr;
  ast->type = expr->type;
  ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::report_invalid_unary_operand(
    UnaryExpressionAST* ast, ExpressionAST* operand) {
  if (isDependent(check.unit_, operand)) return;
  error(ast->firstSourceLocation(),
        std::format(
            "invalid argument type '{}' to unary expression",
            to_diag_string(operand->type, "", check.diagnosticPrintOptions())));
}

void TypeChecker::Visitor::check_real_imag(UnaryExpressionAST* ast) {
  const auto isReal = ast->op == TokenKind::T___REAL__;

  auto expr = ast->expression;

  const auto operandIsComplex = traits.is_complex(expr->type);

  if (!isReal && !operandIsComplex) stdconv_.prepareOperand(expr);

  if (operandIsComplex) {
    ast->expression = expr;
    ast->type = traits.complex_element_type(traits.remove_cv(expr->type));
    ast->valueCategory =
        is_glvalue(expr) ? expr->valueCategory : ValueCategory::kPrValue;
    return;
  }

  if (!traits.is_arithmetic(expr->type)) {
    error(ast->opLoc,
          std::format(
              "invalid operand of type '{}' to '{}'",
              to_diag_string(expr->type, "", check.diagnosticPrintOptions()),
              check.unit_->tokenText(ast->opLoc)));
    return;
  }

  ast->expression = expr;
  ast->type = traits.remove_cv(traits.remove_reference(expr->type));
  ast->valueCategory = isReal && is_glvalue(expr) ? expr->valueCategory
                                                  : ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(UnaryExpressionAST* ast) {
  if (!ast->expression) {
    error(ast->firstSourceLocation(), "expected an expression");
    return;
  }

  if (!ast->expression->type) return;

  if (is_dependent_type(ast->expression->type)) {
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  if (containsPlaceholderType(ast->expression->type)) return;

  if (resolve_unary_overload(ast)) return;

  switch (ast->op) {
    case TokenKind::T_STAR:
      stdconv_.prepareOperand(ast->expression);
      if (auto pointerType =
              unqualified_cast<PointerType>(ast->expression->type)) {
        if (!isC() && traits.is_void(pointerType->elementType())) {
          error(ast->firstSourceLocation(),
                std::format("indirection requires a pointer to an object or "
                            "a function, but the operand has type '{}'",
                            to_diag_string(ast->expression->type, "",
                                           check.diagnosticPrintOptions())));
          return;
        }
        ast->type = pointerType->elementType();
        ast->valueCategory = ValueCategory::kLValue;
      } else {
        error(ast->firstSourceLocation(),
              std::format("indirection requires a pointer operand, but the "
                          "operand has type '{}'",
                          to_diag_string(ast->expression->type, "",
                                         check.diagnosticPrintOptions())));
      }
      break;

    case TokenKind::T_AMP_AMP:
      cxx_runtime_error("address of label");
      ast->type = control()->getPointerType(control()->getVoidType());
      ast->valueCategory = ValueCategory::kPrValue;
      break;

    case TokenKind::T_AMP:
      check_address_of(ast);
      break;

    case TokenKind::T_PLUS:
    case TokenKind::T_MINUS:
    case TokenKind::T_TILDE:
      check_unary_promote(ast);
      break;

    case TokenKind::T___REAL__:
    case TokenKind::T___IMAG__:
      check_real_imag(ast);
      break;

    case TokenKind::T_EXCLAIM:
      if (auto resultType = vector_comparison_type(ast->expression->type)) {
        stdconv_.prepareOperand(ast->expression);
        ast->type = resultType;
        ast->valueCategory = ValueCategory::kPrValue;
        break;
      }
      if (!contextual_conversion_to_bool(ast->expression))
        report_invalid_unary_operand(ast, ast->expression);
      ast->type = control()->getBoolType();
      ast->valueCategory = ValueCategory::kPrValue;
      break;

    case TokenKind::T_PLUS_PLUS:
      check_prefix_increment_decrement(ast, "increment");
      break;

    case TokenKind::T_MINUS_MINUS:
      check_prefix_increment_decrement(ast, "decrement");
      break;

    default:
      break;
  }
}

void TypeChecker::Visitor::operator()(AwaitExpressionAST* ast) {
  if (!ast->expression) {
    error(ast->firstSourceLocation(), "expected an expression");
    return;
  }

  if (!ast->expression->type) {
    error(ast->firstSourceLocation(), "invalid operand to co_await");
    return;
  }

  if (!ast->type) ast->type = ast->expression->type;
  if (ast->valueCategory == ValueCategory::kNone)
    ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(SizeofExpressionAST* ast) {
  if (!stdconv_.bindDesignatedFunction(ast->expression)) return;
  stdconv_.checkTemporaryObject(ast->expression);
  ast->type = control()->getSizeType();
  ast->valueCategory = ValueCategory::kPrValue;

  if (ast->expression) check_sizeof_operand(ast, ast->expression->type);
}

void TypeChecker::Visitor::operator()(SizeofTypeExpressionAST* ast) {
  ast->type = control()->getSizeType();
  ast->valueCategory = ValueCategory::kPrValue;

  if (ast->typeId) check_sizeof_operand(ast, ast->typeId->type);
}

void TypeChecker::Visitor::operator()(SizeofPackExpressionAST* ast) {
  ast->type = control()->getSizeType();
  ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(AlignofTypeExpressionAST* ast) {
  ast->type = control()->getSizeType();
  ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(AlignofExpressionAST* ast) {
  if (!stdconv_.bindDesignatedFunction(ast->expression)) return;
  ast->type = control()->getSizeType();
  ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(NoexceptExpressionAST* ast) {
  if (!stdconv_.bindDesignatedFunction(ast->expression)) return;
  stdconv_.checkTemporaryObject(ast->expression);
  ast->type = control()->getBoolType();
  ast->valueCategory = ValueCategory::kPrValue;

  if (ast->expression && ast->expression->type) {
    ast->value = !IsPotentiallyThrowing{check.unit_}.apply(ast->expression);
  }
}

void TypeChecker::Visitor::operator()(NewExpressionAST* ast) {
  if (auto primaryTemplate =
          ClassTemplateArgumentDeduction::placeholderClassTemplate(
              ast->typeSpecifierList ? ast->typeSpecifierList->value : nullptr,
              check.scope())) {
    auto deduced = ClassTemplateArgumentDeduction::alreadyDeducedSpecialization(
        primaryTemplate, ast->objectType);

    if (!deduced) {
      auto init = Initializer{ast->newInitalizer};
      deduced = check.deduceClassTemplateSpecialization(
          ast->typeSpecifierList->value, init.arguments(),
          init.bracedInitList() != nullptr, false, ast->newLoc);
    }

    if (!deduced) return;
    ast->objectType = deduced;
  }

  const bool isArrayNew = traits.is_array(ast->objectType);

  if (isArrayNew) {
    ast->objectType = check.deduceArrayType(
        ast->objectType, Initializer{ast->newInitalizer}, true);
  }

  auto objectType = isArrayNew ? traits.remove_all_extents(ast->objectType)
                               : traits.remove_reference(ast->objectType);

  if (auto arrayType = type_cast<BoundedArrayType>(ast->objectType)) {
    ast->type = control()->getPointerType(arrayType->elementType());
  } else if (auto unboundedType =
                 type_cast<UnboundedArrayType>(ast->objectType)) {
    ast->type = control()->getPointerType(unboundedType->elementType());
  } else if (auto unresolvedArrayType =
                 type_cast<UnresolvedBoundedArrayType>(ast->objectType)) {
    ast->type = control()->getPointerType(unresolvedArrayType->elementType());
  } else {
    ast->type = control()->getPointerType(ast->objectType);
  }

  ast->valueCategory = ValueCategory::kPrValue;

  if (auto classType = unqualified_cast<ClassType>(objectType);
      classType && classType->symbol()) {
    traits.require_complete_class(classType->symbol());
  }

  resolveAllocationFunctions(ast, objectType, isArrayNew);

  if (isArrayNew) {
    ExpressionAST* initializer = nullptr;
    if (auto braced = ast_cast<NewBracedInitializerAST>(ast->newInitalizer)) {
      initializer = braced->bracedInitList;
    } else if (auto paren =
                   ast_cast<NewParenInitializerAST>(ast->newInitalizer)) {
      initializer = ParenInitializerAST::create(
          arena(), paren->lparenLoc, paren->expressionList, paren->rparenLoc,
          {}, ValueCategory::kPrValue, nullptr);
    }

    if (unqualified_cast<UnboundedArrayType>(ast->objectType)) {
      if (!isDependent(check.unit_, ast->objectType) &&
          !isDependent(check.unit_, initializer)) {
        error(ast->newLoc,
              ast->newInitalizer
                  ? "cannot determine allocated array size from initializer"
                  : "array size must be specified in new expression with no "
                    "initializer");
      }
      return;
    }

    if (unqualified_cast<ClassType>(objectType))
      check.checkPotentiallyInvokedDestructor(objectType, ast->newLoc);

    InitContext ctx{check};
    auto entity = InitializedEntity::temporary(ast->objectType, ast->newLoc);
    auto kind = ast->newInitalizer
                    ? Initializer{ast->newInitalizer}.initializationKind()
                    : InitializationKind::kDirectInitialization;
    auto result = initialize(ctx, entity, kind, initializer);
    ast->constructorSymbol = result.constructor;

    if (auto braced = ast_cast<BracedInitListAST>(initializer)) {
      if (!ast_cast<NewBracedInitializerAST>(ast->newInitalizer))
        ast->newInitalizer = NewBracedInitializerAST::create(arena(), braced);
    } else if (auto paren = ast_cast<ParenInitializerAST>(initializer)) {
      auto arguments = Initializer{paren}.expressionList();
      if (auto existing =
              ast_cast<NewParenInitializerAST>(ast->newInitalizer)) {
        existing->expressionList = arguments;
      } else if (arguments) {
        ast->newInitalizer = NewParenInitializerAST::create(
            arena(), ast->newLoc, arguments, ast->newLoc);
      }
    }
    return;
  }

  if (auto classType = unqualified_cast<ClassType>(objectType)) {
    auto classSymbol = classType->symbol();
    if (!classSymbol) return;

    if (auto braced = ast_cast<NewBracedInitializerAST>(ast->newInitalizer);
        braced && braced->bracedInitList) {
      ExpressionAST* initializer = braced->bracedInitList;
      ast->constructorSymbol =
          check.check_class_initializer(objectType, initializer, ast->newLoc);
      if (auto converted = ast_cast<ParenInitializerAST>(initializer))
        ast->newInitalizer = NewParenInitializerAST::create(
            arena(), converted->lparenLoc,
            Initializer{converted}.expressionList(), converted->rparenLoc);
      return;
    }

    if (auto paren = ast_cast<NewParenInitializerAST>(ast->newInitalizer)) {
      ExpressionAST* initializer = nullptr;
      ast->constructorSymbol = check.check_class_initializer(
          objectType, initializer, ast->newLoc, &paren->expressionList);
      return;
    }

    if (ast->newInitalizer) return;

    List<ExpressionAST*>* defaultArguments = nullptr;
    ExpressionAST* initializer = nullptr;
    ast->constructorSymbol = check.check_class_initializer(
        objectType, initializer, ast->newLoc, &defaultArguments);

    if (defaultArguments) {
      ast->newInitalizer = NewParenInitializerAST::create(
          arena(), ast->newLoc, defaultArguments, ast->newLoc);
    }
  } else if (auto paren =
                 ast_cast<NewParenInitializerAST>(ast->newInitalizer)) {
    if (paren->expressionList && !paren->expressionList->next) {
      (void)implicit_conversion(paren->expressionList->value, objectType,
                                InitializationKind::kDirectInitialization);
    }
  } else if (auto braced =
                 ast_cast<NewBracedInitializerAST>(ast->newInitalizer);
             braced && braced->bracedInitList) {
    check.check_braced_init_list(ast->objectType, braced->bracedInitList,
                                 InitializationKind::kDirectListInitialization);
  }
}

struct TypeChecker::Visitor::ResolveAllocationFunction
    : CallCandidateSelection {
  NewExpressionAST* ast;
  const Type* elementType;
  TokenKind op;

  ResolveAllocationFunction(Visitor& visitor, NewExpressionAST* ast,
                            const Type* elementType, TokenKind op)
      : CallCandidateSelection(visitor),
        ast(ast),
        elementType(elementType),
        op(op) {
    location = ast->newLoc;
  }

  ClassSymbol* namingClass = nullptr;
  std::vector<FunctionSymbol*> functions;

  [[nodiscard]] auto operator()() -> FunctionSymbol*;
  [[nodiscard]] auto canPassAlignment() const -> bool;
  [[nodiscard]] auto lookupAllocationFunctions() -> bool;
  [[nodiscard]] auto selectAllocationFunction(bool passesAlignment)
      -> OverloadResult;
  [[nodiscard]] auto allocationArguments(bool passesAlignment)
      -> List<ExpressionAST*>*;
  [[nodiscard]] auto implicitArgument(const Type* type) -> ExpressionAST*;
  [[nodiscard]] auto applySelection(FunctionSymbol* function,
                                    bool passesAlignment) -> FunctionSymbol*;
  void reportNoMatch();
  void reportAmbiguous();
};

auto TypeChecker::Visitor::ResolveAllocationFunction::operator()()
    -> FunctionSymbol* {
  if (!lookupAllocationFunctions()) return nullptr;

  auto passesAlignment =
      canPassAlignment() && traits.has_new_extended_alignment(elementType);
  auto selection = selectAllocationFunction(passesAlignment);

  if (!selection.best && canPassAlignment()) {
    auto firstRejected = std::move(rejected);
    passesAlignment = !passesAlignment;
    selection = selectAllocationFunction(passesAlignment);
    if (!selection.best) rejected = std::move(firstRejected);
  }

  if (!selection.best) {
    reportNoMatch();
    return nullptr;
  }

  if (selection.ambiguous) {
    reportAmbiguous();
    return nullptr;
  }

  ASTRewriter::instantiateSelectedSpecializationDefinition(
      check.unit_, selection.best->symbol, selection.best->deducedTemplateArgs);
  return applySelection(selection.best->symbol, passesAlignment);
}

auto TypeChecker::Visitor::ResolveAllocationFunction::canPassAlignment() const
    -> bool {
  if (hasDependentTemplateCandidate) return false;
  return visitor.control()->getAlignValType() != nullptr;
}

auto TypeChecker::Visitor::ResolveAllocationFunction::
    lookupAllocationFunctions() -> bool {
  auto name = visitor.control()->getOperatorId(op);
  bool ambiguous = false;
  Symbol* declarations = nullptr;

  auto classType = unqualified_cast<ClassType>(elementType);
  if (classType && !ast->scopeLoc) {
    namingClass = classType->symbol();
    declarations = qualifiedLookupIncludingInlineNamespaces(
        visitor.control(), namingClass->resolvedDefinition(), name, &ambiguous);
  }

  if (!declarations && !ambiguous) {
    namingClass = nullptr;
    declareImplicitAllocationFunctions(check.unit_, op);
    declarations = qualifiedLookupIncludingInlineNamespaces(
        visitor.control(), check.unit_->globalScope(), name, &ambiguous);
  }

  if (ambiguous) {
    visitor.error(ast->newLoc, "ambiguous allocation function lookup");
    return false;
  }

  addLookupCandidates(functions, declarations);
  return true;
}

auto TypeChecker::Visitor::ResolveAllocationFunction::selectAllocationFunction(
    bool passesAlignment) -> OverloadResult {
  candidates.clear();
  rejected.clear();
  setArguments(allocationArguments(passesAlignment));
  buildViableCandidates(functions);
  return resolution.selectBestViableFunction(candidates, true);
}

auto TypeChecker::Visitor::ResolveAllocationFunction::allocationArguments(
    bool passesAlignment) -> List<ExpressionAST*>* {
  auto arena = visitor.arena();
  List<ExpressionAST*>* argumentList = nullptr;
  auto it = &argumentList;

  *it =
      make_list_node(arena, implicitArgument(visitor.control()->getSizeType()));
  it = &(*it)->next;

  if (passesAlignment) {
    *it = make_list_node(
        arena, implicitArgument(visitor.control()->getAlignValType()));
    it = &(*it)->next;
  }

  for (auto argument : ListView{
           ast->newPlacement ? ast->newPlacement->expressionList : nullptr}) {
    *it = make_list_node(arena, argument);
    it = &(*it)->next;
  }

  return argumentList;
}

auto TypeChecker::Visitor::ResolveAllocationFunction::implicitArgument(
    const Type* type) -> ExpressionAST* {
  return ThisExpressionAST::create(visitor.arena(), ValueCategory::kPrValue,
                                   type);
}

auto TypeChecker::Visitor::ResolveAllocationFunction::applySelection(
    FunctionSymbol* function, bool passesAlignment) -> FunctionSymbol* {
  if (check.useFunction(function, ast->newLoc)) return nullptr;
  if (!visitor.checkMemberAccessible(function, namingClass, nullptr,
                                     ast->newLoc))
    return nullptr;

  auto argumentList = arguments;
  if (!check.append_default_arguments(function, &argumentList, ast->newLoc))
    return nullptr;
  if (auto functionType = type_cast<FunctionType>(function->type()))
    visitor.check_function_arguments(argumentList, ast->newLoc, functionType);

  ast->hasAlignmentArgument = passesAlignment;

  auto placementArguments = argumentList->next;
  if (passesAlignment) placementArguments = placementArguments->next;

  if (placementArguments) {
    if (!ast->newPlacement)
      ast->newPlacement = NewPlacementAST::create(visitor.arena());
    ast->newPlacement->expressionList = placementArguments;
  }

  return function;
}

void TypeChecker::Visitor::ResolveAllocationFunction::reportNoMatch() {
  if (hasDependentTemplateCandidate) return;
  visitor.error(ast->newLoc, "no matching allocation function");
  noteRejectedCandidates();
}

void TypeChecker::Visitor::ResolveAllocationFunction::reportAmbiguous() {
  visitor.error(ast->newLoc, "ambiguous allocation function call");
  noteViableCandidates();
}

struct TypeChecker::Visitor::ResolveFailureDeallocation
    : CallCandidateSelection {
  NewExpressionAST* ast;
  const Type* elementType;
  bool isArrayNew;
  ClassSymbol* namingClass = nullptr;
  std::vector<FunctionSymbol*> functions;

  ResolveFailureDeallocation(Visitor& visitor, NewExpressionAST* ast,
                             const Type* elementType, bool isArrayNew)
      : CallCandidateSelection(visitor),
        ast(ast),
        elementType(elementType),
        isArrayNew(isArrayNew) {
    location = ast->newLoc;
  }

  [[nodiscard]] auto operator()() -> FunctionSymbol*;
  [[nodiscard]] auto lookupFunctions() -> bool;
  [[nodiscard]] auto deallocationArguments() -> List<ExpressionAST*>*;
  [[nodiscard]] auto matchingPlacementFunction(FunctionSymbol* function)
      -> FunctionSymbol*;
};

auto TypeChecker::Visitor::ResolveFailureDeallocation::operator()()
    -> FunctionSymbol* {
  if (!lookupFunctions()) return nullptr;

  FunctionSymbol* selected = nullptr;
  if (isPlacementAllocationFunction(check.unit_, ast->symbol)) {
    setArguments(deallocationArguments());
    for (auto function : functions) {
      auto matching = matchingPlacementFunction(function);
      if (!matching) continue;
      if (selected && selected != matching) return nullptr;
      selected = matching;
    }
    if (deallocationSignatureOf(check.unit_, selected)) {
      visitor.error(ast->newLoc,
                    "usual deallocation function matches placement allocation "
                    "function");
      return nullptr;
    }
  } else {
    selected = resolveUsualOperatorDelete(
        check.unit_, namingClass, elementType, isArrayNew,
        DeallocationContext::kFailedInitialization);
  }

  if (!selected) return nullptr;
  if (check.useFunction(selected, ast->newLoc)) return nullptr;
  if (!visitor.checkMemberAccessible(selected, namingClass, nullptr,
                                     ast->newLoc))
    return nullptr;
  return selected;
}

auto TypeChecker::Visitor::ResolveFailureDeallocation::lookupFunctions()
    -> bool {
  auto name = visitor.control()->getOperatorId(
      isArrayNew ? TokenKind::T_DELETE_ARRAY : TokenKind::T_DELETE);
  bool ambiguous = false;
  Symbol* declarations = nullptr;

  if (auto classType = unqualified_cast<ClassType>(elementType);
      classType && !ast->scopeLoc) {
    namingClass = classType->symbol();
    declarations = qualifiedLookupIncludingInlineNamespaces(
        visitor.control(), namingClass->resolvedDefinition(), name, &ambiguous);
  }
  if (!declarations && !ambiguous) {
    namingClass = nullptr;
    declareImplicitAllocationFunctions(
        check.unit_,
        isArrayNew ? TokenKind::T_DELETE_ARRAY : TokenKind::T_DELETE);
    declarations = qualifiedLookupIncludingInlineNamespaces(
        visitor.control(), check.unit_->globalScope(), name, &ambiguous);
  }
  if (ambiguous) {
    visitor.error(ast->newLoc, "ambiguous deallocation function lookup");
    return false;
  }
  addLookupCandidates(functions, declarations);
  return true;
}

auto TypeChecker::Visitor::ResolveFailureDeallocation::deallocationArguments()
    -> List<ExpressionAST*>* {
  auto arena = visitor.arena();
  auto control = visitor.control();
  ExpressionAST* pointer = ThisExpressionAST::create(
      arena, ValueCategory::kPrValue,
      control->getPointerType(control->getVoidType()));
  auto argumentList = make_list_node(arena, pointer);
  auto tail = &argumentList->next;
  if (ast->hasAlignmentArgument) {
    *tail = make_list_node(
        arena,
        static_cast<ExpressionAST*>(ThisExpressionAST::create(
            arena, ValueCategory::kPrValue, control->getAlignValType())));
    tail = &(*tail)->next;
  }
  for (auto argument : ListView{
           ast->newPlacement ? ast->newPlacement->expressionList : nullptr}) {
    *tail = make_list_node(arena, argument);
    tail = &(*tail)->next;
  }
  return argumentList;
}

auto TypeChecker::Visitor::ResolveFailureDeallocation::
    matchingPlacementFunction(FunctionSymbol* function) -> FunctionSymbol* {
  auto functionType = type_cast<FunctionType>(function->type());
  if (!functionType) return nullptr;
  if (function->isTemplatePattern()) {
    List<TemplateArgumentAST*>* deduced = nullptr;
    if (!instantiateCandidate(function, functionType, arguments, argCount, 0,
                              deduced))
      return nullptr;
  }
  auto allocationType = type_cast<FunctionType>(ast->symbol->type());
  auto allocationParameters = std::span{allocationType->parameterTypes()};
  auto deallocationParameters = std::span{functionType->parameterTypes()};
  if (deallocationParameters.empty()) return nullptr;
  if (allocationType->isVariadic() != functionType->isVariadic())
    return nullptr;
  if (!std::ranges::equal(allocationParameters.subspan(1),
                          deallocationParameters.subspan(1)))
    return nullptr;
  auto constraints =
      ASTRewriter::evaluateAssociatedConstraints(check.unit_, function);
  if (!constraints || !*constraints) return nullptr;
  return function;
}

void TypeChecker::Visitor::resolveAllocationFunctions(NewExpressionAST* ast,
                                                      const Type* elementType,
                                                      bool isArrayNew) {
  ast->symbol = nullptr;
  ast->deallocationFunction = nullptr;
  ast->arrayCookieRequired = false;
  if (!elementType || is_dependent_type(elementType)) return;

  for (auto argument : ListView{
           ast->newPlacement ? ast->newPlacement->expressionList : nullptr}) {
    if (!argument->type || is_dependent_type(argument->type)) return;
  }

  const auto op = isArrayNew ? TokenKind::T_NEW_ARRAY : TokenKind::T_NEW;
  ast->symbol = ResolveAllocationFunction{*this, ast, elementType, op}();
  if (ast->symbol) {
    ast->deallocationFunction =
        ResolveFailureDeallocation{*this, ast, elementType, isArrayNew}();
  }
  if (isArrayNew)
    ast->arrayCookieRequired =
        requiresArrayCookie(check.unit_, elementType, ast->symbol);
}

void TypeChecker::Visitor::operator()(DeleteExpressionAST* ast) {
  ast->type = control()->getVoidType();
  ast->valueCategory = ValueCategory::kPrValue;

  if (!ast->expression) return;
  if (!stdconv_.bindDesignatedFunction(ast->expression)) return;
  if (!ast->expression->type) return;
  if (is_dependent_type(ast->expression->type)) return;

  auto operandLoc = ast->expression->firstSourceLocation();
  auto operandType = ast->expression->type;

  if (traits.is_class_or_union(traits.remove_cvref(operandType))) {
    if (!stdconv_.convertClassOperand(ast->expression,
                                      ClassOperandTarget::kPointerToObject)) {
      error(operandLoc,
            std::format("cannot contextually implicitly convert '{}' to a "
                        "pointer to object type",
                        to_diag_string(operandType, "",
                                       check.diagnosticPrintOptions())));
      return;
    }
  } else {
    stdconv_.prepareOperand(ast->expression);
  }

  auto pointerType =
      type_cast<PointerType>(traits.remove_cv(ast->expression->type));
  if (!pointerType || !traits.is_object(pointerType->elementType())) {
    error(operandLoc,
          std::format("operand of type '{}' is not a pointer to object type",
                      to_diag_string(ast->expression->type, "",
                                     check.diagnosticPrintOptions())));
    return;
  }

  auto pointeeType = traits.remove_cv(pointerType->elementType());

  const bool isArrayDelete = static_cast<bool>(ast->lbracketLoc);
  if (isArrayDelete) pointeeType = traits.remove_all_extents(pointeeType);

  ClassSymbol* classSymbol = nullptr;
  if (auto classType = type_cast<ClassType>(pointeeType)) {
    classSymbol = classType->symbol();
    if (!traits.require_complete_class(classSymbol)) {
      error(operandLoc,
            std::format("object being deleted has incomplete class type '{}'",
                        to_diag_string(pointeeType, "",
                                       check.diagnosticPrintOptions())));
      return;
    }
  }

  ast->arrayCookieRequired =
      isArrayDelete && requiresArrayCookie(check.unit_, pointeeType);

  auto lookupClass = classSymbol;
  if (ast->scopeLoc) lookupClass = nullptr;
  ast->symbol = resolveUsualOperatorDelete(check.unit_, lookupClass,
                                           pointeeType, isArrayDelete);
  if (!ast->symbol) {
    error(ast->deleteLoc, "no suitable deallocation function");
    return;
  }

  auto deallocation = deallocationSignatureOf(check.unit_, ast->symbol);
  if (!deallocation || !deallocation->isDestroying)
    check.checkPotentiallyInvokedDestructor(pointeeType, operandLoc);

  if (check.useFunction(ast->symbol, ast->deleteLoc)) return;
  (void)checkMemberAccessible(ast->symbol, lookupClass, nullptr,
                              ast->deleteLoc);
}

auto TypeChecker::Visitor::check_c_style_cast(ExpressionAST*& expr,
                                              const Type* targetType,
                                              ValueCategory targetVC) -> bool {
  if (expr && changesAddressSpace(traits, expr->type, targetType, targetVC)) {
    if (control()->memoryLayout()->deviceProfile() ==
        DeviceProfile::kVulkan11F32) {
      error(expr->firstSourceLocation(),
            "the device profile does not permit address-space-changing casts");
      return true;
    }
    if (targetVC == ValueCategory::kPrValue) {
      stdconv_.prepareOperand(expr);
      emit_implicit_cast(expr, expr, targetType,
                         ImplicitCastKind::kAddressSpaceConversion);
      return true;
    }
    if (!is_glvalue(expr)) return false;
    auto sourceCategory = expr->valueCategory;
    auto sourceInTargetSpace =
        traits.add_qualifiers(traits.remove_address_space(expr->type),
                              CvQualifiers::kNone, address_space(targetType));
    emit_implicit_cast(expr, expr, sourceInTargetSpace,
                       ImplicitCastKind::kAddressSpaceConversion);
    expr->valueCategory = sourceCategory;
    return check_c_style_cast(expr, targetType, targetVC);
  }
  if (targetVC != ValueCategory::kPrValue && traits.is_function(targetType)) {
    if (!check_function_address(expr, expr->firstSourceLocation())) return true;
  }
  if (check_const_cast(expr, targetType, targetVC)) return true;
  if (CheckStaticCast{*this, expr, targetType, targetVC,
                      StaticCastMode::kCStyle}())
    return true;
  return reinterpret_cast_conversion(expr, targetType, targetVC,
                                     /*castsAwayConstness=*/true);
}

void TypeChecker::Visitor::operator()(CastExpressionAST* ast) {
  if (!ast->typeId) return;

  classify_reference_type(ast, ast->typeId->type);

  auto expr = ast->expression;
  if (check_c_style_cast(expr, ast->type, ast->valueCategory))
    ast->expression = expr;
  else if (has_concrete_cast_types(ast->expression, ast->type))
    report_invalid_cast(ast->lparenLoc, "C-style cast", ast->expression->type,
                        ast->type);
}

auto TypeChecker::Visitor::has_concrete_cast_types(ExpressionAST* expression,
                                                   const Type* targetType)
    -> bool {
  if (!expression || !expression->type || !targetType) return false;
  if (is_dependent_type(targetType) || is_dependent_type(expression->type))
    return false;
  return !isDependent(check.unit_, expression);
}

void TypeChecker::Visitor::report_invalid_cast(SourceLocation loc,
                                               std::string_view cast,
                                               const Type* sourceType,
                                               const Type* targetType) {
  error(loc,
        std::format(
            "invalid {} of '{}' to '{}'", cast,
            to_diag_string(sourceType, "", check.diagnosticPrintOptions()),
            to_diag_string(targetType, "", check.diagnosticPrintOptions())));
}

void TypeChecker::Visitor::operator()(ImplicitCastExpressionAST* ast) {
  if (!ast->expression) {
    error(ast->firstSourceLocation(), "expected an expression");
    return;
  }

  if (ast->castKind == ImplicitCastKind::kLValueToRValueConversion) {
    ast->type = traits.remove_reference(ast->expression->type);
    adjust_result_type(ast);
  } else if (ast->castKind == ImplicitCastKind::kUserDefinedConversion &&
             !ast->conversionFunction && ast->type &&
             !is_dependent_type(ast->type)) {
    if (auto paren = ast_cast<ParenInitializerAST>(ast->expression);
        paren && paren->expressionList) {
      ast->expression = paren->expressionList->value;
    }

    auto sequence =
        stdconv_.computeConversionSequence(ast->expression, ast->type);
    stdconv_.recordConversionFunction(ast, sequence);
  } else if (!ast->type || is_dependent_type(ast->type)) {
    ast->type = ast->expression->type;
  }

  if (ast->valueCategory == ValueCategory::kNone)
    ast->valueCategory = ast->expression->valueCategory;

  check.useConversionFunction(ast);
}

void TypeChecker::Visitor::operator()(ConstExpressionAST* ast) {
  if (!ast->expression) {
    error(ast->firstSourceLocation(), "expected an expression");
    return;
  }

  if (!ast->type) ast->type = ast->expression->type;
  if (ast->valueCategory == ValueCategory::kNone)
    ast->valueCategory = ast->expression->valueCategory;
}

void TypeChecker::Visitor::adjust_result_type(ExpressionAST* ast) {
  if (!is_prvalue(ast)) return;
  ast->type = traits.adjusted_cv_type(ast->type);
}

auto TypeChecker::Visitor::prepare_comparison_operands(BinaryExpressionAST* ast)
    -> bool {
  if (isCxx() && traits.is_array(ast->leftExpression->type) &&
      traits.is_array(ast->rightExpression->type)) {
    report_invalid_operands(ast->op, ast->firstSourceLocation(),
                            ast->leftExpression, ast->rightExpression);
    return false;
  }
  stdconv_.prepareOperand(ast->leftExpression);
  stdconv_.prepareOperand(ast->rightExpression);
  return true;
}

void TypeChecker::Visitor::report_invalid_operands(TokenKind op,
                                                   SourceLocation loc,
                                                   ExpressionAST* left,
                                                   ExpressionAST* right) {
  if (get_underlying_binary_op(op) != op) {
    error(loc,
          std::format(
              "invalid compound assignment operator '{}' for "
              "types '{}' and '{}'",
              Token::spell(op),
              to_diag_string(left->type, "", check.diagnosticPrintOptions()),
              to_diag_string(right->type, "", check.diagnosticPrintOptions())));
    return;
  }
  error(loc,
        std::format(
            "invalid operands to binary expression ('{}' and '{}')",
            to_diag_string(left->type, "", check.diagnosticPrintOptions()),
            to_diag_string(right->type, "", check.diagnosticPrintOptions())));
}

auto TypeChecker::Visitor::check_builtin_operands(TokenKind op,
                                                  ExpressionAST*& left,
                                                  ExpressionAST*& right,
                                                  SourceLocation loc)
    -> const Type* {
  const auto builtin = get_underlying_binary_op(op);
  if (builtin == TokenKind::T_PLUS || builtin == TokenKind::T_MINUS)
    return builtin_additive_type(op, left, right, loc);

  if (builtin == TokenKind::T_LESS_LESS ||
      builtin == TokenKind::T_GREATER_GREATER)
    return builtin_shift_type(op, left, right, loc);

  auto type = stdconv_.usualArithmeticConversion(left, right);
  if (!type) {
    report_invalid_operands(op, loc, left, right);
    return nullptr;
  }

  auto element = element_type_of(type);
  const auto requiresIntegral =
      builtin != TokenKind::T_STAR && builtin != TokenKind::T_SLASH;
  const auto isBoolVector =
      traits.is_vector(type) && element->kind() == TypeKind::kBool;
  const auto isArithmeticVector = builtin == TokenKind::T_STAR ||
                                  builtin == TokenKind::T_SLASH ||
                                  builtin == TokenKind::T_PERCENT;
  if ((requiresIntegral && !traits.is_integral_or_unscoped_enum(element)) ||
      (isArithmeticVector && isBoolVector)) {
    report_invalid_operands(op, loc, left, right);
    return nullptr;
  }
  return type;
}

auto TypeChecker::Visitor::builtin_additive_type(TokenKind op,
                                                 ExpressionAST*& left,
                                                 ExpressionAST*& right,
                                                 SourceLocation loc)
    -> const Type* {
  if (auto type = stdconv_.usualArithmeticConversion(left, right)) {
    if (traits.is_vector(type) &&
        element_type_of(type)->kind() == TypeKind::kBool) {
      report_invalid_operands(op, loc, left, right);
      return nullptr;
    }
    return type;
  }

  const auto leftIsPointer = traits.is_pointer(left->type);
  const auto rightIsPointer = traits.is_pointer(right->type);
  const auto leftIsIntegral = traits.is_integral_or_unscoped_enum(left->type);
  const auto rightIsIntegral = traits.is_integral_or_unscoped_enum(right->type);

  if (leftIsPointer && rightIsIntegral) {
    if (!check_pointer_arithmetic_operand(left->type, loc)) return nullptr;
    stdconv_.promoteOperand(right);
    return left->type;
  }

  if (get_underlying_binary_op(op) == TokenKind::T_PLUS && rightIsPointer &&
      leftIsIntegral) {
    if (!check_pointer_arithmetic_operand(right->type, loc)) return nullptr;
    stdconv_.promoteOperand(left);
    return right->type;
  }

  if (get_underlying_binary_op(op) == TokenKind::T_MINUS && leftIsPointer &&
      rightIsPointer) {
    auto leftElement = traits.remove_cv(traits.get_element_type(left->type));
    auto rightElement = traits.remove_cv(traits.get_element_type(right->type));
    if (!check_pointer_arithmetic_operand(left->type, loc)) return nullptr;
    if (traits.is_same(leftElement, rightElement))
      return traits.make_signed(control()->getSizeType());
    error(loc,
          std::format(
              "'{}' and '{}' are not pointers to compatible types",
              to_diag_string(left->type, "", check.diagnosticPrintOptions()),
              to_diag_string(right->type, "", check.diagnosticPrintOptions())));
    return nullptr;
  }

  report_invalid_operands(op, loc, left, right);
  return nullptr;
}

auto TypeChecker::Visitor::builtin_vector_shift_type(TokenKind op,
                                                     ExpressionAST*& left,
                                                     ExpressionAST*& right,
                                                     SourceLocation loc)
    -> const Type* {
  stdconv_.prepareOperand(left);
  stdconv_.prepareOperand(right);
  auto leftVector = unqualified_cast<VectorType>(left->type);
  auto rightVector = unqualified_cast<VectorType>(right->type);
  if (!leftVector) stdconv_.promoteOperand(left);
  if (!rightVector) stdconv_.promoteOperand(right);

  auto isBoolVector = [&](const VectorType* vector) {
    return vector && vector->vectorKind() == VectorKind::kExt &&
           traits.is_bool(vector->elementType());
  };
  auto leftElement = leftVector ? leftVector->elementType() : left->type;
  auto rightElement = rightVector ? rightVector->elementType() : right->type;
  if (isBoolVector(leftVector) || isBoolVector(rightVector) ||
      !traits.is_integral_or_unscoped_enum(leftElement) ||
      !traits.is_integral_or_unscoped_enum(rightElement)) {
    report_invalid_operands(op, loc, left, right);
    return nullptr;
  }

  if (!leftVector) {
    auto splat =
        control()->getVectorType(traits.remove_cv(rightElement),
                                 rightVector->elementCount(), VectorKind::kExt);
    if (!stdconv_.splatOperand(left, splat)) return nullptr;
    return splat;
  }

  if (rightVector) {
    if (rightVector->elementCount() != leftVector->elementCount()) {
      report_invalid_operands(op, loc, left, right);
      return nullptr;
    }
    return left->type;
  }

  auto splat =
      control()->getVectorType(traits.remove_cv(rightElement),
                               leftVector->elementCount(), VectorKind::kExt);
  if (!stdconv_.splatOperand(right, splat)) return nullptr;
  return left->type;
}

auto TypeChecker::Visitor::builtin_shift_type(TokenKind op,
                                              ExpressionAST*& left,
                                              ExpressionAST*& right,
                                              SourceLocation loc)
    -> const Type* {
  if (traits.is_vector(left->type) || traits.is_vector(right->type))
    return builtin_vector_shift_type(op, left, right, loc);

  stdconv_.promoteOperand(left);
  stdconv_.promoteOperand(right);

  if (!traits.is_integral_or_unscoped_enum(left->type) ||
      !traits.is_integral_or_unscoped_enum(right->type)) {
    report_invalid_operands(op, loc, left, right);
    return nullptr;
  }

  return left->type;
}

auto TypeChecker::Visitor::vector_comparison_type(const Type* type)
    -> const Type* {
  auto vectorType = unqualified_cast<VectorType>(type);
  if (!vectorType) return nullptr;

  auto elementType = vectorType->elementType();

  if (vectorType->vectorKind() == VectorKind::kExt &&
      elementType->kind() == TypeKind::kBool)
    return vectorType;

  auto elementSize = control()->memoryLayout()->sizeOf(elementType);
  if (!elementSize) return nullptr;

  const Type* signedElementType = nullptr;
  const Type* candidates[] = {
      control()->getSignedCharType(),  control()->getShortIntType(),
      control()->getIntType(),         control()->getLongIntType(),
      control()->getLongLongIntType(), control()->getInt128Type()};

  for (auto candidate : candidates) {
    if (control()->memoryLayout()->sizeOf(candidate) == elementSize) {
      signedElementType = candidate;
      break;
    }
  }

  if (!signedElementType) return nullptr;

  return control()->getVectorType(signedElementType, vectorType->elementCount(),
                                  vectorType->vectorKind());
}

void TypeChecker::Visitor::check_relational(BinaryExpressionAST* ast) {
  ast->type = control()->getBoolType();

  if (resolve_binary_overload(ast)) return;

  if (!require_builtin_operands(ast)) return;
  if (!prepare_comparison_operands(ast)) return;

  if (auto common = stdconv_.usualArithmeticConversion(ast->leftExpression,
                                                       ast->rightExpression)) {
    if (auto resultType = vector_comparison_type(common))
      ast->type = resultType;
    else
      ast->type = control()->getBoolType();
    return;
  }

  if (traits.is_scoped_enum(ast->leftExpression->type)) {
    if (traits.is_same(traits.remove_cv(ast->leftExpression->type),
                       traits.remove_cv(ast->rightExpression->type))) {
      return;
    }
  }

  if (traits.is_pointer(ast->leftExpression->type) &&
      traits.is_pointer(ast->rightExpression->type)) {
    auto compositeType = stdconv_.compositePointerType(ast->leftExpression,
                                                       ast->rightExpression);
    if (compositeType) {
      (void)implicit_conversion(ast->leftExpression, compositeType);
      (void)implicit_conversion(ast->rightExpression, compositeType);
      return;
    }
  }

  error(ast->firstSourceLocation(),
        std::format("invalid operands to binary expression ('{}' and '{}')",
                    to_diag_string(ast->leftExpression->type, "",
                                   check.diagnosticPrintOptions()),
                    to_diag_string(ast->rightExpression->type, "",
                                   check.diagnosticPrintOptions())));
}

auto TypeChecker::Visitor::rewrite_not_equal_as_negated_equal(
    BinaryExpressionAST* ast) -> bool {
  if (isC()) return false;
  if (ast->op != TokenKind::T_EXCLAIM_EQUAL) return false;

  auto boolType = control()->getBoolType();

  auto equalExpression = BinaryExpressionAST::create(check.unit_->arena());
  equalExpression->leftExpression = ast->leftExpression;
  equalExpression->opLoc = ast->opLoc;
  equalExpression->rightExpression = ast->rightExpression;
  equalExpression->op = TokenKind::T_EQUAL_EQUAL;
  equalExpression->type = boolType;
  equalExpression->valueCategory = ValueCategory::kPrValue;

  if (!resolve_binary_overload(equalExpression)) return false;
  if (!equalExpression->symbol) return false;

  ExpressionAST* comparison = equalExpression;
  if (!implicit_conversion(comparison, boolType)) return false;

  auto negated = BoolLiteralExpressionAST::create(check.unit_->arena());
  negated->literalLoc = ast->opLoc;
  negated->isTrue = false;
  negated->type = boolType;
  negated->valueCategory = ValueCategory::kPrValue;

  ast->leftExpression = comparison;
  ast->rightExpression = negated;
  ast->op = TokenKind::T_EQUAL_EQUAL;
  ast->symbol = nullptr;
  ast->isVirtualDispatch = false;
  ast->type = boolType;
  ast->valueCategory = ValueCategory::kPrValue;

  return true;
}

void TypeChecker::Visitor::check_equality(BinaryExpressionAST* ast) {
  ast->type = control()->getBoolType();

  if (resolve_binary_overload(ast)) return;

  if (rewrite_not_equal_as_negated_equal(ast)) return;

  if (!require_builtin_operands(ast)) return;
  if (!prepare_comparison_operands(ast)) return;
  if (unqualified_cast<BuiltinMetaInfoType>(ast->leftExpression->type) &&
      unqualified_cast<BuiltinMetaInfoType>(ast->rightExpression->type))
    return;

  if (auto common = stdconv_.usualArithmeticConversion(ast->leftExpression,
                                                       ast->rightExpression)) {
    if (auto resultType = vector_comparison_type(common))
      ast->type = resultType;
    else
      ast->type = control()->getBoolType();
    return;
  }

  {
    auto leftBase = traits.remove_cv(ast->leftExpression->type);
    auto rightBase = traits.remove_cv(ast->rightExpression->type);
    if (traits.is_scoped_enum(leftBase) && traits.is_same(leftBase, rightBase))
      return;
  }

  auto isEqualityComparablePointerOperand = [&](ExpressionAST* expr) {
    if (traits.is_pointer(expr->type)) return true;
    if (traits.is_member_pointer(expr->type)) return true;
    if (traits.is_block_pointer(expr->type)) return true;
    return stdconv_.isNullPointerConstant(expr);
  };

  if (isEqualityComparablePointerOperand(ast->leftExpression) &&
      isEqualityComparablePointerOperand(ast->rightExpression)) {
    auto compositeType = stdconv_.compositePointerType(ast->leftExpression,
                                                       ast->rightExpression);
    if (compositeType) {
      (void)implicit_conversion(ast->leftExpression, compositeType);
      (void)implicit_conversion(ast->rightExpression, compositeType);
      return;
    }
  }

  error(ast->firstSourceLocation(),
        std::format("invalid operands to binary expression ('{}' and '{}')",
                    to_diag_string(ast->leftExpression->type, "",
                                   check.diagnosticPrintOptions()),
                    to_diag_string(ast->rightExpression->type, "",
                                   check.diagnosticPrintOptions())));
}

void TypeChecker::Visitor::operator()(ThreeWayComparisonExpressionAST* ast) {
  if (!ast->comparison) return;

  ExpressionAST* comparison = ast->comparison;
  check.check(&comparison);
  ast->type = comparison->type;
  ast->valueCategory = comparison->valueCategory;

  if (!ast->type) return;
  if (is_dependent_type(ast->type)) return;
  if (ast->comparison->symbol) return;

  auto leftType = traits.remove_cvref(ast->comparison->leftExpression->type);
  if (traits.is_floating_point(leftType)) {
    set_three_way_comparison_results(ast, WellKnownName::T_EQUIVALENT,
                                     WellKnownName::T_UNORDERED);
    return;
  }

  set_three_way_comparison_results(ast, WellKnownName::T_EQUAL);
}

auto TypeChecker::Visitor::element_type_of(const Type* type) -> const Type* {
  if (auto vectorType = unqualified_cast<VectorType>(type))
    return vectorType->elementType();
  return type;
}

void TypeChecker::Visitor::operator()(BinaryExpressionAST* ast) {
  if (!ast->leftExpression) {
    error(ast->firstSourceLocation(), "expected a left operand");
    return;
  }

  if (!ast->rightExpression) {
    error(ast->firstSourceLocation(), "expected a right operand");
    return;
  }

  auto leftType = ast->leftExpression->type;
  auto rightType = ast->rightExpression->type;
  if (!leftType || !rightType) return;

  if (type_cast<AutoType>(traits.remove_cvref(leftType)) ||
      type_cast<AutoType>(traits.remove_cvref(rightType)))
    return;

  if (is_dependent_type(leftType) || is_dependent_type(rightType)) {
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  if (ast->op == TokenKind::T_COMMA) {
    if (!isCxx()) {
      stdconv_.prepareOperand(ast->leftExpression);
      stdconv_.prepareOperand(ast->rightExpression);
      ast->type = ast->rightExpression->type;
      ast->valueCategory = ValueCategory::kPrValue;
      return;
    }
    if (resolve_binary_overload(ast)) return;
    stdconv_.discardedValue(ast->leftExpression);
    ast->type = ast->rightExpression->type;
    ast->valueCategory = ast->rightExpression->valueCategory;
    return;
  }

  switch (ast->op) {
    case TokenKind::T_MINUS_GREATER_STAR:
      if (resolve_binary_overload(ast)) return;
      check_member_pointer_access(ast);
      break;

    case TokenKind::T_DOT_STAR:
      check_member_pointer_access(ast);
      break;

    case TokenKind::T_STAR:
    case TokenKind::T_SLASH:
    case TokenKind::T_PERCENT:
    case TokenKind::T_PLUS:
    case TokenKind::T_MINUS:
    case TokenKind::T_LESS_LESS:
    case TokenKind::T_GREATER_GREATER:
    case TokenKind::T_AMP:
    case TokenKind::T_CARET:
    case TokenKind::T_BAR:
      if (resolve_binary_overload(ast)) break;
      if (!require_builtin_operands(ast)) break;
      ast->type = check_builtin_operands(ast->op, ast->leftExpression,
                                         ast->rightExpression, ast->opLoc);
      break;

    case TokenKind::T_LESS_EQUAL_GREATER:
      if (resolve_binary_overload(ast)) break;
      if (!require_builtin_operands(ast)) break;
      check_three_way_comparison(ast);
      break;

    case TokenKind::T_LESS_EQUAL:
    case TokenKind::T_GREATER_EQUAL:
    case TokenKind::T_LESS:
    case TokenKind::T_GREATER:
      check_relational(ast);
      break;

    case TokenKind::T_EQUAL_EQUAL:
    case TokenKind::T_EXCLAIM_EQUAL:
      check_equality(ast);
      break;

    case TokenKind::T_AMP_AMP:
    case TokenKind::T_BAR_BAR:
      if (resolve_binary_overload(ast)) break;
      if (traits.is_vector(ast->leftExpression->type) ||
          traits.is_vector(ast->rightExpression->type)) {
        auto common = stdconv_.usualArithmeticConversion(ast->leftExpression,
                                                         ast->rightExpression);
        auto resultType = common ? vector_comparison_type(common) : nullptr;
        if (resultType && element_type_of(common)->kind() == TypeKind::kBool)
          resultType = nullptr;
        if (!resultType) {
          error(ast->firstSourceLocation(),
                std::format(
                    "invalid operands to binary expression ('{}' and '{}')",
                    to_diag_string(ast->leftExpression->type, "",
                                   check.diagnosticPrintOptions()),
                    to_diag_string(ast->rightExpression->type, "",
                                   check.diagnosticPrintOptions())));
          break;
        }
        ast->type = resultType;
        break;
      }

      if (!contextual_conversion_to_bool(ast->leftExpression) ||
          !contextual_conversion_to_bool(ast->rightExpression)) {
        error(
            ast->firstSourceLocation(),
            std::format("invalid operands to binary expression ('{}' and '{}')",
                        to_diag_string(ast->leftExpression->type, "",
                                       check.diagnosticPrintOptions()),
                        to_diag_string(ast->rightExpression->type, "",
                                       check.diagnosticPrintOptions())));
        break;
      }

      ast->type = control()->getBoolType();
      break;

    default:
      cxx_runtime_error(
          std::format("invalid operator '{}'", Token::spell(ast->op)));
  }
}

struct TypeChecker::Visitor::CheckConditionalExpression {
  Visitor& visitor;
  ConditionalExpressionAST* ast;
  bool hasConvertedOperand = false;

  TypeChecker& check;
  TypeTraits traits;
  StandardConversion& stdconv;

  CheckConditionalExpression(Visitor& visitor, ConditionalExpressionAST* ast)
      : visitor(visitor),
        ast(ast),
        check(visitor.check),
        traits(visitor.traits),
        stdconv(visitor.stdconv_) {}

  void operator()();

  [[nodiscard]] auto hasOperands() -> bool;
  [[nodiscard]] auto isDependent() -> bool;
  [[nodiscard]] auto checkVectorCondition() -> bool;
  [[nodiscard]] auto vectorCondition() -> const VectorType*;
  [[nodiscard]] auto vectorConditionalResultType(const VectorType* condition)
      -> const VectorType*;
  [[nodiscard]] auto scalarVectorConditionalResultType(
      const VectorType* condition) -> const VectorType*;
  [[nodiscard]] auto checkVectorConditionalShape(const VectorType* condition,
                                                 const VectorType* result)
      -> bool;
  void reportInvalidOperands();
  [[nodiscard]] auto checkVoidOperand() -> bool;
  [[nodiscard]] auto checkSameTypeAndValueCategory() -> bool;
  [[nodiscard]] static auto designatesVectorElement(ExpressionAST* operand)
      -> bool;
  void convertClassOperandsToBuiltinTypes();
  [[nodiscard]] auto checkArithmeticOperands() -> bool;
  [[nodiscard]] auto checkSameTypes() -> bool;
  [[nodiscard]] auto checkCompatiblePointers() -> bool;
  void convertClassOperands();
  void convertClassOperand(const ImplicitConversionSequence& conversion,
                           ExpressionAST*& operand);
  void reportMismatchedOperands();
};

void TypeChecker::Visitor::operator()(ConditionalExpressionAST* ast) {
  CheckConditionalExpression{*this, ast}();
}

void TypeChecker::Visitor::CheckConditionalExpression::operator()() {
  if (!hasOperands()) return;

  if (!ast->condition->type) return;

  if (isDependent()) {
    ast->type = visitor.dependent_type();
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  if (checkVectorCondition()) return;

  if (!check.check_bool_condition(ast->condition)) return;

  if (!ast->iftrueExpression->type || !ast->iffalseExpression->type) return;

  if (visitor.isC()) {
    stdconv.prepareOperand(ast->iftrueExpression);
    stdconv.prepareOperand(ast->iffalseExpression);
  }

  const auto trueSelected =
      stdconv.bindDesignatedFunction(ast->iftrueExpression);
  const auto falseSelected =
      stdconv.bindDesignatedFunction(ast->iffalseExpression);
  if (!trueSelected || !falseSelected) return;

  if (checkVoidOperand()) return;

  convertClassOperands();

  if (checkSameTypeAndValueCategory()) return;

  stdconv.decayOperand(ast->iftrueExpression);
  stdconv.decayOperand(ast->iffalseExpression);

  if (checkSameTypes()) return;
  if (checkArithmeticOperands()) return;
  if (checkCompatiblePointers()) return;

  reportMismatchedOperands();
}

auto TypeChecker::Visitor::CheckConditionalExpression::designatesVectorElement(
    ExpressionAST* operand) -> bool {
  return StandardConversion::nonAddressableDesignation(operand) ==
         NonAddressableDesignation::kVectorElement;
}

auto TypeChecker::Visitor::CheckConditionalExpression::hasOperands() -> bool {
  if (!ast->condition) {
    visitor.error(ast->firstSourceLocation(),
                  "expected a condition expression");
    return false;
  }

  if (!ast->iftrueExpression) {
    visitor.error(ast->firstSourceLocation(),
                  "expected an expression after '?'");
    return false;
  }

  if (!ast->iffalseExpression) {
    visitor.error(ast->firstSourceLocation(),
                  "expected an expression after ':'");
    return false;
  }

  return true;
}

auto TypeChecker::Visitor::CheckConditionalExpression::isDependent() -> bool {
  if (visitor.is_dependent_type(ast->condition->type)) return true;
  if (ast->iftrueExpression->type &&
      visitor.is_dependent_type(ast->iftrueExpression->type))
    return true;
  if (ast->iffalseExpression->type &&
      visitor.is_dependent_type(ast->iffalseExpression->type))
    return true;
  return false;
}

auto TypeChecker::Visitor::CheckConditionalExpression::checkVectorCondition()
    -> bool {
  auto condition = vectorCondition();
  if (!condition) return false;

  if (!ast->iftrueExpression->type || !ast->iffalseExpression->type)
    return true;

  stdconv.prepareOperand(ast->condition);

  auto result = vectorConditionalResultType(condition);
  if (!result) return true;

  if (!checkVectorConditionalShape(condition, result)) return true;

  ast->type = result;
  ast->valueCategory = ValueCategory::kPrValue;

  return true;
}

auto TypeChecker::Visitor::CheckConditionalExpression::vectorCondition()
    -> const VectorType* {
  auto vector = unqualified_cast<VectorType>(ast->condition->type);
  if (!vector) return nullptr;
  if (!traits.is_integral(vector->elementType())) return nullptr;
  if (visitor.isC() && vector->vectorKind() != VectorKind::kExt) return nullptr;
  return vector;
}

auto TypeChecker::Visitor::CheckConditionalExpression::
    vectorConditionalResultType(const VectorType* condition)
        -> const VectorType* {
  auto& left = ast->iftrueExpression;
  auto& right = ast->iffalseExpression;

  stdconv.prepareOperand(left);
  stdconv.prepareOperand(right);

  if (traits.is_enum(left->type) || traits.is_enum(right->type)) {
    reportInvalidOperands();
    return nullptr;
  }

  auto leftVector = unqualified_cast<VectorType>(left->type);
  auto rightVector = unqualified_cast<VectorType>(right->type);

  if (!leftVector && !rightVector)
    return scalarVectorConditionalResultType(condition);

  if (leftVector && rightVector) {
    if (!traits.is_same(leftVector, rightVector)) {
      reportInvalidOperands();
      return nullptr;
    }
    return leftVector;
  }

  auto converted = stdconv.vectorOperandConversion(left, right);
  if (!converted || !*converted) {
    reportInvalidOperands();
    return nullptr;
  }
  return unqualified_cast<VectorType>(*converted);
}

auto TypeChecker::Visitor::CheckConditionalExpression::
    scalarVectorConditionalResultType(const VectorType* condition)
        -> const VectorType* {
  auto& left = ast->iftrueExpression;
  auto& right = ast->iffalseExpression;

  auto element = traits.remove_cv(left->type);
  if (!traits.is_same(element, traits.remove_cv(right->type)))
    element = stdconv.usualArithmeticConversion(left, right);

  if (!element ||
      !traits.is_vector_element_type(element, condition->vectorKind())) {
    reportInvalidOperands();
    return nullptr;
  }

  auto result = visitor.control()->getVectorType(
      element, condition->elementCount(), condition->vectorKind());

  if (!stdconv.splatOperand(left, result) ||
      !stdconv.splatOperand(right, result)) {
    reportInvalidOperands();
    return nullptr;
  }

  return result;
}

auto TypeChecker::Visitor::CheckConditionalExpression::
    checkVectorConditionalShape(const VectorType* condition,
                                const VectorType* result) -> bool {
  if (condition->vectorKind() != result->vectorKind()) {
    visitor.error(ast->questionLoc,
                  std::format("vector condition '{}' and result '{}' are "
                              "different kinds of vector",
                              to_diag_string(ast->condition->type, "",
                                             check.diagnosticPrintOptions()),
                              to_diag_string(result, "",
                                             check.diagnosticPrintOptions())));
    return false;
  }

  if (condition->elementCount() != result->elementCount()) {
    visitor.error(ast->questionLoc,
                  std::format("vector condition '{}' and result '{}' have "
                              "different numbers of elements",
                              to_diag_string(ast->condition->type, "",
                                             check.diagnosticPrintOptions()),
                              to_diag_string(result, "",
                                             check.diagnosticPrintOptions())));
    return false;
  }

  if (traits.is_bool(condition->elementType())) return true;

  auto layout = visitor.control()->memoryLayout();
  if (layout->sizeOf(condition->elementType()) !=
      layout->sizeOf(result->elementType())) {
    visitor.error(ast->questionLoc,
                  std::format("vector condition '{}' and result '{}' have "
                              "elements of different sizes",
                              to_diag_string(ast->condition->type, "",
                                             check.diagnosticPrintOptions()),
                              to_diag_string(result, "",
                                             check.diagnosticPrintOptions())));
    return false;
  }

  return true;
}

void TypeChecker::Visitor::CheckConditionalExpression::reportInvalidOperands() {
  visitor.error(ast->questionLoc,
                std::format("invalid operands to the conditional operator "
                            "('{}' and '{}')",
                            to_diag_string(ast->iftrueExpression->type, "",
                                           check.diagnosticPrintOptions()),
                            to_diag_string(ast->iffalseExpression->type, "",
                                           check.diagnosticPrintOptions())));
}

auto TypeChecker::Visitor::CheckConditionalExpression::checkVoidOperand()
    -> bool {
  if (!traits.is_void(ast->iftrueExpression->type) &&
      !traits.is_void(ast->iffalseExpression->type))
    return false;

  if (ast_cast<ThrowExpressionAST>(stripParentheses(ast->iftrueExpression))) {
    ast->type = ast->iffalseExpression->type;
    ast->valueCategory = ast->iffalseExpression->valueCategory;
    return true;
  }

  if (ast_cast<ThrowExpressionAST>(stripParentheses(ast->iffalseExpression))) {
    ast->type = ast->iftrueExpression->type;
    ast->valueCategory = ast->iftrueExpression->valueCategory;
    return true;
  }

  if (!traits.is_same(ast->iftrueExpression->type,
                      ast->iffalseExpression->type)) {
    visitor.error(
        ast->questionLoc,
        std::format(
            "left operand to ? is '{}', but right operand is of type '{}'",
            to_diag_string(ast->iftrueExpression->type, "",
                           check.diagnosticPrintOptions()),
            to_diag_string(ast->iffalseExpression->type, "",
                           check.diagnosticPrintOptions())));
    return true;
  }

  ast->type = visitor.control()->getVoidType();
  ast->valueCategory = ValueCategory::kPrValue;

  return true;
}

void TypeChecker::Visitor::CheckConditionalExpression::convertClassOperands() {
  auto leftType = ast->iftrueExpression->type;
  auto rightType = ast->iffalseExpression->type;

  const auto hasClassOperand =
      traits.is_class_or_union(traits.remove_cv(leftType)) ||
      traits.is_class_or_union(traits.remove_cv(rightType));
  const auto sameGlvalueCategory = is_glvalue(ast->iftrueExpression) &&
                                   ast->iftrueExpression->valueCategory ==
                                       ast->iffalseExpression->valueCategory;
  const auto sameUnqualifiedType =
      traits.is_same(traits.remove_cv(leftType), traits.remove_cv(rightType));
  const auto needsClassConversion =
      hasClassOperand || (sameGlvalueCategory && sameUnqualifiedType);

  if (!visitor.isCxx()) return;
  if (!needsClassConversion) return;
  if (traits.is_same(leftType, rightType)) return;

  OverloadResolution resolution(check.unit_);

  auto conversionToOperand = [&](ExpressionAST* source, ExpressionAST* target) {
    TranslationUnit::PotentiallyEvaluatedScope unevaluated{check.unit_, false};
    auto targetType = target->type;
    if (is_glvalue(target)) {
      const Type* referenceType = traits.add_lvalue_reference(targetType);
      if (target->valueCategory == ValueCategory::kXValue)
        referenceType = traits.add_rvalue_reference(targetType);
      auto conversion =
          resolution.computeImplicitConversionSequence(source, referenceType);
      auto bindsToGlvalue =
          is_glvalue(source) || target->valueCategory == ValueCategory::kXValue;
      if (auto function = conversion.udc.function) {
        auto type = type_cast<FunctionType>(function->type());
        bindsToGlvalue = type && traits.is_reference(type->returnType());
      }
      if (conversion && conversion.binding.isDirect && bindsToGlvalue)
        return conversion;
      if (!hasClassOperand) return ImplicitConversionSequence{};
    }
    if (sameUnqualifiedType) {
      if (!is_at_least_as_cv_qualified(cv_qualifiers(targetType),
                                       cv_qualifiers(source->type)))
        return ImplicitConversionSequence{};
    } else if (traits.is_base_of(traits.remove_cv(targetType),
                                 traits.remove_cv(source->type))) {
      targetType = traits.add_cv(traits.remove_cv(targetType),
                                 cv_qualifiers(source->type));
    } else if (traits.is_base_of(traits.remove_cv(source->type),
                                 traits.remove_cv(targetType))) {
      return ImplicitConversionSequence{};
    } else {
      targetType = traits.decay(targetType);
    }
    return resolution.computeImplicitConversionSequence(source, targetType);
  };

  auto leftConversion =
      conversionToOperand(ast->iftrueExpression, ast->iffalseExpression);
  auto rightConversion =
      conversionToOperand(ast->iffalseExpression, ast->iftrueExpression);

  const auto bothConvert = bool(leftConversion) && bool(rightConversion);
  const auto ambiguous =
      leftConversion.form == ConversionSequenceForm::kAmbiguous ||
      rightConversion.form == ConversionSequenceForm::kAmbiguous;

  if (bothConvert || ambiguous) {
    visitor.error(ast->questionLoc,
                  "ambiguous conversion between conditional operands");
    return;
  }

  convertClassOperand(leftConversion, ast->iftrueExpression);
  convertClassOperand(rightConversion, ast->iffalseExpression);
}

void TypeChecker::Visitor::CheckConditionalExpression::convertClassOperand(
    const ImplicitConversionSequence& conversion, ExpressionAST*& operand) {
  if (!conversion) return;
  check.applyImplicitConversion(conversion, operand);
  hasConvertedOperand = true;
  if (is_prvalue(operand) &&
      traits.is_same(traits.remove_cv(operand->type),
                     traits.remove_cv(conversion.destinationType)))
    operand->type = conversion.destinationType;
}

auto TypeChecker::Visitor::CheckConditionalExpression::
    checkSameTypeAndValueCategory() -> bool {
  if (ast->iftrueExpression->valueCategory !=
      ast->iffalseExpression->valueCategory)
    return false;

  if (designatesVectorElement(ast->iftrueExpression) ||
      designatesVectorElement(ast->iffalseExpression))
    return false;

  if (!traits.is_same(ast->iftrueExpression->type,
                      ast->iffalseExpression->type))
    return false;

  ast->type = ast->iftrueExpression->type;
  ast->valueCategory = ast->iftrueExpression->valueCategory;

  return true;
}

auto TypeChecker::Visitor::CheckConditionalExpression::checkSameTypes()
    -> bool {
  stdconv.prepareOperand(ast->iftrueExpression);
  stdconv.prepareOperand(ast->iffalseExpression);

  auto iftrueType = ast->iftrueExpression->type;
  auto iffalseType = ast->iffalseExpression->type;

  if (!traits.is_same(traits.remove_cv(iftrueType),
                      traits.remove_cv(iffalseType)))
    return false;

  if (visitor.isCxx() && traits.is_class_or_union(iftrueType) &&
      !hasConvertedOperand && !traits.is_same(iftrueType, iffalseType))
    return false;

  ast->type =
      traits.add_cv(traits.remove_cv(iftrueType),
                    cv_qualifiers(iftrueType) | cv_qualifiers(iffalseType));
  ast->valueCategory = ValueCategory::kPrValue;

  if (traits.is_class_or_union(traits.remove_cv(ast->type))) {
    (void)visitor.implicit_conversion(ast->iftrueExpression, ast->type);
    (void)visitor.implicit_conversion(ast->iffalseExpression, ast->type);
  }

  return true;
}

void TypeChecker::Visitor::CheckConditionalExpression::
    convertClassOperandsToBuiltinTypes() {
  if (!traits.is_class_or_union(ast->iftrueExpression->type) &&
      !traits.is_class_or_union(ast->iffalseExpression->type))
    return;

  OverloadResolution resolution{check.unit_};
  resolution.setAccessingScope(check.scope());
  auto conversions = resolution.resolveConditionalOperands(
      ast->iftrueExpression, ast->iffalseExpression);
  if (!conversions) return;
  visitor.convert_class_operand(std::move(conversions->left),
                                ast->iftrueExpression);
  visitor.convert_class_operand(std::move(conversions->right),
                                ast->iffalseExpression);
}

auto TypeChecker::Visitor::CheckConditionalExpression::checkArithmeticOperands()
    -> bool {
  convertClassOperandsToBuiltinTypes();

  if (!traits.is_arithmetic_or_unscoped_enum(ast->iftrueExpression->type))
    return false;
  if (!traits.is_arithmetic_or_unscoped_enum(ast->iffalseExpression->type))
    return false;

  ast->type = stdconv.usualArithmeticConversion(ast->iftrueExpression,
                                                ast->iffalseExpression);

  if (!ast->type) return false;

  if (!stdconv.convertImplicitly(ast->iftrueExpression, ast->type))
    return false;
  if (!stdconv.convertImplicitly(ast->iffalseExpression, ast->type))
    return false;

  ast->valueCategory = ValueCategory::kPrValue;

  return true;
}

auto TypeChecker::Visitor::CheckConditionalExpression::checkCompatiblePointers()
    -> bool {
  auto isPointerOperand = [this](ExpressionAST* operand) {
    if (traits.is_pointer(operand->type)) return true;
    if (traits.is_member_pointer(operand->type)) return true;
    return visitor.isC() && traits.is_block_pointer(operand->type);
  };

  if (!isPointerOperand(ast->iftrueExpression) &&
      !isPointerOperand(ast->iffalseExpression))
    return false;

  stdconv.prepareOperand(ast->iftrueExpression);
  stdconv.prepareOperand(ast->iffalseExpression);

  ast->type = stdconv.compositePointerType(ast->iftrueExpression,
                                           ast->iffalseExpression);

  ast->valueCategory = ValueCategory::kPrValue;

  if (!ast->type) return false;

  if (!visitor.implicit_conversion(ast->iftrueExpression, ast->type))
    return false;
  if (!visitor.implicit_conversion(ast->iffalseExpression, ast->type))
    return false;

  return true;
}

void TypeChecker::Visitor::CheckConditionalExpression::
    reportMismatchedOperands() {
  auto iftrueType =
      ast->iftrueExpression ? ast->iftrueExpression->type : nullptr;

  auto iffalseType =
      ast->iffalseExpression ? ast->iffalseExpression->type : nullptr;

  visitor.error(
      ast->questionLoc,
      std::format(
          "left operand to ? is '{}', but right operand is of type '{}'",
          to_diag_string(iftrueType, "", check.diagnosticPrintOptions()),
          to_diag_string(iffalseType, "", check.diagnosticPrintOptions())));
}

void TypeChecker::Visitor::operator()(YieldExpressionAST* ast) {
  if (!ast->expression) {
    error(ast->firstSourceLocation(), "expected an expression");
    return;
  }

  if (!ast->type) ast->type = ast->expression->type;

  if (ast->valueCategory == ValueCategory::kNone)
    ast->valueCategory = ast->expression->valueCategory;
}

void TypeChecker::Visitor::operator()(ThrowExpressionAST* ast) {
  ast->type = control()->getVoidType();
  ast->valueCategory = ValueCategory::kPrValue;

  if (!ast->expression || !ast->expression->type) return;
  if (is_dependent_type(ast->expression->type)) return;
  if (!stdconv_.bindDesignatedFunction(ast->expression)) return;

  check.treatMoveEligibleOperandAsRvalue(ast->expression,
                                         /*isThrowOperand=*/true);
  stdconv_.decayOperand(ast->expression);

  auto exceptionObjectType =
      traits.remove_cv(traits.remove_reference(ast->expression->type));

  if (!implicit_conversion(ast->expression, exceptionObjectType)) {
    error(ast->expression->firstSourceLocation(),
          std::format("cannot copy-initialize an exception object of type "
                      "'{}' from an expression of type '{}'",
                      to_diag_string(exceptionObjectType, "",
                                     check.diagnosticPrintOptions()),
                      to_diag_string(ast->expression->type, "",
                                     check.diagnosticPrintOptions())));
    return;
  }

  check.useConversionFunction(ast->expression);
  check.checkPotentiallyInvokedDestructor(
      exceptionObjectType, ast->expression->firstSourceLocation());
}

void TypeChecker::Visitor::operator()(AssignmentExpressionAST* ast) {
  if (!ast->leftExpression) {
    error(ast->firstSourceLocation(), "expected a left operand");
    return;
  }

  if (!ast->rightExpression) {
    error(ast->firstSourceLocation(), "expected a right operand");
    return;
  }

  auto braced = ast_cast<BracedInitListAST>(ast->rightExpression);
  if (!ast->leftExpression->type || (!ast->rightExpression->type && !braced))
    return;

  if (is_dependent_type(ast->leftExpression->type) ||
      is_dependent_type(ast->rightExpression->type) ||
      isDependent(check.unit_, ast->rightExpression)) {
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  if (resolve_assignment_overload(ast)) return;

  if (isCxx() && traits.is_class_or_union(ast->leftExpression->type) &&
      !braced) {
    error(ast->opLoc,
          std::format("cannot assign expression of type '{}' to '{}'",
                      to_diag_string(ast->rightExpression->type, "",
                                     check.diagnosticPrintOptions()),
                      to_diag_string(ast->leftExpression->type, "",
                                     check.diagnosticPrintOptions())));
    return;
  }

  if (!assignsAcrossAddressSpaces(ast->leftExpression->type)) {
    error(ast->opLoc,
          std::format("no viable assignment operator for an object of type "
                      "'{}'",
                      to_diag_string(ast->leftExpression->type, "",
                                     check.diagnosticPrintOptions())));
    return;
  }

  auto valueType = assignedValueType(ast->leftExpression->type);

  if (braced) {
    check.check_list_initialization(
        valueType, ast->rightExpression,
        InitializationKind::kCopyListInitialization);
    if (!braced->type) return;
  }

  if (!check_modifiable_lvalue(ast->leftExpression, ast->opLoc, "assign to"))
    return;

  ast->type = ast->leftExpression->type;

  if (isC()) {
    ast->type = traits.remove_cv(traits.remove_atomic(ast->type));
    ast->valueCategory = ValueCategory::kPrValue;
  } else {
    ast->valueCategory = ast->leftExpression->valueCategory;
  }

  if (braced) return;

  if (!implicit_conversion(ast->rightExpression, valueType)) {
    if (!ast->rightExpression->type) return;

    error(ast->opLoc,
          std::format(
              "cannot assign expression of type '{}' to '{}'",
              to_diag_string(ast->rightExpression->type, "",
                             check.diagnosticPrintOptions()),
              to_diag_string(ast->type, "", check.diagnosticPrintOptions())));
  }
}

void TypeChecker::Visitor::operator()(TargetExpressionAST* ast) {
  if (!ast->type) ast->type = control()->getVoidType();
  if (ast->valueCategory == ValueCategory::kNone)
    ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(RightExpressionAST* ast) {
  if (!ast->type) ast->type = control()->getVoidType();
  if (ast->valueCategory == ValueCategory::kNone)
    ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(CompoundAssignmentExpressionAST* ast) {
  if (!ast->targetExpression) {
    error(ast->firstSourceLocation(), "expected a target expression");
    return;
  }

  if (!ast->rightExpression) {
    error(ast->firstSourceLocation(), "expected a right operand");
    return;
  }

  if (!ast->leftExpression) {
    error(ast->firstSourceLocation(), "expected a synthesized left operand");
    return;
  }

  ast->leftExpression = stripImplicitCasts(ast->leftExpression);
  ast->adjustExpression = stripImplicitCasts(ast->adjustExpression);

  auto braced = ast_cast<BracedInitListAST>(ast->rightExpression);
  if (!ast->targetExpression->type || (!ast->rightExpression->type && !braced))
    return;

  if (is_dependent_type(ast->targetExpression->type) ||
      is_dependent_type(ast->rightExpression->type) ||
      isDependent(check.unit_, ast->rightExpression)) {
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  if (resolve_compound_assignment_overload(ast)) return;

  if (braced) {
    error(braced->firstSourceLocation(),
          "invalid use of braced-init-list in compound assignment");
    return;
  }

  if (!check_modifiable_lvalue(ast->targetExpression, ast->opLoc, "assign to"))
    return;

  ast->leftExpression->type = ast->targetExpression->type;
  ast->leftExpression->valueCategory = ast->targetExpression->valueCategory;
  ast->type = ast->targetExpression->type;

  if (isCxx()) {
    ast->valueCategory = ValueCategory::kLValue;
  } else {
    ast->type = traits.remove_cv(traits.remove_atomic(ast->type));
    ast->valueCategory = ValueCategory::kPrValue;
  }

  auto resultType = check_builtin_operands(ast->op, ast->leftExpression,
                                           ast->rightExpression, ast->opLoc);
  if (!resultType) return;

  if (!ast->adjustExpression) return;
  ast->adjustExpression->type = resultType;
  if (!implicit_conversion(ast->adjustExpression,
                           traits.adjusted_cv_type(ast->type))) {
    error(ast->opLoc,
          std::format(
              "assigning to '{}' from incompatible type '{}'",
              to_diag_string(ast->type, "", check.diagnosticPrintOptions()),
              to_diag_string(resultType, "", check.diagnosticPrintOptions())));
  }
}

void TypeChecker::Visitor::operator()(PackExpansionExpressionAST* ast) {
  check(&ast->expression);
  if (ast->expression) {
    ast->type = ast->expression->type;
    ast->valueCategory = ast->expression->valueCategory;
  }
}

void TypeChecker::Visitor::operator()(DesignatedInitializerClauseAST* ast) {
  if (!ast->initializer) {
    error(ast->firstSourceLocation(), "expected an initializer");
    return;
  }

  if (!ast->type) ast->type = ast->initializer->type;

  if (ast->valueCategory == ValueCategory::kNone)
    ast->valueCategory = ast->initializer->valueCategory;
}

void TypeChecker::Visitor::operator()(TypeTraitExpressionAST* ast) {
  ast->type = control()->getBoolType();
  if (ast->typeTrait == BuiltinTypeTraitKind::T___ARRAY_RANK) {
    ast->type = control()->getSizeType();
    if (!ast->typeIdList || ast->typeIdList->next) {
      error(ast->typeTraitLoc, "expected one type argument to '__array_rank'");
      return;
    }
  }
  auto interp = ASTInterpreter{check.unit_, check.scope_};
  auto value = interp.evaluate(ast);
  if (value.has_value()) {
    ast->value = interp.toInt(*value);
  }
}

void TypeChecker::Visitor::operator()(ConditionExpressionAST* ast) {
  if (!ast->initializer) {
    error(ast->firstSourceLocation(), "expected an initializer expression");
    return;
  }

  check.check_condition_declaration(ast);
}

void TypeChecker::Visitor::operator()(EqualInitializerAST* ast) {
  if (!ast->expression) {
    error(ast->firstSourceLocation(), "expected an initializer expression");
    return;
  }

  ast->type = ast->expression->type;
  ast->valueCategory = ast->expression->valueCategory;
}

void TypeChecker::Visitor::operator()(BracedInitListAST* ast) {
  if (ast->valueCategory == ValueCategory::kNone)
    ast->valueCategory = ValueCategory::kPrValue;
}

void TypeChecker::Visitor::operator()(ParenInitializerAST* ast) {
  if (!ast->expressionList || ast->expressionList->next) return;
  if (!ast->expressionList->value) return;

  ast->type = ast->expressionList->value->type;
  ast->valueCategory = ast->expressionList->value->valueCategory;
}

auto TypeChecker::Visitor::implicit_conversion(
    ExpressionAST*& expr, const Type* destinationType,
    InitializationKind initializationKind) -> bool {
  if (!expr || !expr->type) return false;
  if (!destinationType) return false;

  if (in_template()) {
    if (is_dependent_type(expr->type) || is_dependent_type(destinationType))
      return true;
  }

  stdconv_.setAccessingScope(scope());

  return stdconv_.convertImplicitly(expr, destinationType, initializationKind);
}

auto TypeChecker::Visitor::contextual_conversion_to_bool(ExpressionAST*& expr)
    -> bool {
  if (auto promotion = ast_cast<ImplicitCastExpressionAST>(expr);
      promotion &&
      promotion->castKind == ImplicitCastKind::kIntegralPromotion &&
      yieldsTruthValue(promotion->expression)) {
    expr = promotion->expression;
    return true;
  }
  return implicit_conversion(expr, control()->getBoolType(),
                             InitializationKind::kDirectInitialization);
}

void TypeChecker::Visitor::report_unresolved_qualified_id(
    IdExpressionAST* ast) {
  auto scope = ast->nestedNameSpecifier->symbol;
  if (!scope) return;

  const auto name = to_diag_string(get_name(control(), ast->unqualifiedId));
  std::string scopeName;
  if (!symbol_cast<NamespaceSymbol>(scope))
    scopeName = std::format("'{}'", to_diag_string(scope->name()));
  else if (!scope->parent())
    scopeName = "the global namespace";
  else
    scopeName = std::format("namespace '{}'", to_diag_string(scope));
  error(get_name_location(ast),
        std::format("no member named '{}' in {}", name, scopeName));
}

void TypeChecker::Visitor::report_unresolved_id(IdExpressionAST* ast) {
  const auto name = get_lookup_name(control(), ast->unqualifiedId);
  const auto spelling = to_diag_string(name);

  auto identifier = name_cast<Identifier>(name);
  if (identifier &&
      contains(builtinSignatureOf(identifier->builtinFunction()).flags,
               BuiltinFlags::kCplusplus)) {
    error(get_name_location(ast),
          std::format("builtin function '{}' is only available in C++",
                      spelling));
  } else if (spelling.starts_with("__builtin_")) {
    error(get_name_location(ast),
          std::format("unknown builtin function '{}'", spelling));
  } else {
    error(get_name_location(ast),
          std::format("use of undeclared identifier '{}'", spelling));
  }
}

auto calledFunction(ExpressionAST* expression) -> CalledFunction {
  auto call = ast_cast<CallExpressionAST>(expression);
  if (!call) return {};

  auto base = stripParentheses(call->baseExpression);

  if (auto id = ast_cast<IdExpressionAST>(base))
    return {base, symbol_cast<FunctionSymbol>(id->symbol)};

  if (auto member = ast_cast<MemberExpressionAST>(base))
    return {base, symbol_cast<FunctionSymbol>(member->symbol)};

  return {};
}

namespace {
struct InvokedFunction {
  TranslationUnit* unit;

  [[nodiscard]] auto operator()(CallExpressionAST* ast) -> FunctionSymbol* {
    if (auto function = calledFunction(ast).function) return function;
    if (ast->constructorSymbol) return ast->constructorSymbol;
    auto traits = unit->typeTraits();
    if (!type_cast<FunctionType>(
            traits.remove_pointer(ast->baseExpression->type)))
      return nullptr;
    auto value = ASTInterpreter{unit}.evaluate(ast->baseExpression);
    if (!value) return nullptr;
    auto address = std::get_if<std::shared_ptr<ConstAddress>>(&*value);
    if (!address || !*address) return nullptr;
    return symbol_cast<FunctionSymbol>((*address)->symbol());
  }

  auto operator()(ImplicitCastExpressionAST* ast) -> FunctionSymbol* {
    return ast->conversionFunction;
  }

  auto operator()(TypeConstructionAST* ast) -> FunctionSymbol* {
    return ast->constructorSymbol;
  }

  auto operator()(BracedTypeConstructionAST* ast) -> FunctionSymbol* {
    return ast->constructorSymbol;
  }

  auto operator()(BinaryExpressionAST* ast) -> FunctionSymbol* {
    return ast->symbol;
  }

  auto operator()(AssignmentExpressionAST* ast) -> FunctionSymbol* {
    return ast->symbol;
  }

  auto operator()(CompoundAssignmentExpressionAST* ast) -> FunctionSymbol* {
    return ast->symbol;
  }

  auto operator()(PostIncrExpressionAST* ast) -> FunctionSymbol* {
    return ast->symbol;
  }

  auto operator()(UnaryExpressionAST* ast) -> FunctionSymbol* {
    return ast->symbol;
  }

  auto operator()(SubscriptExpressionAST* ast) -> FunctionSymbol* {
    return ast->symbol;
  }

  auto operator()(ThreeWayComparisonExpressionAST* ast) -> FunctionSymbol* {
    return ast->comparison ? ast->comparison->symbol : nullptr;
  }

  auto operator()(ExpressionAST*) -> FunctionSymbol* { return nullptr; }
};

[[nodiscard]] auto invokedFunction(TranslationUnit* unit,
                                   ExpressionAST* expression)
    -> FunctionSymbol* {
  if (!expression) return nullptr;
  return visit(InvokedFunction{unit}, expression);
}
}  // namespace

auto stripParentheses(ExpressionAST* expr) -> ExpressionAST* {
  while (auto nested = ast_cast<NestedExpressionAST>(expr))
    expr = nested->expression;
  return loweredSplice(expr);
}

auto stripImplicitCasts(ExpressionAST* expr) -> ExpressionAST* {
  while (auto cast = ast_cast<ImplicitCastExpressionAST>(expr))
    expr = cast->expression;
  return expr;
}

auto isUntypedAfterError(ExpressionAST* expr) -> bool {
  if (!expr) return false;
  if (expr->type) return false;
  if (ast_cast<BracedInitListAST>(expr)) return false;
  if (ast_cast<DesignatedInitializerClauseAST>(expr)) return false;
  if (ast_cast<PackExpansionExpressionAST>(expr)) return false;
  return true;
}

auto fold_concept_id(TranslationUnit* unit, ExpressionAST* ast)
    -> ExpressionAST* {
  auto idExpression = ast_cast<IdExpressionAST>(ast);
  if (!idExpression) return ast;

  auto conceptSymbol = symbol_cast<ConceptSymbol>(idExpression->symbol);
  if (!conceptSymbol) return ast;

  auto templateId = ast_cast<SimpleTemplateIdAST>(idExpression->unqualifiedId);
  if (!templateId) return ast;
  if (hasDependentTemplateArguments(unit, templateId)) return ast;

  auto satisfied = ASTRewriter::evaluateConcept(
      unit, conceptSymbol, templateId->templateArgumentList);
  if (!satisfied.has_value()) return ast;

  auto folded = ConstExpressionAST::create(unit->arena());
  folded->expression = idExpression;
  folded->constValue =
      unit->arena()->make<ConstValue>(static_cast<std::intmax_t>(*satisfied));
  folded->type = unit->control()->getBoolType();
  folded->valueCategory = ValueCategory::kPrValue;
  return folded;
}

TypeChecker::TypeChecker(TranslationUnit* unit) : unit_(unit) {}

auto TypeChecker::translationUnit() const -> TranslationUnit* { return unit_; }

auto TypeChecker::diagnosticPrintOptions() const -> TypePrintOptions {
  return {.declarationScope = scope_, .unit = unit_};
}

void TypeChecker::operator()(ExpressionAST** ast) { check(ast); }

namespace {

struct DesignatesVolatileOperand {
  const TypeTraits& traits;

  [[nodiscard]] auto isVolatile(ExpressionAST* operand) const -> bool {
    return operand && traits.is_volatile(operand->type);
  }

  [[nodiscard]] auto operator()(ExpressionAST*) const -> bool { return false; }

  [[nodiscard]] auto operator()(NestedExpressionAST* ast) const -> bool {
    return isVolatile(ast->expression);
  }

  [[nodiscard]] auto operator()(AssignmentExpressionAST* ast) const -> bool {
    return isVolatile(ast->leftExpression);
  }

  [[nodiscard]] auto operator()(CompoundAssignmentExpressionAST* ast) const
      -> bool {
    return isVolatile(ast->targetExpression);
  }

  [[nodiscard]] auto operator()(UnaryExpressionAST* ast) const -> bool {
    return isVolatile(ast->expression);
  }

  [[nodiscard]] auto operator()(MemberExpressionAST* ast) const -> bool {
    return isVolatile(ast->baseExpression);
  }

  [[nodiscard]] auto operator()(ImplicitCastExpressionAST* ast) const -> bool {
    return isVolatile(ast->expression);
  }

  [[nodiscard]] auto operator()(ConditionalExpressionAST* ast) const -> bool {
    if (isVolatile(ast->iftrueExpression)) return true;
    return isVolatile(ast->iffalseExpression);
  }

  [[nodiscard]] auto operator()(BinaryExpressionAST* ast) const -> bool {
    if (ast->op == TokenKind::T_COMMA) return isVolatile(ast->rightExpression);
    if (ast->op == TokenKind::T_DOT_STAR)
      return isVolatile(ast->leftExpression);
    return false;
  }
};

struct DesignatesAutomaticBlockLiteral {
  const TypeTraits& traits;

  [[nodiscard]] auto designates(ExpressionAST* operand) const -> bool {
    return operand && visit(*this, operand);
  }

  [[nodiscard]] auto operator()(ExpressionAST*) const -> bool { return false; }

  [[nodiscard]] auto operator()(BlockLiteralExpressionAST* ast) const -> bool {
    return ast->symbol && !traits.has_static_storage_duration(ast->symbol);
  }

  [[nodiscard]] auto operator()(NestedExpressionAST* ast) const -> bool {
    return designates(ast->expression);
  }

  [[nodiscard]] auto operator()(ImplicitCastExpressionAST* ast) const -> bool {
    return designates(ast->expression);
  }

  [[nodiscard]] auto operator()(CastExpressionAST* ast) const -> bool {
    return designates(ast->expression);
  }

  [[nodiscard]] auto operator()(CppCastExpressionAST* ast) const -> bool {
    return designates(ast->expression);
  }

  [[nodiscard]] auto operator()(ConditionalExpressionAST* ast) const -> bool {
    if (designates(ast->iftrueExpression)) return true;
    return designates(ast->iffalseExpression);
  }

  [[nodiscard]] auto operator()(BinaryExpressionAST* ast) const -> bool {
    if (ast->op != TokenKind::T_COMMA) return false;
    return designates(ast->rightExpression);
  }
};

}  // namespace

auto TypeChecker::introducesVolatileExpression(ExpressionAST* ast) const
    -> bool {
  auto layout = unit_->control()->memoryLayout();
  if (!layout || layout->deviceProfile() != DeviceProfile::kVulkan11F32)
    return false;
  auto traits = unit_->typeTraits();
  if (!traits.is_volatile(ast->type)) return false;
  return !visit(DesignatesVolatileOperand{traits}, ast);
}

void TypeChecker::check(ExpressionAST** ast) {
  if (!ast || !*ast) return;
  visit(Visitor{*this}, *ast);
  if (unit_->language() == LanguageKind::kC && yieldsTruthValue(*ast))
    StandardConversion{unit_, true}.promoteOperand(*ast);
  if (introducesVolatileExpression(*ast))
    unit_->error((*ast)->firstSourceLocation(),
                 "volatile-qualified expressions are not supported by the "
                 "device profile");
  if (unit_->isPotentiallyEvaluated() && is_prvalue(*ast)) {
    unit_->typeTraits().require_complete_class((*ast)->type);
    ASTRewriter::requireDestructorOfType(unit_, (*ast)->type);
  }
  evaluateImmediateInvocation(ast);
}

void TypeChecker::check_constant_expression(
    ExpressionAST* ast, const std::optional<ConstValue>& value,
    std::string_view construct) {
  if (value || !ast) return;
  if (unit_->language() == LanguageKind::kC) return;
  if (unit_->isTemplatedContext()) return;
  if (isUntypedAfterError(ast) || isDependent(unit_, ast)) return;
  if (unit_->diagnosticsClient()->hasErrorWithin(ast->firstSourceLocation(),
                                                 ast->lastSourceLocation()))
    return;
  error(ast->firstSourceLocation(),
        std::format("{} is not a constant expression", construct));
}

void TypeChecker::check(DeclarationAST* ast) {
  if (auto constevalBlock = ast_cast<ConstevalBlockDeclarationAST>(ast)) {
    check_consteval_block(constevalBlock);
    return;
  }
  auto staticAssert = ast_cast<StaticAssertDeclarationAST>(ast);
  if (!staticAssert) return;
  TranslationUnit::ImmediateFunctionContextScope immediate{unit_, true};
  Visitor{*this}.check_static_assert(staticAssert);
}

void TypeChecker::check_consteval_block(ConstevalBlockDeclarationAST* ast) {
  auto closure = ast->symbol ? ast->symbol->closureType() : nullptr;
  if (!closure) return;
  if (unit_->diagnosticsClient()->hasErrorWithin(ast->firstSourceLocation(),
                                                 ast->lastSourceLocation()))
    return;
  ASTInterpreter interp{unit_, scope_};
  interp.setConstevalBlock(ast);
  if (interp.evaluateCall(closure->functionCallOperator(), {})) return;
  if (unit_->diagnosticsClient()->hasErrorWithin(ast->firstSourceLocation(),
                                                 ast->lastSourceLocation()))
    return;
  error(ast->constevalLoc,
        "the expression corresponding to a consteval-block-declaration is "
        "not a constant expression");
}

void TypeChecker::bind_template_parameter_base_initializers(
    FunctionBodyAST* ast) {
  auto functionSymbol = symbol_cast<FunctionSymbol>(scope_);
  if (!functionSymbol || !functionSymbol->isConstructor()) return;

  auto classSymbol = symbol_cast<ClassSymbol>(functionSymbol->parent());
  if (!classSymbol) return;

  auto control = unit_->control();

  for (auto memInit : ListView{ctor_initializers(ast)}) {
    if (memInit->symbol) continue;

    auto unqualifiedId = memInitializerId(memInit);

    auto name = get_name(control, ast_cast<NameIdAST>(unqualifiedId));
    if (!name) continue;

    for (auto base : classSymbol->baseClasses()) {
      if (base->name() != name) continue;
      if (!symbol_cast<TypeParameterSymbol>(base->symbol())) continue;
      memInit->symbol = base;
      break;
    }

    for (Symbol* scope = functionSymbol; scope && !memInit->symbol;
         scope = scope->parent()) {
      auto parameters = template_parameters_of(scope);
      if (!parameters) continue;
      for (auto candidate : parameters->find(name)) {
        auto typeParameter = symbol_cast<TypeParameterSymbol>(candidate);
        if (!typeParameter) continue;
        memInit->symbol = typeParameter;
        break;
      }
    }
  }
}

struct TypeChecker::CheckMemInitializers {
  TypeChecker& check;
  FunctionBodyAST* ast;
  FunctionSymbol* functionSymbol;
  ClassSymbol* classSymbol;
  ArrayCopyPolicy arrayCopyPolicy;

  TranslationUnit* unit;
  Control* control;
  Arena* pool;
  TypeTraits traits;

  std::unordered_set<Symbol*> explicitlyInitialized;
  MemInitializerAST* delegatingInit = nullptr;

  std::vector<MemInitializerAST*> written;
  std::vector<MemInitializerAST*> writtenOrder;
  List<MemInitializerAST*>* initializers = nullptr;
  List<MemInitializerAST*>* newList = nullptr;
  List<MemInitializerAST*>** newTail = nullptr;
  std::unordered_map<MemInitializerAST*, int> canonicalPos;
  int position = 0;

  CheckMemInitializers(TypeChecker& check, FunctionBodyAST* ast,
                       FunctionSymbol* functionSymbol, ClassSymbol* classSymbol,
                       ArrayCopyPolicy arrayCopyPolicy)
      : check(check),
        ast(ast),
        functionSymbol(functionSymbol),
        classSymbol(classSymbol),
        arrayCopyPolicy(arrayCopyPolicy),
        unit(check.unit_),
        control(check.unit_->control()),
        pool(check.unit_->arena()),
        traits(check.unit_->typeTraits()),
        newTail(&newList) {}

  void operator()();

  void resolveWrittenInitializer(MemInitializerAST* memInit);
  void resolveDelegatingConstructor(MemInitializerAST* memInit);
  [[nodiscard]] auto findMember(MemInitializerAST* memInit, const Name* name,
                                NestedNameSpecifierAST* qualifier,
                                bool namesBaseClassType,
                                const ClassType* qualifiedType) -> Symbol*;
  [[nodiscard]] auto findInAnonymousMember(ClassSymbol* enclosing,
                                           const Name* name) -> FieldSymbol*;
  void checkMemberInitialization(MemInitializerAST* memInit, Symbol* member);
  void checkScalarMemberInitializer(ExpressionAST*& initializer,
                                    const Type* targetType);

  void completeResolvedConstructorCall(MemInitializerAST* memInit);
  void foldImmediateConstruction(MemInitializerAST* memInit);
  void initializeMember(MemInitializerAST* memInit, Symbol* member);
  [[nodiscard]] auto initializedEntity(const Type* type, Symbol* subobject,
                                       SourceLocation location) const
      -> InitializedEntity;
  void checkArrayMemberInitialization(MemInitializerAST* memInit,
                                      FieldSymbol* field);
  void requireMemInitializerDefinitions();
  void checkPotentiallyInvokedDestructors();

  void buildCanonicalOrder();
  void appendVirtualBaseInitializers();
  void appendBaseClassInitializers();
  void appendDefaultInitialization(Symbol* subobject, const Type* type);
  void appendFieldInitializers();
  void appendFieldInitializers(ClassSymbol* owner);
  void appendAnonymousMemberInitializers(FieldSymbol* field);
  void appendVariantMemberInitializers(ClassSymbol* unionSymbol);
  void warnOnDeclarationOrder();

  void append(MemInitializerAST* node) {
    canonicalPos[node] = position++;
    *newTail = make_list_node<MemInitializerAST>(pool, node);
    newTail = &(*newTail)->next;
  }

  [[nodiscard]] auto take(Symbol* member) -> MemInitializerAST* {
    for (auto& node : written) {
      if (node && node->symbol == member) return std::exchange(node, nullptr);
    }
    return nullptr;
  }

  [[nodiscard]] static auto isVariantMember(FieldSymbol* member) -> bool {
    if (!member) return false;
    auto owner = symbol_cast<ClassSymbol>(member->parent());
    return owner && owner->isUnion();
  }

  [[nodiscard]] auto takeVirtualBase(ClassSymbol* virtualBase)
      -> MemInitializerAST* {
    for (auto& node : written) {
      if (node && designatedVirtualBase(node) == virtualBase)
        return std::exchange(node, nullptr);
    }
    return nullptr;
  }

  [[nodiscard]] auto requiresExplicitInitializer(const Type* type) -> bool {
    auto classType =
        type_cast<ClassType>(traits.remove_cv(traits.remove_all_extents(type)));
    if (!classType) return false;
    auto cls = classType->symbol();
    if (!cls || !cls->name()) return false;
    if (isDependent(unit, type)) return false;
    auto resolution = OverloadResolution{unit}.resolveConstructor(
        cls->resolvedDefinition(), {});
    return resolution.failure ==
           ConstructorSelectionFailure::kNoViableConstructor;
  }

  [[nodiscard]] auto defaultInitializationIsIllFormed(const Type* type)
      -> bool {
    if (traits.is_reference(type)) return true;
    if (!traits.is_const(type)) return false;
    return !traits.is_const_default_constructible(type);
  }

  void reportUninitializableMember(const Type* type, FieldSymbol* field) {
    check.error(
        functionSymbol->location(),
        std::format("constructor for '{}' must explicitly initialize the {} "
                    "member '{}'",
                    to_diag_string(classSymbol->type(), "",
                                   check.diagnosticPrintOptions()),
                    traits.is_reference(type) ? "reference" : "const",
                    to_diag_string(field->name())));
  }

  void reportMissingInitializer(Symbol* subobject, const Type* type) {
    auto entity =
        std::format("base class '{}'",
                    to_diag_string(type, "", check.diagnosticPrintOptions()));
    if (auto field = symbol_cast<FieldSymbol>(subobject))
      entity = std::format("member '{}'", to_diag_string(field->name()));
    check.error(
        functionSymbol->location(),
        std::format("constructor for '{}' must explicitly initialize the {} "
                    "which does not have a default constructor",
                    to_diag_string(classSymbol->type(), "",
                                   check.diagnosticPrintOptions()),
                    entity));
  }

  [[nodiscard]] auto designatedVirtualBase(MemInitializerAST* node)
      -> ClassSymbol* {
    ClassSymbol* vbase = nullptr;
    if (auto base = symbol_cast<BaseClassSymbol>(node->symbol)) {
      if (base->isVirtual()) vbase = symbol_cast<ClassSymbol>(base->symbol());
    } else if (auto cls = symbol_cast<ClassSymbol>(node->symbol)) {
      if (cls != classSymbol && cls != classSymbol->definition()) vbase = cls;
    }
    return vbase ? vbase->resolvedDefinition() : nullptr;
  }

  [[nodiscard]] auto ownsAnonymousMember(FieldSymbol* field, Symbol* member)
      -> bool {
    auto fieldClass = unqualified_cast<ClassType>(field->type());
    if (!fieldClass) return false;
    for (auto parent = member->parent(); parent; parent = parent->parent()) {
      auto parentClass = symbol_cast<ClassSymbol>(parent);
      if (!parentClass) return false;
      if (parentClass == fieldClass->symbol()) return true;
      if (parentClass->name()) return false;
    }
    return false;
  }

  [[nodiscard]] auto initializesAnonymousMember(FieldSymbol* field) -> bool {
    return std::ranges::any_of(written, [&](MemInitializerAST* node) {
      return node && ownsAnonymousMember(field, node->symbol);
    });
  }

  [[nodiscard]] auto makeClassNsdmiInit(FieldSymbol* field,
                                        ExpressionAST* initializer)
      -> MemInitializerAST*;
  [[nodiscard]] auto makeNsdmiInit(FieldSymbol* field,
                                   ExpressionAST* initializer)
      -> MemInitializerAST*;

  [[nodiscard]] auto defaultMemberInitializerContext(FieldSymbol* field) const
      -> DefaultInitializerContext {
    return {.location = functionSymbol->location(),
            .scope = functionSymbol,
            .entity = field};
  }
};

void TypeChecker::check_mem_initializers(FunctionBodyAST* ast,
                                         ArrayCopyPolicy arrayCopyPolicy) {
  if (!unit_->config().checkTypes) return;

  auto functionSymbol = symbol_cast<FunctionSymbol>(scope_);
  if (!functionSymbol) return;

  if (!functionSymbol->isConstructor()) return;

  auto classSymbol = symbol_cast<ClassSymbol>(functionSymbol->parent());
  if (!classSymbol) return;

  CheckMemInitializers{*this, ast, functionSymbol, classSymbol,
                       arrayCopyPolicy}();
}

void TypeChecker::CheckMemInitializers::operator()() {
  initializers = ctor_initializers(ast);
  for (auto written : ListView{initializers}) {
    auto initializer = memInitializerClause(pool, written);
    written->initialization.expression = initializer;
    (void)initializerListSlot(pool, initializer);
    resolveWrittenInitializer(written);
  }

  for (auto memInit : ListView{initializers})
    foldImmediateConstruction(memInit);

  if (delegatingInit && initializers->next) {
    check.error(
        delegatingInit->firstSourceLocation(),
        "an initializer for a delegating constructor must appear alone");
  }

  if (!delegatingInit) {
    buildCanonicalOrder();
    initializers = newList;
    warnOnDeclarationOrder();
  }

  checkPotentiallyInvokedDestructors();

  functionSymbol->setConstructorInitializers(initializers);
  Binder{unit}.synthesizeCompleteObjectCtor(functionSymbol);

  requireMemInitializerDefinitions();
}

void TypeChecker::CheckMemInitializers::checkArrayMemberInitialization(
    MemInitializerAST* memInit, FieldSymbol* field) {
  if (auto braced = ast_cast<BracedMemInitializerAST>(memInit)) {
    if (braced->bracedInitList) {
      check.check_braced_init_list(
          field->type(), braced->bracedInitList,
          InitializationKind::kDirectListInitialization);
    }
    return;
  }

  auto paren = ast_cast<ParenMemInitializerAST>(memInit);
  if (!paren) return;

  auto initializer = memInitializerClause(pool, memInit);
  memInit->constructor = check.check_member_initialization(
      field, initializer, InitializationKind::kDirectInitialization,
      arrayCopyPolicy);
  if (ast_cast<BracedInitListAST>(initializer))
    paren->initialization.expression = initializer;
}

void TypeChecker::CheckMemInitializers::foldImmediateConstruction(
    MemInitializerAST* memInit) {
  auto constructor = memInit->constructor;
  if (!constructor || !constructor->isConsteval()) return;

  auto cls = symbol_cast<ClassSymbol>(constructor->parent());
  if (!cls) return;

  auto slot = memInitializerListSlot(memInit);
  if (!slot) return;

  auto initializer = ParenInitializerAST::create(pool);
  initializer->expressionList = *slot;
  initializer->type = cls->type();
  initializer->valueCategory = ValueCategory::kPrValue;

  ExpressionAST* expression = initializer;
  if (!check.evaluateImmediateConstruction(&expression, constructor,
                                           cls->type(),
                                           memInit->firstSourceLocation()))
    return;

  *slot = make_list_node<ExpressionAST>(pool, expression);
  memInit->constructor = nullptr;
}

void TypeChecker::CheckMemInitializers::completeResolvedConstructorCall(
    MemInitializerAST* memInit) {
  auto parameters = memInit->constructor->parameters();
  auto args = memInitializerArgumentSlots(memInit);

  for (size_t i = 0; i < args.size() && i < parameters.size(); ++i)
    (void)check.implicit_conversion(*args[i], parameters[i]->type());

  if (args.size() < parameters.size()) {
    if (auto tail = memInitializerListSlot(memInit))
      (void)check.append_default_arguments(memInit->constructor, tail,
                                           memInit->firstSourceLocation());
  }
}

void TypeChecker::CheckMemInitializers::requireMemInitializerDefinitions() {
  for (auto memInit : ListView{initializers}) {
    ASTRewriter::requireDefinitionsNamedBy(unit, memInit);
  }
}

void TypeChecker::CheckMemInitializers::resolveWrittenInitializer(
    MemInitializerAST* memInit) {
  UnqualifiedIdAST* unqualifiedId = nullptr;
  NestedNameSpecifierAST* qualifier = nullptr;
  if (auto paren = ast_cast<ParenMemInitializerAST>(memInit)) {
    unqualifiedId = paren->unqualifiedId;
    qualifier = paren->nestedNameSpecifier;
  } else if (auto braced = ast_cast<BracedMemInitializerAST>(memInit)) {
    unqualifiedId = braced->unqualifiedId;
    qualifier = braced->nestedNameSpecifier;
  }

  if (!unqualifiedId) {
    if (memInit->symbol) explicitlyInitialized.insert(memInit->symbol);
    if (memInit->constructor)
      completeResolvedConstructorCall(memInit);
    else if (auto field = symbol_cast<FieldSymbol>(memInit->symbol))
      checkMemberInitialization(memInit, field);
    return;
  }

  auto name = get_name(control, unqualifiedId);

  if (auto templateId = ast_cast<SimpleTemplateIdAST>(unqualifiedId);
      templateId && templateId->identifier) {
    name = templateId->identifier;
  }

  const Type* computedType = nullptr;
  if (auto decltypeId = ast_cast<DecltypeIdAST>(unqualifiedId))
    computedType = decltypeId->decltypeSpecifier->type;
  if (auto packIndexId = ast_cast<PackIndexIdAST>(unqualifiedId))
    computedType = computed_specifier_type(unit, packIndexId->typeSpecifier);

  auto qualifiedType = unqualified_cast<ClassType>(computedType);
  if (qualifiedType) name = qualifiedType->symbol()->name();

  if (!name) {
    if (memInit->symbol) explicitlyInitialized.insert(memInit->symbol);
    return;
  }

  const bool namesBaseClassType =
      qualifiedType || qualifier != nullptr ||
      ast_cast<SimpleTemplateIdAST>(unqualifiedId) != nullptr;

  if (namesBaseClassType && !qualifiedType) {
    auto symbol = Binder{unit}.resolve(qualifier, unqualifiedId,
                                       /*checkTemplates=*/true);
    if (auto typeAlias = symbol_cast<TypeAliasSymbol>(symbol)) {
      qualifiedType = unqualified_cast<ClassType>(typeAlias->type());
    } else if (symbol) {
      qualifiedType = unqualified_cast<ClassType>(symbol->type());
    }
  }

  if (!memInit->symbol &&
      (namesBaseClassType ? qualifiedType == classSymbol->type()
                          : name == classSymbol->name())) {
    resolveDelegatingConstructor(memInit);
    return;
  }

  auto member =
      findMember(memInit, name, qualifier, namesBaseClassType, qualifiedType);

  if (!member) {
    check.error(
        memInit->firstSourceLocation(),
        std::format("'{}' is not a member or base class of '{}'",
                    to_diag_string(name), to_diag_string(classSymbol->name())));
    return;
  }

  if (!explicitlyInitialized.insert(member).second) {
    check.error(
        memInit->firstSourceLocation(),
        std::format("multiple initializations of '{}'", to_diag_string(name)));
    return;
  }

  memInit->symbol = member;

  checkMemberInitialization(memInit, member);
}

void TypeChecker::CheckMemInitializers::resolveDelegatingConstructor(
    MemInitializerAST* memInit) {
  auto& initializer = memInit->initialization.expression;
  auto delegate = check.check_class_initializer(
      InitializedEntity::delegating(classSymbol->type(),
                                    memInit->firstSourceLocation()),
      initializer, memInitializerListSlot(memInit));
  if (!delegate) return;

  std::unordered_set<FunctionSymbol*> visited;
  auto reached = delegate;
  while (reached && reached != functionSymbol && visited.insert(reached).second)
    reached = reached->delegatingConstructor();
  if (reached == functionSymbol) {
    check.error(memInit->firstSourceLocation(),
                "constructor delegates to itself");
    return;
  }

  functionSymbol->setDelegatingConstructor(delegate);

  memInit->symbol = classSymbol;
  memInit->constructor = delegate;

  delegatingInit = memInit;
}

auto TypeChecker::CheckMemInitializers::findInAnonymousMember(
    ClassSymbol* enclosing, const Name* name) -> FieldSymbol* {
  for (auto m : enclosing->members()) {
    auto nested = symbol_cast<ClassSymbol>(m);
    if (!nested || nested->name()) continue;
    for (auto s : nested->find(name)) {
      if (auto field = symbol_cast<FieldSymbol>(s)) return field;
    }
    if (auto found = findInAnonymousMember(nested, name)) return found;
  }
  return nullptr;
}

auto TypeChecker::CheckMemInitializers::findMember(
    MemInitializerAST* memInit, const Name* name,
    NestedNameSpecifierAST* qualifier, bool namesBaseClassType,
    const ClassType* qualifiedType) -> Symbol* {
  Symbol* member = memInit->symbol;

  if (!member && !qualifier) {
    for (auto s : classSymbol->find(name)) {
      if (s->isField() || s->kind() == SymbolKind::kBaseClass) {
        member = s;
        break;
      }
    }
  }

  if (!member && !qualifier) member = findInAnonymousMember(classSymbol, name);

  if (!member) {
    auto denoted = qualifiedType;
    if (!namesBaseClassType) {
      denoted = nullptr;
      auto identifier = name_cast<Identifier>(name);
      for (ScopeSymbol* scope = classSymbol; scope && !denoted;
           scope = scope->parent()) {
        auto found = qualifiedLookupType(scope, identifier);
        if (found && found->type())
          denoted = unqualified_cast<ClassType>(found->type());
      }
    }

    for (auto base : classSymbol->baseClasses()) {
      if (!base->symbol()) continue;
      auto baseType = base->symbol()->type();
      if (!baseType) continue;
      auto classType = unqualified_cast<ClassType>(baseType);
      if (!classType || !classType->symbol()) continue;
      if (namesBaseClassType
              ? classType != denoted
              : classType->symbol()->name() != name && classType != denoted)
        continue;
      member = base;
      break;
    }
  }

  if (!member) {
    if (auto layout = classSymbol->layout()) {
      for (auto vbase : layout->virtualBases()) {
        if (vbase->name() == name) {
          member = vbase;
          break;
        }
      }
    }
  }

  return member;
}

void TypeChecker::CheckMemInitializers::checkMemberInitialization(
    MemInitializerAST* memInit, Symbol* member) {
  initializeMember(memInit, member);
  check.checkTemporaryBoundToMember(
      symbol_cast<FieldSymbol>(member), memInitializerClause(pool, memInit),
      "in a mem-initializer", memInit->firstSourceLocation());
}

auto TypeChecker::CheckMemInitializers::initializedEntity(
    const Type* type, Symbol* subobject, SourceLocation location) const
    -> InitializedEntity {
  if (subobject == functionSymbol->parent())
    return InitializedEntity::delegating(type, location);
  if (is_base_class_subobject(subobject))
    return InitializedEntity::baseClass(type, classSymbol, location);
  return InitializedEntity::member(type, subobject, location);
}

void TypeChecker::CheckMemInitializers::initializeMember(
    MemInitializerAST* memInit, Symbol* member) {
  const Type* targetType = nullptr;
  if (auto field = symbol_cast<FieldSymbol>(member)) {
    targetType = field->type();
  } else if (auto base = symbol_cast<BaseClassSymbol>(member)) {
    targetType = base->symbol() ? base->symbol()->type() : nullptr;
  } else if (auto vbase = symbol_cast<ClassSymbol>(member)) {
    targetType = vbase->type();
  }

  if (!targetType) return;

  auto args = memInitializerArgumentSlots(memInit);

  if (traits.is_class_or_union(targetType)) {
    auto memInitArguments = memInitializerListSlot(memInit);

    if (memInit->constructor) {
      completeResolvedConstructorCall(memInit);
    } else {
      ExpressionAST* initializer = memInitializerClause(pool, memInit);
      memInit->constructor = check.check_class_initializer(
          initializedEntity(targetType, member, memInit->firstSourceLocation()),
          initializer, memInitArguments);
      memInit->initialization.expression = initializer;
    }

    return;
  }

  if (traits.is_array(targetType)) {
    checkArrayMemberInitialization(memInit, symbol_cast<FieldSymbol>(member));
    return;
  }

  auto braced = ast_cast<BracedMemInitializerAST>(memInit);

  if (braced && braced->bracedInitList) {
    check.check_braced_init_list(targetType, braced->bracedInitList,
                                 InitializationKind::kDirectListInitialization);
  } else if (args.size() == 1) {
    checkScalarMemberInitializer(*args[0], targetType);
  } else if (args.size() > 1) {
    check.error(memInit->firstSourceLocation(),
                "too many initializers for scalar member");
  }
}

void TypeChecker::CheckMemInitializers::checkScalarMemberInitializer(
    ExpressionAST*& initializer, const Type* targetType) {
  if (!initializer || !initializer->type) return;

  const auto sourceType = initializer->type;

  if (check.implicit_conversion(initializer, targetType,
                                InitializationKind::kDirectInitialization))
    return;

  check.error(initializer->firstSourceLocation(),
              std::format("cannot initialize type '{}' with expression of "
                          "type '{}'",
                          to_diag_string(traits.remove_cv(targetType), "",
                                         check.diagnosticPrintOptions()),
                          to_diag_string(sourceType, "",
                                         check.diagnosticPrintOptions())));
}

auto TypeChecker::CheckMemInitializers::makeClassNsdmiInit(
    FieldSymbol* field, ExpressionAST* initializer) -> MemInitializerAST* {
  auto makeInit = [&](FunctionSymbol* ctor, List<ExpressionAST*>* args) {
    return ParenMemInitializerAST::create(
        pool, /*nestedNameSpecifier=*/nullptr, /*unqualifiedId=*/nullptr, args,
        /*symbol=*/field, /*constructor=*/ctor, {});
  };

  auto expr = Initializer{initializer}.clause();

  if (auto paren = ast_cast<ParenInitializerAST>(expr)) {
    auto ctor = field->constructor();
    if (!ctor) return nullptr;
    return makeInit(ctor, Initializer{paren}.expressionList());
  }

  auto fieldType = traits.remove_cv(field->type());

  if (auto braced = ast_cast<BracedInitListAST>(expr)) {
    auto ctor = field->constructor();
    const auto passListWhole =
        braced->type &&
        !traits.is_same(traits.remove_cv(braced->type), fieldType);
    if (ctor && !passListWhole) {
      List<ExpressionAST*>* argList = nullptr;
      auto tail = &argList;
      for (auto it = Initializer{braced}.expressionList(); it; it = it->next) {
        *tail = make_list_node<ExpressionAST>(pool, it->value);
        tail = &(*tail)->next;
      }
      *initializerListSlot(pool, braced) = argList;
      return BracedMemInitializerAST::create(pool, nullptr, nullptr, braced,
                                             field, ctor, {});
    }
    if (ctor)
      return makeInit(ctor, make_list_node<ExpressionAST>(pool, braced));
    if (!braced->type) braced->type = field->type();
    return makeInit(nullptr, make_list_node<ExpressionAST>(pool, braced));
  }

  while (auto cast = ast_cast<ImplicitCastExpressionAST>(expr)) {
    if (cast->castKind != ImplicitCastKind::kTemporaryMaterializationConversion)
      break;
    expr = cast->expression;
  }

  if (!is_potentially_overlapping_subobject(field) &&
      expr->valueCategory == ValueCategory::kPrValue && expr->type &&
      traits.is_same(traits.remove_cv(expr->type), fieldType)) {
    return makeInit(nullptr, make_list_node<ExpressionAST>(pool, expr));
  }

  if (auto ctor = field->constructor())
    return makeInit(ctor, make_list_node<ExpressionAST>(pool, expr));

  auto conversion = ast_cast<ImplicitCastExpressionAST>(expr);
  if (!conversion ||
      conversion->castKind != ImplicitCastKind::kUserDefinedConversion)
    return nullptr;

  auto function = conversion->conversionFunction;
  auto arguments = ast_cast<ParenInitializerAST>(conversion->expression);
  if (function && function->isConstructor() && arguments)
    return makeInit(function, Initializer{arguments}.expressionList());

  return makeInit(nullptr, make_list_node<ExpressionAST>(pool, expr));
}

auto TypeChecker::CheckMemInitializers::makeNsdmiInit(
    FieldSymbol* field, ExpressionAST* initializer) -> MemInitializerAST* {
  check.checkTemporaryBoundToMember(field, initializer,
                                    "from a default member initializer",
                                    field->location());

  initializer = initializer->clone(pool);

  if (field->hasImmediateEscalatingInitializer())
    check.useImmediateEscalatingInitializer(functionSymbol->location());

  if (unqualified_cast<ClassType>(field->type())) {
    auto result = makeClassNsdmiInit(field, initializer);
    if (!result) return nullptr;
    for (auto node = *memInitializerListSlot(result); node; node = node->next) {
      node->value = makeDefaultInitializer(
          unit, node->value, defaultMemberInitializerContext(field));
      check.evaluateDefaultInitializer(node->value);
    }
    foldImmediateConstruction(result);
    return result;
  }

  if (auto braced = ast_cast<BracedInitListAST>(initializer);
      braced && !braced->type) {
    braced->type = field->type();
  }

  initializer = makeDefaultInitializer(unit, initializer,
                                       defaultMemberInitializerContext(field));
  check.evaluateDefaultInitializer(initializer);

  return ParenMemInitializerAST::create(
      pool, /*nestedNameSpecifier=*/nullptr, /*unqualifiedId=*/nullptr,
      make_list_node<ExpressionAST>(pool, initializer),
      /*symbol=*/field, /*constructor=*/nullptr, {});
}

void TypeChecker::CheckMemInitializers::checkPotentiallyInvokedDestructors() {
  auto potentiallyInvoke = [&](const Type* type, SourceLocation location,
                               ClassSymbol* objectClass = nullptr) {
    if (!type || isDependent(unit, type)) return;
    check.checkPotentiallyInvokedDestructor(type, location, objectClass);
  };

  if (delegatingInit) {
    potentiallyInvoke(classSymbol->type(),
                      delegatingInit->firstSourceLocation());
    return;
  }

  const auto location = functionSymbol->location();

  for (auto base : classSymbol->baseClasses()) {
    if (base->isVirtual()) continue;
    if (auto baseClass = resolved_base_class(base))
      potentiallyInvoke(baseClass->type(), location, classSymbol);
  }

  for (auto virtualBase : potentially_constructed_virtual_bases(classSymbol))
    potentiallyInvoke(virtualBase->type(), location, classSymbol);

  if (!classSymbol->isUnion()) {
    for (auto field :
         cxx::views::members(classSymbol) | cxx::views::non_static_fields)
      potentiallyInvoke(field->type(), location);
  }

  for (auto memInit : ListView{initializers}) {
    auto member = symbol_cast<FieldSymbol>(memInit->symbol);
    if (!isVariantMember(member)) continue;
    potentiallyInvoke(member->type(), memInit->firstSourceLocation());
  }
}

void TypeChecker::CheckMemInitializers::buildCanonicalOrder() {
  for (auto memInit : ListView{initializers})
    if (memInit->symbol) written.push_back(memInit);

  writtenOrder = written;

  appendVirtualBaseInitializers();

  appendBaseClassInitializers();

  appendFieldInitializers();

  for (auto& node : written) {
    if (node) append(std::exchange(node, nullptr));
  }
}

void TypeChecker::CheckMemInitializers::appendVirtualBaseInitializers() {
  for (auto virtualBase : potentially_constructed_virtual_bases(classSymbol)) {
    if (auto node = takeVirtualBase(virtualBase)) {
      append(node);
      continue;
    }

    appendDefaultInitialization(virtualBase, virtualBase->type());
  }

  for (auto& node : written) {
    if (node && designatedVirtualBase(node))
      append(std::exchange(node, nullptr));
  }
}

void TypeChecker::CheckMemInitializers::appendBaseClassInitializers() {
  for (auto base : classSymbol->baseClasses()) {
    if (auto node = take(base)) {
      append(node);
      continue;
    }

    if (base->isVirtual()) continue;

    auto baseClassSymbol = symbol_cast<ClassSymbol>(base->symbol());
    if (!baseClassSymbol) continue;

    appendDefaultInitialization(base, baseClassSymbol->type());
  }
}

void TypeChecker::CheckMemInitializers::appendDefaultInitialization(
    Symbol* subobject, const Type* type) {
  if (requiresExplicitInitializer(type)) {
    reportMissingInitializer(subobject, type);
    return;
  }

  ExpressionAST* initializer = nullptr;
  auto defaultCtor = check.check_class_initializer(
      initializedEntity(type, subobject, functionSymbol->location()),
      initializer, nullptr);
  if (!defaultCtor) return;

  List<ExpressionAST*>* defaultArguments = nullptr;
  if (auto paren = ast_cast<ParenInitializerAST>(initializer))
    defaultArguments = paren->expressionList;

  append(ParenMemInitializerAST::create(pool, /*nestedNameSpecifier=*/nullptr,
                                        /*unqualifiedId=*/nullptr,
                                        defaultArguments, /*symbol=*/subobject,
                                        /*constructor=*/defaultCtor, {}));
}

void TypeChecker::CheckMemInitializers::appendFieldInitializers() {
  appendFieldInitializers(classSymbol);
}

void TypeChecker::CheckMemInitializers::appendAnonymousMemberInitializers(
    FieldSymbol* field) {
  if (auto anonymous = anonymous_member_class(field))
    appendFieldInitializers(anonymous);
}

void TypeChecker::CheckMemInitializers::appendVariantMemberInitializers(
    ClassSymbol* unionSymbol) {
  for (auto member :
       cxx::views::members(unionSymbol) | cxx::views::non_static_fields) {
    if (member->name()) {
      auto node = take(member);
      if (!node) continue;
      append(node);
      return;
    }

    if (!initializesAnonymousMember(member)) continue;

    appendAnonymousMemberInitializers(member);
    return;
  }

  for (auto member :
       cxx::views::members(unionSymbol) | cxx::views::non_static_fields) {
    ASTRewriter::requireFieldInitializer(unit, member);
    auto initializer = member->initializer();
    if (!initializer) continue;
    if (auto nsdmiInit = makeNsdmiInit(member, initializer)) append(nsdmiInit);
    return;
  }
}

void TypeChecker::CheckMemInitializers::appendFieldInitializers(
    ClassSymbol* owner) {
  if (owner->isUnion()) {
    appendVariantMemberInitializers(owner);
    return;
  }

  for (auto field :
       cxx::views::members(owner) | cxx::views::non_static_fields) {
    if (auto node = take(field)) {
      append(node);
      continue;
    }

    if (!field->name()) {
      appendAnonymousMemberInitializers(field);
      continue;
    }

    auto fieldType = traits.remove_cv(field->type());
    if (isDependent(unit, fieldType)) continue;

    ASTRewriter::requireFieldInitializer(unit, field);
    if (auto initializer = field->initializer()) {
      if (auto node = makeNsdmiInit(field, initializer)) append(node);
      continue;
    }

    if (defaultInitializationIsIllFormed(field->type())) {
      reportUninitializableMember(field->type(), field);
      continue;
    }

    auto classType = type_cast<ClassType>(
        traits.remove_cv(traits.remove_all_extents(fieldType)));
    if (!classType || !classType->symbol()) continue;

    appendDefaultInitialization(field, fieldType);
  }
}

void TypeChecker::CheckMemInitializers::warnOnDeclarationOrder() {
  int lastPosition = -1;
  for (auto node : writtenOrder) {
    auto it = canonicalPos.find(node);
    if (it == canonicalPos.end()) continue;
    if (it->second < lastPosition) {
      check.warning(node->firstSourceLocation(),
                    "initializer order does not match the declaration order");
      break;
    }
    lastPosition = it->second;
  }
}

void TypeChecker::Visitor::check_static_assert(
    StaticAssertDeclarationAST* ast) {
  auto loc = ast->firstSourceLocation();

  if (in_template()) return;
  if (isUntypedAfterError(ast->expression)) return;

  if (ast->expression && !contextual_conversion_to_bool(ast->expression)) {
    error(ast->expression->firstSourceLocation(),
          std::format("value of type '{}' is not contextually convertible to "
                      "'bool'",
                      to_diag_string(ast->expression->type, "",
                                     check.diagnosticPrintOptions())));
    return;
  }

  auto interp = ASTInterpreter{check.unit_, check.scope_};

  auto value = interp.evaluate(ast->expression);

  if (value.has_value()) {
    ast->value = interp.toBool(*value);
  }

  if (ast->value.has_value() && ast->value.value()) {
    return;
  }

  if (!ast->value.has_value()) {
    error(loc,
          "static assertion expression is not an integral constant "
          "expression");
    return;
  }

  if (ast->literalLoc)
    loc = ast->literalLoc;
  else if (ast->expression)
    loc = ast->expression->firstSourceLocation();

  error(loc, ast->literal ? ast->literal->value()
                          : std::string("static assert failed"));
}

void TypeChecker::Visitor::convert_class_operand(
    ImplicitConversionSequence conversion, ExpressionAST*& operand) {
  if (!traits.is_class_or_union(operand->type)) return;
  conversion.udc.secondSteps.clear();
  stdconv_.applyConversionSequence(conversion, operand);
}

auto TypeChecker::Visitor::require_builtin_operands(BinaryExpressionAST* ast)
    -> bool {
  if (!traits.is_class_or_union(ast->leftExpression->type) &&
      !traits.is_class_or_union(ast->rightExpression->type))
    return true;

  error(ast->opLoc,
        std::format("invalid operands to binary expression ('{}' and '{}')",
                    to_diag_string(ast->leftExpression->type, "",
                                   check.diagnosticPrintOptions()),
                    to_diag_string(ast->rightExpression->type, "",
                                   check.diagnosticPrintOptions())));
  return false;
}

auto TypeChecker::Visitor::is_modifiable_lvalue(ExpressionAST* expr) -> bool {
  auto type = expr->type;
  if (traits.is_const(type) || traits.is_function(type)) return false;
  if (isDeviceConstantStorage(type)) return false;
  if (!isC()) return true;
  if (traits.is_array(type)) return false;
  return !traits.has_const_member(type);
}

auto TypeChecker::Visitor::isDeviceConstantStorage(const Type* type) -> bool {
  return control()->memoryLayout()->deviceProfile() ==
             DeviceProfile::kVulkan11F32 &&
         address_space(type) == kConstantAddressSpace;
}

auto TypeChecker::Visitor::check_modifiable_lvalue(ExpressionAST* expr,
                                                   SourceLocation loc,
                                                   std::string_view action)
    -> bool {
  if (!is_lvalue(expr)) {
    error(loc, std::format("cannot {} an rvalue of type '{}'", action,
                           to_diag_string(expr->type, "",
                                          check.diagnosticPrintOptions())));
    return false;
  }
  if (!is_modifiable_lvalue(expr)) {
    error(loc,
          std::format(
              "cannot {} a non-modifiable lvalue of type '{}'", action,
              to_diag_string(expr->type, "", check.diagnosticPrintOptions())));
    return false;
  }
  return true;
}

void TypeChecker::Visitor::check_prefix_increment_decrement(
    UnaryExpressionAST* ast, std::string_view opWord) {
  if (in_template() && is_dependent_type(ast->expression->type)) {
    ast->type = dependent_type();
    ast->valueCategory = ValueCategory::kLValue;
    return;
  }

  if (!check_modifiable_lvalue(ast->expression, ast->opLoc, opWord)) return;

  if (!check_increment_operand(ast->expression, ast->opLoc, opWord)) return;

  if (isCxx()) {
    ast->type = ast->expression->type;
    ast->valueCategory = ValueCategory::kLValue;
    return;
  }

  ast->type = traits.remove_cv(traits.remove_atomic(ast->expression->type));
  ast->valueCategory = ValueCategory::kPrValue;
}

auto TypeChecker::Visitor::resolve_operator_overload(
    const Type* leftType, TokenKind op, SourceLocation opLoc,
    const Type* rightType, FunctionSymbol*& symbolOut, ExpressionAST* leftExpr,
    ExpressionAST* rightExpr, BuiltinOperatorConversions* builtinConversions)
    -> bool {
  symbolOut = nullptr;

  if (auto symbol = check.lookupOperator(leftType, op, rightType, leftExpr,
                                         rightExpr, builtinConversions)) {
    if (check.useFunction(symbol, opLoc)) return true;
    auto objectType = check.wasLastOperatorReversed() ? rightType : leftType;
    if (checkOperatorAccessible(symbol, objectType, opLoc)) symbolOut = symbol;
    return true;
  }

  if (check.wasLastOperatorLookupAmbiguous()) {
    error(opLoc, std::format("call to overloaded operator '{}' is ambiguous",
                             Token::spell(op)));
    return true;
  }

  auto leftSelected = true;
  if (op != TokenKind::T_AMP || rightExpr)
    leftSelected = stdconv_.bindDesignatedFunction(leftExpr);
  auto rightSelected = true;
  if (op != TokenKind::T_EQUAL)
    rightSelected = stdconv_.bindDesignatedFunction(rightExpr);
  return !leftSelected || !rightSelected;
}

auto TypeChecker::Visitor::make_postfix_operator_argument() -> ExpressionAST* {
  return IntLiteralExpressionAST::create(
      arena(), control()->integerLiteral("0"), /*literalOperatorCall=*/nullptr,
      ValueCategory::kPrValue, control()->getIntType());
}

auto TypeChecker::Visitor::resolve_unary_overload(UnaryExpressionAST* ast)
    -> bool {
  FunctionSymbol* operatorFunc = nullptr;
  BuiltinOperatorConversions builtinConversions;
  if (!resolve_operator_overload(ast->expression->type, ast->op, ast->opLoc,
                                 nullptr, operatorFunc, ast->expression,
                                 nullptr, &builtinConversions)) {
    convert_class_operand(std::move(builtinConversions.left), ast->expression);
    return false;
  }

  if (!operatorFunc) return true;

  ast->symbol = operatorFunc;
  apply_unary_operator_argument_conversion(operatorFunc, ast->expression);
  ast->isVirtualDispatch =
      traits.is_virtual_member_dispatch(operatorFunc, ast->expression);
  setResultTypeAndValueCategory(ast, operatorFunc);
  return true;
}

void TypeChecker::Visitor::apply_unary_operator_argument_conversion(
    FunctionSymbol* operatorFunc, ExpressionAST*& expression) {
  auto functionType = type_cast<FunctionType>(operatorFunc->type());
  if (!functionType) return;

  if (operatorFunc->isImplicitObjectMemberFunction()) {
    adjust_member_operator_object_argument(operatorFunc, expression);
    return;
  }

  auto arguments =
      make_list_node<ExpressionAST>(check.unit_->arena(), expression);
  check_function_arguments(arguments, expression->firstSourceLocation(),
                           functionType);
  expression = arguments->value;
}

void TypeChecker::Visitor::apply_operator_argument_conversions(
    FunctionSymbol* operatorFunc, ExpressionAST*& leftExpression,
    ExpressionAST*& rightExpression) {
  auto functionType = type_cast<FunctionType>(operatorFunc->type());
  if (!functionType) return;

  const bool isMember = operatorFunc->isImplicitObjectMemberFunction();
  if (isMember) {
    adjust_member_operator_object_argument(operatorFunc, leftExpression);
    auto arguments =
        make_list_node<ExpressionAST>(check.unit_->arena(), rightExpression);
    check_function_arguments(arguments, rightExpression->firstSourceLocation(),
                             functionType, operatorFunc);
    rightExpression = arguments->value;
    return;
  }

  auto arguments =
      make_list_node<ExpressionAST>(check.unit_->arena(), leftExpression);
  arguments->next =
      make_list_node<ExpressionAST>(check.unit_->arena(), rightExpression);
  check_function_arguments(arguments, leftExpression->firstSourceLocation(),
                           functionType);
  leftExpression = arguments->value;
  rightExpression = arguments->next->value;
}

void TypeChecker::Visitor::adjust_member_operator_object_argument(
    FunctionSymbol* operatorFunc, ExpressionAST*& objectExpression) {
  if (!operatorFunc || !objectExpression || !objectExpression->type) return;
  if (!operatorFunc->isImplicitObjectMemberFunction()) return;

  (void)stdconv_.temporaryMaterialization(objectExpression);

  if (!is_glvalue(objectExpression)) return;

  auto classSymbol = symbol_cast<ClassSymbol>(operatorFunc->parent());
  if (!classSymbol) return;

  stdconv_.convertObjectAddressSpace(objectExpression, operatorFunc);
  (void)stdconv_.convertToBaseClass(objectExpression, classSymbol->type());
}

auto TypeChecker::Visitor::resolve_binary_overload(BinaryExpressionAST* ast)
    -> bool {
  FunctionSymbol* operatorFunc = nullptr;
  BuiltinOperatorConversions builtinConversions;
  if (!resolve_operator_overload(ast->leftExpression->type, ast->op, ast->opLoc,
                                 ast->rightExpression->type, operatorFunc,
                                 ast->leftExpression, ast->rightExpression,
                                 &builtinConversions)) {
    convert_class_operand(std::move(builtinConversions.left),
                          ast->leftExpression);
    convert_class_operand(std::move(builtinConversions.right),
                          ast->rightExpression);
    return false;
  }

  if (!operatorFunc) return true;

  if (check.wasLastOperatorRewritten()) {
    auto operatorId = name_cast<OperatorId>(operatorFunc->name());
    const auto rewrittenOp =
        operatorId ? operatorId->op() : TokenKind::T_LESS_EQUAL_GREATER;
    const bool reversed = check.wasLastOperatorReversed();

    auto comparison = BinaryExpressionAST::create(check.unit_->arena());
    comparison->leftExpression = ast->leftExpression;
    comparison->opLoc = ast->opLoc;
    comparison->rightExpression = ast->rightExpression;
    comparison->op = rewrittenOp;
    if (reversed)
      std::swap(comparison->leftExpression, comparison->rightExpression);
    comparison->symbol = operatorFunc;
    apply_operator_argument_conversions(
        operatorFunc, comparison->leftExpression, comparison->rightExpression);
    comparison->isVirtualDispatch = traits.is_virtual_member_dispatch(
        operatorFunc, comparison->leftExpression);
    setResultTypeAndValueCategory(comparison, operatorFunc);

    if (rewrittenOp == TokenKind::T_EQUAL_EQUAL) {
      auto operatorType = type_cast<FunctionType>(operatorFunc->type());
      auto returnType = operatorType ? operatorType->returnType() : nullptr;
      if (returnType && !is_dependent_type(returnType) &&
          !type_cast<BoolType>(traits.remove_cv(returnType))) {
        error(ast->opLoc,
              std::format("return type '{}' of selected 'operator==' function "
                          "for rewritten '{}' comparison is not 'bool'",
                          to_diag_string(returnType), Token::spell(ast->op)));
      }

      if (ast->op == TokenKind::T_EQUAL_EQUAL) {
        ast->leftExpression = comparison->leftExpression;
        ast->rightExpression = comparison->rightExpression;
        ast->symbol = operatorFunc;
        ast->isVirtualDispatch = comparison->isVirtualDispatch;
        setResultTypeAndValueCategory(ast, named_symbol_type(operatorFunc));
        return true;
      }

      auto falseLiteral = BoolLiteralExpressionAST::create(
          check.unit_->arena(), ast->opLoc, false, ValueCategory::kPrValue,
          control()->getBoolType());

      ast->leftExpression = comparison;
      ast->rightExpression = falseLiteral;
      ast->op = TokenKind::T_EQUAL_EQUAL;
      ast->symbol = nullptr;
      ast->isVirtualDispatch = false;
      check_equality(ast);
      return true;
    }

    auto zero = IntLiteralExpressionAST::create(
        check.unit_->arena(), control()->integerLiteral("0"),
        /*literalOperatorCall=*/nullptr, ValueCategory::kPrValue,
        control()->getIntType());
    if (reversed) {
      ast->leftExpression = zero;
      ast->rightExpression = comparison;
    } else {
      ast->leftExpression = comparison;
      ast->rightExpression = zero;
    }
    ast->symbol = nullptr;
    ast->isVirtualDispatch = false;
    check_relational(ast);
    return true;
  }

  ast->symbol = operatorFunc;

  apply_operator_argument_conversions(operatorFunc, ast->leftExpression,
                                      ast->rightExpression);
  ast->isVirtualDispatch =
      traits.is_virtual_member_dispatch(operatorFunc, ast->leftExpression);

  setResultTypeAndValueCategory(ast, operatorFunc);

  return true;
}

auto TypeChecker::Visitor::resolve_assignment_overload(
    AssignmentExpressionAST* ast) -> bool {
  FunctionSymbol* operatorFunc = nullptr;
  if (!resolve_operator_overload(ast->leftExpression->type, ast->op, ast->opLoc,
                                 ast->rightExpression->type, operatorFunc,
                                 ast->leftExpression, ast->rightExpression)) {
    return false;
  }

  if (!operatorFunc) return true;

  ast->symbol = operatorFunc;
  apply_operator_argument_conversions(operatorFunc, ast->leftExpression,
                                      ast->rightExpression);
  ast->isVirtualDispatch =
      traits.is_virtual_member_dispatch(operatorFunc, ast->leftExpression);
  setResultTypeAndValueCategory(ast, operatorFunc);
  return true;
}

auto TypeChecker::Visitor::resolve_compound_assignment_overload(
    CompoundAssignmentExpressionAST* ast) -> bool {
  FunctionSymbol* operatorFunc = nullptr;
  BuiltinOperatorConversions builtinConversions;
  if (!resolve_operator_overload(ast->targetExpression->type, ast->op,
                                 ast->opLoc, ast->rightExpression->type,
                                 operatorFunc, ast->targetExpression,
                                 ast->rightExpression, &builtinConversions)) {
    convert_class_operand(std::move(builtinConversions.left),
                          ast->targetExpression);
    convert_class_operand(std::move(builtinConversions.right),
                          ast->rightExpression);
    return false;
  }

  if (!operatorFunc) return true;

  ast->symbol = operatorFunc;
  apply_operator_argument_conversions(operatorFunc, ast->targetExpression,
                                      ast->rightExpression);
  ast->isVirtualDispatch =
      traits.is_virtual_member_dispatch(operatorFunc, ast->targetExpression);
  setResultTypeAndValueCategory(ast, operatorFunc);
  return true;
}

auto TypeChecker::Visitor::objectClassOf(MemberExpressionAST* ast)
    -> ClassSymbol* {
  if (!ast->baseExpression) return nullptr;

  auto object = ast->baseExpression;
  while (auto cast = ast_cast<ImplicitCastExpressionAST>(object)) {
    if (cast->castKind != ImplicitCastKind::kDerivedToBaseConversion) break;
    object = cast->expression;
  }
  auto objectType = object->type;
  if (!objectType) return nullptr;

  if (ast->accessOp == TokenKind::T_MINUS_GREATER) {
    auto pointerType =
        unqualified_cast<PointerType>(traits.remove_cv(objectType));
    if (pointerType) objectType = pointerType->elementType();
  }

  auto classType = unqualified_cast<ClassType>(traits.remove_cvref(objectType));
  if (!classType) return nullptr;

  return classType->symbol();
}

auto TypeChecker::Visitor::designatingClassOf(MemberExpressionAST* ast)
    -> ClassSymbol* {
  if (auto qualifier = ast->nestedNameSpecifier) {
    auto symbol = qualifier->symbol;
    if (!symbol) return nullptr;
    if (auto type = unqualified_cast<ClassType>(symbol->type()))
      return type->symbol();
    if (auto enumeration = symbol_cast<EnumSymbol>(symbol))
      return declaringClassOf(enumeration);
    return nullptr;
  }
  return objectClassOf(ast);
}

auto TypeChecker::Visitor::checkMemberSelection(MemberExpressionAST* ast,
                                                Symbol* member) -> bool {
  if (!ast->unqualifiedId) return true;
  auto objectClass = objectClassOf(ast);
  auto designatingClass = designatingClassOf(ast);
  auto name = get_lookup_name(control(), ast->unqualifiedId);
  auto location = get_name_location(ast);
  if (!checkUnambiguousMemberLookup(designatingClass, name, member, location))
    return false;
  if (!checkMemberAccessible(member, designatingClass, objectClass, location))
    return false;
  if (symbol_cast<OverloadSetSymbol>(member)) return true;
  if (!is_non_static_member(member)) return true;
  if (!objectClass || !designatingClass) return true;
  return checkBaseClassConversion(check.unit_, scope(), objectClass,
                                  designatingClass, location);
}

void TypeChecker::Visitor::convertMemberObject(MemberExpressionAST* ast,
                                               ClassSymbol* target) {
  if (!target) return;
  auto& object = ast->baseExpression;
  auto objectType = traits.remove_reference(object->type);
  const auto throughPointer = ast->accessOp == TokenKind::T_MINUS_GREATER;
  if (throughPointer)
    objectType = traits.remove_pointer(traits.remove_cv(objectType));
  auto targetType = traits.add_qualifiers(
      target->type(), cv_qualifiers(objectType), address_space(objectType));
  if (traits.is_same(objectType, targetType)) return;
  if (throughPointer)
    stdconv_.convertPointer(object, control()->getPointerType(targetType));
  else
    (void)stdconv_.convertToBaseClass(object, targetType);
}

auto TypeChecker::Visitor::checkCalleeConstraints(CallExpressionAST* ast)
    -> bool {
  auto function = symbol_cast<FunctionSymbol>(base_symbol(ast->baseExpression));
  if (!function) return true;

  auto satisfied =
      ASTRewriter::evaluateAssociatedConstraints(check.unit_, function);
  if (!satisfied.has_value() || *satisfied) return true;

  error(get_name_location(ast->baseExpression),
        std::format("no matching function for call to '{}'",
                    to_diag_string(function->name())));
  check.note(function->location(),
             "candidate function not viable: constraints not satisfied");
  ast->type = nullptr;
  return false;
}

auto TypeChecker::Visitor::checkExpressionAccessible(ExpressionAST* callee,
                                                     Symbol* function) -> bool {
  callee = stripParentheses(callee);
  if (auto memberExpression = ast_cast<MemberExpressionAST>(callee)) {
    return checkMemberSelection(memberExpression, function);
  }

  auto idExpression = ast_cast<IdExpressionAST>(callee);
  if (!idExpression) return true;

  return checkNamedMemberAccessible(idExpression, function);
}

auto TypeChecker::Visitor::checkTemplateKeywordName(IdExpressionAST* ast)
    -> bool {
  if (!ast->isTemplateIntroduced) return true;
  if (name_cast<TemplateId>(get_name(control(), ast->unqualifiedId)))
    return true;
  if (traits.is_class_template(ast->symbol)) return true;
  if (traits.is_alias_template(ast->symbol)) return true;
  error(get_name_location(ast), "expected a template argument list");
  ast->type = nullptr;
  return false;
}

auto TypeChecker::Visitor::checkIdExpressionAccessible(IdExpressionAST* ast)
    -> bool {
  if (symbol_cast<OverloadSetSymbol>(ast->symbol)) return true;
  return checkNamedMemberAccessible(ast, ast->symbol);
}

auto TypeChecker::Visitor::checkNamedMemberAccessible(IdExpressionAST* ast,
                                                      Symbol* member) -> bool {
  auto objectClass = implicitObjectClassOf(check.unit_, member, scope());

  auto designatingClass = objectClass;
  if (ast->nestedNameSpecifier) {
    designatingClass =
        symbol_cast<ClassSymbol>(ast->nestedNameSpecifier->symbol);
    if (!designatingClass && ast->nestedNameSpecifier->symbol) return true;
  }

  return checkMemberAccessible(member, designatingClass, objectClass,
                               get_name_location(ast));
}

auto TypeChecker::Visitor::checkMemberPointerAccessible(IdExpressionAST* ast)
    -> bool {
  auto qualifier = symbol_cast<ClassSymbol>(ast->nestedNameSpecifier->symbol);
  return checkMemberAccessible(ast->symbol, qualifier, qualifier,
                               get_name_location(ast));
}

auto TypeChecker::Visitor::checkUnambiguousMemberLookup(
    ClassSymbol* classSymbol, const Name* memberName, Symbol* member,
    SourceLocation loc) -> bool {
  if (!classSymbol || !memberName || !member) return true;

  classSymbol = classSymbol->resolvedDefinition();
  if (!classSymbol) return true;

  auto lookup =
      lookupClassMember(classSymbol, memberName, [](Symbol*) { return true; });

  auto reportAmbiguous = [&] {
    error(loc, std::format("member '{}' found in multiple base classes of '{}'",
                           to_diag_string(memberName),
                           to_diag_string(classSymbol->type(), "",
                                          check.diagnosticPrintOptions())));
    return false;
  };

  if (lookup.ambiguous) return reportAmbiguous();
  if (symbol_cast<OverloadSetSymbol>(member)) return true;
  if (!is_non_static_member(member)) return true;
  auto declaringClass = member->enclosingClass();
  if (!declaringClass || declaringClass == classSymbol) return true;

  auto info = classSymbol->baseSubobjectInfo(declaringClass);
  if (info.subobjectCount == 0) return true;
  if (info.isUniqueSubobject()) return true;

  return reportAmbiguous();
}

auto TypeChecker::Visitor::checkMemberAccessible(Symbol* member,
                                                 ClassSymbol* designatingClass,
                                                 ClassSymbol* objectClass,
                                                 SourceLocation loc) -> bool {
  if (check.deferredAccessChecks_) {
    if (!check.unit_->suppressAccessChecks())
      check.deferredAccessChecks_->push_back(
          {member, designatingClass, loc, objectClass});
    return true;
  }
  return cxx::checkMemberAccess(check.unit_, scope(), member, designatingClass,
                                objectClass, loc);
}

auto TypeChecker::Visitor::checkOperatorAccessible(FunctionSymbol* operatorFunc,
                                                   const Type* objectType,
                                                   SourceLocation loc) -> bool {
  if (!symbol_cast<ClassSymbol>(operatorFunc->parent())) return true;
  auto classType = type_cast<ClassType>(traits.remove_cvref(objectType));
  if (!classType) return true;
  auto namingClass = classType->symbol();
  return checkMemberAccessible(operatorFunc, namingClass, namingClass, loc);
}

void TypeChecker::Visitor::requireStaticFieldValue(FieldSymbol* field) {
  if (check.unit_->requiresDefinitions() &&
      traits.is_potentially_constant(field))
    ASTRewriter::instantiateStaticDataMemberDefinition(check.unit_, field);
  if (check.hasConstantValue(field)) return;
  ASTRewriter::requireFieldDefinition(check.unit_, field);
}

struct TypeChecker::Visitor::CheckMemberAccess {
  Visitor& visitor;
  MemberExpressionAST* ast;

  TypeChecker& check;
  TypeTraits traits;

  const Type* objectType = nullptr;
  CvQualifiers objectCv{};
  ClassSymbol* classSymbol = nullptr;
  bool diagnosed = false;

  CheckMemberAccess(Visitor& visitor, MemberExpressionAST* ast)
      : visitor(visitor),
        ast(ast),
        check(visitor.check),
        traits(visitor.traits) {}

  [[nodiscard]] auto operator()() -> bool;

  [[nodiscard]] static auto namesResolvedMember(Symbol* symbol) -> bool;
  [[nodiscard]] auto bindObjectClass() -> bool;
  [[nodiscard]] auto dereferenceObject() -> bool;
  [[nodiscard]] auto checkDestructorId(DestructorIdAST* dtor,
                                       ClassSymbol* destroyedClass) -> bool;
  void reportMissingMember(Symbol* lookupScope);
  void setMemberResult(Symbol* symbol);

  [[nodiscard]] auto memberValueCategory() const -> ValueCategory {
    if (is_lvalue(ast->baseExpression)) return ValueCategory::kLValue;
    if (ast->accessOp == TokenKind::T_MINUS_GREATER)
      return ValueCategory::kLValue;
    return ValueCategory::kXValue;
  }
};

auto TypeChecker::Visitor::splicedMember(SpliceMemberExpressionAST* ast)
    -> ExpressionAST* {
  auto arena = check.unit_->arena();
  auto member = MemberExpressionAST::create(arena);
  member->baseExpression = ast->baseExpression;
  member->accessLoc = ast->accessLoc;
  member->accessOp = ast->accessOp;
  member->symbol = ast->symbol;
  CheckMemberAccess access{*this, member};
  if (!access.bindObjectClass()) return nullptr;
  traits.require_complete_class(access.classSymbol);
  if (auto base = symbol_cast<BaseClassSymbol>(ast->symbol))
    return splicedBaseSubobject(member, base, access.classSymbol);
  auto objectType = access.objectType;
  if (!traits.is_member_of_object_type(objectType, ast->symbol)) return nullptr;
  auto field = symbol_cast<FieldSymbol>(ast->symbol);
  if (field && !field->isStatic()) {
    auto owner = symbol_cast<ClassSymbol>(field->parent());
    while (owner && !owner->name()) {
      auto enclosing = symbol_cast<ClassSymbol>(owner->parent());
      if (!enclosing) break;
      auto fields = views::members(enclosing) | views::non_static_fields;
      if (!std::ranges::any_of(fields, [owner](FieldSymbol* candidate) {
            return anonymous_member_class(candidate) == owner;
          }))
        break;
      owner = enclosing;
    }
    convertMemberObject(member, owner);
  }
  access.setMemberResult(ast->symbol);
  return member;
}

auto TypeChecker::Visitor::check_member_access(MemberExpressionAST* ast)
    -> bool {
  return CheckMemberAccess{*this, ast}();
}

auto TypeChecker::Visitor::CheckMemberAccess::namesResolvedMember(
    Symbol* symbol) -> bool {
  if (symbol_cast<OverloadSetSymbol>(symbol)) return false;
  if (symbol_cast<UsingDeclarationSymbol>(symbol)) return false;
  return true;
}

auto TypeChecker::Visitor::CheckMemberAccess::operator()() -> bool {
  if (!bindObjectClass()) return diagnosed;

  traits.require_complete_class(classSymbol);

  if (visitor.in_template() &&
      isDependent(check.unit_, ast->nestedNameSpecifier)) {
    ast->type = visitor.dependent_type();
    ast->valueCategory = ValueCategory::kLValue;
    return true;
  }

  auto designatingClass = visitor.designatingClassOf(ast);
  if (!designatingClass) {
    if (ast->nestedNameSpecifier && !ast->nestedNameSpecifier->symbol)
      return true;
    visitor.error(
        get_name_location(ast),
        "member qualifier does not name a class or member enumeration");
    return true;
  }
  auto memberName = get_lookup_name(visitor.control(), ast->unqualifiedId);
  if (!traits.is_base_of(designatingClass->type(), classSymbol->type())) {
    visitor.error(
        get_name_location(ast),
        std::format("'{}::{}' is not a member of a base class of '{}'",
                    to_diag_string(designatingClass->name()),
                    to_diag_string(memberName),
                    to_diag_string(classSymbol->name())));
    return true;
  }

  if (auto dtor = ast_cast<DestructorIdAST>(ast->unqualifiedId))
    return checkDestructorId(dtor, designatingClass);

  auto symbol = ast->symbol;
  if (!symbol || visitor.is_dependent_type(ast->type) ||
      !namesResolvedMember(symbol))
    symbol = qualifiedLookup(ast->nestedNameSpecifier
                                 ? ast->nestedNameSpecifier->symbol
                                 : designatingClass,
                             memberName);
  ast->symbol = symbol;

  if (!symbol) {
    reportMissingMember(designatingClass);
    return true;
  }

  if (!visitor.checkMemberSelection(ast, symbol)) return true;
  if (auto usingDeclaration = symbol_cast<UsingDeclarationSymbol>(symbol)) {
    if (!usingDeclaration->isUnresolved()) {
      symbol = resolve_using_declaration(usingDeclaration);
    } else if (usingDeclaration->isUsingIfExists() || !visitor.in_template()) {
      visitor.error(get_name_location(ast),
                    "reference to unresolved using declaration");
      return true;
    } else {
      ast->type = visitor.dependent_type();
      ast->valueCategory = ValueCategory::kLValue;
      return true;
    }
  }
  ast->symbol = symbol;

  if (auto field = symbol_cast<FieldSymbol>(symbol);
      field && !field->isStatic())
    visitor.convertMemberObject(ast, designatingClass);
  setMemberResult(symbol);

  return true;
}

auto TypeChecker::Visitor::CheckMemberAccess::dereferenceObject() -> bool {
  if (traits.is_class_or_union(ast->baseExpression->type)) {
    std::vector<const Type*> visited;
    while (traits.is_class_or_union(ast->baseExpression->type)) {
      auto current = traits.remove_cv(ast->baseExpression->type);
      if (std::ranges::contains(visited, current)) return false;
      visited.push_back(current);
      const auto resolution = visitor.resolve_arrow_operator(ast);
      diagnosed = resolution == ArrowResolution::kFailed;
      if (resolution != ArrowResolution::kResolved) return false;
    }
  } else {
    visitor.stdconv_.prepareOperand(ast->baseExpression);
  }

  objectType = ast->baseExpression->type;

  auto pointerType = unqualified_cast<PointerType>(objectType);
  if (!pointerType) return false;

  objectType = pointerType->elementType();
  objectCv = cv_qualifiers(objectType);

  return true;
}

auto TypeChecker::Visitor::CheckMemberAccess::bindObjectClass() -> bool {
  objectType = ast->baseExpression->type;
  objectCv = cv_qualifiers(objectType);

  if (ast->accessOp == TokenKind::T_MINUS_GREATER && !dereferenceObject())
    return false;

  classSymbol = visitor.objectClassOf(ast);
  return classSymbol != nullptr;
}

auto TypeChecker::Visitor::CheckMemberAccess::checkDestructorId(
    DestructorIdAST* dtor, ClassSymbol* destroyedClass) -> bool {
  destroyedClass = destroyedClass->resolvedDefinition();
  traits.require_complete_class(destroyedClass);

  auto destructor = destroyedClass->destructor();
  const auto isResolved = destructor && ast->symbol == destructor;

  if (!isResolved &&
      !visitor.namesDestroyedType(ast, dtor, destroyedClass->type())) {
    visitor.reportDestroyedTypeMismatch(dtor);
    return true;
  }

  if (!destructor && !isDependent(check.unit_, destroyedClass->type())) {
    visitor.error(dtor->firstSourceLocation(),
                  std::format("incomplete type '{}' where a complete type is "
                              "required",
                              to_diag_string(destroyedClass->type(), "",
                                             check.diagnosticPrintOptions())));
    return true;
  }

  ast->symbol = destructor;

  if (destructor) {
    if (!visitor.checkMemberSelection(ast, destructor)) return true;
    visitor.convertMemberObject(ast, destroyedClass);
  }

  ast->type = destructor ? visitor.named_symbol_type(destructor)
                         : visitor.control()->getFunctionType(
                               visitor.control()->getVoidType(), {});
  ast->valueCategory = memberValueCategory();

  return true;
}

void TypeChecker::Visitor::CheckMemberAccess::reportMissingMember(
    Symbol* lookupScope) {
  if (visitor.in_template() &&
      hasDependentBaseClass(check.unit_, classSymbol)) {
    ast->type = visitor.dependent_type();
    ast->valueCategory = ValueCategory::kLValue;
    return;
  }

  visitor.error(get_name_location(ast),
                std::format("no member named '{}' in type '{}'",
                            to_diag_string(get_lookup_name(visitor.control(),
                                                           ast->unqualifiedId)),
                            to_diag_string(lookupScope->name())));
}

void TypeChecker::Visitor::CheckMemberAccess::setMemberResult(Symbol* symbol) {
  if (auto overloadSet = symbol_cast<OverloadSetSymbol>(symbol)) {
    ast->type = visitor.designated_function_type(overloadSet);
    ast->valueCategory = ValueCategory::kLValue;
    return;
  }

  auto symbolType = visitor.named_symbol_type(symbol);
  ast->type = symbolType;

  if (symbol->isEnumerator()) {
    ast->valueCategory = ValueCategory::kPrValue;
    return;
  }

  ASTRewriter::requireVariableValue(
      check.unit_, symbol_cast<VariableSymbol>(symbol), get_name_location(ast));

  auto field = symbol_cast<FieldSymbol>(symbol);
  if (field && field->isStatic()) visitor.requireStaticFieldValue(field);

  if (traits.is_reference(symbolType)) {
    ast->type = traits.remove_reference(symbolType);
    ast->valueCategory = ValueCategory::kLValue;
    return;
  }

  if (traits.is_static_member(symbol)) {
    ast->valueCategory = ValueCategory::kLValue;
    return;
  }

  ast->valueCategory = memberValueCategory();
  if (!field) return;

  auto memberCv = cv_qualifiers(ast->type);
  ast->type = unqualified_type(ast->type);

  auto cv = objectCv | memberCv;
  if (field->isMutable()) cv &= ~CvQualifiers::kConst;

  ast->type = traits.add_qualifiers(ast->type, cv, address_space(objectType));
}

void TypeChecker::Visitor::reportDestroyedTypeMismatch(DestructorIdAST* dtor) {
  error(dtor->firstSourceLocation(),
        "the type of object expression does not match the type "
        "being destroyed");
}

auto TypeChecker::Visitor::namesDestroyedType(MemberExpressionAST* ast,
                                              DestructorIdAST* dtor,
                                              const Type* destroyedType)
    -> bool {
  auto denotes = [&](const Type* type) {
    return type && traits.is_same(unqualified_type(type),
                                  unqualified_type(destroyedType));
  };
  auto destroyedClass = unqualified_cast<ClassType>(destroyedType);
  auto classTemplate = destroyedClass
                           ? destroyedClass->symbol()->primaryTemplateSymbol()
                           : nullptr;
  auto designates = [&](Symbol* symbol) {
    if (!symbol) return false;
    return symbol == classTemplate || denotes(symbol->type());
  };

  if (auto id = ast_cast<DecltypeIdAST>(dtor->id))
    return id->decltypeSpecifier && denotes(id->decltypeSpecifier->type);

  auto enclosing =
      Binder::enclosingNestedNameSpecifier(ast->nestedNameSpecifier);

  if (auto id = ast_cast<SimpleTemplateIdAST>(dtor->id)) {
    Binder binder{check.unit_};
    binder.setScope(scope());
    return designates(binder.resolve(enclosing, id, /*checkTemplates=*/true));
  }

  auto name = ast_cast<NameIdAST>(dtor->id);
  if (!name) return false;

  auto unqualifiedLookupDesignates = [&] {
    for (auto current = scope(); current; current = current->parent()) {
      if (auto found = qualifiedLookupType(current, name->identifier))
        return designates(found);
    }
    return false;
  };

  if (!enclosing) {
    auto objectClass = objectClassOf(ast);
    return designates(qualifiedLookupType(objectClass, name->identifier)) ||
           unqualifiedLookupDesignates();
  }

  if (designates(qualifiedLookupType(enclosing->symbol, name->identifier)))
    return true;
  if (!unqualifiedLookupDesignates()) return false;

  warning(name->firstSourceLocation(),
          std::format("'{}' is not found in the scope nominated by the "
                      "nested-name-specifier",
                      name->identifier->value()));
  return true;
}

auto TypeChecker::Visitor::check_pseudo_destructor_access(
    MemberExpressionAST* ast) -> bool {
  auto objectType = ast->baseExpression->type;

  if (ast->accessOp == TokenKind::T_MINUS_GREATER) {
    auto pointerType = unqualified_cast<PointerType>(objectType);
    if (!pointerType) return false;
    objectType = pointerType->elementType();
  }

  auto cv = cv_qualifiers(objectType);
  objectType = unqualified_type(objectType);

  if (!traits.is_scalar(objectType)) {
    return false;
  }

  auto dtor = ast_cast<DestructorIdAST>(ast->unqualifiedId);
  if (!dtor) return false;

  if (ast->type) return true;

  if (auto qualifier = ast->nestedNameSpecifier) {
    if (!qualifier->symbol) return true;
    if (!traits.is_same(unqualified_type(qualifier->symbol->type()),
                        objectType)) {
      reportDestroyedTypeMismatch(dtor);
      return true;
    }
  }

  if (!namesDestroyedType(ast, dtor, objectType)) {
    reportDestroyedTypeMismatch(dtor);
    return true;
  }

  ast->type = control()->getPseudoDestructorType();

  return true;
}

auto TypeChecker::deducesReturnTypeAtInstantiation(ScopeSymbol* function,
                                                   const Type* returnType) const
    -> bool {
  if (!containsPlaceholderType(returnType)) return false;
  return isEnclosedInDependentTemplate(unit_, function, true);
}

auto TypeChecker::returnPlaceholder(ScopeSymbol* function,
                                    const Type* returnType) const
    -> const Type* {
  if (containsPlaceholderType(returnType)) return returnType;
  return unit_->placeholderReturnType(function);
}

auto TypeChecker::deduceReturnType(ScopeSymbol* function,
                                   const Type* placeholder,
                                   ExpressionAST* expression,
                                   SourceLocation location) -> bool {
  const auto traits = unit_->typeTraits();

  const Type* deducedType = nullptr;
  if (expression) {
    deducedType = deducePlaceholderType(placeholder, expression);
  } else if (type_cast<AutoType>(traits.remove_cv(placeholder)) ||
             type_cast<DecltypeAutoType>(placeholder)) {
    deducedType = unit_->control()->getVoidType();
  } else {
    error(location, std::format("cannot deduce '{}' from a return statement "
                                "with no operand",
                                to_diag_string(placeholder, "",
                                               diagnosticPrintOptions())));
  }

  auto funcType = type_cast<FunctionType>(function->type());
  if (!funcType) return false;

  const auto undeduced = containsPlaceholderType(funcType->returnType());
  if (!deducedType) {
    if (undeduced)
      recordReturnTypeDeduction(function, funcType,
                                PlaceholderDeduction::kFailed);
    return false;
  }

  if (!undeduced) {
    if (traits.is_same(funcType->returnType(), deducedType)) return true;
    error(location,
          std::format("inconsistent deduction for return type: deduced '{}' "
                      "here but '{}' earlier",
                      to_diag_string(deducedType, "", diagnosticPrintOptions()),
                      to_diag_string(funcType->returnType(), "",
                                     diagnosticPrintOptions())));
    return false;
  }

  unit_->setPlaceholderReturnType(function, placeholder);
  recordReturnTypeDeduction(
      function,
      unit_->control()->getFunctionType(
          deducedType,
          std::vector<const Type*>(funcType->parameterTypes().begin(),
                                   funcType->parameterTypes().end()),
          funcType->isVariadic(), funcType->cvQualifiers(),
          funcType->refQualifier(), funcType->exceptionSpecification()),
      PlaceholderDeduction::kDeduced);
  return true;
}

void TypeChecker::recordReturnTypeDeduction(ScopeSymbol* function,
                                            const FunctionType* functionType,
                                            PlaceholderDeduction outcome) {
  function->setType(functionType);
  function->setPlaceholderDeduction(outcome);
  auto functionSymbol = symbol_cast<FunctionSymbol>(function);
  if (!functionSymbol) return;
  for (auto declaration : functionSymbol->declarations()) {
    declaration->setType(functionType);
    declaration->setPlaceholderDeduction(outcome);
  }
}

void TypeChecker::check_closing_brace(ScopeSymbol* function,
                                      SourceLocation location) {
  if (function->placeholderDeduction() != PlaceholderDeduction::kNone) return;
  auto functionType = type_cast<FunctionType>(function->type());
  if (!functionType) return;
  auto returnType = functionType->returnType();
  if (!containsPlaceholderType(returnType)) return;
  if (deducesReturnTypeAtInstantiation(function, returnType)) return;
  (void)deduceReturnType(function, returnType, nullptr, location);
}

void TypeChecker::check_return_statement(ReturnStatementAST* ast,
                                         bool isDiscarded) {
  const Type* targetType = nullptr;
  ScopeSymbol* functionScope = nullptr;
  for (auto current = scope_; current; current = current->parent()) {
    if (!current) continue;
    if (current->isFunction() || current->isLambda() ||
        current->isBlockLiteral()) {
      if (auto functionType = type_cast<FunctionType>(current->type())) {
        targetType = functionType->returnType();
        functionScope = current;
      }
      break;
    }
  }

  if (!targetType) return;

  const auto traits = unit_->typeTraits();

  if (auto function = symbol_cast<FunctionSymbol>(functionScope);
      function && (function->isConstructor() || function->isDestructor())) {
    for (auto scope = scope_; scope && scope != functionScope;
         scope = scope->parent()) {
      auto block = symbol_cast<BlockSymbol>(scope);
      if (!block ||
          block->tryBlockScope() != TryBlockScope::kFunctionTryBlockHandler)
        continue;
      if (function->isConstructor())
        error(ast->returnLoc,
              "a return statement shall not appear in a handler of the "
              "function-try-block of a constructor");
      break;
    }
    if (ast->expression) {
      error(ast->expression->firstSourceLocation(),
            std::format(
                "{} should not return a value",
                function->isConstructor() ? "constructor" : "destructor"));
    }
    return;
  }

  const auto deducedReturnType =
      containsPlaceholderType(targetType) ||
      functionScope->placeholderDeduction() == PlaceholderDeduction::kDeduced;

  if (!ast->expression) {
    if (isDiscarded && deducedReturnType) return;
    if (auto placeholder = returnPlaceholder(functionScope, targetType);
        placeholder && !isDiscarded) {
      if (!deducesReturnTypeAtInstantiation(functionScope, targetType))
        (void)deduceReturnType(functionScope, placeholder, nullptr,
                               ast->returnLoc);
      return;
    }
    if (!containsPlaceholderType(targetType) &&
        !isDependent(unit_, targetType) && !traits.is_void(targetType)) {
      error(ast->returnLoc,
            std::format(
                "non-void function must return a value of type '{}'",
                to_diag_string(targetType, "", diagnosticPrintOptions())));
    }
    return;
  }

  if (isDiscarded && deducedReturnType) return;

  if (auto braced = ast_cast<BracedInitListAST>(ast->expression)) {
    if (!deducedReturnType) {
      if (isDependent(unit_, targetType)) return;
      check_list_initialization(targetType, ast->expression,
                                InitializationKind::kCopyListInitialization);
      checkPotentiallyInvokedDestructor(targetType,
                                        braced->firstSourceLocation());
      return;
    }
    if (deducesReturnTypeAtInstantiation(functionScope, targetType)) return;
    error(
        braced->firstSourceLocation(),
        std::format("cannot deduce '{}' from a return statement with a "
                    "braced-init-list operand",
                    to_diag_string(returnPlaceholder(functionScope, targetType),
                                   "", diagnosticPrintOptions())));
    if (containsPlaceholderType(targetType))
      recordReturnTypeDeduction(functionScope,
                                type_cast<FunctionType>(functionScope->type()),
                                PlaceholderDeduction::kFailed);
    return;
  }

  treatMoveEligibleOperandAsRvalue(ast->expression, /*isThrowOperand=*/false);

  if (deducesReturnTypeAtInstantiation(functionScope, targetType)) return;

  if (containsPlaceholderType(targetType) &&
      isUntypedAfterError(ast->expression)) {
    recordReturnTypeDeduction(functionScope,
                              type_cast<FunctionType>(functionScope->type()),
                              PlaceholderDeduction::kFailed);
    return;
  }

  if (auto placeholder = returnPlaceholder(functionScope, targetType);
      placeholder && !isDiscarded && ast->expression->type &&
      !isDependent(unit_, ast->expression->type)) {
    if (!deduceReturnType(functionScope, placeholder, ast->expression,
                          ast->expression->firstSourceLocation()))
      return;
    targetType = type_cast<FunctionType>(functionScope->type())->returnType();
  }

  if (isDependent(unit_, targetType)) return;
  if (ast->expression && isDependent(unit_, ast->expression)) return;
  if (ast->expression && ast->expression->type &&
      isDependent(unit_, ast->expression->type))
    return;

  if (traits.is_void(targetType)) {
    if (ast->expression->type && !traits.is_void(ast->expression->type)) {
      error(ast->expression->firstSourceLocation(),
            "void function should not return a value");
    }
    return;
  }

  auto seq = checkImplicitConversion(ast->expression, targetType);
  bool initializationIsValid = bool(seq);
  if (seq.requiresCopyConstruction && !seq.copyConstructor)
    initializationIsValid = false;

  if (!initializationIsValid) {
    InitContext ctx{*this};
    diagnoseConversionFailure(
        ctx,
        InitializedEntity::returnObject(targetType,
                                        ast->expression->firstSourceLocation()),
        ast->expression);
    return;
  }

  diagnoseAmbiguousConversion(seq, ast->expression);
  applyImplicitConversion(seq, ast->expression);

  if (DesignatesAutomaticBlockLiteral{traits}.designates(ast->expression))
    error(ast->expression->firstSourceLocation(),
          "a block literal that captures entities has automatic storage "
          "duration and cannot be returned");
  useConversionFunction(ast->expression);
  checkPotentiallyInvokedDestructor(targetType,
                                    ast->expression->firstSourceLocation());
}

void TypeChecker::treatMoveEligibleOperandAsRvalue(ExpressionAST* expr,
                                                   bool isThrowOperand) {
  if (!expr || expr->valueCategory != ValueCategory::kLValue) return;

  auto idExpression = ast_cast<IdExpressionAST>(stripParentheses(expr));
  if (!idExpression) return;

  auto entity = idExpression->symbol;
  if (!unit_->typeTraits().is_implicitly_movable_entity(entity)) return;

  for (auto scope = scope_; scope != entity->parent();
       scope = scope->parent()) {
    auto block = symbol_cast<BlockSymbol>(scope);
    if (!block) return;
    if (isThrowOperand && block->tryBlockScope() == TryBlockScope::kTryBlock)
      return;
  }

  auto operand = expr;
  while (auto nested = ast_cast<NestedExpressionAST>(operand)) {
    nested->valueCategory = ValueCategory::kXValue;
    operand = nested->expression;
  }
  operand->valueCategory = ValueCategory::kXValue;
  loweredSplice(operand)->valueCategory = ValueCategory::kXValue;
}

auto TypeChecker::implicit_conversion(ExpressionAST*& yyast,
                                      const Type* targetType,
                                      InitializationKind initializationKind)
    -> bool {
  Visitor visitor{*this};
  return visitor.implicit_conversion(yyast, targetType, initializationKind);
}

auto TypeChecker::check_bool_condition(ExpressionAST*& expr, bool maybeConstant)
    -> bool {
  if (!expr || !expr->type) return false;
  if (isDependent(unit_, expr->type)) return true;

  auto conditionType = expr->type;

  Visitor visitor{*this};
  if (visitor.contextual_conversion_to_bool(expr)) {
    if (maybeConstant) fold_condition(expr);
    return true;
  }

  error(
      expr->firstSourceLocation(),
      std::format("invalid condition expression of type '{}'",
                  to_diag_string(conditionType, "", diagnosticPrintOptions())));
  return false;
}

void TypeChecker::fold_condition(ExpressionAST*& expr) {
  if (!expr || isDependent(unit_, expr)) return;
  if (isImmediateFunctionContext()) return;
  if (auto constant = ast_cast<ConstExpressionAST>(expr);
      constant && constant->constValue)
    return;

  ASTInterpreter interpreter{unit_, scope_};
  auto value = interpreter.evaluateForFolding(expr);
  if (!value) return;
  expr = ConstExpressionAST::create(
      unit_->arena(), expr, unit_->arena()->make<ConstValue>(std::move(*value)),
      false, ConstantEvaluationKind::kNone, nullptr, expr->valueCategory,
      expr->type);
}

auto TypeChecker::fold_constexpr_condition(ExpressionAST*& expr)
    -> std::optional<bool> {
  if (!expr || isDependent(unit_, expr)) return std::nullopt;

  ASTInterpreter interpreter{unit_, scope_};
  auto value = interpreter.evaluate(expr);
  check_constant_expression(expr, value, "constexpr if condition");
  if (!value) return std::nullopt;

  auto taken = interpreter.toBool(*value);
  if (!taken) return std::nullopt;

  if (auto constant = ast_cast<ConstExpressionAST>(expr)) {
    constant->constValue = unit_->arena()->make<ConstValue>(std::move(*value));
    constant->evaluationKind =
        ConstantEvaluationKind::kManifestlyConstantEvaluated;
    constant->evaluationScope = scope_;
    return taken;
  }

  expr = ConstExpressionAST::create(
      unit_->arena(), expr, unit_->arena()->make<ConstValue>(std::move(*value)),
      false, ConstantEvaluationKind::kManifestlyConstantEvaluated, scope_,
      ValueCategory::kPrValue, unit_->control()->getBoolType());
  return taken;
}

void TypeChecker::check_discarded_value(ExpressionAST*& expr) {
  Visitor visitor{*this};
  visitor.stdconv_.discardedValue(expr);
}

void TypeChecker::set_named_symbol_result(ExpressionAST* ast, Symbol* symbol) {
  Visitor visitor{*this};
  visitor.setNamedSymbolResult(ast, symbol);
}

void TypeChecker::check_integral_condition(ExpressionAST*& expr) {
  if (!expr || !expr->type) return;
  if (isDependent(unit_, expr->type)) return;

  auto traits = unit_->typeTraits();
  Visitor visitor{*this};

  auto conditionType = expr->type;

  if (traits.is_class_or_union(traits.remove_cv(conditionType)))
    (void)visitor.stdconv_.convertClassOperand(
        expr, ClassOperandTarget::kIntegralOrEnumeration);

  if (!traits.is_integral(expr->type) && !traits.is_enum(expr->type)) {
    error(expr->firstSourceLocation(),
          std::format(
              "condition of type '{}' is not of integral or "
              "enumeration type",
              to_diag_string(conditionType, "", diagnosticPrintOptions())));
    return;
  }

  visitor.stdconv_.promoteOperand(expr);
  fold_condition(expr);
}

void TypeChecker::useConversionFunction(ExpressionAST* expr) {
  auto cast = ast_cast<ImplicitCastExpressionAST>(expr);
  if (!cast) return;
  if (cast->castKind != ImplicitCastKind::kUserDefinedConversion) return;
  (void)useFunction(cast->conversionFunction, expr->firstSourceLocation());
}

auto TypeChecker::useFunction(FunctionSymbol* function, SourceLocation loc)
    -> bool {
  if (!function) return false;

  ASTRewriter::requireFunctionDefinition(
      unit_, function, loc,
      scope_ ? scope_->enclosingFunctionOrSelf() : nullptr);

  if (rejectsUndeducedPlaceholder(function, loc)) return true;

  if (!unit_->typeTraits().is_deleted_function(function)) return false;

  if (function->isDefaulted() && function->isConstructor()) {
    auto classSymbol = symbol_cast<ClassSymbol>(function->parent());
    auto functionType = type_cast<FunctionType>(function->type());
    const bool isDefaultConstructor =
        functionType && functionType->parameterTypes().empty();

    if (classSymbol && isDefaultConstructor) {
      error(loc,
            std::format("call to implicitly-deleted default constructor of "
                        "'{}'",
                        to_diag_string(classSymbol->name())));
      return true;
    }
  }

  error(loc, std::format("use of deleted function '{}'",
                         to_diag_string(function->name())));

  return true;
}

auto TypeChecker::rejectsUndeducedPlaceholder(Symbol* entity,
                                              SourceLocation loc) -> bool {
  if (auto function = symbol_cast<FunctionSymbol>(entity))
    ASTRewriter::completeDeducedReturnType(unit_, function);
  if (!unit_->typeTraits().has_undeduced_placeholder_type(entity)) return false;
  if (entity->placeholderDeduction() != PlaceholderDeduction::kFailed) {
    error(loc, std::format("cannot name '{}' while its placeholder type is "
                           "undeduced",
                           to_diag_string(entity->name())));
  }
  return true;
}

void TypeChecker::error(SourceLocation loc, std::string message) {
  if (!reportErrors_) return;
  if (!unit_->config().checkTypes) return;
  unit_->error(loc, std::move(message));
}

void TypeChecker::warning(SourceLocation loc, std::string message) {
  if (!reportErrors_) return;
  unit_->warning(loc, std::move(message));
}

void TypeChecker::note(SourceLocation loc, std::string message) {
  if (!reportErrors_) return;
  unit_->note(loc, std::move(message));
}

auto TypeChecker::checkImplicitConversion(ExpressionAST* expr,
                                          const Type* targetType)
    -> ImplicitConversionSequence {
  StandardConversion stdconv(unit_, unit_->language() == LanguageKind::kC);
  stdconv.setTypeChecker(this);
  return stdconv.computeConversionSequence(expr, targetType);
}

auto TypeChecker::append_default_arguments(FunctionSymbol* function,
                                           List<ExpressionAST*>** list,
                                           SourceLocation location) -> bool {
  if (!list) return true;

  StandardConversion stdconv(unit_, unit_->language() == LanguageKind::kC);
  stdconv.setAccessingScope(scope_);
  stdconv.setTypeChecker(this);
  return stdconv.appendDefaultArguments(function, list, location);
}

void TypeChecker::initializeBracedArgument(ExpressionAST*& argument,
                                           const Type* parameterType) {
  auto bracedInitList = ast_cast<BracedInitListAST>(argument);
  if (!bracedInitList) return;

  SeparateObjectInitialization parameter{*this};
  auto traits = unit_->typeTraits();
  auto referencedType = traits.remove_reference(parameterType);
  if (referencedType != parameterType &&
      listReferenceBindingElement(traits, referencedType, bracedInitList))
    return;

  if (traits.initializer_list_element_type(parameterType)) {
    check_braced_init_list(traits.remove_cvref(parameterType), bracedInitList,
                           InitializationKind::kCopyListInitialization);
    return;
  }

  check_list_initialization(traits.remove_cv(parameterType), argument,
                            InitializationKind::kCopyListInitialization);
  if (referencedType != parameterType && traits.is_array(referencedType) &&
      traits.is_array(argument->type))
    (void)StandardConversion{unit_}.temporaryMaterialization(argument);
}

void TypeChecker::convertSplicerOperand(ExpressionAST*& expression) {
  if (!expression || !expression->type) return;
  if (isDependent(unit_, expression)) return;
  TranslationUnit::ImmediateFunctionContextScope immediate{unit_, true};
  (void)implicit_conversion(expression,
                            unit_->control()->getBuiltinMetaInfoType());
}

void TypeChecker::applyImplicitConversion(
    const ImplicitConversionSequence& sequence, ExpressionAST*& expr) {
  StandardConversion stdconv(unit_, unit_->language() == LanguageKind::kC);
  stdconv.setAccessingScope(scope_);
  stdconv.setTypeChecker(this);
  stdconv.applyConversionSequence(sequence, expr);
  evaluateImmediateInvocation(&expr);
}

void TypeChecker::convertInitializer(
    const ImplicitConversionSequence& conversion, ExpressionAST*& initializer) {
  applyImplicitConversion(conversion, initializer);
  Visitor visitor{*this};
  visitor.stdconv_.checkInitializedObject(conversion, initializer);
}

auto TypeChecker::findOverloads(ScopeSymbol* scope, const Name* name) const
    -> std::vector<FunctionSymbol*> {
  OverloadResolution resolution(unit_);
  return resolution.findCandidates(scope, name).functions;
}

auto TypeChecker::collectOverloads(Symbol* symbol) const
    -> std::vector<FunctionSymbol*> {
  OverloadResolution resolution(unit_);
  return resolution.collectCandidates(symbol);
}

auto TypeChecker::lookupOperator(const Type* type, TokenKind op,
                                 const Type* rightType, ExpressionAST* leftExpr,
                                 ExpressionAST* rightExpr,
                                 BuiltinOperatorConversions* builtinConversions)
    -> FunctionSymbol* {
  OverloadResolution resolution(unit_);
  resolution.excludeCandidate(excludedOperatorCandidate_);
  auto result = resolution.lookupOperator(scope_, type, op, rightType, leftExpr,
                                          rightExpr, builtinConversions);
  lastOperatorLookupAmbiguous_ = resolution.wasLastLookupAmbiguous();
  lastOperatorRewritten_ = resolution.wasLastOperatorRewritten();
  lastOperatorReversed_ = resolution.wasLastOperatorReversed();
  return result;
}

void TypeChecker::requireFunctionDefinition(FunctionSymbol* function) {
  ASTRewriter::requireFunctionDefinition(unit_, function);
}

auto TypeChecker::hasConstantValue(FieldSymbol* field) -> bool {
  ASTRewriter::requireFieldInitializer(unit_, field);
  if (!field->initializer()) return false;
  if (!isDeclaredConstant(field)) return false;
  return ASTInterpreter{unit_}.evaluate(field->initializer()).has_value();
}

auto TypeChecker::getInitDeclaratorLocation(InitDeclaratorAST* ast,
                                            VariableSymbol* var) const
    -> SourceLocation {
  if (!ast) return var ? var->location() : SourceLocation{};

  auto loc = ast->firstSourceLocation();
  if (loc) return loc;

  if (auto declarator = ast->declarator) {
    if (auto id = ast_cast<IdDeclaratorAST>(declarator->coreDeclarator)) {
      if (auto nameId = ast_cast<NameIdAST>(id->unqualifiedId)) {
        if (nameId->identifierLoc) return nameId->identifierLoc;
      }
      loc = id->firstSourceLocation();
      if (loc) return loc;
    }

    loc = declarator->firstSourceLocation();
    if (loc) return loc;
  }

  return var ? var->location() : SourceLocation{};
}
auto TypeChecker::isClosureConversionFunction(FunctionSymbol* function)
    -> bool {
  if (!TypeTraits::is_closure_type(function->parent())) return false;
  return name_cast<ConversionFunctionId>(function->name()) != nullptr;
}

auto TypeChecker::isImmediateInvocation(ExpressionAST* ast,
                                        FunctionSymbol* function) const
    -> bool {
  if (function->isConsteval()) return true;

  auto call = ast_cast<CallExpressionAST>(ast);
  if (!call) return false;

  auto idExpr = ast_cast<IdExpressionAST>(call->baseExpression);
  if (!idExpr) return false;

  return ASTInterpreter::builtinIsConstantOnly(
      resolveBuiltinFunctionKind(idExpr));
}

auto TypeChecker::isImmediateFunctionContext() const -> bool {
  if (unit_->isImmediateFunctionContext()) return true;
  auto function = scope_ ? scope_->enclosingFunctionOrSelf() : nullptr;
  return function && function->isConsteval();
}

auto TypeChecker::canEscalate(FunctionSymbol* function) const -> bool {
  if (!function) return false;
  if (function->isConsteval()) return false;
  if (TypeTraits::is_closure_type(function->parent()) &&
      function->name() == unit_->control()->getOperatorId(TokenKind::T_LPAREN))
    return true;
  if (function->isDefaulted() &&
      !unit_->typeTraits().is_user_provided(function))
    return true;
  if (function->isDestructor()) return false;
  if (!function->isConstexpr() || function->isExplicitSpecialization())
    return false;
  return function->isSpecialization() || function->instantiationPattern();
}

auto TypeChecker::isEscalationContext() const -> bool {
  if (!unit_->isPotentiallyEvaluated()) return false;
  if (unit_->isTemplatedContext()) return false;
  if (isImmediateFunctionContext()) return false;
  return !isEnclosedInDependentTemplate(unit_, scope_, true);
}

auto TypeChecker::enclosingEscalatingFunction() const -> FunctionSymbol* {
  auto enclosing = scope_ ? scope_->enclosingFunctionOrSelf() : nullptr;
  return canEscalate(enclosing) ? enclosing : nullptr;
}

void TypeChecker::deferImmediateEscalation(SourceLocation location) {
  if (unit_->isDeferredInitializer() &&
      !unit_->defersImmediateEscalationToOwner()) {
    unit_->deferImmediateEscalation(location, nullptr);
    return;
  }
  auto escalatingFunction = enclosingEscalatingFunction();
  if (!escalatingFunction && !reportErrors_) return;
  unit_->deferImmediateEscalation(location, escalatingFunction);
}

void TypeChecker::deferImmediateConstantExpression(ExpressionAST* ast) {
  if (!isEscalationContext() || isDependent(unit_, ast)) return;
  auto value = ASTInterpreter{unit_, scope_}.evaluate(ast);
  if (!value || !isImmediateObject(*value)) return;
  deferImmediateEscalation(ast->firstSourceLocation());
}

namespace {
struct DesignatesImmediateEntity {
  TranslationUnit* unit;

  [[nodiscard]] auto operator()(FunctionSymbol* function) const -> bool {
    return function->isConsteval();
  }

  [[nodiscard]] auto operator()(VariableSymbol* variable) const -> bool {
    return refersToImmediateObject(variable);
  }

  [[nodiscard]] auto operator()(FieldSymbol* field) const -> bool {
    return refersToImmediateObject(field);
  }

  [[nodiscard]] auto operator()(OverloadSetSymbol* overloadSet) const -> bool {
    auto function = designatedFunction(overloadSet);
    return function && function->isConsteval();
  }

  [[nodiscard]] auto operator()(Symbol*) const -> bool { return false; }

  template <typename S>
  [[nodiscard]] auto refersToImmediateObject(S* variable) const -> bool {
    auto traits = unit->typeTraits();
    if (!traits.is_usable_in_constant_expressions(variable)) return false;
    return unit->refersToImmediateObject(
        traits.initializing_declaration(variable),
        *traits.constant_initialized_value(variable));
  }
};
}  // namespace

void TypeChecker::deferImmediateReference(ExpressionAST* ast) {
  auto named = StandardConversion::namedExpression(ast);
  auto entity = StandardConversion::namedEntity(named);
  if (!entity || !visit(DesignatesImmediateEntity{unit_}, entity)) return;
  if (!isEscalationContext()) return;
  deferImmediateEscalation(named->firstSourceLocation());
}

auto TypeChecker::resolveImmediateInvocation(ConstExpressionAST* constant,
                                             FunctionSymbol* function,
                                             std::optional<ConstValue> value,
                                             SourceLocation location) -> bool {
  constant->isDeferredImmediateInvocation = false;
  unit_->dischargeImmediateEscalations(constant->firstSourceLocation(),
                                       constant->lastSourceLocation());

  if (!value || !isFullyInitialized(*value)) {
    if (auto escalatingFunction = enclosingEscalatingFunction()) {
      escalatingFunction->setConsteval(true);
      return false;
    }

    error(location,
          std::format(
              "call to immediate function '{}' is not a constant expression",
              function ? to_diag_string(function->name()) : std::string{}));
    return false;
  }

  if (isImmediateObject(*value) && isEscalationContext())
    deferImmediateEscalation(location);

  constant->constValue = unit_->arena()->make<ConstValue>(std::move(*value));
  return true;
}

auto TypeChecker::finishImmediateInvocation(ExpressionAST** ast,
                                            FunctionSymbol* function,
                                            std::optional<ConstValue> value,
                                            const Type* type,
                                            ValueCategory valueCategory,
                                            SourceLocation location) -> bool {
  auto constant =
      ConstExpressionAST::create(unit_->arena(), *ast, nullptr, false,
                                 ConstantEvaluationKind::kImmediateInvocation,
                                 scope_, valueCategory, type);
  *ast = constant;
  return resolveImmediateInvocation(constant, function, std::move(value),
                                    location);
}

void TypeChecker::deferImmediateInvocation(ExpressionAST** ast) {
  unit_->dischargeImmediateEscalations((*ast)->firstSourceLocation(),
                                       (*ast)->lastSourceLocation());
  auto invocation =
      ConstExpressionAST::create(unit_->arena(), *ast, nullptr, true,
                                 ConstantEvaluationKind::kImmediateInvocation,
                                 scope_, (*ast)->valueCategory, (*ast)->type);
  *ast = invocation;
}

void TypeChecker::evaluateImmediateInvocation(ExpressionAST** ast) {
  if (!ast || !*ast) return;
  deferImmediateReference(*ast);
  if (ast_cast<ConstExpressionAST>(*ast)) return;
  if (!unit_->isPotentiallyEvaluated()) return;
  if (isImmediateFunctionContext()) return;

  auto function = invokedFunction(unit_, *ast);
  if (!function) return;
  if (!isImmediateInvocation(*ast, function)) {
    if (isClosureConversionFunction(function))
      deferImmediateConstantExpression(*ast);
    return;
  }
  if (!isEscalationContext() || isDependent(unit_, *ast)) return;

  if (unit_->isDeferredInitializer()) {
    deferImmediateInvocation(ast);
    return;
  }

  ASTInterpreter interpreter{unit_, scope_};
  auto value = is_glvalue(*ast) ? interpreter.evaluateAddress(*ast)
                                : interpreter.evaluate(*ast);

  (void)finishImmediateInvocation(ast, function, std::move(value), (*ast)->type,
                                  (*ast)->valueCategory,
                                  (*ast)->firstSourceLocation());
}

namespace {
struct DeferredImmediateUses final : ASTVisitor {
  struct Invocation {
    ConstExpressionAST* ast;
    DefaultInitializerContext context;
  };
  struct Aggregate {
    TypeChecker::DeferredAggregateInitialization initialization;
    DefaultInitializerContext context;
  };
  std::vector<Invocation> invocations;
  std::vector<Aggregate> aggregates;
  DefaultInitializerContext context;

  explicit DeferredImmediateUses(DefaultInitializerContext context = {})
      : context(context) {}

  void visit(ConstExpressionAST* ast) override {
    if (ast->isDeferredImmediateInvocation)
      invocations.push_back({ast, context});
  }

  void visit(DefaultInitializerExpressionAST* ast) override {
    auto saved = context;
    if (!context.location) context = ast->context;
    accept(ast->expression);
    context = saved;
  }

  void visit(LambdaExpressionAST* ast) override {
    for (auto capture : ListView{ast->captureList}) accept(capture);
  }

  void visit(BracedInitListAST* ast) override {
    visitElements(ast, Initializer{ast}.expressionList());
  }

  void visit(TypeConstructionAST* ast) override {
    if (ast->constructorSymbol) {
      ASTVisitor::visit(ast);
      return;
    }
    visitElements(ast, ast->expressionList);
  }

  void visitElements(ExpressionAST* ast, List<ExpressionAST*>* elements) {
    TypeChecker::DeferredAggregateInitialization aggregate{ast, {}};
    for (auto element : ListView{elements}) {
      auto initializer = defaultMemberInitializerOf(element);
      if (!initializer) {
        accept(element);
        continue;
      }
      aggregate.defaultInitializers.emplace_back(
          symbol_cast<FieldSymbol>(initializer->context.entity), initializer);
    }
    if (!aggregate.defaultInitializers.empty())
      aggregates.push_back({std::move(aggregate), context});
  }

  [[nodiscard]] static auto defaultMemberInitializerOf(ExpressionAST* element)
      -> DefaultInitializerExpressionAST* {
    if (auto designated = ast_cast<DesignatedInitializerClauseAST>(element))
      element = designated->initializer;
    auto initializer = ast_cast<DefaultInitializerExpressionAST>(element);
    if (!initializer) return nullptr;
    if (!symbol_cast<FieldSymbol>(initializer->context.entity)) return nullptr;
    return initializer;
  }
};
}  // namespace

void TypeChecker::evaluateImmediateInitializer(ExpressionAST* initializer) {
  if (!initializer || !isEscalationContext() || unit_->isDeferredInitializer())
    return;
  DeferredImmediateUses uses;
  uses.accept(initializer);
  for (const auto& [aggregate, context] : uses.aggregates)
    evaluateDeferredAggregateInitialization(aggregate, context);
  for (const auto& [invocation, context] : uses.invocations) {
    auto value = evaluateDeferredInvocation(invocation, context);
    (void)resolveImmediateInvocation(
        invocation, invokedFunction(unit_, invocation->expression),
        std::move(value),
        context.location ? context.location
                         : invocation->firstSourceLocation());
  }
}

auto TypeChecker::evaluateDeferredUses(
    DefaultInitializerExpressionAST* initializer,
    const DefaultInitializerContext& context, bool aggregate) -> bool {
  if (!initializer->expression) return false;
  if (unit_->isDeferredInitializer() || !isEscalationContext()) return false;

  auto function = invokedFunction(unit_, initializer->expression);
  if (function && isImmediateInvocation(initializer->expression, function))
    deferImmediateInvocation(&initializer->expression);

  DeferredImmediateUses uses{context};
  uses.accept(initializer->expression);

  for (auto& [initialization, evaluationContext] : uses.aggregates)
    evaluateDeferredAggregateInitialization(initialization, evaluationContext);

  auto location = context.location;
  if (!location) location = initializer->firstSourceLocation();

  auto escalating = false;
  for (const auto& [invocation, evaluationContext] : uses.invocations) {
    auto value = evaluateDeferredInvocation(invocation, evaluationContext);
    if (!aggregate) {
      (void)resolveImmediateInvocation(
          invocation, invokedFunction(unit_, invocation->expression),
          std::move(value), location);
      continue;
    }
    invocation->isDeferredImmediateInvocation = false;
    if (!value || !isFullyInitialized(*value)) {
      escalating = true;
      continue;
    }
    if (isImmediateObject(*value)) escalating = true;
    invocation->constValue =
        unit_->arena()->make<ConstValue>(std::move(*value));
  }
  return escalating;
}

void TypeChecker::evaluateDeferredAggregateInitialization(
    const DeferredAggregateInitialization& initialization,
    const DefaultInitializerContext& context) {
  auto isImmediateInvocation = false;
  for (const auto& [field, initializer] : initialization.defaultInitializers) {
    if (field->hasImmediateEscalatingInitializer())
      isImmediateInvocation = true;
    auto defaultInitializer =
        ast_cast<DefaultInitializerExpressionAST>(initializer);
    const auto& evaluationContext =
        context.location ? context : defaultInitializer->context;
    if (evaluateDeferredUses(defaultInitializer, evaluationContext, true))
      isImmediateInvocation = true;
  }
  if (!isImmediateInvocation) return;
  evaluateImmediateAggregateInitialization(initialization.ast,
                                           initialization.ast->type,
                                           initialization.defaultInitializers);
}

auto TypeChecker::evaluateDeferredInvocation(
    ConstExpressionAST* invocation, const DefaultInitializerContext& context)
    -> std::optional<ConstValue> {
  ASTInterpreter interpreter{unit_, scope_};
  interpreter.setDefaultInitializerContext(context);
  if (is_glvalue(invocation))
    return interpreter.evaluateAddress(invocation->expression);
  return interpreter.evaluate(invocation->expression);
}

void TypeChecker::evaluateDefaultInitializer(
    ExpressionAST* ast, bool hasImmediateEscalatingSubexpression) {
  auto initializer = ast_cast<DefaultInitializerExpressionAST>(ast);
  if (!initializer) return;
  ASTRewriter::requireDefinitionsNamedBy(unit_, initializer->expression);
  if (carriesImmediateEscalation(initializer->context,
                                 hasImmediateEscalatingSubexpression) &&
      isEscalationContext()) {
    auto location = initializer->context.location;
    deferImmediateEscalation(location ? location
                                      : initializer->firstSourceLocation());
  }
  (void)evaluateDeferredUses(initializer, initializer->context, false);
}

auto TypeChecker::carriesImmediateEscalation(
    const DefaultInitializerContext& context,
    bool hasImmediateEscalatingSubexpression) -> bool {
  auto parameter = symbol_cast<ParameterSymbol>(context.entity);
  if (!parameter) return false;
  if (!hasImmediateEscalatingSubexpression &&
      !parameter->hasImmediateEscalatingDefaultArgument())
    return false;
  auto function = parameter->enclosingFunction();
  return !function || !function->isConsteval();
}

auto TypeChecker::evaluateAggregateDefaultInitializer(ExpressionAST* ast)
    -> bool {
  auto initializer = ast_cast<DefaultInitializerExpressionAST>(ast);
  if (!initializer) return false;
  ASTRewriter::requireDefinitionsNamedBy(unit_, initializer->expression);
  return evaluateDeferredUses(initializer, initializer->context, true);
}

void TypeChecker::evaluateImmediateAggregateInitialization(
    ExpressionAST* ast, const Type* type,
    std::span<const std::pair<FieldSymbol*, ExpressionAST*>>
        defaultInitializers) {
  if (unit_->isDeferredInitializer() || !isEscalationContext()) return;
  if (!ast->type) ast->type = type;

  auto location = ast->firstSourceLocation();
  unit_->dischargeImmediateEscalations(location, ast->lastSourceLocation());

  auto value = ASTInterpreter{unit_, scope_}.evaluate(ast);
  if (!value || !isFullyInitialized(*value)) {
    deferImmediateEscalation(location);
    return;
  }

  if (isImmediateObject(*value)) deferImmediateEscalation(location);

  auto object = std::get_if<std::shared_ptr<ConstObject>>(&*value);
  if (!object || !*object) return;

  auto arena = unit_->arena();
  for (const auto& [field, initializer] : defaultInitializers) {
    auto member = (*object)->subobject(field);
    auto defaultInitializer =
        ast_cast<DefaultInitializerExpressionAST>(initializer);
    if (!member || !defaultInitializer->expression) continue;
    auto expression = defaultInitializer->expression;
    defaultInitializer->expression = ConstExpressionAST::create(
        arena, expression, arena->make<ConstValue>(*member), false,
        ConstantEvaluationKind::kImmediateInvocation, scope_,
        expression->valueCategory, expression->type);
  }
}

void TypeChecker::useImmediateEscalatingInitializer(SourceLocation location) {
  if (!isEscalationContext()) return;
  if (auto escalatingFunction = enclosingEscalatingFunction()) {
    escalatingFunction->setConsteval(true);
    return;
  }
  error(location,
        "immediate-escalating expression must appear in an "
        "immediate-escalating function");
}

auto TypeChecker::evaluateImmediateConstruction(ExpressionAST** initializer,
                                                FunctionSymbol* constructor,
                                                const Type* type,
                                                SourceLocation location,
                                                Symbol* destination) -> bool {
  if (!constructor || !initializer) return false;
  if (!unit_->isPotentiallyEvaluated()) return false;
  if (unit_->isDeferredInitializer()) return false;
  if (isImmediateFunctionContext()) return false;
  if (!constructor->isConsteval()) return false;
  if (isDependent(unit_, type)) return false;
  if (isDependent(unit_, *initializer)) return false;

  ASTInterpreter interpreter{unit_, scope_};
  auto value = destination ? interpreter.initializationValue(
                                 destination, constructor, *initializer)
                           : interpreter.evaluateConstructorFromExprs(
                                 constructor, type,
                                 Initializer{*initializer}.arguments());

  *initializer = makeClassConstruction(unit_, type, constructor, *initializer);
  return finishImmediateInvocation(initializer, constructor, std::move(value),
                                   type, ValueCategory::kPrValue, location);
}

}  // namespace cxx

#include "private/builtins_typechecker-priv.h"
