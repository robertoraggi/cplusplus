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
#include <cxx/const_value.h>
#include <cxx/implicit_conversion_sequence.h>
#include <cxx/overload_resolution.h>
#include <cxx/source_location.h>
#include <cxx/standard_conversion.h>
#include <cxx/symbols_fwd.h>
#include <cxx/token.h>
#include <cxx/types_fwd.h>

#include <optional>
#include <span>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cxx {
class InitializedEntity;
class TranslationUnit;
struct BuiltinOperatorConversions;
struct DeferredAccessCheck;

[[nodiscard]] auto isUntypedAfterError(ExpressionAST* expr) -> bool;

[[nodiscard]] auto stripParentheses(ExpressionAST* expr) -> ExpressionAST*;

[[nodiscard]] auto stripImplicitCasts(ExpressionAST* expr) -> ExpressionAST*;

struct CalledFunction {
  ExpressionAST* callee = nullptr;
  FunctionSymbol* function = nullptr;
};

[[nodiscard]] auto calledFunction(ExpressionAST* expression) -> CalledFunction;

struct PlaceholderReplacement {
  Symbol* declaration = nullptr;
  const Type* type = nullptr;
};

[[nodiscard]] auto fold_concept_id(TranslationUnit* unit, ExpressionAST* ast)
    -> ExpressionAST*;

class TypeChecker {
 public:
  explicit TypeChecker(TranslationUnit* unit);

  [[nodiscard]] auto translationUnit() const -> TranslationUnit*;

  [[nodiscard]] auto reportErrors() const -> bool { return reportErrors_; }
  void setReportErrors(bool reportErrors) { reportErrors_ = reportErrors; }

  void setExpressionPosition(ExpressionPosition expressionPosition) {
    expressionPosition_ = expressionPosition;
  }

  void setScope(ScopeSymbol* scope) { scope_ = scope; }
  [[nodiscard]] auto scope() const -> ScopeSymbol* { return scope_; }

  void setDeferredAccessChecks(std::vector<DeferredAccessCheck>* checks) {
    deferredAccessChecks_ = checks;
  }
  [[nodiscard]] auto diagnosticPrintOptions() const -> TypePrintOptions;

  void operator()(ExpressionAST** ast);

  void check(ExpressionAST** ast);

  void check(DeclarationAST* ast);

  void check_consteval_block(ConstevalBlockDeclarationAST* ast);

  void check_return_statement(ReturnStatementAST* ast,
                              bool isDiscarded = false);

  void check_closing_brace(FunctionSymbol* function, SourceLocation location);

  void treatMoveEligibleOperandAsRvalue(ExpressionAST* expr,
                                        bool isThrowOperand);

  auto check_bool_condition(ExpressionAST*& ast, bool maybeConstant = false)
      -> bool;
  [[nodiscard]] auto fold_constexpr_condition(ExpressionAST*& ast)
      -> std::optional<bool>;
  void check_constant_expression(ExpressionAST* ast,
                                 const std::optional<ConstValue>& value,
                                 std::string_view construct);
  void check_discarded_value(ExpressionAST*& ast);
  void check_integral_condition(ExpressionAST*& ast);
  void set_named_symbol_result(ExpressionAST* ast, Symbol* symbol);
  void check_init_declarator(InitDeclaratorAST* initDecl,
                             SpecifierAST* typeSpecifier,
                             PlaceholderReplacement* listReplacement = nullptr,
                             ArrayCopyPolicy arrayCopyPolicy =
                                 ArrayCopyPolicy::kBracedInitializerOnly);
  void check_variable_initializer(VariableSymbol* var,
                                  ExpressionAST*& initializer,
                                  SourceLocation location,
                                  ArrayCopyPolicy arrayCopyPolicy =
                                      ArrayCopyPolicy::kBracedInitializerOnly);
  void check_exception_initializer(TypeExceptionDeclarationAST* ast);
  [[nodiscard]] auto check_member_initialization(
      FieldSymbol* field, ExpressionAST*& initializer, InitializationKind kind,
      ArrayCopyPolicy arrayCopyPolicy = ArrayCopyPolicy::kBracedInitializerOnly)
      -> FunctionSymbol*;
  void check_condition_declaration(ConditionExpressionAST* ast);
  void check_field_initializer(FieldSymbol* field);
  [[nodiscard]] auto check_default_argument(ParameterSymbol* parameter)
      -> ExpressionAST*;
  void check_mem_initializers(FunctionBodyAST* ast,
                              ArrayCopyPolicy arrayCopyPolicy =
                                  ArrayCopyPolicy::kBracedInitializerOnly);
  void bind_template_parameter_base_initializers(FunctionBodyAST* ast);
  void check_braced_init_list(const Type* type, BracedInitListAST* ast,
                              InitializationKind initializationKind);
  void check_list_initialization(const Type* type, ExpressionAST*& expression,
                                 InitializationKind initializationKind);
  [[nodiscard]] auto append_default_arguments(FunctionSymbol* function,
                                              List<ExpressionAST*>** list,
                                              SourceLocation location) -> bool;

  void checkConstructorAccess(FunctionSymbol* constructor,
                              ClassSymbol* objectClass,
                              SourceLocation location);
  void checkDestructorAccess(FunctionSymbol* destructor,
                             ClassSymbol* objectClass, SourceLocation location);
  void checkPotentiallyInvokedDestructor(const Type* type,
                                         SourceLocation location,
                                         ClassSymbol* objectClass = nullptr);
  void checkTemporaryBoundToMember(FieldSymbol* field,
                                   ExpressionAST* initializer,
                                   std::string_view initializerKind,
                                   SourceLocation location);
  void initializeBracedArgument(ExpressionAST*& argument,
                                const Type* parameterType);

  [[nodiscard]] auto check_class_initializer(
      const Type* targetType, ExpressionAST*& initializer,
      SourceLocation location, List<ExpressionAST*>** argumentList = nullptr)
      -> FunctionSymbol*;

  [[nodiscard]] auto check_class_initializer(
      const InitializedEntity& entity, ExpressionAST*& initializer,
      List<ExpressionAST*>** argumentList) -> FunctionSymbol*;

  [[nodiscard]] auto deduceArrayType(const Type* type, Initializer initializer,
                                     bool allowEmptyBraced = false)
      -> const Type*;

  [[nodiscard]] auto deduceAutoType(const Type* declaredType,
                                    const Type* initializerType) -> const Type*;

  [[nodiscard]] static auto isPotentiallyThrowing(ExpressionAST* expr,
                                                  TranslationUnit* unit)
      -> bool;

  [[nodiscard]] auto deducePlaceholderType(const Type* declaredType,
                                           ExpressionAST* initializer)
      -> const Type*;

  [[nodiscard]] auto deduceDeclaredPlaceholderReplacement(
      const Type* declaredType, ExpressionAST* initializer,
      SourceLocation location) -> const Type*;

  [[nodiscard]] auto deduceClassTemplateSpecialization(
      SpecifierAST* typeSpecifier, const std::vector<ExpressionAST*>& arguments,
      bool isListInitialization, bool isCopyInitialization,
      SourceLocation location) -> const Type*;

  auto getInitDeclaratorLocation(InitDeclaratorAST* ast,
                                 VariableSymbol* var) const -> SourceLocation;

  [[nodiscard]] auto implicit_conversion(
      ExpressionAST*& expr, const Type* targetType,
      InitializationKind initializationKind =
          InitializationKind::kCopyInitialization) -> bool;

  [[nodiscard]] auto checkImplicitConversion(ExpressionAST* expr,
                                             const Type* targetType)
      -> ImplicitConversionSequence;

  void applyImplicitConversion(const ImplicitConversionSequence& sequence,
                               ExpressionAST*& expr);

  void convertInitializer(const ImplicitConversionSequence& conversion,
                          ExpressionAST*& initializer);

  void diagnoseAmbiguousConversion(const ImplicitConversionSequence& sequence,
                                   ExpressionAST* expr);

  [[nodiscard]] auto lookupOperator(
      const Type* type, TokenKind op, const Type* rightType = nullptr,
      ExpressionAST* leftExpr = nullptr, ExpressionAST* rightExpr = nullptr,
      BuiltinOperatorConversions* builtinConversions = nullptr)
      -> FunctionSymbol*;

  [[nodiscard]] auto collectOverloads(Symbol* symbol) const
      -> std::vector<FunctionSymbol*>;

  [[nodiscard]] auto findOverloads(ScopeSymbol* scope, const Name* name) const
      -> std::vector<FunctionSymbol*>;

  [[nodiscard]] auto wasLastOperatorLookupAmbiguous() const -> bool {
    return lastOperatorLookupAmbiguous_;
  }

  [[nodiscard]] auto wasLastOperatorRewritten() const -> bool {
    return lastOperatorRewritten_;
  }

  [[nodiscard]] auto wasLastOperatorReversed() const -> bool {
    return lastOperatorReversed_;
  }

  void excludeOperatorCandidate(FunctionSymbol* function) {
    excludedOperatorCandidate_ = function;
  }

  void warning(SourceLocation loc, std::string message);
  void error(SourceLocation loc, std::string message);
  void note(SourceLocation loc, std::string message);
  auto useFunction(FunctionSymbol* function, SourceLocation loc) -> bool;
  void deferImmediateReference(ExpressionAST* ast);

  [[nodiscard]] auto rejectsUndeducedPlaceholder(Symbol* entity,
                                                 SourceLocation loc) -> bool;

  void useConversionFunction(ExpressionAST* expr);

  void requireFunctionDefinition(FunctionSymbol* function);

  [[nodiscard]] auto hasConstantValue(FieldSymbol* field) -> bool;

  [[nodiscard]] auto evaluateImmediateConstruction(
      ExpressionAST** initializer, FunctionSymbol* constructor,
      const Type* type, SourceLocation location, Symbol* destination = nullptr)
      -> bool;

  void evaluateImmediateInvocation(ExpressionAST** ast);
  void convertSplicerOperand(ExpressionAST*& expression);
  void evaluateImmediateInitializer(ExpressionAST* initializer);

  void evaluateDefaultInitializer(
      ExpressionAST* initializer,
      bool hasImmediateEscalatingSubexpression = false);

  [[nodiscard]] auto evaluateAggregateDefaultInitializer(
      ExpressionAST* initializer) -> bool;

  struct DeferredAggregateInitialization {
    ExpressionAST* ast = nullptr;
    std::vector<std::pair<FieldSymbol*, ExpressionAST*>> defaultInitializers;
  };

  void evaluateImmediateAggregateInitialization(
      ExpressionAST* ast, const Type* type,
      std::span<const std::pair<FieldSymbol*, ExpressionAST*>>
          defaultInitializers);

  void useImmediateEscalatingInitializer(SourceLocation location);

  [[nodiscard]] auto enterAggregateInitialization(ClassSymbol* classSymbol)
      -> bool;

  void leaveAggregateInitialization(ClassSymbol* classSymbol);

  class SeparateObjectInitialization {
   public:
    explicit SeparateObjectInitialization(TypeChecker& checker)
        : checker_(checker),
          enclosingAggregates_(
              std::exchange(checker.aggregatesBeingInitialized_, {})) {}

    ~SeparateObjectInitialization() {
      checker_.aggregatesBeingInitialized_ = std::move(enclosingAggregates_);
    }

    SeparateObjectInitialization(const SeparateObjectInitialization&) = delete;
    auto operator=(const SeparateObjectInitialization&)
        -> SeparateObjectInitialization& = delete;

   private:
    TypeChecker& checker_;
    std::unordered_set<ClassSymbol*> enclosingAggregates_;
  };

 private:
  void fold_condition(ExpressionAST*& ast);

  [[nodiscard]] auto introducesVolatileExpression(ExpressionAST* ast) const
      -> bool;
  [[nodiscard]] auto deducePlaceholderReplacement(const Type* declaredType,
                                                  ExpressionAST* initializer)
      -> const Type*;
  [[nodiscard]] auto deduceReplacementFromType(const Type* declaredType,
                                               const Type* initializerType,
                                               bool forwardsLvalue)
      -> const Type*;

  [[nodiscard]] auto returnPlaceholder(ScopeSymbol* function,
                                       const Type* returnType) const
      -> const Type*;

  [[nodiscard]] auto deduceReturnType(ScopeSymbol* function,
                                      const Type* placeholder,
                                      ExpressionAST* expression,
                                      SourceLocation location) -> bool;

  void recordReturnTypeDeduction(ScopeSymbol* function,
                                 const FunctionType* functionType,
                                 PlaceholderDeduction outcome);

  [[nodiscard]] auto deducesReturnTypeAtInstantiation(
      ScopeSymbol* function, const Type* returnType) const -> bool;

  void checkSpecialMemberAccess(FunctionSymbol* function,
                                ClassSymbol* objectClass, std::string_view kind,
                                SourceLocation location);

  struct Visitor;
  struct CheckMemInitializers;

  [[nodiscard]] auto finishImmediateInvocation(ExpressionAST** ast,
                                               FunctionSymbol* function,
                                               std::optional<ConstValue> value,
                                               const Type* type,
                                               ValueCategory valueCategory,
                                               SourceLocation location) -> bool;

  [[nodiscard]] auto resolveImmediateInvocation(ConstExpressionAST* constant,
                                                FunctionSymbol* function,
                                                std::optional<ConstValue> value,
                                                SourceLocation location)
      -> bool;

  void deferImmediateInvocation(ExpressionAST** ast);

  [[nodiscard]] auto evaluateDeferredUses(
      DefaultInitializerExpressionAST* initializer,
      const DefaultInitializerContext& context, bool aggregate) -> bool;

  [[nodiscard]] static auto carriesImmediateEscalation(
      const DefaultInitializerContext& context,
      bool hasImmediateEscalatingSubexpression) -> bool;

  void evaluateDeferredAggregateInitialization(
      const DeferredAggregateInitialization& initialization,
      const DefaultInitializerContext& context);

  [[nodiscard]] auto evaluateDeferredInvocation(
      ConstExpressionAST* invocation, const DefaultInitializerContext& context)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto isImmediateInvocation(ExpressionAST* ast,
                                           FunctionSymbol* function) const
      -> bool;

  [[nodiscard]] static auto isClosureConversionFunction(
      FunctionSymbol* function) -> bool;

  [[nodiscard]] auto isImmediateFunctionContext() const -> bool;

  [[nodiscard]] auto canEscalate(FunctionSymbol* function) const -> bool;
  [[nodiscard]] auto enclosingEscalatingFunction() const -> FunctionSymbol*;

  void deferImmediateConstantExpression(ExpressionAST* ast);
  void deferImmediateEscalation(SourceLocation location);
  [[nodiscard]] auto isEscalationContext() const -> bool;

  TranslationUnit* unit_ = nullptr;
  ScopeSymbol* scope_ = nullptr;
  std::vector<DeferredAccessCheck>* deferredAccessChecks_ = nullptr;
  bool reportErrors_ = false;
  ExpressionPosition expressionPosition_ = ExpressionPosition::kOperand;
  bool lastOperatorLookupAmbiguous_ = false;
  bool lastOperatorRewritten_ = false;
  bool lastOperatorReversed_ = false;
  FunctionSymbol* excludedOperatorCandidate_ = nullptr;
  std::unordered_set<ClassSymbol*> aggregatesBeingInitialized_;
};
}  // namespace cxx
