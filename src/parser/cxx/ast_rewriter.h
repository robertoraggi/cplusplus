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

#include <cxx/access_control.h>
#include <cxx/ast.h>
#include <cxx/binder.h>
#include <cxx/dependent_types.h>
#include <cxx/diagnostic.h>
#include <cxx/diagnostics_client.h>
#include <cxx/names_fwd.h>
#include <cxx/token_fwd.h>

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace cxx {
class TranslationUnit;
class Control;
class TypeChecker;
class Arena;
class FieldSymbol;
struct PendingInstantiation;
struct PlaceholderReplacement;

class [[nodiscard]] ASTRewriter {
  explicit ASTRewriter(TranslationUnit* unit, ScopeSymbol* scope,
                       std::vector<TemplateArgument> templateArguments);

 public:
  ~ASTRewriter();

  static auto paste(TranslationUnit* unit, ScopeSymbol* scope,
                    StatementAST* ast) -> StatementAST*;

  static auto instantiate(
      TranslationUnit* unit, List<TemplateArgumentAST*>* templateArgumentList,
      Symbol* symbol, SourceLocation instantiationLoc = {},
      bool sfinaeContext = false, bool argsComplete = false,
      bool declarationOnly = false, bool retainEnclosingTemplateLevels = false,
      bool isOverloadCandidate = false,
      std::vector<Diagnostic>* substitutionFailure = nullptr) -> Symbol*;

  static auto instantiateOverloadCandidate(
      TranslationUnit* unit, List<TemplateArgumentAST*>* deducedArguments,
      FunctionSymbol* function, SourceLocation instantiationLoc,
      bool argsComplete, std::vector<Diagnostic>* substitutionFailure = nullptr)
      -> FunctionSymbol*;

  static void instantiateSelectedSpecializationDefinition(
      TranslationUnit* unit, FunctionSymbol* selected,
      List<TemplateArgumentAST*>* deducedArguments);

  static auto ensureCompleteClass(TranslationUnit* unit,
                                  ClassSymbol* classSymbol) -> bool;

  static void requireExplicitInstantiationMember(TranslationUnit* unit,
                                                 FunctionSymbol* function,
                                                 SourceLocation location);

  static void requireExplicitInstantiationMember(TranslationUnit* unit,
                                                 FieldSymbol* member);

  [[nodiscard]] static auto hasInstantiableDefinition(FieldSymbol* member)
      -> bool;

  static void requireExplicitInstantiationMembers(TranslationUnit* unit,
                                                  ClassSymbol* instance,
                                                  SourceLocation location);

  [[nodiscard]] static auto evaluateConcept(
      TranslationUnit* unit, ConceptSymbol* conceptSymbol,
      List<TemplateArgumentAST*>* templateArgumentList) -> std::optional<bool>;

  [[nodiscard]] static auto markExplicitInstantiationDeclared(
      TranslationUnit* unit, List<TemplateArgumentAST*>* templateArgumentList,
      Symbol* symbol) -> Symbol*;

  static void reportPendingInstantiationErrors(TranslationUnit* unit,
                                               Symbol* primaryTemplate,
                                               Symbol* instantiated,
                                               SourceLocation instantiationLoc);

  static void completePendingExceptionSpecification(TranslationUnit* unit,
                                                    FunctionSymbol* function);

  static auto substituteDefaultTypeId(
      TranslationUnit* unit, TypeIdAST* typeId,
      const std::vector<TemplateArgument>& templateArguments, int depth,
      ScopeSymbol* scope) -> TypeIdAST*;

  static auto substituteDefaultExpression(
      TranslationUnit* unit, ExpressionAST* expression,
      const std::vector<TemplateArgument>& templateArguments, int depth,
      ScopeSymbol* scope) -> ExpressionAST*;

  static auto substituteParameterClause(
      TranslationUnit* unit, ParameterDeclarationClauseAST* parameters,
      const std::vector<TemplateArgument>& templateArguments, int depth,
      ScopeSymbol* scope) -> ParameterDeclarationClauseAST*;

  static auto substituteParameterTypes(
      TranslationUnit* unit, ParameterDeclarationClauseAST* parameters,
      const std::vector<TemplateArgument>& templateArguments, int depth,
      ScopeSymbol* scope) -> std::optional<std::vector<const Type*>>;

  static auto findPartialSpecializationPattern(
      TranslationUnit* unit, ClassSymbol* primary,
      List<TemplateArgumentAST*>* templateArgumentList) -> ClassSymbol*;

  [[nodiscard]] static auto findUndeducedPartialSpecializationParameter(
      TranslationUnit* unit, TemplateDeclarationAST* templateDeclaration,
      const std::vector<TemplateArgument>& templateArguments)
      -> TemplateParameterAST*;

  auto translationUnit() const -> TranslationUnit* { return unit_; }

  auto templateArguments() const -> const std::vector<TemplateArgument>& {
    return templateArguments_;
  }

  [[nodiscard]] auto templateArgumentAt(int depth, int index) const
      -> const TemplateArgument*;

  [[nodiscard]] auto templateArgumentFor(Symbol* templateParameter) const
      -> const TemplateArgument*;

  [[nodiscard]] auto writtenTypeArgumentSpecifierFor(
      Symbol* templateParameter) const -> NamedTypeSpecifierAST*;

  [[nodiscard]] auto retainsEnclosingTemplateLevels() const -> bool {
    return retainsEnclosingTemplateLevels_;
  }

  void setRetainsEnclosingTemplateLevels(bool value) {
    retainsEnclosingTemplateLevels_ = value;
    binder_.setRetainsEnclosingTemplateLevels(value);
  }

  [[nodiscard]] auto substitutedSymbol(Symbol* templateParameter) const
      -> Symbol*;

  [[nodiscard]] auto substitutedNonTypeValue(IdExpressionAST* ast)
      -> ExpressionAST*;

  [[nodiscard]] auto hasUnresolvedParameterPack(AST* ast) const -> bool;

  void inheritEnclosingTemplateArguments(Symbol* symbol);

  auto declaration(DeclarationAST* ast) -> DeclarationAST*;

  auto specifier(SpecifierAST* ast) -> SpecifierAST*;

  auto statement(StatementAST* ast) -> StatementAST*;

  auto completePendingBody(FunctionSymbol* func, bool captureBodyErrors = false)
      -> std::vector<Diagnostic>;

  static void completePendingMemberInstantiations(TranslationUnit* unit);

  static auto completePendingBodyFor(TranslationUnit* unit,
                                     FunctionSymbol* function,
                                     bool captureBodyErrors = false)
      -> std::vector<Diagnostic>;

  static void requireVirtualMemberDefinitions(TranslationUnit* unit,
                                              ClassSymbol* classSymbol);

  static void requireVTableForKeyFunction(TranslationUnit* unit,
                                          FunctionSymbol* function);

  static void requireConstructorInitializers(TranslationUnit* unit,
                                             FunctionSymbol* constructor);

  static void requirePotentiallyInvokedDestructors(TranslationUnit* unit,
                                                   FunctionSymbol* function);

  static void requireCompleteDefinitionTypes(TranslationUnit* unit,
                                             FunctionSymbol* function);

  static void requireCompleteDefinitionTypes(TranslationUnit* unit,
                                             BlockLiteralSymbol* block);

  static void requireDestructorOfType(TranslationUnit* unit, const Type* type);

  static void requireFunctionDefinition(TranslationUnit* unit,
                                        FunctionSymbol* function,
                                        SourceLocation location = {},
                                        FunctionSymbol* caller = nullptr);

  static void requireDefinitionsNeededBy(TranslationUnit* unit,
                                         FunctionSymbol* function,
                                         SourceLocation location,
                                         FunctionSymbol* caller);
  static void completeConstexprBodyOf(TranslationUnit* unit,
                                      FunctionSymbol* function);

  static void requireFieldDefinition(TranslationUnit* unit, FieldSymbol* field);

  static void requireDefinitionsNamedBy(TranslationUnit* unit, AST* ast);

  static void requireFieldInitializer(TranslationUnit* unit,
                                      FieldSymbol* field);

  static void requireVariableInitializer(TranslationUnit* unit,
                                         VariableSymbol* variable,
                                         SourceLocation location = {});

  static void requireVariableValue(TranslationUnit* unit,
                                   VariableSymbol* variable,
                                   SourceLocation location = {});

  static void noteInstantiationRequestedHere(
      TranslationUnit* unit, Symbol* primaryTemplate,
      const std::vector<TemplateArgument>& templateArguments,
      SourceLocation instantiationLoc);

  [[nodiscard]] static auto requireDefaultArgument(TranslationUnit* unit,
                                                   ParameterSymbol* parameter)
      -> ExpressionAST*;

  static void inheritTemplateDefaultArguments(
      TranslationUnit* unit, FunctionSymbol* primary,
      std::span<const TemplateArgument> templateArguments,
      FunctionDeclaratorChunkAST* specialization);

  static void completeDeducedReturnType(TranslationUnit* unit, Symbol* symbol);

  static auto completedSymbolType(TranslationUnit* unit, Symbol* symbol)
      -> const Type*;

  static void instantiateStaticDataMemberDefinition(TranslationUnit* unit,
                                                    Symbol* member);

  void setInstantiatingFunctionTemplateSpecialization(bool value) {
    instantiatingFunctionTemplateSpecialization_ = value;
  }

  void setDepth(int depth) { depth_ = depth; }
  auto depth() const -> int { return depth_; }

  void instantiateOutOfClassMemberDefinitions(ClassSymbol* pattern,
                                              ClassSymbol* instanceClass);

  static void attachPatternDefinition(TranslationUnit* unit,
                                      FunctionSymbol* function);

  static void attachPatternDefinition(TranslationUnit* unit,
                                      VariableSymbol* variable);

  [[nodiscard]] static auto evaluateSpecializationConstraints(
      TranslationUnit* unit, FunctionSymbol* symbol, FunctionSymbol* primary)
      -> std::optional<bool>;

  [[nodiscard]] static auto associatedConstraints(TranslationUnit* unit,
                                                  Symbol* symbol)
      -> std::vector<ExpressionAST*>;

  [[nodiscard]] static auto evaluateAssociatedConstraints(TranslationUnit* unit,
                                                          Symbol* symbol)
      -> std::optional<bool>;

  [[nodiscard]] static auto checkAssociatedConstraints(
      TranslationUnit* unit, Symbol* symbol,
      const std::vector<TemplateArgument>& templateArguments, int depth)
      -> bool;

  [[nodiscard]] static auto checkTemplateIdConstraints(
      TranslationUnit* unit, Symbol* symbol,
      const std::vector<TemplateArgument>& templateArguments, int depth,
      SourceLocation location) -> bool;

  [[nodiscard]] static auto typeConstraintExpression(
      TranslationUnit* unit, ConstraintTypeParameterSymbol* parameter)
      -> ExpressionAST*;

  [[nodiscard]] static auto isMoreConstrained(TranslationUnit* unit,
                                              Symbol* symbol, Symbol* other)
      -> bool;

  [[nodiscard]] static auto isMorePartialOrderingConstrained(
      TranslationUnit* unit, FunctionSymbol* function, FunctionSymbol* other)
      -> bool;

 private:
  static void requireCompleteDefinitionType(TranslationUnit* unit,
                                            std::string_view role,
                                            const Type* type,
                                            SourceLocation location,
                                            std::string_view definitionKind);

  [[nodiscard]] auto instantiateSeparately(ExpressionAST* pattern,
                                           Symbol* owner,
                                           std::string_view construct)
      -> ExpressionAST*;

  [[nodiscard]] static auto patternDefaultArgument(
      TranslationUnit* unit, ParameterDeclarationAST* pattern)
      -> ExpressionAST*;

  [[nodiscard]] static auto declaresDefaultArgument(
      ParameterDeclarationAST* pattern) -> bool;

  void error(SourceLocation loc, std::string message);
  void warning(SourceLocation loc, std::string message);
  void note(SourceLocation loc, std::string message);

  [[nodiscard]] auto check(ExpressionAST* ast, ExpressionPosition position =
                                                   ExpressionPosition::kOperand)
      -> ExpressionAST*;

  class TemplateParameterDeclarationGuard {
   public:
    explicit TemplateParameterDeclarationGuard(ASTRewriter& rewrite)
        : rewrite_(rewrite),
          saved_(std::exchange(rewrite.rewritingTemplateParameterDeclaration_,
                               true)) {}

    ~TemplateParameterDeclarationGuard() {
      rewrite_.rewritingTemplateParameterDeclaration_ = saved_;
    }

    TemplateParameterDeclarationGuard(
        const TemplateParameterDeclarationGuard&) = delete;
    auto operator=(const TemplateParameterDeclarationGuard&)
        -> TemplateParameterDeclarationGuard& = delete;

   private:
    ASTRewriter& rewrite_;
    bool saved_;
  };

  [[nodiscard]] auto rewritingTemplateParameterDeclaration() const -> bool {
    return rewritingTemplateParameterDeclaration_;
  }

  struct RewritePartialSpecialization;
  struct ConstraintSubsumption;

  [[nodiscard]] static auto substituteTemplateArgumentList(
      TranslationUnit* unit, List<TemplateArgumentAST*>* templateArgumentList,
      const std::vector<TemplateArgument>& templateArguments, int depth,
      ScopeSymbol* scope) -> List<TemplateArgumentAST*>*;

  struct PartialSpecializationResult {
    Symbol* symbol = nullptr;
    bool resolutionFailed = false;

    [[nodiscard]] auto handled() const -> bool {
      return symbol || resolutionFailed;
    }
  };

  static auto tryPartialSpecialization(
      TranslationUnit* unit, ClassSymbol* classSymbol,
      const std::vector<TemplateArgument>& templateArguments)
      -> PartialSpecializationResult;

  static auto tryPartialSpecialization(
      TranslationUnit* unit, VariableSymbol* variableSymbol,
      const std::vector<TemplateArgument>& templateArguments)
      -> PartialSpecializationResult;

  [[nodiscard]] static auto checkConstraintExpression(
      TranslationUnit* unit, Symbol* symbol, ExpressionAST* constraint,
      const std::vector<TemplateArgument>& templateArguments, int depth)
      -> std::optional<bool>;

  [[nodiscard]] auto constraintSatisfaction(ExpressionAST* constraint)
      -> std::optional<bool>;

  [[nodiscard]] auto foldExpandedConstraintSatisfaction(
      ExpressionAST* pattern, SourceLocation ellipsisLoc, TokenKind op)
      -> std::optional<bool>;

  void substituteNamedParameters(AST* ast);

  auto control() const -> Control*;
  auto arena() const -> Arena*;
  auto binder() -> Binder& { return binder_; }

  auto takeBodyErrors() -> std::vector<Diagnostic> {
    return std::move(bodyErrors_);
  }

  auto restrictedToDeclarations() const -> bool;
  void setRestrictedToDeclarations(bool restrictedToDeclarations);

  void setClassInstanceToComplete(ClassSymbol* classSymbol) {
    classInstanceToComplete_ = classSymbol;
  }

  [[nodiscard]] auto substitutionFailed() const -> bool {
    return substitutionFailed_;
  }

  [[nodiscard]] auto shouldStopSubstitution() const -> bool;

  class TemplateLevelGuard {
   public:
    TemplateLevelGuard(ASTRewriter& rewrite, int depth,
                       std::vector<TemplateArgument> arguments);
    ~TemplateLevelGuard();

    TemplateLevelGuard(const TemplateLevelGuard&) = delete;
    auto operator=(const TemplateLevelGuard&) -> TemplateLevelGuard& = delete;

   private:
    ASTRewriter& rewrite_;
    int depth_;
    std::vector<TemplateArgument> arguments_;
    List<TemplateArgumentAST*>* writtenArguments_;
  };

  class ImmediateContextGuard {
   public:
    explicit ImmediateContextGuard(ASTRewriter& rewrite);
    ~ImmediateContextGuard();

    ImmediateContextGuard(const ImmediateContextGuard&) = delete;
    auto operator=(const ImmediateContextGuard&)
        -> ImmediateContextGuard& = delete;

    [[nodiscard]] auto substitutionFailed() const -> bool;

   private:
    ASTRewriter& rewrite_;
    SilentDiagnosticsScope silent_;
    bool substitutionFailed_;
  };

  class BodyErrorScope {
   public:
    explicit BodyErrorScope(ASTRewriter& rewrite);
    ~BodyErrorScope();

    BodyErrorScope(const BodyErrorScope&) = delete;
    auto operator=(const BodyErrorScope&) -> BodyErrorScope& = delete;

   private:
    ASTRewriter& rewrite_;
    bool rewritingFunctionBody_;
    std::optional<CapturingDiagnosticsScope> capture_;
  };

  void markSubstitutionFailure() {
    if (!shouldCaptureBodyErrors()) substitutionFailed_ = true;
  }

  template <typename T>
  class ListAppender {
   public:
    ListAppender(Arena* arena, List<T*>*& head) : arena_(arena), tail_(&head) {}

    void operator()(T* value) {
      *tail_ = make_list_node(arena_, value);
      tail_ = &(*tail_)->next;
    }

   private:
    Arena* arena_;
    List<T*>** tail_;
  };

  template <typename T, typename Rewrite>
  [[nodiscard]] auto rewriteList(List<T*>* source, Rewrite rewriteNode)
      -> List<T*>* {
    List<T*>* result = nullptr;
    ListAppender<T> append{arena(), result};
    for (auto node : ListView{source}) {
      auto value = std::invoke(rewriteNode, this, node);
      if constexpr (std::is_convertible_v<decltype(value), T*>)
        append(value);
      else
        append(ast_cast<T>(value));
    }
    return result;
  }

  [[nodiscard]] auto rewriteSpecifierList(
      List<SpecifierAST*>* source, DeclSpecs& specs,
      TemplateDeclarationAST* templateHead = nullptr) -> List<SpecifierAST*>*;

  auto unit(UnitAST* ast) -> UnitAST*;
  auto expression(ExpressionAST* ast) -> ExpressionAST*;
  [[nodiscard]] auto takeExpressionPosition(ExpressionAST* ast)
      -> ExpressionPosition;
  [[nodiscard]] auto finishExpressionRewrite(ExpressionAST* expr,
                                             ExpressionPosition position)
      -> ExpressionAST*;
  auto contextuallyConvertedBool(ExpressionAST* ast) -> ExpressionAST*;
  auto contextuallyConvertedConstantBool(ExpressionAST* ast) -> ExpressionAST*;
  auto constantExpression(ExpressionAST* ast) -> ExpressionAST*;
  [[nodiscard]] auto constantValueExpression(ExpressionAST* ast)
      -> ExpressionAST*;
  void requireConstantExpression(ExpressionAST* ast,
                                 std::string_view construct);
  auto unevaluatedExpression(ExpressionAST* ast) -> ExpressionAST*;

  auto rewriteExpressionList(List<ExpressionAST*>* source)
      -> List<ExpressionAST*>*;
  [[nodiscard]] auto rewriteMemInitializerList(List<MemInitializerAST*>* source)
      -> List<MemInitializerAST*>*;
  auto genericAssociation(GenericAssociationAST* ast) -> GenericAssociationAST*;
  auto designator(DesignatorAST* ast) -> DesignatorAST*;
  auto templateParameter(TemplateParameterAST* ast) -> TemplateParameterAST*;
  void recordDefaultTemplateArgument(TemplateParameterAST* parameter,
                                     TemplateParameterAST* pattern);
  auto rewriteTemplateHead(TemplateDeclarationAST* ast)
      -> TemplateDeclarationAST*;
  auto rewriteMemberTemplateHead(Symbol* patternSymbol)
      -> TemplateDeclarationAST*;
  auto ptrOperator(PtrOperatorAST* ast) -> PtrOperatorAST*;
  auto coreDeclarator(CoreDeclaratorAST* ast) -> CoreDeclaratorAST*;
  auto declaratorChunk(DeclaratorChunkAST* ast) -> DeclaratorChunkAST*;
  auto unqualifiedId(UnqualifiedIdAST* ast) -> UnqualifiedIdAST*;
  auto nestedNameSpecifier(NestedNameSpecifierAST* ast,
                           ClassSymbol* memberScope = nullptr,
                           bool qualifiesDestructor = false)
      -> NestedNameSpecifierAST*;
  auto memberPointerClass(NestedNameSpecifierAST* ast)
      -> NestedNameSpecifierAST*;
  auto functionBody(FunctionBodyAST* ast) -> FunctionBodyAST*;
  [[nodiscard]] auto enterBlock(BlockSymbol* pattern) -> BlockSymbol*;
  auto lambdaBody(StatementAST* ast) -> CompoundStatementAST*;
  auto templateArgument(TemplateArgumentAST* ast) -> TemplateArgumentAST*;
  [[nodiscard]] auto rewriteTemplateArgumentList(
      List<TemplateArgumentAST*>* source) -> List<TemplateArgumentAST*>*;
  [[nodiscard]] auto typeArgumentSymbol(TypeIdAST* typeId) const -> Symbol*;
  [[nodiscard]] auto remapTypeName(Symbol* symbol) -> Symbol*;
  [[nodiscard]] auto writtenTemplateArguments(
      List<TemplateArgumentAST*>* templateArgumentList) const
      -> std::optional<std::vector<TemplateArgument>>;
  void appendDefaultTemplateArguments(
      TemplateTypeParameterSymbol* templateParameter,
      List<TemplateArgumentAST*>*& templateArgumentList);
  [[nodiscard]] auto expandPackArgument(
      TemplateArgumentAST* argument, ListAppender<TemplateArgumentAST>& append)
      -> bool;
  auto exceptionSpecifier(ExceptionSpecifierAST* ast) -> ExceptionSpecifierAST*;
  [[nodiscard]] auto pendingExceptionSpecifierMark() const -> std::size_t;
  void associatePendingExceptionSpecifiers(
      std::size_t mark, FunctionSymbol* function,
      ExceptionSpecifierAST* functionExceptionSpecifier,
      std::function<void()> refreshType);
  void completePendingExceptionSpecifiers(std::size_t mark);
  void resolvePendingExceptionSpecifier(std::size_t index);
  [[nodiscard]] auto hasPendingExceptionSpecifier(
      ClassSymbol* classSymbol) const -> bool;
  auto requirement(RequirementAST* ast) -> RequirementAST*;
  auto newInitializer(NewInitializerAST* ast) -> NewInitializerAST*;
  auto memInitializer(MemInitializerAST* ast) -> MemInitializerAST*;
  auto lambdaCapture(LambdaCaptureAST* ast) -> LambdaCaptureAST*;
  auto exceptionDeclaration(ExceptionDeclarationAST* ast)
      -> ExceptionDeclarationAST*;
  auto attributeSpecifier(AttributeSpecifierAST* ast) -> AttributeSpecifierAST*;
  [[nodiscard]] auto attributeSpecifierList(
      List<AttributeSpecifierAST*>* source) -> List<AttributeSpecifierAST*>*;
  [[nodiscard]] auto expandAlignmentSpecifier(
      AttributeSpecifierAST* ast, ListAppender<AttributeSpecifierAST>& append)
      -> bool;
  auto attributeToken(AttributeTokenAST* ast) -> AttributeTokenAST*;

  auto splicer(SplicerAST* ast) -> SplicerAST*;
  auto globalModuleFragment(GlobalModuleFragmentAST* ast)
      -> GlobalModuleFragmentAST*;
  auto privateModuleFragment(PrivateModuleFragmentAST* ast)
      -> PrivateModuleFragmentAST*;
  auto moduleDeclaration(ModuleDeclarationAST* ast) -> ModuleDeclarationAST*;
  auto moduleName(ModuleNameAST* ast) -> ModuleNameAST*;
  auto moduleQualifier(ModuleQualifierAST* ast) -> ModuleQualifierAST*;
  auto modulePartition(ModulePartitionAST* ast) -> ModulePartitionAST*;
  auto importName(ImportNameAST* ast) -> ImportNameAST*;
  struct ConstantValueVisitor;
  [[nodiscard]] auto remappedConstant(const ConstValue* value)
      -> const ConstValue*;

  [[nodiscard]] auto inheritConstantInitializer(Symbol* pattern,
                                                ExpressionAST* initializer)
      -> ExpressionAST*;

  auto initDeclarator(InitDeclaratorAST* ast, const DeclSpecs& declSpecs,
                      PlaceholderReplacement& listReplacement)
      -> InitDeclaratorAST*;
  auto declarator(DeclaratorAST* ast) -> DeclaratorAST*;
  auto usingDeclarator(UsingDeclaratorAST* ast, bool usingIfExists = false)
      -> UsingDeclaratorAST*;
  auto enumerator(EnumeratorAST* ast, EnumeratorSymbol* previous)
      -> EnumeratorAST*;
  auto typeId(TypeIdAST* ast) -> TypeIdAST*;
  auto handler(HandlerAST* ast) -> HandlerAST*;
  auto baseSpecifier(BaseSpecifierAST* ast) -> BaseSpecifierAST*;
  auto requiresClause(RequiresClauseAST* ast) -> RequiresClauseAST*;
  auto parameterDeclarationClause(ParameterDeclarationClauseAST* ast)
      -> ParameterDeclarationClauseAST*;
  void parameterDeclaration(ParameterDeclarationAST* ast,
                            ListAppender<ParameterDeclarationAST>& append);
  auto trailingReturnType(TrailingReturnTypeAST* ast) -> TrailingReturnTypeAST*;
  auto lambdaSpecifier(LambdaSpecifierAST* ast) -> LambdaSpecifierAST*;
  auto typeConstraint(TypeConstraintAST* ast) -> TypeConstraintAST*;
  auto attributeArgumentClause(AttributeArgumentClauseAST* ast)
      -> AttributeArgumentClauseAST*;
  auto attribute(AttributeAST* ast) -> AttributeAST*;
  auto attributeUsingPrefix(AttributeUsingPrefixAST* ast)
      -> AttributeUsingPrefixAST*;
  auto newPlacement(NewPlacementAST* ast) -> NewPlacementAST*;
  auto nestedNamespaceSpecifier(NestedNamespaceSpecifierAST* ast)
      -> NestedNamespaceSpecifierAST*;
  auto asmOperand(AsmOperandAST* ast) -> AsmOperandAST*;
  auto asmQualifier(AsmQualifierAST* ast) -> AsmQualifierAST*;
  auto asmClobber(AsmClobberAST* ast) -> AsmClobberAST*;
  auto asmGotoLabel(AsmGotoLabelAST* ast) -> AsmGotoLabelAST*;

 private:
  struct VisitorBase {
    ASTRewriter& rewrite;

    [[nodiscard]] auto translationUnit() const -> TranslationUnit* {
      return rewrite.unit_;
    }
    [[nodiscard]] auto control() const -> Control* { return rewrite.control(); }
    [[nodiscard]] auto arena() const -> Arena* { return rewrite.arena(); }
    [[nodiscard]] auto binder() const -> Binder* { return &rewrite.binder_; }
  };

  struct UnitVisitor;
  struct DeclarationVisitor;
  struct StatementVisitor;
  struct ExpressionVisitor;
  struct GenericAssociationVisitor;
  struct DesignatorVisitor;
  struct TemplateParameterVisitor;
  struct SpecifierVisitor;
  struct PtrOperatorVisitor;
  struct CoreDeclaratorVisitor;
  struct DeclaratorChunkVisitor;
  struct UnqualifiedIdVisitor;
  struct NestedNameSpecifierVisitor;
  struct FunctionBodyVisitor;
  struct TemplateArgumentVisitor;
  struct ExceptionSpecifierVisitor;
  struct RequirementVisitor;
  struct NewInitializerVisitor;
  struct MemInitializerVisitor;
  struct LambdaCaptureVisitor;
  struct ExceptionDeclarationVisitor;
  struct AttributeSpecifierVisitor;
  struct AttributeTokenVisitor;

 private:
  auto rewriter() -> ASTRewriter* { return this; }

  auto shouldReportCheckErrors() const -> bool;
  auto shouldCaptureBodyErrors() const -> bool;

  [[nodiscard]] auto typeChecker() -> TypeChecker;

  void addEnclosingTemplateArguments(int depth,
                                     std::vector<TemplateArgument> arguments);

  [[nodiscard]] auto referencedParameterPacks(AST* ast) const
      -> std::vector<ParameterPackSymbol*>;

  [[nodiscard]] auto findReferencedParameterPack(AST* ast) const
      -> ParameterPackSymbol*;

  [[nodiscard]] auto packReferencedBy(List<SpecifierAST*>* specifiers) const
      -> ParameterPackSymbol*;

  [[nodiscard]] auto expandedParameterPack(TypeIdAST* typeId) const
      -> ParameterPackSymbol*;

  [[nodiscard]] auto expandedFunctionParameterPack(
      ParameterDeclarationAST* parameter) const -> ParameterPackSymbol*;

  [[nodiscard]] auto parameterPackAt(int depth, int index, bool isPack) const
      -> ParameterPackSymbol*;

  [[nodiscard]] auto parameterPackFor(Symbol* symbol) const
      -> ParameterPackSymbol*;

  [[nodiscard]] auto declarationPackFor(Symbol* symbol) const
      -> ParameterPackSymbol*;

  [[nodiscard]] auto substitutedTemplateParameterClass(Symbol* symbol) const
      -> Symbol*;

  [[nodiscard]] auto resolvedInEnclosingClasses(
      UnqualifiedIdAST* unqualifiedId) const -> Symbol*;

  [[nodiscard]] auto needsEnclosingClassLookup(Symbol* symbol) const -> bool;

  [[nodiscard]] auto packExpansionSize(
      AST* pattern, SourceLocation expansionLoc,
      ParameterPackSymbol* additionalPack = nullptr) -> std::optional<int>;

  [[nodiscard]] auto expandedPacksOf(AST* pattern,
                                     ParameterPackSymbol* additionalPack) const
      -> std::vector<ParameterPackSymbol*>;

  [[nodiscard]] auto packElementAt(ParameterPackSymbol* pack) const -> Symbol*;

  [[nodiscard]] auto isBeingExpanded(ParameterPackSymbol* pack) const -> bool;

  [[nodiscard]] auto expandsAnActivePack(AST* pattern) const -> bool;

  template <typename Expand>
  auto forEachPackElement(AST* pattern, SourceLocation expansionLoc,
                          Expand expand,
                          ParameterPackSymbol* additionalPack = nullptr)
      -> bool {
    auto size = packExpansionSize(pattern, expansionLoc, additionalPack);
    if (!size.has_value()) return false;
    auto packs = expandedPacksOf(pattern, additionalPack);
    const int elementCount = *size;
    for (int i = 0; i < elementCount; ++i) {
      if (shouldStopSubstitution()) break;
      expandPackElement(packs, i, expand);
    }
    return true;
  }

  template <typename Expand>
  auto forEachPackElementReversed(AST* pattern, SourceLocation expansionLoc,
                                  Expand expand,
                                  ParameterPackSymbol* additionalPack = nullptr)
      -> bool {
    auto size = packExpansionSize(pattern, expansionLoc, additionalPack);
    if (!size.has_value()) return false;
    auto packs = expandedPacksOf(pattern, additionalPack);
    const int elementCount = *size;
    for (int i = elementCount - 1; i >= 0; --i) {
      if (shouldStopSubstitution()) break;
      expandPackElement(packs, i, expand);
    }
    return true;
  }

  template <typename Expand>
  void expandPackElement(const std::vector<ParameterPackSymbol*>& packs, int i,
                         Expand&& expand) {
    activeExpansions_.push_back({packs, i});
    std::optional<int> index{i};
    std::swap(elementIndex_, index);
    expand();
    std::swap(elementIndex_, index);
    activeExpansions_.pop_back();
  }

  friend struct CollectReferencedParameterPacks;
  friend struct FindUnresolvedParameterPack;

  auto emptyFoldIdentity(TokenKind op) -> ExpressionAST*;

  [[nodiscard]] auto selectPackElement(ParameterPackSymbol* pack,
                                       ExpressionAST* index,
                                       SourceLocation location)
      -> std::optional<int>;

  [[nodiscard]] auto foldStep(ExpressionAST* left, TokenKind op,
                              SourceLocation opLoc, ExpressionAST* right)
      -> ExpressionAST*;

  [[nodiscard]] auto leftFold(ExpressionAST* pattern,
                              SourceLocation ellipsisLoc, TokenKind op,
                              SourceLocation opLoc, ExpressionAST* init)
      -> ExpressionAST*;

  [[nodiscard]] auto rightFold(ExpressionAST* pattern,
                               SourceLocation ellipsisLoc, TokenKind op,
                               SourceLocation opLoc, ExpressionAST* init)
      -> ExpressionAST*;

  void addSymbolRemap(Symbol* oldSym, Symbol* newSym);

  void remapStructuredBindingSymbols(StructuredBindingDeclarationAST* from,
                                     StructuredBindingDeclarationAST* to);

  void remapScopeMembers(ScopeSymbol* oldScope, ScopeSymbol* newScope);

  void remapInstantiatedMember(Symbol* member);
  void remapInstantiationPatterns(Symbol* instance);
  static void notePendingBodyInstantiation(TranslationUnit* unit,
                                           FunctionSymbol* function);

  void remapInitCapture(LambdaCaptureAST* pattern,
                        std::span<LambdaCaptureAST* const> instances);

  void remapEnclosingClassPatterns(ScopeSymbol* scope);
  void declareVariableSpecialization(VariableSymbol* primary,
                                     VariableSymbol* instance);
  void remapEnclosingClasses(ClassSymbol* patternClass,
                             ClassSymbol* instanceClass);

  template <typename S>
  [[nodiscard]] auto remappedMemberTemplate(ClassSymbol* instanceClass,
                                            S* pattern, const Identifier* name)
      -> S*;

  struct MemberTemplateInstantiation;
  struct Instantiate;
  struct OutOfClassMemberDefinitions;
  struct PendingMemberInstantiations;

  [[nodiscard]] static auto enclosingNonClassScope(Symbol* symbol)
      -> ScopeSymbol*;

  [[nodiscard]] auto pendingInstantiationOf(AST* pattern, AST* instance,
                                            ScopeSymbol* parentScope) const
      -> std::unique_ptr<PendingInstantiation>;

  [[nodiscard]] static auto pendingBodyOf(
      FunctionDefinitionAST* definition,
      std::vector<TemplateArgument> arguments, ScopeSymbol* parentScope,
      int depth) -> std::unique_ptr<PendingInstantiation>;

  [[nodiscard]] static auto pendingBodyFromPattern(FunctionSymbol* function)
      -> std::unique_ptr<PendingInstantiation>;

  [[nodiscard]] static auto pendingMemberBody(FunctionSymbol* member)
      -> std::unique_ptr<PendingInstantiation>;

  [[nodiscard]] static auto pendingSpecializationBody(
      FunctionSymbol* specialization, FunctionSymbol* primary)
      -> std::unique_ptr<PendingInstantiation>;

  [[nodiscard]] static auto instantiationTarget(ClassSymbol* pattern,
                                                ClassSymbol* instanceClass)
      -> ClassSymbol*;

  [[nodiscard]] auto instantiatedMemberTemplateFor(
      Symbol* pattern, SimpleTemplateIdAST* templateId, CallExpressionAST* call,
      SourceLocation location) -> Symbol*;

  void checkMemInitializers(FunctionSymbol* function, FunctionBodyAST* body);

  void remapFunctionParameters(FunctionParametersSymbol* patternParameters,
                               FunctionParametersSymbol* instanceParameters);

  [[nodiscard]] auto remapSymbol(Symbol* sym) const -> Symbol*;

  void checkNestedNameSpecifierAccess(Symbol* member,
                                      ClassSymbol* designatingClass,
                                      SourceLocation loc);

  void pushLambdaCaptureFields(
      std::unordered_map<Symbol*, FieldSymbol*> fields);
  void popLambdaCaptureFields();
  [[nodiscard]] auto lambdaCaptureField(Symbol* sym) const -> FieldSymbol*;

  TranslationUnit* unit_ = nullptr;
  NonDependentExpressions nonDependentExpressions_;
  std::vector<TemplateArgument> templateArguments_;
  List<TemplateArgumentAST*>* writtenTemplateArgumentList_ = nullptr;
  std::unordered_map<int, std::vector<TemplateArgument>>
      enclosingTemplateArguments_;
  std::vector<Diagnostic> bodyErrors_;
  bool rewritingFunctionBody_ = false;
  bool rewritingForRangeDeclaration_ = false;
  bool pastingCheckedBody_ = false;

  void adoptPastedSymbol(Symbol* symbol);
  int unevaluatedOperandDepth_ = 0;
  struct MarkedOperand {
    ExpressionAST* expression = nullptr;
    ExpressionPosition position = ExpressionPosition::kOperand;
  };
  MarkedOperand markedOperand_;
  int immediateContextDepth_ = 0;
  struct ActiveExpansion {
    std::vector<ParameterPackSymbol*> packs;
    int index = 0;
  };

  std::vector<ActiveExpansion> activeExpansions_;
  std::optional<int> elementIndex_;
  Binder binder_;
  std::vector<DeferredAccessCheck>* deferredAccessChecks_ = nullptr;
  ScopeSymbol* accessCheckScope_ = nullptr;
  std::unordered_map<Symbol*, ParameterPackSymbol*> declarationPacks_;
  PointerMap<Symbol*, Symbol*> symbolRemap_;
  FunctionParametersSymbol* constraintParameters_ = nullptr;
  std::vector<std::unordered_map<Symbol*, FieldSymbol*>> lambdaCaptureFields_;
  TemplateDeclarationAST* currentTemplatePatternHead_ = nullptr;
  TemplateDeclarationAST* currentTemplateHead_ = nullptr;
  int depth_ = 0;
  ClassSymbol* classInstanceToComplete_ = nullptr;
  FunctionSymbol* functionInstanceToDefine_ = nullptr;
  bool rewritingTemplateParameterDeclaration_ = false;
  bool restrictedToDeclarations_ = false;
  bool retainsEnclosingTemplateLevels_ = false;
  bool substitutionFailed_ = false;

  bool instantiatingFunctionTemplateSpecialization_ = false;
  CallExpressionAST* rewritingCall_ = nullptr;

  int classBodyDepth_ = 0;

  struct PendingExceptionSpecifier {
    std::unique_ptr<PendingInstantiation> record;
    std::vector<std::function<void()>> typeRefreshers;
  };

  std::vector<PendingExceptionSpecifier> pendingExceptionSpecifiers_;
  std::unordered_map<FunctionSymbol*, std::size_t>
      pendingFunctionExceptionSpecifiers_;
  std::vector<ClassSymbol*> pendingExceptionSpecificationClasses_;

  struct PendingFieldInitializer {
    InitDeclaratorAST* pattern = nullptr;
    InitDeclaratorAST* instance = nullptr;
    ScopeSymbol* scope = nullptr;
  };

  std::vector<PendingFieldInitializer> pendingFieldInitializers_;

 public:
  [[nodiscard]] auto pendingFieldInitializerMark() const -> std::size_t {
    return pendingFieldInitializers_.size();
  }

  void completePendingFieldInitializers(std::size_t mark);

 private:
  std::vector<FunctionSymbol*> pendingBodyCompletions_;
  std::vector<ClassSymbol*> pendingOutOfClassMemberDefClasses_;
};
}  // namespace cxx
