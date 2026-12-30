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
#include <cxx/attributes.h>
#include <cxx/const_value.h>
#include <cxx/initialization.h>
#include <cxx/names_fwd.h>
#include <cxx/source_location.h>
#include <cxx/symbols_fwd.h>
#include <cxx/token_fwd.h>
#include <cxx/type_traits.h>
#include <cxx/types_fwd.h>
#include <cxx/util.h>

#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cxx {
class ClassLayout;
class DeclSpecs;
class Decl;
enum class FriendKind;

class TranslationUnit;

[[nodiscard]] auto areFunctionTemplateHeadsEquivalentForRedeclaration(
    TranslationUnit* unit, ClassSymbol* enclosingClass,
    TemplateDeclarationAST* existingHead, TemplateDeclarationAST* newHead)
    -> bool;

[[nodiscard]] auto areRedeclarationTypesCompatible(TranslationUnit* unit,
                                                   const Type* existingType,
                                                   const Type* incomingType)
    -> bool;

[[nodiscard]] auto areFunctionSignaturesEquivalentForRedeclaration(
    TranslationUnit* unit, const Type* lhs, const Type* rhs,
    TemplateDeclarationAST* lhsHead, TemplateDeclarationAST* rhsHead) -> bool;

[[nodiscard]] auto isExplicitSpecializationHead(
    TemplateDeclarationAST* templateHead) -> bool;

class Binder {
 public:
  [[nodiscard]] auto overloadSetFor(ScopeSymbol* scope, const Name* name,
                                    SourceLocation location)
      -> OverloadSetSymbol*;

  explicit Binder(TranslationUnit* unit);

  [[nodiscard]] auto translationUnit() const -> TranslationUnit*;
  [[nodiscard]] auto control() const -> Control*;

  [[nodiscard]] auto reportErrors() const -> bool;
  void setReportErrors(bool reportErrors);

  enum class DiscriminatorSequence {
    kClosureType,
    kUnnamedType,
    kLocalType,
    kLocalVariable,
  };

  struct DiscriminatorKey {
    Symbol* context = nullptr;
    DiscriminatorSequence sequence = DiscriminatorSequence::kClosureType;
    const Name* name = nullptr;
    std::string signature;

    [[nodiscard]] auto operator==(const DiscriminatorKey&) const
        -> bool = default;
  };

  struct DiscriminatorKeyHash {
    [[nodiscard]] auto operator()(const DiscriminatorKey& key) const
        -> std::size_t;
  };

  [[nodiscard]] auto discriminatorMark() const -> std::size_t;

  void rewindDiscriminators(std::size_t mark);

  void assignDiscriminator(Symbol* symbol);

  [[nodiscard]] static auto writtenDefaultArgumentOwner(Symbol* parameter)
      -> Symbol*;

  class InitializerGuard {
   public:
    InitializerGuard(Binder* binder, Symbol* owner);
    ~InitializerGuard();

    InitializerGuard(const InitializerGuard&) = delete;
    auto operator=(const InitializerGuard&) -> InitializerGuard& = delete;

   private:
    Binder* binder_;
    Symbol* savedOwner_;
    ScopeSymbol* savedScope_;
  };

  void error(SourceLocation loc, std::string message);
  void warning(SourceLocation loc, std::string message);
  void note(SourceLocation loc, std::string message);

  [[nodiscard]] auto scope() const -> ScopeSymbol*;
  void setScope(ScopeSymbol* scope);

  void applyEnableIfAttributes(FunctionSymbol* function,
                               List<AttributeSpecifierAST*>* attributes);

  [[nodiscard]] auto changeLinkageSpecification(
      std::optional<LanguageKind> linkage) -> std::optional<LanguageKind>;

  [[nodiscard]] auto declaredLanguageLinkage(Symbol* declared) const
      -> std::optional<LanguageKind>;

  void checkLanguageLinkageRedeclaration(
      Symbol* redeclaration, Symbol* canonical, LanguageKind entityLinkage,
      std::optional<LanguageKind> declaredLinkage);

  [[nodiscard]] auto isInstantiating() const -> bool;
  [[nodiscard]] auto instantiatingSymbol() const -> Symbol*;
  void setInstantiatingSymbol(Symbol* symbol);

  [[nodiscard]] auto instantiationLoc() const -> SourceLocation;
  void setInstantiationLoc(SourceLocation loc);

  [[nodiscard]] auto declaringScope() const -> ScopeSymbol*;

  [[nodiscard]] auto elaboratedTypeSpecifierTargetScope(
      bool isFriend, bool isDeclaration) const -> ScopeSymbol*;

  struct ClassBodyState {
    ClassSymbol* classSymbol = nullptr;
    AccessSpecifier defaultAccessSpecifier = AccessSpecifier::kPublic;
    AccessSpecifier accessSpecifier = AccessSpecifier::kPublic;
  };

  struct ClassBodyGuard {
    ClassBodyGuard(const ClassBodyGuard&) = delete;
    auto operator=(const ClassBodyGuard&) -> ClassBodyGuard& = delete;

    ClassBodyGuard(Binder* binder, ClassSymbol* classSymbol,
                   AccessSpecifier defaultAccessSpecifier)
        : binder_(binder) {
      binder_->classBodyStack_.push_back(ClassBodyState{
          .classSymbol = classSymbol,
          .defaultAccessSpecifier = defaultAccessSpecifier,
          .accessSpecifier = defaultAccessSpecifier,
      });
    }

    ~ClassBodyGuard() { binder_->classBodyStack_.pop_back(); }

   private:
    Binder* binder_;
  };

  [[nodiscard]] auto classBeingDefined() const -> ClassSymbol*;
  [[nodiscard]] auto currentAccessSpecifier() const -> AccessSpecifier;
  [[nodiscard]] auto defaultAccessSpecifier() const -> AccessSpecifier;
  void setCurrentAccessSpecifier(AccessSpecifier accessSpecifier);

  void applyAccessSpecifier(Symbol* symbol) const;

  void recordStandardLibraryType(Symbol* symbol);

  [[nodiscard]] auto currentTemplateParameters() const
      -> TemplateParametersSymbol*;

  [[nodiscard]] auto inTemplate() const -> bool;

  void enterExplicitTemplateHead();
  void leaveExplicitTemplateHead();

  void enterExplicitInstantiation(bool isDefinition);
  void leaveExplicitInstantiation();

  [[nodiscard]] auto inExplicitInstantiation() const -> bool;
  [[nodiscard]] auto inExplicitInstantiationDefinition() const -> bool;

  void setRetainsEnclosingTemplateLevels(bool value);

  void finishAutoReturnType(FunctionSymbol* functionSymbol,
                            FunctionBodyAST* functionBody);

  [[nodiscard]] auto enterBlock(SourceLocation loc) -> BlockSymbol*;

  [[nodiscard]] static auto functionOfBody(ScopeSymbol* scope)
      -> FunctionSymbol*;

  [[nodiscard]] auto functionLocalPredefinedVariable(ScopeSymbol* scope,
                                                     const Name* name)
      -> VariableSymbol*;

  void addTypeAliasToScope(TypeAliasSymbol* symbol);

  void giveTypedefNameForLinkage(TypeAliasSymbol* alias,
                                 SpecifierAST* specifier);

  [[nodiscard]] auto aliasedType(SourceLocation identifierLoc,
                                 TypeIdAST* typeId,
                                 List<AttributeSpecifierAST*>* attributeList,
                                 List<AttributeSpecifierAST*>* gnuAttributeList)
      -> const Type*;

  [[nodiscard]] auto declareTypeAlias(
      SourceLocation identifierLoc, const Identifier* identifier,
      TypeIdAST* typeId, List<AttributeSpecifierAST*>* attributeList,
      List<AttributeSpecifierAST*>* gnuAttributeList,
      bool addSymbolToParentScope = true,
      TemplateDeclarationAST* templateHead = nullptr) -> TypeAliasSymbol*;

  void checkDeclarationSpecifiers(const DeclSpecs& specs,
                                  SourceLocation location);

  [[nodiscard]] auto declareTypedef(DeclaratorAST* declarator, const Decl& decl)
      -> TypeAliasSymbol*;

  [[nodiscard]] auto declareFunction(DeclaratorAST* declarator,
                                     const Decl& decl,
                                     bool addSymbolToParentScope = true)
      -> FunctionSymbol*;

  void checkRedeclaredAlignment(ClassSymbol* classSymbol, int requested,
                                SourceLocation loc);

  [[nodiscard]] auto hasDependentAlignment(
      List<AttributeSpecifierAST*>* attributeList) const -> bool;

  [[nodiscard]] auto explicitAlignment(
      List<AttributeSpecifierAST*>* attributeList, SourceLocation loc)
      -> std::optional<int>;

  [[nodiscard]] auto checkExplicitAlignment(int requested, const Type* type,
                                            SourceLocation loc) -> bool;

  [[nodiscard]] auto validatedAlignment(std::optional<std::intmax_t> value,
                                        SourceLocation loc)
      -> std::optional<int>;

  [[nodiscard]] auto alignedAttribute(std::span<const AttributeRef> attributes)
      -> std::optional<int>;

  void applyAlignedAttribute(Symbol* symbol,
                             std::span<const AttributeRef> attributes);

  void applyExplicitAlignment(FieldSymbol* field, const Decl& decl);
  void applyExplicitAlignment(VariableSymbol* variable, const Decl& decl);

  [[nodiscard]] auto declareField(DeclaratorAST* declarator, const Decl& decl)
      -> FieldSymbol*;

  void declareAnonymousObject(ClassSpecifierAST* classSpecifier,
                              const DeclSpecs& specs);

  [[nodiscard]] static auto declaresDefaultTemplateArgument(Symbol* parameter)
      -> bool;

  [[nodiscard]] static auto declaresVariableDefinition(VariableSymbol* variable)
      -> bool;

  [[nodiscard]] static auto declaresVariableDefinition(FieldSymbol* field)
      -> bool;

  [[nodiscard]] static auto definedStaticDataMember(VariableSymbol* variable)
      -> FieldSymbol*;

  [[nodiscard]] static auto isInitializedInClass(VariableSymbol* variable)
      -> bool;

  void recordVariableDefinition(VariableSymbol* variable);
  void checkOutOfClassMemberRedeclaration(VariableSymbol* variable,
                                          const Decl& decl);

  void recordStaticDataMemberDefinition(FieldSymbol* field,
                                        VariableSymbol* definition);

  void recordFunctionDefinition(FunctionSymbol* function);

  [[nodiscard]] static auto redeclaresOnlyMembersOf(
      UsingDeclarationSymbol* usingDeclaration, ScopeSymbol* scope) -> bool;

  [[nodiscard]] auto variableMemberOf(ClassSymbol* classSymbol,
                                      const Name* name) -> VariableSymbol*;

  void checkLocalVariableDeclaration(const Decl& decl);
  void checkPlaceholderInitDeclaratorList(
      const DeclSpecs& specs, List<InitDeclaratorAST*>* initDeclaratorList);

  [[nodiscard]] auto mergeVariableRedeclaration(VariableSymbol* existing,
                                                VariableSymbol* symbol) -> bool;

  void applyLanguageLinkage(VariableSymbol* symbol);

  void mergeWithLanguageLinkageEntity(VariableSymbol* symbol);

  [[nodiscard]] auto sameKindLanguageLinkageEntity(Symbol* declared) -> Symbol*;

  [[nodiscard]] auto languageLinkageEntityOf(Symbol* declared) -> Symbol*;

  void recordCLanguageLinkageEntity(Symbol* entity);

  [[nodiscard]] auto declareVariable(DeclaratorAST* declarator,
                                     const Decl& decl,
                                     bool addSymbolToParentScope,
                                     const Type* declaratorType = nullptr)
      -> VariableSymbol*;

  [[nodiscard]] auto declareMemberSymbol(DeclaratorAST* declarator,
                                         const Decl& decl,
                                         bool addSymbolToParentScope = true)
      -> Symbol*;

  void declareVariableTemplate(VariableSymbol* symbol,
                               IdDeclaratorAST* declaratorId,
                               TemplateDeclarationAST* templateHead);

  void instantiateVariableExplicitly(VariableSymbol* declared, const Decl& decl,
                                     FieldSymbol* member);

  void instantiateStaticDataMemberExplicitly(VariableSymbol* declared,
                                             FieldSymbol* member,
                                             SourceLocation location);

  [[nodiscard]] auto checkExplicitInstantiationType(
      VariableSymbol* declared, Symbol* entity, const Type* instantiatedType,
      SourceLocation location) -> bool;

  [[nodiscard]] auto checkExplicitInstantiationOrder(Symbol* subject,
                                                     bool isDefinition,
                                                     SourceLocation location)
      -> bool;

  void bindStructuredBindings(StructuredBindingDeclarationAST* ast,
                              const DeclSpecs& specs);

  void decomposeStructuredBinding(StructuredBindingDeclarationAST* ast,
                                  VariableSymbol* entity);

  [[nodiscard]] auto declareStructuredBindingEntity(
      SourceLocation loc, const Identifier* name, const DeclSpecs& specs,
      TokenKind refOp, ExpressionAST* initializer, bool addSymbolToParentScope,
      const Type* declaredType = nullptr) -> InitDeclaratorAST*;

  [[nodiscard]] auto structuredBindingArrayCopyType(
      StructuredBindingDeclarationAST* ast, const Type* declaredType,
      const Type* initializerType) const -> const Type*;

  [[nodiscard]] auto structuredBindingEntityName() -> const Identifier*;

  [[nodiscard]] auto declareRangeStructuredBindingEntity(
      StructuredBindingDeclarationAST* ast, const DeclSpecs& specs)
      -> VariableSymbol*;

  void finishForRangeDeclaration(ForRangeStatementAST* ast,
                                 const DeclSpecs& specs);

  void finishForRangeStatement(ForRangeStatementAST* ast);

  void checkNonStaticDataMemberType(const Type* type, SourceLocation location);

  void checkNonFunctionSpecifiers(const DeclSpecs& specs,
                                  SourceLocation location);
  [[nodiscard]] auto admitsDeclarationKeyword(ScopeSymbol* scope,
                                              bool parameterDeclaration,
                                              TokenKind keyword) const -> bool;
  void checkSpecifierPlacement(const DeclSpecs& specs, Symbol* declared,
                               bool parameterDeclaration,
                               SourceLocation location);
  void reportFunctionSpecifierOutsideFunctionDeclaration(
      SourceLocation location, std::string_view specifier);
  void checkConstinitStorage(const DeclSpecs& specs, Symbol* symbol,
                             SourceLocation location);
  void applySpecifiers(FunctionSymbol* symbol, const DeclSpecs& specs);
  void applySpecifiers(VariableSymbol* symbol, const DeclSpecs& specs);
  void applySpecifiers(FieldSymbol* symbol, const DeclSpecs& specs);

  void bind(EnumSpecifierAST* ast, const DeclSpecs& underlyingTypeSpec);
  void complete(EnumSpecifierAST* ast);

  void bind(OpaqueEnumDeclarationAST* ast, const DeclSpecs& underlyingTypeSpec);

  void bind(ElaboratedTypeSpecifierAST* ast, DeclSpecs& declSpecs,
            bool isDeclaration, Symbol* unqualifiedCandidate = nullptr);

  void bindDeferredElaboratedType(ElaboratedTypeSpecifierAST* ast);

  void bind(ClassSpecifierAST* ast, DeclSpecs& declSpecs);

  struct DeferredMemberContexts {
    bool exceptionSpecifications;
    bool fieldInitializers;
    bool completedForMemberContexts;
  };

  void complete(ClassSpecifierAST* ast, DeferredMemberContexts deferred = {});

  [[nodiscard]] auto defineAggregate(
      ClassSymbol* classSymbol,
      std::span<const std::shared_ptr<DataMemberDescription>> members,
      SourceLocation location) -> std::expected<bool, std::string>;
  void completeFieldInitializers(ClassSymbol* classSymbol);
  void refreshImplicitExceptionSpecifications(ClassSymbol* classSymbol);
  void completeDeferredImplicitExceptionSpecification(FunctionSymbol* fn);
  void completeDeferredDeletion(FunctionSymbol* fn);
  void completePendingDefaultedComparison(FunctionSymbol* fn);
  [[nodiscard]] auto hasTypeOfImplicitDeclaration(FunctionSymbol* fn) const
      -> bool;
  void checkDefaultedFunction(FunctionSymbol* fn);
  void determineImplicitExceptionSpecification(FunctionSymbol* fn);
  using UndecidedProperty = bool (FunctionSymbol::*)() const;
  [[nodiscard]] auto subobjectMembersFirst(FunctionSymbol* fn,
                                           UndecidedProperty isUndecided)
      -> std::vector<FunctionSymbol*>;

  void finalizeExceptionSpecifications(ClassSymbol* classSymbol);

  void synthesizeCompleteObjectCtor(FunctionSymbol* ctor);

  [[nodiscard]] auto inheritedConstructorFor(ClassSymbol* classSymbol,
                                             FunctionSymbol* baseConstructor)
      -> FunctionSymbol*;

  void synthesizeDefaultedMemberBody(FunctionSymbol* fn);

  void bind(DecltypeSpecifierAST* ast);

  void bind(TypenameSpecifierAST* ast);

  // Binds the provisional type and value visible inside an enum definition.
  // A null previous symbol denotes the first enumerator.
  void bind(EnumeratorAST* ast, EnumeratorSymbol* previous);

  void bind(TypeExceptionDeclarationAST* ast, const Decl& decl);

  void checkExceptionDeclarationType(TypeExceptionDeclarationAST* ast,
                                     const Type* type);

  void checkVirtualFunctionRequiresClause(FunctionSymbol* functionSymbol);

  void checkTrailingRequiresClauseIsTemplated(
      FunctionSymbol* functionSymbol, TemplateDeclarationAST* templateHead);

  [[nodiscard]] auto parameterObjectType(ParameterDeclarationAST* ast,
                                         const Type* specifiersType)
      -> const Type*;

  void rebindParameterType(ParameterDeclarationAST* ast,
                           ParameterSymbol* symbol);

  void bind(ParameterDeclarationAST* ast, const Decl& decl,
            bool inTemplateParameters);

  void bind(UsingDeclaratorAST* ast, Symbol* target,
            bool usingIfExists = false);
  void checkUsingDeclaratorAccess(UsingDeclaratorAST* ast,
                                  UsingDeclarationSymbol* symbol);

  [[nodiscard]] static auto usingDeclaratorNamesConstructor(
      UsingDeclaratorAST* ast) -> bool;

  [[nodiscard]] auto bindInheritedConstructors(UsingDeclaratorAST* ast) -> bool;

  auto bind(BaseSpecifierAST* ast, Symbol* resolvedType = nullptr) -> Symbol*;

  void checkBaseClass(BaseSpecifierAST* ast, ClassSymbol* baseClass);
  void checkConstantTemplateParameterType(NonTypeTemplateParameterAST* ast);

  void declareBaseClass(BaseSpecifierAST* ast, Symbol* symbol);

  void bind(NonTypeTemplateParameterAST* ast, int index, int depth);

  void bind(TypenameTypeParameterAST* ast, int index, int depth);

  void bind(ConstraintTypeParameterAST* ast, int index, int depth);

  void bind(TemplateTypeParameterAST* ast, int index, int depth);

  void bind(ConceptDefinitionAST* ast);

  void bind(DeductionGuideAST* ast, TemplateDeclarationAST* templateHead);

  void bind(LambdaExpressionAST* ast);
  void bind(BlockLiteralExpressionAST* ast);

  void checkLambdaSpecifiers(LambdaExpressionAST* ast);
  void bindLambdaSpecifiers(LambdaExpressionAST* ast);

  [[nodiscard]] auto copyCaptureAccessType(Symbol* symbol, ScopeSymbol* scope,
                                           SourceLocation point) -> const Type*;

  [[nodiscard]] auto constantCaptureSource(FieldSymbol* field) const -> Symbol*;

  void complete(LambdaExpressionAST* ast);
  void complete(BlockLiteralExpressionAST* ast, const DeclSpecs& specs);
  [[nodiscard]] auto blockLiteralType(BlockLiteralExpressionAST* ast,
                                      const DeclSpecs& specs)
      -> const FunctionType*;

  [[nodiscard]] static auto lambdaTemplateParameters(LambdaExpressionAST* ast)
      -> TemplateParametersSymbol*;

  struct InitCapture {
    const Identifier* name = nullptr;
    const Type* declaredType = nullptr;
    ExpressionAST* initializer = nullptr;
    SourceLocation location;
    bool isPack = false;
  };

  void initializeCapturedField(FieldSymbol* field, ScopeSymbol* scope,
                               ExpressionAST*& initializer,
                               InitializationKind kind);

  [[nodiscard]] auto initCapture(LambdaCaptureAST* captureNode)
      -> std::optional<InitCapture>;

  [[nodiscard]] auto deducedInitCaptureType(const InitCapture& capture)
      -> const Type*;

  void bindLambdaIntroducer(LambdaExpressionAST* ast);

  [[nodiscard]] static auto explicitlyCapturedEntity(
      LambdaCaptureAST* captureNode) -> Symbol*;

  [[nodiscard]] auto closureCallOperatorDefinition(LambdaExpressionAST* ast,
                                                   FunctionSymbol* operatorFunc,
                                                   CompoundStatementAST* body)
      -> FunctionDefinitionAST*;
  void recordMemberEnumerationDefinition(EnumSpecifierAST* ast,
                                         TemplateDeclarationAST* templateHead);
  void completeLambdaBody(LambdaExpressionAST* ast);
  void completeBlockLiteralBody(BlockLiteralExpressionAST* ast);
  void captureBlockLiteralEntities(BlockLiteralExpressionAST* ast);
  [[nodiscard]] auto checkBlockCapture(BlockLiteralSymbol* block,
                                       Symbol* entity, SourceLocation location)
      -> bool;
  [[nodiscard]] auto blockCapturesByReference(BlockLiteralSymbol* block,
                                              Symbol* entity) -> bool;

  [[nodiscard]] auto bind(ConstevalBlockDeclarationAST* ast)
      -> LambdaExpressionAST*;

  void complete(ConstevalBlockDeclarationAST* ast,
                LambdaExpressionAST* expression);
  void checkDefaultArgument(ParameterSymbol* parameter);
  void checkLocalClassMember(Symbol* member, AST* region);
  void resolveDeferredCaptures(FunctionSymbol* callOperator,
                               CompoundStatementAST* body);
  [[nodiscard]] auto declareClosureMemberFunction(ClassSymbol* classSymbol,
                                                  const Name* name,
                                                  const Type* type,
                                                  SourceLocation loc)
      -> FunctionSymbol*;
  void declareSynthesizedParameters(FunctionSymbol* function,
                                    const FunctionType* functionType,
                                    SourceLocation loc);
  [[nodiscard]] auto declareClosureInvoker(ClassSymbol* classSymbol,
                                           FunctionSymbol* operatorFunc,
                                           const FunctionType* operatorType,
                                           SourceLocation loc)
      -> FunctionSymbol*;
  [[nodiscard]] auto materializeClosureFunctionPointerConversion(
      ClassSymbol* closureClass, const FunctionType* targetFunctionType)
      -> FunctionSymbol*;

  void declareClosureFunctionPointerConversion(ClassSymbol* classSymbol,
                                               FunctionSymbol* invoker,
                                               const FunctionType* operatorType,
                                               SourceLocation loc);
  void attachSynthesizedBody(FunctionSymbol* function, UnqualifiedIdAST* id,
                             FunctionBodyAST* body);
  void complete(ClassSymbol* classSymbol);

  void bind(ParameterDeclarationClauseAST* ast);

  void bind(UsingDirectiveAST* ast,
            NamespaceSymbol* resolvedNamespace = nullptr);

  void bind(NamespaceAliasDefinitionAST* ast,
            NamespaceSymbol* resolvedNamespace = nullptr);

  void bind(UsingEnumDeclarationAST* ast);

  void bind(TypeIdAST* ast, const Decl& decl);

  void bind(IdExpressionAST* ast, bool mayUseArgumentDependentLookup,
            bool isCallee);

  void bind(OperatorFunctionIdAST* ast);

  void resolveIdExpression(IdExpressionAST* ast, bool isCallee);
  [[nodiscard]] auto resolveMemberTemplateId(MemberExpressionAST* ast) -> bool;

  void qualifiedLookupIdExpression(IdExpressionAST* ast, bool isCallee = false);
  [[nodiscard]] auto lookupQualifiedIdExpression(IdExpressionAST* ast) -> bool;

  [[nodiscard]] auto resolve(NestedNameSpecifierAST* nestedNameSpecifier,
                             UnqualifiedIdAST* unqualifiedId,
                             bool checkTemplates,
                             Symbol* resolvedType = nullptr) -> Symbol*;

  [[nodiscard]] auto resolveNestedNameSpecifier(Symbol* symbol) -> Symbol*;

  [[nodiscard]] static auto enclosingNestedNameSpecifier(
      NestedNameSpecifierAST* ast) -> NestedNameSpecifierAST*;

  [[nodiscard]] auto nestedNameSpecifierComponentError(
      NestedNameSpecifierAST* prefix, Symbol* found,
      const Identifier* identifier, bool ambiguous) const
      -> std::optional<std::string>;

  [[nodiscard]] static auto nonScopeQualifierMessage(const Type* type)
      -> std::string;

  [[nodiscard]] static auto findsNoDeclarationMessage(std::string_view name)
      -> std::string;

  [[nodiscard]] auto scopeOfType(const Type* type) -> ScopeSymbol*;

  [[nodiscard]] auto rejectsUnresolvedNestedNameSpecifier(
      NestedNameSpecifierAST* ast) -> bool;

  [[nodiscard]] auto referencedElaboratedType(
      ElaboratedTypeSpecifierAST* ast, const DeclSpecs& declSpecs,
      bool isDeclaration, Symbol* candidate, Symbol* unqualifiedCandidate) const
      -> Symbol*;
  [[nodiscard]] auto rejectsElaboratedTypeReference(
      ElaboratedTypeSpecifierAST* ast, Symbol* referenced) -> bool;
  [[nodiscard]] auto reportsElaboratedTypeKindMismatch(
      ElaboratedTypeSpecifierAST* ast, Symbol* referenced) -> bool;
  void reportUndeclaredElaboratedType(ElaboratedTypeSpecifierAST* ast,
                                      const Identifier* name);
  [[nodiscard]] auto elaboratedClassCandidate(ElaboratedTypeSpecifierAST* ast,
                                              const DeclSpecs& declSpecs,
                                              const Identifier* name,
                                              Symbol* unqualifiedCandidate)
      -> Symbol*;
  [[nodiscard]] auto findsNoQualifiedType(ElaboratedTypeSpecifierAST* ast) const
      -> bool;
  [[nodiscard]] auto defersElaboratedType(ElaboratedTypeSpecifierAST* ast,
                                          const DeclSpecs& declSpecs,
                                          bool isDeclaration) const -> bool;
  [[nodiscard]] auto declaresQualifiedElaboratedType(
      ElaboratedTypeSpecifierAST* ast, const DeclSpecs& declSpecs,
      bool isDeclaration) const -> bool;
  void bindElaboratedEnum(ElaboratedTypeSpecifierAST* ast,
                          const Identifier* name, Symbol* unqualifiedCandidate);

  [[nodiscard]] auto lookupFriendClass(const Identifier* name,
                                       bool namesTemplate) -> Symbol*;

  [[nodiscard]] auto adoptFriendDeclaredClass(
      ScopeSymbol* targetScope, const Identifier* name,
      TemplateDeclarationAST* templateHead, SourceLocation location)
      -> ClassSymbol*;

  void recordFriendType(List<SpecifierAST*>* specifierList,
                        const DeclSpecs& specs);

  void recordDependentMemberFriend(ClassSymbol* befriendingClass,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   const Name* memberName, FriendKind kind);

  [[nodiscard]] auto getFunction(
      ScopeSymbol* scope, const Name* name, const Type* type,
      TemplateDeclarationAST* templateHead = nullptr,
      RequiresClauseAST* trailingRequiresClause = nullptr) -> FunctionSymbol*;

  class ScopeGuard {
   public:
    Binder* p = nullptr;
    ScopeSymbol* savedScope = nullptr;

    ScopeGuard(const ScopeGuard&) = delete;
    auto operator=(const ScopeGuard&) -> ScopeGuard& = delete;

    ScopeGuard() = default;

    explicit ScopeGuard(Binder* p, ScopeSymbol* scope = nullptr)
        : p(p), savedScope(p->scope_) {
      if (scope) p->setScope(scope);
    }

    ~ScopeGuard() { p->setScope(savedScope); }
  };

  class FunctionBodyGuard {
   public:
    Binder* p = nullptr;
    ScopeSymbol* savedScope = nullptr;

    FunctionBodyGuard(const FunctionBodyGuard&) = delete;
    auto operator=(const FunctionBodyGuard&) -> FunctionBodyGuard& = delete;

    FunctionBodyGuard(Binder* p, ScopeSymbol* parameterScope)
        : p(p), savedScope(p->functionBodyScope_) {
      p->functionBodyScope_ = parameterScope;
    }

    ~FunctionBodyGuard() { p->functionBodyScope_ = savedScope; }
  };

  [[nodiscard]] auto isC() const -> bool;
  [[nodiscard]] auto declaresVariableLengthArray(DeclaratorAST* declarator,
                                                 const Type* type) const
      -> bool;
  [[nodiscard]] auto isCxx() const -> bool;

  void computeClassFlags(ClassSymbol* classSymbol);

  void completeForMemberContexts(ClassSpecifierAST* ast);

  void buildVTableLayout(ClassSymbol* classSymbol);

  [[nodiscard]] auto buildRecordLayout(ClassSymbol* classSymbol)
      -> std::expected<bool, std::string>;

  void mergeTemplateParameterDefaults(TemplateParametersSymbol* accumulated,
                                      TemplateParametersSymbol* incoming);

  void copyDefaultArguments(FunctionParametersSymbol* from,
                            FunctionParametersSymbol* to);

  void checkTemplateParameterDefaultOrder(TemplateParametersSymbol* parameters);

  void checkDefaultTemplateArgumentOnPack(TemplateParametersSymbol* parameters);

  void rejectDefaultTemplateArguments(TemplateDeclarationAST* templateHead,
                                      std::string message);

  void setTemplateHead(FunctionSymbol* symbol,
                       TemplateDeclarationAST* templateHead);

  void setTemplateHead(VariableSymbol* symbol,
                       TemplateDeclarationAST* templateHead);

  void setTemplateHead(TypeAliasSymbol* symbol,
                       TemplateDeclarationAST* templateHead);

  void setTemplateHead(ClassSymbol* symbol,
                       TemplateDeclarationAST* templateHead);

  [[nodiscard]] static auto declaresClassTemplate(
      TemplateDeclarationAST* templateHead,
      ClassSymbol* enclosingClass = nullptr) -> bool;
  enum class ClassRedeclaration { kSameEntity, kDistinctEntity, kIllFormed };

  [[nodiscard]] auto checkClassRedeclaration(ClassSymbol* found,
                                             bool redeclaresClassTemplate,
                                             SourceLocation location)
      -> ClassRedeclaration;
  [[nodiscard]] auto isDeclaredOnlyByDependentFriends(
      ClassSymbol* classSymbol) const -> bool;
  void mergeClassTemplateHead(ClassSymbol* symbol,
                              TemplateDeclarationAST* templateHead);

  [[nodiscard]] auto scopeForBlockDecl(ScopeSymbol* scope) const
      -> ScopeSymbol*;

  void nameDeclarations(UsingDeclarationSymbol* usingDeclaration,
                        Symbol* target);

  void injectUsing(ScopeSymbol* scope, const Name* name, Symbol* target,
                   SourceLocation loc);

  [[nodiscard]] static auto delimitsFunctionScope(ScopeSymbol* scope) -> bool;

  [[nodiscard]] static auto enclosingFunctionScope(ScopeSymbol* scope)
      -> ScopeSymbol*;

  [[nodiscard]] static auto enclosingLambda(ScopeSymbol* scope)
      -> LambdaSymbol*;

  void recordLambdaContext(LambdaSymbol* lambda);

  [[nodiscard]] auto lambdaThisType(LambdaSymbol* lambda) -> const Type*;

  [[nodiscard]] auto memberFunctionThisType(FunctionSymbol* function)
      -> const Type*;

  [[nodiscard]] auto isThisOdrUsable(ScopeSymbol* scope) -> bool;

  [[nodiscard]] auto thisCaptureType(LambdaSymbol* lambda, SourceLocation loc)
      -> const Type*;

  [[nodiscard]] auto lookupCaptureName(ScopeSymbol* scope, const Name* name)
      -> Symbol*;

  [[nodiscard]] auto isCapturableLocalEntity(Symbol* symbol) -> bool;

  [[nodiscard]] auto checkCapturedEntity(Symbol* symbol,
                                         const Identifier* identifier,
                                         SourceLocation loc) -> bool;

  [[nodiscard]] auto enclosingThisType(ScopeSymbol* scope) -> const Type*;

  void applyFunctionDefinitionKind(FunctionSymbol* functionSymbol,
                                   FunctionBodyAST* functionBody);

  void applyDeclarationAttributes(
      Symbol* symbol, List<AttributeSpecifierAST*>* attributes,
      DeclaratorAST* declarator = nullptr,
      List<AttributeSpecifierAST*>* typeAttributes = nullptr);

  void applyDeclarationAttributes(
      SimpleDeclarationAST* ast,
      List<AttributeSpecifierAST*>* typeAttributes = nullptr);

  void rejectDisallowedAlignment(Symbol* symbol,
                                 List<AttributeSpecifierAST*>* attributes,
                                 List<AttributeSpecifierAST*>* typeAttributes);

  void inheritDeclarationAttributes(Symbol* symbol, Symbol* pattern);

  void applyAttributeMap(Symbol* symbol, AttributeMap collected);
  void applyAttributes(Symbol* symbol, const AttributeMap* merged);

  void rejectKernelTemplate(FunctionSymbol* function);

  void applyDeviceAttributes(Symbol* symbol,
                             std::span<const AttributeRef> attributes);

  [[nodiscard]] auto requestedPriority(std::span<const AttributeRef> attributes,
                                       AttributeKind kind)
      -> std::optional<std::uint32_t>;
  void applyConstructorAttribute(FunctionSymbol* function,
                                 std::span<const AttributeRef> attributes);
  void applyDestructorAttribute(FunctionSymbol* function,
                                std::span<const AttributeRef> attributes);

  void applyWasmFunctionAttributes(FunctionSymbol* function,
                                   const AttributeMap* attributes);

  [[nodiscard]] auto usesImplicitThis(StatementAST* stmt) -> bool;

  struct EntityCapture {
    FieldSymbol* field = nullptr;
    ExpressionAST* initializer = nullptr;
  };

  [[nodiscard]] auto declareCaptureField(ClassSymbol* closure,
                                         const Identifier* name,
                                         const Type* type, SourceLocation loc)
      -> FieldSymbol*;

  [[nodiscard]] auto lookupCapturedEntity(ScopeSymbol* scope,
                                          const Identifier* identifier,
                                          SourceLocation loc) -> Symbol*;

  [[nodiscard]] auto captureEntity(ClassSymbol* closure, Symbol* entity,
                                   const Identifier* name, bool byReference,
                                   ScopeSymbol* scope, SourceLocation loc)
      -> EntityCapture;

  [[nodiscard]] auto captureThis(ClassSymbol* closure, const Type* thisType,
                                 ScopeSymbol* scope, SourceLocation loc,
                                 SourceLocation starLoc = {}) -> EntityCapture;

  [[nodiscard]] auto implicitEntityCapture(const Identifier* identifier,
                                           const EntityCapture& capture,
                                           bool byReference, SourceLocation loc)
      -> LambdaCaptureAST*;

  [[nodiscard]] auto addImplicitThisCapture(ClassSymbol* classSymbol,
                                            const Type* thisType,
                                            SourceLocation loc)
      -> ThisLambdaCaptureAST*;

  [[nodiscard]] auto implicitCaptureIdentifier(
      IdExpressionAST* use, ClassSymbol* classSymbol, LambdaSymbol* lambda,
      const std::vector<const Identifier*>& explicitlyCaptured)
      -> const Identifier*;

  [[nodiscard]] auto capturedFieldNamed(ClassSymbol* closure,
                                        const Identifier* name) -> FieldSymbol*;

  [[nodiscard]] auto appendImplicitCapture(
      LambdaExpressionAST* ast, ClassSymbol* classSymbol, Symbol* outerSymbol,
      const Identifier* identifier,
      std::vector<std::pair<Symbol*, FieldSymbol*>>& captured) -> FieldSymbol*;

  void addImplicitCaptures(LambdaExpressionAST* ast, ClassSymbol* classSymbol);

  [[nodiscard]] auto currentInstantiationOf(
      NestedNameSpecifierAST* nestedNameSpecifier,
      ClassSymbol* currentInstantiation) -> ClassSymbol*;

  [[nodiscard]] auto currentInstantiationOf(ScopeSymbol* scope) -> ClassSymbol*;

  [[nodiscard]] auto resolveMemberOfCurrentInstantiation(
      const Type* type, ClassSymbol* currentInstantiation) -> const Type*;

  void resolveTemplateParameterTypes(TemplateDeclarationAST* head,
                                     ClassSymbol* currentInstantiation);

  [[nodiscard]] auto resolveMemberOfCurrentInstantiation(
      NestedNameSpecifierAST* nestedNameSpecifier,
      UnqualifiedIdAST* unqualifiedId, ClassSymbol* currentInstantiation)
      -> Symbol*;

  [[nodiscard]] auto resolveMembersOfCurrentInstantiation(
      List<SpecifierAST*>* specifierList, ClassSymbol* currentInstantiation)
      -> bool;

  void enterSpeculativeDeclarations();
  void leaveSpeculativeDeclarations();

  [[nodiscard]] auto speculativeMutationCount() const -> std::size_t {
    return speculativeMutations_.size();
  }

  void undoSpeculativeMutations(std::size_t count);

  template <typename S>
  void addRedeclaration(S* canonical, S* redeclaration) {
    if (speculationDepth_) {
      const auto count = canonical->redeclarations().size();
      recordSpeculativeMutation(
          [canonical, count] { canonical->truncateRedeclarations(count); });
    }
    canonical->addRedeclaration(redeclaration);
  }

  template <typename S>
  void setDefinition(S* canonical, S* definition) {
    if (speculationDepth_) {
      auto previous = canonical->definition();
      recordSpeculativeMutation(
          [canonical, previous] { canonical->setDefinition(previous); });
    }
    canonical->setDefinition(definition);
  }

  template <typename T, typename Setter>
  void setSpeculativeValue(T previous, T value, Setter setter) {
    if (speculationDepth_) {
      recordSpeculativeMutation(
          [previous, setter]() mutable { setter(previous); });
    }
    setter(value);
  }

 private:
  [[nodiscard]] auto admitsSpecifierOn(Symbol* declared,
                                       TokenKind keyword) const -> bool;
  void reportMisplacedSpecifier(SourceLocation location, TokenKind keyword);
  [[nodiscard]] static auto isStorageClassSpecifier(TokenKind keyword) -> bool;

  void declareInitCapturesInLambdaScope(LambdaExpressionAST* ast);

  void bindSimpleCaptures(LambdaExpressionAST* ast);
  void checkCapturesOutsideBlockScope(LambdaExpressionAST* ast);
  [[nodiscard]] static auto localEntityName(Symbol* entity) -> std::string;
  [[nodiscard]] auto permitsCaptureDefault(LambdaSymbol* lambda) const -> bool;
  [[nodiscard]] static auto isLookedThroughForCaptures(ScopeSymbol* scope)
      -> bool;

  struct CopyCapture {
    LambdaExpressionAST* lambda = nullptr;
    BlockLiteralSymbol* block = nullptr;
    FunctionSymbol* callOperator = nullptr;
    bool inTemplateHead = false;

    [[nodiscard]] auto followsParameterDeclarationClause(
        SourceLocation point) const -> bool;
    [[nodiscard]] auto objectParameter() const -> ParameterSymbol*;
  };

  struct CaptureSegment {
    ScopeSymbol* functionScope = nullptr;
    BlockLiteralSymbol* blockLiteral = nullptr;
    FunctionParametersSymbol* parameters = nullptr;
    bool passedTemplateParameters = false;
    bool introducesEntity = false;
  };

  [[nodiscard]] static auto captureSegment(Symbol* entity, ScopeSymbol* scope)
      -> CaptureSegment;

  [[nodiscard]] auto innermostCopyCapture(Symbol* entity, ScopeSymbol* scope)
      -> CopyCapture;

  struct ClassSpecialization {
    ClassSymbol* symbol = nullptr;
    std::vector<TemplateArgument> arguments;
  };

  [[nodiscard]] auto resolveClassSpecialization(
      ClassSymbol* primary, SimpleTemplateIdAST* templateId,
      TemplateDeclarationAST* templateHead)
      -> std::optional<ClassSpecialization>;

  void bindClassSpecializationDeclaration(ElaboratedTypeSpecifierAST* ast,
                                          DeclSpecs& declSpecs,
                                          ClassSymbol* primary);

  [[nodiscard]] auto specializeMemberClassTemplate(
      ClassSymbol* declared, TemplateDeclarationAST* templateHead,
      SourceLocation location) -> ClassSymbol*;

  void checkMemberClassSpecialization(ClassSymbol* declared,
                                      TemplateDeclarationAST* templateHead,
                                      SourceLocation location);

  [[nodiscard]] auto completeUnderlyingType(EnumSpecifierAST* ast)
      -> const Type*;
  [[nodiscard]] auto evaluateEnumerator(EnumeratorAST* ast,
                                        const Type* fixedType)
      -> std::optional<ConstInt>;
  void inheritDefaultArgument(ParameterSymbol* target, ParameterSymbol* source);

  [[nodiscard]] static auto functionBodyBlock(ScopeSymbol* scope)
      -> BlockSymbol*;

  [[nodiscard]] auto functionParameterScope(ScopeSymbol* scope) const
      -> ScopeSymbol*;

  [[nodiscard]] auto functionWhoseBodyContains(ScopeSymbol* scope) const
      -> FunctionSymbol*;

  [[nodiscard]] auto declarePredefinedVariable(ScopeSymbol* owner,
                                               const Identifier* name,
                                               std::string_view value)
      -> VariableSymbol*;

  struct ClassSubobjectExtent {
    std::uint64_t stride = 0;
    std::uint64_t count = 1;
  };

  struct EmptySubobjects;

  struct EmptySubobjectComponent {
    ClassSymbol* symbol = nullptr;
    const EmptySubobjects* subobjects = nullptr;
    bool isCompleteObject = false;
    std::uint64_t offset = 0;
    ClassSubobjectExtent extent;
    std::uint64_t lastEmptySubobjectOffset = 0;
    std::optional<std::uint64_t> allocatedSize;
  };

  struct EmptySubobjects {
    const ClassLayout* layout = nullptr;
    bool isEmptyClass = false;
    std::uint64_t largestEmptySubobjectSize = 0;
    std::vector<EmptySubobjectComponent> components;
    std::size_t baseSubobjectComponentCount = 0;
    std::optional<std::uint64_t> lastInBaseSubobject;
    std::optional<std::uint64_t> lastInCompleteObject;

    [[nodiscard]] auto componentsOf(bool isCompleteObject) const
        -> std::span<const EmptySubobjectComponent>;

    [[nodiscard]] auto lastOffset(bool isCompleteObject) const
        -> std::optional<std::uint64_t>;
  };

  [[nodiscard]] auto emptySubobjects(ClassSymbol* classSymbol)
      -> const EmptySubobjects&;

  void forgetEmptySubobjects(ClassSymbol* classSymbol);

  [[nodiscard]] auto emptySubobjectComponent(ClassSymbol* classSymbol,
                                             bool isCompleteObject,
                                             std::uint64_t offset,
                                             ClassSubobjectExtent extent)
      -> std::optional<EmptySubobjectComponent>;

  [[nodiscard]] auto largestEmptySubobjectSize(ClassSymbol* classSymbol)
      -> std::uint64_t;

  [[nodiscard]] auto fieldElementClass(FieldSymbol* field) -> ClassSymbol*;

  [[nodiscard]] auto fieldArrayExtent(FieldSymbol* field)
      -> ClassSubobjectExtent;

  std::unordered_map<ClassSymbol*, EmptySubobjects> emptySubobjects_;

  struct BindClass;
  struct BuildRecordLayout;
  struct BuildVTableLayout;
  struct CompleteClass;
  struct DeclareFunction;
  struct ResolveUnqualifiedId;
  struct ResolveCurrentInstantiationMembers;

  [[nodiscard]] auto redefinesVariable(VariableSymbol* previous,
                                       VariableSymbol* variable) const -> bool;

  [[nodiscard]] auto declareEnum(const Name* name, SourceLocation location,
                                 const Type* underlyingType, bool scoped,
                                 bool fixedUnderlyingType, bool isDefinition,
                                 bool isValidDeclaration = true,
                                 ScopeSymbol* qualifyingScope = nullptr)
      -> ScopeSymbol*;

  [[nodiscard]] auto conflictsWithEnumerationName(Symbol* candidate,
                                                  Symbol* enumeration) const
      -> bool;

  [[nodiscard]] auto checkQualifiedEnumerationPlacement(
      ScopeSymbol* qualifyingScope, const Name* name, SourceLocation location)
      -> bool;

  [[nodiscard]] auto enumerationCandidates(ScopeSymbol* qualifyingScope,
                                           const Name* name)
      -> std::vector<Symbol*>;

  [[nodiscard]] auto declaredObjectType(const Type* type,
                                        const DeclSpecs& specs) const
      -> const Type*;

  [[nodiscard]] auto conflictsWithDeclaredType(const Type* declaredType,
                                               const Type* redeclaredType) const
      -> bool;

  [[nodiscard]] auto conflictsWithDeclaredReturnType(
      FunctionSymbol* previous, FunctionSymbol* redeclaration) const -> bool;

  [[nodiscard]] static auto nominableScopes(ScopeSymbol* scope)
      -> std::vector<ScopeSymbol*>;
  [[nodiscard]] static auto scopeDeclaringVariable(
      NamespaceSymbol* namespaceSymbol, const Name* name) -> ScopeSymbol*;
  void reportNoCorrespondingDeclaration(SourceLocation location,
                                        const Name* name, ScopeSymbol* scope);
  void reportOutOfClassMemberRedeclaration(SourceLocation location,
                                           const Name* name);

  struct EnumerationHead {
    const Type* underlyingType = nullptr;
    bool isScoped = false;
    bool hasFixedUnderlyingType = false;
    bool isDefined = false;
  };

  struct EnumerationHeadOf;
  struct RangeForRewrite;
  struct DecomposeStructuredBinding;
  struct ImplicitExceptionSpecification;
  struct NestedNameSpecifierEntity;
  struct MemberOfCurrentInstantiationType;
  struct NextDiscriminator;

  [[nodiscard]] auto nextDiscriminator(DiscriminatorKey key) -> int;

  [[nodiscard]] auto newEnumeration(const Name* name, SourceLocation location,
                                    const EnumerationHead& head,
                                    bool addToScope) -> ScopeSymbol*;

  [[nodiscard]] auto checkEnumerationRedeclaration(
      const EnumerationHead& existing, const EnumerationHead& declared,
      const Name* name, SourceLocation location) -> bool;

  void declareArgumentDependentCallee(IdExpressionAST* ast);
  void declareBuiltinFunctionCallee(IdExpressionAST* ast);

  [[nodiscard]] auto findOverriddenFunctions(ClassSymbol* cls,
                                             FunctionSymbol* fn)
      -> std::vector<FunctionSymbol*>;

  void applyImplicitExceptionSpecification(FunctionSymbol* fn);

  [[nodiscard]] auto correspondingVirtualFunctions(ClassSymbol* cls,
                                                   FunctionSymbol* fn)
      -> std::vector<FunctionSymbol*>;

 private:
  friend struct ClassBodyGuard;

  TranslationUnit* unit_ = nullptr;
  TypeTraits traits;
  ScopeSymbol* scope_ = nullptr;
  ScopeSymbol* functionBodyScope_ = nullptr;
  std::vector<ClassBodyState> classBodyStack_;
  Symbol* instantiatingSymbol_ = nullptr;
  SourceLocation instantiationLoc_{};
  std::optional<LanguageKind> linkageSpecification_;
  int explicitTemplateHeadDepth_ = 0;
  int explicitInstantiationDepth_ = 0;
  bool explicitInstantiationIsDefinition_ = false;
  bool inTemplate_ = false;
  bool retainsEnclosingTemplateLevels_ = false;
  bool reportErrors_ = true;
  Symbol* initializerOwner_ = nullptr;
  ScopeSymbol* initializerScope_ = nullptr;
  std::unordered_map<DiscriminatorKey, int, DiscriminatorKeyHash>
      discriminatorCounts_;
  std::vector<std::pair<const DiscriminatorKey, int>*> discriminatorLog_;
  std::vector<std::function<void()>> speculativeMutations_;
  int speculationDepth_ = 0;

  void recordSpeculativeMutation(std::function<void()> undo);
  void recordSpeculativeOverload(OverloadSetSymbol* overloadSet);
};
}  // namespace cxx
