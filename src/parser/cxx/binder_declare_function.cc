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
#include <cxx/ast_rewriter.h>
#include <cxx/ast_visitor.h>
#include <cxx/binder.h>
#include <cxx/control.h>
#include <cxx/decl.h>
#include <cxx/dependent_types.h>
#include <cxx/diagnostics_client.h>
#include <cxx/literals.h>
#include <cxx/name_lookup.h>
#include <cxx/names.h>
#include <cxx/overload_resolution.h>
#include <cxx/substitution.h>
#include <cxx/symbols.h>
#include <cxx/template_argument_deduction.h>
#include <cxx/template_equivalence.h>
#include <cxx/translation_unit.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/views/symbols.h>

#include <format>

namespace cxx {
namespace {
struct NamesDeducedTemplateSpecialization {
  [[nodiscard]] auto operator()(NameIdAST*) const -> bool { return true; }
  [[nodiscard]] auto operator()(OperatorFunctionIdAST*) const -> bool {
    return true;
  }
  [[nodiscard]] auto operator()(LiteralOperatorIdAST*) const -> bool {
    return true;
  }
  [[nodiscard]] auto operator()(ConversionFunctionIdAST*) const -> bool {
    return true;
  }
  [[nodiscard]] auto operator()(DestructorIdAST*) const -> bool {
    return false;
  }
  [[nodiscard]] auto operator()(DecltypeIdAST*) const -> bool { return false; }
  [[nodiscard]] auto operator()(PackIndexIdAST*) const -> bool { return false; }
  [[nodiscard]] auto operator()(SimpleTemplateIdAST*) const -> bool {
    return false;
  }
  [[nodiscard]] auto operator()(LiteralOperatorTemplateIdAST*) const -> bool {
    return false;
  }
  [[nodiscard]] auto operator()(OperatorFunctionTemplateIdAST*) const -> bool {
    return false;
  }
};

struct ThisExpressionFinder : ASTVisitor {
  std::vector<SourceLocation> locations;

  void visit(ThisExpressionAST* ast) override {
    locations.push_back(ast->thisLoc);
  }
};

[[nodiscard]] auto defaultArgumentOrigin(ParameterSymbol* parameter)
    -> ParameterSymbol* {
  while (parameter->defaultArgumentSource())
    parameter = parameter->defaultArgumentSource();
  return parameter;
}

}  // namespace

struct [[nodiscard]] Binder::DeclareFunction {
  Binder& binder;
  DeclaratorAST* declarator = nullptr;
  const Decl& decl;
  FunctionDeclaratorChunkAST* functionDeclarator = nullptr;
  FunctionSymbol* functionSymbol = nullptr;
  FunctionSymbol* shadowedFunction = nullptr;
  bool addSymbolToParentScope = true;

  DeclareFunction(Binder& binder, DeclaratorAST* declarator, const Decl& decl,
                  bool addSymbolToParentScope)
      : binder(binder),
        declarator(declarator),
        decl(decl),
        addSymbolToParentScope(addSymbolToParentScope) {}

  struct NamedTemplateSpecialization {
    FunctionSymbol* primary = nullptr;
    std::vector<TemplateArgument> arguments;
    List<TemplateArgumentAST*>* deducedArguments = nullptr;
  };

  auto control() const -> Control* { return binder.control(); }
  auto scope() const -> ScopeSymbol* { return binder.scope(); }

  auto isTemplateFunction() const -> bool {
    return scope()->isTemplateParameters();
  }

  auto isDestructor() const -> bool {
    return name_cast<DestructorId>(decl.getName()) != nullptr;
  }

  auto declaringScopeForFunction() const -> ScopeSymbol*;
  [[nodiscard]] auto templateName() const -> const Name*;
  [[nodiscard]] auto withPrimaryExceptionSpecification(
      FunctionSymbol* primary, const FunctionType* functionType) const
      -> const FunctionType*;
  [[nodiscard]] auto findSpecialization(
      const FunctionType* functionType,
      List<TemplateArgumentAST*>* templateArgumentList) const
      -> std::optional<NamedTemplateSpecialization>;
  auto namedTemplateSpecialization() const
      -> std::optional<NamedTemplateSpecialization>;
  [[nodiscard]] auto deducedSpecializationOf(
      FunctionSymbol* primary, const FunctionType* functionType,
      List<TemplateArgumentAST*>* templateArgumentList) const
      -> std::optional<NamedTemplateSpecialization>;
  [[nodiscard]] auto mostSpecializedMatch(
      std::vector<NamedTemplateSpecialization> matches) const
      -> std::optional<NamedTemplateSpecialization>;
  void instantiateExplicitly(const NamedTemplateSpecialization& specialization);
  [[nodiscard]] auto instantiateMemberExplicitly() -> bool;
  void registerExplicitSpecialization(
      const NamedTemplateSpecialization& specialization);

  [[nodiscard]] auto isExplicitSpecializationHead() const -> bool;
  [[nodiscard]] auto specializedPrimaryTemplates() const
      -> std::vector<FunctionSymbol*>;
  [[nodiscard]] auto declaratorName() const -> UnqualifiedIdAST*;
  [[nodiscard]] auto namesConversionFunction() const -> bool;
  void mergeAsCRedeclaration(FunctionSymbol* otherFunction);
  auto mergeWithMatchingOverload(OverloadSetSymbol* overloadSet) -> bool;
  [[nodiscard]] auto mergeWithMatchingDeclaration(
      FunctionSymbol* existingFunction) -> bool;
  [[nodiscard]] auto mergeWithConversionFunction(ScopeSymbol* scope) -> bool;
  [[nodiscard]] auto declaresSameName(FunctionSymbol* existingFunction) const
      -> bool;
  [[nodiscard]] auto mergeWithDeclarationIn(ScopeSymbol* scope) -> bool;
  [[nodiscard]] auto declaresQualifiedName() const -> bool;
  [[nodiscard]] auto bindsNameInTargetScope() const -> bool;
  [[nodiscard]] auto mergeWithNominableDeclaration() -> bool;
  void reportConflictingDeclaration(FunctionSymbol* previous);
  void checkOutOfClassMemberRedeclaration();
  [[nodiscard]] auto hasDistinctDependentFriendContext(
      FunctionSymbol* existingFunction) const -> bool;
  void checkCRedeclaration(ScopeSymbol* declaringScope);
  void mergeWithLanguageLinkageEntity();
  [[nodiscard]] auto isLexicallyInsideClass() const -> bool;
  [[nodiscard]] auto isDefinedInClassDefinition() const -> bool;
  [[nodiscard]] auto declaresInlineFunction() const -> bool;
  void reportDifferentKindOfSymbol(ScopeSymbol* declaringScope);
  void reportMemberRedeclaration(FunctionSymbol* previous);

  [[nodiscard]] auto declaresNonStaticMemberFunction() const -> bool;
  [[nodiscard]] auto isDeclaredInItsClassDefinition() const -> bool;
  void checkFunctionSpecifiers();
  void checkVirtualSpecifierInRedeclaration();
  void applyVirtualFlagsFromDeclarator();
  auto enclosingClass() const -> ClassSymbol*;
  void checkVirtualSpecifierOutsideClass();
  void checkOverrideAndFinalSpecifiers(FunctionSymbol* overridden);
  void checkOverriddenFunctions(
      const std::vector<FunctionSymbol*>& directlyOverridden);
  void checkOverriddenFunction(FunctionSymbol* overridden);
  void checkCovariantReturnType(FunctionSymbol* overridden);
  void checkCovariantReturnBase(
      const TypeTraits::CovariantReturnClasses& classes);

  auto declare() -> FunctionSymbol*;

  [[nodiscard]] auto targetScopeFor(ScopeSymbol* originalScope) const
      -> ScopeSymbol*;
  void checkRedeclaration();
  void checkConstructor();
  void recordFriendship(
      std::optional<NamedTemplateSpecialization> namedSpecialization);
  void checkFriendTargetScope();

  void inheritAbiTags(FunctionSymbol* canonical);
  void checkDeclSpecifiers();
  void checkConstantSpecifierUse();
  void checkConstantSpecifierAgreement(FunctionSymbol* canonical);
  void checkFriendDefaults();
  void checkExternalLinkageSpec();
  [[nodiscard]] auto declaredLanguageLinkage() const
      -> std::optional<LanguageKind>;
  void checkExplicitSpecialization(
      const std::optional<NamedTemplateSpecialization>& specialization);

  void attachFunctionParameters();
  [[nodiscard]] auto declarationsInHostScope() const
      -> std::vector<FunctionSymbol*>;
  void mergeDefaultArguments();
  void addDefaultArgument(ParameterSymbol* previous, ParameterSymbol* current);
  void propagateDefaultArguments(
      const std::vector<FunctionSymbol*>& declarations);
  [[nodiscard]] auto definesTemplatedClassMemberOutOfClass() const -> bool;
  [[nodiscard]] auto mayAddDefaultArguments() const -> bool;
  void rejectDefaultArguments();
  void checkDefaultArgumentOrder();
  void checkVirtualSpecifier();
  [[nodiscard]] auto declaresFunctionTemplate() const -> bool;
  [[nodiscard]] auto overriddenFunctionsIn(ClassSymbol* cls) const
      -> std::vector<FunctionSymbol*>;
  void checkExplicitObjectParameter();
  void checkDestructorParameters();
  [[nodiscard]] auto declaresStaticMemberFunction(
      const std::optional<NamedTemplateSpecialization>& specialization) const
      -> bool;
  [[nodiscard]] auto declaratorAssumesImplicitObjectMemberFunction() const
      -> bool;
  void checkThisInStaticMemberFunction(
      const std::optional<NamedTemplateSpecialization>& specialization);
  [[nodiscard]] auto declaresClassMember() const -> bool;
  void mergeExplicitMemberSpecialization(FunctionSymbol* canonical);
  void mergeRedeclaration();
};

auto Binder::declareFunction(DeclaratorAST* declarator, const Decl& decl,
                             bool addSymbolToParentScope) -> FunctionSymbol* {
  return DeclareFunction{*this, declarator, decl, addSymbolToParentScope}
      .declare();
}

auto Binder::DeclareFunction::declare() -> FunctionSymbol* {
  functionDeclarator = getFunctionPrototype(declarator);

  auto name = decl.getName();
  auto returnType = decl.getReturnType(scope());
  auto type =
      type_cast<FunctionType>(binder.resolveMemberOfCurrentInstantiation(
          getDeclaratorType(binder.unit_, declarator, returnType),
          binder.currentInstantiationOf(binder.declaringScope())));

  auto originalScope = binder.declaringScope();
  auto targetScope = targetScopeFor(originalScope);

  functionSymbol = control()->newFunctionSymbol(targetScope, decl.location());
  functionSymbol->setName(name);
  functionSymbol->setType(type);
  AST* returnTypeSyntax = decl.specs.typeSpecifier();
  if (functionDeclarator && functionDeclarator->trailingReturnType)
    returnTypeSyntax = functionDeclarator->trailingReturnType->typeId;
  functionSymbol->setReturnTypeSyntax(returnTypeSyntax);

  functionSymbol->setTrailingRequiresClause(decl.trailingRequiresClause);

  binder.checkTrailingRequiresClauseIsTemplated(functionSymbol,
                                                decl.specs.templateHead);

  functionSymbol->setExplicitObjectParameter(declaresExplicitObjectParameter(
      functionDeclarator ? functionDeclarator->parameterDeclarationClause
                         : nullptr));

  attachFunctionParameters();
  binder.applyEnableIfAttributes(functionSymbol, decl.specs.attributeList);
  if (functionDeclarator)
    binder.applyEnableIfAttributes(functionSymbol,
                                   functionDeclarator->attributeList);

  if (functionDeclarator && functionDeclarator->exceptionSpecifier)
    functionSymbol->setExceptionSpecifier(true);

  binder.applyImplicitExceptionSpecification(functionSymbol);

  if (binder.isC() && binder.unit_->config().allowUnprototypedFunctions &&
      functionDeclarator && !functionDeclarator->parameterDeclarationClause) {
    functionSymbol->setNoPrototype(true);
  }

  checkDeclSpecifiers();
  checkFunctionSpecifiers();
  checkFriendDefaults();

  functionSymbol->setHostScope(originalScope && originalScope->isBlock()
                                   ? originalScope
                                   : declaringScopeForFunction());

  checkExternalLinkageSpec();
  checkVirtualSpecifier();
  binder.checkVirtualFunctionRequiresClause(functionSymbol);
  checkExplicitObjectParameter();
  checkDestructorParameters();

  // An explicit instantiation cannot introduce an overload.
  if (binder.inExplicitInstantiation()) {
    if (instantiateMemberExplicitly()) {
      checkThisInStaticMemberFunction(std::nullopt);
      return functionSymbol;
    }
    if (auto specialization = namedTemplateSpecialization()) {
      instantiateExplicitly(*specialization);
      checkThisInStaticMemberFunction(specialization);
    } else {
      binder.error(decl.location(),
                   std::format("explicit instantiation of '{}' does not refer "
                               "to a function template specialization",
                               to_diag_string(templateName())));
    }
    return functionSymbol;
  }

  auto namedSpecialization = namedTemplateSpecialization();
  if (functionSymbol->isConstructor()) {
    if (namedSpecialization && !decl.specs.isFriend) {
      registerExplicitSpecialization(*namedSpecialization);
      checkDefaultArgumentOrder();
      return functionSymbol;
    }
    checkConstructor();
    recordFriendship(std::move(namedSpecialization));
    return functionSymbol;
  }

  checkExplicitSpecialization(namedSpecialization);

  if (definesTemplatedClassMemberOutOfClass()) {
    binder.rejectDefaultTemplateArguments(
        decl.specs.templateHead,
        "a default template argument cannot be specified on the out-of-class "
        "definition of a member of a class template");

    rejectDefaultArguments();
  }

  if (addSymbolToParentScope && !namedSpecialization) checkRedeclaration();

  if (namedSpecialization && !decl.specs.isFriend) {
    registerExplicitSpecialization(*namedSpecialization);
  }

  checkThisInStaticMemberFunction(namedSpecialization);

  if (originalScope->isBlock() && targetScope != originalScope) {
    if (functionSymbol->canonical() == functionSymbol)
      functionSymbol->setHidden(true);
    binder.injectUsing(originalScope, name, functionSymbol->canonical(),
                       functionSymbol->location());
  }

  if (!namedSpecialization) checkFriendTargetScope();
  recordFriendship(std::move(namedSpecialization));

  return functionSymbol;
}

auto Binder::DeclareFunction::targetScopeFor(ScopeSymbol* originalScope) const
    -> ScopeSymbol* {
  if (decl.specs.isFriend) return originalScope;
  if (auto nominated = decl.getScope()) return nominated;
  return binder.scopeForBlockDecl(originalScope);
}

void Binder::DeclareFunction::recordFriendship(
    std::optional<NamedTemplateSpecialization> namedSpecialization) {
  if (!decl.specs.isFriend) return;

  auto befriendingClass = binder.classBeingDefined();
  if (!befriendingClass) return;

  auto qualifier =
      decl.declaratorId ? decl.declaratorId->nestedNameSpecifier : nullptr;
  if (qualifier && !isDependent(binder.unit_, qualifier)) {
    if (auto designatingClass = symbol_cast<ClassSymbol>(qualifier->symbol)) {
      auto checkedMember =
          namedSpecialization
              ? static_cast<Symbol*>(namedSpecialization->primary->canonical())
              : static_cast<Symbol*>(functionSymbol->canonical());
      (void)checkMemberAccess(binder.unit_, befriendingClass, checkedMember,
                              designatingClass, nullptr, decl.location());
    }
  }

  if (namedSpecialization) {
    auto canonical = namedSpecialization->primary->canonical();
    const auto hasDependentArg = std::ranges::any_of(
        namedSpecialization->arguments, [&](const TemplateArgument& argument) {
          return isDependentTemplateArgument(binder.unit_, argument);
        });
    if (hasDependentArg) return;
    if (isEnclosedInDependentTemplate(binder.unit_, canonical->parent(), true))
      return;
    befriendingClass->canonical()->addFriend(
        Friend{canonical, std::move(namedSpecialization->arguments), nullptr,
               FriendKind::kFunctionTemplateSpecialization});
    return;
  }

  if (qualifier && isDependent(binder.unit_, qualifier)) {
    if (decl.specs.templateHead) {
      binder.recordDependentMemberFriend(befriendingClass, qualifier,
                                         functionSymbol->name(),
                                         FriendKind::kDependentMemberFunction);
    }
    return;
  }

  befriendingClass->canonical()->addFriend(Friend{functionSymbol->canonical()});
}

void Binder::DeclareFunction::checkFriendTargetScope() {
  if (!decl.specs.isFriend) return;
  auto befriendingClass = binder.classBeingDefined();
  if (!befriendingClass) return;

  auto enclosingScope = befriendingClass->parent();
  while (enclosingScope && enclosingScope->isClass())
    enclosingScope = enclosingScope->parent();
  auto innermostBlock = symbol_cast<BlockSymbol>(enclosingScope);

  const auto qualified =
      decl.declaratorId && decl.declaratorId->nestedNameSpecifier;

  if (decl.isFunctionDefinition && (innermostBlock || qualified)) {
    if (binder.unit_->isInstantiatingTemplate()) return;
    binder.error(decl.location(),
                 "a function may be defined in a friend declaration of a class "
                 "only if the class is a non-local class and the function name "
                 "is unqualified");
    return;
  }

  if (!innermostBlock || qualified) return;
  if (isEnclosedInDependentTemplate(binder.unit_, befriendingClass, true))
    return;

  auto canonical = functionSymbol->canonical();
  auto declaresSameFunction = [canonical](FunctionSymbol* function) {
    return function->canonical() == canonical;
  };
  for (auto candidate : innermostBlock->find(functionSymbol->name())) {
    if (std::ranges::any_of(views::each_function(candidate),
                            declaresSameFunction))
      return;
  }

  binder.error(decl.location(),
               "a friend declaration contained by a block scope shall "
               "correspond to a declaration that inhabits the innermost block "
               "scope");
}

auto Binder::DeclareFunction::withPrimaryExceptionSpecification(
    FunctionSymbol* primary, const FunctionType* functionType) const
    -> const FunctionType* {
  if (!binder.inExplicitInstantiation()) return functionType;
  if (functionDeclarator && functionDeclarator->exceptionSpecifier)
    return functionType;

  auto primaryType = type_cast<FunctionType>(primary->type());
  if (!primaryType) return functionType;

  return binder.control()->getFunctionType(
      functionType->returnType(),
      std::vector<const Type*>(functionType->parameterTypes().begin(),
                               functionType->parameterTypes().end()),
      functionType->isVariadic(), functionType->cvQualifiers(),
      functionType->refQualifier(), primaryType->exceptionSpecification());
}

auto Binder::DeclareFunction::deducedSpecializationOf(
    FunctionSymbol* primary, const FunctionType* functionType,
    List<TemplateArgumentAST*>* templateArgumentList) const
    -> std::optional<NamedTemplateSpecialization> {
  if (!primary || !primary->templateDeclaration()) return std::nullopt;

  SilentDiagnosticsScope silent{binder.unit_};
  TemplateArgumentDeduction deduction{binder.unit_};
  auto deducedArgs = deduction.deduceFromTargetType(
      primary, withPrimaryExceptionSpecification(primary, functionType),
      templateArgumentList);
  if (!deducedArgs.has_value() || silent.hadError()) return std::nullopt;

  auto substitution = Substitution::make(
      binder.unit_, primary->templateDeclaration(), *deducedArgs);
  if (!substitution || silent.hadError()) return std::nullopt;
  return NamedTemplateSpecialization{
      primary, std::move(*substitution).templateArguments(), *deducedArgs};
}

void Binder::DeclareFunction::instantiateExplicitly(
    const NamedTemplateSpecialization& specialization) {
  auto existing =
      symbol_cast<FunctionSymbol>(specialization.primary->findSpecialization(
          binder.unit_, specialization.arguments));
  if (existing && existing->isExplicitlySpecialized()) return;

  if (!binder.inExplicitInstantiationDefinition()) {
    auto instance = ASTRewriter::markExplicitInstantiationDeclared(
        binder.unit_, specialization.deducedArguments, specialization.primary);
    (void)binder.checkExplicitInstantiationOrder(
        instance, /*isDefinition=*/false, decl.location());
    return;
  }

  auto instance = ASTRewriter::instantiate(
      binder.unit_, specialization.deducedArguments, specialization.primary,
      decl.location(), /*sfinaeContext=*/false, /*argsComplete=*/true);

  auto instanceFunction = symbol_cast<FunctionSymbol>(instance);
  if (!binder.checkExplicitInstantiationOrder(
          instanceFunction, /*isDefinition=*/true, decl.location()))
    return;
  ASTRewriter::requireFunctionDefinition(binder.unit_, instanceFunction);
  binder.unit_->addExplicitInstantiationDefinition(instanceFunction);
}

auto Binder::DeclareFunction::instantiateMemberExplicitly() -> bool {
  auto classSymbol = symbol_cast<ClassSymbol>(decl.getScope());
  if (!classSymbol || name_cast<TemplateId>(decl.getName())) return false;

  std::vector<FunctionSymbol*> matches;
  auto consider = [&](FunctionSymbol* candidate) {
    if (candidate->isTemplatePattern() || candidate->isSpecialization()) return;
    if (!areFunctionSignaturesEquivalentForRedeclaration(
            binder.unit_, candidate->type(), functionSymbol->type(),
            candidate->templateDeclaration(), nullptr))
      return;
    if (binder.conflictsWithDeclaredReturnType(candidate, functionSymbol))
      return;
    if (ASTRewriter::evaluateAssociatedConstraints(binder.unit_, candidate) ==
        false)
      return;
    matches.push_back(candidate);
  };

  if (functionSymbol->isConstructor()) {
    for (auto candidate : classSymbol->declaredConstructors())
      consider(candidate);
  } else {
    for (auto found : classSymbol->find(decl.getName()))
      for (auto candidate : views::each_function(found)) consider(candidate);
  }

  if (matches.empty()) return false;

  auto member = matches.front();
  for (auto candidate : matches | std::views::drop(1)) {
    if (ASTRewriter::isMoreConstrained(binder.unit_, candidate, member))
      member = candidate;
  }
  for (auto other : matches) {
    if (other == member ||
        ASTRewriter::isMoreConstrained(binder.unit_, member, other))
      continue;
    binder.error(
        decl.location(),
        std::format("partial ordering for explicit instantiation of '{}' is "
                    "ambiguous",
                    to_diag_string(templateName())));
    for (auto candidate : matches)
      binder.note(candidate->location(), "candidate function");
    return true;
  }

  member = member->canonical();
  if (!member->instantiationPattern()) {
    binder.error(decl.location(),
                 "explicit instantiation requires a member of a class "
                 "template specialization");
    return true;
  }

  binder.addRedeclaration(member, functionSymbol);
  if (member->isExplicitlySpecialized()) return true;
  mergeRedeclaration();

  if (!binder.checkExplicitInstantiationOrder(
          member, binder.inExplicitInstantiationDefinition(), decl.location()))
    return true;
  if (!binder.inExplicitInstantiationDefinition()) {
    binder.unit_->addExplicitInstantiationDeclaration(member);
    return true;
  }
  ASTRewriter::requireExplicitInstantiationMember(binder.unit_, member,
                                                  decl.location());
  return true;
}

void Binder::DeclareFunction::registerExplicitSpecialization(
    const NamedTemplateSpecialization& specialization) {
  auto primary = specialization.primary;
  auto existing = symbol_cast<FunctionSymbol>(
      primary->findSpecialization(binder.unit_, specialization.arguments));
  if (existing) {
    binder.addRedeclaration(existing->canonical(), functionSymbol);
    functionSymbol->restoreSpecializationInfo(
        primary, existing->templateSpecializationIndex());
    mergeRedeclaration();
  } else {
    primary->addSpecialization(binder.unit_, specialization.arguments,
                               functionSymbol);
  }
  if (primary->isStatic()) functionSymbol->setStatic(true);
  ASTRewriter::inheritTemplateDefaultArguments(
      binder.unit_, primary, specialization.arguments, functionDeclarator);
}

auto Binder::DeclareFunction::isExplicitSpecializationHead() const -> bool {
  return cxx::isExplicitSpecializationHead(decl.specs.templateHead);
}

auto Binder::DeclareFunction::specializedPrimaryTemplates() const
    -> std::vector<FunctionSymbol*> {
  std::vector<FunctionSymbol*> primaries;
  auto canonical = functionSymbol->canonical();
  auto declaringScope = decl.getScope();
  if (!declaringScope) declaringScope = declaringScopeForFunction();

  auto consider = [&](FunctionSymbol* function) {
    if (function->canonical() == canonical) return;
    if (!bindsName(function)) return;
    auto templateDeclaration = function->templateDeclaration();
    if (!templateDeclaration || !templateDeclaration->templateParameterList)
      return;
    primaries.push_back(function);
  };

  if (functionSymbol->isConstructor()) {
    auto classSymbol = symbol_cast<ClassSymbol>(declaringScope);
    if (!classSymbol) return primaries;
    for (auto function : classSymbol->declaredConstructors())
      consider(function);
    return primaries;
  }

  if (namesConversionFunction()) {
    auto classSymbol = symbol_cast<ClassSymbol>(declaringScope);
    if (!classSymbol) return primaries;
    for (auto function : classSymbol->conversionFunctions()) consider(function);
    return primaries;
  }

  std::vector<ScopeSymbol*> scopes{declaringScope};
  if (auto ns = symbol_cast<NamespaceSymbol>(declaringScope)) {
    for (auto nested : inlineNamespaceSet(ns)) {
      if (nested != ns) scopes.push_back(nested);
    }
  }
  for (auto scope : scopes) {
    for (auto candidate : scope->find(templateName())) {
      for (auto function : views::each_function(candidate)) consider(function);
    }
  }
  return primaries;
}

auto Binder::DeclareFunction::declaratorName() const -> UnqualifiedIdAST* {
  auto declaratorId = ast_cast<IdDeclaratorAST>(declarator->coreDeclarator);
  if (!declaratorId) return nullptr;
  return declaratorId->unqualifiedId;
}

auto Binder::DeclareFunction::namesConversionFunction() const -> bool {
  return ast_cast<ConversionFunctionIdAST>(declaratorName()) != nullptr;
}

auto Binder::DeclareFunction::namedTemplateSpecialization() const
    -> std::optional<NamedTemplateSpecialization> {
  auto declaratorName = this->declaratorName();
  if (!declaratorName) return std::nullopt;

  auto functionType = type_cast<FunctionType>(functionSymbol->type());
  if (!functionType || isDependent(binder.unit_, functionType))
    return std::nullopt;

  if (ast_cast<SimpleTemplateIdAST>(declaratorName) ||
      ast_cast<OperatorFunctionTemplateIdAST>(declaratorName) ||
      ast_cast<LiteralOperatorTemplateIdAST>(declaratorName)) {
    if (hasDependentTemplateArguments(binder.unit_, declaratorName))
      return std::nullopt;
    return findSpecialization(functionType,
                              get_template_arguments(declaratorName));
  }

  if (!declaratorName ||
      !visit(NamesDeducedTemplateSpecialization{}, declaratorName))
    return std::nullopt;
  if (!isExplicitSpecializationHead() && !binder.inExplicitInstantiation())
    return std::nullopt;

  return findSpecialization(functionType, nullptr);
}

auto Binder::DeclareFunction::templateName() const -> const Name* {
  auto name = decl.getName();
  if (auto templateId = name_cast<TemplateId>(name)) return templateId->name();
  return name;
}

auto Binder::DeclareFunction::findSpecialization(
    const FunctionType* functionType,
    List<TemplateArgumentAST*>* templateArgumentList) const
    -> std::optional<NamedTemplateSpecialization> {
  std::vector<NamedTemplateSpecialization> matches;
  for (auto primary : specializedPrimaryTemplates()) {
    auto specialization =
        deducedSpecializationOf(primary, functionType, templateArgumentList);
    if (specialization) matches.push_back(std::move(*specialization));
  }

  return mostSpecializedMatch(std::move(matches));
}

auto Binder::DeclareFunction::mostSpecializedMatch(
    std::vector<NamedTemplateSpecialization> matches) const
    -> std::optional<NamedTemplateSpecialization> {
  if (matches.empty()) return std::nullopt;

  std::size_t best = 0;
  for (std::size_t i = 1; i < matches.size(); ++i) {
    if (compareFunctionTemplateSpecializations(binder.unit_, matches[i].primary,
                                               matches[best].primary) > 0)
      best = i;
  }

  for (std::size_t i = 0; i < matches.size(); ++i) {
    if (i == best) continue;
    if (compareFunctionTemplateSpecializations(
            binder.unit_, matches[best].primary, matches[i].primary) <= 0)
      return std::nullopt;
  }

  return std::move(matches[best]);
}

auto Binder::DeclareFunction::declaringScopeForFunction() const
    -> ScopeSymbol* {
  if (auto qualifiedScope = decl.getScope()) return qualifiedScope;
  auto declaringScope = binder.declaringScope();

  if (!functionSymbol->isFriend()) {
    if (!declaringScope->isClassOrNamespace()) {
      if (auto ns = declaringScope->enclosingNamespace()) return ns;
    }
    return declaringScope;
  }

  if (declaringScope->isNamespace()) return declaringScope;

  auto enclosingNamespace = declaringScope->enclosingNamespace();
  if (enclosingNamespace) return enclosingNamespace;

  return declaringScope;
}

void Binder::DeclareFunction::mergeAsCRedeclaration(
    FunctionSymbol* otherFunction) {
  auto canonical = otherFunction->canonical();
  binder.addRedeclaration(canonical, functionSymbol);
  if (canonical->hasNoPrototype() && !functionSymbol->hasNoPrototype()) {
    binder.setSpeculativeValue(
        canonical->type(), functionSymbol->type(),
        [canonical](const Type* value) { canonical->setType(value); });
    binder.setSpeculativeValue(
        canonical->hasNoPrototype(), false,
        [canonical](bool value) { canonical->setNoPrototype(value); });
  }
  mergeRedeclaration();
}

auto Binder::DeclareFunction::hasDistinctDependentFriendContext(
    FunctionSymbol* existingFunction) const -> bool {
  if (!existingFunction->isFriend() && !functionSymbol->isFriend())
    return false;
  auto existingClass = existingFunction->enclosingClass();
  auto currentClass = functionSymbol->enclosingClass();
  if (existingClass == currentClass) return false;
  if (existingClass && currentClass &&
      existingClass->canonical() == currentClass->canonical())
    return false;
  if (isEnclosedInDependentTemplate(binder.unit_, existingClass, true))
    return true;
  return isEnclosedInDependentTemplate(binder.unit_, currentClass, true);
}

auto Binder::DeclareFunction::mergeWithMatchingOverload(
    OverloadSetSymbol* overloadSet) -> bool {
  for (auto existingFunction : overloadSet->declaredFunctions()) {
    if (mergeWithMatchingDeclaration(existingFunction)) return true;
  }
  return false;
}

auto Binder::DeclareFunction::mergeWithConversionFunction(ScopeSymbol* scope)
    -> bool {
  if (!namesConversionFunction()) return false;
  auto classSymbol = symbol_cast<ClassSymbol>(scope);
  if (!classSymbol) return false;
  for (auto existingFunction : classSymbol->conversionFunctions()) {
    if (mergeWithMatchingDeclaration(existingFunction)) return true;
  }
  return false;
}

auto Binder::DeclareFunction::declaresSameName(
    FunctionSymbol* existingFunction) const -> bool {
  auto existingName = name_cast<ConversionFunctionId>(existingFunction->name());
  auto declaredName = name_cast<ConversionFunctionId>(functionSymbol->name());
  if (!existingName || !declaredName)
    return existingFunction->name() == functionSymbol->name();
  return TemplateEquivalence{binder.unit_}.corresponds(
      existingName->type(), declaredName->type(), {});
}

auto Binder::DeclareFunction::mergeWithMatchingDeclaration(
    FunctionSymbol* existingFunction) -> bool {
  if (existingFunction->isSpecialization()) return false;
  if (!haveSameEnableIfConditions(binder.unit_, existingFunction,
                                  functionSymbol))
    return false;
  if (hasDistinctDependentFriendContext(existingFunction)) return false;

  auto existingTemplateDecl = existingFunction->templateDeclaration();
  auto newTemplateHead = decl.specs.templateHead;
  auto headsEquivalent = areFunctionTemplateHeadsEquivalentForRedeclaration(
      binder.unit_, symbol_cast<ClassSymbol>(declaringScopeForFunction()),
      existingTemplateDecl, newTemplateHead);
  if (!headsEquivalent) {
    auto instantiatingFunction =
        symbol_cast<FunctionSymbol>(binder.instantiatingSymbol());
    headsEquivalent =
        instantiatingFunction &&
        instantiatingFunction->canonical() == existingFunction->canonical() &&
        (existingTemplateDecl != nullptr) != (newTemplateHead != nullptr);
  }
  if (!headsEquivalent) return false;

  if (!areFunctionSignaturesEquivalentForRedeclaration(
          binder.unit_, existingFunction->type(), functionSymbol->type(),
          existingTemplateDecl, newTemplateHead))
    return false;

  if (!TemplateEquivalence{binder.unit_}.same(
          existingFunction->trailingRequiresClause(),
          functionSymbol->trailingRequiresClause()))
    return false;

  const auto signaturesIncludeReturnTypes =
      existingTemplateDecl || newTemplateHead;
  if (!signaturesIncludeReturnTypes) {
    if (!declaresSameName(existingFunction)) return false;
    if (binder.conflictsWithDeclaredReturnType(existingFunction,
                                               functionSymbol)) {
      reportConflictingDeclaration(existingFunction);
      return true;
    }
  }

  reportMemberRedeclaration(existingFunction);

  auto canonical = existingFunction->canonical();
  binder.addRedeclaration(canonical, functionSymbol);
  mergeRedeclaration();
  return true;
}

void Binder::DeclareFunction::reportDifferentKindOfSymbol(
    ScopeSymbol* declaringScope) {
  if (!isLexicallyInsideClass()) return;

  for (auto candidate : declaringScope->find(functionSymbol->name())) {
    if (symbol_cast<FunctionSymbol>(candidate)) continue;
    if (symbol_cast<OverloadSetSymbol>(candidate)) continue;
    if (symbol_cast<UsingDeclarationSymbol>(candidate)) continue;
    if (symbol_cast<InjectedClassNameSymbol>(candidate)) continue;
    if (is_type(candidate)) continue;

    binder.error(functionSymbol->location(),
                 std::format("redefinition of '{}' as different kind of symbol",
                             to_diag_string(functionSymbol->name())));
    binder.note(candidate->location(), "previous definition is here");
    return;
  }
}

auto Binder::DeclareFunction::isLexicallyInsideClass() const -> bool {
  if (functionSymbol->isFriend()) return false;

  auto enclosingClass = symbol_cast<ClassSymbol>(binder.declaringScope());
  if (!enclosingClass) return false;
  if (enclosingClass->isSpecialization()) return false;

  auto id = ast_cast<IdDeclaratorAST>(declarator->coreDeclarator);
  return id && !id->nestedNameSpecifier;
}

void Binder::DeclareFunction::reportMemberRedeclaration(
    FunctionSymbol* previous) {
  if (!isLexicallyInsideClass()) return;

  const bool previousIsTemplate = previous->templateDeclaration() != nullptr;
  const bool redeclarationIsTemplate = decl.specs.templateHead != nullptr;
  if (previousIsTemplate != redeclarationIsTemplate) return;

  binder.error(functionSymbol->location(),
               functionSymbol->isConstructor()
                   ? "constructor cannot be redeclared"
                   : "class member cannot be redeclared");
  binder.note(previous->canonical()->location(),
              "previous declaration is here");
}

void Binder::DeclareFunction::checkRedeclaration() {
  if (auto id = ast_cast<IdDeclaratorAST>(declarator->coreDeclarator)) {
    if (auto nns = id->nestedNameSpecifier) {
      if (!nns->symbol && !binder.declaringScope()->isClass()) return;
    }
  }

  auto declaringScope = declaringScopeForFunction();

  if (binder.isC()) {
    checkCRedeclaration(declaringScope);
    return;
  }

  if (functionSymbol->isFriend() && !declaringScope->isClass()) {
    functionSymbol->setHidden(true);
  }

  reportDifferentKindOfSymbol(declaringScope);

  if (declaresQualifiedName()) {
    if (!mergeWithNominableDeclaration()) {
      if (!binder.inExplicitInstantiation())
        binder.reportNoCorrespondingDeclaration(
            decl.nameLocation(), functionSymbol->name(), declaringScope);
      return;
    }
    checkOutOfClassMemberRedeclaration();
  } else if (!mergeWithConversionFunction(declaringScope)) {
    auto overloadSet = binder.overloadSetFor(
        declaringScope, functionSymbol->name(), functionSymbol->location());

    if (!mergeWithMatchingOverload(overloadSet)) {
      binder.recordSpeculativeOverload(overloadSet);
      overloadSet->addFunction(functionSymbol);
      mergeWithLanguageLinkageEntity();
    }
  }

  binder.recordCLanguageLinkageEntity(functionSymbol->canonical());

  checkDefaultArgumentOrder();
}

auto Binder::DeclareFunction::declaresQualifiedName() const -> bool {
  if (decl.specs.isFriend) return false;
  auto id = ast_cast<IdDeclaratorAST>(declarator->coreDeclarator);
  return id && id->nestedNameSpecifier;
}

auto Binder::DeclareFunction::bindsNameInTargetScope() const -> bool {
  if (functionSymbol->isFriend()) return false;
  return !functionSymbol->hostScope()->isBlock();
}

auto Binder::DeclareFunction::mergeWithNominableDeclaration() -> bool {
  for (auto scope : Binder::nominableScopes(declaringScopeForFunction())) {
    if (!mergeWithDeclarationIn(scope)) continue;
    functionSymbol->setParent(scope);
    functionSymbol->setHostScope(scope);
    return true;
  }
  return false;
}

auto Binder::DeclareFunction::mergeWithDeclarationIn(ScopeSymbol* scope)
    -> bool {
  if (namesConversionFunction()) return mergeWithConversionFunction(scope);
  for (auto candidate : scope->find(functionSymbol->name())) {
    if (!symbol_cast<OverloadSetSymbol>(candidate) &&
        !symbol_cast<FunctionSymbol>(candidate))
      continue;
    return mergeWithMatchingOverload(binder.overloadSetFor(
        scope, functionSymbol->name(), functionSymbol->location()));
  }
  return false;
}

void Binder::DeclareFunction::reportConflictingDeclaration(
    FunctionSymbol* previous) {
  binder.error(functionSymbol->location(),
               std::format("conflicting declaration of '{}'",
                           to_diag_string(functionSymbol->name())));
  binder.note(previous->location(), "previous declaration is here");
}

void Binder::DeclareFunction::checkOutOfClassMemberRedeclaration() {
  if (!functionSymbol->parent()->isClass()) return;
  if (decl.isFunctionDefinition) return;
  if (isExplicitSpecializationHead()) return;
  if (binder.inExplicitInstantiation()) return;
  binder.reportOutOfClassMemberRedeclaration(decl.nameLocation(),
                                             functionSymbol->name());
}

void Binder::DeclareFunction::mergeWithLanguageLinkageEntity() {
  auto existing = symbol_cast<FunctionSymbol>(
      binder.sameKindLanguageLinkageEntity(functionSymbol));
  if (!existing) return;

  auto canonical = existing->canonical();
  if (!areFunctionSignaturesEquivalentForRedeclaration(
          binder.unit_, canonical->type(), functionSymbol->type(), nullptr,
          nullptr) ||
      binder.conflictsWithDeclaredReturnType(canonical, functionSymbol)) {
    reportConflictingDeclaration(canonical);
    return;
  }

  binder.addRedeclaration(canonical, functionSymbol);
  mergeRedeclaration();
}

void Binder::DeclareFunction::checkCRedeclaration(ScopeSymbol* declaringScope) {
  for (Symbol* candidate : declaringScope->find(functionSymbol->name())) {
    auto otherFunction = symbol_cast<FunctionSymbol>(candidate);
    if (!otherFunction) continue;

    auto canonical = otherFunction->canonical();
    const bool canMerge =
        (binder.unit_->config().allowUnprototypedFunctions &&
         canonical->hasNoPrototype()) ||
        areFunctionSignaturesEquivalentForRedeclaration(
            binder.unit_, canonical->type(), functionSymbol->type(),
            /*lhsHead=*/nullptr, /*rhsHead=*/nullptr);
    if (canMerge &&
        !binder.conflictsWithDeclaredReturnType(canonical, functionSymbol)) {
      mergeAsCRedeclaration(otherFunction);
      checkDefaultArgumentOrder();
    } else {
      binder.error(functionSymbol->location(),
                   std::format("conflicting types for '{}'",
                               to_diag_string(functionSymbol->name())));
      binder.note(canonical->location(),
                  std::format("previous declaration of '{}' is here",
                              to_diag_string(canonical->name())));
    }
    return;
  }

  declaringScope->addSymbol(functionSymbol);

  checkDefaultArgumentOrder();
}

void Binder::DeclareFunction::checkConstructor() {
  auto classScope = binder.scope();
  if (classScope && classScope->isTemplateParameters()) {
    classScope = classScope->parent();
  }
  auto enclosingClass = symbol_cast<ClassSymbol>(classScope);

  if (!enclosingClass) {
    cxx_runtime_error("constructor must be declared inside a class");
  }

  if (!addSymbolToParentScope) {
    checkDefaultArgumentOrder();
    return;
  }

  if (mergeWithMatchingOverload(enclosingClass->constructorOverloadSet())) {
    if (declaresQualifiedName()) checkOutOfClassMemberRedeclaration();
  } else if (declaresQualifiedName()) {
    binder.reportNoCorrespondingDeclaration(
        decl.nameLocation(), functionSymbol->name(), enclosingClass);
    return;
  } else {
    enclosingClass->addConstructor(functionSymbol);
  }

  checkDefaultArgumentOrder();
}

auto Binder::DeclareFunction::isDefinedInClassDefinition() const -> bool {
  if (!decl.isFunctionDefinition) return false;
  auto classBeingDefined = binder.classBeingDefined();
  return classBeingDefined && binder.declaringScope() == classBeingDefined;
}

auto Binder::DeclareFunction::declaresInlineFunction() const -> bool {
  if (decl.specs.isInline) return true;
  if (decl.specs.isConstexpr) return true;
  if (decl.specs.isConsteval) return true;
  return isDefinedInClassDefinition();
}

void Binder::DeclareFunction::checkConstantSpecifierUse() {
  if (binder.unit_->isInstantiatingTemplate()) return;
  if (decl.specs.isConstinit)
    binder.error(decl.location(),
                 "constinit can only be applied to a variable with static or "
                 "thread storage duration");
  if (is_main_function(functionSymbol) &&
      (decl.specs.isConstexpr || decl.specs.isConsteval))
    binder.error(decl.location(),
                 "'main' shall not be declared constexpr or consteval");
  if (!decl.specs.isConsteval) return;
  if (name_cast<DestructorId>(functionSymbol->name()))
    binder.error(decl.location(),
                 "a destructor shall not be declared consteval");
  auto operatorId = name_cast<OperatorId>(functionSymbol->name());
  if (!operatorId) return;
  switch (operatorId->op()) {
    case TokenKind::T_NEW:
    case TokenKind::T_NEW_ARRAY:
      binder.error(decl.location(),
                   "an allocation function shall not be declared consteval");
      break;
    case TokenKind::T_DELETE:
    case TokenKind::T_DELETE_ARRAY:
      binder.error(decl.location(),
                   "a deallocation function shall not be declared consteval");
      break;
    default:
      break;
  }
}

void Binder::DeclareFunction::checkConstantSpecifierAgreement(
    FunctionSymbol* canonical) {
  if (binder.unit_->isInstantiatingTemplate()) return;
  if (canonical->isSpecialization() || canonical->instantiationPattern())
    return;
  if (decl.specs.isConsteval == canonical->isConsteval() &&
      decl.specs.isConstexpr ==
          (canonical->isConstexpr() && !canonical->isConsteval()))
    return;
  binder.error(decl.location(),
               "all declarations of a function shall contain the same "
               "constexpr or consteval specifier");
}

void Binder::DeclareFunction::checkDeclSpecifiers() {
  binder.applySpecifiers(functionSymbol, decl.specs);
  functionSymbol->setInline(declaresInlineFunction());
  checkConstantSpecifierUse();

  if (!symbol_cast<ClassSymbol>(functionSymbol->parent())) return;

  auto operatorId = name_cast<OperatorId>(functionSymbol->name());
  if (!operatorId) return;

  switch (operatorId->op()) {
    case TokenKind::T_NEW:
    case TokenKind::T_NEW_ARRAY:
    case TokenKind::T_DELETE:
    case TokenKind::T_DELETE_ARRAY:
      functionSymbol->setStatic(true);
      break;

    default:
      break;
  }
}

void Binder::DeclareFunction::checkFriendDefaults() {
  if (!decl.specs.isFriend) return;

  if (functionDeclarator && functionDeclarator->parameterDeclarationClause) {
    for (auto parameter :
         ListView{functionDeclarator->parameterDeclarationClause
                      ->parameterDeclarationList}) {
      if (parameter->equalLoc) functionSymbol->setFriendDefaultArgument(true);
    }
  }
  if (decl.specs.templateHead) {
    for (auto parameter :
         ListView{decl.specs.templateHead->templateParameterList}) {
      if (hasWrittenDefaultTemplateArgument(parameter))
        functionSymbol->setFriendDefaultTemplateArgument(true);
    }
  }

  if (decl.isFunctionDefinition) return;
  if (functionSymbol->hasFriendDefaultArgument())
    binder.error(decl.location(),
                 "a friend declaration specifying a default argument must be a "
                 "definition");
  if (functionSymbol->hasFriendDefaultTemplateArgument())
    binder.error(decl.location(),
                 "a friend declaration specifying a default template argument "
                 "must be a definition");
}

void Binder::DeclareFunction::checkDestructorParameters() {
  if (!functionSymbol->isDestructor()) return;
  if (!functionDeclarator) return;

  auto parameterDeclarationClause =
      functionDeclarator->parameterDeclarationClause;
  if (!parameterDeclarationClause) return;
  if (!parameterDeclarationClause->parameterDeclarationList) return;

  binder.error(parameterDeclarationClause->parameterDeclarationList->value
                   ->firstSourceLocation(),
               "a destructor cannot have any parameters");
}

void Binder::DeclareFunction::checkExplicitObjectParameter() {
  if (!functionSymbol->hasExplicitObjectParameter()) return;

  auto explicitObjectLoc = functionDeclarator->parameterDeclarationClause
                               ->parameterDeclarationList->value->thisLoc;

  if (!declaresClassMember()) {
    binder.error(explicitObjectLoc,
                 "an explicit object parameter is only allowed in a member "
                 "function declaration");
    functionSymbol->setExplicitObjectParameter(false);
    return;
  }

  if (functionSymbol->isConstructor()) {
    binder.error(explicitObjectLoc,
                 "a constructor cannot have an explicit object parameter");
    functionSymbol->setExplicitObjectParameter(false);
    return;
  }

  if (functionSymbol->isDestructor()) {
    binder.error(explicitObjectLoc,
                 "a destructor cannot have an explicit object parameter");
    functionSymbol->setExplicitObjectParameter(false);
    return;
  }

  if (functionSymbol->isStatic()) {
    binder.error(explicitObjectLoc,
                 "a static member function cannot have an explicit object "
                 "parameter");
  }

  if (functionSymbol->isVirtual()) {
    binder.error(explicitObjectLoc,
                 "a virtual member function cannot have an explicit object "
                 "parameter");
  }

  if (functionDeclarator->cvQualifierList) {
    binder.error(explicitObjectLoc,
                 "a member function with an explicit object parameter cannot "
                 "be cv-qualified");
  }

  if (functionDeclarator->refLoc) {
    binder.error(explicitObjectLoc,
                 "a member function with an explicit object parameter cannot "
                 "have a ref-qualifier");
  }
}

auto Binder::DeclareFunction::declaresStaticMemberFunction(
    const std::optional<NamedTemplateSpecialization>& specialization) const
    -> bool {
  if (functionSymbol->isStatic() || functionSymbol->canonical()->isStatic())
    return true;
  return specialization && specialization->primary->isStatic();
}

auto Binder::DeclareFunction::declaratorAssumesImplicitObjectMemberFunction()
    const -> bool {
  if (!functionDeclarator) return false;
  auto clause = functionDeclarator->parameterDeclarationClause;
  if (!clause || !clause->functionParametersSymbol) return false;
  return clause->functionParametersSymbol
      ->declaresImplicitObjectMemberFunction();
}

void Binder::DeclareFunction::checkThisInStaticMemberFunction(
    const std::optional<NamedTemplateSpecialization>& specialization) {
  if (!declaresStaticMemberFunction(specialization)) return;
  if (!declaratorAssumesImplicitObjectMemberFunction()) return;
  ThisExpressionFinder finder;
  finder.accept(functionDeclarator->exceptionSpecifier);
  finder.accept(functionDeclarator->trailingReturnType);
  for (auto attribute : ListView{functionDeclarator->attributeList})
    finder.accept(attribute);
  finder.accept(decl.trailingRequiresClause);
  for (auto location : finder.locations)
    binder.error(location,
                 "'this' cannot appear within the declaration of a static "
                 "member function");
}

void Binder::DeclareFunction::checkExplicitSpecialization(
    const std::optional<NamedTemplateSpecialization>& specialization) {
  if (specialization || decl.specs.isFriend) return;
  if (!isExplicitSpecializationHead() || binder.inExplicitInstantiation())
    return;
  if (isDependent(binder.unit_, functionSymbol->type())) return;
  auto enclosingClass = symbol_cast<ClassSymbol>(declaringScopeForFunction());
  if (TemplateEquivalence{binder.unit_}
          .specializesMemberOfImplicitInstantiation(enclosingClass,
                                                    decl.specs.templateHead))
    return;
  binder.error(decl.location(),
               std::format("explicit specialization of '{}' does not refer to "
                           "a function template specialization",
                           to_diag_string(templateName())));
}

void Binder::DeclareFunction::checkExternalLinkageSpec() {
  if (binder.isC()) {
    functionSymbol->setLanguageLinkage(LanguageKind::kC);
    return;
  }

  functionSymbol->setLanguageLinkage(
      declaredLanguageLinkage().value_or(LanguageKind::kCXX));
}

auto Binder::DeclareFunction::declaredLanguageLinkage() const
    -> std::optional<LanguageKind> {
  if (functionSymbol->isFriend() && functionSymbol->trailingRequiresClause())
    return std::nullopt;
  return binder.declaredLanguageLinkage(functionSymbol);
}

auto Binder::DeclareFunction::declaresNonStaticMemberFunction() const -> bool {
  return is_class_member(functionSymbol) && !functionSymbol->isStatic();
}

auto Binder::DeclareFunction::isDeclaredInItsClassDefinition() const -> bool {
  auto classBeingDefined = binder.classBeingDefined();
  return classBeingDefined && functionSymbol->parent() == classBeingDefined;
}

void Binder::DeclareFunction::checkFunctionSpecifiers() {
  if (binder.unit_->isInstantiatingTemplate()) return;

  binder.checkSpecifierPlacement(decl.specs, functionSymbol, false,
                                 decl.location());

  if (decl.specs.isVirtual && !declaresNonStaticMemberFunction()) {
    binder.error(decl.location(),
                 "'virtual' can only appear on non-static member functions");
    functionSymbol->setVirtual(false);
  }

  if (!decl.specs.explicitSpecifier) return;
  const auto declaresConstructorOrConversionFunction =
      functionSymbol->isConstructor() || namesConversionFunction();
  if (declaresConstructorOrConversionFunction &&
      isDeclaredInItsClassDefinition())
    return;
  binder.error(decl.location(),
               "'explicit' can only appear on a constructor or conversion "
               "function declared in its class definition");
  functionSymbol->setExplicit(false);
}

void Binder::DeclareFunction::checkVirtualSpecifierInRedeclaration() {
  if (binder.unit_->isInstantiatingTemplate()) return;
  if (!decl.specs.isVirtual) return;
  if (!declaresNonStaticMemberFunction()) return;
  binder.error(decl.location(),
               "'virtual' can only appear in the initial declaration of a "
               "member function");
}

void Binder::DeclareFunction::applyVirtualFlagsFromDeclarator() {
  if (!functionDeclarator) return;
  if (functionDeclarator->isOverride) functionSymbol->setOverride(true);
  if (functionDeclarator->isFinal) functionSymbol->setFinal(true);

  if (!functionDeclarator->isPure) return;

  functionSymbol->setPure(true);
  functionSymbol->setVirtual(true);
}

auto Binder::DeclareFunction::enclosingClass() const -> ClassSymbol* {
  return symbol_cast<ClassSymbol>(scope());
}

auto Binder::DeclareFunction::declaresClassMember() const -> bool {
  auto enclosing = scope();
  while (enclosing && enclosing->isTemplateParameters())
    enclosing = enclosing->parent();
  if (symbol_cast<ClassSymbol>(enclosing)) return true;

  auto declaratorId = ast_cast<IdDeclaratorAST>(declarator->coreDeclarator);
  return declaratorId && declaratorId->nestedNameSpecifier;
}

void Binder::DeclareFunction::checkVirtualSpecifierOutsideClass() {
  if (!functionSymbol->isVirtual() && !functionSymbol->isOverride() &&
      !functionSymbol->isFinal()) {
    return;
  }

  if (functionSymbol->isVirtual()) {
    binder.error(functionSymbol->location(),
                 "'virtual' can only appear on non-static member "
                 "functions");
    functionSymbol->setVirtual(false);
  }

  if (functionSymbol->isOverride()) {
    binder.error(functionSymbol->location(),
                 "'override' can only appear on non-static member "
                 "functions");
  }

  if (functionSymbol->isFinal()) {
    binder.error(functionSymbol->location(),
                 "'final' can only appear on non-static member functions");
  }
}

void Binder::DeclareFunction::checkCovariantReturnType(
    FunctionSymbol* overridden) {
  auto overriderType = type_cast<FunctionType>(functionSymbol->type());
  auto overriddenType = type_cast<FunctionType>(overridden->type());
  if (!overriderType || !overriddenType) return;

  auto overriderReturnType = overriderType->returnType();
  auto overriddenReturnType = overriddenType->returnType();
  if (!overriderReturnType || !overriddenReturnType) return;
  if (containsPlaceholderType(overriderReturnType)) return;

  if (isDependent(binder.unit_, overriderReturnType) ||
      isDependent(binder.unit_, overriddenReturnType)) {
    return;
  }

  TypeTraits::CovariantReturnClasses covariantClasses;
  if (binder.traits.is_covariant_return_type(
          overriddenReturnType, overriderReturnType, &covariantClasses)) {
    checkCovariantReturnBase(covariantClasses);
    return;
  }

  binder.error(functionSymbol->location(),
               std::format("return type of virtual function '{}' is not "
                           "covariant with the return type of the function it "
                           "overrides",
                           to_diag_string(functionSymbol->name())));
  binder.note(overridden->location(), "overridden virtual function is here");
}

void Binder::DeclareFunction::checkCovariantReturnBase(
    const TypeTraits::CovariantReturnClasses& classes) {
  auto base = classes.overriddenClass;
  auto derived = classes.overriderClass;
  if (!base || !derived) return;

  base = base->resolvedDefinition();
  derived = derived->resolvedDefinition();
  if (!base || !derived) return;
  if (base == derived) return;

  auto info = derived->baseSubobjectInfo(base);

  const auto isUnambiguous =
      info.subobjectCount == 0 || info.isUniqueSubobject();

  AccessContext accessContext{binder.unit_, declaringClassOf(functionSymbol)};
  const auto isAccessible = accessContext.isAccessibleBaseClass(derived, base);

  if (isUnambiguous && isAccessible) return;

  binder.error(functionSymbol->location(),
               std::format("return type of virtual function '{}' is not "
                           "covariant with the return type of the function it "
                           "overrides",
                           to_diag_string(functionSymbol->name())));
}

void Binder::DeclareFunction::checkOverrideAndFinalSpecifiers(
    FunctionSymbol* overridden) {
  if (functionSymbol->isOverride() && !overridden) {
    binder.error(functionSymbol->location(),
                 std::format("'{}' marked 'override' but does not override "
                             "any member function",
                             to_diag_string(functionSymbol->name())));
  }

  if (!functionSymbol->isFinal() || functionSymbol->isVirtual()) return;

  binder.error(functionSymbol->location(),
               std::format("'{}' marked 'final' but is not virtual",
                           to_diag_string(functionSymbol->name())));
}

auto Binder::findOverriddenFunctions(ClassSymbol* cls, FunctionSymbol* fn)
    -> std::vector<FunctionSymbol*> {
  InsertionOrderedSet<Symbol*> visited;
  InsertionOrderedSet<FunctionSymbol*> overriddenFunctions;

  std::vector<Symbol*> pending;
  auto appendBaseClasses = [&pending](ClassSymbol* derived) {
    for (auto base : derived->baseClasses() | std::views::reverse)
      pending.push_back(base->symbol());
  };

  appendBaseClasses(cls);
  while (!pending.empty()) {
    auto baseClass = symbol_cast<ClassSymbol>(pending.back());
    pending.pop_back();
    if (!baseClass || !visited.insert(baseClass)) continue;
    baseClass = baseClass->resolvedDefinition();
    if (!baseClass->isPolymorphic()) continue;

    auto corresponding = correspondingVirtualFunctions(baseClass, fn);
    for (auto member : corresponding) overriddenFunctions.insert(member);
    if (corresponding.empty()) appendBaseClasses(baseClass);
  }

  return std::move(overriddenFunctions).take();
}

auto Binder::correspondingVirtualFunctions(ClassSymbol* cls, FunctionSymbol* fn)
    -> std::vector<FunctionSymbol*> {
  std::vector<FunctionSymbol*> functions;

  if (fn->isDestructor()) {
    for (auto destructor : cls->prospectiveDestructors()) {
      if (destructor->isVirtual()) functions.push_back(destructor);
    }
    return functions;
  }

  for (auto member : cls->find(fn->name()) | views::virtual_functions) {
    if (traits.is_corresponding_overrider(fn, member))
      functions.push_back(member);
  }
  return functions;
}

void Binder::DeclareFunction::checkOverriddenFunction(
    FunctionSymbol* overridden) {
  if (overridden->isFinal()) {
    binder.error(functionSymbol->location(),
                 std::format("declaration of '{}' overrides a 'final' function",
                             to_diag_string(functionSymbol->name())));
    binder.note(overridden->location(), "overridden final function is here");
  }
  checkCovariantReturnType(overridden);
}

void Binder::DeclareFunction::checkOverriddenFunctions(
    const std::vector<FunctionSymbol*>& directlyOverridden) {
  std::vector<FunctionSymbol*> pending(directlyOverridden.rbegin(),
                                       directlyOverridden.rend());
  std::unordered_set<FunctionSymbol*> checked;
  auto mayRevisit = pending.size() > 1;

  while (!pending.empty()) {
    auto overridden = pending.back();
    pending.pop_back();
    if (mayRevisit && !checked.insert(overridden).second) continue;

    checkOverriddenFunction(overridden);

    const auto& next = overridden->overriddenFunctions();
    mayRevisit = mayRevisit || next.size() > 1;
    pending.insert(pending.end(), next.rbegin(), next.rend());
  }
}

auto Binder::DeclareFunction::declaresFunctionTemplate() const -> bool {
  if (isExplicitSpecializationHead()) return false;
  return TemplateEquivalence{binder.unit_}.ownFunctionTemplateHead(
             functionSymbol->enclosingClass(), decl.specs.templateHead) !=
         nullptr;
}

auto Binder::DeclareFunction::overriddenFunctionsIn(ClassSymbol* cls) const
    -> std::vector<FunctionSymbol*> {
  const auto instantiatesFunctionTemplate = !addSymbolToParentScope;
  if (instantiatesFunctionTemplate || declaresFunctionTemplate()) return {};
  if (binder.inExplicitInstantiation()) return {};
  return binder.findOverriddenFunctions(cls, functionSymbol);
}

void Binder::DeclareFunction::checkVirtualSpecifier() {
  applyVirtualFlagsFromDeclarator();

  auto cls = enclosingClass();
  if (!cls) {
    checkVirtualSpecifierOutsideClass();
    return;
  }

  if (functionSymbol->isConstructor()) return;

  auto overriddenFunctions = overriddenFunctionsIn(cls);
  auto overridden =
      overriddenFunctions.empty() ? nullptr : overriddenFunctions.front();

  if (overridden) {
    for (auto function : overriddenFunctions)
      functionSymbol->addOverriddenFunction(function);
    functionSymbol->setVirtual(true);

    checkOverriddenFunctions(overriddenFunctions);
  }

  if (functionSymbol->isVirtual() && !binder.unit_->isInstantiatingTemplate()) {
    auto functionType = type_cast<FunctionType>(functionSymbol->type());
    if (functionType && containsPlaceholderType(functionType->returnType())) {
      binder.error(functionSymbol->location(),
                   "a function declared with a return type that uses a "
                   "placeholder type shall not be virtual");
    }
  }

  if (!overridden) {
    if (!functionSymbol->isOverride() && !functionSymbol->isFinal()) return;
    if (auto functionType = type_cast<FunctionType>(functionSymbol->type());
        functionType && std::ranges::any_of(functionType->parameterTypes(),
                                            [this](const Type* parameter) {
                                              return isDependent(binder.unit_,
                                                                 parameter);
                                            }))
      return;

    for (auto base : cls->baseClasses()) {
      auto baseSymbol = base->symbol();
      if (!baseSymbol) return;
      if (auto baseType = baseSymbol->type();
          baseType && isDependent(binder.unit_, baseType)) {
        return;
      }
      if (auto baseClass = resolved_base_class(base);
          baseClass && !baseClass->isComplete())
        return;
    }
  }

  checkOverrideAndFinalSpecifiers(overridden);
}

void Binder::DeclareFunction::inheritAbiTags(FunctionSymbol* canonical) {
  functionSymbol->setAbiTags(canonical->abiTagList());
}

void Binder::DeclareFunction::attachFunctionParameters() {
  if (!functionDeclarator) return;
  auto parameterDeclarationClause =
      functionDeclarator->parameterDeclarationClause;
  if (!parameterDeclarationClause) return;
  auto parameters = parameterDeclarationClause->functionParametersSymbol;
  if (!parameters) return;
  if (functionSymbol->functionParameters() == parameters) return;
  functionSymbol->addSymbol(parameters);
}

void Binder::DeclareFunction::mergeExplicitMemberSpecialization(
    FunctionSymbol* canonical) {
  if (!isExplicitSpecializationHead() || !canonical->instantiationPattern() ||
      canonical->isExplicitlySpecialized())
    return;

  // An explicit specialization owns these properties independently of the
  // member instantiated from the class template. Reset the canonical family
  // before the ordinary redeclaration merge propagates its state.
  binder.setSpeculativeValue(
      canonical->isInline(), functionSymbol->isInline(),
      [canonical](bool value) { canonical->setInline(value); });
  binder.setSpeculativeValue(
      canonical->isConstexpr(), functionSymbol->isConstexpr(),
      [canonical](bool value) { canonical->setConstexpr(value); });
  binder.setSpeculativeValue(
      canonical->isConsteval(), functionSymbol->isConsteval(),
      [canonical](bool value) { canonical->setConsteval(value); });

  auto pending = canonical->pendingBody();
  if (!pending) return;
  if (binder.speculationDepth_) {
    binder.recordSpeculativeMutation([canonical, pending = *pending] {
      canonical->setPendingBody(
          std::make_unique<PendingInstantiation>(pending));
    });
  }
  canonical->clearPendingBody();
}

void Binder::DeclareFunction::mergeRedeclaration() {
  auto canonical = functionSymbol->canonical();
  if (!canonical || canonical == functionSymbol) return;

  checkVirtualSpecifierInRedeclaration();
  mergeExplicitMemberSpecialization(canonical);

  {
    bool defaultArgument = functionSymbol->hasFriendDefaultArgument();
    bool defaultTemplateArgument =
        functionSymbol->hasFriendDefaultTemplateArgument();
    for (auto previous : canonical->declarations()) {
      if (previous == functionSymbol) break;
      defaultArgument |= previous->hasFriendDefaultArgument();
      defaultTemplateArgument |= previous->hasFriendDefaultTemplateArgument();
    }
    if (defaultArgument)
      binder.error(decl.location(),
                   "a friend declaration specifying a default argument must be "
                   "the only declaration");
    if (defaultTemplateArgument)
      binder.error(decl.location(),
                   "a friend declaration specifying a default template "
                   "argument must be the only declaration");
  }

  if (bindsNameInTargetScope() && canonical->isHidden()) {
    binder.setSpeculativeValue(
        canonical->isHidden(), false,
        [canonical](bool value) { canonical->setHidden(value); });
  }

  if (canonical->isStatic()) functionSymbol->setStatic(true);
  if (canonical->isExtern()) functionSymbol->setExtern(true);
  checkConstantSpecifierAgreement(canonical);
  if (canonical->isConstexpr()) functionSymbol->setConstexpr(true);
  if (canonical->isConsteval()) functionSymbol->setConsteval(true);
  if (canonical->isInline()) functionSymbol->setInline(true);
  if (canonical->isVirtual()) functionSymbol->setVirtual(true);
  if (canonical->isExplicit()) {
    if (!binder.instantiatingSymbol()) functionSymbol->setExplicit(true);
  }
  if (canonical->isOverride()) functionSymbol->setOverride(true);
  if (canonical->isFinal()) functionSymbol->setFinal(true);
  if (canonical->isPure()) functionSymbol->setPure(true);
  if (canonical->isNoReturn()) functionSymbol->setNoReturn(true);
  binder.checkLanguageLinkageRedeclaration(functionSymbol, canonical,
                                           canonical->languageLinkage(),
                                           declaredLanguageLinkage());
  functionSymbol->setLanguageLinkage(canonical->languageLinkage());

  inheritAbiTags(canonical);

  if (functionSymbol->isInline())
    binder.setSpeculativeValue(
        canonical->isInline(), true,
        [canonical](bool value) { canonical->setInline(value); });
  if (functionSymbol->isNoReturn())
    binder.setSpeculativeValue(
        canonical->isNoReturn(), true,
        [canonical](bool value) { canonical->setNoReturn(value); });
  if (functionSymbol->isConstexpr())
    binder.setSpeculativeValue(
        canonical->isConstexpr(), true,
        [canonical](bool value) { canonical->setConstexpr(value); });
  if (functionSymbol->isConsteval())
    binder.setSpeculativeValue(
        canonical->isConsteval(), true,
        [canonical](bool value) { canonical->setConsteval(value); });
  mergeDefaultArguments();
}

auto Binder::DeclareFunction::declarationsInHostScope() const
    -> std::vector<FunctionSymbol*> {
  std::vector<FunctionSymbol*> result;

  for (auto declaration : functionSymbol->canonical()->declarations()) {
    if (declaration == functionSymbol) break;
    if (declaration->hostScope() != functionSymbol->hostScope()) continue;
    if (!declaration->functionParameters()) continue;
    result.push_back(declaration);
  }

  return result;
}

void Binder::DeclareFunction::mergeDefaultArguments() {
  auto parameters = functionSymbol->functionParameters();
  if (!parameters) return;

  auto previousDeclarations = declarationsInHostScope();
  if (previousDeclarations.empty()) return;

  auto previousScope = previousDeclarations.back()->functionParameters();
  if (previousScope == parameters) return;

  auto previousParameters = previousScope->members() | views::parameters;
  auto currentParameters = parameters->members() | views::parameters;

  auto previousIt = previousParameters.begin();
  auto currentIt = currentParameters.begin();

  for (; previousIt != previousParameters.end() &&
         currentIt != currentParameters.end();
       ++previousIt, ++currentIt) {
    auto previous = *previousIt;
    auto current = *currentIt;

    if (!previous->hasDefaultArgument() && !current->hasDefaultArgument())
      continue;
    if (previous->defaultArgument() &&
        previous->defaultArgument() == current->defaultArgument())
      continue;
    if (defaultArgumentOrigin(previous) == defaultArgumentOrigin(current))
      continue;

    if (!current->hasDefaultArgument()) {
      binder.inheritDefaultArgument(current, previous);
      continue;
    }

    if (binder.instantiatingSymbol()) continue;

    if (!previous->hasDefaultArgument()) {
      addDefaultArgument(previous, current);
      continue;
    }

    binder.error(current->location(), "redefinition of default argument");
    binder.note(defaultArgumentOrigin(previous)->location(),
                "previous definition is here");
  }

  if (!binder.instantiatingSymbol())
    propagateDefaultArguments(previousDeclarations);
}

void Binder::DeclareFunction::addDefaultArgument(ParameterSymbol* previous,
                                                 ParameterSymbol* current) {
  if (!mayAddDefaultArguments()) {
    binder.error(current->location(),
                 "a default argument cannot be added in a later declaration "
                 "of a function template");
    return;
  }

  binder.inheritDefaultArgument(previous, current);
}

void Binder::DeclareFunction::propagateDefaultArguments(
    const std::vector<FunctionSymbol*>& declarations) {
  auto parameters = functionSymbol->functionParameters();

  for (auto declaration : declarations)
    binder.copyDefaultArguments(parameters, declaration->functionParameters());
}

auto Binder::DeclareFunction::definesTemplatedClassMemberOutOfClass() const
    -> bool {
  if (!decl.specs.templateHead) return false;
  return is_templated_class(symbol_cast<ClassSymbol>(decl.getScope()));
}

auto Binder::DeclareFunction::mayAddDefaultArguments() const -> bool {
  if (!functionSymbol->canonical()->templateDeclaration()) return true;
  return definesTemplatedClassMemberOutOfClass();
}

void Binder::DeclareFunction::rejectDefaultArguments() {
  if (binder.instantiatingSymbol()) return;

  auto parameters = functionSymbol->functionParameters();
  if (!parameters) return;

  for (auto parameter : parameters->members() | views::parameters) {
    if (!parameter->hasDefaultArgument()) continue;

    binder.error(parameter->location(),
                 "a default argument for a member function of a class template "
                 "must be specified on its declaration in the class");
    return;
  }
}

void Binder::DeclareFunction::checkDefaultArgumentOrder() {
  if (binder.instantiatingSymbol()) return;

  auto parameters = functionSymbol->functionParameters();
  if (!parameters) return;

  bool sawDefaultArgument = false;

  for (auto parameter : parameters->members() | views::parameters) {
    if (parameter->hasDefaultArgument()) {
      sawDefaultArgument = true;
      continue;
    }

    if (!sawDefaultArgument) continue;
    if (parameter->isParameterPack()) continue;

    binder.error(parameter->location(),
                 parameter->name()
                     ? std::format("missing default argument on parameter '{}'",
                                   to_diag_string(parameter->name()))
                     : std::string("missing default argument on parameter"));
    return;
  }
}
}  // namespace cxx
