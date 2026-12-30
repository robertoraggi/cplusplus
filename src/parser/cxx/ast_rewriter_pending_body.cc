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
#include <cxx/ast_rewriter.h>
#include <cxx/ast_visitor.h>
#include <cxx/control.h>
#include <cxx/decl.h>
#include <cxx/dependent_types.h>
#include <cxx/diagnostics_client.h>
#include <cxx/function_body.h>
#include <cxx/function_body_warnings.h>
#include <cxx/lambda_captures.h>
#include <cxx/names.h>
#include <cxx/overload_resolution.h>
#include <cxx/symbols.h>
#include <cxx/template_argument_deduction.h>
#include <cxx/template_equivalence.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/types.h>
#include <cxx/views/symbols.h>

#include <algorithm>
#include <format>
#include <iterator>
#include <optional>

namespace cxx {

void ASTRewriter::remapScopeMembers(ScopeSymbol* oldScope,
                                    ScopeSymbol* newScope) {
  if (!oldScope || !newScope || oldScope == newScope) return;

  if (auto oldClass = symbol_cast<ClassSymbol>(oldScope)) {
    oldScope = oldClass->resolvedDefinition();
  }
  if (auto newClass = symbol_cast<ClassSymbol>(newScope)) {
    newScope = newClass->resolvedDefinition();
  }
  if (oldScope == newScope) return;

  addSymbolRemap(oldScope, newScope);

  for (auto member : newScope->members()) remapInstantiatedMember(member);
}

void ASTRewriter::remapInstantiationPatterns(Symbol* instance) {
  for (auto pattern = instance->instantiationPattern(); pattern;
       pattern = pattern->instantiationPattern()) {
    addSymbolRemap(pattern, instance);
  }
}

void ASTRewriter::remapInstantiatedMember(Symbol* member) {
  for (auto function : views::declared_functions(member))
    remapInstantiationPatterns(function);

  if (auto overloadSet = symbol_cast<OverloadSetSymbol>(member)) {
    for (auto usingDeclaration : overloadSet->usingDeclarations())
      remapInstantiatedMember(usingDeclaration);
  }

  auto pattern = member->instantiationPattern();
  if (!pattern) return;

  remapInstantiationPatterns(member);

  if (auto usingDeclaration = symbol_cast<UsingDeclarationSymbol>(member)) {
    if (auto patternUsing = symbol_cast<UsingDeclarationSymbol>(pattern))
      addSymbolRemap(patternUsing->target(), usingDeclaration->target());
    return;
  }

  if (auto parameters = template_parameters_of(member)) {
    for (auto parameter : parameters->members()) {
      remapInstantiationPatterns(parameter);
      if (auto argument = default_template_argument(parameter))
        remapInstantiationPatterns(argument->symbol);
    }
  }

  if (!member->isClass() && !member->isEnumOrScopedEnum()) return;

  remapScopeMembers(pattern->asScopeSymbol(), member->asScopeSymbol());
}

void ASTRewriter::remapInitCapture(
    LambdaCaptureAST* pattern, std::span<LambdaCaptureAST* const> instances) {
  auto variable = init_capture_variable(pattern);
  if (!variable) return;

  if (!is_pack_capture(pattern) ||
      (instances.size() == 1 && is_pack_capture(instances.front()))) {
    if (instances.empty()) return;
    if (auto instance = init_capture_variable(instances.front()))
      addSymbolRemap(variable, instance);
    return;
  }

  auto pack = control()->newParameterPackSymbol(binder_.scope(), {});
  for (auto instance : instances) {
    if (auto element = init_capture_variable(instance))
      pack->addElement(element);
  }
  declarationPacks_[variable] = pack;
}

void ASTRewriter::remapEnclosingClassPatterns(ScopeSymbol* scope) {
  if (!scope) return;
  auto instanceClass = symbol_cast<ClassSymbol>(scope);
  if (!instanceClass) instanceClass = scope->enclosingClass();
  if (!instanceClass) return;
  remapEnclosingClasses(instanceClass->instantiationTemplate(), instanceClass);
}

void ASTRewriter::remapEnclosingClasses(ClassSymbol* patternClass,
                                        ClassSymbol* instanceClass) {
  if (!patternClass || !instanceClass || patternClass == instanceClass) return;
  auto enclosingInstance = instanceClass->enclosingClass();
  remapEnclosingClasses(patternClass->enclosingClass(), enclosingInstance);
  std::pmr::vector<ScopeSymbol*> enclosingScopes{control()->scratchMemory()};
  for (auto scope = instanceClass->parent();
       scope && scope != enclosingInstance; scope = scope->parent()) {
    if (scope->isBlock() || scope->isFunction())
      enclosingScopes.push_back(scope);
  }
  for (auto it = enclosingScopes.rbegin(); it != enclosingScopes.rend(); ++it) {
    auto scope = *it;
    if (auto block = symbol_cast<BlockSymbol>(scope)) {
      if (auto patternBlock =
              symbol_cast<BlockSymbol>(block->instantiationPattern()))
        remapScopeMembers(patternBlock, block);
    } else if (auto fn = symbol_cast<FunctionSymbol>(scope)) {
      auto patternFn = symbol_cast<FunctionSymbol>(fn->instantiationPattern());
      if (!patternFn) patternFn = fn->primaryTemplateSymbol();
      if (patternFn && patternFn != fn) {
        remapFunctionParameters(patternFn->functionParameters(),
                                fn->functionParameters());
      }
    }
  }
  remapScopeMembers(patternClass, instanceClass);
}

template <typename S>
auto ASTRewriter::remappedMemberTemplate(ClassSymbol* instanceClass, S* pattern,
                                         const Identifier* name) -> S* {
  auto patternTemplate = pattern;
  if (pattern->isSpecialization()) {
    patternTemplate = pattern->primaryTemplateSymbol();
  }

  if (patternTemplate) {
    auto remapped = symbol_cast<S>(remapSymbol(patternTemplate));
    if (remapped && remapped != patternTemplate &&
        remapped->parent() == instanceClass && remapped->isTemplatePattern()) {
      return remapped;
    }
  }

  if constexpr (std::is_same_v<S, FunctionSymbol>) {
    return views::find_function(instanceClass->find(name),
                                &FunctionSymbol::isTemplatePattern);
  } else {
    for (auto variable : instanceClass->find(name) | views::variables) {
      if (variable->isTemplatePattern()) return variable;
    }
    return nullptr;
  }
}

struct ASTRewriter::MemberTemplateInstantiation {
  ASTRewriter& rewrite;
  SimpleTemplateIdAST* templateId;
  CallExpressionAST* call;
  SourceLocation location;

  [[nodiscard]] auto explicitTemplateArguments() const
      -> List<TemplateArgumentAST*>* {
    if (!templateId) return nullptr;
    return templateId->templateArgumentList;
  }

  [[nodiscard]] auto calledSpecialization(FunctionSymbol* instanceTemplate)
      -> FunctionSymbol* {
    TemplateArgumentDeduction deduction{rewrite.unit_};
    auto deduced = deduction.deduce(instanceTemplate, call->expressionList,
                                    explicitTemplateArguments());
    if (!deduced.has_value()) return nullptr;

    return symbol_cast<FunctionSymbol>(ASTRewriter::instantiate(
        rewrite.unit_, *deduced, instanceTemplate, location,
        /*sfinaeContext=*/false, /*argsComplete=*/true,
        /*declarationOnly=*/true));
  }

  [[nodiscard]] auto addressedSpecialization(FunctionSymbol* instanceTemplate,
                                             FunctionSymbol* pattern)
      -> FunctionSymbol* {
    auto targetType = type_cast<FunctionType>(pattern->type());
    if (!targetType) return nullptr;
    TemplateArgumentDeduction deduction{rewrite.unit_};
    auto deduced = deduction.deduceFromTargetType(instanceTemplate, targetType);
    if (!deduced) return nullptr;
    return symbol_cast<FunctionSymbol>(
        ASTRewriter::instantiate(rewrite.unit_, *deduced, instanceTemplate,
                                 location, false, true, true));
  }

  template <typename S>
  [[nodiscard]] auto writtenSpecialization(S* instanceTemplate) -> S* {
    if (!templateId) return nullptr;
    return symbol_cast<S>(ASTRewriter::instantiate(
        rewrite.unit_, templateId->templateArgumentList, instanceTemplate,
        location, /*sfinaeContext=*/false, /*argsComplete=*/false,
        /*declarationOnly=*/std::is_same_v<S, FunctionSymbol>));
  }

  template <typename S>
  [[nodiscard]] auto specializationOf(S* instanceTemplate, S* pattern) -> S* {
    if constexpr (std::is_same_v<S, FunctionSymbol>) {
      if (call) return calledSpecialization(instanceTemplate);
      if (!templateId)
        return addressedSpecialization(instanceTemplate, pattern);
    }
    return writtenSpecialization(instanceTemplate);
  }

  template <typename S>
  [[nodiscard]] auto instantiated(S* pattern) -> Symbol* {
    if (!pattern->isTemplatePattern() && !pattern->isSpecialization())
      return nullptr;

    auto patternClass = symbol_cast<ClassSymbol>(pattern->parent());
    if (!patternClass) return nullptr;

    auto instanceClass =
        symbol_cast<ClassSymbol>(rewrite.remapSymbol(patternClass));
    if (!instanceClass || instanceClass == patternClass) return nullptr;

    auto instanceTemplate = rewrite.remappedMemberTemplate(
        instanceClass, pattern, name_cast<Identifier>(pattern->name()));
    if (!instanceTemplate) return nullptr;
    if (!pattern->isSpecialization()) return instanceTemplate;

    if (auto specialization = specializationOf(instanceTemplate, pattern))
      return specialization;
    return instanceTemplate;
  }

  [[nodiscard]] auto operator()(FunctionSymbol* pattern) -> Symbol* {
    return instantiated(pattern);
  }

  [[nodiscard]] auto operator()(VariableSymbol* pattern) -> Symbol* {
    return instantiated(pattern);
  }

  [[nodiscard]] auto operator()(Symbol*) -> Symbol* { return nullptr; }
};

auto ASTRewriter::instantiatedMemberTemplateFor(Symbol* pattern,
                                                SimpleTemplateIdAST* templateId,
                                                CallExpressionAST* call,
                                                SourceLocation location)
    -> Symbol* {
  if (!pattern) return nullptr;
  return visit(MemberTemplateInstantiation{*this, templateId, call, location},
               pattern);
}

void ASTRewriter::remapFunctionParameters(
    FunctionParametersSymbol* patternParameters,
    FunctionParametersSymbol* instanceParameters) {
  for (auto pattern : views::members(patternParameters) | views::parameters) {
    std::vector<ParameterSymbol*> matches;
    for (auto instance :
         views::members(instanceParameters) | views::parameters) {
      for (auto origin = static_cast<Symbol*>(instance); origin;
           origin = origin->instantiationPattern()) {
        if (origin != pattern) continue;
        matches.push_back(instance);
        break;
      }
    }
    if (!pattern->isParameterPack() ||
        (matches.size() == 1 && matches.front()->isParameterPack())) {
      if (!matches.empty()) addSymbolRemap(pattern, matches.front());
      continue;
    }
    auto pack =
        control()->newParameterPackSymbol(instanceParameters, SourceLocation{});
    for (auto parameter : matches) pack->addElement(parameter);
    declarationPacks_[pattern] = pack;
  }
}

void ASTRewriter::checkMemInitializers(FunctionSymbol* function,
                                       FunctionBodyAST* body) {
  OutsideImmediateContextScope outsideImmediateContext{unit_};

  TypeChecker check{unit_};
  check.setScope(function);
  check.setReportErrors(unit_->config().checkTypes);
  auto hasDependentInitializer = [&] {
    for (auto memInit : ListView{ctor_initializers(body)}) {
      if (auto paren = ast_cast<ParenMemInitializerAST>(memInit)) {
        for (auto expression : ListView{paren->expressionList})
          if (isDependent(unit_, expression)) return true;
      } else if (auto braced = ast_cast<BracedMemInitializerAST>(memInit)) {
        if (braced->bracedInitList &&
            isDependent(unit_, braced->bracedInitList))
          return true;
      }
    }
    return false;
  };
  if (isEnclosedInDependentTemplate(unit_, function, true) ||
      hasDependentInitializer()) {
    check.bind_template_parameter_base_initializers(body);
  } else {
    check.check_mem_initializers(body);
  }
}

auto ASTRewriter::completePendingBodyFor(TranslationUnit* unit,
                                         FunctionSymbol* function,
                                         bool captureBodyErrors)
    -> std::vector<Diagnostic> {
  if (!unit || !function) return {};
  attachPatternDefinition(unit, function);
  if (!function->hasPendingBody()) return {};
  auto rewriter = ASTRewriter{unit, unit->globalScope(), {}};
  return rewriter.completePendingBody(function, captureBodyErrors);
}

void ASTRewriter::requirePotentiallyInvokedDestructors(
    TranslationUnit* unit, FunctionSymbol* function) {
  if (!unit || !function) return;
  if (!function->isDestructor() && !function->isConstructor()) return;
  if (!unit->isOdrUseContext()) return;

  auto classSymbol = symbol_cast<ClassSymbol>(function->parent());
  if (!classSymbol) return;
  classSymbol = classSymbol->resolvedDefinition();

  if (function->delegatingConstructor()) {
    requireDestructorOfType(unit, classSymbol->type());
    return;
  }

  for (auto baseClass : classSymbol->baseClasses()) {
    if (baseClass->isVirtual()) continue;
    if (auto base = baseClass->symbol())
      requireDestructorOfType(unit, base->type());
  }

  if (auto layout = classSymbol->layout();
      layout && !classSymbol->isAbstract()) {
    for (auto virtualBase : layout->virtualBases())
      requireDestructorOfType(unit, virtualBase->type());
  }

  for (auto field : classSymbol->members() | views::non_static_fields) {
    if (is_anonymous_union_member(field)) continue;
    requireDestructorOfType(unit, field->type());
  }
}

void ASTRewriter::requireCompleteDefinitionTypes(TranslationUnit* unit,
                                                 FunctionSymbol* function) {
  if (!unit || !function || function->isDeleted()) return;
  auto functionType = type_cast<FunctionType>(function->type());
  if (!functionType) return;
  requireCompleteDefinitionType(unit, "return", functionType->returnType(),
                                function->location(), "a function definition");
  auto parameters = function->functionParameters();
  if (!parameters) return;
  for (auto parameter : parameters->members() | views::parameters)
    requireCompleteDefinitionType(unit, "parameter", parameter->type(),
                                  parameter->location(),
                                  "a function definition");
}

void ASTRewriter::requireCompleteDefinitionTypes(TranslationUnit* unit,
                                                 BlockLiteralSymbol* block) {
  if (!unit || !block) return;
  auto parameters = block->functionParameters();
  if (!parameters) return;
  for (auto parameter : parameters->members() | views::parameters)
    requireCompleteDefinitionType(unit, "parameter", parameter->type(),
                                  parameter->location(), "a block literal");
}

void ASTRewriter::requireCompleteDefinitionType(
    TranslationUnit* unit, std::string_view role, const Type* type,
    SourceLocation location, std::string_view definitionKind) {
  if (!unit->config().checkTypes) return;
  if (!unqualified_cast<ClassType>(type)) return;
  TypeTraits traits{unit};
  std::string_view problem;
  if (!traits.require_complete_class(type))
    problem = "incomplete";
  else if (traits.is_abstract(type))
    problem = "abstract";
  else
    return;
  unit->error(location,
              std::format("{} type '{}' of {} is {}", role,
                          to_diag_string(type), definitionKind, problem));
}

void ASTRewriter::requireDestructorOfType(TranslationUnit* unit,
                                          const Type* type) {
  if (!unit || !type) return;
  if (!unit->isOdrUseContext()) return;

  TypeTraits traits{unit};
  auto objectType = traits.remove_cv(traits.remove_all_extents(type));
  auto classType = unqualified_cast<ClassType>(objectType);
  if (!classType || !classType->symbol()) return;

  if (!ensureCompleteClass(unit, classType->symbol())) return;

  auto classSymbol = classType->symbol()->resolvedDefinition();
  requireFunctionDefinition(unit, classSymbol->destructor());
}

void ASTRewriter::requireConstructorInitializers(TranslationUnit* unit,
                                                 FunctionSymbol* constructor) {
  if (constructor->hasPendingBody()) return;
  auto declaration = constructor->declaration();
  if (!declaration || unit->isFunctionBodyUnparsed(declaration) ||
      !body_statement(declaration->functionBody))
    return;
  for (auto initializer : ListView{ctor_initializers(constructor)})
    requireDefinitionsNamedBy(unit, initializer);
  if (constructor->delegatingConstructor()) return;
  auto variant = constructor->completeObjectVariant();
  if (!variant && constructor->canonical())
    variant = constructor->canonical()->completeObjectVariant();
  if (!variant) return;
  auto owner = symbol_cast<ClassSymbol>(constructor->parent());
  if (owner) owner = owner->resolvedDefinition();
  for (auto initializer : ListView{ctor_initializers(variant)}) {
    if (initializer->symbol == owner) continue;
    requireDefinitionsNamedBy(unit, initializer);
  }
}

void ASTRewriter::requireExplicitInstantiationMembers(TranslationUnit* unit,
                                                      ClassSymbol* instance,
                                                      SourceLocation location) {
  if (!unit || !instance) return;

  unit->addExplicitInstantiationDefinition(instance);

  auto classDefinition = instance->resolvedDefinition();

  for (auto function :
       views::members(classDefinition) | views::member_functions)
    requireExplicitInstantiationMember(unit, function, location);

  for (auto constructor : classDefinition->constructors())
    requireExplicitInstantiationMember(unit, constructor, location);

  for (auto member : views::members(classDefinition) | views::static_fields) {
    if (!hasInstantiableDefinition(member)) continue;
    requireExplicitInstantiationMember(unit, member);
  }

  for (auto member : views::members(classDefinition)) {
    auto memberClass = symbol_cast<ClassSymbol>(member);
    if (!memberClass || memberClass->isTemplatePattern()) continue;
    if (!ensureCompleteClass(unit, memberClass)) continue;
    requireExplicitInstantiationMembers(unit, memberClass, location);
  }
}

void ASTRewriter::requireExplicitInstantiationMember(TranslationUnit* unit,
                                                     FunctionSymbol* function,
                                                     SourceLocation location) {
  if (function->isExcludedFromExplicitInstantiation()) return;
  if (function->isTemplatePattern()) return;
  if (function->isExplicitlySpecialized()) return;
  if (!unit->typeTraits().is_user_provided(function)) return;
  auto definition = function->resolvedDefinition();
  attachPatternDefinition(unit, definition);
  if (!definition->isDefined() && !definition->hasPendingBody()) return;
  requireFunctionDefinition(unit, function, location);
  unit->addExplicitInstantiationDefinition(function);
}

auto ASTRewriter::hasInstantiableDefinition(FieldSymbol* member) -> bool {
  if (Binder::declaresVariableDefinition(member)) return true;
  return out_of_class_definition_of(member) != nullptr;
}

void ASTRewriter::requireExplicitInstantiationMember(TranslationUnit* unit,
                                                     FieldSymbol* member) {
  if (member->isExcludedFromExplicitInstantiation()) return;
  if (auto definition = member->definition();
      definition && definition->isExplicitSpecialization())
    return;
  unit->addExplicitInstantiationDefinition(member);
  requireFieldDefinition(unit, member);
}

void ASTRewriter::requireFunctionDefinition(TranslationUnit* unit,
                                            FunctionSymbol* function,
                                            SourceLocation location,
                                            FunctionSymbol* caller) {
  if (!unit || !function) return;
  if (!unit->isOdrUseContext()) return;
  if (!unit->requiresDefinitions() &&
      !unit->typeTraits().is_implicitly_defined_when_odr_used(function))
    return;

  TranslationUnit::DiscardedStatementScope definition{unit, false};
  auto& required = unit->requiredDefinitions();
  const auto outstanding = required.size();
  required.push_back({function, location, caller});
  if (unit->isExaminingRequiredDefinitions()) return;

  unit->setExaminingRequiredDefinitions(true);
  while (required.size() > outstanding) {
    const auto next = required.back();
    required.pop_back();
    const auto examined = required.size();
    requireDefinitionsNeededBy(unit, next.function, next.location, next.caller);
    std::reverse(required.begin() + examined, required.end());
  }
  unit->setExaminingRequiredDefinitions(false);
}

void ASTRewriter::completeConstexprBodyOf(TranslationUnit* unit,
                                          FunctionSymbol* function) {
  if (!function->isConstexpr()) return;
  const auto wasExamining = unit->isExaminingRequiredDefinitions();
  unit->setExaminingRequiredDefinitions(false);
  (void)completePendingBodyFor(unit, function);
  unit->setExaminingRequiredDefinitions(wasExamining);
}

void ASTRewriter::requireDefinitionsNeededBy(TranslationUnit* unit,
                                             FunctionSymbol* function,
                                             SourceLocation location,
                                             FunctionSymbol* caller) {
  auto canonical = function->canonical();
  auto definition = canonical->resolvedDefinition();
  const auto alreadyRequired = function->isDefinitionRequired() &&
                               canonical->isDefinitionRequired() &&
                               definition->isDefinitionRequired();
  function->setDefinitionRequired(true);
  canonical->setDefinitionRequired(true);
  definition->setDefinitionRequired(true);
  unit->addPendingBodyCompletion(definition, location, caller);
  if (alreadyRequired) return;
  completePendingExceptionSpecification(unit, definition);
  completeConstexprBodyOf(unit, definition);
  if (!definition->hasPendingBody()) {
    auto rewriter = ASTRewriter{unit, unit->globalScope(), {}};
    rewriter.binder_.synthesizeDefaultedMemberBody(definition);
  }
  requireFunctionDefinition(unit, definition->inheritedConstructor());
  if (definition->isDefaulted())
    if (auto declaration = definition->declaration())
      requireDefinitionsNamedBy(unit, declaration->functionBody);

  if (definition->isDefined())
    requirePotentiallyInvokedDestructors(unit, definition);

  if (auto deleting = definition->deletingDtorVariant())
    requireDefinitionsNamedBy(unit, deleting->declaration());

  if (definition->isConstructor())
    requireConstructorInitializers(unit, definition);
}

namespace {

struct RequireNamedDefinitions final : ASTVisitor {
  TranslationUnit* unit;

  explicit RequireNamedDefinitions(TranslationUnit* unit) : unit(unit) {}

  auto preVisit(AST* ast) -> bool override {
    auto expression = ast_cast<ExpressionAST>(ast);
    if (expression && is_prvalue(expression))
      ASTRewriter::requireDestructorOfType(unit, expression->type);
    return true;
  }

  template <typename Initializer>
  void visitInitializers(Initializer* ast, const InitializerInfo& info) {
    if (!info.arguments) {
      ASTVisitor::visit(ast);
      return;
    }
    for (auto node : ListView{*info.arguments}) accept(node);
  }

  void requireEntity(Symbol* symbol) {
    ASTRewriter::requireFunctionDefinition(unit,
                                           symbol_cast<FunctionSymbol>(symbol));
    ASTRewriter::requireFieldDefinition(unit, symbol_cast<FieldSymbol>(symbol));
    ASTRewriter::requireVariableValue(unit,
                                      symbol_cast<VariableSymbol>(symbol));
  }

  void visit(ParenMemInitializerAST* ast) override {
    requireEntity(ast->constructor);
    accept(ast->initialization.expression);
    ASTVisitor::visit(ast);
  }

  void visit(BracedMemInitializerAST* ast) override {
    requireEntity(ast->constructor);
    accept(ast->initialization.expression);
    ASTVisitor::visit(ast);
  }

  void visit(BracedInitListAST* ast) override {
    if (auto element = ast->implicitElement) accept(element->initializer());
    visitInitializers(ast, ast->initialization);
  }

  void visit(ParenInitializerAST* ast) override {
    visitInitializers(ast, ast->initialization);
  }

  void visit(IdExpressionAST* ast) override {
    requireEntity(ast->symbol);
    ASTVisitor::visit(ast);
  }

  void visit(MemberExpressionAST* ast) override {
    requireEntity(ast->symbol);
    ASTVisitor::visit(ast);
  }

  void visit(SpliceMemberExpressionAST* ast) override {
    requireEntity(ast->symbol);
    ASTVisitor::visit(ast);
  }

  void visit(CallExpressionAST* ast) override {
    requireEntity(ast->constructorSymbol);
    ASTVisitor::visit(ast);
  }

  void visit(TypeConstructionAST* ast) override {
    requireEntity(ast->constructorSymbol);
    ASTVisitor::visit(ast);
  }

  void visit(BracedTypeConstructionAST* ast) override {
    requireEntity(ast->constructorSymbol);
    accept(ast->initialization.expression);
    ASTVisitor::visit(ast);
  }

  void visit(DesignatedInitializerClauseAST* ast) override {
    requireEntity(ast->constructorSymbol);
    ASTVisitor::visit(ast);
  }

  void visit(LambdaExpressionAST* ast) override {
    requireEntity(ast->constructorSymbol);
    ASTVisitor::visit(ast);
  }

  void visit(TypeExceptionDeclarationAST* ast) override {
    if (ast->symbol) requireEntity(ast->symbol->constructor());
    if (ast->exceptionObject) accept(ast->exceptionObject->initializer());
    ASTVisitor::visit(ast);
  }

  void visit(NewExpressionAST* ast) override {
    requireEntity(ast->symbol);
    requireEntity(ast->constructorSymbol);
    requireEntity(ast->deallocationFunction);
    ASTVisitor::visit(ast);
  }

  void visit(DeleteExpressionAST* ast) override {
    requireEntity(ast->symbol);
    ASTVisitor::visit(ast);
  }

  void visit(SubscriptExpressionAST* ast) override {
    requireEntity(ast->symbol);
    ASTVisitor::visit(ast);
  }

  void visit(UnaryExpressionAST* ast) override {
    requireEntity(ast->symbol);
    ASTVisitor::visit(ast);
  }

  void visit(PostIncrExpressionAST* ast) override {
    requireEntity(ast->symbol);
    ASTVisitor::visit(ast);
  }

  void visit(BinaryExpressionAST* ast) override {
    requireEntity(ast->symbol);
    ASTVisitor::visit(ast);
  }

  void visit(AssignmentExpressionAST* ast) override {
    requireEntity(ast->symbol);
    ASTVisitor::visit(ast);
  }

  void visit(CompoundAssignmentExpressionAST* ast) override {
    requireEntity(ast->symbol);
    ASTVisitor::visit(ast);
  }

  void visit(ImplicitCastExpressionAST* ast) override {
    requireEntity(ast->conversionFunction);
    if (ast->castKind ==
        ImplicitCastKind::kTemporaryMaterializationConversion) {
      ASTRewriter::requireDestructorOfType(unit, ast->type);
    }
    ASTVisitor::visit(ast);
  }

  void visit(SizeofExpressionAST*) override {}
  void visit(AlignofExpressionAST*) override {}
  void visit(NoexceptExpressionAST*) override {}
  void visit(ReflectExpressionAST*) override {}
  void visit(DecltypeSpecifierAST*) override {}
  void visit(RequiresClauseAST*) override {}
  void visit(RequiresExpressionAST*) override {}

  void visit(TypeidExpressionAST* ast) override {
    if (unit->typeTraits().is_polymorphic_glvalue(ast->expression))
      accept(ast->expression);
  }
};

}  // namespace

void ASTRewriter::requireDefinitionsNamedBy(TranslationUnit* unit, AST* ast) {
  if (!unit || !ast) return;
  if (!unit->isOdrUseContext()) return;
  RequireNamedDefinitions{unit}.accept(ast);
}

void ASTRewriter::requireFieldDefinition(TranslationUnit* unit,
                                         FieldSymbol* field) {
  if (!unit || !field || !field->isStatic()) return;
  if (!unit->requiresDefinitions()) return;
  if (is_declared_specialization(unit, field)) return;
  requireFieldInitializer(unit, field);
  if (field->isDefinitionRequired()) return;
  field->setDefinitionRequired(true);

  auto enclosingClass = symbol_cast<ClassSymbol>(field->parent());
  if (!enclosingClass) return;
  unit->reopenMemberInstantiation(enclosingClass->resolvedDefinition());
}

void ASTRewriter::requireFieldInitializer(TranslationUnit* unit,
                                          FieldSymbol* field) {
  if (!unit || !field || !field->hasPendingInitializer()) return;

  auto pending = field->pendingInitializer();
  auto pattern = ast_cast<InitDeclaratorAST>(pending->pattern);
  auto instance = ast_cast<InitDeclaratorAST>(pending->instance);
  auto templateArguments = std::move(pending->templateArguments);
  auto parentScope = pending->parentScope;
  auto depth = pending->depth;
  field->clearPendingInitializer();

  if (!pattern || !instance) return;

  if (!pattern->initializer)
    requireFieldInitializer(unit, symbol_cast<FieldSymbol>(pattern->symbol));
  if (!pattern->initializer) return;

  OutsideImmediateContextScope outsideImmediateContext{unit};
  TranslationUnit::TemplatedContextScope templatedContext{unit, false};

  auto rewriter = ASTRewriter{unit, parentScope, std::move(templateArguments)};
  rewriter.depth_ = depth;
  rewriter.inheritEnclosingTemplateArguments(field->parent());

  if (pattern->symbol) {
    auto patternClass = symbol_cast<ClassSymbol>(pattern->symbol->parent());
    auto instanceClass = symbol_cast<ClassSymbol>(field->parent());
    if (patternClass && instanceClass) {
      rewriter.remapEnclosingClasses(patternClass, instanceClass);
    }
    rewriter.addSymbolRemap(pattern->symbol, field);
  }

  {
    TranslationUnit::DeferredInitializerScope deferredInitializer{unit, field};
    Binder::InitializerGuard initializerGuard{&rewriter.binder_, field};
    instance->initializer = rewriter.instantiateSeparately(
        pattern->initializer, field, "initializer");
  }
  if (!instance->initializer) return;

  field->setInitializer(rewriter.inheritConstantInitializer(
      pattern->symbol, instance->initializer));

  if (field->isStatic()) {
    rewriter.typeChecker().check_init_declarator(instance, nullptr);
  } else {
    rewriter.typeChecker().check_field_initializer(field);
  }
}

void ASTRewriter::requireVariableInitializer(TranslationUnit* unit,
                                             VariableSymbol* variable,
                                             SourceLocation location) {
  if (!unit || !variable) return;
  variable = variable->canonical()->resolvedDefinition();
  if (!variable->hasPendingInitializer()) return;

  auto pending = variable->pendingInitializer();
  auto pattern = ast_cast<InitDeclaratorAST>(pending->pattern);
  auto instance = ast_cast<InitDeclaratorAST>(pending->instance);
  auto templateArguments = std::move(pending->templateArguments);
  auto parentScope = pending->parentScope;
  auto depth = pending->depth;
  variable->clearPendingInitializer();

  if (!pattern || !instance || !pattern->initializer) return;

  OutsideImmediateContextScope outsideImmediateContext{unit};
  TranslationUnit::TemplatedContextScope templatedContext{unit, false};
  TranslationUnit::PotentiallyEvaluatedScope evaluated{unit, true};
  TranslationUnit::DiscardedStatementScope discarded{unit, false};
  TranslationUnit::ImmediateFunctionContextScope constantInitializer{
      unit, variable->isConstexpr() || variable->isConstinit()};

  auto client = unit->reportingDiagnosticsClient();
  const auto errorsBefore = client ? client->errorCount() : 0;

  auto rewriter = ASTRewriter{unit, parentScope, std::move(templateArguments)};
  rewriter.depth_ = depth;
  rewriter.inheritEnclosingTemplateArguments(parentScope);
  rewriter.remapEnclosingClassPatterns(parentScope);
  rewriter.addSymbolRemap(pattern->symbol, variable);

  {
    TranslationUnit::DeferredInitializerScope deferredInitializer{unit,
                                                                  variable};
    Binder::InitializerGuard initializerGuard{&rewriter.binder_, variable};
    instance->initializer = rewriter.instantiateSeparately(
        pattern->initializer, variable, "initializer");
  }
  if (instance->initializer) {
    variable->setInitializer(rewriter.inheritConstantInitializer(
        pattern->symbol, instance->initializer));
    rewriter.typeChecker().check_init_declarator(instance, nullptr);
  }

  if (location && client && client->errorCount() > errorsBefore) {
    if (auto primary = variable->primaryTemplateSymbol()) {
      if (auto spec = specialization_entry_of(primary, variable)) {
        noteInstantiationRequestedHere(unit, primary, spec->arguments,
                                       location);
      }
    }
  }
}

void ASTRewriter::requireVariableValue(TranslationUnit* unit,
                                       VariableSymbol* variable,
                                       SourceLocation location) {
  if (!unit || !variable) return;
  if (!unit->requiresDefinitions()) return;
  if (is_declared_specialization(unit, variable)) return;
  attachPatternDefinition(unit, variable);
  requireVariableInitializer(unit, variable, location);
}

auto ASTRewriter::patternDefaultArgument(TranslationUnit* unit,
                                         ParameterDeclarationAST* pattern)
    -> ExpressionAST* {
  if (!pattern) return nullptr;
  if (pattern->expression) return pattern->expression;
  return requireDefaultArgument(unit,
                                symbol_cast<ParameterSymbol>(pattern->symbol));
}

auto ASTRewriter::declaresDefaultArgument(ParameterDeclarationAST* pattern)
    -> bool {
  if (pattern->expression) return true;
  auto parameter = symbol_cast<ParameterSymbol>(pattern->symbol);
  return parameter && parameter->hasDefaultArgument();
}

auto ASTRewriter::requireDefaultArgument(TranslationUnit* unit,
                                         ParameterSymbol* parameter)
    -> ExpressionAST* {
  if (!unit || !parameter) return nullptr;
  if (auto expression = parameter->defaultArgument()) return expression;

  if (auto source = parameter->defaultArgumentSource()) {
    parameter->setDefaultArgument(requireDefaultArgument(unit, source));
    parameter->setImmediateEscalatingDefaultArgument(
        source->hasImmediateEscalatingDefaultArgument());
    parameter->setIllFormedDefaultArgument(
        source->hasIllFormedDefaultArgument());
    return parameter->defaultArgument();
  }

  auto pending = parameter->pendingDefaultArgument();
  if (!pending) return nullptr;

  auto pattern = ast_cast<ParameterDeclarationAST>(pending->pattern);
  auto instance = ast_cast<ParameterDeclarationAST>(pending->instance);
  auto templateArguments = std::move(pending->templateArguments);
  auto parentScope = pending->parentScope;
  auto depth = pending->depth;
  parameter->clearPendingDefaultArgument();

  auto defaultArgument = patternDefaultArgument(unit, pattern);
  if (!defaultArgument || !instance) return nullptr;

  OutsideImmediateContextScope outsideImmediateContext{unit};
  TranslationUnit::TemplatedContextScope templatedContext{unit, false};

  auto rewriter = ASTRewriter{unit, parentScope, std::move(templateArguments)};
  rewriter.depth_ = depth;
  rewriter.inheritEnclosingTemplateArguments(parameter->parent());

  if (pattern->symbol) {
    rewriter.remapScopeMembers(pattern->symbol->enclosingClass(),
                               parameter->enclosingClass());
  }

  TranslationUnit::DeferredInitializerScope deferredInitializer{unit,
                                                                parameter};
  Binder::InitializerGuard initializerGuard{&rewriter.binder_, parameter};
  instance->expression = rewriter.instantiateSeparately(
      defaultArgument, parameter, "default argument");
  if (!instance->expression) return nullptr;

  parameter->setDefaultArgument(instance->expression);
  rewriter.binder_.checkDefaultArgument(parameter);
  return instance->expression;
}

namespace {
[[nodiscard]] auto parameterDeclarations(FunctionDeclaratorChunkAST* prototype)
    -> List<ParameterDeclarationAST*>* {
  if (!prototype || !prototype->parameterDeclarationClause) return nullptr;
  return prototype->parameterDeclarationClause->parameterDeclarationList;
}
}  // namespace

void ASTRewriter::inheritTemplateDefaultArguments(
    TranslationUnit* unit, FunctionSymbol* primary,
    std::span<const TemplateArgument> templateArguments,
    FunctionDeclaratorChunkAST* specialization) {
  auto templateDecl = template_declaration_of(primary);
  if (!templateDecl) return;

  auto patterns = parameterDeclarations(declared_function_prototype(primary));
  auto instances = parameterDeclarations(specialization);

  for (; patterns && instances;
       patterns = patterns->next, instances = instances->next) {
    auto pattern = patterns->value;
    auto instance = instances->value;
    auto parameter = symbol_cast<ParameterSymbol>(instance->symbol);
    if (!parameter || parameter->hasDefaultArgument()) continue;
    if (!declaresDefaultArgument(pattern)) continue;

    parameter->setPendingDefaultArgument(std::make_unique<PendingInstantiation>(
        PendingInstantiation{.pattern = pattern,
                             .instance = instance,
                             .templateArguments = {templateArguments.begin(),
                                                   templateArguments.end()},
                             .parentScope = primary->parent(),
                             .depth = templateDecl->depth}));
  }
}

auto ASTRewriter::instantiateSeparately(ExpressionAST* pattern, Symbol* owner,
                                        std::string_view construct)
    -> ExpressionAST* {
  auto diagnosticsClient = unit_->diagnosticsClient();
  const auto errorsBefore = diagnosticsClient->errorCount();

  TranslationUnit::NestedTemplateInstantiation nesting{unit_};
  if (nesting.exceedsMaximumDepth()) {
    unit_->report(
        diagnosticsClient, owner->location(), Severity::Fatal,
        std::format("recursive template instantiation exceeded maximum depth "
                    "of {} while instantiating the {} of '{}'",
                    TranslationUnit::kMaxTemplateInstantiationDepth, construct,
                    to_diag_string(owner->name())));
    return nullptr;
  }

  auto instance = expression(pattern);
  if (instance) return instance;
  if (diagnosticsClient->errorCount() != errorsBefore) return nullptr;

  unit_->error(owner->location(),
               std::format("cannot instantiate the {} of '{}'", construct,
                           to_diag_string(owner->name())));
  return nullptr;
}

void ASTRewriter::completeDeducedReturnType(TranslationUnit* unit,
                                            Symbol* symbol) {
  auto function = symbol_cast<FunctionSymbol>(symbol);
  if (!function || !function->hasPendingBody()) return;
  if (!unit->typeTraits().has_undeduced_placeholder_type(function)) return;

  (void)completePendingBodyFor(unit, function);
}

auto ASTRewriter::completedSymbolType(TranslationUnit* unit, Symbol* symbol)
    -> const Type* {
  if (!symbol) return nullptr;
  if (auto field = symbol_cast<FieldSymbol>(symbol);
      field && field->isStatic()) {
    if (type_cast<UnboundedArrayType>(field->type()))
      instantiateStaticDataMemberDefinition(unit, field);
    if (auto definition = field->definition()) return definition->type();
  }
  completeDeducedReturnType(unit, symbol);
  if (auto function = symbol_cast<FunctionSymbol>(symbol))
    completePendingExceptionSpecification(unit, function);
  return symbol->type();
}

auto ASTRewriter::completePendingBody(FunctionSymbol* func,
                                      bool captureBodyErrors)
    -> std::vector<Diagnostic> {
  if (!func || !func->hasPendingBody()) return {};
  if (func->isExplicitlySpecialized()) return {};

  auto pending = func->pendingBody();

  if (unit_->isFunctionBodyUnparsed(
          ast_cast<FunctionDefinitionAST>(pending->pattern))) {
    unit_->addPendingBodyCompletion(func);
    return {};
  }

  TimeTrace::Scope trace{unit_->timeTrace(), "Function body", func};
  if (auto trace = unit_->timeTrace()) trace->count(TimeTrace::kFunctionBodies);
  TranslationUnit::TemplateInstantiationScope instantiationScope{
      unit_, unit_->pendingBodyCompletionRequest(func).depth};
  const auto errorsBefore = unit_->diagnosticsClient()->errorCount();

  const bool deferDiagnostics =
      !captureBodyErrors && unit_->diagnosticsClient()->isSfinae();

  std::optional<CapturingDiagnosticsScope> capture;
  if (captureBodyErrors || deferDiagnostics) capture.emplace(unit_);

  auto finish =
      [&](std::vector<Diagnostic> bodyErrors = {}) -> std::vector<Diagnostic> {
    if (capture.has_value()) {
      capture->finish();
      auto captured = capture->takeDiagnostics();
      bodyErrors.insert(bodyErrors.end(),
                        std::make_move_iterator(captured.begin()),
                        std::make_move_iterator(captured.end()));
    }

    if (captureBodyErrors) return bodyErrors;

    const auto reported = reportOutsideImmediateContext(unit_, bodyErrors);
    if (!func->primaryTemplateSymbol() &&
        (reported || unit_->diagnosticsClient()->errorCount() != errorsBefore))
      notePendingBodyInstantiation(unit_, func);
    return {};
  };

  auto newAst = func->declaration();
  if (!newAst) {
    auto originalDef = ast_cast<FunctionDefinitionAST>(pending->pattern);
    auto classArguments = std::move(pending->templateArguments);
    auto parentScope = pending->parentScope;
    auto depth = pending->depth;
    func->clearPendingBody();

    if (!originalDef || !originalDef->symbol) return finish();

    auto rewriter = ASTRewriter{unit_, parentScope, std::move(classArguments)};
    rewriter.depth_ = depth;
    rewriter.inheritEnclosingTemplateArguments(func->parent());
    rewriter.binder_.setInstantiatingSymbol(originalDef->symbol);

    auto patternClass = symbol_cast<ClassSymbol>(originalDef->symbol->parent());
    auto instanceClass = symbol_cast<ClassSymbol>(func->parent());
    if (patternClass && instanceClass) {
      rewriter.remapEnclosingClasses(patternClass, instanceClass);
    }

    auto patternTemplateDecl = originalDef->symbol->templateDeclaration();
    rewriter.setInstantiatingFunctionTemplateSpecialization(
        func->isSpecialization());
    rewriter.functionInstanceToDefine_ = func;
    auto rewrittenDecl = patternTemplateDecl
                             ? rewriter.declaration(patternTemplateDecl)
                             : rewriter.declaration(originalDef);

    auto copy = ast_cast<FunctionDefinitionAST>(rewrittenDecl);
    if (!copy) {
      if (auto rewrittenTemplateDecl =
              ast_cast<TemplateDeclarationAST>(rewrittenDecl)) {
        copy =
            ast_cast<FunctionDefinitionAST>(rewrittenTemplateDecl->declaration);
      }
    }

    if (!func->declaration() && copy) func->setDeclaration(copy);

    const auto instantiatesATemplate =
        TemplateEquivalence{unit_}.ownFunctionTemplateHead(
            symbol_cast<ClassSymbol>(originalDef->symbol->parent()),
            patternTemplateDecl);

    if (instantiatesATemplate) return finish();

    requireCompleteDefinitionTypes(unit_, func);
    requirePotentiallyInvokedDestructors(unit_, func);

    return finish(rewriter.takeBodyErrors());
  }

  auto templateArguments = std::move(pending->templateArguments);
  auto parentScope = pending->parentScope;
  auto depth = pending->depth;
  auto originalDef = ast_cast<FunctionDefinitionAST>(pending->pattern);
  func->clearPendingBody();
  if (newAst->symbol) func = newAst->symbol;

  auto rewriter = ASTRewriter{unit_, parentScope, templateArguments};
  rewriter.depth_ = depth;
  rewriter.inheritEnclosingTemplateArguments(func->parent());
  rewriter.binder_.setInstantiatingSymbol(func);

  if (auto oldFunc = symbol_cast<FunctionSymbol>(originalDef->symbol)) {
    rewriter.remapEnclosingClasses(oldFunc->enclosingClass(),
                                   func->enclosingClass());

    if (auto oldParams = oldFunc->functionParameters()) {
      if (auto newParams = func->functionParameters()) {
        rewriter.remapFunctionParameters(oldParams, newParams);
      }
    }
  }

  auto functionDeclarator = getFunctionPrototype(newAst->declarator);
  if (!functionDeclarator) {
    rewriter.binder_.setScope(func);
  } else if (auto params = functionDeclarator->parameterDeclarationClause) {
    rewriter.binder_.setScope(params->functionParametersSymbol);
  } else {
    rewriter.binder_.setScope(func);
  }

  newAst->functionBody = rewriter.functionBody(originalDef->functionBody);
  func->setDefined(true);

  auto bodyErrors = rewriter.takeBodyErrors();

  rewriter.binder_.synthesizeCompleteObjectCtor(func);

  if (ast_cast<DefaultFunctionBodyAST>(newAst->functionBody)) {
    rewriter.binder_.synthesizeDefaultedMemberBody(func);
  } else if (auto statement = body_statement(newAst->functionBody)) {
    rewriter.checkMemInitializers(func, newAst->functionBody);
    rewriter.binder_.resolveDeferredCaptures(func, statement);
  }

  requireCompleteDefinitionTypes(unit_, func);
  requirePotentiallyInvokedDestructors(unit_, func);

  if (bodyErrors.empty() && !deferDiagnostics) {
    if (!rewriter.binder_.inTemplate())
      checkReturnPathWarnings(unit_, func, newAst->functionBody);
  }

  return finish(std::move(bodyErrors));
}
}  // namespace cxx
