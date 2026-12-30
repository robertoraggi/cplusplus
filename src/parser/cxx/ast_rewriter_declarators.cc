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
#include <cxx/class_template_deduction.h>
#include <cxx/control.h>
#include <cxx/decl.h>
#include <cxx/decl_specs.h>
#include <cxx/dependent_types.h>
#include <cxx/diagnostics_client.h>
#include <cxx/names.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>

#include <format>
#include <utility>

namespace cxx {
namespace {
[[nodiscard]] auto initializerDeducesDeclaredType(Symbol* variable,
                                                  SpecifierAST* typeSpecifier,
                                                  ScopeSymbol* scope) -> bool {
  if (containsPlaceholderType(variable->type())) return true;
  return ClassTemplateArgumentDeduction::placeholderClassTemplate(
             typeSpecifier, scope) != nullptr;
}

[[nodiscard]] auto initializerCompletesDeclaredType(Symbol* variable,
                                                    SpecifierAST* typeSpecifier,
                                                    ScopeSymbol* scope)
    -> bool {
  if (type_cast<UnboundedArrayType>(variable->type())) return true;
  return initializerDeducesDeclaredType(variable, typeSpecifier, scope);
}

[[nodiscard]] auto instantiatesVariableTemplate(VariableSymbol* pattern,
                                                const Decl& decl) -> bool {
  auto declaredScope = decl.getScope();
  if (!declaredScope || !declaredScope->isClass()) return true;
  return pattern->canonical() != pattern;
}

[[nodiscard]] auto defersSpecializationInitializer(
    TranslationUnit* unit, VariableSymbol* specialization,
    InitDeclaratorAST* pattern, SpecifierAST* typeSpecifier, ScopeSymbol* scope)
    -> bool {
  if (!specialization || !pattern->initializer) return false;
  if (isEnclosedInDependentTemplate(unit, scope,
                                    /*stopAtConcreteSpecialization=*/true))
    return false;
  return !initializerCompletesDeclaredType(specialization, typeSpecifier,
                                           scope);
}
}  // namespace

struct ASTRewriter::CoreDeclaratorVisitor : VisitorBase {
  [[nodiscard]] auto operator()(BitfieldDeclaratorAST* ast)
      -> CoreDeclaratorAST*;

  [[nodiscard]] auto operator()(ParameterPackAST* ast) -> CoreDeclaratorAST*;

  [[nodiscard]] auto operator()(IdDeclaratorAST* ast) -> CoreDeclaratorAST*;

  [[nodiscard]] auto operator()(NestedDeclaratorAST* ast) -> CoreDeclaratorAST*;
};

struct ASTRewriter::DeclaratorChunkVisitor : VisitorBase {
  [[nodiscard]] auto operator()(FunctionDeclaratorChunkAST* ast)
      -> DeclaratorChunkAST*;

  [[nodiscard]] auto operator()(ArrayDeclaratorChunkAST* ast)
      -> DeclaratorChunkAST*;
};

struct ASTRewriter::PtrOperatorVisitor : VisitorBase {
  [[nodiscard]] auto operator()(PointerOperatorAST* ast) -> PtrOperatorAST*;

  [[nodiscard]] auto operator()(ReferenceOperatorAST* ast) -> PtrOperatorAST*;

  [[nodiscard]] auto operator()(PtrToMemberOperatorAST* ast) -> PtrOperatorAST*;

  [[nodiscard]] auto operator()(BlockPointerOperatorAST* ast)
      -> PtrOperatorAST*;
};

struct ASTRewriter::DesignatorVisitor : VisitorBase {
  [[nodiscard]] auto operator()(DotDesignatorAST* ast) -> DesignatorAST*;

  [[nodiscard]] auto operator()(SubscriptDesignatorAST* ast) -> DesignatorAST*;
};

struct ASTRewriter::ExceptionSpecifierVisitor : VisitorBase {
  [[nodiscard]] auto operator()(ThrowExceptionSpecifierAST* ast)
      -> ExceptionSpecifierAST*;

  [[nodiscard]] auto operator()(NoexceptSpecifierAST* ast)
      -> ExceptionSpecifierAST*;
};

auto ASTRewriter::ptrOperator(PtrOperatorAST* ast) -> PtrOperatorAST* {
  if (!ast) return {};
  return visit(PtrOperatorVisitor{*this}, ast);
}

auto ASTRewriter::coreDeclarator(CoreDeclaratorAST* ast) -> CoreDeclaratorAST* {
  if (!ast) return {};
  return visit(CoreDeclaratorVisitor{*this}, ast);
}

auto ASTRewriter::declaratorChunk(DeclaratorChunkAST* ast)
    -> DeclaratorChunkAST* {
  if (!ast) return {};
  return visit(DeclaratorChunkVisitor{*this}, ast);
}

auto ASTRewriter::designator(DesignatorAST* ast) -> DesignatorAST* {
  if (!ast) return {};
  return visit(DesignatorVisitor{*this}, ast);
}

auto ASTRewriter::exceptionSpecifier(ExceptionSpecifierAST* ast)
    -> ExceptionSpecifierAST* {
  if (!ast) return {};
  return visit(ExceptionSpecifierVisitor{*this}, ast);
}

auto ASTRewriter::pendingExceptionSpecifierMark() const -> std::size_t {
  return pendingExceptionSpecifiers_.size();
}

void ASTRewriter::associatePendingExceptionSpecifiers(
    std::size_t mark, FunctionSymbol* function,
    ExceptionSpecifierAST* functionExceptionSpecifier,
    std::function<void()> refreshType) {
  for (auto index = mark; index < pendingExceptionSpecifiers_.size(); ++index) {
    auto& pending = pendingExceptionSpecifiers_[index];
    pending.typeRefreshers.push_back(refreshType);
    if (function && pending.record->instance == functionExceptionSpecifier)
      pendingFunctionExceptionSpecifiers_[function] = index;
  }
}

void ASTRewriter::resolvePendingExceptionSpecifier(std::size_t index) {
  auto& pending = pendingExceptionSpecifiers_[index];
  auto record = pending.record.get();
  if (!record) return;

  auto pattern = ast_cast<NoexceptSpecifierAST>(record->pattern);
  auto instance = ast_cast<NoexceptSpecifierAST>(record->instance);

  if (record->state == PendingInstantiationState::kResolving) {
    error(instance->noexceptLoc,
          "recursive exception specification instantiation");
    record->state = PendingInstantiationState::kRecursionDiagnosed;
    return;
  }

  if (record->state != PendingInstantiationState::kUnresolved) return;

  record->state = PendingInstantiationState::kResolving;

  auto _ = Binder::ScopeGuard{&binder_};
  binder_.setScope(record->parentScope);
  instance->expression = contextuallyConvertedConstantBool(pattern->expression);
  requireConstantExpression(instance->expression, "noexcept-specifier");

  for (auto& refreshType : pending.typeRefreshers) refreshType();

  record->state = PendingInstantiationState::kResolved;
}

void ASTRewriter::completePendingExceptionSpecifiers(std::size_t mark) {
  for (const auto& [function, index] : pendingFunctionExceptionSpecifiers_) {
    if (index < mark) continue;

    auto& pending = pendingExceptionSpecifiers_[index];
    if (pending.record->state != PendingInstantiationState::kUnresolved)
      continue;

    function->setPendingExceptionSpecification(std::move(pending.record));
  }

  for (auto index = mark; index < pendingExceptionSpecifiers_.size(); ++index) {
    resolvePendingExceptionSpecifier(index);
  }
}

auto ASTRewriter::hasPendingExceptionSpecifier(ClassSymbol* classSymbol) const
    -> bool {
  for (const auto& [function, index] : pendingFunctionExceptionSpecifiers_) {
    if (function->parent() != classSymbol) continue;
    auto record = pendingExceptionSpecifiers_[index].record.get();
    if (!record) continue;
    if (record->state == PendingInstantiationState::kUnresolved ||
        record->state == PendingInstantiationState::kResolving)
      return true;
  }
  return false;
}

void ASTRewriter::completePendingExceptionSpecification(
    TranslationUnit* unit, FunctionSymbol* function) {
  if (!function) return;
  Binder{unit}.completeDeferredImplicitExceptionSpecification(function);
  auto pending = function->pendingExceptionSpecification();
  if (!pending) return;

  auto pattern = ast_cast<NoexceptSpecifierAST>(pending->pattern);
  auto instance = ast_cast<NoexceptSpecifierAST>(pending->instance);

  if (pending->state == PendingInstantiationState::kResolving) {
    unit->error(instance->noexceptLoc,
                "recursive exception specification instantiation");
    pending->state = PendingInstantiationState::kRecursionDiagnosed;
    return;
  }

  if (pending->state != PendingInstantiationState::kUnresolved) return;

  pending->state = PendingInstantiationState::kResolving;

  auto patternFunction =
      symbol_cast<FunctionSymbol>(function->instantiationPattern());

  auto rewriter =
      ASTRewriter{unit, pending->parentScope, pending->templateArguments};
  rewriter.depth_ = pending->depth;
  rewriter.inheritEnclosingTemplateArguments(pending->parentScope);
  rewriter.binder_.setInstantiatingSymbol(function);

  auto oldClass = symbol_cast<ClassSymbol>(patternFunction->parent());
  auto newClass = symbol_cast<ClassSymbol>(function->parent());

  while (oldClass && newClass) {
    auto oldParent = symbol_cast<ClassSymbol>(oldClass->parent());
    auto newParent = symbol_cast<ClassSymbol>(newClass->parent());
    if (!oldParent || !newParent) break;
    oldClass = oldParent;
    newClass = newParent;
  }

  if (oldClass && newClass && oldClass != newClass)
    rewriter.remapScopeMembers(oldClass, newClass);

  auto oldParameters = patternFunction->functionParameters();
  auto newParameters = function->functionParameters();
  if (oldParameters && newParameters)
    rewriter.remapFunctionParameters(oldParameters, newParameters);

  instance->expression =
      rewriter.contextuallyConvertedBool(pattern->expression);
  const bool isNoexcept = exceptionSpecifierIsNoexcept(unit, instance);
  setFunctionNoexcept(unit->control(), function, isNoexcept);

  pending->state = PendingInstantiationState::kResolved;
}

auto ASTRewriter::requiresClause(RequiresClauseAST* ast) -> RequiresClauseAST* {
  if (!ast) return {};

  auto copy = RequiresClauseAST::create(arena());

  copy->requiresLoc = ast->requiresLoc;

  copy->expression = ast->expression;

  return copy;
}

auto ASTRewriter::parameterDeclarationClause(ParameterDeclarationClauseAST* ast)
    -> ParameterDeclarationClauseAST* {
  if (!ast) return {};

  auto copy = ParameterDeclarationClauseAST::create(arena());

  binder().bind(copy);

  if (auto parameters = ast->functionParametersSymbol) {
    copy->functionParametersSymbol->setCvQualifiers(parameters->cvQualifiers());
    copy->functionParametersSymbol->setDeclaresImplicitObjectMemberFunction(
        parameters->declaresImplicitObjectMemberFunction());
  }

  auto _ = Binder::ScopeGuard(&binder_);

  binder().setScope(copy->functionParametersSymbol);

  ListAppender<ParameterDeclarationAST> append{arena(),
                                               copy->parameterDeclarationList};

  for (auto node : ListView{ast->parameterDeclarationList}) {
    if (shouldStopSubstitution()) break;
    parameterDeclaration(node, append);
  }

  copy->commaLoc = ast->commaLoc;
  copy->ellipsisLoc = ast->ellipsisLoc;
  copy->isVariadic = ast->isVariadic;

  return copy;
}

void ASTRewriter::parameterDeclaration(
    ParameterDeclarationAST* ast,
    ListAppender<ParameterDeclarationAST>& append) {
  if (auto pack = expandedFunctionParameterPack(ast)) {
    auto elements =
        control()->newParameterPackSymbol(binder().scope(), SourceLocation{});
    forEachPackElement(
        ast, ast->firstSourceLocation(),
        [&] {
          auto value = ast_cast<ParameterDeclarationAST>(declaration(ast));
          if (!value) return;
          append(value);
          if (value->symbol) elements->addElement(value->symbol);
        },
        pack);
    if (ast->symbol) declarationPacks_[ast->symbol] = elements;
    return;
  }

  auto value = ast_cast<ParameterDeclarationAST>(declaration(ast));
  append(value);
  if (value) addSymbolRemap(ast->symbol, value->symbol);
}

auto ASTRewriter::trailingReturnType(TrailingReturnTypeAST* ast)
    -> TrailingReturnTypeAST* {
  if (!ast) return {};

  auto copy = TrailingReturnTypeAST::create(arena());

  copy->minusGreaterLoc = ast->minusGreaterLoc;
  copy->typeId = typeId(ast->typeId);

  return copy;
}

struct ASTRewriter::ConstantValueVisitor {
  ASTRewriter& rewrite;

  [[nodiscard]] auto copy(const ConstValue& value) const -> ConstValue {
    return cloneValue(value,
                      [this](ConstValue& value) { std::visit(*this, value); });
  }

  [[nodiscard]] auto templateParameterObject(VariableSymbol* object) const
      -> Symbol* {
    auto value = copy(*object->constValue());
    if (equivalent_values(value, *object->constValue())) return object;
    return rewrite.unit_->control()->getTemplateParameterObject(object->type(),
                                                                value);
  }

  [[nodiscard]] auto addressSymbol(Symbol* symbol) const -> Symbol* {
    auto mapped = rewrite.remapSymbol(symbol);
    if (mapped != symbol) return mapped;
    auto temporary = symbol_cast<VariableSymbol>(symbol);
    if (temporary && temporary->isTemplateParameterObject())
      return templateParameterObject(temporary);
    if (!temporary || !temporary->lifetimeExtendingDeclaration()) return symbol;
    auto owner = temporary->lifetimeExtendingDeclaration();
    auto mappedOwner = rewrite.remapSymbol(owner);
    if (owner == mappedOwner) return symbol;
    auto parent =
        symbol_cast<ScopeSymbol>(rewrite.remapSymbol(temporary->parent()));
    auto result = rewrite.unit_->control()->newVariableSymbol(
        parent, temporary->location());
    result->setName(temporary->name());
    result->setType(temporary->type());
    result->setConstexpr(temporary->isConstexpr());
    result->setStatic(temporary->isStatic());
    result->setThreadLocalKind(temporary->threadLocalKind());
    result->setLifetimeExtendingDeclaration(mappedOwner);
    rewrite.addSymbolRemap(symbol, result);
    if (temporary->constValue())
      result->setConstValue(copy(*temporary->constValue()));
    return result;
  }

  void operator()(std::shared_ptr<ConstAddress>& address) const {
    if (!address) return;
    address->setSymbol(addressSymbol(address->symbol()));
    address->setRoot(addressSymbol(address->root()));
    auto path = address->subobjectPath();
    for (auto& element : path)
      if (auto symbol = std::get_if<Symbol*>(&element))
        *symbol = rewrite.remapSymbol(*symbol);
    address->setSubobjectPath(std::move(path));
  }

  void operator()(std::shared_ptr<Meta>& meta) const {
    if (!meta) return;
    if (auto symbol = std::get_if<const Symbol*>(&meta->value))
      *symbol = rewrite.remapSymbol(const_cast<Symbol*>(*symbol));
    else if (auto parameter = std::get_if<Meta::Parameter>(&meta->value))
      parameter->function = symbol_cast<FunctionSymbol>(rewrite.remapSymbol(
          const_cast<FunctionSymbol*>(parameter->function)));
  }

  void operator()(auto&) const {}
};

auto ASTRewriter::remappedConstant(const ConstValue* value)
    -> const ConstValue* {
  if (!value) return nullptr;
  if (!hasObjectIdentity(*value) &&
      !std::holds_alternative<std::shared_ptr<ConstAddress>>(*value) &&
      !std::holds_alternative<std::shared_ptr<Meta>>(*value))
    return value;
  return arena()->make<ConstValue>(ConstantValueVisitor{*this}.copy(*value));
}

auto ASTRewriter::inheritConstantInitializer(Symbol* pattern,
                                             ExpressionAST* initializer)
    -> ExpressionAST* {
  ExpressionAST* patternInitializer = nullptr;
  if (auto variable = symbol_cast<VariableSymbol>(pattern))
    patternInitializer = variable->initializer();
  else if (auto field = symbol_cast<FieldSymbol>(pattern);
           field && field->isStatic())
    patternInitializer = field->initializer();
  auto constant = ast_cast<ConstExpressionAST>(patternInitializer);
  if (!constant || !constant->constValue) return initializer;
  if (!is_prvalue(constant) || constant->isDeferredImmediateInvocation)
    return initializer;
  if (constant->evaluationKind !=
      ConstantEvaluationKind::kManifestlyConstantEvaluated)
    return initializer;
  auto value = ConstantValueVisitor{*this}.copy(*constant->constValue);
  return ConstExpressionAST::create(
      arena(), initializer, arena()->make<ConstValue>(std::move(value)), false,
      constant->evaluationKind, binder_.scope(), constant->valueCategory,
      constant->type);
}

auto ASTRewriter::initDeclarator(InitDeclaratorAST* ast,
                                 const DeclSpecs& declSpecs,
                                 PlaceholderReplacement& listReplacement)
    -> InitDeclaratorAST* {
  if (!ast) return {};

  auto copy = InitDeclaratorAST::create(arena());

  auto patternFunction = symbol_cast<FunctionSymbol>(ast->symbol);
  auto functionTemplateHead = rewriteMemberTemplateHead(patternFunction);

  const auto pendingExceptionSpecifierMark =
      this->pendingExceptionSpecifierMark();
  copy->declarator = declarator(ast->declarator);
  if (ast->symbol && isDependent(unit_, ast->symbol->type()))
    checkDeclaratorType(unit_, copy->declarator, declSpecs);

  if (shouldStopSubstitution()) return nullptr;

  auto decl = Decl{declSpecs, copy->declarator};
  if (functionTemplateHead) decl.specs.templateHead = functionTemplateHead;

  if (!patternFunction && !decl.specs.isTypedef &&
      !getFunctionPrototype(copy->declarator)) {
    auto type = getDeclaratorType(unit_, copy->declarator, decl.specs.type());
    if (type_cast<FunctionType>(type))
      binder_.error(decl.location(),
                    std::format("a declaration that is not written as a "
                                "function cannot acquire the function type "
                                "'{}' from a template argument",
                                to_diag_string(type)));
  }

  copy->requiresClause = requiresClause(ast->requiresClause);
  decl.trailingRequiresClause = copy->requiresClause;

  const auto addSymbolToParentScope =
      binder().instantiatingSymbol() != ast->symbol;

  const auto declaresClassMember =
      binder_.scope()->isClass() && !symbol_cast<VariableSymbol>(ast->symbol);

  VariableSymbol* specialization = nullptr;

  if (declaresClassMember) {
    auto symbol = binder_.declareMemberSymbol(copy->declarator, decl,
                                              addSymbolToParentScope);
    copy->symbol = symbol;

    auto newField = symbol_cast<FieldSymbol>(symbol);
    auto oldField = symbol_cast<FieldSymbol>(ast->symbol);
    if (newField && oldField) {
      if (oldField->isNoUniqueAddress()) newField->setNoUniqueAddress(true);
      if (!oldField->isStatic() && isDependent(unit_, oldField->type()))
        binder_.checkNonStaticDataMemberType(newField->type(), decl.location());
    }
  } else {
    if (auto declId = decl.declaratorId; declId) {
      if (decl.specs.isTypedef) {
        auto typedefSymbol = binder_.declareTypedef(copy->declarator, decl);
        copy->symbol = typedefSymbol;
      } else if (getFunctionPrototype(copy->declarator)) {
        auto functionSymbol = binder_.declareFunction(copy->declarator, decl,
                                                      addSymbolToParentScope);
        if (auto templateHead = decl.specs.templateHead)
          binder_.setTemplateHead(functionSymbol, templateHead);
        copy->symbol = functionSymbol;
      } else {
        auto variableSymbol = binder_.declareVariable(copy->declarator, decl,
                                                      addSymbolToParentScope);
        binder_.declareVariableTemplate(variableSymbol, decl.declaratorId,
                                        decl.specs.templateHead);
        copy->symbol = variableSymbol;

        auto templateVariable = symbol_cast<VariableSymbol>(ast->symbol);
        if (!addSymbolToParentScope &&
            instantiatesVariableTemplate(templateVariable, decl)) {
          declareVariableSpecialization(templateVariable->canonical(),
                                        variableSymbol);
          specialization = variableSymbol;
        }
      }
    }
  }

  auto function = symbol_cast<FunctionSymbol>(copy->symbol);
  if (function && functionTemplateHead)
    binder_.setTemplateHead(function, functionTemplateHead);
  auto functionExceptionSpecifier =
      static_cast<ExceptionSpecifierAST*>(nullptr);
  if (auto prototype = getFunctionPrototype(copy->declarator))
    functionExceptionSpecifier = prototype->exceptionSpecifier;

  associatePendingExceptionSpecifiers(
      pendingExceptionSpecifierMark, function, functionExceptionSpecifier,
      [this, copy, baseType = declSpecs.type()] {
        auto type = getDeclaratorType(unit_, copy->declarator, baseType);
        if (copy->symbol) copy->symbol->setType(type);
      });

  if (auto fieldSymbol = symbol_cast<FieldSymbol>(copy->symbol);
      fieldSymbol && classBodyDepth_ > 0) {
    auto patternField = symbol_cast<FieldSymbol>(ast->symbol);
    const auto hasInitializer =
        ast->initializer || (patternField && patternField->hasInitializer());

    if (!fieldSymbol->isStatic()) {
      addSymbolRemap(ast->symbol, copy->symbol);

      if (hasInitializer) {
        if (initializerCompletesDeclaredType(
                fieldSymbol, declSpecs.typeSpecifier(), binder_.scope())) {
          pendingFieldInitializers_.push_back({ast, copy, binder_.scope()});
        } else {
          fieldSymbol->setPendingInitializer(
              pendingInstantiationOf(ast, copy, binder_.scope()));
        }
      }

      return copy;
    }

    const auto canDeferInitializer =
        hasInitializer &&
        !initializerDeducesDeclaredType(fieldSymbol, declSpecs.typeSpecifier(),
                                        binder_.scope()) &&
        !isEnclosedInDependentTemplate(unit_, binder_.scope(),
                                       /*stopAtConcreteSpecialization=*/true);

    if (canDeferInitializer) {
      addSymbolRemap(ast->symbol, copy->symbol);
      fieldSymbol->setPendingInitializer(
          pendingInstantiationOf(ast, copy, binder_.scope()));
      return copy;
    }
  }

  addSymbolRemap(ast->symbol, copy->symbol);

  auto scopeGuard = Binder::ScopeGuard{&binder_};
  if (auto scope = decl.getScope()) binder_.setScope(scope);

  if (defersSpecializationInitializer(unit_, specialization, ast,
                                      declSpecs.typeSpecifier(),
                                      binder_.scope())) {
    specialization->setPendingInitializer(
        pendingInstantiationOf(ast, copy, binder_.scope()));
    binder_.recordVariableDefinition(specialization);
    return copy;
  }

  TranslationUnit::ImmediateFunctionContextScope constantInitializer{
      unit_, declSpecs.isConstexpr || declSpecs.isConstinit};

  {
    TranslationUnit::DeferredInitializerScope deferredInitializer{unit_,
                                                                  copy->symbol};
    Binder::InitializerGuard initializerGuard{&binder_, copy->symbol};
    copy->initializer = expression(ast->initializer);
  }

  auto initializer = inheritConstantInitializer(ast->symbol, copy->initializer);

  if (auto fieldSymbol = symbol_cast<FieldSymbol>(copy->symbol)) {
    if (initializer) fieldSymbol->setInitializer(initializer);
    if (fieldSymbol->isStatic())
      typeChecker().check_init_declarator(copy, declSpecs.typeSpecifier(),
                                          &listReplacement);
    else if (copy->initializer)
      typeChecker().check_field_initializer(fieldSymbol);
  } else if (auto variableSymbol = symbol_cast<VariableSymbol>(copy->symbol)) {
    if (initializer) variableSymbol->setInitializer(initializer);
    if (!rewritingForRangeDeclaration_)
      typeChecker().check_init_declarator(copy, declSpecs.typeSpecifier(),
                                          &listReplacement);
    binder_.recordVariableDefinition(variableSymbol);
  }

  return copy;
}

void ASTRewriter::declareVariableSpecialization(VariableSymbol* primary,
                                                VariableSymbol* instance) {
  auto declared = symbol_cast<VariableSymbol>(
      primary->findSpecialization(unit_, templateArguments()));
  if (!declared) {
    primary->addSpecialization(unit_, templateArguments(), instance);
    return;
  }
  instance->restoreSpecializationInfo(primary,
                                      declared->templateSpecializationIndex());
  (void)binder_.mergeVariableRedeclaration(declared, instance);
}

void ASTRewriter::completePendingFieldInitializers(std::size_t mark) {
  if (pendingFieldInitializers_.size() <= mark) return;

  std::vector<PendingFieldInitializer> pending{
      pendingFieldInitializers_.begin() + mark,
      pendingFieldInitializers_.end()};

  pendingFieldInitializers_.resize(mark);

  auto savedScope = binder_.scope();

  for (const auto& entry : pending) {
    binder_.setScope(entry.scope);
    auto fieldSymbol = symbol_cast<FieldSymbol>(entry.instance->symbol);
    {
      TranslationUnit::DeferredInitializerScope deferredInitializer{
          unit_, fieldSymbol};
      Binder::InitializerGuard initializerGuard{&binder_, fieldSymbol};
      entry.instance->initializer = expression(entry.pattern->initializer);
    }

    if (!fieldSymbol || !entry.instance->initializer) continue;

    fieldSymbol->setInitializer(entry.instance->initializer);

    auto typeChecker = TypeChecker{unit_};
    typeChecker.setScope(entry.scope);
    typeChecker.check_field_initializer(fieldSymbol);
  }

  binder_.setScope(savedScope);
}

auto ASTRewriter::declarator(DeclaratorAST* ast) -> DeclaratorAST* {
  if (!ast) return {};

  auto copy = DeclaratorAST::create(arena());

  copy->ptrOpList = rewriteList(ast->ptrOpList, &ASTRewriter::ptrOperator);

  std::vector<DeferredAccessCheck> declaratorIdAccessChecks;
  auto enclosingAccessChecks =
      std::exchange(deferredAccessChecks_, &declaratorIdAccessChecks);
  copy->coreDeclarator = coreDeclarator(ast->coreDeclarator);
  deferredAccessChecks_ = enclosingAccessChecks;

  auto scopeGuard = Binder::ScopeGuard{&binder_};
  auto decl = Decl{DeclSpecs{unit_}, copy};
  if (auto scope = decl.getScope()) binder_.setScope(scope);
  checkDeferredAccess(unit_, binder_.scope(), declaratorIdAccessChecks);

  copy->declaratorChunkList =
      rewriteList(ast->declaratorChunkList, &ASTRewriter::declaratorChunk);

  return copy;
}

auto ASTRewriter::PtrOperatorVisitor::operator()(PointerOperatorAST* ast)
    -> PtrOperatorAST* {
  auto copy = PointerOperatorAST::create(arena());

  copy->starLoc = ast->starLoc;

  copy->attributeList = rewrite.attributeSpecifierList(ast->attributeList);

  copy->cvQualifierList =
      rewrite.rewriteList(ast->cvQualifierList, &ASTRewriter::specifier);

  return copy;
}

auto ASTRewriter::PtrOperatorVisitor::operator()(ReferenceOperatorAST* ast)
    -> PtrOperatorAST* {
  auto copy = ReferenceOperatorAST::create(arena());

  copy->refLoc = ast->refLoc;
  copy->restrictLoc = ast->restrictLoc;

  copy->attributeList = rewrite.attributeSpecifierList(ast->attributeList);

  copy->refOp = ast->refOp;
  copy->isRestrict = ast->isRestrict;

  return copy;
}

auto ASTRewriter::PtrOperatorVisitor::operator()(PtrToMemberOperatorAST* ast)
    -> PtrOperatorAST* {
  auto copy = PtrToMemberOperatorAST::create(arena());

  copy->nestedNameSpecifier =
      rewrite.memberPointerClass(ast->nestedNameSpecifier);
  copy->starLoc = ast->starLoc;

  copy->attributeList = rewrite.attributeSpecifierList(ast->attributeList);

  copy->cvQualifierList =
      rewrite.rewriteList(ast->cvQualifierList, &ASTRewriter::specifier);

  return copy;
}

auto ASTRewriter::PtrOperatorVisitor::operator()(BlockPointerOperatorAST* ast)
    -> PtrOperatorAST* {
  auto copy = BlockPointerOperatorAST::create(arena());

  copy->caretLoc = ast->caretLoc;

  copy->attributeList = rewrite.attributeSpecifierList(ast->attributeList);

  copy->cvQualifierList =
      rewrite.rewriteList(ast->cvQualifierList, &ASTRewriter::specifier);

  return copy;
}

auto ASTRewriter::CoreDeclaratorVisitor::operator()(BitfieldDeclaratorAST* ast)
    -> CoreDeclaratorAST* {
  auto copy = BitfieldDeclaratorAST::create(arena());

  copy->unqualifiedId =
      ast_cast<NameIdAST>(rewrite.unqualifiedId(ast->unqualifiedId));
  copy->attributeList = rewrite.attributeSpecifierList(ast->attributeList);
  copy->colonLoc = ast->colonLoc;
  copy->sizeExpression = rewrite.constantValueExpression(ast->sizeExpression);
  copy->trailingAttributeList =
      rewrite.attributeSpecifierList(ast->trailingAttributeList);

  return copy;
}

auto ASTRewriter::CoreDeclaratorVisitor::operator()(ParameterPackAST* ast)
    -> CoreDeclaratorAST* {
  auto copy = ParameterPackAST::create(arena());

  copy->ellipsisLoc = ast->ellipsisLoc;
  copy->coreDeclarator = rewrite.coreDeclarator(ast->coreDeclarator);

  return copy;
}

auto ASTRewriter::CoreDeclaratorVisitor::operator()(IdDeclaratorAST* ast)
    -> CoreDeclaratorAST* {
  auto copy = IdDeclaratorAST::create(arena());

  copy->nestedNameSpecifier =
      rewrite.nestedNameSpecifier(ast->nestedNameSpecifier);
  copy->templateLoc = ast->templateLoc;
  copy->unqualifiedId = rewrite.unqualifiedId(ast->unqualifiedId);

  copy->attributeList = rewrite.attributeSpecifierList(ast->attributeList);

  copy->isTemplateIntroduced = ast->isTemplateIntroduced;

  return copy;
}

auto ASTRewriter::CoreDeclaratorVisitor::operator()(NestedDeclaratorAST* ast)
    -> CoreDeclaratorAST* {
  auto copy = NestedDeclaratorAST::create(arena());

  copy->lparenLoc = ast->lparenLoc;
  copy->declarator = rewrite.declarator(ast->declarator);
  copy->rparenLoc = ast->rparenLoc;

  return copy;
}

auto ASTRewriter::DeclaratorChunkVisitor::operator()(
    FunctionDeclaratorChunkAST* ast) -> DeclaratorChunkAST* {
  auto copy = FunctionDeclaratorChunkAST::create(arena());

  copy->lparenLoc = ast->lparenLoc;
  copy->parameterDeclarationClause =
      rewrite.parameterDeclarationClause(ast->parameterDeclarationClause);
  copy->rparenLoc = ast->rparenLoc;

  if (rewrite.shouldStopSubstitution()) return copy;

  auto _ = Binder::ScopeGuard{binder()};

  if (copy->parameterDeclarationClause) {
    binder()->setScope(
        copy->parameterDeclarationClause->functionParametersSymbol);
  }

  copy->cvQualifierList =
      rewrite.rewriteList(ast->cvQualifierList, &ASTRewriter::specifier);

  copy->refLoc = ast->refLoc;
  copy->exceptionSpecifier =
      rewrite.exceptionSpecifier(ast->exceptionSpecifier);
  copy->refOp = ast->refOp;

  copy->attributeList = rewrite.attributeSpecifierList(ast->attributeList);

  copy->trailingReturnType =
      rewrite.trailingReturnType(ast->trailingReturnType);
  copy->isFinal = ast->isFinal;
  copy->isOverride = ast->isOverride;
  copy->isPure = ast->isPure;

  return copy;
}

auto ASTRewriter::DeclaratorChunkVisitor::operator()(
    ArrayDeclaratorChunkAST* ast) -> DeclaratorChunkAST* {
  auto copy = ArrayDeclaratorChunkAST::create(arena());

  copy->lbracketLoc = ast->lbracketLoc;

  copy->typeQualifierList =
      rewrite.rewriteList(ast->typeQualifierList, &ASTRewriter::specifier);

  {
    TranslationUnit::DeferredInitializerScope bound{
        translationUnit(), TranslationUnit::DeferredInitializer::kArrayBound};
    copy->expression = rewrite.expression(ast->expression);
  }
  copy->evaluationScope = binder()->scope();
  copy->rbracketLoc = ast->rbracketLoc;

  copy->attributeList = rewrite.attributeSpecifierList(ast->attributeList);

  if (isDependent(translationUnit(), ast->expression))
    checkArrayBound(translationUnit(), copy);

  return copy;
}

auto ASTRewriter::DesignatorVisitor::operator()(DotDesignatorAST* ast)
    -> DesignatorAST* {
  auto copy = DotDesignatorAST::create(arena());

  copy->dotLoc = ast->dotLoc;
  copy->identifierLoc = ast->identifierLoc;
  copy->identifier = ast->identifier;

  return copy;
}

auto ASTRewriter::DesignatorVisitor::operator()(SubscriptDesignatorAST* ast)
    -> DesignatorAST* {
  auto copy = SubscriptDesignatorAST::create(arena());

  copy->lbracketLoc = ast->lbracketLoc;
  copy->expression = rewrite.constantExpression(ast->expression);
  copy->ellipsisLoc = ast->ellipsisLoc;
  copy->upperExpression = rewrite.constantExpression(ast->upperExpression);
  copy->rbracketLoc = ast->rbracketLoc;

  return copy;
}

auto ASTRewriter::ExceptionSpecifierVisitor::operator()(
    ThrowExceptionSpecifierAST* ast) -> ExceptionSpecifierAST* {
  auto copy = ThrowExceptionSpecifierAST::create(arena());

  copy->throwLoc = ast->throwLoc;
  copy->lparenLoc = ast->lparenLoc;
  copy->rparenLoc = ast->rparenLoc;

  return copy;
}

auto ASTRewriter::ExceptionSpecifierVisitor::operator()(
    NoexceptSpecifierAST* ast) -> ExceptionSpecifierAST* {
  auto copy = NoexceptSpecifierAST::create(arena());

  copy->noexceptLoc = ast->noexceptLoc;
  copy->lparenLoc = ast->lparenLoc;
  copy->rparenLoc = ast->rparenLoc;

  auto defersEvaluation = false;
  if (ast->expression && rewrite.restrictedToDeclarations_) {
    defersEvaluation = rewrite.classBodyDepth_ > 0;
    if (!defersEvaluation &&
        rewrite.instantiatingFunctionTemplateSpecialization_) {
      auto prototype = declared_function_prototype(
          symbol_cast<FunctionSymbol>(binder()->instantiatingSymbol()));
      defersEvaluation = prototype && prototype->exceptionSpecifier == ast;
    }
  }

  if (defersEvaluation) {
    rewrite.pendingExceptionSpecifiers_.push_back(
        {rewrite.pendingInstantiationOf(ast, copy, binder()->scope())});
  } else {
    copy->expression =
        rewrite.contextuallyConvertedConstantBool(ast->expression);
    rewrite.requireConstantExpression(copy->expression, "noexcept-specifier");
  }

  return copy;
}
}  // namespace cxx
