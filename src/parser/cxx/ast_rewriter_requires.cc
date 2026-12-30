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
#include <cxx/control.h>
#include <cxx/decl.h>
#include <cxx/dependent_types.h>
#include <cxx/names.h>
#include <cxx/substitution.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/types.h>

#include <algorithm>

namespace cxx {

namespace {

class ConstraintOperation {
 public:
  [[nodiscard]] static auto of(TokenKind op)
      -> std::optional<ConstraintOperation> {
    if (op == TokenKind::T_AMP_AMP) return ConstraintOperation{true};
    if (op == TokenKind::T_BAR_BAR) return ConstraintOperation{false};
    return std::nullopt;
  }

  [[nodiscard]] auto determined() const -> bool {
    return satisfied_ == !conjunction_;
  }

  void add(std::optional<bool> operand) {
    if (operand == !conjunction_)
      satisfied_ = operand;
    else if (!operand)
      satisfied_ = std::nullopt;
  }

  [[nodiscard]] auto satisfied() const -> std::optional<bool> {
    return satisfied_;
  }

 private:
  explicit ConstraintOperation(bool conjunction)
      : conjunction_(conjunction), satisfied_(conjunction) {}

  bool conjunction_;
  std::optional<bool> satisfied_;
};

struct NamedFunctionParameters final : ASTVisitor {
  std::vector<ParameterSymbol*> parameters;
  std::vector<Symbol*> declared;

  void visit(ParameterDeclarationAST* ast) override {
    declared.push_back(ast->symbol);
    ASTVisitor::visit(ast);
  }

  void add(Symbol* symbol) {
    auto parameter = symbol_cast<ParameterSymbol>(symbol);
    if (!parameter || std::ranges::contains(declared, parameter)) return;
    if (std::ranges::contains(parameters, parameter)) return;
    parameters.push_back(parameter);
  }

  void visit(IdExpressionAST* ast) override {
    add(ast->symbol);
    ASTVisitor::visit(ast);
  }

  void visit(SizeofPackExpressionAST* ast) override { add(ast->symbol); }
};

}  // namespace

ASTRewriter::ImmediateContextGuard::ImmediateContextGuard(ASTRewriter& rewrite)
    : rewrite_(rewrite),
      silent_(rewrite.unit_),
      substitutionFailed_(std::exchange(rewrite.substitutionFailed_, false)) {
  ++rewrite_.immediateContextDepth_;
}

auto ASTRewriter::ImmediateContextGuard::substitutionFailed() const -> bool {
  return silent_.hadError() || rewrite_.substitutionFailed_;
}

ASTRewriter::ImmediateContextGuard::~ImmediateContextGuard() {
  --rewrite_.immediateContextDepth_;
  rewrite_.substitutionFailed_ = substitutionFailed_;
}

auto ASTRewriter::shouldReportCheckErrors() const -> bool {
  return !pastingCheckedBody_ && binder_.reportErrors();
}

auto ASTRewriter::shouldCaptureBodyErrors() const -> bool {
  return rewritingFunctionBody_ &&
         symbol_cast<FunctionSymbol>(binder_.instantiatingSymbol()) &&
         shouldReportCheckErrors();
}

auto ASTRewriter::typeChecker() -> TypeChecker {
  auto typeChecker = TypeChecker{unit_};
  typeChecker.setScope(binder_.scope());
  typeChecker.setReportErrors(shouldReportCheckErrors());
  typeChecker.setDeferredAccessChecks(deferredAccessChecks_);
  return typeChecker;
}

ASTRewriter::BodyErrorScope::BodyErrorScope(ASTRewriter& rewrite)
    : rewrite_(rewrite),
      rewritingFunctionBody_(
          std::exchange(rewrite.rewritingFunctionBody_, true)) {
  if (rewrite_.shouldCaptureBodyErrors()) capture_.emplace(rewrite_.unit_);
}

ASTRewriter::BodyErrorScope::~BodyErrorScope() {
  if (capture_.has_value()) {
    capture_->finish();
    auto diagnostics = capture_->takeDiagnostics();
    auto& bodyErrors = rewrite_.bodyErrors_;
    bodyErrors.insert(bodyErrors.end(),
                      std::make_move_iterator(diagnostics.begin()),
                      std::make_move_iterator(diagnostics.end()));
  }
  rewrite_.rewritingFunctionBody_ = rewritingFunctionBody_;
}

auto ASTRewriter::typeConstraintExpression(
    TranslationUnit* unit, ConstraintTypeParameterSymbol* parameter)
    -> ExpressionAST* {
  if (!parameter) return nullptr;
  if (auto cached = parameter->constraintExpression()) return cached;

  auto typeConstraint = parameter->typeConstraint();
  if (!typeConstraint || !typeConstraint->symbol) return nullptr;

  auto arena = unit->arena();

  auto constrainedSpecifier = NamedTypeSpecifierAST::create(arena);
  constrainedSpecifier->unqualifiedId =
      NameIdAST::create(arena, name_cast<Identifier>(parameter->name()));
  constrainedSpecifier->symbol = parameter;

  auto constrainedTypeId = TypeIdAST::create(arena);
  constrainedTypeId->typeSpecifierList =
      make_list_node<SpecifierAST>(arena, constrainedSpecifier);
  constrainedTypeId->type = parameter->type();

  auto constrainedArgument = TypeTemplateArgumentAST::create(arena);
  constrainedArgument->typeId = constrainedTypeId;

  auto templateId = SimpleTemplateIdAST::create(arena);
  templateId->identifierLoc = typeConstraint->identifierLoc;
  templateId->lessLoc = typeConstraint->lessLoc;
  templateId->greaterLoc = typeConstraint->greaterLoc;
  templateId->identifier = typeConstraint->identifier;
  templateId->symbol = typeConstraint->symbol;

  auto out = &templateId->templateArgumentList;
  *out = make_list_node<TemplateArgumentAST>(arena, constrainedArgument);
  out = &(*out)->next;

  for (auto argument : ListView{typeConstraint->templateArgumentList}) {
    *out = make_list_node(arena, argument);
    out = &(*out)->next;
  }

  auto idExpression = IdExpressionAST::create(arena);
  idExpression->nestedNameSpecifier = typeConstraint->nestedNameSpecifier;
  idExpression->unqualifiedId = templateId;
  idExpression->symbol = typeConstraint->symbol;
  idExpression->type = unit->control()->getBoolType();
  idExpression->valueCategory = ValueCategory::kPrValue;

  ExpressionAST* constraint = idExpression;
  if (parameter->isParameterPack())
    constraint = RightFoldExpressionAST::create(
        arena, idExpression, TokenKind::T_AMP_AMP, ValueCategory::kPrValue,
        unit->control()->getBoolType());

  parameter->setConstraintExpression(constraint);

  return constraint;
}

auto ASTRewriter::associatedConstraints(TranslationUnit* unit, Symbol* symbol)
    -> std::vector<ExpressionAST*> {
  std::vector<ExpressionAST*> constraints;

  auto templateDeclaration = template_declaration_of(symbol);

  for (auto parameter :
       ListView{templateDeclaration ? templateDeclaration->templateParameterList
                                    : nullptr}) {
    auto constrained =
        symbol_cast<ConstraintTypeParameterSymbol>(parameter->symbol);
    if (!constrained) continue;
    if (auto constraint = typeConstraintExpression(unit, constrained))
      constraints.push_back(constraint);
  }

  auto append = [&](RequiresClauseAST* clause) {
    if (clause && clause->expression) constraints.push_back(clause->expression);
  };

  if (templateDeclaration) append(templateDeclaration->requiresClause);

  if (auto function = symbol_cast<FunctionSymbol>(symbol))
    append(function->trailingRequiresClause());

  return constraints;
}

auto ASTRewriter::evaluateSpecializationConstraints(TranslationUnit* unit,
                                                    FunctionSymbol* symbol,
                                                    FunctionSymbol* primary)
    -> std::optional<bool> {
  if (associatedConstraints(unit, primary).empty()) return true;

  auto arguments = symbol->templateArguments();
  std::vector<TemplateArgument> templateArguments{arguments.begin(),
                                                  arguments.end()};

  return checkAssociatedConstraints(unit, primary, templateArguments,
                                    primary->templateDeclaration()->depth);
}

auto ASTRewriter::evaluateAssociatedConstraints(TranslationUnit* unit,
                                                Symbol* symbol)
    -> std::optional<bool> {
  if (auto function = symbol_cast<FunctionSymbol>(symbol);
      function && function->isSpecialization()) {
    auto primary = function->primaryTemplateSymbol();
    if (primary && primary->templateDeclaration())
      return evaluateSpecializationConstraints(unit, function, primary);
  }

  auto constraints = associatedConstraints(unit, symbol);
  if (constraints.empty()) return true;
  if (auto trace = unit->timeTrace()) trace->count(TimeTrace::kConstraints);
  if (isDependent(unit, symbol->type())) return std::nullopt;

  std::optional<bool> conjunction = true;

  for (auto constraint : constraints) {
    auto satisfied =
        checkConstraintExpression(unit, symbol, constraint, {}, -1);
    if (!satisfied.has_value()) {
      conjunction = std::nullopt;
      continue;
    }
    if (!*satisfied) return false;
  }

  return conjunction;
}

auto ASTRewriter::checkConstraintExpression(
    TranslationUnit* unit, Symbol* symbol, ExpressionAST* constraint,
    const std::vector<TemplateArgument>& templateArguments, int depth)
    -> std::optional<bool> {
  if (!constraint) return true;

  auto parentScope = symbol->parent();
  auto reqRewriter = ASTRewriter{unit, parentScope, templateArguments};
  reqRewriter.depth_ = depth;
  reqRewriter.inheritEnclosingTemplateArguments(parentScope);
  reqRewriter.remapEnclosingClassPatterns(parentScope);

  auto function = symbol_cast<FunctionSymbol>(symbol);
  auto trailing = function ? function->trailingRequiresClause() : nullptr;
  if (trailing && trailing->expression == constraint) {
    auto parameters =
        unit->control()->newFunctionParametersSymbol(parentScope, {});
    if (auto type = type_cast<FunctionType>(function->type()))
      parameters->setCvQualifiers(type->cvQualifiers());
    parameters->setDeclaresImplicitObjectMemberFunction(
        function->isImplicitObjectMemberFunction());
    reqRewriter.constraintParameters_ = parameters;
    reqRewriter.binder_.setScope(parameters);
  }

  return reqRewriter.constraintSatisfaction(constraint);
}

void ASTRewriter::substituteNamedParameters(AST* ast) {
  if (!constraintParameters_) return;

  NamedFunctionParameters named;
  named.accept(ast);

  for (auto parameter : named.parameters) {
    if (symbolRemap_.find(parameter) || declarationPackFor(parameter)) continue;
    auto declaration = parameter->declaration();
    if (!declaration) continue;

    substituteNamedParameters(declaration);

    auto _ = Binder::ScopeGuard(&binder_);
    binder().setScope(constraintParameters_);
    List<ParameterDeclarationAST*>* substituted = nullptr;
    ListAppender<ParameterDeclarationAST> append{arena(), substituted};
    parameterDeclaration(declaration, append);
  }
}

auto ASTRewriter::constraintSatisfaction(ExpressionAST* constraint)
    -> std::optional<bool> {
  while (auto nested = ast_cast<NestedExpressionAST>(constraint))
    constraint = nested->expression;

  if (auto binary = ast_cast<BinaryExpressionAST>(constraint)) {
    if (auto operation = ConstraintOperation::of(binary->op)) {
      operation->add(constraintSatisfaction(binary->leftExpression));
      if (!operation->determined())
        operation->add(constraintSatisfaction(binary->rightExpression));
      return operation->satisfied();
    }
  }

  if (auto fold = ast_cast<RightFoldExpressionAST>(constraint)) {
    if (ConstraintOperation::of(fold->op) &&
        containsUnexpandedParameterPack(fold->expression))
      return foldExpandedConstraintSatisfaction(fold->expression,
                                                fold->ellipsisLoc, fold->op);
  }

  if (auto fold = ast_cast<LeftFoldExpressionAST>(constraint)) {
    if (ConstraintOperation::of(fold->op) &&
        containsUnexpandedParameterPack(fold->expression))
      return foldExpandedConstraintSatisfaction(fold->expression,
                                                fold->ellipsisLoc, fold->op);
  }

  if (auto fold = ast_cast<FoldExpressionAST>(constraint)) {
    auto operation = ConstraintOperation::of(fold->op);
    if (operation && containsUnexpandedParameterPack(fold->leftExpression)) {
      operation->add(foldExpandedConstraintSatisfaction(
          fold->leftExpression, fold->ellipsisLoc, fold->op));
      if (!operation->determined())
        operation->add(constraintSatisfaction(fold->rightExpression));
      return operation->satisfied();
    }
    if (operation && containsUnexpandedParameterPack(fold->rightExpression)) {
      operation->add(constraintSatisfaction(fold->leftExpression));
      if (!operation->determined())
        operation->add(foldExpandedConstraintSatisfaction(
            fold->rightExpression, fold->ellipsisLoc, fold->op));
      return operation->satisfied();
    }
  }

  ExpressionAST* substituted = nullptr;
  bool invalid = false;
  {
    ImmediateContextGuard immediateContext{*this};
    substituteNamedParameters(constraint);
    substituted = expression(constraint);
    if (substituted) substituted = check(substituted);
    invalid = immediateContext.substitutionFailed();
  }
  if (invalid || !substituted) return false;
  if (isDependent(unit_, substituted)) return std::nullopt;

  auto interp = ASTInterpreter{unit_, binder_.scope()};
  auto value = interp.evaluate(substituted);
  if (!value.has_value()) return false;
  return interp.toBool(*value).value_or(false);
}

auto ASTRewriter::foldExpandedConstraintSatisfaction(ExpressionAST* pattern,
                                                     SourceLocation ellipsisLoc,
                                                     TokenKind op)
    -> std::optional<bool> {
  ImmediateContextGuard immediateContext{*this};
  substituteNamedParameters(pattern);
  auto size = packExpansionSize(pattern, ellipsisLoc);
  if (immediateContext.substitutionFailed()) return false;
  if (!size) return std::nullopt;

  auto operation = ConstraintOperation::of(op);
  (void)forEachPackElement(pattern, ellipsisLoc, [&] {
    if (!operation->determined())
      operation->add(constraintSatisfaction(pattern));
  });
  return operation->satisfied();
}

auto ASTRewriter::checkTemplateIdConstraints(
    TranslationUnit* unit, Symbol* symbol,
    const std::vector<TemplateArgument>& templateArguments, int depth,
    SourceLocation location) -> bool {
  if (checkAssociatedConstraints(unit, symbol, templateArguments, depth))
    return true;
  if (!symbol_cast<FunctionSymbol>(symbol)) {
    unit->error(location,
                std::format("associated constraints of '{}' are not satisfied",
                            to_diag_string(symbol->name())));
  }
  return false;
}

auto ASTRewriter::checkAssociatedConstraints(
    TranslationUnit* unit, Symbol* symbol,
    const std::vector<TemplateArgument>& templateArguments, int depth) -> bool {
  auto constraints = associatedConstraints(unit, symbol);
  if (constraints.empty()) return true;
  if (auto trace = unit->timeTrace()) trace->count(TimeTrace::kConstraints);

  const bool cacheable = std::ranges::none_of(
      templateArguments, [&](const TemplateArgument& argument) {
        return isDependentTemplateArgument(unit, argument);
      });

  if (cacheable) {
    auto cached = unit->cachedConstraintSatisfaction(symbol, constraints,
                                                     templateArguments);
    if (cached.has_value()) {
      if (auto trace = unit->timeTrace()) trace->count(TimeTrace::kCacheHits);
      return *cached;
    }
  }

  TimeTrace::Scope trace{unit->timeTrace(), "Check constraints", symbol};
  bool determinate = true;
  for (auto constraint : constraints) {
    auto result = checkConstraintExpression(unit, symbol, constraint,
                                            templateArguments, depth);
    if (!result.has_value()) {
      determinate = false;
      continue;
    }
    if (!*result) {
      if (cacheable)
        unit->cacheConstraintSatisfaction(symbol, std::move(constraints),
                                          templateArguments, false);
      return false;
    }
  }

  if (cacheable) {
    if (determinate)
      unit->cacheConstraintSatisfaction(symbol, std::move(constraints),
                                        templateArguments, true);
  }
  return true;
}

auto ASTRewriter::evaluateConcept(
    TranslationUnit* unit, ConceptSymbol* conceptSymbol,
    List<TemplateArgumentAST*>* templateArgumentList) -> std::optional<bool> {
  if (!conceptSymbol) return std::nullopt;
  if (auto trace = unit->timeTrace()) trace->count(TimeTrace::kConcepts);

  auto definition = conceptSymbol->declaration();
  if (!definition || !definition->expression) return std::nullopt;

  auto templateDecl = conceptSymbol->templateDeclaration();
  if (!templateDecl) return std::nullopt;

  auto subst = Substitution::make(unit, templateDecl, templateArgumentList);
  if (!subst) return std::nullopt;

  auto templateArguments = std::move(*subst).templateArguments();
  if (std::ranges::any_of(templateArguments,
                          [&](const TemplateArgument& argument) {
                            return isDependentTemplateArgument(unit, argument);
                          }))
    return std::nullopt;

  std::vector<ExpressionAST*> constraints{definition->expression};

  auto cached = unit->cachedConstraintSatisfaction(conceptSymbol, constraints,
                                                   templateArguments);
  if (cached.has_value()) {
    if (auto trace = unit->timeTrace()) trace->count(TimeTrace::kCacheHits);
    return cached;
  }

  TimeTrace::Scope trace{unit->timeTrace(), "Evaluate concept", conceptSymbol};
  auto result =
      checkConstraintExpression(unit, conceptSymbol, definition->expression,
                                templateArguments, templateDecl->depth);
  if (result.has_value())
    unit->cacheConstraintSatisfaction(conceptSymbol, std::move(constraints),
                                      std::move(templateArguments), *result);
  return result;
}

auto ASTRewriter::check(ExpressionAST* ast, ExpressionPosition position)
    -> ExpressionAST* {
  if (!ast) return ast;
  if (isDependent(unit_, ast, nonDependentExpressions_)) return ast;
  if (isDependent(unit_, ast->type)) ast->type = nullptr;

  TranslationUnit::PotentiallyEvaluatedScope evaluated{
      unit_, unevaluatedOperandDepth_ == 0};
  auto checker = typeChecker();
  checker.setExpressionPosition(position);
  checker.check(&ast);
  return ast;
}
}  // namespace cxx
