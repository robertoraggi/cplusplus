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
#include <cxx/ast_visitor.h>
#include <cxx/attributes.h>
#include <cxx/control.h>
#include <cxx/dependent_types.h>
#include <cxx/function_body.h>
#include <cxx/function_body_warnings.h>
#include <cxx/names.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>

#include <algorithm>
#include <format>
#include <vector>

namespace cxx {

namespace {

[[nodiscard]] auto foldCondition(TranslationUnit* unit, ExpressionAST* expr)
    -> std::optional<bool> {
  if (!expr) return std::nullopt;
  if (isDependent(unit, expr)) return std::nullopt;

  ASTInterpreter interp{unit};
  auto value = interp.evaluate(expr);
  if (!value.has_value()) return std::nullopt;
  return interp.toBool(*value);
}

class ReachabilityAnalysis {
 public:
  explicit ReachabilityAnalysis(TranslationUnit* unit) : unit_(unit) {}

  [[nodiscard]] auto completesNormally(StatementAST* stmt) -> bool;
  [[nodiscard]] auto completesNormally(CompoundStatementAST* stmt) -> bool;

  [[nodiscard]] static auto fallsOffTheEnd(TranslationUnit* unit,
                                           const Type* returnType, AST* body,
                                           CompoundStatementAST* statement)
      -> bool;

 private:
  [[nodiscard]] auto isDivergentExpression(ExpressionAST* expr) -> bool;
  [[nodiscard]] auto foldsToTrue(ExpressionAST* expr) -> bool;
  [[nodiscard]] auto conditionValue(ExpressionAST* expr) -> std::optional<bool>;

  struct JumpTargetResult {
    bool completesNormally = false;
    bool breakReached = false;
    bool continueReached = false;
  };

  [[nodiscard]] auto analyzeJumpTarget(StatementAST* body) -> JumpTargetResult;
  [[nodiscard]] auto completesEitherBranch(StatementAST* thenStatement,
                                           StatementAST* elseStatement) -> bool;

  TranslationUnit* unit_;
  bool breakReached_ = false;
  bool continueReached_ = false;
};

[[nodiscard]] auto isLabel(StatementAST* stmt) -> bool {
  return ast_cast<LabeledStatementAST>(stmt) ||
         ast_cast<CaseStatementAST>(stmt) ||
         ast_cast<DefaultStatementAST>(stmt);
}

class DefaultLabelFinder final : ASTVisitor {
 public:
  [[nodiscard]] static auto hasDefaultLabel(StatementAST* stmt) -> bool {
    DefaultLabelFinder finder;
    finder.accept(stmt);
    return finder.found_;
  }

 private:
  auto preVisit(AST*) -> bool override { return !found_; }

  void visit(DefaultStatementAST*) override { found_ = true; }

  void visit(SwitchStatementAST*) override {}
  void visit(LambdaExpressionAST*) override {}
  void visit(BlockLiteralExpressionAST*) override {}

  bool found_ = false;
};

auto ReachabilityAnalysis::conditionValue(ExpressionAST* expr)
    -> std::optional<bool> {
  return foldCondition(unit_, expr);
}

auto ReachabilityAnalysis::foldsToTrue(ExpressionAST* expr) -> bool {
  return conditionValue(expr).value_or(false);
}

auto ReachabilityAnalysis::isDivergentExpression(ExpressionAST* expr) -> bool {
  expr = stripParentheses(expr);
  if (!expr) return false;

  if (ast_cast<ThrowExpressionAST>(expr)) return true;

  if (auto comma = ast_cast<BinaryExpressionAST>(expr);
      comma && comma->op == TokenKind::T_COMMA && !comma->symbol)
    return isDivergentExpression(comma->leftExpression) ||
           isDivergentExpression(comma->rightExpression);

  if (auto cast = ast_cast<CastExpressionAST>(expr))
    return isDivergentExpression(cast->expression);
  if (auto cast = ast_cast<CppCastExpressionAST>(expr))
    return isDivergentExpression(cast->expression);
  if (auto cast = ast_cast<ImplicitCastExpressionAST>(expr))
    return isDivergentExpression(cast->expression);

  auto [callee, function] = calledFunction(expr);
  return function && function->isNoReturn();
}

auto ReachabilityAnalysis::completesEitherBranch(StatementAST* thenStatement,
                                                 StatementAST* elseStatement)
    -> bool {
  auto thenCompletes = completesNormally(thenStatement);
  auto elseCompletes = completesNormally(elseStatement);
  return thenCompletes || elseCompletes;
}

auto ReachabilityAnalysis::analyzeJumpTarget(StatementAST* body)
    -> JumpTargetResult {
  auto savedBreak = std::exchange(breakReached_, false);
  auto savedContinue = std::exchange(continueReached_, false);
  JumpTargetResult result;
  result.completesNormally = completesNormally(body);
  result.breakReached = std::exchange(breakReached_, savedBreak);
  result.continueReached = std::exchange(continueReached_, savedContinue);
  return result;
}

auto ReachabilityAnalysis::completesNormally(CompoundStatementAST* ast)
    -> bool {
  auto reachable = true;

  for (auto statement : ListView{ast->statementList}) {
    if (isLabel(statement)) {
      reachable = true;
      if (auto labeled = ast_cast<LabeledStatementAST>(statement))
        reachable = completesNormally(labeled->statement);
      continue;
    }

    if (!reachable) continue;

    reachable = completesNormally(statement);
  }

  return reachable;
}

auto ReachabilityAnalysis::completesNormally(StatementAST* stmt) -> bool {
  if (!stmt) return true;

  switch (stmt->kind()) {
    case ASTKind::ReturnStatement:
    case ASTKind::CoroutineReturnStatement:
    case ASTKind::GotoStatement:
      return false;

    case ASTKind::BreakStatement:
      breakReached_ = true;
      return false;

    case ASTKind::ContinueStatement:
      continueReached_ = true;
      return false;

    case ASTKind::ExpressionStatement:
      return !isDivergentExpression(
          static_cast<ExpressionStatementAST*>(stmt)->expression);

    case ASTKind::CompoundStatement:
      return completesNormally(static_cast<CompoundStatementAST*>(stmt));

    case ASTKind::IfStatement: {
      auto ast = static_cast<IfStatementAST*>(stmt);
      if (auto value = conditionValue(ast->condition)) {
        if (*value) return completesNormally(ast->statement);
        return completesNormally(ast->elseStatement);
      }
      return completesEitherBranch(ast->statement, ast->elseStatement);
    }

    case ASTKind::ConstevalIfStatement: {
      auto ast = static_cast<ConstevalIfStatementAST*>(stmt);
      return completesEitherBranch(ast->statement, ast->elseStatement);
    }

    case ASTKind::WhileStatement: {
      auto ast = static_cast<WhileStatementAST*>(stmt);
      auto body = analyzeJumpTarget(ast->statement);
      if (!foldsToTrue(ast->condition)) return true;
      return body.breakReached;
    }

    case ASTKind::DoStatement: {
      auto ast = static_cast<DoStatementAST*>(stmt);
      auto body = analyzeJumpTarget(ast->statement);
      if (body.breakReached) return true;
      if (foldsToTrue(ast->expression)) return false;
      return body.completesNormally || body.continueReached;
    }

    case ASTKind::ForStatement: {
      auto ast = static_cast<ForStatementAST*>(stmt);
      auto body = analyzeJumpTarget(ast->statement);
      if (ast->condition && !foldsToTrue(ast->condition)) return true;
      return body.breakReached;
    }

    case ASTKind::ForRangeStatement: {
      auto ast = static_cast<ForRangeStatementAST*>(stmt);
      (void)analyzeJumpTarget(ast->statement);
      return true;
    }

    case ASTKind::SwitchStatement: {
      auto ast = static_cast<SwitchStatementAST*>(stmt);
      auto savedContinue = continueReached_;
      auto body = analyzeJumpTarget(ast->statement);
      continueReached_ = savedContinue || body.continueReached;
      if (!DefaultLabelFinder::hasDefaultLabel(ast->statement)) return true;
      if (body.breakReached) return true;
      return body.completesNormally;
    }

    case ASTKind::TryBlockStatement: {
      auto ast = static_cast<TryBlockStatementAST*>(stmt);
      if (completesNormally(ast->statement)) return true;
      for (auto handler : ListView{ast->handlerList}) {
        if (completesNormally(handler->statement)) return true;
      }
      return false;
    }

    default:
      return true;
  }
}

class CoroutineFinder final : ASTVisitor {
 public:
  [[nodiscard]] static auto isCoroutine(AST* body) -> bool {
    CoroutineFinder finder;
    finder.accept(body);
    return finder.found_;
  }

 private:
  auto preVisit(AST*) -> bool override { return !found_; }

  void visit(CoroutineReturnStatementAST*) override { found_ = true; }
  void visit(AwaitExpressionAST*) override { found_ = true; }
  void visit(YieldExpressionAST*) override { found_ = true; }

  void visit(LambdaExpressionAST*) override {}
  void visit(BlockLiteralExpressionAST*) override {}

  bool found_ = false;
};

class DiscardedValueChecker final : ASTVisitor {
 public:
  explicit DiscardedValueChecker(TranslationUnit* unit) : unit_(unit) {}

  void check(AST* body) { accept(body); }

 private:
  void visit(ExpressionStatementAST* ast) override {
    checkDiscarded(ast->expression);
    ASTVisitor::visit(ast);
  }

  void visit(BinaryExpressionAST* ast) override {
    if (ast->op == TokenKind::T_COMMA && !ast->symbol)
      checkDiscarded(ast->leftExpression);
    ASTVisitor::visit(ast);
  }

  void visit(ForStatementAST* ast) override {
    checkDiscarded(ast->expression);
    ASTVisitor::visit(ast);
  }

  void visit(LambdaExpressionAST*) override {}
  void visit(BlockLiteralExpressionAST*) override {}

  [[nodiscard]] auto nodiscardTypeSymbol(const Type* type) -> Symbol* {
    auto traits = unit_->typeTraits();
    auto unqualified = traits.remove_cv(type);

    if (auto classType = type_cast<ClassType>(unqualified))
      return classType->symbol();
    if (auto enumType = type_cast<EnumType>(unqualified))
      return enumType->symbol();
    if (auto scopedEnumType = type_cast<ScopedEnumType>(unqualified))
      return scopedEnumType->symbol();

    return nullptr;
  }

  [[nodiscard]] static auto explain(Symbol* symbol) -> std::string {
    auto reason =
        attributeArgument(symbol->attributes(), AttributeKind::kNodiscard);
    if (!reason)
      reason = attributeArgument(symbol->attributes(),
                                 AttributeKind::kWarnUnusedResult);
    if (!reason) return {};
    return std::format(": {}", reason->name());
  }

  void checkDiscarded(ExpressionAST* expr) {
    expr = stripParentheses(expr);
    if (!expr || !expr->type) return;
    if (isDependent(unit_, expr->type)) return;

    if (auto comma = ast_cast<BinaryExpressionAST>(expr);
        comma && comma->op == TokenKind::T_COMMA && !comma->symbol) {
      checkDiscarded(comma->rightExpression);
      return;
    }

    if (auto [callee, function] = calledFunction(expr);
        function && function->isNodiscard()) {
      unit_->warning(
          expr->firstSourceLocation(),
          std::format("ignoring return value of function declared with "
                      "'nodiscard' attribute{}",
                      explain(function)));
      return;
    }

    if (auto constructor = temporaryConstructor(expr);
        constructor && constructor->isNodiscard()) {
      unit_->warning(
          expr->firstSourceLocation(),
          std::format("ignoring temporary created by a constructor declared "
                      "with 'nodiscard' attribute{}",
                      explain(constructor)));
      return;
    }

    if (expr->valueCategory != ValueCategory::kPrValue) return;

    auto symbol = nodiscardTypeSymbol(expr->type);
    if (!symbol || !symbol->isNodiscard()) return;

    unit_->warning(
        expr->firstSourceLocation(),
        std::format("ignoring return value of type '{}' declared with "
                    "'nodiscard' attribute{}",
                    to_diag_string(expr->type), explain(symbol)));
  }

  [[nodiscard]] static auto temporaryConstructor(ExpressionAST* expr)
      -> FunctionSymbol* {
    if (auto braced = ast_cast<BracedTypeConstructionAST>(expr))
      return braced->constructorSymbol;
    if (auto construction = ast_cast<TypeConstructionAST>(expr))
      return construction->constructorSymbol;
    if (auto call = ast_cast<CallExpressionAST>(expr))
      return call->constructorSymbol;
    return nullptr;
  }

  TranslationUnit* unit_;
};

class LabelChecker final : ASTVisitor {
 public:
  explicit LabelChecker(TranslationUnit* unit) : unit_(unit) {}

  void check(AST* body) {
    accept(body);
    for (const auto& use : uses_) checkUse(use);
  }

 private:
  struct Use {
    const Identifier* identifier = nullptr;
    SourceLocation location;
    std::size_t region = 0;
    bool isJump = false;
  };

  struct Label {
    LabeledStatementAST* statement = nullptr;
    std::size_t region = 0;
  };

  void visit(LabeledStatementAST* ast) override {
    declare(ast);
    ASTVisitor::visit(ast);
  }

  void visit(GotoStatementAST* ast) override {
    if (ast->identifier && !ast->isIndirect)
      uses_.push_back({ast->identifier, ast->identifierLoc, region_, true});
    ASTVisitor::visit(ast);
  }

  void visit(LabelAddressExpressionAST* ast) override {
    if (ast->identifier)
      uses_.push_back({ast->identifier, ast->identifierLoc, region_, false});
  }

  void visit(IfStatementAST* ast) override {
    if (!ast->constexprLoc) {
      ASTVisitor::visit(ast);
      return;
    }
    accept(ast->initializer);
    accept(ast->condition);
    controlFlowLimited(ast->statement);
    controlFlowLimited(ast->elseStatement);
  }

  void visit(ConstevalIfStatementAST* ast) override {
    controlFlowLimited(ast->statement);
    controlFlowLimited(ast->elseStatement);
  }

  void visit(TryBlockStatementAST* ast) override {
    controlFlowLimited(ast->statement);
    for (auto handler : ListView{ast->handlerList}) accept(handler);
  }

  void visit(TryStatementFunctionBodyAST* ast) override {
    for (auto initializer : ListView{ast->memInitializerList})
      accept(initializer);
    controlFlowLimited(ast->statement);
    for (auto handler : ListView{ast->handlerList}) accept(handler);
  }

  void visit(HandlerAST* ast) override {
    accept(ast->exceptionDeclaration);
    controlFlowLimited(ast->statement);
  }

  void visit(NestedStatementExpressionAST* ast) override {
    controlFlowLimited(ast->statement);
  }

  void visit(LambdaExpressionAST*) override {}
  void visit(BlockLiteralExpressionAST*) override {}
  void visit(FunctionDefinitionAST*) override {}
  void visit(ClassSpecifierAST*) override {}

  void controlFlowLimited(AST* statement) {
    if (!statement) return;
    enclosingRegions_.push_back(region_);
    auto enclosing = std::exchange(region_, enclosingRegions_.size());
    accept(statement);
    region_ = enclosing;
  }

  [[nodiscard]] auto encloses(std::size_t region, std::size_t inner) const
      -> bool {
    for (; inner != region; inner = enclosingRegions_[inner - 1]) {
      if (!inner) return false;
    }
    return true;
  }

  [[nodiscard]] auto findLabel(const Identifier* identifier) const
      -> const Label* {
    auto label = std::ranges::find(labels_, identifier, [](const Label& label) {
      return label.statement->identifier;
    });
    if (label == labels_.end()) return nullptr;
    return &*label;
  }

  void declare(LabeledStatementAST* ast) {
    if (!ast->identifier) return;
    auto previous = findLabel(ast->identifier);
    if (!previous) {
      labels_.push_back({ast, region_});
      return;
    }
    unit_->error(
        ast->identifierLoc,
        std::format("duplicate label '{}'", to_diag_string(ast->identifier)));
    unit_->note(previous->statement->identifierLoc,
                "previous definition is here");
  }

  void checkUse(const Use& use) {
    auto label = findLabel(use.identifier);
    if (!label) {
      unit_->error(use.location, std::format("use of undeclared label '{}'",
                                             to_diag_string(use.identifier)));
      return;
    }
    if (!use.isJump || encloses(label->region, use.region)) return;
    unit_->error(use.location,
                 std::format("label '{}' is declared in a "
                             "control-flow-limited statement that does not "
                             "enclose this goto statement",
                             to_diag_string(use.identifier)));
  }

  TranslationUnit* unit_;
  std::vector<Label> labels_;
  std::vector<Use> uses_;
  std::vector<std::size_t> enclosingRegions_;
  std::size_t region_ = 0;
};

[[nodiscard]] auto bodyStatements(FunctionBodyAST* functionBody)
    -> std::vector<CompoundStatementAST*> {
  auto statement = body_statement(functionBody);
  if (!statement) return {};

  std::vector<CompoundStatementAST*> statements{statement};
  for (auto handler : ListView{body_handlers(functionBody)})
    statements.push_back(handler->statement);
  return statements;
}

auto ReachabilityAnalysis::fallsOffTheEnd(TranslationUnit* unit,
                                          const Type* returnType, AST* body,
                                          CompoundStatementAST* statement)
    -> bool {
  if (!statement || !returnType) return false;
  if (containsPlaceholderType(returnType)) return false;
  if (isDependent(unit, returnType)) return false;
  if (unit->typeTraits().is_void(returnType)) return false;
  if (CoroutineFinder::isCoroutine(body)) return false;

  ReachabilityAnalysis analysis{unit};
  return analysis.completesNormally(statement);
}

void checkFallingOffTheEnd(TranslationUnit* unit, const Type* returnType,
                           AST* body, CompoundStatementAST* statement,
                           SourceLocation location) {
  if (!ReachabilityAnalysis::fallsOffTheEnd(unit, returnType, body, statement))
    return;
  unit->warning(location,
                std::format("non-void function does not return a value of "
                            "type '{}' on every path",
                            to_diag_string(returnType)));
}

[[nodiscard]] auto reportsBodyWarnings(TranslationUnit* unit) -> bool {
  return unit && unit->config().checkTypes;
}

}  // namespace

void checkFunctionBody(TranslationUnit* unit, FunctionBodyAST* functionBody) {
  if (!reportsBodyWarnings(unit) || !functionBody) return;

  for (auto statement : bodyStatements(functionBody))
    DiscardedValueChecker{unit}.check(statement);

  LabelChecker{unit}.check(functionBody);
}

void checkReturnPathWarnings(TranslationUnit* unit, FunctionSymbol* function,
                             FunctionBodyAST* functionBody) {
  if (!reportsBodyWarnings(unit) || !function || !functionBody) return;

  const auto statements = bodyStatements(functionBody);
  if (statements.empty()) return;

  if (function->isConstructor() || function->isDestructor()) return;
  if (is_main_function(function)) return;

  auto functionType = type_cast<FunctionType>(function->type());
  if (!functionType) return;

  for (auto statement : statements) {
    checkFallingOffTheEnd(unit, functionType->returnType(), functionBody,
                          statement, statement->rbraceLoc);
  }
}

void checkExpressionBody(TranslationUnit* unit, ExpressionAST* expression) {
  if (!reportsBodyWarnings(unit)) return;

  if (auto lambda = ast_cast<LambdaExpressionAST>(expression)) {
    if (!lambda->statement || !lambda->symbol) return;
    DiscardedValueChecker{unit}.check(lambda->statement);
    LabelChecker{unit}.check(lambda->statement);
    auto functionType = type_cast<FunctionType>(lambda->symbol->type());
    if (!functionType) return;
    checkFallingOffTheEnd(unit, functionType->returnType(), lambda->statement,
                          lambda->statement, lambda->statement->rbraceLoc);
    return;
  }

  auto block = ast_cast<BlockLiteralExpressionAST>(expression);
  if (!block || !block->statement || !block->symbol) return;
  DiscardedValueChecker{unit}.check(block->statement);
  LabelChecker{unit}.check(block->statement);
  auto functionType = type_cast<FunctionType>(block->symbol->type());
  if (!functionType ||
      !ReachabilityAnalysis::fallsOffTheEnd(unit, functionType->returnType(),
                                            block->statement, block->statement))
    return;
  unit->error(block->statement->rbraceLoc,
              std::format("non-void block literal does not return a value of "
                          "type '{}' on every path",
                          to_diag_string(functionType->returnType())));
}

}  // namespace cxx
