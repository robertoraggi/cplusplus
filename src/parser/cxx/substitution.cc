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
#include <cxx/class_template_deduction.h>
#include <cxx/control.h>
#include <cxx/dependent_types.h>
#include <cxx/initialization.h>
#include <cxx/names.h>
#include <cxx/preprocessor.h>
#include <cxx/standard_conversion.h>
#include <cxx/substitution.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>

#include <format>
#include <memory_resource>

namespace cxx {
namespace {
struct IsPackParameter {
  auto operator()(TypenameTypeParameterAST* parameter) -> bool {
    return parameter->isPack;
  }

  auto operator()(NonTypeTemplateParameterAST* parameter) -> bool {
    return parameter->declaration && parameter->declaration->isPack;
  }

  auto operator()(TemplateTypeParameterAST* parameter) -> bool {
    return parameter->isPack;
  }

  auto operator()(ConstraintTypeParameterAST* parameter) -> bool {
    return static_cast<bool>(parameter->ellipsisLoc);
  }
};

struct HasDefaultTemplateArgument {
  auto operator()(TypenameTypeParameterAST* parameter) -> bool {
    return parameter->equalLoc && parameter->typeId;
  }

  auto operator()(NonTypeTemplateParameterAST* parameter) -> bool {
    return parameter->declaration && parameter->declaration->equalLoc &&
           parameter->declaration->expression;
  }

  auto operator()(TemplateTypeParameterAST* parameter) -> bool {
    return parameter->idExpression != nullptr;
  }

  auto operator()(ConstraintTypeParameterAST* parameter) -> bool {
    return parameter->equalLoc && parameter->typeId;
  }
};

[[nodiscard]] auto substitutionScope(TemplateDeclarationAST* templateDecl)
    -> ScopeSymbol* {
  if (!templateDecl->symbol) return nullptr;
  return templateDecl->symbol->parent();
}

[[nodiscard]] auto declaredTypeId(Arena* arena,
                                  ParameterDeclarationAST* declaration)
    -> TypeIdAST* {
  auto typeId = TypeIdAST::create(arena);
  typeId->typeSpecifierList = declaration->typeSpecifierList;
  typeId->declarator = declaration->declarator;
  typeId->type = declaration->type;
  return typeId;
}
}  // namespace

auto isPackParameter(TemplateParameterAST* parameter) -> bool {
  if (!parameter) return false;
  return visit(IsPackParameter{}, parameter);
}

auto isPackExpansion(TypeIdAST* typeId) -> bool {
  if (!typeId || !typeId->declarator) return false;
  return ast_cast<ParameterPackAST>(typeId->declarator->coreDeclarator) !=
         nullptr;
}

namespace {

[[nodiscard]] auto injectedTypeArgument(Arena* arena, Symbol* parameter)
    -> TemplateArgumentAST* {
  auto specifier = NamedTypeSpecifierAST::create(arena);
  specifier->unqualifiedId =
      NameIdAST::create(arena, name_cast<Identifier>(parameter->name()));
  specifier->symbol = parameter;

  auto typeId = TypeIdAST::create(arena);
  typeId->typeSpecifierList = make_list_node<SpecifierAST>(arena, specifier);
  typeId->type = parameter->type();

  if (is_template_parameter_pack(parameter)) {
    typeId->declarator = DeclaratorAST::create(arena);
    typeId->declarator->coreDeclarator = ParameterPackAST::create(arena);
  }

  return TypeTemplateArgumentAST::create(arena, typeId);
}

[[nodiscard]] auto injectedValueArgument(Arena* arena,
                                         NonTypeParameterSymbol* parameter)
    -> TemplateArgumentAST* {
  auto id = IdExpressionAST::create(arena);
  id->unqualifiedId =
      NameIdAST::create(arena, name_cast<Identifier>(parameter->name()));
  id->symbol = parameter;
  id->type = parameter->type();
  id->valueCategory = ValueCategory::kPrValue;

  if (!parameter->isParameterPack())
    return ExpressionTemplateArgumentAST::create(arena, id, nullptr);

  auto expansion = PackExpansionExpressionAST::create(arena);
  expansion->expression = id;
  expansion->type = id->type;
  expansion->valueCategory = id->valueCategory;
  return ExpressionTemplateArgumentAST::create(arena, expansion, nullptr);
}

[[nodiscard]] auto injectedArgument(Arena* arena, Symbol* parameter)
    -> TemplateArgumentAST* {
  if (auto value = symbol_cast<NonTypeParameterSymbol>(parameter))
    return injectedValueArgument(arena, value);
  return injectedTypeArgument(arena, parameter);
}

}  // namespace

auto injected_template_argument_list(TranslationUnit* unit,
                                     List<TemplateParameterAST*>* parameters)
    -> List<TemplateArgumentAST*>* {
  List<TemplateArgumentAST*>* arguments = nullptr;
  auto out = &arguments;
  for (auto parameter : ListView{parameters}) {
    if (!parameter->symbol) return nullptr;
    *out = make_list_node(unit->arena(),
                          injectedArgument(unit->arena(), parameter->symbol));
    out = &(*out)->next;
  }
  return arguments;
}

auto class_template_arguments(TranslationUnit* unit, ClassSymbol* classSymbol)
    -> std::vector<TemplateArgument> {
  if (!classSymbol) return {};

  if (classSymbol->isSpecialization()) {
    auto arguments = classSymbol->templateArguments();
    return std::vector<TemplateArgument>{arguments.begin(), arguments.end()};
  }

  auto declaration = classSymbol->templateDeclaration();
  if (!declaration) return {};

  auto arguments = Substitution::writtenTemplateArguments(
      unit, injected_template_argument_list(
                unit, declaration->templateParameterList));
  return arguments.value_or(std::vector<TemplateArgument>{});
}

auto hasWrittenDefaultTemplateArgument(TemplateParameterAST* parameter)
    -> bool {
  if (!parameter) return false;
  return visit(HasDefaultTemplateArgument{}, parameter);
}

void recordDefaultTemplateArgument(TemplateParameterAST* parameter,
                                   TemplateParameterAST* pattern) {
  if (!parameter || !parameter->symbol) return;

  if (hasWrittenDefaultTemplateArgument(parameter)) {
    set_default_template_argument(parameter->symbol, parameter);
    return;
  }

  if (!pattern) return;

  set_default_template_argument(parameter->symbol,
                                default_template_argument(pattern->symbol));
}

auto hasDefaultTemplateArgument(TemplateParameterAST* parameter) -> bool {
  if (!parameter) return false;
  return default_template_argument(parameter->symbol) != nullptr;
}

namespace {

[[nodiscard]] auto declaratorIsEmptyOrPackExpansion(TypeIdAST* typeId) -> bool {
  auto declarator = typeId->declarator;
  if (!declarator) return true;
  if (declarator->ptrOpList || declarator->declaratorChunkList) return false;
  return !declarator->coreDeclarator || isPackExpansion(typeId);
}

[[nodiscard]] auto writtenTemplateArgumentName(TemplateArgumentAST* argument)
    -> NamedTypeSpecifierAST* {
  auto typeArgument = ast_cast<TypeTemplateArgumentAST>(argument);
  if (!typeArgument || !typeArgument->typeId) return nullptr;
  auto typeId = typeArgument->typeId;
  if (!declaratorIsEmptyOrPackExpansion(typeId)) return nullptr;
  auto specifiers = typeId->typeSpecifierList;
  if (!specifiers || specifiers->next) return nullptr;
  auto named = ast_cast<NamedTypeSpecifierAST>(specifiers->value);
  if (!named) return nullptr;
  if (ast_cast<SimpleTemplateIdAST>(named->unqualifiedId)) return nullptr;
  return named;
}

struct DenotesTemplate {
  [[nodiscard]] auto operator()(ClassSymbol* symbol) const -> bool {
    return symbol->isTemplatePattern() || symbol->isSpecialization();
  }

  [[nodiscard]] auto operator()(InjectedClassNameSymbol* symbol) const -> bool {
    return symbol->classSymbol() && (*this)(symbol->classSymbol());
  }

  [[nodiscard]] auto operator()(TypeAliasSymbol* symbol) const -> bool {
    return symbol->templateParameters() != nullptr;
  }

  [[nodiscard]] auto operator()(TemplateTypeParameterSymbol*) const -> bool {
    return true;
  }

  [[nodiscard]] auto operator()(ParameterPackSymbol*) const -> bool {
    return true;
  }

  [[nodiscard]] auto operator()(Symbol*) const -> bool { return false; }
};

struct DenotesTemplateNotType {
  [[nodiscard]] auto operator()(ClassSymbol* symbol) const -> bool {
    return symbol->isTemplatePattern() && !symbol->isSpecialization();
  }

  [[nodiscard]] auto operator()(TypeAliasSymbol* symbol) const -> bool {
    return symbol->templateParameters() != nullptr;
  }

  [[nodiscard]] auto operator()(TemplateTypeParameterSymbol*) const -> bool {
    return true;
  }

  [[nodiscard]] auto operator()(Symbol*) const -> bool { return false; }
};

struct DenotesValue {
  [[nodiscard]] auto operator()(VariableSymbol*) const -> bool { return true; }

  [[nodiscard]] auto operator()(NonTypeParameterSymbol*) const -> bool {
    return true;
  }

  [[nodiscard]] auto operator()(ParameterPackSymbol*) const -> bool {
    return true;
  }

  [[nodiscard]] auto operator()(Symbol*) const -> bool { return false; }
};

}  // namespace

auto denotesTemplateName(TemplateArgumentAST* argument) -> bool {
  auto named = writtenTemplateArgumentName(argument);
  if (!named || !named->symbol) return false;
  return visit(DenotesTemplateNotType{}, named->symbol);
}

auto templateTemplateArgumentName(TemplateArgumentAST* argument)
    -> NamedTypeSpecifierAST* {
  auto named = writtenTemplateArgumentName(argument);
  if (!named) return nullptr;
  if (named->symbol && !visit(DenotesTemplate{}, named->symbol)) return nullptr;
  return named;
}

namespace {

struct MatchesTemplateParameterKind {
  TemplateArgumentAST* argument;

  [[nodiscard]] auto isTypeId() const -> bool {
    auto typeArgument = ast_cast<TypeTemplateArgumentAST>(argument);
    if (!typeArgument || !typeArgument->typeId) return false;
    return !denotesTemplateName(argument);
  }

  [[nodiscard]] auto operator()(TypenameTypeParameterAST*) const -> bool {
    return isTypeId();
  }

  [[nodiscard]] auto operator()(ConstraintTypeParameterAST*) const -> bool {
    return isTypeId();
  }

  [[nodiscard]] auto operator()(TemplateTypeParameterAST*) const -> bool {
    return templateTemplateArgumentName(argument) != nullptr;
  }

  [[nodiscard]] auto operator()(NonTypeTemplateParameterAST*) const -> bool {
    if (auto expression = ast_cast<ExpressionTemplateArgumentAST>(argument))
      return expression->expression != nullptr;
    auto named = writtenTemplateArgumentName(argument);
    if (!named || !named->symbol) return false;
    return visit(DenotesValue{}, named->symbol);
  }
};

}  // namespace

auto matchesTemplateParameterKind(TemplateParameterAST* parameter,
                                  TemplateArgumentAST* argument) -> bool {
  if (!parameter || !argument) return false;
  return visit(MatchesTemplateParameterKind{argument}, parameter);
}

auto TemplateArguments::isPackExpansion(TemplateArgumentAST* argument) -> bool {
  if (auto typeArgument = ast_cast<TypeTemplateArgumentAST>(argument))
    return cxx::isPackExpansion(typeArgument->typeId);

  if (auto expressionArgument =
          ast_cast<ExpressionTemplateArgumentAST>(argument)) {
    return ast_cast<PackExpansionExpressionAST>(
               expressionArgument->expression) != nullptr;
  }

  return false;
}

auto TemplateArguments::hasPackExpansion(
    List<TemplateArgumentAST*>* templateArgumentList) -> bool {
  for (auto argument : ListView{templateArgumentList}) {
    if (isPackExpansion(argument)) return true;
  }
  return false;
}

auto TemplateArguments::last(List<TemplateArgumentAST*>* templateArgumentList)
    -> TemplateArgumentAST* {
  TemplateArgumentAST* result = nullptr;
  for (auto argument : ListView{templateArgumentList}) result = argument;
  return result;
}

auto isTemplateArgumentKindMatch(
    TemplateDeclarationAST* templateDecl,
    List<TemplateArgumentAST*>* templateArgumentList) -> bool {
  if (!templateDecl) return true;

  const ListView arguments{templateArgumentList};
  auto argument = arguments.begin();

  for (auto parameter : ListView{templateDecl->templateParameterList}) {
    if (argument == arguments.end()) break;

    if (isPackParameter(parameter)) {
      for (; argument != arguments.end(); ++argument) {
        if (!matchesTemplateParameterKind(parameter, *argument)) return false;
      }
      break;
    }

    if (!matchesTemplateParameterKind(parameter, *argument)) return false;

    ++argument;
  }

  return argument == arguments.end();
}

auto TemplateArguments::count(List<TemplateArgumentAST*>* templateArgumentList)
    -> int {
  int count = 0;
  for ([[maybe_unused]] auto argument : ListView{templateArgumentList}) ++count;
  return count;
}

auto TemplateArity::of(TemplateDeclarationAST* templateDecl) -> TemplateArity {
  TemplateArity arity;
  if (!templateDecl) return arity;

  for (auto parameter : ListView{templateDecl->templateParameterList}) {
    ++arity.maxArgs;

    if (isPackParameter(parameter)) {
      ++arity.packCount;
      arity.hasParameterPack = true;
      continue;
    }

    if (!hasDefaultTemplateArgument(parameter)) {
      arity.minArgs = arity.maxArgs;
    }
  }

  return arity;
}

auto TemplateArity::matches(TemplateDeclarationAST* templateDecl,
                            List<TemplateArgumentAST*>* templateArgumentList,
                            bool isFunctionTemplate) -> bool {
  if (!templateDecl) return true;

  auto arity = of(templateDecl);
  auto argc = TemplateArguments::count(templateArgumentList);

  const bool expandsAnUnknownNumberOfArguments =
      TemplateArguments::hasPackExpansion(templateArgumentList);

  if (!isFunctionTemplate && !expandsAnUnknownNumberOfArguments &&
      argc < arity.minArgs)
    return false;
  if (!arity.hasParameterPack && argc > arity.maxArgs) return false;

  return true;
}

auto TemplateArguments::integerLiteralExpression(const ConstInt& value,
                                                 const Type* type,
                                                 SourceLocation location) const
    -> ExpressionAST* {
  if (!value.magnitudeFitsInUIntMax()) return nullptr;

  auto arena = unit_->arena();
  const auto representation = unit_->typeTraits().integral_representation(type);
  const auto isMinimum =
      value.isNegative() && representation &&
      value.magnitude() == (ConstInt::UWide{1} << (representation->bits - 1));
  auto literalValue = value;
  if (isMinimum) literalValue = value + ConstInt{1};
  auto literal =
      unit_->control()->integerLiteral(literalValue.toDecimalString());

  auto integerLiteral = IntLiteralExpressionAST::create(
      arena, literal, /*literalOperatorCall=*/nullptr, ValueCategory::kPrValue,
      type);
  integerLiteral->literalLoc = location;
  ExpressionAST* expression = integerLiteral;

  if (!value.isNegative()) return expression;

  expression = UnaryExpressionAST::create(arena, location, expression,
                                          TokenKind::T_MINUS, nullptr, false,
                                          ValueCategory::kPrValue, type);
  if (!isMinimum) return expression;
  auto one = IntLiteralExpressionAST::create(
      arena, unit_->control()->integerLiteral("1"), nullptr,
      ValueCategory::kPrValue, type);
  one->literalLoc = location;
  return BinaryExpressionAST::create(arena, expression, location, one,
                                     TokenKind::T_MINUS, nullptr, false,
                                     ValueCategory::kPrValue, type);
}

auto TemplateArguments::templateName(Symbol* templateSymbol) const
    -> TemplateArgumentAST* {
  if (!templateSymbol) return nullptr;

  auto identifier = name_cast<Identifier>(templateSymbol->name());
  if (!identifier) return nullptr;

  auto arena = unit_->arena();

  auto namedSpecifier = NamedTypeSpecifierAST::create(arena);
  namedSpecifier->unqualifiedId = NameIdAST::create(arena, identifier);
  namedSpecifier->symbol = templateSymbol;

  auto typeId = TypeIdAST::create(arena);
  typeId->typeSpecifierList = make_list_node<SpecifierAST>(
      arena, static_cast<SpecifierAST*>(namedSpecifier));
  typeId->type = templateSymbol->type();

  auto argument = TypeTemplateArgumentAST::create(arena);
  argument->typeId = typeId;
  return argument;
}

auto TemplateHead::of(Symbol* templateSymbol) -> std::optional<TemplateHead> {
  if (auto parameter =
          symbol_cast<TemplateTypeParameterSymbol>(templateSymbol)) {
    auto declaration = parameter->declaration();
    if (!declaration || !declaration->templateParameterList)
      return std::nullopt;
    return TemplateHead{
        .parameters = declaration->templateParameterList,
        .depth = declaration->templateParameterList->value->depth,
        .scope = parameter->parent()};
  }

  auto declaration = template_declaration_of(templateSymbol);
  if (!declaration) return std::nullopt;
  return of(declaration);
}

auto TemplateHead::of(TemplateDeclarationAST* declaration) -> TemplateHead {
  return TemplateHead{.parameters = declaration->templateParameterList,
                      .depth = declaration->depth,
                      .scope = substitutionScope(declaration)};
}

auto TemplateHead::substitute(
    TranslationUnit* unit, TypeIdAST* typeId,
    const std::vector<TemplateArgument>& arguments) const -> TypeIdAST* {
  return ASTRewriter::substituteDefaultTypeId(unit, typeId, arguments, depth,
                                              scope);
}

auto TemplateHead::substitute(
    TranslationUnit* unit, ExpressionAST* expression,
    const std::vector<TemplateArgument>& arguments) const -> ExpressionAST* {
  return ASTRewriter::substituteDefaultExpression(unit, expression, arguments,
                                                  depth, scope);
}

struct TemplateArguments::WrittenDefault {
  const TemplateArguments& arguments;

  [[nodiscard]] auto typeArgument(TypeIdAST* typeId) const
      -> TemplateArgumentAST* {
    if (!typeId) return nullptr;
    auto argument = TypeTemplateArgumentAST::create(arguments.unit_->arena());
    argument->typeId = typeId;
    return argument;
  }

  auto operator()(TypenameTypeParameterAST* parameter) const
      -> TemplateArgumentAST* {
    return typeArgument(parameter->typeId);
  }

  auto operator()(ConstraintTypeParameterAST* parameter) const
      -> TemplateArgumentAST* {
    return typeArgument(parameter->typeId);
  }

  auto operator()(TemplateTypeParameterAST* parameter) const
      -> TemplateArgumentAST* {
    if (!parameter->idExpression) return nullptr;
    return arguments.templateName(parameter->idExpression->symbol);
  }

  auto operator()(NonTypeTemplateParameterAST* parameter) const
      -> TemplateArgumentAST* {
    if (!parameter->declaration || !parameter->declaration->expression)
      return nullptr;
    auto argument =
        ExpressionTemplateArgumentAST::create(arguments.unit_->arena());
    argument->expression = parameter->declaration->expression;
    return argument;
  }
};

auto TemplateArguments::writtenDefault(TemplateParameterAST* parameter) const
    -> TemplateArgumentAST* {
  parameter =
      default_template_argument(parameter ? parameter->symbol : nullptr);
  if (!parameter) return nullptr;
  return visit(WrittenDefault{*this}, parameter);
}

auto TemplateArguments::defaultArgument(
    const TemplateHead& head, TemplateParameterAST* parameter,
    const std::vector<TemplateArgument>& argumentsSoFar) const
    -> TemplateArgumentAST* {
  auto argument = writtenDefault(parameter);
  if (!argument) return nullptr;

  if (auto constant = ast_cast<ExpressionTemplateArgumentAST>(argument)) {
    if (argumentsSoFar.empty()) return constant;
    if (!isDependent(unit_, constant->expression)) return constant;
    constant->expression =
        head.substitute(unit_, constant->expression, argumentsSoFar);
    return constant->expression ? constant : nullptr;
  }

  if (ast_cast<TemplateTypeParameterAST>(parameter)) return argument;

  auto type = ast_cast<TypeTemplateArgumentAST>(argument);
  if (type->typeId->type && !isDependent(unit_, type->typeId)) return type;
  if (argumentsSoFar.empty()) {
    if (!type->typeId->type) return nullptr;
    auto typeId = TypeIdAST::create(unit_->arena());
    typeId->type = type->typeId->type;
    type->typeId = typeId;
    return type;
  }
  type->typeId = head.substitute(unit_, type->typeId, argumentsSoFar);
  if (!type->typeId || !type->typeId->type) return nullptr;
  if (type_cast<UnresolvedNameType>(type->typeId->type)) return nullptr;
  return type;
}

auto TemplateArguments::complete(
    Symbol* templateSymbol, List<TemplateArgumentAST*>* writtenArguments) const
    -> List<TemplateArgumentAST*>* {
  auto head = TemplateHead::of(templateSymbol);
  if (!head) return writtenArguments;
  if (hasPackExpansion(writtenArguments)) return writtenArguments;

  const auto argc = count(writtenArguments);

  auto arena = unit_->arena();
  List<TemplateArgumentAST*>* completed = nullptr;
  auto tail = &completed;
  for (auto argument : ListView{writtenArguments}) {
    *tail = make_list_node<TemplateArgumentAST>(arena, argument);
    tail = &(*tail)->next;
  }

  for (auto parameter : ListView{head->parameters} | std::views::drop(argc)) {
    if (isPackParameter(parameter)) break;

    auto argumentsSoFar =
        Substitution::writtenTemplateArguments(unit_, completed);
    if (!argumentsSoFar) return writtenArguments;

    auto argument = defaultArgument(*head, parameter, *argumentsSoFar);
    if (!argument) return writtenArguments;

    *tail = make_list_node<TemplateArgumentAST>(arena, argument);
    tail = &(*tail)->next;
  }

  return count(completed) == argc ? writtenArguments : completed;
}

struct Substitution::CollectRawTemplateArgument {
  Substitution& subst;

  [[nodiscard]] auto isInTemplateScope(Symbol* symbol) -> bool {
    return isEnclosedInDependentTemplate(subst.unit_, symbol->parent(),
                                         /*stopAtConcreteSpecialization=*/true);
  }

  auto operator()(ExpressionTemplateArgumentAST* ast)
      -> std::optional<CollectedArgument>;

  auto operator()(TypeTemplateArgumentAST* ast)
      -> std::optional<CollectedArgument>;
};

[[nodiscard]] auto appliesTypeOperators(TypeIdAST* typeId) -> bool {
  if (typeId->typeSpecifierList && typeId->typeSpecifierList->next) return true;
  auto declarator = typeId->declarator;
  if (!declarator) return false;
  if (declarator->ptrOpList || declarator->declaratorChunkList) return true;
  return declarator->coreDeclarator &&
         !ast_cast<ParameterPackAST>(declarator->coreDeclarator);
}

[[nodiscard]] auto injectedClassNameAsTemplate(TemplateArgumentAST* argument)
    -> Symbol* {
  auto typeArgument = ast_cast<TypeTemplateArgumentAST>(argument);
  if (!typeArgument || !typeArgument->typeId) return nullptr;
  if (appliesTypeOperators(typeArgument->typeId)) return nullptr;

  for (auto spec : ListView{typeArgument->typeId->typeSpecifierList}) {
    auto named = ast_cast<NamedTypeSpecifierAST>(spec);
    if (!named) continue;
    if (!ast_cast<NameIdAST>(named->unqualifiedId)) return nullptr;

    auto classSymbol = symbol_cast<ClassSymbol>(named->symbol);
    if (auto injected = symbol_cast<InjectedClassNameSymbol>(named->symbol))
      classSymbol = injected->classSymbol();
    if (!classSymbol) return nullptr;
    if (classSymbol->isSpecialization())
      return classSymbol->primaryTemplateSymbol();
    if (classSymbol->templateParameters()) return classSymbol;
    return nullptr;
  }

  return nullptr;
}

struct Substitution::MakeDefaultTemplateArgument {
  Substitution& subst;

  [[nodiscard]] auto substitutes() const -> bool {
    return subst.templateDecl_ && !subst.templateArguments_.empty();
  }

  [[nodiscard]] auto substituted(TypeIdAST* typeId, SourceLocation loc)
      -> TypeIdAST*;

  [[nodiscard]] auto substituted(ExpressionAST* expression, SourceLocation loc)
      -> ExpressionAST*;

  [[nodiscard]] auto typeArgument(TypeIdAST* typeId, SourceLocation loc)
      -> std::optional<TemplateArgument>;

  auto operator()(TemplateTypeParameterAST* parameter)
      -> std::optional<TemplateArgument>;

  auto operator()(NonTypeTemplateParameterAST* parameter)
      -> std::optional<TemplateArgument>;

  auto operator()(TypenameTypeParameterAST* parameter)
      -> std::optional<TemplateArgument> {
    return typeArgument(parameter->typeId, parameter->firstSourceLocation());
  }

  auto operator()(ConstraintTypeParameterAST* parameter)
      -> std::optional<TemplateArgument> {
    return typeArgument(parameter->typeId, parameter->firstSourceLocation());
  }
};

auto Substitution::MakeDefaultTemplateArgument::substituted(TypeIdAST* typeId,
                                                            SourceLocation loc)
    -> TypeIdAST* {
  if (!substitutes()) return typeId;
  if (typeId->type && !isDependent(subst.unit_, typeId)) return typeId;

  auto result = TemplateHead::of(subst.templateDecl_)
                    .substitute(subst.unit_, typeId, subst.templateArguments_);
  if (result && result->type) return result;

  subst.maybeReportDefaultArgumentSubstitutionFailure(loc);
  return nullptr;
}

auto Substitution::MakeDefaultTemplateArgument::substituted(
    ExpressionAST* expression, SourceLocation loc) -> ExpressionAST* {
  if (!substitutes()) return expression;
  if (!isDependent(subst.unit_, expression)) return expression;

  auto result =
      TemplateHead::of(subst.templateDecl_)
          .substitute(subst.unit_, expression, subst.templateArguments_);
  if (!result) subst.maybeReportDefaultArgumentSubstitutionFailure(loc);
  return result;
}

auto Substitution::MakeDefaultTemplateArgument::typeArgument(TypeIdAST* typeId,
                                                             SourceLocation loc)
    -> std::optional<TemplateArgument> {
  if (!typeId) {
    subst.maybeReportMissingTemplateArgument(loc);
    return std::nullopt;
  }

  auto argument = substituted(typeId, loc);
  if (!argument) return std::nullopt;

  if (!argument->type) {
    if (!isDependent(subst.unit_, typeId))
      subst.maybeReportMissingTemplateArgument(loc);
    return std::nullopt;
  }

  return subst.unit_->control()->getTypeArgumentSymbol(argument->type);
}

auto Substitution::MakeDefaultTemplateArgument::operator()(
    TemplateTypeParameterAST* parameter) -> std::optional<TemplateArgument> {
  if (!parameter->idExpression || !parameter->idExpression->symbol) {
    subst.maybeReportMissingTemplateArgument(parameter->firstSourceLocation());
    return std::nullopt;
  }
  return parameter->idExpression->symbol;
}

auto Substitution::MakeDefaultTemplateArgument::operator()(
    NonTypeTemplateParameterAST* parameter) -> std::optional<TemplateArgument> {
  const auto loc = parameter->firstSourceLocation();
  auto declaration = parameter->declaration;

  if (!declaration || !declaration->expression) {
    subst.maybeReportMissingTemplateArgument(loc);
    return std::nullopt;
  }

  auto argumentType = declaration->type;
  if (argumentType) {
    auto typeId =
        substituted(declaredTypeId(subst.unit_->arena(), declaration), loc);
    if (!typeId) return std::nullopt;
    argumentType = typeId->type;
  }

  auto expression = substituted(declaration->expression, loc);
  if (!expression) return std::nullopt;

  auto interp = ASTInterpreter{subst.unit_, parameter->symbol->parent()};
  auto value = interp.evaluate(expression);
  const auto isDependentValue = isDependent(subst.unit_, expression);

  if (!value && !isDependentValue) {
    subst.maybeReportInvalidConstantExpression(loc);
    return std::nullopt;
  }

  if (!argumentType ||
      (expression->type && isDependent(subst.unit_, argumentType)))
    argumentType = expression->type;

  if (!argumentType) {
    if (!isDependentValue) subst.maybeReportMalformedTemplateArgument(loc);
    return std::nullopt;
  }

  return subst.normalizeNonTypeArgument(
      parameter, NonTypeArgumentValue{.type = argumentType,
                                      .initializer = expression,
                                      .isConstexpr = true,
                                      .value = value});
}

auto Substitution::CollectRawTemplateArgument::operator()(
    ExpressionTemplateArgumentAST* ast) -> std::optional<CollectedArgument> {
  auto loc = ast->firstSourceLocation();

  auto expression = ast->expression;

  if (!expression) {
    subst.maybeReportMalformedTemplateArgument(loc);
    return std::nullopt;
  }

  auto unit = subst.unit_;
  auto control = unit->control();

  auto interp = ASTInterpreter{unit, ast->evaluationScope};

  const auto isDependent = isDependentTemplateArgument(subst.unit_, ast);

  auto value = isDependent ? std::nullopt : interp.evaluate(expression);

  if (!value.has_value()) {
    if (isDependent) {
      if (auto idExpr = ast_cast<IdExpressionAST>(expression)) {
        if (auto nttp = symbol_cast<NonTypeParameterSymbol>(idExpr->symbol)) {
          return nttp;
        }
        if (auto var = symbol_cast<VariableSymbol>(idExpr->symbol);
            var && !var->parent()) {
          return var;
        }
      }
      return NonTypeArgumentValue{.type = expression->type,
                                  .initializer = expression,
                                  .evaluationScope = ast->evaluationScope};
    }

    if (subst.valueDependsOnParameterType(expression)) {
      return NonTypeArgumentValue{.type = expression->type,
                                  .initializer = expression,
                                  .evaluationScope = ast->evaluationScope};
    }

    subst.maybeReportInvalidConstantExpression(loc);

    return std::nullopt;
  }

  auto argumentType = expression->type;

  if (argumentType && !subst.unit_->typeTraits().is_scalar(argumentType)) {
    argumentType = subst.unit_->typeTraits().add_pointer(expression->type);
  }

  return NonTypeArgumentValue{.type = argumentType,
                              .initializer = expression,
                              .evaluationScope = ast->evaluationScope,
                              .isConstexpr = true,
                              .value = value};
}

auto Substitution::CollectRawTemplateArgument::operator()(
    TypeTemplateArgumentAST* ast) -> std::optional<CollectedArgument> {
  if (!ast->typeId) {
    return std::nullopt;
  }

  auto loc = ast->firstSourceLocation();

  auto unit = subst.unit_;
  auto control = unit->control();

  for (auto spec : ListView{ast->typeId->typeSpecifierList}) {
    auto named = ast_cast<NamedTypeSpecifierAST>(spec);
    if (!named) continue;
    if (auto pack = symbol_cast<ParameterPackSymbol>(named->symbol))
      return pack;
    if (auto variable = symbol_cast<VariableSymbol>(named->symbol);
        variable && variable->isConstexpr()) {
      return variable;
    }
    if (!ast_cast<NameIdAST>(named->unqualifiedId)) break;
    if (appliesTypeOperators(ast->typeId)) break;
    if (auto alias = symbol_cast<TypeAliasSymbol>(named->symbol)) {
      if (alias->templateParameters()) return alias;
    }
    if (auto classSymbol = symbol_cast<ClassSymbol>(named->symbol)) {
      if (classSymbol->templateParameters()) return classSymbol;
    }
    if (auto templateParameter =
            symbol_cast<TemplateTypeParameterSymbol>(named->symbol)) {
      if (!cxx::isPackExpansion(ast->typeId)) return templateParameter;
      auto templateArgument = control->newTypeAliasSymbol(nullptr, {});
      templateArgument->setType(
          control->getPackExpansionType(templateParameter->type()));
      templateArgument->setWrittenTypeId(ast->typeId);
      return templateArgument;
    }
    break;
  }

  if (!ast->typeId->type) {
    if (isDependentTemplateArgument(subst.unit_, ast)) {
      auto templateArgument = control->newTypeAliasSymbol(nullptr, {});
      return templateArgument;
    }
    subst.maybeReportMalformedTemplateArgument(loc);
    return std::nullopt;
  }

  auto type = ast->typeId->type;
  if (cxx::isPackExpansion(ast->typeId))
    type = control->getPackExpansionType(type);

  return control->getTypeArgumentSymbol(type);
}

Substitution::Substitution(TranslationUnit* unit,
                           TemplateDeclarationAST* templateDecl,
                           List<TemplateArgumentAST*>* templateArgumentList,
                           bool argsComplete, bool fillDefaults)
    : unit_(unit),
      templateDecl_(templateDecl),
      templateArgumentList_(templateArgumentList),
      argsComplete_(argsComplete),
      fillDefaults_(fillDefaults) {
  doMake();
}

Substitution::Substitution(TranslationUnit* unit,
                           List<TemplateArgumentAST*>* templateArgumentList)
    : unit_(unit), templateArgumentList_(templateArgumentList) {}

auto Substitution::writtenTemplateArguments(
    TranslationUnit* unit, List<TemplateArgumentAST*>* templateArgumentList)
    -> std::optional<std::vector<TemplateArgument>> {
  Substitution subst{unit, templateArgumentList};
  if (!subst.collectWrittenArguments()) return std::nullopt;
  std::vector<TemplateArgument> arguments;
  arguments.reserve(subst.writtenArguments_.size());
  for (const auto& written : subst.writtenArguments_)
    arguments.push_back(subst.argumentSymbol(written.argument));
  return arguments;
}

auto Substitution::collectWrittenArguments() -> bool {
  const auto view = ListView{templateArgumentList_};
  writtenArguments_.reserve(std::ranges::distance(view));
  for (auto argument : view) {
    auto arg = visit(CollectRawTemplateArgument{*this}, argument);
    if (!arg.has_value()) return false;
    writtenArguments_.push_back(
        {.argument = *arg,
         .node = argument,
         .isPackExpansion = TemplateArguments::isPackExpansion(argument)});
  }
  return true;
}

auto Substitution::make(TranslationUnit* unit,
                        TemplateDeclarationAST* templateDecl,
                        List<TemplateArgumentAST*>* templateArgumentList,
                        bool argsComplete) -> std::optional<Substitution> {
  Substitution subst{unit, templateDecl, templateArgumentList, argsComplete};
  if (subst.hadError_) return std::nullopt;
  return std::optional<Substitution>{std::move(subst)};
}

auto Substitution::makePartial(TranslationUnit* unit,
                               TemplateDeclarationAST* templateDecl,
                               List<TemplateArgumentAST*>* templateArgumentList)
    -> std::optional<Substitution> {
  Substitution subst{unit, templateDecl, templateArgumentList, false, false};
  if (subst.hadError_) return std::nullopt;
  return std::optional<Substitution>{std::move(subst)};
}

void Substitution::doMake() {
  if (!templateDecl_) {
    cxx_runtime_error("no template declaration");
  }

  auto control = unit_->control();

  if (!collectWrittenArguments()) return;

  const ListView parameters{templateDecl_->templateParameterList};
  const int argCount = static_cast<int>(writtenArguments_.size());

  int packIndex = -1;
  int packSize = 0;
  int nonPackCount = 0;

  for (int i = 0; auto parameter : parameters) {
    if (!isPackParameter(parameter))
      ++nonPackCount;
    else if (packIndex < 0)
      packIndex = i;
    ++i;
  }

  if (packIndex >= 0) {
    packSize = argsComplete_ ? std::max(0, argCount - nonPackCount)
                             : std::max(0, argCount - packIndex);
  }

  int argumentIndex = 0;
  bool argumentCountIsKnown = true;

  auto deducedPackAt = [&](int index) -> ParameterPackSymbol* {
    if (index >= argCount) return nullptr;
    auto symbol = std::get_if<Symbol*>(&writtenArguments_[index].argument);
    if (!symbol) return nullptr;
    return symbol_cast<ParameterPackSymbol>(*symbol);
  };

  for (int i = 0; auto parameter : parameters) {
    const auto index = i++;

    if (isPackParameter(parameter)) {
      if (auto deducedPack = deducedPackAt(argumentIndex)) {
        ++argumentIndex;
        if (auto nonTypeParam =
                ast_cast<NonTypeTemplateParameterAST>(parameter)) {
          std::pmr::vector<Symbol*> elements{control->scratchMemory()};
          elements.reserve(deducedPack->elements().size());
          for (auto element : deducedPack->elements()) {
            auto symbol = normalizeNonTypeArgument(nonTypeParam, element);
            if (hadError_) return;
            elements.push_back(symbol);
          }
          templateArguments_.push_back(
              control->getPackArgumentSymbol(elements));
        } else {
          templateArguments_.push_back(deducedPack);
        }
        continue;
      }
      if (argumentIndex >= argCount) {
        templateArguments_.push_back(control->getPackArgumentSymbol({}));
        continue;
      }
    }

    if (index == packIndex) {
      std::pmr::vector<Symbol*> elements{control->scratchMemory()};
      elements.reserve(packSize);
      auto nonTypeParam = ast_cast<NonTypeTemplateParameterAST>(parameter);

      for (int k = 0; k < packSize && argumentIndex < argCount; ++k) {
        if (!checkArgumentKind(parameter, argumentIndex)) return;
        auto symbol = normalizeNonTypeArgument(
            nonTypeParam, argumentFor(parameter, argumentIndex++));
        if (hadError_) return;
        elements.push_back(symbol);
      }

      templateArguments_.push_back(control->getPackArgumentSymbol(elements));
      continue;
    }

    if (argumentIndex < argCount) {
      if (writtenArguments_[argumentIndex].isPackExpansion)
        argumentCountIsKnown = false;
      if (!checkArgumentKind(parameter, argumentIndex)) return;
      auto nonTypeParam = ast_cast<NonTypeTemplateParameterAST>(parameter);
      auto symbol = normalizeNonTypeArgument(
          nonTypeParam, argumentFor(parameter, argumentIndex++));
      if (hadError_) return;
      templateArguments_.push_back(symbol);
      continue;
    }

    if (!fillDefaults_ || !argumentCountIsKnown) break;

    if (auto defaultArg = getDefaultTemplateArgument(parameter)) {
      templateArguments_.push_back(defaultArg.value());
      continue;
    }

    hadError_ = true;
    return;
  }
}

auto Substitution::argumentFor(TemplateParameterAST* parameter, int index) const
    -> CollectedArgument {
  const auto& written = writtenArguments_[index];
  if (ast_cast<TemplateTypeParameterAST>(parameter)) {
    if (auto templateName = injectedClassNameAsTemplate(written.node))
      return templateName;
  }
  return written.argument;
}

auto Substitution::argumentSymbol(const CollectedArgument& argument) const
    -> Symbol* {
  if (auto symbol = std::get_if<Symbol*>(&argument)) return *symbol;
  return symbolOf(std::get<NonTypeArgumentValue>(argument));
}

auto Substitution::valueOf(VariableSymbol* variable) const
    -> NonTypeArgumentValue {
  NonTypeArgumentValue result{.type = variable->type(),
                              .initializer = variable->initializer(),
                              .isConstexpr = variable->isConstexpr(),
                              .value = variable->constValue()};
  if (!result.initializer) result.initializer = spelledInitializer(result);
  return result;
}

auto Substitution::spelledInitializer(const NonTypeArgumentValue& value) const
    -> ExpressionAST* {
  if (!isSpellableIntegerConstant(value)) return nullptr;
  return TemplateArguments{unit_}.integerLiteralExpression(
      std::get<ConstInt>(*value.value), value.type);
}

auto Substitution::isSpellableIntegerConstant(const NonTypeArgumentValue& value)
    -> bool {
  if (!value.type || !value.value) return false;
  auto integer = std::get_if<ConstInt>(&*value.value);
  return integer && integer->magnitudeFitsInUIntMax();
}

auto Substitution::symbolOf(const NonTypeArgumentValue& value) const
    -> Symbol* {
  auto control = unit_->control();

  if (isSpellableIntegerConstant(value))
    return control->getConstantArgumentSymbol(value.type, *value.value);

  auto symbol = control->newVariableSymbol(nullptr, {});
  symbol->setInitializer(value.initializer);
  symbol->setConstexpr(value.isConstexpr);
  symbol->setConstValue(value.value);
  symbol->setType(value.type);
  return symbol;
}

auto Substitution::checkArgumentKind(TemplateParameterAST* parameter, int index)
    -> bool {
  auto argument = writtenArguments_[index].node;
  if (matchesTemplateParameterKind(parameter, argument)) return true;
  error(argument->firstSourceLocation(),
        "template argument does not match the form of its template "
        "parameter");
  return false;
}

void Substitution::maybeReportInvalidConstantExpression(SourceLocation loc) {
  error(loc, "template argument is not a constant expression");
}

void Substitution::maybeReportDefaultArgumentSubstitutionFailure(
    SourceLocation loc) {
  if (hasDependentArguments()) return;
  error(loc, "substitution failure in default template argument");
}

auto Substitution::hasDependentArguments() const -> bool {
  return std::ranges::any_of(
      templateArguments_, [&](const TemplateArgument& argument) {
        return isDependentTemplateArgument(unit_, argument);
      });
}

void Substitution::maybeReportMalformedTemplateArgument(SourceLocation loc) {
  error(loc, "malformed template argument");
}

void Substitution::maybeReportMissingTemplateArgument(SourceLocation loc) {
  error(loc, "missing template argument");
}

void Substitution::error(SourceLocation loc, std::string message) {
  hadError_ = true;
  auto unit = unit_;
  if (!unit->config().checkTypes) return;
  unit->error(loc, std::move(message));
}

void Substitution::warning(SourceLocation loc, std::string message) {
  auto unit = unit_;
  if (!unit->config().checkTypes) return;
  unit->warning(loc, std::move(message));
}

auto Substitution::substitutedNonTypeParameterType(
    NonTypeTemplateParameterAST* parameter) -> std::optional<const Type*> {
  if (!parameter->declaration) return nullptr;

  if (!parameter->declaration->type) return nullptr;
  auto typeId = declaredTypeId(unit_->arena(), parameter->declaration);
  if (!isDependent(unit_, typeId)) return templateParameterType(typeId->type);
  if (templateArguments_.empty() || !templateDecl_)
    return templateParameterType(typeId->type);

  auto substituted = ASTRewriter::substituteDefaultTypeId(
      unit_, typeId, templateArguments_, templateDecl_->depth,
      substitutionScope(templateDecl_));

  if (!substituted || !substituted->type) {
    error(parameter->firstSourceLocation(),
          "substitution failure in the type of a non-type template "
          "parameter");
    return std::nullopt;
  }

  return templateParameterType(substituted->type);
}

auto Substitution::templateParameterType(const Type* declaredType) const
    -> const Type* {
  return unqualified_type(
      TypeTraits::adjusted_parameter_type(unit_->control(), declaredType));
}

auto Substitution::normalizeNonTypeArgument(
    NonTypeTemplateParameterAST* parameter, const CollectedArgument& argument)
    -> Symbol* {
  if (!parameter) return argumentSymbol(argument);

  auto parameterType = substitutedNonTypeParameterType(parameter);
  if (!parameterType) return argumentSymbol(argument);

  auto unit = unit_;

  NonTypeArgumentValue normalized;

  if (auto written = std::get_if<NonTypeArgumentValue>(&argument)) {
    normalized = *written;
  } else {
    auto symbol = std::get<Symbol*>(argument);
    auto variableArgument = symbol_cast<VariableSymbol>(symbol);

    if (!variableArgument) {
      auto typeAliasArgument = symbol_cast<TypeAliasSymbol>(symbol);
      if (!typeAliasArgument || !typeAliasArgument->type()) return symbol;
      if (typeAliasArgument->templateParameters()) return symbol;
      if (!isDependent(unit, typeAliasArgument->type())) return symbol;
      if (type_cast<ClassType>(typeAliasArgument->type())) return symbol;

      NonTypeArgumentValue placeholder;
      placeholder.type = typeAliasArgument->type();
      if (parameter->declaration && parameter->declaration->type)
        placeholder.type = parameter->declaration->type;
      return symbolOf(placeholder);
    }

    normalized = valueOf(variableArgument);
  }

  const Type* targetType = normalized.type;

  if (!type_cast<TypeParameterType>(targetType) &&
      !type_cast<TemplateTypeParameterType>(targetType)) {
    if (parameter->declaration && parameter->declaration->type) {
      const Type* declaredType = parameter->declaration->type;
      auto typeSpecifier =
          parameter->declaration->typeSpecifierList
              ? parameter->declaration->typeSpecifierList->value
              : nullptr;
      auto deducedClass =
          normalized.initializer
              ? ClassTemplateArgumentDeduction::placeholderClassTemplate(
                    typeSpecifier, substitutionScope(templateDecl_))
              : nullptr;
      if (deducedClass) {
        targetType = TypeChecker{unit}.deduceClassTemplateSpecialization(
            typeSpecifier, {normalized.initializer}, false, true,
            normalized.initializer->firstSourceLocation());
      } else if (containsPlaceholderType(declaredType)) {
        auto checker = TypeChecker{unit};
        if (auto initializer = normalized.initializer) {
          targetType = checker.deducePlaceholderType(declaredType, initializer);
        } else {
          targetType = checker.deduceAutoType(declaredType, targetType);
        }
      } else if (*parameterType &&
                 !type_cast<UnresolvedNameType>(*parameterType) &&
                 !isDependent(unit, *parameterType)) {
        targetType = *parameterType;
      }
    }
  }

  normalized.type = targetType;

  if (rejectsConstantTemplateParameterType(parameter, normalized))
    return nullptr;

  convertNonTypeArgument(normalized, targetType);
  if (hadError_) return nullptr;

  if (normalized.value) {
    auto valid = unit_->typeTraits().is_constant_template_argument(
        *normalized.value, normalized.type);
    auto location = normalized.initializer
                        ? normalized.initializer->firstSourceLocation()
                        : parameter->firstSourceLocation();
    if (valid && unqualified_cast<ClassType>(normalized.type)) {
      auto object = initializeTemplateParameterObject(
          unit_, normalized.type, *normalized.value, location,
          substitutionScope(templateDecl_));
      if (object) return object;
      valid = false;
    }
    if (!valid) {
      maybeReportInvalidConstantExpression(location);
      return nullptr;
    }
  }

  if (lacksConvertedValue(normalized)) {
    maybeReportInvalidConstantExpression(
        normalized.initializer->firstSourceLocation());
  }

  return symbolOf(normalized);
}

auto Substitution::initializeTemplateParameterObject(
    TranslationUnit* unit, const Type* type, const ConstValue& argument,
    SourceLocation location, ScopeSymbol* scope) -> VariableSymbol* {
  auto traits = unit->typeTraits();
  if (!unqualified_cast<ClassType>(type) || !traits.is_structural(type))
    return nullptr;
  type = traits.add_const(traits.remove_cv(type));
  if (!traits.is_constant_template_argument(argument, type)) return nullptr;

  VariableSymbol candidate{nullptr};
  candidate.setType(type);
  candidate.setStatic(true);
  candidate.setConstexpr(true);
  candidate.setConstValue(cloneValue(argument));

  Arena arena;
  auto source = IdExpressionAST::create(&arena);
  source->symbol = &candidate;
  source->type = type;
  source->valueCategory = ValueCategory::kLValue;
  ExpressionAST* initializer = source;

  VariableSymbol parameterObject{nullptr};
  parameterObject.setType(type);
  parameterObject.setStatic(true);
  parameterObject.setConstexpr(true);
  auto checker = TypeChecker{unit};
  checker.setScope(scope ? scope : unit->globalScope());
  InitContext context{checker};
  auto entity = InitializedEntity::variable(type, &parameterObject, location);
  auto sequence = initialize(
      context, entity, InitializationKind::kCopyInitialization, initializer);
  if (sequence.status != InitializationStatus::kComplete) return nullptr;

  auto interpreter = ASTInterpreter{unit, scope};
  auto value = interpreter.initializationValue(
      &parameterObject, sequence.constructor, initializer);
  if (!value || !equivalent_values(*value, argument)) return nullptr;
  if (!traits.is_constant_template_argument(*value, type)) return nullptr;
  return unit->control()->getTemplateParameterObject(type, *value);
}

auto Substitution::rejectsConstantTemplateParameterType(
    NonTypeTemplateParameterAST* parameter,
    const NonTypeArgumentValue& argument) -> bool {
  auto declaredType =
      parameter->declaration ? parameter->declaration->type : nullptr;
  if (!declaredType || !argument.type) return false;
  if (!isDependent(unit_, declaredType) &&
      !containsPlaceholderType(declaredType))
    return false;
  if (isDependent(unit_, argument.type)) return false;
  if (unit_->typeTraits().is_permitted_constant_template_parameter_type(
          argument.type))
    return false;
  auto location = argument.initializer
                      ? argument.initializer->firstSourceLocation()
                      : parameter->firstSourceLocation();
  error(location, std::format("type '{}' is not permitted for a constant "
                              "template parameter",
                              to_diag_string(argument.type)));
  return true;
}

auto Substitution::valueDependsOnParameterType(ExpressionAST* expression) const
    -> bool {
  if (!expression->type) return false;
  if (is_glvalue(expression)) return true;
  return unit_->typeTraits().is_class_or_union(expression->type);
}

auto Substitution::lacksConvertedValue(
    const NonTypeArgumentValue& argument) const -> bool {
  if (argument.value) return false;
  auto initializer = argument.initializer;
  if (!initializer || !valueDependsOnParameterType(initializer)) return false;
  return !isDependent(unit_, initializer);
}

namespace {}  // namespace

namespace {

[[nodiscard]] auto convertedConstantFailureMessage(
    ConvertedConstantFailure failure, const Type* from, const Type* to)
    -> std::string {
  switch (failure) {
    case ConvertedConstantFailure::kNoConversion:
      return std::format(
          "template argument of type '{}' cannot be converted to '{}'",
          to_diag_string(from), to_diag_string(to));
    case ConvertedConstantFailure::kNarrowing:
      return std::format(
          "narrowing conversion from '{}' to '{}' in converted constant "
          "expression",
          to_diag_string(from), to_diag_string(to));
    case ConvertedConstantFailure::kDisallowedConversion:
      return std::format(
          "template argument of type '{}' cannot be converted to '{}' in a "
          "converted constant expression",
          to_diag_string(from), to_diag_string(to));
  }
  return {};
}

}  // namespace

void Substitution::bindReferenceArgument(NonTypeArgumentValue& argument,
                                         const Type* targetType) {
  argument.value = std::nullopt;

  auto expression = argument.initializer;
  auto converted = expression;
  TypeChecker checker{unit_};
  if (argument.evaluationScope) checker.setScope(argument.evaluationScope);
  if (!checker.implicit_conversion(converted, targetType)) return;
  if (!isConvertedConstantSequence(converted, unit_->typeTraits())) return;

  auto address = ASTInterpreter{unit_}.evaluateAddress(converted);
  if (!address.has_value()) return;

  argument.initializer = converted;
  argument.isConstexpr = true;
  argument.value = std::move(address);
}

void Substitution::convertNonTypeArgument(NonTypeArgumentValue& argument,
                                          const Type* targetType) {
  if (!targetType) return;

  auto traits = unit_->typeTraits();
  if (isDependent(unit_, targetType)) return;

  auto expression = argument.initializer;
  if (!expression || !expression->type) return;
  if (isDependent(unit_, expression)) return;

  if (traits.is_reference(targetType)) {
    bindReferenceArgument(argument, targetType);
    if (!argument.value)
      maybeReportInvalidConstantExpression(expression->firstSourceLocation());
    return;
  }

  if (traits.is_same(traits.remove_cv(expression->type),
                     traits.remove_cv(targetType)))
    return;

  auto overload = traits.overload_set_operand(expression->type);
  if (argument.value && is_prvalue(expression) && !overload.type)
    expression = ConstExpressionAST::create(
        unit_->arena(), expression,
        unit_->arena()->make<ConstValue>(*argument.value), false,
        ConstantEvaluationKind::kNone, nullptr, expression->valueCategory,
        expression->type);

  StandardConversion conversions{unit_};
  if (argument.evaluationScope)
    conversions.setAccessingScope(argument.evaluationScope);
  auto converted =
      conversions.convertedConstantExpression(expression, targetType);
  if (!converted) {
    error(expression->firstSourceLocation(),
          convertedConstantFailureMessage(converted.error(), expression->type,
                                          targetType));
    return;
  }

  auto interp = ASTInterpreter{unit_};
  auto value = interp.evaluate(*converted);
  if (!value.has_value()) return;

  argument.initializer = *converted;
  argument.isConstexpr = true;
  argument.value = value;
}

auto Substitution::getDefaultTemplateArgument(TemplateParameterAST* parameter)
    -> std::optional<TemplateArgument> {
  if (!parameter) return std::nullopt;
  auto provider = default_template_argument(parameter->symbol);
  if (!provider) return std::nullopt;
  return visit(MakeDefaultTemplateArgument{*this}, provider);
}
}  // namespace cxx
