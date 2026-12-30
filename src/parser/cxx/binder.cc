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
#include <cxx/attributes.h>
#include <cxx/binder.h>
#include <cxx/control.h>
#include <cxx/decl.h>
#include <cxx/decl_specs.h>
#include <cxx/dependent_types.h>
#include <cxx/device_profile_limits.h>
#include <cxx/external_name_encoder.h>
#include <cxx/function_body.h>
#include <cxx/function_body_warnings.h>
#include <cxx/lambda_captures.h>
#include <cxx/literals.h>
#include <cxx/memory_layout.h>
#include <cxx/name_lookup.h>
#include <cxx/names.h>
#include <cxx/preprocessor.h>
#include <cxx/standard_conversion.h>
#include <cxx/substitution.h>
#include <cxx/symbols.h>
#include <cxx/template_argument_deduction.h>
#include <cxx/template_equivalence.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/util.h>
#include <cxx/views/symbols.h>

#include <algorithm>
#include <array>
#include <format>

namespace cxx {
namespace {

auto redeclarationTypesEquivalent(TranslationUnit* unit,
                                  const Type* existingType,
                                  const Type* incomingType,
                                  bool ignoresArrayBound = true) -> bool;
}  // namespace

auto Binder::DiscriminatorKeyHash::operator()(const DiscriminatorKey& key) const
    -> std::size_t {
  std::size_t seed = 0;
  hash_combine(seed, key.context);
  hash_combine(seed, key.sequence);
  hash_combine(seed, key.name);
  hash_combine(seed, key.signature);
  return seed;
}

auto Binder::discriminatorMark() const -> std::size_t {
  return discriminatorLog_.size();
}

void Binder::rewindDiscriminators(std::size_t mark) {
  while (discriminatorLog_.size() > mark) {
    auto entry = discriminatorLog_.back();
    discriminatorLog_.pop_back();
    if (--entry->second == 0) discriminatorCounts_.erase(entry->first);
  }
}

auto Binder::nextDiscriminator(DiscriminatorKey key) -> int {
  if (speculationDepth_) {
    recordSpeculativeMutation(
        [this, mark = discriminatorMark()] { rewindDiscriminators(mark); });
  }
  auto [entry, inserted] = discriminatorCounts_.try_emplace(std::move(key), 0);
  discriminatorLog_.push_back(&*entry);
  return entry->second++;
}

struct Binder::NextDiscriminator {
  Binder& binder;

  [[nodiscard]] auto operator()(ClassSymbol* symbol) const -> int {
    if (symbol->isClosureType()) return closureNumber(symbol);
    return typeNumber(symbol);
  }

  [[nodiscard]] auto operator()(EnumSymbol* symbol) const -> int {
    return typeNumber(symbol);
  }

  [[nodiscard]] auto operator()(ScopedEnumSymbol* symbol) const -> int {
    return typeNumber(symbol);
  }

  [[nodiscard]] auto operator()(VariableSymbol* symbol) const -> int {
    if (symbol->isExtern()) return 0;
    auto traits = binder.unit_->typeTraits();
    if (!traits.has_static_storage_duration(symbol) &&
        !traits.has_thread_storage_duration(symbol))
      return 0;
    return localEntityNumber(symbol, DiscriminatorSequence::kLocalVariable);
  }

  [[nodiscard]] auto operator()(LambdaSymbol* lambda) const -> int {
    auto context = lambda->manglingContext();
    if (!context || isTemplatedContext(context)) return 0;
    return binder.nextDiscriminator(
        {.context = context,
         .sequence = DiscriminatorSequence::kClosureType,
         .signature =
             ExternalNameEncoder{binder.unit_}.encodeLambdaSignature(lambda)});
  }

  [[nodiscard]] auto operator()(Symbol*) const -> int { return 0; }

  [[nodiscard]] auto isTemplatedContext(Symbol* context) const -> bool {
    auto scope = symbol_cast<ScopeSymbol>(context);
    if (!scope) scope = context->parent();
    return isEnclosedInDependentTemplate(binder.unit_, scope,
                                         /*stopAtConcreteSpecialization=*/true);
  }

  [[nodiscard]] auto closureNumber(ClassSymbol* closure) const -> int {
    if (auto context = closure_mangling_context(closure)) {
      return binder.nextDiscriminator(
          {.context = context,
           .sequence = DiscriminatorSequence::kClosureType,
           .signature = ExternalNameEncoder{binder.unit_}.encodeLambdaSignature(
               closure->functionCallOperator())});
    }

    if (auto function = closure->enclosingFunction()) {
      return binder.nextDiscriminator(
          {.context = function,
           .sequence = DiscriminatorSequence::kClosureType});
    }

    return binder.unit_->nextUniqueClosureNumber();
  }

  [[nodiscard]] auto typeNumber(Symbol* type) const -> int {
    if (type->name())
      return localEntityNumber(type, DiscriminatorSequence::kLocalType);

    return binder.nextDiscriminator(
        {.context = unnamedTypeContext(type),
         .sequence = DiscriminatorSequence::kUnnamedType});
  }

  [[nodiscard]] auto localEntityNumber(Symbol* symbol,
                                       DiscriminatorSequence sequence) const
      -> int {
    if (symbol->parent()->isClass()) return 0;
    auto function = symbol->enclosingFunction();
    if (!function) return 0;
    return binder.nextDiscriminator(
        {.context = function, .sequence = sequence, .name = symbol->name()});
  }

  [[nodiscard]] static auto unnamedTypeContext(Symbol* type) -> Symbol* {
    auto parent = type->parent();
    if (parent->isClass()) return parent;
    if (auto function = type->enclosingFunction()) return function;
    return parent;
  }
};

void Binder::assignDiscriminator(Symbol* symbol) {
  symbol->setDiscriminator(visit(NextDiscriminator{*this}, symbol));
}

namespace {

[[nodiscard]] auto closure_declaring_scope(ScopeSymbol* scope) -> ScopeSymbol* {
  while (scope && !scope->isBlock() && !scope->isClassOrNamespace())
    scope = scope->parent();
  return scope;
}

struct LambdaOfScope {
  [[nodiscard]] auto operator()(LambdaSymbol* lambda) const -> LambdaSymbol* {
    return lambda;
  }

  [[nodiscard]] auto operator()(ClassSymbol* classSymbol) const
      -> LambdaSymbol* {
    return classSymbol->closureLambda();
  }

  [[nodiscard]] auto operator()(FunctionSymbol* function) const
      -> LambdaSymbol* {
    auto closure = symbol_cast<ClassSymbol>(function->parent());
    return closure ? (*this)(closure) : nullptr;
  }

  [[nodiscard]] auto operator()(Symbol*) const -> LambdaSymbol* {
    return nullptr;
  }
};

struct LambdaOfParameter {
  [[nodiscard]] auto operator()(ParameterSymbol* parameter) const
      -> LambdaSymbol* {
    auto parameters = parameter->parent();
    if (!parameters || !parameters->parent()) return nullptr;
    return visit(LambdaOfScope{}, parameters->parent());
  }

  [[nodiscard]] auto operator()(Symbol*) const -> LambdaSymbol* {
    return nullptr;
  }
};

}  // namespace

auto Binder::writtenDefaultArgumentOwner(Symbol* parameter) -> Symbol* {
  if (!parameter) return nullptr;
  auto lambda = visit(LambdaOfParameter{}, parameter);
  if (!lambda) return parameter;
  return lambda->initializerOwner();
}

Binder::InitializerGuard::InitializerGuard(Binder* binder, Symbol* owner)
    : binder_(binder),
      savedOwner_(binder->initializerOwner_),
      savedScope_(binder->initializerScope_) {
  if (is_block_variable(owner)) owner = nullptr;
  binder_->initializerOwner_ = owner;
  binder_->initializerScope_ =
      owner ? closure_declaring_scope(binder_->scope()) : nullptr;
}

Binder::InitializerGuard::~InitializerGuard() {
  binder_->initializerOwner_ = savedOwner_;
  binder_->initializerScope_ = savedScope_;
}

Binder::Binder(TranslationUnit* unit) : unit_(unit), traits(unit) {
  if (isC()) linkageSpecification_ = LanguageKind::kC;
}

auto Binder::translationUnit() const -> TranslationUnit* { return unit_; }

auto Binder::control() const -> Control* { return unit_->control(); }

auto Binder::declaresVariableLengthArray(DeclaratorAST* declarator,
                                         const Type* type) const -> bool {
  if (!traits.is_variable_length_array(type)) return false;
  if (!declarator) return true;
  return !unit_->diagnosticsClient()->hasErrorWithin(
      declarator->firstSourceLocation(), declarator->lastSourceLocation());
}

auto Binder::isC() const -> bool {
  return unit_->language() == LanguageKind::kC;
}

auto Binder::isCxx() const -> bool {
  return unit_->language() == LanguageKind::kCXX;
}

auto Binder::reportErrors() const -> bool { return reportErrors_; }

void Binder::setReportErrors(bool reportErrors) {
  reportErrors_ = reportErrors;
}

void Binder::error(SourceLocation loc, std::string message) {
  if (!reportErrors_) return;
  if (!unit_->config().checkTypes) return;
  unit_->error(loc, std::move(message));
}

void Binder::warning(SourceLocation loc, std::string message) {
  if (!reportErrors_) return;
  if (!unit_->config().checkTypes) return;
  unit_->warning(loc, std::move(message));
}

void Binder::note(SourceLocation loc, std::string message) {
  if (!reportErrors_) return;
  if (!unit_->config().checkTypes) return;
  unit_->note(loc, std::move(message));
}

auto Binder::inTemplate() const -> bool {
  return inTemplate_ || explicitTemplateHeadDepth_ > 0 ||
         retainsEnclosingTemplateLevels_;
}

void Binder::enterExplicitTemplateHead() { ++explicitTemplateHeadDepth_; }

void Binder::leaveExplicitTemplateHead() { --explicitTemplateHeadDepth_; }

void Binder::enterExplicitInstantiation(bool isDefinition) {
  ++explicitInstantiationDepth_;
  explicitInstantiationIsDefinition_ = isDefinition;
  unit_->enterSuppressAccessChecks();
}

void Binder::leaveExplicitInstantiation() {
  --explicitInstantiationDepth_;
  unit_->leaveSuppressAccessChecks();
}

auto Binder::inExplicitInstantiation() const -> bool {
  return explicitInstantiationDepth_ > 0;
}

auto Binder::inExplicitInstantiationDefinition() const -> bool {
  return inExplicitInstantiation() && explicitInstantiationIsDefinition_;
}

void Binder::setRetainsEnclosingTemplateLevels(bool value) {
  retainsEnclosingTemplateLevels_ = value;
}

void Binder::finishAutoReturnType(FunctionSymbol* functionSymbol,
                                  FunctionBodyAST* functionBody) {
  auto statement = body_statement(functionBody);
  if (!functionSymbol || !statement) return;
  TypeChecker check{unit_};
  check.setScope(functionSymbol);
  check.setReportErrors(reportErrors_);
  check.check_closing_brace(functionSymbol, statement->rbraceLoc);
}

auto Binder::currentTemplateParameters() const -> TemplateParametersSymbol* {
  auto templateParameters = symbol_cast<TemplateParametersSymbol>(scope());
  return templateParameters;
}

auto Binder::isInstantiating() const -> bool {
  return instantiatingSymbol_ != nullptr;
}

auto Binder::instantiatingSymbol() const -> Symbol* {
  return instantiatingSymbol_;
}

void Binder::setInstantiatingSymbol(Symbol* symbol) {
  instantiatingSymbol_ = symbol;
}

auto Binder::instantiationLoc() const -> SourceLocation {
  return instantiationLoc_;
}

void Binder::setInstantiationLoc(SourceLocation loc) {
  instantiationLoc_ = loc;
}

auto Binder::declaringScope() const -> ScopeSymbol* {
  auto scope = scope_;
  while (scope && scope->isTemplateParameters()) scope = scope->parent();
  return scope;
}

auto Binder::classBeingDefined() const -> ClassSymbol* {
  if (classBodyStack_.empty()) return nullptr;
  return classBodyStack_.back().classSymbol;
}

auto Binder::currentAccessSpecifier() const -> AccessSpecifier {
  if (classBodyStack_.empty()) return AccessSpecifier::kPublic;
  return classBodyStack_.back().accessSpecifier;
}

auto Binder::defaultAccessSpecifier() const -> AccessSpecifier {
  if (classBodyStack_.empty()) return AccessSpecifier::kPublic;
  return classBodyStack_.back().defaultAccessSpecifier;
}

void Binder::setCurrentAccessSpecifier(AccessSpecifier accessSpecifier) {
  if (classBodyStack_.empty()) return;
  classBodyStack_.back().accessSpecifier = accessSpecifier;
}

void Binder::applyAccessSpecifier(Symbol* symbol) const {
  if (!symbol) return;
  if (symbol_cast<ClassSymbol>(symbol->parent()) != classBeingDefined()) return;
  symbol->setAccessSpecifier(currentAccessSpecifier());
}

namespace {
template <typename S>
void applyTemplateHead(Binder& binder, S* symbol,
                       TemplateDeclarationAST* templateHead) {
  if (!symbol) return;

  if (templateHead) {
    binder.mergeTemplateParameterDefaults(
        symbol->canonical()->templateParameters(), templateHead->symbol);
  }

  binder.setSpeculativeValue(symbol->templateDeclaration(), templateHead,
                             [symbol](TemplateDeclarationAST* value) {
                               symbol->setTemplateDeclaration(value);
                             });

  if (!templateHead) return;

  binder.setSpeculativeValue(symbol->templateParameters(), templateHead->symbol,
                             [symbol](TemplateParametersSymbol* value) {
                               symbol->setTemplateParameters(value);
                             });
  binder.checkDefaultTemplateArgumentOnPack(templateHead->symbol);
}
}  // namespace

void Binder::setTemplateHead(FunctionSymbol* symbol,
                             TemplateDeclarationAST* templateHead) {
  if (!symbol) return;
  const auto wasTemplated = is_templated_function(symbol);
  applyTemplateHead(*this, symbol, templateHead);
  if (!wasTemplated) rejectKernelTemplate(symbol);
}

void Binder::setTemplateHead(VariableSymbol* symbol,
                             TemplateDeclarationAST* templateHead) {
  applyTemplateHead(*this, symbol, templateHead);
}

void Binder::setTemplateHead(TypeAliasSymbol* symbol,
                             TemplateDeclarationAST* templateHead) {
  applyTemplateHead(*this, symbol, templateHead);
}

void Binder::setTemplateHead(ClassSymbol* symbol,
                             TemplateDeclarationAST* templateHead) {
  applyTemplateHead(*this, symbol, templateHead);
}

auto Binder::declaresClassTemplate(TemplateDeclarationAST* templateHead,
                                   ClassSymbol* enclosingClass) -> bool {
  if (!templateHead || !templateHead->templateParameterList) return false;
  if (!enclosingClass) return true;
  const auto consumedHeads =
      std::ssize(enclosingClass->enclosingClassTemplates());
  return templateHead->depth + 1 > consumedHeads;
}

auto Binder::isDeclaredOnlyByDependentFriends(ClassSymbol* classSymbol) const
    -> bool {
  return classSymbol->isFriend() &&
         !classSymbol->hasNonDependentFriendDeclaration();
}

auto Binder::checkClassRedeclaration(ClassSymbol* found,
                                     bool redeclaresClassTemplate,
                                     SourceLocation location)
    -> ClassRedeclaration {
  auto canonical = found->canonical();
  const auto declaredAsClassTemplate = canonical->isTemplatePattern();
  if (declaredAsClassTemplate == redeclaresClassTemplate)
    return ClassRedeclaration::kSameEntity;
  if (isDeclaredOnlyByDependentFriends(canonical))
    return ClassRedeclaration::kDistinctEntity;
  const auto name = to_diag_string(found->name());
  if (declaredAsClassTemplate) {
    error(location,
          std::format("class template '{}' redeclared as a non-template class",
                      name));
  } else {
    error(location,
          std::format("non-template class '{}' redeclared as a class template",
                      name));
  }
  note(canonical->location(), "previous declaration is here");
  return ClassRedeclaration::kIllFormed;
}

void Binder::mergeClassTemplateHead(ClassSymbol* symbol,
                                    TemplateDeclarationAST* templateHead) {
  if (!symbol->templateParameters()) {
    setTemplateHead(symbol, templateHead);
    return;
  }

  mergeTemplateParameterDefaults(symbol->templateParameters(),
                                 templateHead->symbol);
  checkDefaultTemplateArgumentOnPack(symbol->templateParameters());
}

void Binder::checkTemplateParameterDefaultOrder(
    TemplateParametersSymbol* parameters) {
  if (!parameters) return;

  Symbol* defaulted = nullptr;

  for (auto parameter : parameters->members()) {
    if (default_template_argument(parameter)) {
      defaulted = parameter;
      continue;
    }

    if (!defaulted) continue;

    if (is_template_parameter_pack(parameter)) continue;

    error(parameter->location(),
          "template parameter missing a default argument");
    note(defaulted->location(),
         "previous default template argument defined here");
    return;
  }
}

void Binder::checkDefaultTemplateArgumentOnPack(
    TemplateParametersSymbol* parameters) {
  if (!parameters) return;

  for (auto parameter : parameters->members()) {
    if (!is_template_parameter_pack(parameter)) continue;
    if (!default_template_argument(parameter)) continue;

    error(parameter->location(),
          "a template parameter pack cannot have a default argument");
    return;
  }
}

void Binder::rejectDefaultTemplateArguments(
    TemplateDeclarationAST* templateHead, std::string message) {
  if (!templateHead) return;

  for (auto parameter : ListView{templateHead->templateParameterList}) {
    if (!hasWrittenDefaultTemplateArgument(parameter)) continue;
    error(parameter->firstSourceLocation(), std::move(message));
    return;
  }
}

void Binder::copyDefaultArguments(FunctionParametersSymbol* from,
                                  FunctionParametersSymbol* to) {
  if (!from || !to || from == to) return;

  auto sources = from->members() | views::parameters;
  auto targets = to->members() | views::parameters;

  auto sourceIt = sources.begin();
  auto targetIt = targets.begin();

  for (; sourceIt != sources.end() && targetIt != targets.end();
       ++sourceIt, ++targetIt) {
    auto source = *sourceIt;
    auto target = *targetIt;

    if (target->hasDefaultArgument()) continue;
    if (!source->hasDefaultArgument()) continue;

    inheritDefaultArgument(target, source);
  }
}

void Binder::inheritDefaultArgument(ParameterSymbol* target,
                                    ParameterSymbol* source) {
  auto origin = source->defaultArgumentSource();
  if (!origin) origin = source;
  setSpeculativeValue(target->defaultArgumentSource(), origin,
                      [target](ParameterSymbol* value) {
                        target->setDefaultArgumentSource(value);
                      });
  if (auto expression = source->defaultArgument()) {
    setSpeculativeValue(
        target->defaultArgument(), expression,
        [target](ExpressionAST* value) { target->setDefaultArgument(value); });
    setSpeculativeValue(target->hasImmediateEscalatingDefaultArgument(),
                        source->hasImmediateEscalatingDefaultArgument(),
                        [target](bool value) {
                          target->setImmediateEscalatingDefaultArgument(value);
                        });
    setSpeculativeValue(
        target->hasIllFormedDefaultArgument(),
        source->hasIllFormedDefaultArgument(),
        [target](bool value) { target->setIllFormedDefaultArgument(value); });
    return;
  }
}

auto Binder::declaresDefaultTemplateArgument(Symbol* parameter) -> bool {
  auto defaultArgument = default_template_argument(parameter);
  return defaultArgument && defaultArgument->symbol == parameter;
}

void Binder::mergeTemplateParameterDefaults(
    TemplateParametersSymbol* accumulated, TemplateParametersSymbol* incoming) {
  if (!accumulated || !incoming) return;
  if (accumulated == incoming) return;

  const auto& previousParameters = accumulated->members();
  const auto& currentParameters = incoming->members();
  const auto count =
      std::min(previousParameters.size(), currentParameters.size());

  for (std::size_t index = 0; index < count; ++index) {
    auto previous = previousParameters[index];
    auto current = currentParameters[index];
    auto previousDefault = default_template_argument(previous);
    auto currentDefault = default_template_argument(current);

    if (previousDefault == currentDefault) continue;

    if (!declaresDefaultTemplateArgument(current)) {
      if (!previousDefault) continue;
      setSpeculativeValue(currentDefault, previousDefault,
                          [current](TemplateParameterAST* value) {
                            set_default_template_argument(current, value);
                          });
      continue;
    }

    if (!previousDefault) {
      setSpeculativeValue(previousDefault, currentDefault,
                          [previous](TemplateParameterAST* value) {
                            set_default_template_argument(previous, value);
                          });
      continue;
    }

    error(current->location(), "redefinition of default template argument");
    note(previous->location(), "previous definition is here");
  }
}

auto Binder::scopeForBlockDecl(ScopeSymbol* scope) const -> ScopeSymbol* {
  if (scope && scope->isBlock()) {
    if (auto ns = scope->enclosingNamespace()) return ns;
  }
  return scope;
}

void Binder::nameDeclarations(UsingDeclarationSymbol* usingDeclaration,
                              Symbol* target) {
  usingDeclaration->setTarget(target);
  std::vector<FunctionSymbol*> functions;
  addLookupCandidates(functions, target);
  usingDeclaration->setIntroducedFunctions(std::move(functions));
}

void Binder::injectUsing(ScopeSymbol* scope, const Name* name, Symbol* target,
                         SourceLocation loc) {
  auto u = control()->newUsingDeclarationSymbol(scope, loc);
  u->setName(name);
  nameDeclarations(u, target);
  if (target) u->setType(target->type());
  if (!symbol_cast<FunctionSymbol>(target)) {
    scope->addSymbol(u);
    return;
  }
  overloadSetFor(scope, name, loc)->addUsingDeclaration(u);
}

auto Binder::scope() const -> ScopeSymbol* { return scope_; }

void Binder::setScope(ScopeSymbol* scope) {
  scope_ = scope;
  inTemplate_ = isEnclosedInDependentTemplate(
      unit_, scope_, /*stopAtConcreteSpecialization=*/true);
}

auto Binder::changeLinkageSpecification(std::optional<LanguageKind> linkage)
    -> std::optional<LanguageKind> {
  std::swap(linkageSpecification_, linkage);
  return linkage;
}

auto Binder::declaredLanguageLinkage(Symbol* declared) const
    -> std::optional<LanguageKind> {
  if (!linkageSpecification_) return std::nullopt;
  if (!unit_->typeTraits().has_language_linkage(declared)) return std::nullopt;
  return linkageSpecification_;
}

void Binder::checkLanguageLinkageRedeclaration(
    Symbol* redeclaration, Symbol* canonical, LanguageKind entityLinkage,
    std::optional<LanguageKind> declaredLinkage) {
  if (!declaredLinkage || *declaredLinkage == entityLinkage) return;
  if (!unit_->typeTraits().has_language_linkage(canonical)) return;
  error(redeclaration->location(),
        std::format("declarations of '{}' give it different language linkages",
                    to_diag_string(redeclaration->name())));
  note(canonical->location(), "previous declaration is here");
}

auto Binder::enterBlock(SourceLocation loc) -> BlockSymbol* {
  auto blockSymbol = control()->newBlockSymbol(scope_, loc);
  scope_->addSymbol(blockSymbol);
  setScope(blockSymbol);
  return blockSymbol;
}

namespace {
struct FunctionOfBody {
  [[nodiscard]] auto operator()(FunctionSymbol* function) const
      -> FunctionSymbol* {
    return function;
  }

  [[nodiscard]] auto operator()(FunctionParametersSymbol* parameters) const
      -> FunctionSymbol* {
    return symbol_cast<FunctionSymbol>(parameters->parent());
  }

  [[nodiscard]] auto operator()(ClassSymbol* classSymbol) const
      -> FunctionSymbol* {
    if (!classSymbol->isClosureType()) return nullptr;
    return classSymbol->functionCallOperator();
  }

  [[nodiscard]] auto operator()(LambdaSymbol* lambda) const -> FunctionSymbol* {
    if (!lambda->closureType()) return nullptr;
    return (*this)(lambda->closureType());
  }

  [[nodiscard]] auto operator()(Symbol*) const -> FunctionSymbol* {
    return nullptr;
  }
};
}  // namespace

auto Binder::functionOfBody(ScopeSymbol* scope) -> FunctionSymbol* {
  if (!scope) return nullptr;
  return visit(FunctionOfBody{}, scope);
}

auto Binder::functionBodyBlock(ScopeSymbol* scope) -> BlockSymbol* {
  for (; scope; scope = scope->parent()) {
    auto block = symbol_cast<BlockSymbol>(scope);
    if (block && functionOfBody(block->parent())) return block;
  }
  return nullptr;
}

auto Binder::functionLocalPredefinedVariable(ScopeSymbol* scope,
                                             const Name* name)
    -> VariableSymbol* {
  auto identifier = name_cast<Identifier>(name);
  if (!identifier) return nullptr;
  const auto wellKnownName = identifier->wellKnownName();
  const auto pretty = wellKnownName == WellKnownName::T___PRETTY_FUNCTION__;
  if (!pretty && wellKnownName != WellKnownName::T___FUNC__ &&
      wellKnownName != WellKnownName::T___FUNCTION__)
    return nullptr;

  auto owner = functionParameterScope(scope);
  while (owner && is_consteval_block_call_operator(functionOfBody(owner)))
    owner = functionParameterScope(owner->parent());
  if (!owner) return nullptr;

  for (auto candidate : owner->find(identifier)) {
    auto variable = symbol_cast<VariableSymbol>(candidate);
    if (variable && variable->isFunctionLocalPredefined()) return variable;
  }

  auto function = functionOfBody(owner);
  return declarePredefinedVariable(
      owner, identifier,
      pretty ? pretty_function_name(function) : to_string(function->name()));
}

auto Binder::functionParameterScope(ScopeSymbol* scope) const -> ScopeSymbol* {
  if (scope && scope == functionBodyScope_ && functionOfBody(scope))
    return scope;
  if (auto body = functionBodyBlock(scope)) return body->parent();
  return nullptr;
}

auto Binder::functionWhoseBodyContains(ScopeSymbol* scope) const
    -> FunctionSymbol* {
  for (auto current = scope; current && !current->isClassOrNamespace();
       current = current->parent()) {
    if (current == functionBodyScope_) return functionOfBody(current);
    if (!symbol_cast<BlockSymbol>(current)) continue;
    if (auto function = functionOfBody(current->parent())) return function;
  }
  return nullptr;
}

auto Binder::declarePredefinedVariable(ScopeSymbol* owner,
                                       const Identifier* name,
                                       std::string_view value)
    -> VariableSymbol* {
  const Type* elementType = control()->getCharType();
  if (isCxx())
    elementType = control()->getQualType(elementType, CvQualifiers::kConst);
  auto type = control()->getBoundedArrayType(elementType, value.size() + 1);

  auto initializer = StringLiteralExpressionAST::create(unit_->arena());
  initializer->literal = control()->stringLiteralFromValue(value);
  initializer->type = type;
  initializer->valueCategory = ValueCategory::kLValue;

  auto variable = control()->newVariableSymbol(owner, owner->location());
  variable->setName(name);
  variable->setType(type);
  variable->setStatic(true);
  variable->setConstexpr(true);
  variable->setFunctionLocalPredefined(true);
  variable->setInitializer(initializer);
  variable->setConstValue(
      ASTInterpreter{unit_}.evaluateInitializer(type, initializer));
  owner->addSymbol(variable);
  return variable;
}

struct Binder::EnumerationHeadOf {
  [[nodiscard]] auto operator()(EnumSymbol* symbol) const
      -> std::optional<EnumerationHead> {
    return EnumerationHead{symbol->underlyingType(), false,
                           symbol->hasFixedUnderlyingType(),
                           symbol->isDefined()};
  }

  [[nodiscard]] auto operator()(ScopedEnumSymbol* symbol) const
      -> std::optional<EnumerationHead> {
    return EnumerationHead{symbol->underlyingType(), true, true,
                           symbol->isDefined()};
  }

  [[nodiscard]] auto operator()(Symbol*) const
      -> std::optional<EnumerationHead> {
    return std::nullopt;
  }
};

namespace {
struct MarkEnumerationDefined {
  void operator()(EnumSymbol* symbol) const { symbol->setDefined(true); }
  void operator()(ScopedEnumSymbol* symbol) const { symbol->setDefined(true); }
  void operator()(Symbol*) const {}
};
}  // namespace

auto Binder::conflictsWithEnumerationName(Symbol* candidate,
                                          Symbol* enumeration) const -> bool {
  if (symbol_cast<ClassSymbol>(candidate)) return true;
  auto alias = symbol_cast<TypeAliasSymbol>(candidate);
  if (!alias || !isCxx()) return false;
  return !enumeration || alias->type() != enumeration->type();
}

auto Binder::declareEnum(const Name* name, SourceLocation location,
                         const Type* underlyingType, bool scoped,
                         bool fixedUnderlyingType, bool isDefinition,
                         bool isValidDeclaration, ScopeSymbol* qualifyingScope)
    -> ScopeSymbol* {
  auto effectiveUnderlyingType = unit_->typeTraits().remove_cv(underlyingType);
  const auto invalidUnderlyingType =
      (scoped || fixedUnderlyingType) &&
      !unit_->typeTraits().is_integral(effectiveUnderlyingType) &&
      !isDependent(unit_, effectiveUnderlyingType);
  if (invalidUnderlyingType) {
    error(location, "enumeration underlying type must be integral");
    effectiveUnderlyingType = control()->getIntType();
  }

  const EnumerationHead head{effectiveUnderlyingType, scoped,
                             scoped || fixedUnderlyingType, isDefinition};

  if (invalidUnderlyingType || !isValidDeclaration)
    return newEnumeration(name, location, head, false);

  if (auto templateParameters = symbol_cast<TemplateParametersSymbol>(scope());
      templateParameters && !qualifyingScope) {
    if (templateParameters->isExplicitTemplateSpecialization()) {
      error(location,
            "an explicit specialization of an enumeration shall be a member "
            "enumeration of a class template");
    } else {
      error(location,
            "the declaration in a template-declaration shall define a member "
            "enumeration of a class template or of a class nested within a "
            "class template");
    }
    return newEnumeration(name, location, head, false);
  }

  if (!name) return newEnumeration(name, location, head, true);

  if (qualifyingScope &&
      !checkQualifiedEnumerationPlacement(qualifyingScope, name, location))
    return newEnumeration(name, location, head, false);

  auto candidates = enumerationCandidates(qualifyingScope, name);

  if (qualifyingScope && candidates.empty()) {
    error(location, std::format("enumeration '{}' is not declared in '{}'",
                                to_diag_string(name),
                                to_diag_string(qualifyingScope->name())));
    return newEnumeration(name, location, head, false);
  }

  auto redeclared = std::ranges::find_if(candidates, [](Symbol* candidate) {
    return visit(EnumerationHeadOf{}, candidate).has_value();
  });
  Symbol* enumeration = nullptr;
  if (redeclared != candidates.end()) enumeration = *redeclared;

  for (auto candidate : candidates) {
    if (candidate == enumeration) continue;
    if (!conflictsWithEnumerationName(candidate, enumeration)) continue;
    error(location,
          std::format("conflicting declaration of '{}'", to_diag_string(name)));
    return newEnumeration(name, location, head, false);
  }

  if (!enumeration) return newEnumeration(name, location, head, true);

  auto existing = visit(EnumerationHeadOf{}, enumeration);
  if (!checkEnumerationRedeclaration(*existing, head, name, location))
    return newEnumeration(name, location, head, false);

  return enumeration->asScopeSymbol();
}

namespace {
struct RecordEnumerationDefinition {
  EnumSpecifierAST* ast;
  TemplateDeclarationAST* templateHead;

  void operator()(EnumSymbol* symbol) const { record(symbol); }
  void operator()(ScopedEnumSymbol* symbol) const { record(symbol); }
  void operator()(Symbol*) const {}

 private:
  template <class S>
  void record(S* symbol) const {
    symbol->setDeclaration(ast);
    symbol->setTemplateDeclaration(templateHead);
  }
};
}  // namespace

auto Binder::checkQualifiedEnumerationPlacement(ScopeSymbol* qualifyingScope,
                                                const Name* name,
                                                SourceLocation location)
    -> bool {
  auto here = declaringScope();

  if (here->isClass()) {
    error(location,
          std::format("enumeration '{}' with a nested-name-specifier shall "
                      "not be declared in a class scope",
                      to_diag_string(name)));
    return false;
  }

  if (!here->isNamespace()) {
    error(location,
          std::format("enumeration '{}' with a nested-name-specifier shall be "
                      "declared in a namespace scope",
                      to_diag_string(name)));
    return false;
  }

  auto target = qualifyingScope->isNamespace()
                    ? symbol_cast<NamespaceSymbol>(qualifyingScope)
                    : qualifyingScope->enclosingNamespace();
  for (auto ns = target; ns; ns = ns->enclosingNamespace()) {
    if (ns == here) return true;
  }

  error(location,
        std::format("enumeration '{}' shall be declared in a namespace "
                    "enclosing '{}'",
                    to_diag_string(name),
                    to_diag_string(qualifyingScope->name())));
  return false;
}

void Binder::recordMemberEnumerationDefinition(
    EnumSpecifierAST* ast, TemplateDeclarationAST* templateHead) {
  if (!ast->nestedNameSpecifier || !templateHead || !ast->symbol) return;
  visit(RecordEnumerationDefinition{ast, templateHead}, ast->symbol);
}

auto Binder::enumerationCandidates(ScopeSymbol* qualifyingScope,
                                   const Name* name) -> std::vector<Symbol*> {
  std::vector<ScopeSymbol*> scopes{declaringScope()};
  if (symbol_cast<NamespaceSymbol>(qualifyingScope)) {
    scopes = nominableScopes(qualifyingScope);
  } else if (auto classSymbol = symbol_cast<ClassSymbol>(qualifyingScope)) {
    scopes = {classSymbol->resolvedDefinition()};
  } else if (qualifyingScope) {
    scopes = {qualifyingScope};
  }

  std::vector<Symbol*> candidates;
  for (auto scope : scopes) {
    for (auto candidate : scope->find(name)) candidates.push_back(candidate);
  }
  return candidates;
}

auto Binder::nominableScopes(ScopeSymbol* scope) -> std::vector<ScopeSymbol*> {
  auto namespaceSymbol = symbol_cast<NamespaceSymbol>(scope);
  if (!namespaceSymbol) return {scope};
  auto inlineSet = inlineNamespaceSet(namespaceSymbol);
  return {inlineSet.begin(), inlineSet.end()};
}

void Binder::reportNoCorrespondingDeclaration(SourceLocation location,
                                              const Name* name,
                                              ScopeSymbol* scope) {
  error(location, std::format("qualified name '{}' does not correspond to any "
                              "declaration nominable in '{}'",
                              to_diag_string(name), to_diag_string(scope)));
}

auto Binder::newEnumeration(const Name* name, SourceLocation location,
                            const EnumerationHead& head, bool addToScope)
    -> ScopeSymbol* {
  auto enclosingScope = declaringScope();
  if (!addToScope)
    enclosingScope = control()->newBlockSymbol(enclosingScope, location);

  ScopeSymbol* symbol = nullptr;
  if (head.isScoped) {
    auto scopedEnum = control()->newScopedEnumSymbol(enclosingScope, location);
    scopedEnum->setUnderlyingType(head.underlyingType);
    symbol = scopedEnum;
  } else {
    auto enumeration = control()->newEnumSymbol(enclosingScope, location);
    enumeration->setUnderlyingType(head.underlyingType);
    enumeration->setHasFixedUnderlyingType(head.hasFixedUnderlyingType);
    symbol = enumeration;
  }

  symbol->setName(name);
  if (!addToScope) return symbol;
  enclosingScope->addSymbol(symbol);
  assignDiscriminator(symbol);
  recordStandardLibraryType(symbol);
  return symbol;
}

void Binder::recordStandardLibraryType(Symbol* symbol) {
  if (!traits.is_in_std_namespace(symbol)) return;

  switch (well_known_name(symbol->name())) {
    case WellKnownName::T_ALIGN_VAL_T:
      control()->setAlignValType(symbol->type());
      break;

    case WellKnownName::T_NOTHROW_T:
      control()->setNothrowType(symbol->type());
      break;

    default:
      break;
  }
}

auto Binder::checkEnumerationRedeclaration(const EnumerationHead& existing,
                                           const EnumerationHead& declared,
                                           const Name* name,
                                           SourceLocation location) -> bool {
  if (existing.isScoped != declared.isScoped) {
    error(location,
          std::format("enumeration '{}' redeclared with different scopedness",
                      to_diag_string(name)));
    return false;
  }

  if (existing.hasFixedUnderlyingType != declared.hasFixedUnderlyingType) {
    error(location,
          std::format(
              "enumeration '{}' redeclared with incompatible underlying type",
              to_diag_string(name)));
    return false;
  }

  if (existing.hasFixedUnderlyingType &&
      !traits.is_same(traits.remove_cv(existing.underlyingType),
                      declared.underlyingType)) {
    error(location,
          std::format(
              "enumeration '{}' redeclared with different underlying type",
              to_diag_string(name)));
    return false;
  }

  if (declared.isDefined && existing.isDefined) {
    error(location, std::format("redefinition of enumeration '{}'",
                                to_diag_string(name)));
    return false;
  }

  return true;
}

void Binder::bind(EnumSpecifierAST* ast, const DeclSpecs& underlyingTypeSpecs) {
  const auto underlyingType = underlyingTypeSpecs.hasTypeOrSizeSpecifier()
                                  ? underlyingTypeSpecs.type()
                                  : control()->getIntType();
  const auto location = ast->unqualifiedId
                            ? ast->unqualifiedId->firstSourceLocation()
                            : ast->lbraceLoc;
  if (isC() && ast->classLoc)
    error(ast->classLoc, "scoped enums are not allowed in C");
  ScopeSymbol* qualifyingScope = nullptr;
  if (ast->nestedNameSpecifier) {
    qualifyingScope =
        symbol_cast<ScopeSymbol>(ast->nestedNameSpecifier->symbol);
    if (!qualifyingScope)
      (void)rejectsUnresolvedNestedNameSpecifier(ast->nestedNameSpecifier);
  }
  const auto isValidDeclaration =
      !ast->nestedNameSpecifier || qualifyingScope != nullptr;
  ast->symbol = declareEnum(get_name(control(), ast->unqualifiedId), location,
                            underlyingType, ast->classLoc && isCxx(),
                            ast->typeSpecifierList != nullptr, true,
                            isValidDeclaration, qualifyingScope);
  if (!qualifyingScope) applyAccessSpecifier(ast->symbol);
  applyDeclarationAttributes(ast->symbol, ast->attributeList);
  setScope(ast->symbol->asScopeSymbol());
}

void Binder::bind(OpaqueEnumDeclarationAST* ast,
                  const DeclSpecs& underlyingTypeSpecs) {
  const auto underlyingType = underlyingTypeSpecs.hasTypeOrSizeSpecifier()
                                  ? underlyingTypeSpecs.type()
                                  : control()->getIntType();
  const auto location = ast->unqualifiedId
                            ? ast->unqualifiedId->firstSourceLocation()
                            : ast->enumLoc;
  if (isC() && ast->classLoc)
    error(ast->classLoc, "scoped enums are not allowed in C");
  const auto missingUnscopedBase = isCxx() && !ast->classLoc && !ast->colonLoc;
  if (missingUnscopedBase)
    error(location,
          "opaque declaration of an unscoped enumeration requires an "
          "underlying type");
  ScopeSymbol* qualifyingScope = nullptr;
  if (ast->nestedNameSpecifier) {
    auto templateParameters = symbol_cast<TemplateParametersSymbol>(scope());
    if (!templateParameters ||
        !templateParameters->isExplicitTemplateSpecialization()) {
      error(location,
            "opaque enumeration declaration cannot have a qualified name");
    } else {
      qualifyingScope =
          symbol_cast<ScopeSymbol>(ast->nestedNameSpecifier->symbol);
      if (!qualifyingScope)
        (void)rejectsUnresolvedNestedNameSpecifier(ast->nestedNameSpecifier);
    }
  }
  const auto isValidDeclaration =
      !missingUnscopedBase &&
      (!ast->nestedNameSpecifier || qualifyingScope != nullptr);
  ast->symbol = declareEnum(get_name(control(), ast->unqualifiedId), location,
                            underlyingType, ast->classLoc && isCxx(),
                            ast->typeSpecifierList != nullptr, false,
                            isValidDeclaration, qualifyingScope);
  applyDeclarationAttributes(ast->symbol, ast->attributeList);
}

namespace {

struct ElaboratedTypeKind {
  [[nodiscard]] auto operator()(EnumSymbol*) const -> std::string_view {
    return "enumeration";
  }

  [[nodiscard]] auto operator()(ScopedEnumSymbol*) const -> std::string_view {
    return "enumeration";
  }

  [[nodiscard]] auto operator()(ClassSymbol* classSymbol) const
      -> std::string_view {
    return classSymbol->isUnion() ? "union" : "class";
  }

  [[nodiscard]] auto operator()(InjectedClassNameSymbol* injected) const
      -> std::string_view {
    return (*this)(injected->classSymbol());
  }

  [[nodiscard]] auto operator()(Symbol*) const -> std::string_view {
    return {};
  }
};

}  // namespace

auto Binder::elaboratedTypeSpecifierTargetScope(bool isFriend,
                                                bool isDeclaration) const
    -> ScopeSymbol* {
  if (!isCxx()) return declaringScope();
  if (isDeclaration && !isFriend) return declaringScope();
  for (auto scope = declaringScope(); scope; scope = scope->parent()) {
    if (scope->isNamespace() || scope->isBlock()) return scope;
  }
  return declaringScope();
}

auto Binder::referencedElaboratedType(ElaboratedTypeSpecifierAST* ast,
                                      const DeclSpecs& declSpecs,
                                      bool isDeclaration, Symbol* candidate,
                                      Symbol* unqualifiedCandidate) const
    -> Symbol* {
  if (!isCxx()) return nullptr;
  if (ast_cast<SimpleTemplateIdAST>(ast->unqualifiedId)) return nullptr;
  if (declSpecs.isFriend) return unqualifiedCandidate;
  if (isDeclaration) return nullptr;
  return candidate;
}

auto Binder::rejectsElaboratedTypeReference(ElaboratedTypeSpecifierAST* ast,
                                            Symbol* referenced) -> bool {
  if (!referenced) return false;

  const auto location = ast->unqualifiedId->firstSourceLocation();

  if (is_typedef_name(referenced)) {
    error(location, std::format("the elaborated-type-specifier resolves to the "
                                "typedef-name '{}'",
                                to_diag_string(referenced->name())));
    return true;
  }

  return reportsElaboratedTypeKindMismatch(ast, referenced);
}

auto Binder::reportsElaboratedTypeKindMismatch(ElaboratedTypeSpecifierAST* ast,
                                               Symbol* referenced) -> bool {
  if (!isCxx() || !referenced) return false;

  std::string_view keyKind = "class";
  std::string keyword =
      std::format("the class-key '{}'", Token::spell(ast->classKey));
  if (ast->classKey == TokenKind::T_UNION) keyKind = "union";
  if (ast->classKey == TokenKind::T_ENUM) {
    keyKind = "enumeration";
    keyword = "the enum keyword";
  }

  auto kind = visit(ElaboratedTypeKind{}, referenced);
  if (kind.empty() || kind == keyKind) return false;

  error(ast->unqualifiedId->firstSourceLocation(),
        std::format("{} does not agree in kind with the {} '{}'", keyword, kind,
                    to_diag_string(referenced->name())));
  return true;
}

void Binder::reportUndeclaredElaboratedType(ElaboratedTypeSpecifierAST* ast,
                                            const Identifier* name) {
  const auto location = ast->unqualifiedId->firstSourceLocation();

  if (ast->nestedNameSpecifier) {
    error(location, std::format("lookup for '{}' does not find a previously "
                                "declared type-name",
                                to_diag_string(name)));
    return;
  }

  error(location,
        std::format("lookup for '{}' finds nothing, so the "
                    "elaborated-type-specifier shall not be introduced by the "
                    "enum keyword",
                    to_diag_string(name)));
}

auto Binder::elaboratedClassCandidate(ElaboratedTypeSpecifierAST* ast,
                                      const DeclSpecs& declSpecs,
                                      const Identifier* name,
                                      Symbol* unqualifiedCandidate) -> Symbol* {
  if (ast->nestedNameSpecifier)
    return qualifiedTypeOnlyLookup(ast->nestedNameSpecifier->symbol, name);
  if (declSpecs.isFriend)
    return lookupFriendClass(name, declSpecs.templateHead != nullptr);
  return unqualifiedCandidate;
}

auto Binder::findsNoQualifiedType(ElaboratedTypeSpecifierAST* ast) const
    -> bool {
  if (!ast->nestedNameSpecifier) return false;
  auto classSymbol = symbol_cast<ClassSymbol>(ast->nestedNameSpecifier->symbol);
  return !hasDependentBaseClass(unit_, classSymbol);
}

auto Binder::defersElaboratedType(ElaboratedTypeSpecifierAST* ast,
                                  const DeclSpecs& declSpecs,
                                  bool isDeclaration) const -> bool {
  if (!ast->nestedNameSpecifier) return false;
  if (isDeclaration && !declSpecs.isFriend) return false;
  if (declSpecs.templateHead) return false;

  auto nameId = ast_cast<NameIdAST>(ast->unqualifiedId);
  if (!nameId) return false;

  auto namingClass = symbol_cast<ClassSymbol>(ast->nestedNameSpecifier->symbol);
  if (!namingClass) return false;

  AccessContext context{unit_, scope()};
  if (context.isUnknownSpecialization(namingClass)) return true;
  if (!hasDependentBaseClass(unit_, namingClass)) return false;
  return !qualifiedTypeOnlyLookup(namingClass, nameId->identifier);
}

void Binder::bindDeferredElaboratedType(ElaboratedTypeSpecifierAST* ast) {
  auto nameId = ast_cast<NameIdAST>(ast->unqualifiedId);
  if (!nameId || !ast->nestedNameSpecifier) return;

  auto namingClass = symbol_cast<ClassSymbol>(ast->nestedNameSpecifier->symbol);
  if (!namingClass) return;

  AccessContext context{unit_, scope()};
  if (context.isUnknownSpecialization(namingClass)) return;

  traits.require_complete_class(namingClass);

  auto symbol = qualifiedTypeOnlyLookup(namingClass, nameId->identifier);
  if (!symbol) {
    if (findsNoQualifiedType(ast))
      reportUndeclaredElaboratedType(ast, nameId->identifier);
    return;
  }

  ast->symbol = symbol;
  (void)rejectsElaboratedTypeReference(ast, symbol);
}

auto Binder::declaresQualifiedElaboratedType(ElaboratedTypeSpecifierAST* ast,
                                             const DeclSpecs& declSpecs,
                                             bool isDeclaration) const -> bool {
  if (!isDeclaration || !ast->nestedNameSpecifier) return false;
  if (declSpecs.isFriend || declSpecs.templateHead) return false;
  if (inExplicitInstantiation()) return false;
  return ast_cast<NameIdAST>(ast->unqualifiedId) != nullptr;
}

void Binder::bindElaboratedEnum(ElaboratedTypeSpecifierAST* ast,
                                const Identifier* name,
                                Symbol* unqualifiedCandidate) {
  auto candidate = unqualifiedCandidate;
  if (ast->nestedNameSpecifier)
    candidate = qualifiedTypeOnlyLookup(ast->nestedNameSpecifier->symbol, name);

  if (!candidate) {
    if (!name) return;
    if (!isCxx()) {
      ast->symbol = declareEnum(name, ast->unqualifiedId->firstSourceLocation(),
                                control()->getIntType(), false, false, false);
      return;
    }
    if (ast->nestedNameSpecifier && !findsNoQualifiedType(ast)) return;
    reportUndeclaredElaboratedType(ast, name);
    return;
  }

  ast->symbol = candidate;
  if (isCxx()) (void)rejectsElaboratedTypeReference(ast, candidate);
}

void Binder::bind(ElaboratedTypeSpecifierAST* ast, DeclSpecs& declSpecs,
                  bool isDeclaration, Symbol* unqualifiedCandidate) {
  const auto _ = ScopeGuard{this};
  ast->declaredSymbol = nullptr;

  if (ast->nestedNameSpecifier) {
    auto parent = ast->nestedNameSpecifier->symbol;

    if (!parent || !parent->isClassOrNamespace()) {
      (void)rejectsUnresolvedNestedNameSpecifier(ast->nestedNameSpecifier);
      return;
    }

    if (defersElaboratedType(ast, declSpecs, isDeclaration)) {
      declSpecs.accept(ast);
      return;
    }

    setScope(parent->asScopeSymbol());
  }

  auto templateId = ast_cast<SimpleTemplateIdAST>(ast->unqualifiedId);
  auto name =
      name_cast<Identifier>(get_lookup_name(control(), ast->unqualifiedId));

  const auto location = ast->unqualifiedId->firstSourceLocation();

  if (ast->classKey == TokenKind::T_ENUM)
    bindElaboratedEnum(ast, name, unqualifiedCandidate);

  if (ast->classKey == TokenKind::T_CLASS ||
      ast->classKey == TokenKind::T_STRUCT ||
      ast->classKey == TokenKind::T_UNION) {
    auto declaresClass = isDeclaration && !declSpecs.isFriend;

    auto targetScope =
        elaboratedTypeSpecifierTargetScope(declSpecs.isFriend, isDeclaration);

    auto candidate =
        elaboratedClassCandidate(ast, declSpecs, name, unqualifiedCandidate);

    if (!candidate && !templateId && findsNoQualifiedType(ast)) {
      reportUndeclaredElaboratedType(ast, name);
      declSpecs.setTypeSpecifier(ast);
      return;
    }

    if (declaresQualifiedElaboratedType(ast, declSpecs, isDeclaration))
      error(location,
            "a declaration whose sole constituent is an "
            "elaborated-type-specifier shall not have a "
            "nested-name-specifier");

    auto referenced = referencedElaboratedType(ast, declSpecs, isDeclaration,
                                               candidate, unqualifiedCandidate);
    if (rejectsElaboratedTypeReference(ast, referenced)) {
      ast->symbol = referenced;
      declSpecs.setTypeSpecifier(ast);
      declSpecs.setType(referenced->type());
      return;
    }

    auto injected = symbol_cast<InjectedClassNameSymbol>(candidate);
    if (injected) candidate = injected->classSymbol();

    auto classSymbol = symbol_cast<ClassSymbol>(candidate);

    if (classSymbol && isDeclaration && !declSpecs.isFriend &&
        classSymbol->parent() != targetScope && !ast->nestedNameSpecifier) {
      classSymbol = nullptr;
    }

    if (!referenced) (void)reportsElaboratedTypeKindMismatch(ast, classSymbol);

    if (templateId) {
      if (isDeclaration && !declSpecs.isFriend) {
        bindClassSpecializationDeclaration(ast, declSpecs, classSymbol);
        return;
      }

      ast->symbol = resolve(ast->nestedNameSpecifier, templateId,
                            /*checkTemplates=*/true);
      declSpecs.accept(ast);
      return;
    }

    if (!injected && classSymbol && isDeclaration &&
        !ast->nestedNameSpecifier) {
      const auto redeclaration = checkClassRedeclaration(
          classSymbol, declaresClassTemplate(declSpecs.templateHead), location);
      if (redeclaration == ClassRedeclaration::kIllFormed) {
        declSpecs.setTypeSpecifier(ast);
        return;
      }
      if (redeclaration == ClassRedeclaration::kDistinctEntity)
        classSymbol = nullptr;
    }

    if (isDeclaration && !declSpecs.isFriend) {
      checkMemberClassSpecialization(classSymbol, declSpecs.templateHead,
                                     location);
      auto specialized = specializeMemberClassTemplate(
          classSymbol, declSpecs.templateHead, location);

      if (specialized != classSymbol) {
        classSymbol = specialized;
        classSymbol->setDeclaration(ast);
      }
    }

    auto adoptedClassSymbol = static_cast<ClassSymbol*>(nullptr);
    if (!classSymbol && !declSpecs.isFriend) {
      adoptedClassSymbol = adoptFriendDeclaredClass(
          targetScope, name, declSpecs.templateHead, location);
      classSymbol = adoptedClassSymbol;
    }

    if (adoptedClassSymbol) {
      declaresClass = true;
      adoptedClassSymbol->setIsUnion(ast->classKey == TokenKind::T_UNION);
      adoptedClassSymbol->setDeclaration(ast);
    }

    if (!classSymbol) {
      declaresClass = true;
      const auto isUnion = ast->classKey == TokenKind::T_UNION;
      classSymbol = control()->newClassSymbol(targetScope, location);

      applyAccessSpecifier(classSymbol);
      classSymbol->setIsUnion(isUnion);
      classSymbol->setName(name);
      targetScope->addSymbol(classSymbol);
      assignDiscriminator(classSymbol);
      recordStandardLibraryType(classSymbol);

      if (declSpecs.isFriend) {
        classSymbol->setFriend(true);
        classSymbol->setHidden(true);
      }

      classSymbol->setDeclaration(ast);
    }

    if (declSpecs.templateHead && declaresClass)
      mergeClassTemplateHead(classSymbol, declSpecs.templateHead);

    if (declSpecs.templateHead && isDeclaration && declSpecs.isFriend) {
      rejectDefaultTemplateArguments(
          declSpecs.templateHead,
          "a default template argument cannot be specified on a friend "
          "template declaration");
    }

    if (declSpecs.templateHead && isDeclaration && !declSpecs.isFriend) {
      checkTemplateParameterDefaultOrder(classSymbol->templateParameters());
    }

    ast->symbol = classSymbol;
    if (declaresClass) ast->declaredSymbol = classSymbol;

    if (auto alignment = explicitAlignment(ast->attributeList, location)) {
      checkRedeclaredAlignment(classSymbol, *alignment, location);
    }

    if (declSpecs.isFriend && isDeclaration && classBeingDefined() &&
        !isEnclosedInDependentTemplate(unit_, classBeingDefined(), true)) {
      classSymbol->canonical()->setHasNonDependentFriendDeclaration(true);
    }
  }

  declSpecs.setTypeSpecifier(ast);

  if (ast->symbol) {
    declSpecs.setType(ast->symbol->type());
  }
}

void Binder::enterSpeculativeDeclarations() { ++speculationDepth_; }

void Binder::leaveSpeculativeDeclarations() {
  if (--speculationDepth_ == 0) speculativeMutations_.clear();
}

void Binder::recordSpeculativeMutation(std::function<void()> undo) {
  if (!speculationDepth_) return;
  speculativeMutations_.push_back(std::move(undo));
}

void Binder::recordSpeculativeOverload(OverloadSetSymbol* overloadSet) {
  if (!speculationDepth_) return;
  auto functionCount = overloadSet->declaredFunctions().size();
  recordSpeculativeMutation([overloadSet, functionCount] {
    overloadSet->truncateFunctions(functionCount);
  });
}

void Binder::undoSpeculativeMutations(std::size_t count) {
  while (speculativeMutations_.size() > count) {
    auto undo = std::move(speculativeMutations_.back());
    speculativeMutations_.pop_back();
    undo();
  }
}

auto Binder::lookupFriendClass(const Identifier* name, bool namesTemplate)
    -> Symbol* {
  auto isClass = [](Symbol* symbol) {
    return symbol->isClass() || symbol_cast<InjectedClassNameSymbol>(symbol);
  };
  for (auto scope = declaringScope(); scope; scope = scope->parent()) {
    if (auto found = qualifiedLookup(scope, name, isClass)) {
      if (namesTemplate) {
        if (auto classTemplate =
                symbol_cast<ClassSymbol>(templated_symbol(found)))
          return classTemplate;
      }
      return found;
    }
    for (auto candidate : scope->find(name) | views::classes) {
      if (candidate->isFriend()) return candidate;
    }
    if (scope->isNamespace() || scope->isBlock()) break;
  }
  return nullptr;
}

auto Binder::adoptFriendDeclaredClass(ScopeSymbol* targetScope,
                                      const Identifier* name,
                                      TemplateDeclarationAST* templateHead,
                                      SourceLocation location) -> ClassSymbol* {
  if (!name) return nullptr;

  for (auto candidate : targetScope->find(name)) {
    auto classSymbol = symbol_cast<ClassSymbol>(candidate);
    if (!classSymbol) continue;
    if (!classSymbol->isFriend()) continue;
    if (classSymbol->parent() != targetScope) continue;
    if (checkClassRedeclaration(classSymbol,
                                declaresClassTemplate(templateHead),
                                location) != ClassRedeclaration::kSameEntity)
      continue;

    classSymbol->setFirstNonFriendDeclarationLocation(location);
    classSymbol->setFriend(false);
    classSymbol->setHidden(false);
    if (templateHead) setTemplateHead(classSymbol, templateHead);
    return classSymbol;
  }

  return nullptr;
}

namespace {

[[nodiscard]] auto resolveDependentQualifier(NestedNameSpecifierAST* nns)
    -> ClassSymbol* {
  if (!nns) return nullptr;
  if (auto templateNns = ast_cast<TemplateNestedNameSpecifierAST>(nns)) {
    if (!templateNns->templateId) return nullptr;
    auto qualifier = symbol_cast<ClassSymbol>(
        templated_symbol(templateNns->templateId->symbol));
    return qualifier ? qualifier->canonical() : nullptr;
  }
  if (auto simpleNns = ast_cast<SimpleNestedNameSpecifierAST>(nns)) {
    auto parent = resolveDependentQualifier(simpleNns->nestedNameSpecifier);
    if (!parent || !simpleNns->identifier) return nullptr;
    auto member = symbol_cast<ClassSymbol>(qualifiedLookupType(
        parent->resolvedDefinition(), simpleNns->identifier));
    return member ? member->canonical() : nullptr;
  }
  return nullptr;
}

}  // namespace

void Binder::recordDependentMemberFriend(
    ClassSymbol* befriendingClass, NestedNameSpecifierAST* nestedNameSpecifier,
    const Name* memberName, FriendKind kind) {
  if (!befriendingClass || !nestedNameSpecifier || !memberName) return;

  auto qualifier = resolveDependentQualifier(nestedNameSpecifier);
  if (!qualifier) return;

  befriendingClass->canonical()->addFriend(
      Friend{qualifier, {}, memberName, kind});
}

void Binder::recordFriendType(List<SpecifierAST*>* specifierList,
                              const DeclSpecs& specs) {
  if (!specs.isFriend) return;

  auto befriendingClass = classBeingDefined();
  if (!befriendingClass) return;

  const auto isFriendTemplate = specs.templateHead != nullptr;
  if (isFriendTemplate) {
    for (auto specifier : ListView{specifierList}) {
      auto elaborated = ast_cast<ElaboratedTypeSpecifierAST>(specifier);
      if (!elaborated || !isDependent(unit_, elaborated->nestedNameSpecifier))
        continue;
      auto memberName = get_name(control(), elaborated->unqualifiedId);
      recordDependentMemberFriend(befriendingClass,
                                  elaborated->nestedNameSpecifier, memberName,
                                  FriendKind::kDependentMemberClass);
      return;
    }
  }

  auto classType = type_cast<ClassType>(traits.remove_cv(specs.type()));
  if (!classType) return;

  auto friendClass = classType->definition();
  if (!friendClass) return;
  if (!isFriendTemplate && isDependent(unit_, friendClass->type())) return;

  auto canonical = friendClass->canonical();
  if (isFriendTemplate &&
      isEnclosedInDependentTemplate(unit_, canonical->parent(), true))
    return;

  befriendingClass->canonical()->addFriend(Friend{canonical});
}

void Binder::checkExceptionDeclarationType(TypeExceptionDeclarationAST* ast,
                                           const Type* type) {
  if (isDependent(unit_, type)) return;

  auto loc = ast->firstSourceLocation();

  if (traits.is_rvalue_reference(type)) {
    error(loc, std::format("cannot catch an rvalue reference of type '{}'",
                           to_diag_string(type)));
    return;
  }

  const auto isReference = traits.is_reference(type);
  auto declaredType = traits.remove_reference(type);

  traits.require_complete_class(declaredType);
  if (!traits.is_complete(declaredType)) {
    error(loc, std::format("cannot catch an incomplete type '{}'",
                           to_diag_string(declaredType)));
    return;
  }

  if (!isReference && traits.is_abstract(declaredType)) {
    error(loc, std::format("cannot catch an abstract class type '{}'",
                           to_diag_string(declaredType)));
    return;
  }

  auto pointee = traits.remove_pointer(declaredType);
  if (pointee == declaredType) return;
  if (traits.is_void(traits.remove_cv(pointee))) return;

  traits.require_complete_class(pointee);
  if (!traits.is_complete(pointee)) {
    error(loc, std::format("cannot catch a pointer to the incomplete type '{}'",
                           to_diag_string(pointee)));
  }
}

void Binder::checkTrailingRequiresClauseIsTemplated(
    FunctionSymbol* functionSymbol, TemplateDeclarationAST* templateHead) {
  if (!functionSymbol) return;

  auto requiresClause = functionSymbol->trailingRequiresClause();
  if (!requiresClause) return;
  if (templateHead) return;
  if (functionSymbol->templateDeclaration()) return;
  if (isInstantiating()) return;
  if (unit_->isInstantiatingTemplate()) return;

  for (auto s = functionSymbol->parent(); s; s = s->parent()) {
    if (s->isTemplateParameters()) return;
    if (auto classSymbol = symbol_cast<ClassSymbol>(s)) {
      if (classSymbol->templateDeclaration()) return;
      if (classSymbol->isSpecialization()) return;
    }
    if (auto function = symbol_cast<FunctionSymbol>(s)) {
      if (function->templateDeclaration()) return;
    }
  }

  error(requiresClause->firstSourceLocation(),
        "non-templated function cannot have a requires clause");
}

void Binder::checkVirtualFunctionRequiresClause(
    FunctionSymbol* functionSymbol) {
  auto requiresClause = functionSymbol->trailingRequiresClause();
  if (!requiresClause || !functionSymbol->isVirtual()) return;
  if (unit_->isInstantiatingTemplate()) return;
  error(requiresClause->firstSourceLocation(),
        "a virtual function shall not have a trailing requires-clause");
}

void Binder::bind(TypeExceptionDeclarationAST* ast, const Decl& decl) {
  if (!unit_->isInstantiatingTemplate())
    rejectAlignmentSpecifiers(unit_, ast->attributeList,
                              "an exception declaration");

  auto type = TypeTraits::adjusted_parameter_type(
      control(), getDeclaratorType(unit_, ast->declarator, decl.specs.type()));

  checkExceptionDeclarationType(ast, type);

  auto location = decl.location();
  if (!location) location = ast->firstSourceLocation();

  auto symbol = control()->newVariableSymbol(scope_, location);
  symbol->setName(decl.getName());
  symbol->setType(type);
  ast->symbol = symbol;

  if (symbol->name()) scope_->addSymbol(symbol);
  TypeChecker check{unit_};
  check.setScope(scope_);
  check.check_exception_initializer(ast);
}

auto Binder::parameterObjectType(ParameterDeclarationAST* ast,
                                 const Type* specifiersType) -> const Type* {
  auto type = TypeTraits::adjusted_parameter_type(
      control(), getDeclaratorType(unit_, ast->declarator, specifiersType));
  if (address_space(type))
    error(ast->firstSourceLocation(),
          "function parameter cannot have an address space qualifier");
  return type;
}

void Binder::rebindParameterType(ParameterDeclarationAST* ast,
                                 ParameterSymbol* symbol) {
  DeclSpecs specs{unit_};
  for (auto specifier : ListView{ast->typeSpecifierList})
    specs.accept(specifier);
  specs.finish();

  auto type = parameterObjectType(ast, specs.type());
  ast->type = unqualified_type(type);
  symbol->setType(type);
}

void Binder::bind(ParameterDeclarationAST* ast, const Decl& decl,
                  bool inTemplateParameters) {
  auto parameterObjectType = this->parameterObjectType(ast, decl.specs.type());

  ast->type = unqualified_type(parameterObjectType);

  auto parameterLoc = decl.location();
  if (!parameterLoc) parameterLoc = ast->firstSourceLocation();

  checkNonFunctionSpecifiers(decl.specs, parameterLoc);
  checkSpecifierPlacement(decl.specs, nullptr, true, parameterLoc);
  if (decl.specs.isConstexpr && !unit_->isInstantiatingTemplate())
    error(parameterLoc, "function parameters cannot be declared constexpr");

  if (inTemplateParameters && !unit_->isInstantiatingTemplate())
    rejectAlignmentSpecifiers(unit_, ast->attributeList,
                              "a template parameter");

  if (auto declId = decl.declaratorId; declId && declId->unqualifiedId) {
    auto paramName = get_name(control(), declId->unqualifiedId);
    if (auto identifier = name_cast<Identifier>(paramName)) {
      ast->identifier = identifier;
    } else {
      error(declId->unqualifiedId->firstSourceLocation(),
            "expected an identifier");
    }
  }

  if (!inTemplateParameters) {
    const auto isFirstParameter = scope_->members().empty();

    if (ast->isThisIntroduced && !isFirstParameter) {
      error(ast->thisLoc,
            "an explicit object parameter must be the first parameter");
    }

    if (ast->isThisIntroduced && decl.isPack) {
      error(ast->thisLoc,
            "an explicit object parameter cannot be a function parameter pack");
    }

    auto redeclares = [&](Symbol* symbol) {
      return symbol->isParameter() && symbol->location() != parameterLoc;
    };
    if (ast->identifier &&
        std::ranges::any_of(scope_->find(ast->identifier), redeclares))
      error(parameterLoc, std::format("redefinition of parameter '{}'",
                                      ast->identifier->name()));

    auto parameterSymbol = control()->newParameterSymbol(scope_, parameterLoc);
    parameterSymbol->setDeclaration(ast);
    parameterSymbol->setName(ast->identifier);
    parameterSymbol->setType(parameterObjectType);
    parameterSymbol->setDefaultArgument(ast->expression);
    parameterSymbol->setExplicitObject(ast->isThisIntroduced &&
                                       isFirstParameter);
    parameterSymbol->setParameterPack(ast->isPack);
    scope_->addSymbol(parameterSymbol);
    ast->symbol = parameterSymbol;
    applyDeclarationAttributes(parameterSymbol, ast->attributeList,
                               ast->declarator);
  }
}

void Binder::bind(DecltypeSpecifierAST* ast) {
  if (isDependent(unit_, ast->expression)) {
    ast->type = control()->getDecltypeType(unit_, ast->expression);
    return;
  }
  if (auto type = traits.decltype_of(ast->expression)) {
    ast->type = type;
    return;
  }
  if (ast->expression &&
      traits.overload_set_operand(ast->expression->type).type)
    error(get_name_location(ast->expression),
          "'decltype' operand names an overload set");
}

auto Binder::completeUnderlyingType(EnumSpecifierAST* ast) -> const Type* {
  auto enumeration = symbol_cast<EnumSymbol>(ast->symbol);
  if (!enumeration || enumeration->hasFixedUnderlyingType()) return nullptr;

  // The empty enumeration has the same range as a single zero enumerator.
  std::array range{ConstInt{0}, ConstInt{0}};
  for (auto enumerator : ListView{ast->enumeratorList}) {
    const auto& value = enumerator->symbol->value();
    if (!value) return nullptr;
    const auto& integer = std::get<ConstInt>(*value);
    if (integer < range.front())
      range.front() = integer;
    else if (integer > range.back())
      range.back() = integer;
  }
  auto promotion = traits.integral_promotion_candidate_representing(range);
  if (!promotion) {
    error(ast->enumLoc, "no integral type can represent all enumerator values");
    promotion = control()->getLongLongIntType();
  }
  auto underlyingType =
      range.front().isNegative() ? promotion : traits.make_unsigned(promotion);
  enumeration->setUnderlyingType(underlyingType);
  enumeration->setPromotionType(isCxx() ? promotion : underlyingType);
  return promotion;
}

void Binder::complete(EnumSpecifierAST* ast) {
  if (!ast->symbol) return;
  visit(MarkEnumerationDefined{}, ast->symbol);
  auto promotion = completeUnderlyingType(ast);
  auto memberType = isC() && promotion == control()->getIntType()
                        ? promotion
                        : ast->symbol->type();
  for (auto enumerator : ListView{ast->enumeratorList})
    enumerator->symbol->setType(memberType);
}

namespace {
[[nodiscard]] auto nextEnumeratorValue(const ConstInt& previous)
    -> std::optional<ConstInt> {
  auto wide = ConstInt::make(previous.toWideValue(), ConstInt::maxWidth,
                             previous.isNegative());
  auto one = ConstInt::make(1, ConstInt::maxWidth, previous.isNegative());
  auto next = checkedAdd(*wide, *one);
  if (!next || *next < *wide) return std::nullopt;
  return next;
}
}  // namespace

auto Binder::evaluateEnumerator(EnumeratorAST* ast, const Type* fixedType)
    -> std::optional<ConstInt> {
  auto& expression = ast->expression;
  if (!expression->type || isDependent(unit_, expression)) return std::nullopt;

  StandardConversion conversions{unit_};
  conversions.setAccessingScope(scope());
  if (isCxx() &&
      traits.is_class_or_union(traits.remove_cvref(expression->type))) {
    if (fixedType) {
      if (isDependent(unit_, fixedType)) return std::nullopt;
      auto converted =
          conversions.convertedConstantExpression(expression, fixedType);
      if (!converted) {
        error(expression->firstSourceLocation(),
              std::format("enumerator value cannot be converted to '{}'",
                          to_diag_string(fixedType)));
        return std::nullopt;
      }
      expression = *converted;
      // Check the value returned by the conversion function before narrowing.
      if (auto cast = ast_cast<ImplicitCastExpressionAST>(expression);
          cast && (cast->castKind == ImplicitCastKind::kIntegralConversion ||
                   cast->castKind == ImplicitCastKind::kBooleanConversion))
        expression = cast->expression;
    } else {
      (void)conversions.convertClassOperand(
          expression, ClassOperandTarget::kIntegralOrUnscopedEnumeration);
    }
  }
  conversions.prepareConstantValueOperand(expression);
  if (!traits.is_integral_or_unscoped_enum(expression->type)) {
    error(expression->firstSourceLocation(),
          isC() ? "enumerator value must have integer type"
                : "enumerator value must have integral or unscoped enumeration "
                  "type");
    return std::nullopt;
  }

  auto value = ASTInterpreter{unit_, scope()}.evaluate(expression);
  if (auto integer = value ? std::get_if<ConstInt>(&*value) : nullptr)
    return *integer;
  if (!unit_->diagnosticsClient()->hasErrorWithin(
          expression->firstSourceLocation(), expression->lastSourceLocation()))
    error(expression->firstSourceLocation(),
          "enumerator value is not a constant expression");
  return std::nullopt;
}

void Binder::bind(EnumeratorAST* ast, EnumeratorSymbol* previous) {
  auto head = visit(EnumerationHeadOf{}, scope());
  auto fixedType =
      head && head->hasFixedUnderlyingType ? head->underlyingType : nullptr;
  const Type* type = fixedType ? fixedType : control()->getIntType();
  std::optional<ConstInt> value;

  if (ast->expression) {
    value = evaluateEnumerator(ast, fixedType);
    if (!fixedType) {
      type = traits.remove_cvref(ast->expression->type);
      if (isCxx())
        type = traits.underlying_type(type);
      else if (value && traits.converted_integral_constant(
                            control()->getIntType(), *value))
        type = control()->getIntType();
    }
  } else if (!previous) {
    value = ConstInt{0};
  } else {
    if (!fixedType)
      type = isC() ? traits.promoted_integer_type(previous->type())
                   : previous->type();
    if (previous->value()) {
      value = nextEnumeratorValue(std::get<ConstInt>(*previous->value()));
      if (!value)
        error(
            ast->identifierLoc,
            "no integral type can represent the incremented enumerator value");
    }
  }

  if (value && !isDependent(unit_, type)) {
    if (auto converted = traits.converted_integral_constant(type, *value)) {
      value = converted;
    } else if (fixedType) {
      auto location = ast->expression ? ast->expression->firstSourceLocation()
                                      : ast->identifierLoc;
      error(location,
            std::format("enumerator value is not representable in the "
                        "underlying type '{}'",
                        to_diag_string(fixedType)));
    } else {
      // Prefer the previous signedness. C23 requires it, but C++ can
      // use the other signedness when no wider type is available.
      std::span successor{&*value, 1};
      auto wider =
          traits.integral_promotion_candidate_representing(successor, type);
      if (!wider && isCxx())
        wider = traits.integral_promotion_candidate_representing(successor);
      if (wider) {
        type = wider;
        value = traits.integral_constant(type, value->toWideValue());
      } else {
        error(
            ast->identifierLoc,
            "no integral type can represent the incremented enumerator value");
        value.reset();
      }
    }
  }

  auto owner = isC() ? scope()->parent() : scope();
  auto symbol = control()->newEnumeratorSymbol(owner, ast->identifierLoc);
  ast->symbol = symbol;
  symbol->setName(ast->identifier);
  symbol->setType(isC() && fixedType ? scope()->type() : type);
  symbol->setValue(value);
  owner->addSymbol(symbol);
  if (isC()) return;

  if (auto scoped = symbol_cast<ScopedEnumSymbol>(scope()))
    symbol->setAccessSpecifier(scoped->accessSpecifier());
  if (auto unscoped = symbol_cast<EnumSymbol>(scope())) {
    symbol->setAccessSpecifier(unscoped->accessSpecifier());
    auto parentScope = unscoped->parent();
    auto u =
        control()->newUsingDeclarationSymbol(parentScope, ast->identifierLoc);
    u->setName(ast->identifier);
    nameDeclarations(u, symbol);
    parentScope->addSymbol(u);
    applyAccessSpecifier(u);
  }
}

namespace {
struct DeclaredScopeOfType {
  [[nodiscard]] auto operator()(const ClassType* type) const -> ScopeSymbol* {
    return type->symbol();
  }

  [[nodiscard]] auto operator()(const EnumType* type) const -> ScopeSymbol* {
    return type->symbol();
  }

  [[nodiscard]] auto operator()(const ScopedEnumType* type) const
      -> ScopeSymbol* {
    return type->symbol();
  }

  [[nodiscard]] auto operator()(const Type*) const -> ScopeSymbol* {
    return nullptr;
  }
};

[[nodiscard]] auto declaredScopeOfType(const Type* type) -> ScopeSymbol* {
  if (!type) return nullptr;
  return visit(DeclaredScopeOfType{}, type);
}
}  // namespace

void Binder::addTypeAliasToScope(TypeAliasSymbol* symbol) {
  auto scope = symbol->parent();
  auto name = symbol->name();

  for (auto declaration : scope->find(name)) {
    auto candidate = resolve_using_declaration(declaration);
    if (auto existing = symbol_cast<TypeAliasSymbol>(candidate)) {
      auto equivalent = TemplateEquivalence{unit_}.same(
          existing->templateDeclaration(), symbol->templateDeclaration());
      if (existing->type() && symbol->type()) {
        if (!redeclarationTypesEquivalent(unit_, existing->type(),
                                          symbol->type(), false)) {
          equivalent = false;
        }
      }
      if (equivalent) {
        addRedeclaration(existing->canonical(), symbol);
        return;
      }
    } else if (isC() && (symbol_cast<ClassSymbol>(candidate) ||
                         symbol_cast<EnumSymbol>(candidate))) {
      continue;
    } else if (declaredScopeOfType(symbol->type()) == candidate) {
      continue;
    }
    error(symbol->location(),
          std::format("conflicting declaration of '{}'", to_diag_string(name)));
    return;
  }
  scope->addSymbol(symbol);
}

void Binder::giveTypedefNameForLinkage(TypeAliasSymbol* alias,
                                       SpecifierAST* specifier) {
  Symbol* unnamed = nullptr;
  if (auto classSpecifier = ast_cast<ClassSpecifierAST>(specifier))
    unnamed = classSpecifier->symbol;
  else if (auto enumSpecifier = ast_cast<EnumSpecifierAST>(specifier))
    unnamed = enumSpecifier->symbol;
  if (!unnamed || unnamed->name() || unnamed->type() != alias->type()) return;
  unnamed->setName(alias->name());
}

auto Binder::aliasedType(SourceLocation identifierLoc, TypeIdAST* typeId,
                         List<AttributeSpecifierAST*>* attributeList,
                         List<AttributeSpecifierAST*>* gnuAttributeList)
    -> const Type* {
  if (!typeId) return nullptr;
  auto type =
      applyTypeAttributes(unit_, attributeList, typeId->type, identifierLoc);
  return applyTypeAttributes(unit_, gnuAttributeList, type, identifierLoc);
}

auto Binder::declareTypeAlias(SourceLocation identifierLoc,
                              const Identifier* identifier, TypeIdAST* typeId,
                              List<AttributeSpecifierAST*>* attributeList,
                              List<AttributeSpecifierAST*>* gnuAttributeList,
                              bool addSymbolToParentScope,
                              TemplateDeclarationAST* templateHead)
    -> TypeAliasSymbol* {
  if (!unit_->isInstantiatingTemplate())
    rejectAlignmentSpecifiers(unit_, attributeList, "a typedef-name");
  auto symbol = control()->newTypeAliasSymbol(declaringScope(), identifierLoc);
  applyAccessSpecifier(symbol);

  auto name = identifier;
  symbol->setName(name);

  if (typeId) {
    symbol->setType(
        aliasedType(identifierLoc, typeId, attributeList, gnuAttributeList));
  }
  setTemplateHead(symbol, templateHead);
  checkTemplateParameterDefaultOrder(symbol->canonical()->templateParameters());

  if (typeId) {
    for (auto specifier : ListView{typeId->typeSpecifierList})
      giveTypedefNameForLinkage(symbol, specifier);
  }

  if (addSymbolToParentScope) addTypeAliasToScope(symbol);

  return symbol;
}

namespace {

[[nodiscard]] auto joinsFunctionOverloadSet(Symbol* candidate) -> bool {
  if (symbol_cast<OverloadSetSymbol>(candidate)) return true;
  if (symbol_cast<FunctionSymbol>(candidate)) return true;
  auto usingDeclaration = symbol_cast<UsingDeclarationSymbol>(candidate);
  if (!usingDeclaration) return false;
  return (usingDeclaration->isUnresolved() &&
          !usingDeclaration->isUsingIfExists()) ||
         !usingDeclaration->introducedFunctions().empty();
}

struct TerminalNestedNameSpecifierName {
  auto operator()(GlobalNestedNameSpecifierAST*) const -> const Identifier* {
    return nullptr;
  }

  auto operator()(SimpleNestedNameSpecifierAST* ast) const
      -> const Identifier* {
    return ast->identifier;
  }

  auto operator()(DecltypeNestedNameSpecifierAST*) const -> const Identifier* {
    return nullptr;
  }
  auto operator()(PackIndexNestedNameSpecifierAST*) const -> const Identifier* {
    return nullptr;
  }

  auto operator()(TemplateNestedNameSpecifierAST* ast) const
      -> const Identifier* {
    return ast->templateId ? ast->templateId->identifier : nullptr;
  }
};

}  // namespace

auto Binder::usingDeclaratorNamesConstructor(UsingDeclaratorAST* ast) -> bool {
  if (!ast->nestedNameSpecifier || ast->typenameLoc) return false;
  auto nameId = ast_cast<NameIdAST>(ast->unqualifiedId);
  if (!nameId) return false;
  if (auto base = symbol_cast<ClassSymbol>(ast->nestedNameSpecifier->symbol);
      base && base->name() == nameId->identifier)
    return true;
  auto terminal =
      visit(TerminalNestedNameSpecifierName{}, ast->nestedNameSpecifier);
  return terminal && nameId->identifier == terminal;
}

auto Binder::bindInheritedConstructors(UsingDeclaratorAST* ast) -> bool {
  auto derived = symbol_cast<ClassSymbol>(scope());
  if (!derived) return false;

  auto lookupContext =
      ast->nestedNameSpecifier ? ast->nestedNameSpecifier->symbol : nullptr;
  auto base = symbol_cast<ClassSymbol>(lookupContext);
  if (!base) return isDependent(unit_, ast->nestedNameSpecifier);
  if (isDependent(unit_, base->type())) return true;
  base = base->resolvedDefinition();

  const auto isDirectBase =
      std::ranges::any_of(derived->baseClasses(), [&](BaseClassSymbol* b) {
        auto candidate = symbol_cast<ClassSymbol>(b->symbol());
        return candidate && candidate->resolvedDefinition() == base;
      });

  if (!isDirectBase) {
    error(ast->unqualifiedId->firstSourceLocation(),
          std::format("'{}' is not a direct base class of '{}'",
                      to_diag_string(base->name()),
                      to_diag_string(derived->name())));
    return true;
  }

  auto symbol = control()->newUsingDeclarationSymbol(
      derived, ast->unqualifiedId->firstSourceLocation());
  ast->symbol = symbol;
  symbol->setName(derived->name());
  symbol->setDeclarator(ast);
  nameDeclarations(symbol, base->constructorOverloadSet());

  derived->constructorOverloadSet()->addUsingDeclaration(symbol);
  return true;
}

void Binder::bind(UsingDeclaratorAST* ast, Symbol* target, bool usingIfExists) {
  auto makeDependentTypeTarget = [&]() -> Symbol* {
    if (!ast->typenameLoc) return nullptr;
    auto alias = control()->newTypeAliasSymbol(
        scope(), ast->unqualifiedId->firstSourceLocation());
    alias->setName(get_name(control(), ast->unqualifiedId));
    alias->setType(control()->getUnresolvedNameType(
        unit_, ast->nestedNameSpecifier, ast->unqualifiedId));
    return alias;
  };

  if (usingDeclaratorNamesConstructor(ast)) {
    if (bindInheritedConstructors(ast)) return;
  }

  if (ast->nestedNameSpecifier && !ast->nestedNameSpecifier->symbol) {
    if (rejectsUnresolvedNestedNameSpecifier(ast->nestedNameSpecifier)) return;
  }

  const bool dependentQualifier =
      inTemplate() && isDependent(unit_, ast->nestedNameSpecifier);

  if (dependentQualifier) target = makeDependentTypeTarget();

  bool unresolvedUsingIfExists = false;
  if (!dependentQualifier) {
    if (auto targetUsing = symbol_cast<UsingDeclarationSymbol>(target);
        targetUsing && targetUsing->isUnresolved() &&
        targetUsing->isUsingIfExists()) {
      unresolvedUsingIfExists = true;
    }
  }

  target = resolve_using_declaration(target);

  if (!target && !dependentQualifier) {
    if (usingIfExists || unresolvedUsingIfExists) {
      unresolvedUsingIfExists = true;
    } else if (!inTemplate()) {
      auto missingName = get_name(control(), ast->unqualifiedId);
      error(ast->unqualifiedId->firstSourceLocation(),
            std::format("using declaration refers to unresolved name '{}'",
                        to_diag_string(missingName)));
      return;
    } else {
      target = makeDependentTypeTarget();
    }
  }

  const auto name = get_name(control(), ast->unqualifiedId);

  auto symbol = control()->newUsingDeclarationSymbol(
      scope(), ast->unqualifiedId->firstSourceLocation());

  ast->symbol = symbol;

  applyAccessSpecifier(symbol);
  symbol->setName(name);
  symbol->setDeclarator(ast);
  nameDeclarations(symbol, target);
  symbol->setUsingIfExists(unresolvedUsingIfExists);

  if (!dependentQualifier) checkUsingDeclaratorAccess(ast, symbol);

  if (redeclaresOnlyMembersOf(symbol, scope())) return;

  const auto introducesFunctions =
      !symbol->isUnresolved() && !symbol->introducedFunctions().empty();
  const auto joinsAnOverloadSet =
      introducesFunctions ||
      (joinsFunctionOverloadSet(symbol) &&
       std::ranges::any_of(scope()->find(name), joinsFunctionOverloadSet));

  if (!joinsAnOverloadSet) {
    scope()->addSymbol(symbol);
    return;
  }

  overloadSetFor(scope(), name, symbol->location())
      ->addUsingDeclaration(symbol);
}

auto Binder::redeclaresOnlyMembersOf(UsingDeclarationSymbol* usingDeclaration,
                                     ScopeSymbol* scope) -> bool {
  const auto& functions = usingDeclaration->introducedFunctions();
  if (functions.empty()) return false;
  return std::ranges::all_of(functions, [scope](FunctionSymbol* function) {
    return function->parent() == scope;
  });
}

void Binder::checkUsingDeclaratorAccess(UsingDeclaratorAST* ast,
                                        UsingDeclarationSymbol* symbol) {
  if (usingDeclaratorNamesConstructor(ast)) return;
  if (!ast->nestedNameSpecifier) return;

  auto designatingClass =
      symbol_cast<ClassSymbol>(ast->nestedNameSpecifier->symbol);
  if (!designatingClass) return;

  const auto location = ast->unqualifiedId->firstSourceLocation();

  auto reportInaccessible = [&](Symbol* named) {
    if (!named) return;
    (void)checkMemberAccess(unit_, scope(), named, designatingClass, nullptr,
                            location);
  };

  const auto& introduced = symbol->introducedFunctions();
  if (introduced.empty()) {
    reportInaccessible(symbol->target());
    return;
  }

  for (auto function : introduced) reportInaccessible(function);
}

void Binder::declareBaseClass(BaseSpecifierAST* ast, Symbol* symbol) {
  auto baseClassSymbol = control()->newBaseClassSymbol(
      scope(), ast->unqualifiedId->firstSourceLocation());
  ast->symbol = baseClassSymbol;
  baseClassSymbol->setVirtual(ast->isVirtual);
  baseClassSymbol->setSymbol(symbol);
  baseClassSymbol->setName(symbol->name());
  baseClassSymbol->setAccessSpecifier(
      toAccessSpecifier(ast->accessSpecifier, defaultAccessSpecifier()));
}

void Binder::checkBaseClass(BaseSpecifierAST* ast, ClassSymbol* baseClass) {
  if (!baseClass) return;
  traits.require_complete_class(baseClass);

  const auto location = ast->unqualifiedId->firstSourceLocation();

  if (baseClass->isFinal()) {
    error(location, std::format("cannot derive from 'final' class '{}'",
                                to_diag_string(baseClass->name())));
  }

  if (baseClass->resolvedDefinition()->isUnion()) {
    error(location, std::format("union '{}' cannot be used as a base class",
                                to_diag_string(baseClass->name())));
  }

  auto derived = symbol_cast<ClassSymbol>(scope());
  if (derived && derived->isUnion()) {
    error(location, "a union cannot have base classes");
  }
}

auto Binder::bind(BaseSpecifierAST* ast, Symbol* resolvedType) -> Symbol* {
  const auto checkTemplates = unit_->config().checkTypes;

  if (ast->nestedNameSpecifier && !ast->nestedNameSpecifier->symbol) {
    if (rejectsUnresolvedNestedNameSpecifier(ast->nestedNameSpecifier))
      return nullptr;
  }

  Symbol* symbol = nullptr;

  if (auto decltypeId = ast_cast<DecltypeIdAST>(ast->unqualifiedId)) {
    if (auto classType =
            unqualified_cast<ClassType>(decltypeId->decltypeSpecifier->type)) {
      symbol = classType->symbol();
    }
  } else if (auto packIndexId = ast_cast<PackIndexIdAST>(ast->unqualifiedId)) {
    auto type = computed_specifier_type(unit_, packIndexId->typeSpecifier);
    if (auto classType = unqualified_cast<ClassType>(type)) {
      symbol = classType->symbol();
    } else if (type && isDependent(unit_, type)) {
      auto alias = control()->newTypeAliasSymbol(
          scope(), ast->unqualifiedId->firstSourceLocation());
      alias->setType(type);
      symbol = alias;
    }
  } else {
    symbol = resolve(ast->nestedNameSpecifier, ast->unqualifiedId,
                     checkTemplates, resolvedType);
  }

  auto namedSymbol = symbol;

  if (!symbol && isDependent(unit_, ast->nestedNameSpecifier)) {
    auto alias = control()->newTypeAliasSymbol(
        scope(), ast->unqualifiedId->firstSourceLocation());
    alias->setName(get_name(control(), ast->unqualifiedId));
    alias->setType(control()->getUnresolvedNameType(
        unit_, ast->nestedNameSpecifier, ast->unqualifiedId));
    symbol = alias;
  }

  if (auto typeAlias = symbol_cast<TypeAliasSymbol>(symbol)) {
    if (auto classType = unqualified_cast<ClassType>(typeAlias->type())) {
      symbol = classType->symbol();
    }
  }

  if (!symbol || !symbol->isClass()) {
    if (!symbol) {
      if (!inTemplate()) {
        auto baseName = get_name(control(), ast->unqualifiedId);
        error(ast->unqualifiedId->firstSourceLocation(),
              std::format("unknown base class '{}'", to_diag_string(baseName)));
      }
      return nullptr;
    }

    if (isDependent(unit_, symbol->type())) {
      declareBaseClass(ast, symbol);
      return namedSymbol;
    }
    if (!inTemplate()) {
      error(ast->unqualifiedId->firstSourceLocation(),
            "base class specifier must be a class");
    }
    return namedSymbol;
  }

  checkBaseClass(ast, symbol_cast<ClassSymbol>(symbol));
  declareBaseClass(ast, symbol);
  return namedSymbol;
}

void Binder::bind(NonTypeTemplateParameterAST* ast, int index, int depth) {
  auto symbol = control()->newNonTypeParameterSymbol(
      scope(), ast->declaration->firstSourceLocation());
  ast->symbol = symbol;
  ast->index = index;
  ast->depth = depth;

  symbol->setIndex(index);
  symbol->setDepth(depth);
  symbol->setName(ast->declaration->identifier);
  symbol->setParameterPack(ast->declaration->isPack);
  symbol->setObjectType(ast->declaration->type);
  scope()->addSymbol(symbol);

  checkConstantTemplateParameterType(ast);
}

void Binder::checkConstantTemplateParameterType(
    NonTypeTemplateParameterAST* ast) {
  auto type = ast->declaration->type;
  if (!type || isDependent(unit_, type)) return;
  if (containsPlaceholderType(type)) return;
  if (unit_->typeTraits().is_permitted_constant_template_parameter_type(type))
    return;
  error(ast->declaration->firstSourceLocation(),
        std::format("type '{}' is not permitted for a constant template "
                    "parameter",
                    to_diag_string(type)));
}

void Binder::bind(TypenameTypeParameterAST* ast, int index, int depth) {
  auto location = ast->identifier ? ast->identifierLoc : ast->classKeyLoc;

  auto symbol = control()->newTypeParameterSymbol(scope(), location, index,
                                                  depth, ast->isPack);
  ast->symbol = symbol;
  ast->index = index;
  ast->depth = depth;

  symbol->setName(ast->identifier);
  scope()->addSymbol(symbol);
}

void Binder::bind(ConstraintTypeParameterAST* ast, int index, int depth) {
  const auto isParameterPack = static_cast<bool>(ast->ellipsisLoc);
  auto symbol = control()->newConstraintTypeParameterSymbol(
      scope(), ast->identifierLoc, index, depth, isParameterPack);
  symbol->setName(ast->identifier);
  symbol->setTypeConstraint(ast->typeConstraint);
  ast->symbol = symbol;
  ast->index = index;
  ast->depth = depth;
  scope()->addSymbol(symbol);
}

void Binder::bind(TemplateTypeParameterAST* ast, int index, int depth) {
  std::vector<const Type*> parameters;

  for (auto param : ListView{ast->templateParameterList}) {
    if (param->symbol && param->symbol->type()) {
      parameters.push_back(param->symbol->type());
    }
  }

  auto symbol = control()->newTemplateTypeParameterSymbol(
      scope(), ast->templateLoc, index, depth, ast->isPack,
      std::move(parameters));

  symbol->setName(ast->identifier);
  symbol->setDeclaration(ast);

  ast->symbol = symbol;
  ast->index = index;
  ast->depth = depth;

  scope()->addSymbol(symbol);
}

void Binder::bind(ConceptDefinitionAST* ast) {
  auto templateParameters = currentTemplateParameters();

  if (!admitsDeclarationKeyword(scope_, false, TokenKind::T_CONCEPT))
    reportMisplacedSpecifier(ast->conceptLoc, TokenKind::T_CONCEPT);

  auto symbol =
      control()->newConceptSymbol(declaringScope(), ast->identifierLoc);
  symbol->setName(ast->identifier);
  if (templateParameters) {
    symbol->setTemplateParameters(templateParameters);
  }
  ast->symbol = symbol;

  declaringScope()->addSymbol(symbol);
}

void Binder::bind(DeductionGuideAST* ast,
                  TemplateDeclarationAST* templateHead) {
  auto templateParameters = currentTemplateParameters();

  auto symbol =
      control()->newDeductionGuideSymbol(declaringScope(), ast->identifierLoc);
  symbol->setName(ast->identifier);
  if (templateParameters) {
    symbol->setTemplateParameters(templateParameters);
  }
  if (ast->explicitSpecifier) {
    symbol->setExplicit(true);
  }
  symbol->setDeclaration(ast);
  if (templateHead) symbol->setTemplateDeclaration(templateHead);
  ast->symbol = symbol;

  auto parameterTypes =
      getParameterTypes(unit_, ast->parameterDeclarationClause);
  bool isVariadic = false;

  if (auto params = ast->parameterDeclarationClause) {
    isVariadic = params->isVariadic;
  }

  auto primaryTemplate = ast->templateId
                             ? symbol_cast<ClassSymbol>(ast->templateId->symbol)
                             : nullptr;
  if (!primaryTemplate) return;

  ClassSymbol* deducedClassSymbol = primaryTemplate;

  if (auto templateDecl = primaryTemplate->templateDeclaration();
      templateDecl && ast->templateId->templateArgumentList) {
    const bool dependent = std::ranges::any_of(
        ListView{ast->templateId->templateArgumentList},
        [&](TemplateArgumentAST* argument) {
          return isDependentTemplateArgument(unit_, argument);
        });
    auto templateArgs =
        Substitution(unit_, templateDecl, ast->templateId->templateArgumentList)
            .templateArguments();

    if (!templateArgs.empty()) {
      if (auto cached =
              primaryTemplate->findSpecialization(unit_, templateArgs)) {
        deducedClassSymbol = symbol_cast<ClassSymbol>(cached);
      } else {
        auto parentScope = primaryTemplate->parent();
        auto spec =
            control()->newClassSymbol(parentScope, primaryTemplate->location());
        spec->setName(primaryTemplate->name());
        spec->setType(control()->getClassType(spec));
        primaryTemplate->addSpecialization(unit_, std::move(templateArgs),
                                           spec);
        primaryTemplate->setPendingInstantiation(
            spec, ast->templateId->templateArgumentList,
            ast->templateId->identifierLoc, !dependent);
        deducedClassSymbol = spec;
      }
    }
  }

  const Type* returnType =
      deducedClassSymbol ? deducedClassSymbol->type() : nullptr;
  if (!returnType) return;

  auto funcType = control()->getFunctionType(
      returnType, std::move(parameterTypes), isVariadic, {}, {}, false);
  symbol->setType(funcType);

  primaryTemplate->addDeductionGuide(symbol);
}

auto Binder::delimitsFunctionScope(ScopeSymbol* scope) -> bool {
  if (scope->isFunction() || scope->isLambda()) return true;
  return scope->isClassOrNamespace();
}

auto Binder::enclosingFunctionScope(ScopeSymbol* scope) -> ScopeSymbol* {
  while (scope && !delimitsFunctionScope(scope)) scope = scope->parent();
  return scope;
}

auto Binder::enclosingLambda(ScopeSymbol* scope) -> LambdaSymbol* {
  auto functionScope = enclosingFunctionScope(scope);
  if (!functionScope) return nullptr;
  return visit(LambdaOfScope{}, functionScope);
}

void Binder::recordLambdaContext(LambdaSymbol* lambda) {
  auto context = lambda->parent();
  lambda->setContainingFunction(functionWhoseBodyContains(context));
  if (initializerOwner_ &&
      closure_declaring_scope(context) == initializerScope_)
    lambda->setInitializerOwner(initializerOwner_);
  lambda->setThisType(enclosingThisType(context));
  lambda->setThisOdrUsable(isThisOdrUsable(context));
}

auto Binder::isThisOdrUsable(ScopeSymbol* scope) -> bool {
  auto capturesThis = [](LambdaExpressionAST* lambda) {
    if (lambda->captureDefault != TokenKind::T_EOF_SYMBOL) return true;
    for (auto capture : ListView{lambda->captureList}) {
      if (ast_cast<ThisLambdaCaptureAST>(capture)) return true;
      if (ast_cast<DerefThisLambdaCaptureAST>(capture)) return true;
    }
    return false;
  };

  auto lambda = enclosingLambda(scope);
  if (!lambda) return true;
  if (!capturesThis(lambda->declaration())) return false;
  return lambda->isThisOdrUsable();
}

auto Binder::thisCaptureType(LambdaSymbol* lambda, SourceLocation loc)
    -> const Type* {
  auto thisType = lambda->thisType();
  if (!thisType) {
    error(loc, "'this' cannot be captured in this context");
    return nullptr;
  }
  if (lambda->isThisOdrUsable()) return thisType;
  error(loc,
        "'*this' cannot be implicitly captured in a lambda with no "
        "capture-default specified");
  return nullptr;
}

auto Binder::lookupCaptureName(ScopeSymbol* scope, const Name* name)
    -> Symbol* {
  auto captureMember = [name](LambdaSymbol* lambda) -> FieldSymbol* {
    auto closure = lambda->closureType();
    if (!closure) return nullptr;
    for (auto candidate : closure->find(name)) {
      if (auto field = symbol_cast<FieldSymbol>(candidate)) return field;
    }
    return nullptr;
  };

  for (auto current = scope; current;) {
    auto lambda = visit(LambdaOfScope{}, current);
    if (!lambda) {
      for (auto candidate : current->find(name)) return candidate;
      current = current->parent();
      continue;
    }
    if (auto field = captureMember(lambda)) return field;
    for (auto candidate : lambda->find(name)) return candidate;
    current = lambda->parent();
  }
  return nullptr;
}

auto Binder::isCapturableLocalEntity(Symbol* symbol) -> bool {
  if (!symbol) return false;
  if (symbol_cast<ParameterPackSymbol>(symbol)) return true;
  if (auto field = symbol_cast<FieldSymbol>(symbol))
    return traits.is_closure_type(field->parent());
  return traits.is_local_entity(symbol);
}

auto Binder::checkCapturedEntity(Symbol* symbol, const Identifier* identifier,
                                 SourceLocation loc) -> bool {
  if (isCapturableLocalEntity(symbol)) return true;

  if (symbol_cast<FieldSymbol>(symbol)) {
    error(loc, std::format("class member '{}' cannot appear in capture list "
                           "as it is not a variable",
                           identifier->name()));
  } else if (symbol_cast<VariableSymbol>(symbol)) {
    error(loc, std::format("'{}' cannot be captured because it does not have "
                           "automatic storage duration",
                           identifier->name()));
  } else {
    error(loc, std::format("'{}' in capture list does not name a variable",
                           identifier->name()));
  }

  return false;
}

auto Binder::enclosingThisType(ScopeSymbol* scope) -> const Type* {
  if (unit_->isDefaultArgument()) return nullptr;
  FunctionParametersSymbol* declarator = nullptr;
  auto functionScope = scope;
  for (; functionScope && !delimitsFunctionScope(functionScope);
       functionScope = functionScope->parent()) {
    if (auto parameters = symbol_cast<FunctionParametersSymbol>(functionScope))
      declarator = parameters;
  }
  if (!functionScope) return nullptr;

  if (auto lambda = visit(LambdaOfScope{}, functionScope))
    return lambdaThisType(lambda);

  if (auto function = symbol_cast<FunctionSymbol>(functionScope))
    return memberFunctionThisType(function);

  auto classSymbol = symbol_cast<ClassSymbol>(functionScope);
  if (!classSymbol) return nullptr;

  if (declarator) {
    if (!declarator->declaresImplicitObjectMemberFunction()) return nullptr;
    return control()->getPointerType(
        traits.add_cv(classSymbol->type(), declarator->cvQualifiers()));
  }

  auto field = unit_->defaultMemberInitializerField();
  if (!field || field->parent() != classSymbol) return nullptr;
  return control()->getPointerType(classSymbol->type());
}

auto Binder::lambdaThisType(LambdaSymbol* lambda) -> const Type* {
  auto closure = lambda->closureType();
  auto capture = closure ? closure->capturedThisField() : nullptr;
  if (!capture) return lambda->thisType();
  auto type = capture->type();
  if (traits.is_pointer(type)) return type;
  if (auto call = closure->functionCallOperator()) {
    if (auto callType = type_cast<FunctionType>(call->type()))
      type = traits.add_cv(type, callType->cvQualifiers());
  }
  return control()->getPointerType(type);
}

auto Binder::memberFunctionThisType(FunctionSymbol* function) -> const Type* {
  if (!is_class_member(function)) return nullptr;
  if (function->isStatic() || function->hasExplicitObjectParameter())
    return nullptr;
  auto classSymbol = symbol_cast<ClassSymbol>(function->parent());
  if (!classSymbol) return nullptr;
  auto functionType = type_cast<FunctionType>(function->type());
  auto cv = functionType ? functionType->cvQualifiers() : CvQualifiers::kNone;
  return control()->getPointerType(traits.add_cv(classSymbol->type(), cv));
}

namespace {
[[nodiscard]] auto namesNonStaticMember(Symbol* symbol) -> bool {
  if (!symbol) return false;

  if (auto field = symbol_cast<FieldSymbol>(symbol)) return !field->isStatic();

  return std::ranges::any_of(
      views::each_function(symbol), [](FunctionSymbol* function) {
        return function->isImplicitObjectMemberFunction();
      });
}

struct ThisUseFinder : ASTVisitor {
  bool found = false;

  void visit(ThisExpressionAST*) override { found = true; }
  void visit(DerefThisLambdaCaptureAST*) override { found = true; }

  void visit(IdExpressionAST* ast) override {
    if (namesNonStaticMember(ast->symbol)) found = true;
    ASTVisitor::visit(ast);
  }

  void visit(UnaryExpressionAST* ast) override {
    auto id = ast_cast<IdExpressionAST>(ast->expression);
    if (ast->op == TokenKind::T_AMP && id && id->nestedNameSpecifier &&
        namesNonStaticMember(id->symbol))
      return;
    ASTVisitor::visit(ast);
  }

  void visit(LambdaExpressionAST* ast) override {
    for (auto capture : ListView{ast->captureList}) accept(capture);
  }
};

struct OdrUsedLocalFinder : ASTVisitor {
  OdrUsedLocalFinder(TranslationUnit* unit, ScopeSymbol* point,
                     bool defersDependentUses, bool entersNestedLambdaBodies)
      : unit_(unit),
        point_(point ? point : unit->globalScope()),
        defersDependentUses_(defersDependentUses),
        entersNestedLambdaBodies_(entersNestedLambdaBodies),
        nonOdrUses_(unit->control()->scratchMemory()),
        addresses_(unit->control()->scratchMemory()) {}

  std::vector<IdExpressionAST*> uses;
  std::vector<IdExpressionAST*> deferredUses;
  std::vector<IdExpressionAST*> captureUses;

  [[nodiscard]] auto preVisit(AST* ast) -> bool override {
    if (isTypeDependentExpression(ast)) dependentExpressions_.push_back(ast);
    return true;
  }

  void postVisit(AST* ast) override {
    if (dependentExpressions_.empty()) return;
    if (dependentExpressions_.back() == ast) dependentExpressions_.pop_back();
  }

  void visit(IdExpressionAST* ast) override {
    accept(ast->nestedNameSpecifier);
    visitTemplateUse(ast->unqualifiedId, ast->symbol);
    if (ast->nestedNameSpecifier) return;
    if (!ast->symbol) return;
    auto traits = unit_->typeTraits();
    if (nonOdrUses_.contains(ast)) return;
    if (traits.is_reference(ast->symbol->type()) &&
        traits.is_usable_in_constant_expressions(ast->symbol, point_))
      return;
    if (isOdrUseDeferred(ast->symbol)) return deferredUses.push_back(ast);
    uses.push_back(ast);
  }

  void visit(ImplicitCastExpressionAST* ast) override {
    if (ast->castKind == ImplicitCastKind::kLValueToRValueConversion &&
        ast->expression && ast->expression->type) {
      auto traits = unit_->typeTraits();
      auto type = ast->expression->type;
      if (!traits.is_volatile(type) && !traits.is_class_or_union(type))
        markNonOdrUses(ast->expression, true);
    }
    ASTVisitor::visit(ast);
  }

  void visit(NamedTypeSpecifierAST* ast) override {
    accept(ast->nestedNameSpecifier);
    visitTemplateUse(ast->unqualifiedId, ast->symbol);
  }

  void visit(SimpleTemplateIdAST* ast) override {
    visitTemplateArguments(ast->templateArgumentList, ast->symbol);
  }

  void visit(TemplateNestedNameSpecifierAST* ast) override {
    accept(ast->nestedNameSpecifier);
    if (ast->templateId) visitTemplateUse(ast->templateId, ast->symbol);
  }

  void visit(MemberExpressionAST* ast) override {
    auto traits = unit_->typeTraits();
    if (auto field = dotField(ast);
        field && traits.is_reference(field->type())) {
      auto base = ast->baseExpression;
      if (base && !traits.is_volatile(base->type))
        markNonOdrUses(ast->baseExpression, true);
    }
    accept(ast->baseExpression);
    accept(ast->nestedNameSpecifier);
    visitTemplateUse(ast->unqualifiedId, ast->symbol);
  }

  void visit(LambdaExpressionAST* ast) override {
    if (entersNestedLambdaBodies_) {
      std::vector<AST*> enclosingExpressions;
      enclosingExpressions.swap(dependentExpressions_);
      auto closure = ast->symbol ? ast->symbol->closureType() : nullptr;
      auto callOperator = closure ? closure->functionCallOperator() : nullptr;
      auto enclosingPoint = std::exchange(
          point_, callOperator ? callOperator : unit_->globalScope());
      ASTVisitor::visit(ast);
      point_ = enclosingPoint;
      dependentExpressions_.swap(enclosingExpressions);
      return;
    }
    for (auto capture : ListView{ast->captureList}) {
      const auto mark = uses.size();
      accept(capture);
      if (is_init_capture(capture)) continue;
      captureUses.insert(captureUses.end(), uses.begin() + mark, uses.end());
    }
  }

  void visit(SizeofExpressionAST*) override {}
  void visit(SizeofPackExpressionAST*) override {}
  void visit(AlignofExpressionAST*) override {}
  void visit(NoexceptExpressionAST*) override {}
  void visit(DecltypeSpecifierAST*) override {}
  void visit(RequiresExpressionAST*) override {}
  void visit(ReflectExpressionAST*) override {}
  void visit(DefaultInitializerExpressionAST*) override {}

 private:
  void visitTemplateUse(UnqualifiedIdAST* id, Symbol* symbol) {
    if (!symbol) {
      if (auto simple = ast_cast<SimpleTemplateIdAST>(id))
        symbol = simple->symbol;
    }
    if (auto arguments = get_template_arguments(id))
      return visitTemplateArguments(arguments, symbol);
    accept(id);
  }

  [[nodiscard]] static auto normalizedArgumentType(
      const TemplateArgument& argument, std::size_t packIndex) -> const Type* {
    auto symbol = std::get_if<Symbol*>(&argument);
    if (!symbol || !*symbol) return nullptr;
    if (auto pack = symbol_cast<ParameterPackSymbol>(*symbol)) {
      auto elements = pack->elements();
      if (packIndex >= elements.size()) return nullptr;
      auto element = elements[packIndex];
      return element ? element->type() : nullptr;
    }
    return (*symbol)->type();
  }

  void visitTemplateArguments(List<TemplateArgumentAST*>* arguments,
                              Symbol* symbol) {
    auto primary = primary_template_of(symbol);
    auto declaration = template_declaration_of(primary ? primary : symbol);
    auto parameter = declaration ? declaration->templateParameterList : nullptr;
    auto normalized = template_arguments_of(symbol);
    std::size_t parameterIndex = 0;
    std::size_t packIndex = 0;
    for (auto argument : ListView{arguments}) {
      auto nonType =
          parameter ? ast_cast<NonTypeTemplateParameterAST>(parameter->value)
                    : nullptr;
      auto type = nonType && nonType->declaration ? nonType->declaration->type
                                                  : nullptr;
      if (parameterIndex < normalized.size()) {
        if (auto concrete =
                normalizedArgumentType(normalized[parameterIndex], packIndex))
          type = concrete;
      }
      visitTemplateArgument(argument, type);

      if (parameter && is_template_parameter_pack(parameter->value->symbol)) {
        ++packIndex;
        continue;
      }
      if (parameter) parameter = parameter->next;
      ++parameterIndex;
    }
  }

  void visitTemplateArgument(TemplateArgumentAST* argument, const Type* type) {
    auto value = ast_cast<ExpressionTemplateArgumentAST>(argument);
    if (!value) return accept(argument);
    if (readsTemplateArgument(value->expression, type))
      markNonOdrUses(value->expression, false);
    if (defersDependentUses_ && (!type || isDependent(unit_, type))) {
      dependentExpressions_.push_back(argument);
      ASTVisitor::visit(value);
      dependentExpressions_.pop_back();
      return;
    }
    accept(argument);
  }

  [[nodiscard]] auto readsTemplateArgument(ExpressionAST* expression,
                                           const Type* target) -> bool {
    if (!expression || !is_glvalue(expression)) return false;
    auto traits = unit_->typeTraits();
    if (!traits.is_scalar(expression->type)) return false;
    if (!target || traits.is_reference(target)) return false;
    if (type_cast<AutoType>(target)) return true;
    if (isDependent(unit_, target)) return false;
    if (!traits.is_class_or_union(target)) return true;

    auto sequence =
        StandardConversion{unit_}.computeConversionSequence(expression, target);
    return std::ranges::any_of(sequence.udc.firstSteps, [](const auto& step) {
      return step.kind == ImplicitCastKind::kLValueToRValueConversion;
    });
  }

  [[nodiscard]] static auto dotField(MemberExpressionAST* member)
      -> FieldSymbol* {
    if (member->accessOp != TokenKind::T_DOT) return nullptr;
    auto field = symbol_cast<FieldSymbol>(member->symbol);
    return field && !field->isStatic() ? field : nullptr;
  }

  void useConstantStorage(ExpressionAST*& expression, Symbol* symbol) {
    auto variable = symbol_cast<VariableSymbol>(symbol);
    if (!variable || !variable->constValue()) return;
    if (unit_->typeTraits().has_static_storage_duration(variable)) return;
    if (unit_->typeTraits().is_reference(variable->type())) return;

    auto callOperator = symbol_cast<FunctionSymbol>(point_);
    if (!callOperator) return;
    auto closure = symbol_cast<ClassSymbol>(callOperator->parent());
    if (!closure || variable->hasEnclosingSymbol(closure)) return;

    auto entry =
        std::ranges::find(addresses_, variable, &ConstantAddress::first);
    if (entry == addresses_.end()) {
      auto storage = unit_->control()->newStaticConstant(
          variable->type(), *variable->constValue(), variable->location(),
          "constant");
      auto address = unit_->arena()->make<ConstValue>(
          std::make_shared<ConstAddress>(storage));
      addresses_.emplace_back(variable, address);
      entry = std::prev(addresses_.end());
    }
    expression = ConstExpressionAST::create(
        unit_->arena(), expression, entry->second, false,
        ConstantEvaluationKind::kNone, nullptr, expression->valueCategory,
        expression->type);
  }

  void markNonOdrUses(ExpressionAST*& expression, bool needsStorage) {
    if (auto constant = ast_cast<ConstExpressionAST>(expression))
      return markNonOdrUses(constant->expression, false);
    if (auto nested = ast_cast<NestedExpressionAST>(expression))
      return markNonOdrUses(nested->expression, needsStorage);
    if (auto conditional = ast_cast<ConditionalExpressionAST>(expression);
        conditional && is_glvalue(conditional)) {
      markNonOdrUses(conditional->iftrueExpression, needsStorage);
      return markNonOdrUses(conditional->iffalseExpression, needsStorage);
    }
    if (auto member = ast_cast<MemberExpressionAST>(expression);
        member && dotField(member))
      return markNonOdrUses(member->baseExpression, needsStorage);
    if (auto subscript = ast_cast<SubscriptExpressionAST>(expression);
        subscript && !subscript->symbol && subscript->baseExpression &&
        unit_->typeTraits().is_array(subscript->baseExpression->type))
      return markNonOdrUses(subscript->baseExpression, needsStorage);
    auto binary = ast_cast<BinaryExpressionAST>(expression);
    if (binary && !binary->symbol) {
      if (binary->op == TokenKind::T_COMMA)
        return markNonOdrUses(binary->rightExpression, needsStorage);
      if (binary->op == TokenKind::T_DOT_STAR)
        return markNonOdrUses(binary->leftExpression, needsStorage);
    }
    auto id = ast_cast<IdExpressionAST>(expression);
    if (!id) return;
    if (!unit_->typeTraits().is_usable_in_non_odr_read(id->symbol, point_))
      return;
    nonOdrUses_.insert(id);
    if (needsStorage) useConstantStorage(expression, id->symbol);
  }

  [[nodiscard]] auto isTypeDependentExpression(AST* ast) -> bool {
    if (!defersDependentUses_) return false;
    auto expression = ast_cast<ExpressionAST>(ast);
    return expression && expression->type &&
           isDependent(unit_, expression->type);
  }

  [[nodiscard]] auto isOdrUseDeferred(Symbol* symbol) -> bool {
    if (dependentExpressions_.empty()) return false;
    return unit_->typeTraits().is_usable_in_constant_expressions(symbol,
                                                                 point_);
  }

  TranslationUnit* unit_;
  ScopeSymbol* point_;
  bool defersDependentUses_;
  bool entersNestedLambdaBodies_;
  std::vector<AST*> dependentExpressions_;
  InsertionOrderedSet<IdExpressionAST*,
                      std::pmr::polymorphic_allocator<IdExpressionAST*>>
      nonOdrUses_;
  using ConstantAddress = std::pair<VariableSymbol*, const ConstValue*>;
  std::pmr::vector<ConstantAddress> addresses_;
};

}  // namespace

void Binder::applyFunctionDefinitionKind(FunctionSymbol* functionSymbol,
                                         FunctionBodyAST* functionBody) {
  if (!functionSymbol) return;

  if (auto deleted = ast_cast<DeleteFunctionBodyAST>(functionBody)) {
    if (functionSymbol->canonical() != functionSymbol)
      error(deleted->deleteLoc,
            std::format("deleted definition of '{}' is not the first "
                        "declaration of the function",
                        to_diag_string(functionSymbol->name())));
    functionSymbol->setDeleted(true);
    return;
  }

  if (!ast_cast<DefaultFunctionBodyAST>(functionBody)) return;

  functionSymbol->setDefaulted(true);

  const auto isFirstDeclaration = functionSymbol->canonical() == functionSymbol;

  if (isFirstDeclaration) functionSymbol->setConstexpr(true);

  if (std::ranges::any_of(functionSymbol->parameters(),
                          &ParameterSymbol::hasDefaultArgument)) {
    error(functionSymbol->location(),
          "an explicitly-defaulted function shall not have default arguments");
  }

  checkDefaultedFunction(functionSymbol);
}

namespace {

struct DisallowedAlignmentSubject {
  [[nodiscard]] auto operator()(VariableSymbol*) const
      -> std::optional<std::string_view> {
    return std::nullopt;
  }
  [[nodiscard]] auto operator()(FieldSymbol* field) const
      -> std::optional<std::string_view> {
    if (field->isBitField()) return "a bit-field";
    return std::nullopt;
  }
  [[nodiscard]] auto operator()(ClassSymbol*) const
      -> std::optional<std::string_view> {
    return std::nullopt;
  }
  [[nodiscard]] auto operator()(ParameterSymbol*) const
      -> std::optional<std::string_view> {
    return "a function parameter";
  }
  [[nodiscard]] auto operator()(FunctionSymbol*) const
      -> std::optional<std::string_view> {
    return "a function";
  }
  [[nodiscard]] auto operator()(EnumSymbol*) const
      -> std::optional<std::string_view> {
    return "an enumeration";
  }
  [[nodiscard]] auto operator()(ScopedEnumSymbol*) const
      -> std::optional<std::string_view> {
    return "an enumeration";
  }
  [[nodiscard]] auto operator()(TypeAliasSymbol*) const
      -> std::optional<std::string_view> {
    return "a typedef-name";
  }
  [[nodiscard]] auto operator()(NamespaceSymbol*) const
      -> std::optional<std::string_view> {
    return "a namespace";
  }
  [[nodiscard]] auto operator()(Symbol*) const
      -> std::optional<std::string_view> {
    return std::nullopt;
  }
};

}  // namespace

void Binder::rejectDisallowedAlignment(
    Symbol* symbol, List<AttributeSpecifierAST*>* attributes,
    List<AttributeSpecifierAST*>* typeAttributes) {
  if (!symbol || unit_->isInstantiatingTemplate()) return;
  auto subject = visit(DisallowedAlignmentSubject{}, symbol);
  if (!subject) return;
  rejectAlignmentSpecifiers(unit_, attributes, *subject, typeAttributes);
}

void Binder::applyDeclarationAttributes(
    Symbol* symbol, List<AttributeSpecifierAST*>* attributes,
    DeclaratorAST* declarator, List<AttributeSpecifierAST*>* typeAttributes) {
  if (!symbol) return;

  const bool isVulkan =
      control()->memoryLayout()->deviceProfile() == DeviceProfile::kVulkan11F32;
  if (isVulkan &&
      (symbol->isVariable() || symbol->isField() || symbol->isParameter()) &&
      traits.is_volatile(symbol->type())) {
    error(symbol->location(),
          "volatile-qualified objects are not supported by the device profile");
  }

  List<AttributeSpecifierAST*>* entityAttrList = nullptr;
  List<AttributeSpecifierAST*>* termAttrList = nullptr;
  auto bitfield =
      declarator ? ast_cast<BitfieldDeclaratorAST>(declarator->coreDeclarator)
                 : nullptr;
  if (bitfield) {
    entityAttrList = bitfield->attributeList;
    termAttrList = bitfield->trailingAttributeList;
  } else if (declarator) {
    if (auto declaratorId = getDeclaratorId(declarator))
      entityAttrList = declaratorId->attributeList;
    DeclaratorChunkAST* lastChunk = nullptr;
    for (auto chunk : ListView{declarator->declaratorChunkList})
      lastChunk = chunk;
    if (lastChunk)
      termAttrList =
          visit([](auto chunk) { return chunk->attributeList; }, lastChunk);
  }
  if (!attributes && !entityAttrList && !termAttrList && !typeAttributes) {
    if (isVulkan && symbol->isFunction()) applyDeviceAttributes(symbol, {});
    return;
  }

  if (attributes || typeAttributes)
    rejectDisallowedAlignment(symbol, attributes, typeAttributes);
  if (entityAttrList)
    rejectDisallowedAlignment(symbol, entityAttrList, nullptr);

  if (attributes && !attributes->next && !entityAttrList && !termAttrList) {
    if (auto single = specifierAttributes(unit_, attributes->value);
        single && !single->empty()) {
      auto canonical = symbol->canonical() ? symbol->canonical() : symbol;
      if (!canonical->attributes() || canonical->attributes() == single)
        applyAttributes(symbol, single);
      else
        applyAttributeMap(symbol, *single);
    }
  } else if (attributes || entityAttrList || termAttrList) {
    auto collected = collectAttributes(unit_, attributes);
    if (entityAttrList) {
      auto entityAttributes = collectAttributes(unit_, entityAttrList);
      collected = mergeAttributes(std::move(collected), &entityAttributes);
    }
    if (termAttrList) {
      auto gnuAttributes = collectGnuAttributes(unit_, termAttrList);
      collected = mergeAttributes(std::move(collected), &gnuAttributes);
    }
    applyAttributeMap(symbol, std::move(collected));
  }

  std::vector<AttributeRef> deviceAttributes;
  auto function = symbol_cast<FunctionSymbol>(symbol);
  for (auto list : {attributes, entityAttrList, termAttrList}) {
    if (!list) continue;
    auto attrs = knownAttributes(unit_, list);
    if (attrs.empty()) continue;
    if (function) {
      applyConstructorAttribute(function, attrs);
      applyDestructorAttribute(function, attrs);
    }
    applyAlignedAttribute(symbol, attrs);
    for (const auto& attribute : attrs) {
      if (attributeInfo(attribute.kind()).availability ==
          AttributeAvailability::kDeviceProfile)
        deviceAttributes.push_back(attribute);
    }
  }

  if (!deviceAttributes.empty() || (isVulkan && function))
    applyDeviceAttributes(symbol, deviceAttributes);
}

void Binder::inheritDeclarationAttributes(Symbol* symbol, Symbol* pattern) {
  if (!symbol || !pattern) return;
  auto attributes = pattern->attributes();
  if (!attributes) return;
  auto canonical = symbol->canonical() ? symbol->canonical() : symbol;
  if (!canonical->attributes() || canonical->attributes() == attributes)
    applyAttributes(symbol, attributes);
  else
    applyAttributeMap(symbol, *attributes);
  auto function = symbol_cast<FunctionSymbol>(symbol);
  auto source = symbol_cast<FunctionSymbol>(pattern);
  if (!function || !source) return;
  function->setConstructorPriority(source->constructorPriority());
  function->setDestructorPriority(source->destructorPriority());
}

void Binder::applyEnableIfAttributes(FunctionSymbol* function,
                                     List<AttributeSpecifierAST*>* attributes) {
  auto conditions = function->enableIfConditions();
  for (auto attribute :
       findAttributes(unit_, attributes, AttributeKind::kEnableIf)) {
    auto clause = attribute.argumentClause;
    if (!clause || !clause->expressionList || !clause->expressionList->next ||
        clause->expressionList->next->next) {
      error(attribute.location, "'enable_if' attribute requires two arguments");
      continue;
    }
    auto condition = clause->expressionList->value;
    auto message = clause->expressionList->next->value;
    if (!ast_cast<StringLiteralExpressionAST>(message)) {
      error(attribute.location, "'enable_if' message must be a string literal");
      continue;
    }
    conditions.push_back(condition);
  }
  function->setEnableIfConditions(std::move(conditions));
}

auto Binder::requestedPriority(std::span<const AttributeRef> attributes,
                               AttributeKind kind)
    -> std::optional<std::uint32_t> {
  auto found = std::ranges::find(attributes, kind, &AttributeRef::kind);
  if (found == attributes.end()) return std::nullopt;
  const auto& attribute = *found;
  const auto name = attribute.spelling->name;
  auto clause = attribute.argumentClause;
  if (!clause || !clause->expressionList) return 65535;
  if (clause->expressionList->next) {
    error(attribute.location,
          std::format("'{}' attribute requires at most one argument", name));
    return std::nullopt;
  }
  ASTInterpreter interp{unit_, scope()};
  auto value = interp.evaluate(clause->expressionList->value);
  auto integer = value ? interp.toInt(*value) : std::nullopt;
  if (!integer || *integer < 0 || *integer > 65535) {
    error(attribute.location,
          std::format("'{}' priority must be an integer constant from 0 to "
                      "65535",
                      name));
    return std::nullopt;
  }
  return static_cast<std::uint32_t>(*integer);
}

void Binder::applyConstructorAttribute(
    FunctionSymbol* function, std::span<const AttributeRef> attributes) {
  auto priority = requestedPriority(attributes, AttributeKind::kConstructor);
  if (!priority) return;
  function->setConstructorPriority(priority);
  function->canonical()->setConstructorPriority(priority);
  function->setUsed(true);
  function->canonical()->setUsed(true);
}

void Binder::applyDestructorAttribute(
    FunctionSymbol* function, std::span<const AttributeRef> attributes) {
  auto priority = requestedPriority(attributes, AttributeKind::kDestructor);
  if (!priority) return;
  function->setDestructorPriority(priority);
  function->canonical()->setDestructorPriority(priority);
  function->setUsed(true);
  function->canonical()->setUsed(true);
}

void Binder::applyAttributeMap(Symbol* symbol, AttributeMap collected) {
  if (!symbol || collected.empty()) return;

  auto canonical = symbol->canonical();
  if (!canonical) canonical = symbol;

  applyAttributes(symbol, control()->getAttributes(mergeAttributes(
                              std::move(collected), canonical->attributes())));
}

void Binder::applyAttributes(Symbol* symbol, const AttributeMap* merged) {
  auto canonical = symbol->canonical();
  if (!canonical) canonical = symbol;

  symbol->setAttributes(merged);
  canonical->setAttributes(merged);

  if (!merged) return;

  const Attribute* abiTagAttr = nullptr;
  bool isNodiscard = false;
  bool isUsed = false;
  bool isExcluded = false;
  bool isTrivialAbi = false;
  bool isNoReturn = false;
  bool isNoThrow = false;

  for (const auto& attribute : *merged) {
    if (!attribute.kind) continue;
    switch (*attribute.kind) {
      case AttributeKind::kAbiTag:
        if (!abiTagAttr) abiTagAttr = &attribute;
        break;
      case AttributeKind::kNodiscard:
      case AttributeKind::kWarnUnusedResult:
        isNodiscard = true;
        break;
      case AttributeKind::kUsed:
        isUsed = true;
        break;
      case AttributeKind::kExcludeFromExplicitInstantiation:
        isExcluded = true;
        break;
      case AttributeKind::kTrivialAbi:
        isTrivialAbi = true;
        break;
      case AttributeKind::kNoreturn:
        isNoReturn = true;
        break;
      case AttributeKind::kNothrow:
        isNoThrow = true;
        break;
      default:
        break;
    }
  }

  if (abiTagAttr && canonical->abiTags().empty()) {
    auto tags = abiTagAttr->arguments;
    auto ns = symbol_cast<NamespaceSymbol>(symbol);
    auto inlineName =
        ns && ns->isInline() ? name_cast<Identifier>(ns->name()) : nullptr;
    if (tags.empty() && inlineName) tags.push_back(inlineName);
    symbol->setAbiTags(control()->getAbiTags(tags));
    canonical->setAbiTags(symbol->abiTagList());
  }

  symbol->setNodiscard(isNodiscard);
  canonical->setNodiscard(isNodiscard);

  if (isUsed) {
    symbol->setUsed(true);
    canonical->setUsed(true);
  }

  if (isExcluded) {
    symbol->setExcludedFromExplicitInstantiation(true);
    canonical->setExcludedFromExplicitInstantiation(true);
  }

  if (isTrivialAbi) {
    symbol->setTrivialAbi(true);
    canonical->setTrivialAbi(true);
  }

  auto function = symbol_cast<FunctionSymbol>(symbol);
  if (!function) return;

  if (isNoReturn) {
    function->setNoReturn(true);
    function->canonical()->setNoReturn(true);
  }

  if (isNoThrow) {
    function->setExceptionSpecifier(true);
    setFunctionNoexcept(control(), function, true);

    auto canonicalFunction = function->canonical();
    if (canonicalFunction != function) {
      canonicalFunction->setExceptionSpecifier(true);
      setFunctionNoexcept(control(), canonicalFunction, true);
    }
  }

  applyWasmFunctionAttributes(function, merged);
}

void Binder::applyWasmFunctionAttributes(FunctionSymbol* function,
                                         const AttributeMap* attributes) {
  if (!control()->memoryLayout()->isWebAssembly()) return;

  auto canonical = function->canonical();

  auto apply = [&](AttributeKind kind,
                   void (FunctionSymbol::*setter)(const Identifier*)) {
    auto argument = attributeArgument(attributes, kind);
    if (!argument) return;
    (function->*setter)(argument);
    (canonical->*setter)(argument);
  };

  apply(AttributeKind::kImportModule, &FunctionSymbol::setImportModule);
  apply(AttributeKind::kImportName, &FunctionSymbol::setImportName);
  apply(AttributeKind::kExportName, &FunctionSymbol::setExportName);

  if (!function->exportName()) return;

  function->setUsed(true);
  canonical->setUsed(true);
}

void Binder::applyDeclarationAttributes(
    SimpleDeclarationAST* ast, List<AttributeSpecifierAST*>* typeAttributes) {
  if (!ast) return;

  for (auto initDeclarator : ListView{ast->initDeclaratorList}) {
    applyDeclarationAttributes(initDeclarator->symbol, ast->attributeList,
                               initDeclarator->declarator, typeAttributes);
  }
}

auto Binder::usesImplicitThis(StatementAST* stmt) -> bool {
  if (!stmt) return false;
  ThisUseFinder finder;
  finder.accept(stmt);
  return finder.found;
}

void Binder::initializeCapturedField(FieldSymbol* field, ScopeSymbol* scope,
                                     ExpressionAST*& initializer,
                                     InitializationKind kind) {
  TypeChecker check{unit_};
  check.setScope(scope);
  check.setReportErrors(reportErrors());
  if (auto constructor = check.check_member_initialization(
          field, initializer, kind, ArrayCopyPolicy::kElementwiseCopyAllowed))
    field->setConstructor(constructor);
}

auto Binder::declareCaptureField(ClassSymbol* closure, const Identifier* name,
                                 const Type* type, SourceLocation loc)
    -> FieldSymbol* {
  auto field = control()->newFieldSymbol(closure, loc);
  field->setName(name);
  field->setType(type);
  if (auto alignment = control()->memoryLayout()->alignmentOf(type)) {
    field->setAlignment(alignment.value());
  }
  closure->addSymbol(field);
  return field;
}

auto Binder::lookupCapturedEntity(ScopeSymbol* scope,
                                  const Identifier* identifier,
                                  SourceLocation loc) -> Symbol* {
  auto entity = lookupCaptureName(scope, identifier);
  if (!entity) {
    error(loc,
          std::format("use of undeclared identifier '{}'", identifier->name()));
    return nullptr;
  }
  if (!checkCapturedEntity(entity, identifier, loc)) return nullptr;
  return entity;
}

auto Binder::captureEntity(ClassSymbol* closure, Symbol* entity,
                           const Identifier* name, bool byReference,
                           ScopeSymbol* scope, SourceLocation loc)
    -> EntityCapture {
  auto ar = unit_->arena();
  auto nameId = NameIdAST::create(ar, name);
  nameId->identifierLoc = loc;
  auto reference = IdExpressionAST::create(ar);
  reference->unqualifiedId = nameId;
  reference->symbol = entity;

  ExpressionAST* source = reference;
  TypeChecker check{unit_};
  check.setScope(scope);
  check.setReportErrors(reportErrors());
  check.check(&source);

  auto entityType = traits.remove_reference(entity->type());
  auto fieldType = byReference || traits.is_function(entityType)
                       ? control()->getLvalueReferenceType(source->type)
                       : entityType;

  EntityCapture capture{declareCaptureField(closure, name, fieldType, loc),
                        source};
  capture.field->setCapturedEntity(captured_entity(entity));
  initializeCapturedField(capture.field, scope, capture.initializer,
                          InitializationKind::kDirectInitialization);
  return capture;
}

auto Binder::captureThis(ClassSymbol* closure, const Type* thisType,
                         ScopeSymbol* scope, SourceLocation loc,
                         SourceLocation starLoc) -> EntityCapture {
  auto ar = unit_->arena();
  auto type = thisType;
  ExpressionAST* initializer =
      ThisExpressionAST::create(ar, loc, ValueCategory::kPrValue, thisType);
  if (starLoc) {
    type = traits.remove_pointer(thisType);
    initializer = UnaryExpressionAST::create(ar, starLoc, initializer,
                                             TokenKind::T_STAR, nullptr, false,
                                             ValueCategory::kLValue, type);
  }
  EntityCapture capture{
      declareCaptureField(closure, control()->getIdentifier("__this"), type,
                          loc),
      initializer};
  closure->setCapturedThisField(capture.field);
  initializeCapturedField(capture.field, scope, capture.initializer,
                          InitializationKind::kDirectInitialization);
  return capture;
}

auto Binder::addImplicitThisCapture(ClassSymbol* classSymbol,
                                    const Type* thisType, SourceLocation loc)
    -> ThisLambdaCaptureAST* {
  auto capture = captureThis(classSymbol, thisType, scope(), loc);
  return ThisLambdaCaptureAST::create(unit_->arena(), loc, capture.initializer,
                                      capture.field);
}

auto Binder::implicitCaptureIdentifier(
    IdExpressionAST* use, ClassSymbol* classSymbol, LambdaSymbol* lambda,
    const std::vector<const Identifier*>& explicitlyCaptured)
    -> const Identifier* {
  auto outerSymbol = use->symbol;
  if (!isCapturableLocalEntity(outerSymbol)) return nullptr;
  if (outerSymbol->hasEnclosingSymbol(classSymbol)) return nullptr;
  if (outerSymbol->hasEnclosingSymbol(lambda)) return nullptr;
  if (!outerSymbol->type()) return nullptr;

  auto identifier = name_cast<Identifier>(outerSymbol->name());
  if (!identifier) return nullptr;
  if (std::ranges::contains(explicitlyCaptured, identifier)) return nullptr;
  return identifier;
}

auto Binder::appendImplicitCapture(
    LambdaExpressionAST* ast, ClassSymbol* classSymbol, Symbol* outerSymbol,
    const Identifier* identifier,
    std::vector<std::pair<Symbol*, FieldSymbol*>>& captured) -> FieldSymbol* {
  auto loc = ast->lbracketLoc;
  const auto byReference = ast->captureDefault != TokenKind::T_EQUAL;

  auto capture = captureEntity(classSymbol, outerSymbol, identifier,
                               byReference, ast->symbol->parent(), loc);
  captured.emplace_back(outerSymbol, capture.field);

  auto tail = &ast->captureList;
  while (*tail) tail = &(*tail)->next;
  *tail = make_list_node(
      unit_->arena(),
      implicitEntityCapture(identifier, capture, byReference, loc));
  return capture.field;
}

void Binder::addImplicitCaptures(LambdaExpressionAST* ast,
                                 ClassSymbol* classSymbol) {
  auto loc = ast->lbracketLoc;
  const auto hasCaptureDefault = ast->captureDefault != TokenKind::T_EOF_SYMBOL;

  OdrUsedLocalFinder finder{
      unit_, classSymbol->functionCallOperator(),
      ast->symbol && (ast->symbol->isTemplate() || ast->symbol->isInTemplate()),
      true};
  finder.accept(ast->statement);

  std::vector<const Identifier*> explicitlyCaptured;
  for (auto captureNode : ListView{ast->captureList}) {
    if (auto identifier = capture_identifier(captureNode))
      explicitlyCaptured.push_back(identifier);
  }

  std::vector<std::pair<Symbol*, FieldSymbol*>> captured;
  std::vector<Symbol*> reportedUncapturable;

  for (auto use : finder.uses) {
    auto outerSymbol = use->symbol;

    if (auto name = name_cast<Identifier>(outerSymbol->name())) {
      if (auto field = capturedFieldNamed(classSymbol, name);
          field && field->capturedEntity() == outerSymbol) {
        use->symbol = field;
        continue;
      }
    }

    auto known = std::ranges::find(captured, outerSymbol,
                                   &std::pair<Symbol*, FieldSymbol*>::first);
    if (known != captured.end()) {
      use->symbol = known->second;
      continue;
    }

    auto identifier = implicitCaptureIdentifier(use, classSymbol, ast->symbol,
                                                explicitlyCaptured);
    if (!identifier) continue;

    if (!hasCaptureDefault) {
      if (std::ranges::contains(reportedUncapturable, outerSymbol)) continue;
      reportedUncapturable.push_back(outerSymbol);
      error(get_name_location(use),
            std::format("variable '{}' cannot be implicitly captured in a "
                        "lambda with no capture-default specified",
                        identifier->name()));
      continue;
    }

    use->symbol = appendImplicitCapture(ast, classSymbol, outerSymbol,
                                        identifier, captured);
  }

  if (hasCaptureDefault) {
    for (auto use : finder.deferredUses) {
      auto identifier = implicitCaptureIdentifier(use, classSymbol, ast->symbol,
                                                  explicitlyCaptured);
      if (!identifier) continue;

      auto known = std::ranges::find(captured, use->symbol,
                                     &std::pair<Symbol*, FieldSymbol*>::first);
      if (known == captured.end())
        (void)appendImplicitCapture(ast, classSymbol, use->symbol, identifier,
                                    captured);
    }
  }

  if (captured.empty()) return;

  auto status = buildRecordLayout(classSymbol);
  if (!status.has_value()) error(loc, status.error());
}

void Binder::resolveDeferredCaptures(FunctionSymbol* callOperator,
                                     CompoundStatementAST* body) {
  auto closure = symbol_cast<ClassSymbol>(callOperator->parent());
  if (!closure || !closure->isClosureType()) return;

  OdrUsedLocalFinder finder{unit_, callOperator, false, false};
  finder.accept(body);

  std::vector<Symbol*> reportedUncapturable;

  for (auto use : finder.uses) {
    auto outerSymbol = use->symbol;
    if (!isCapturableLocalEntity(outerSymbol)) continue;
    if (outerSymbol->hasEnclosingSymbol(closure)) continue;
    if (!outerSymbol->type()) continue;

    auto identifier = name_cast<Identifier>(outerSymbol->name());
    if (!identifier) continue;

    if (auto field = capturedFieldNamed(closure, identifier)) {
      use->symbol = field;
      continue;
    }

    if (std::ranges::contains(reportedUncapturable, outerSymbol)) continue;
    reportedUncapturable.push_back(outerSymbol);
    error(get_name_location(use),
          std::format("variable '{}' cannot be implicitly captured in a "
                      "lambda with no capture-default specified",
                      identifier->name()));
  }
}

auto Binder::capturedFieldNamed(ClassSymbol* closure, const Identifier* name)
    -> FieldSymbol* {
  for (auto candidate : closure->find(name)) {
    if (auto field = symbol_cast<FieldSymbol>(candidate)) return field;
  }
  return nullptr;
}

auto Binder::implicitEntityCapture(const Identifier* identifier,
                                   const EntityCapture& capture,
                                   bool byReference, SourceLocation loc)
    -> LambdaCaptureAST* {
  auto ar = unit_->arena();

  if (!byReference) {
    auto simple = SimpleLambdaCaptureAST::create(ar);
    simple->identifierLoc = loc;
    simple->identifier = identifier;
    simple->initializer = capture.initializer;
    simple->symbol = capture.field;
    return simple;
  }

  auto ref = RefLambdaCaptureAST::create(ar);
  ref->ampLoc = loc;
  ref->identifierLoc = loc;
  ref->identifier = identifier;
  ref->initializer = capture.initializer;
  ref->symbol = capture.field;
  return ref;
}

void Binder::bind(LambdaExpressionAST* ast) {
  auto parentScope = declaringScope();
  auto symbol = control()->newLambdaSymbol(parentScope, ast->lbracketLoc);
  ast->symbol = symbol;
  symbol->setDeclaration(ast);

  symbol->setInTemplate(inTemplate());
  recordLambdaContext(symbol);

  setScope(symbol);
}

void Binder::bind(BlockLiteralExpressionAST* ast) {
  auto symbol =
      control()->newBlockLiteralSymbol(declaringScope(), ast->caretLoc);
  ast->symbol = symbol;
  symbol->setDeclaration(ast);
  setScope(symbol);
}

void Binder::complete(BlockLiteralExpressionAST* ast, const DeclSpecs& specs) {
  auto symbol = ast->symbol;
  symbol->parent()->addSymbol(symbol);

  auto functionType = blockLiteralType(ast, specs);
  checkFunctionType(unit_, functionType, ast->caretLoc);
  symbol->setType(functionType);

  auto prototype = getFunctionPrototype(ast->declarator);
  if (!prototype || !prototype->parameterDeclarationClause) return;
  auto parameters =
      prototype->parameterDeclarationClause->functionParametersSymbol;
  symbol->addSymbol(parameters);
  setScope(parameters);
}

auto Binder::blockLiteralType(BlockLiteralExpressionAST* ast,
                              const DeclSpecs& specs) -> const FunctionType* {
  auto prototype = getFunctionPrototype(ast->declarator);

  if (!ast->typeSpecifierList) {
    if (prototype && prototype->trailingReturnType)
      error(prototype->trailingReturnType->firstSourceLocation(),
            "a block literal with a trailing return type shall have the "
            "type-specifier 'auto'");
    auto type =
        getDeclaratorType(unit_, ast->declarator, control()->getAutoType());
    if (auto functionType = type_cast<FunctionType>(type)) return functionType;
    return control()->getFunctionType(control()->getAutoType(), {});
  }

  auto type = getDeclaratorType(unit_, ast->declarator, specs.type());
  auto functionType = type_cast<FunctionType>(type);
  if (!functionType) functionType = control()->getFunctionType(type, {});

  if (containsPlaceholderType(functionType->returnType()))
    error(ast->typeSpecifierList->value->firstSourceLocation(),
          "a placeholder type is not allowed in the return type of a block "
          "literal");

  return functionType;
}

void Binder::completeBlockLiteralBody(BlockLiteralExpressionAST* ast) {
  auto symbol = ast->symbol;
  if (ast->statement) {
    TypeChecker check{unit_};
    check.setScope(symbol);
    check.setReportErrors(reportErrors_);
    check.check_closing_brace(symbol, ast->statement->rbraceLoc);
    captureBlockLiteralEntities(ast);
  }

  ast->valueCategory = ValueCategory::kPrValue;

  auto functionType = type_cast<FunctionType>(symbol->type());
  if (!functionType) return;

  if (containsPlaceholderType(functionType->returnType())) {
    if (inTemplate()) ast->type = control()->getDependentType();
    return;
  }

  ast->type = control()->getBlockPointerType(functionType);

  if (inTemplate() || !reportErrors_) return;
  ASTRewriter::requireCompleteDefinitionTypes(unit_, symbol);
  checkExpressionBody(unit_, ast);
}

void Binder::captureBlockLiteralEntities(BlockLiteralExpressionAST* ast) {
  auto symbol = ast->symbol;
  OdrUsedLocalFinder finder{unit_, symbol, false, true};
  finder.accept(ast->statement);
  std::vector<Symbol*> rejected;
  for (auto use : finder.uses) {
    auto entity = captured_entity(use->symbol);
    if (!isCapturableLocalEntity(entity)) continue;
    if (entity->hasEnclosingSymbol(symbol)) continue;
    if (std::ranges::contains(rejected, entity)) continue;
    if (!checkBlockCapture(symbol, entity, use->firstSourceLocation())) {
      rejected.push_back(entity);
      continue;
    }
    symbol->addCapturedEntity(entity);
  }
  if (enclosingThisType(symbol->parent()) && usesImplicitThis(ast->statement))
    symbol->setCapturesThis(true);
}

auto Binder::lambdaTemplateParameters(LambdaExpressionAST* ast)
    -> TemplateParametersSymbol* {
  for (auto parameter : ListView{ast->templateParameterList}) {
    if (!parameter->symbol) continue;
    return symbol_cast<TemplateParametersSymbol>(parameter->symbol->parent());
  }
  return nullptr;
}

auto Binder::deducedInitCaptureType(const InitCapture& capture) -> const Type* {
  if (!capture.initializer) return nullptr;
  TypeChecker check{unit_};
  check.setScope(scope_);
  check.setReportErrors(reportErrors_);
  auto replacement = check.deduceDeclaredPlaceholderReplacement(
      capture.declaredType, capture.initializer, capture.location);
  return unit_->typeTraits().replace_placeholder_types(capture.declaredType,
                                                       replacement);
}

auto Binder::initCapture(LambdaCaptureAST* captureNode)
    -> std::optional<InitCapture> {
  if (auto initCap = ast_cast<InitLambdaCaptureAST>(captureNode)) {
    return InitCapture{.name = initCap->identifier,
                       .declaredType = control()->getAutoType(),
                       .initializer = initCap->initializer,
                       .location = initCap->identifierLoc,
                       .isPack = static_cast<bool>(initCap->ellipsisLoc)};
  }

  if (auto refInitCap = ast_cast<RefInitLambdaCaptureAST>(captureNode)) {
    return InitCapture{.name = refInitCap->identifier,
                       .declaredType = control()->getLvalueReferenceType(
                           control()->getAutoType()),
                       .initializer = refInitCap->initializer,
                       .location = refInitCap->identifierLoc,
                       .isPack = static_cast<bool>(refInitCap->ellipsisLoc)};
  }

  return std::nullopt;
}

void Binder::bindLambdaIntroducer(LambdaExpressionAST* ast) {
  declareInitCapturesInLambdaScope(ast);
  bindSimpleCaptures(ast);
  checkCapturesOutsideBlockScope(ast);
}

auto Binder::localEntityName(Symbol* entity) -> std::string {
  if (auto field = symbol_cast<FieldSymbol>(entity)) {
    if (auto captured = field->capturedEntity()) entity = captured;
  }
  return to_string(entity->name());
}

void Binder::checkDefaultArgument(ParameterSymbol* parameter) {
  if (!parameter || !parameter->defaultArgument() || inTemplate()) return;
  auto parameterScope = parameter->parent();

  TypeChecker check{unit_};
  check.setScope(parameterScope);
  check.setReportErrors(reportErrors_);
  auto initializer = check.check_default_argument(parameter);

  OdrUsedLocalFinder finder{unit_, nullptr, false, false};
  finder.accept(initializer ? initializer : parameter->defaultArgument());

  for (auto use : finder.uses) {
    auto entity = use->symbol;
    if (!isCapturableLocalEntity(entity)) continue;
    if (entity->parent() != parameterScope &&
        entity->hasEnclosingSymbol(parameterScope))
      continue;

    auto name = localEntityName(entity);
    if (std::ranges::contains(finder.captureUses, use)) {
      error(get_name_location(use),
            std::format("a lambda-expression appearing in a default argument "
                        "cannot capture '{}'",
                        name));
    } else if (symbol_cast<ParameterSymbol>(entity) ||
               symbol_cast<ParameterPackSymbol>(entity)) {
      error(get_name_location(use),
            std::format("parameter '{}' appears as a potentially-evaluated "
                        "expression in a default argument",
                        name));
    } else if (initializer) {
      error(get_name_location(use),
            std::format("local entity '{}' is not odr-usable in a default "
                        "argument",
                        name));
    }
  }
}

void Binder::checkLocalClassMember(Symbol* member, AST* region) {
  if (!member || !region || inTemplate()) return;
  auto localClass = symbol_cast<ClassSymbol>(member->parent());
  if (!localClass || localClass->isClosureType()) return;
  if (!localClass->isLocalClass()) return;

  auto owner = symbol_cast<FieldSymbol>(member) ? localClass : member;
  OdrUsedLocalFinder finder{unit_, symbol_cast<FunctionSymbol>(member), false,
                            false};
  finder.accept(region);

  std::vector<Symbol*> reported;
  for (auto use : finder.uses) {
    auto entity = use->symbol;
    if (!isCapturableLocalEntity(entity)) continue;
    if (entity->hasEnclosingSymbol(owner)) continue;
    if (std::ranges::contains(reported, entity)) continue;
    reported.push_back(entity);
    error(get_name_location(use),
          std::format("local entity '{}' of an enclosing function is not "
                      "odr-usable in a local class",
                      localEntityName(entity)));
  }
}

auto Binder::isLookedThroughForCaptures(ScopeSymbol* scope) -> bool {
  if (symbol_cast<FunctionParametersSymbol>(scope)) return true;
  return symbol_cast<LambdaSymbol>(scope) != nullptr;
}

auto Binder::permitsCaptureDefault(LambdaSymbol* lambda) const -> bool {
  auto scope = lambda->parent();
  for (; scope; scope = scope->parent()) {
    if (scope == functionBodyScope_) return true;
    if (symbol_cast<BlockSymbol>(scope)) return true;
    if (!isLookedThroughForCaptures(scope)) break;
  }
  auto field = symbol_cast<FieldSymbol>(lambda->initializerOwner());
  if (!field || field->isStatic()) return false;
  return scope == field->parent();
}

void Binder::checkCapturesOutsideBlockScope(LambdaExpressionAST* ast) {
  if (unit_->isInstantiatingTemplate()) return;
  if (!ast->symbol || permitsCaptureDefault(ast->symbol)) return;

  if (ast->captureDefaultLoc) {
    error(ast->captureDefaultLoc,
          "a lambda-expression whose innermost enclosing scope is not a block "
          "scope cannot have a capture-default");
  }

  for (auto captureNode : ListView{ast->captureList}) {
    if (is_init_capture(captureNode)) continue;
    error(captureNode->firstSourceLocation(),
          "a lambda-expression whose innermost enclosing scope is not a block "
          "scope cannot have a simple-capture");
  }
}

void Binder::bindSimpleCaptures(LambdaExpressionAST* ast) {
  auto ar = unit_->arena();
  for (auto captureNode : ListView{ast->captureList}) {
    if (!ast_cast<SimpleLambdaCaptureAST>(captureNode) &&
        !ast_cast<RefLambdaCaptureAST>(captureNode))
      continue;
    if (explicitlyCapturedEntity(captureNode)) continue;
    auto identifier = capture_identifier(captureNode);
    auto entity = lookupCapturedEntity(ast->symbol->parent(), identifier,
                                       captureNode->firstSourceLocation());
    if (!entity) continue;
    auto reference = IdExpressionAST::create(ar);
    reference->unqualifiedId = NameIdAST::create(ar, identifier);
    reference->symbol = entity;
    reference->type = traits.remove_reference(entity->type());
    reference->valueCategory = ValueCategory::kLValue;
    *capture_initializer_slot(captureNode) = reference;
  }
}

auto Binder::explicitlyCapturedEntity(LambdaCaptureAST* captureNode)
    -> Symbol* {
  auto reference = ast_cast<IdExpressionAST>(capture_initializer(captureNode));
  return reference ? reference->symbol : nullptr;
}

void Binder::declareInitCapturesInLambdaScope(LambdaExpressionAST* ast) {
  for (auto captureNode : ListView{ast->captureList}) {
    auto capture = initCapture(captureNode);
    if (!capture || !capture->name) continue;

    auto variable = control()->newVariableSymbol(
        ast->symbol, captureNode->firstSourceLocation());
    variable->setName(capture->name);
    auto deduced = deducedInitCaptureType(*capture);
    variable->setType(deduced ? deduced : capture->declaredType);
    if (!deduced)
      variable->setPlaceholderDeduction(PlaceholderDeduction::kFailed);
    ast->symbol->addSymbol(variable);
    *init_capture_variable_slot(captureNode) = variable;
  }
}

namespace {

[[nodiscard]] auto callOperatorQualifiers(LambdaSymbol* lambda,
                                          bool hasExplicitObjectParameter)
    -> CvQualifiers {
  if (lambda->isMutable() || lambda->isStatic()) return CvQualifiers::kNone;
  if (hasExplicitObjectParameter) return CvQualifiers::kNone;
  return CvQualifiers::kConst;
}

}  // namespace

namespace {

enum class CaptureMode { kNone, kCopy, kReference };

[[nodiscard]] auto captureMode(LambdaExpressionAST* lambda, Symbol* entity)
    -> CaptureMode {
  for (auto capture : ListView{lambda->captureList}) {
    Symbol* captured = nullptr;
    if (auto field = capture_field(capture); field && field->capturedEntity())
      captured = field->capturedEntity();
    else if (is_init_capture(capture))
      captured = init_capture_variable(capture);
    else
      captured = captured_entity(Binder::explicitlyCapturedEntity(capture));
    if (captured != entity) continue;
    return is_reference_capture(capture) ? CaptureMode::kReference
                                         : CaptureMode::kCopy;
  }
  switch (lambda->captureDefault) {
    case TokenKind::T_EQUAL:
      return CaptureMode::kCopy;
    case TokenKind::T_AMP:
      return CaptureMode::kReference;
    default:
      return CaptureMode::kNone;
  }
}

[[nodiscard]] auto clauseParameters(LambdaExpressionAST* lambda)
    -> FunctionParametersSymbol* {
  auto clause = lambda->parameterDeclarationClause;
  return clause ? clause->functionParametersSymbol : nullptr;
}

}  // namespace

auto Binder::captureSegment(Symbol* entity, ScopeSymbol* scope)
    -> CaptureSegment {
  CaptureSegment segment;
  for (auto current = scope; current; current = current->parent()) {
    if (delimitsFunctionScope(current)) {
      segment.functionScope = current;
      return segment;
    }
    if (current == entity->parent()) {
      segment.introducesEntity = true;
      return segment;
    }
    if (auto block = symbol_cast<BlockLiteralSymbol>(current)) {
      if (!segment.blockLiteral) segment.blockLiteral = block;
    } else if (symbol_cast<TemplateParametersSymbol>(current)) {
      segment.passedTemplateParameters = true;
    } else if (auto parameters =
                   symbol_cast<FunctionParametersSymbol>(current)) {
      segment.parameters = parameters;
    }
  }
  return segment;
}

auto Binder::innermostCopyCapture(Symbol* entity, ScopeSymbol* scope)
    -> CopyCapture {
  CopyCapture innermost;
  auto noteBlockLiteral = [&](BlockLiteralSymbol* block) {
    if (!block || innermost.lambda || innermost.block) return;
    if (unit_->isPotentiallyEvaluated()) innermost.block = block;
  };

  auto segment = captureSegment(entity, scope);
  auto callOperator = symbol_cast<FunctionSymbol>(segment.functionScope);
  for (;;) {
    noteBlockLiteral(segment.blockLiteral);
    if (segment.introducesEntity) return innermost;
    if (!segment.functionScope) return {};
    auto lambda = visit(LambdaOfScope{}, segment.functionScope);
    if (!lambda) return {};
    auto expression = lambda->declaration();
    auto mode = captureMode(expression, entity);
    if (mode == CaptureMode::kNone) return {};
    if (mode == CaptureMode::kCopy && !innermost.lambda) {
      innermost.lambda = expression;
      innermost.callOperator = callOperator;
      innermost.inTemplateHead =
          segment.passedTemplateParameters &&
          (!segment.parameters ||
           segment.parameters != clauseParameters(expression));
    }
    if (entity->parent() == lambda) return innermost;
    callOperator = lambda->containingFunction();
    segment = captureSegment(entity, lambda->parent());
  }
}

auto Binder::blockCapturesByReference(BlockLiteralSymbol* block, Symbol* entity)
    -> bool {
  if (traits.is_reference(entity->type())) return true;
  auto segment = captureSegment(entity, block->parent());
  if (segment.introducesEntity || segment.blockLiteral) return false;
  if (!segment.functionScope) return false;
  auto lambda = visit(LambdaOfScope{}, segment.functionScope);
  if (!lambda) return false;
  return captureMode(lambda->declaration(), entity) == CaptureMode::kReference;
}

auto Binder::checkBlockCapture(BlockLiteralSymbol* block, Symbol* entity,
                               SourceLocation location) -> bool {
  if (traits.is_structured_binding(entity)) {
    error(location,
          std::format("structured binding '{}' cannot be captured by a block "
                      "literal",
                      to_diag_string(entity->name())));
    return false;
  }
  if (!entity->type() || isDependent(unit_, entity->type())) return true;
  if (!traits.is_array(entity->type())) return true;
  if (blockCapturesByReference(block, entity)) return true;
  error(location,
        std::format("'{}' of array type '{}' cannot be captured by copy in a "
                    "block literal",
                    to_diag_string(entity->name()),
                    to_diag_string(entity->type())));
  return false;
}

auto Binder::copyCaptureAccessType(Symbol* symbol, ScopeSymbol* scope,
                                   SourceLocation point) -> const Type* {
  auto entity = captured_entity(symbol);
  if (symbol_cast<FieldSymbol>(entity) || !isCapturableLocalEntity(entity))
    return nullptr;
  if (!entity->type()) return nullptr;

  auto capture = innermostCopyCapture(entity, scope);
  if (capture.block) {
    if (traits.is_reference(entity->type())) return nullptr;
    return traits.add_const(entity->type());
  }
  if (!capture.lambda || !capture.followsParameterDeclarationClause(point))
    return nullptr;

  auto memberType = traits.remove_reference(entity->type());
  if (traits.is_function(memberType)) return memberType;

  auto objectParameter = capture.objectParameter();
  if (!objectParameter)
    return traits.add_cv(memberType,
                         callOperatorQualifiers(capture.lambda->symbol, false));

  auto objectType = traits.remove_reference(objectParameter->type());
  if (isDependent(unit_, objectType)) return control()->getDependentType();
  return traits.add_cv(memberType, cv_qualifiers(objectType));
}

auto Binder::constantCaptureSource(FieldSymbol* field) const -> Symbol* {
  auto entity = field->capturedEntity();
  if (!entity) return nullptr;
  auto closure = symbol_cast<ClassSymbol>(field->parent());
  auto callOperator = closure ? closure->functionCallOperator() : nullptr;
  if (!callOperator) return nullptr;

  if (traits.is_usable_in_constant_expressions(entity, callOperator))
    return entity;
  return nullptr;
}

auto Binder::CopyCapture::followsParameterDeclarationClause(
    SourceLocation point) const -> bool {
  if (inTemplateHead) return false;
  if (!lambda->lparenLoc) return true;
  return lambda->rparenLoc && point > lambda->rparenLoc;
}

auto Binder::CopyCapture::objectParameter() const -> ParameterSymbol* {
  if (callOperator) return callOperator->explicitObjectParameter();
  auto parameters = clauseParameters(lambda);
  if (!parameters) return nullptr;
  for (auto parameter : views::members(parameters) | views::parameters) {
    if (parameter->isExplicitObject()) return parameter;
  }
  return nullptr;
}

void Binder::checkLambdaSpecifiers(LambdaExpressionAST* ast) {
  if (unit_->isInstantiatingTemplate()) return;

  auto parameters = clauseParameters(ast);
  const auto hasExplicitObject =
      parameters && std::ranges::any_of(
                        views::members(parameters) | views::parameters,
                        &ParameterSymbol::isExplicitObject);
  const auto hasCapture =
      ast->captureList || ast->captureDefault != TokenKind::T_EOF_SYMBOL;

  std::vector<TokenKind> preceding;
  for (auto node : ListView{ast->lambdaSpecifierList}) {
    const auto specifier = node->specifier;
    const auto isStatic = specifier == TokenKind::T_STATIC;

    auto follows = [&](TokenKind other) {
      return std::ranges::contains(preceding, other);
    };
    auto combines = [&](TokenKind first, TokenKind second) {
      return (specifier == first && follows(second)) ||
             (specifier == second && follows(first));
    };

    if (follows(specifier)) {
      error(node->specifierLoc,
            std::format("duplicate '{}' in a lambda-declarator",
                        Token::spell(specifier)));
    } else if (combines(TokenKind::T_CONSTEXPR, TokenKind::T_CONSTEVAL)) {
      error(node->specifierLoc,
            "a lambda cannot be both 'constexpr' and 'consteval'");
    } else if (combines(TokenKind::T_MUTABLE, TokenKind::T_STATIC)) {
      error(node->specifierLoc,
            "a lambda cannot be both 'mutable' and 'static'");
    } else if (hasExplicitObject &&
               (isStatic || specifier == TokenKind::T_MUTABLE)) {
      error(node->specifierLoc,
            std::format("a lambda with an explicit object parameter cannot be "
                        "'{}'",
                        Token::spell(specifier)));
    } else if (isStatic && hasCapture) {
      error(node->specifierLoc, "a 'static' lambda cannot have captures");
    }

    preceding.push_back(specifier);
  }
}

void Binder::bindLambdaSpecifiers(LambdaExpressionAST* ast) {
  checkLambdaSpecifiers(ast);

  auto lambda = ast->symbol;
  for (auto specifier : ListView{ast->lambdaSpecifierList}) {
    switch (specifier->specifier) {
      case TokenKind::T_CONSTEVAL:
        lambda->setConsteval(true);
        break;
      case TokenKind::T_CONSTEXPR:
        lambda->setConstexpr(true);
        break;
      case TokenKind::T_MUTABLE:
        lambda->setMutable(true);
        break;
      case TokenKind::T_STATIC:
        lambda->setStatic(true);
        break;
      default:
        break;
    }
  }
}

void Binder::complete(LambdaExpressionAST* ast) {
  if (auto params = ast->parameterDeclarationClause) {
    setScope(params->functionParametersSymbol);
  } else {
    setScope(ast->symbol);
  }

  auto parentScope = ast->symbol->parent();
  parentScope->addSymbol(ast->symbol);

  const Type* returnType = control()->getAutoType();
  auto parameterTypes =
      getParameterTypes(unit_, ast->parameterDeclarationClause);
  bool isVariadic = false;

  if (auto params = ast->parameterDeclarationClause) {
    isVariadic = params->isVariadic;
  }

  const bool isNoexcept =
      exceptionSpecifierIsNoexcept(unit_, ast->exceptionSpecifier);

  if (ast->trailingReturnType && ast->trailingReturnType->typeId) {
    returnType = ast->trailingReturnType->typeId->type;
  }

  const auto hasExplicitObjectParameter =
      declaresExplicitObjectParameter(ast->parameterDeclarationClause);

  auto funcType = control()->getFunctionType(
      returnType, std::move(parameterTypes), isVariadic,
      callOperatorQualifiers(ast->symbol, hasExplicitObjectParameter), {},
      isNoexcept);
  checkFunctionType(unit_, funcType, ast->firstSourceLocation());
  ast->symbol->setType(funcType);

  const bool inDependentContext =
      isEnclosedInDependentTemplate(unit_, ast->symbol->parent(),
                                    /*stopAtConcreteSpecialization=*/true) ||
      ast->symbol->isInTemplate();

  if (inDependentContext && ast->parameterDeclarationClause)
    ast->symbol->addSymbol(
        ast->parameterDeclarationClause->functionParametersSymbol);

  if (isCxx() && inDependentContext) assignDiscriminator(ast->symbol);

  if (isCxx() && !inDependentContext) {
    auto closureScope = closure_declaring_scope(parentScope);
    auto classSymbol =
        control()->newClassSymbol(closureScope, ast->lbracketLoc);

    auto operatorCallName = control()->getOperatorId(TokenKind::T_LPAREN);
    auto operatorFunc = declareClosureMemberFunction(
        classSymbol, operatorCallName, funcType, ast->lbracketLoc);
    operatorFunc->setTrailingRequiresClause(ast->requiresClause);
    operatorFunc->setStatic(ast->symbol->isStatic());
    operatorFunc->setConsteval(ast->symbol->isConsteval());
    operatorFunc->setExplicitObjectParameter(hasExplicitObjectParameter);

    if (auto lambdaParams = ast->parameterDeclarationClause) {
      if (lambdaParams->functionParametersSymbol) {
        operatorFunc->addSymbol(lambdaParams->functionParametersSymbol);
      }
    }

    if (auto templateParamsSymbol = lambdaTemplateParameters(ast)) {
      auto ar = unit_->arena();
      templateParamsSymbol->setParent(operatorFunc);
      auto templateDecl = TemplateDeclarationAST::create(
          ar, ast->templateParameterList, ast->templateRequiresClause,
          /*declaration=*/nullptr, templateParamsSymbol,
          ast->templateParameterList->value->depth);
      operatorFunc->setTemplateParameters(templateParamsSymbol);
      operatorFunc->setTemplateDeclaration(templateDecl);
    }

    classSymbol->setIsClosureType(true);
    classSymbol->setDeclaration(ast);
    ast->symbol->setClosureType(classSymbol);
    assignDiscriminator(classSymbol);
    checkTrailingRequiresClauseIsTemplated(operatorFunc, nullptr);
    classSymbol->setHasLambdaCapture(ast->captureDefault !=
                                         TokenKind::T_EOF_SYMBOL ||
                                     ast->captureList != nullptr);

    for (auto captureNode : ListView{ast->captureList}) {
      auto captureLoc = captureNode->firstSourceLocation();
      auto ar = unit_->arena();

      if (auto simple = ast_cast<SimpleLambdaCaptureAST>(captureNode)) {
        auto entity = explicitlyCapturedEntity(simple);
        if (!entity) continue;
        auto capture = captureEntity(classSymbol, entity, simple->identifier,
                                     false, parentScope, captureLoc);
        simple->initializer = capture.initializer;
        simple->symbol = capture.field;
      } else if (auto ref = ast_cast<RefLambdaCaptureAST>(captureNode)) {
        auto entity = explicitlyCapturedEntity(ref);
        if (!entity) continue;
        auto capture = captureEntity(classSymbol, entity, ref->identifier, true,
                                     parentScope, captureLoc);
        ref->initializer = capture.initializer;
        ref->symbol = capture.field;
      } else if (auto th = ast_cast<ThisLambdaCaptureAST>(captureNode)) {
        auto thisType = thisCaptureType(ast->symbol, captureLoc);
        if (!thisType) continue;

        auto capture =
            captureThis(classSymbol, thisType, parentScope, th->thisLoc);
        th->initializer = capture.initializer;
        th->symbol = capture.field;
      } else if (auto deref =
                     ast_cast<DerefThisLambdaCaptureAST>(captureNode)) {
        auto thisType = thisCaptureType(ast->symbol, captureLoc);
        if (!thisType) continue;
        auto capture = captureThis(classSymbol, thisType, parentScope,
                                   deref->thisLoc, deref->starLoc);
        deref->initializer = capture.initializer;
        deref->symbol = capture.field;
      } else if (auto capture = initCapture(captureNode)) {
        auto variable = init_capture_variable(captureNode);
        if (!variable || containsPlaceholderType(variable->type())) continue;
        auto field = declareCaptureField(classSymbol, capture->name,
                                         variable->type(), captureLoc);
        field->setCapturedEntity(variable);
        *capture_field_slot(captureNode) = field;
        if (auto initializer = capture_initializer_slot(captureNode)) {
          initializeCapturedField(
              field, parentScope, *initializer,
              Initializer{*initializer}.initializationKind());
        }
      }
    }

    classSymbol->setComplete(true);
    auto status = buildRecordLayout(classSymbol);
    if (!status.has_value()) {
      error(ast->lbracketLoc, status.error());
    }

    ast->type = classSymbol->type();
    ast->valueCategory = ValueCategory::kPrValue;
  }
}

auto Binder::declareClosureMemberFunction(ClassSymbol* classSymbol,
                                          const Name* name, const Type* type,
                                          SourceLocation loc)
    -> FunctionSymbol* {
  auto function = control()->newFunctionSymbol(classSymbol, loc);
  function->setName(name);
  function->setType(type);
  function->setDefined(true);
  function->setConstexpr(true);
  function->setInline(true);
  function->setLanguageLinkage(LanguageKind::kCXX);
  overloadSetFor(classSymbol, name, loc)->addFunction(function);
  return function;
}

void Binder::declareSynthesizedParameters(FunctionSymbol* function,
                                          const FunctionType* functionType,
                                          SourceLocation loc) {
  auto parameters = control()->newFunctionParametersSymbol(function, loc);
  function->addSymbol(parameters);
  if (!functionType) return;

  int index = 0;
  for (auto parameterType : functionType->parameterTypes()) {
    auto parameter = control()->newParameterSymbol(parameters, loc);
    parameter->setName(control()->getIdentifier(std::format("__p{}", index++)));
    parameter->setType(parameterType);
    parameters->addSymbol(parameter);
  }
}

auto Binder::declareClosureInvoker(ClassSymbol* classSymbol,
                                   FunctionSymbol* operatorFunc,
                                   const FunctionType* operatorType,
                                   SourceLocation loc) -> FunctionSymbol* {
  auto pool = unit_->arena();
  operatorType = traits.remove_function_qualifiers(operatorType);

  auto invoker = declareClosureMemberFunction(
      classSymbol, control()->getIdentifier("__invoke"), operatorType, loc);
  invoker->setStatic(true);
  invoker->setConsteval(operatorFunc->isConsteval());

  declareSynthesizedParameters(invoker, operatorType, loc);

  List<ExpressionAST*>* arguments = nullptr;
  auto argumentTail = &arguments;
  for (auto parameter :
       views::members(invoker->functionParameters()) | views::parameters) {
    auto reference = IdExpressionAST::create(pool);
    reference->unqualifiedId =
        NameIdAST::create(pool, name_cast<Identifier>(parameter->name()));
    reference->symbol = parameter;
    reference->type = parameter->type();
    reference->valueCategory = ValueCategory::kLValue;

    ExpressionAST* argument = reference;
    (void)TypeChecker{unit_}.implicit_conversion(argument, parameter->type());

    *argumentTail = make_list_node<ExpressionAST>(pool, argument);
    argumentTail = &(*argumentTail)->next;
  }

  auto closureObject = TypeConstructionAST::create(pool);
  closureObject->type = classSymbol->type();
  closureObject->valueCategory = ValueCategory::kPrValue;
  for (auto constructor : classSymbol->declaredConstructors()) {
    auto constructorType = type_cast<FunctionType>(constructor->type());
    if (constructorType && constructorType->parameterTypes().empty()) {
      closureObject->constructorSymbol = constructor;
      break;
    }
  }

  auto callee = MemberExpressionAST::create(pool);
  callee->baseExpression = closureObject;
  callee->accessOp = TokenKind::T_DOT;
  callee->unqualifiedId =
      OperatorFunctionIdAST::create(pool, TokenKind::T_LPAREN);
  callee->symbol = operatorFunc;
  callee->type = operatorType;
  callee->valueCategory = ValueCategory::kLValue;

  auto call = CallExpressionAST::create(pool);
  call->baseExpression = callee;
  call->expressionList = arguments;
  call->type = operatorType->returnType();
  call->valueCategory = ValueCategory::kPrValue;

  StatementAST* bodyStatement = nullptr;
  if (traits.is_void(operatorType->returnType())) {
    auto expressionStatement = ExpressionStatementAST::create(pool);
    expressionStatement->expression = call;
    bodyStatement = expressionStatement;
  } else {
    auto returnStatement = ReturnStatementAST::create(pool);
    returnStatement->expression = call;
    bodyStatement = returnStatement;
  }

  auto block = CompoundStatementAST::create(pool);
  block->statementList = make_list_node<StatementAST>(pool, bodyStatement);

  attachSynthesizedBody(
      invoker, NameIdAST::create(pool, control()->getIdentifier("__invoke")),
      CompoundStatementFunctionBodyAST::create(
          pool, /*memInitializerList=*/nullptr, block));

  return invoker;
}

auto Binder::materializeClosureFunctionPointerConversion(
    ClassSymbol* closureClass, const FunctionType* targetFunctionType)
    -> FunctionSymbol* {
  if (!closureClass || !targetFunctionType) return nullptr;

  closureClass = closureClass->resolvedDefinition();
  if (!closureClass->isClosureType()) return nullptr;
  if (closureClass->hasLambdaCapture()) return nullptr;

  auto pointerType = control()->getPointerType(targetFunctionType);
  auto conversionName = control()->getConversionFunctionId(pointerType);

  for (auto existing : closureClass->find(conversionName)) {
    if (auto function = symbol_cast<FunctionSymbol>(existing)) return function;
  }

  auto pattern = closureClass->functionCallOperator();
  if (!pattern || !pattern->templateDeclaration()) return nullptr;

  auto patternType = type_cast<FunctionType>(pattern->type());
  if (!patternType) return nullptr;

  auto callOperatorTarget = control()->getFunctionType(
      targetFunctionType->returnType(), targetFunctionType->parameterTypes(),
      targetFunctionType->isVariadic(), patternType->cvQualifiers(),
      patternType->refQualifier(),
      targetFunctionType->exceptionSpecification());

  TemplateArgumentDeduction deduction{unit_};
  auto deducedArguments = deduction.deduceFromTargetType(
      pattern, callOperatorTarget, /*explicitTemplateArgs=*/nullptr,
      /*matchReturnType=*/false);
  if (!deducedArguments.has_value()) return nullptr;

  auto instance = ASTRewriter::instantiateOverloadCandidate(
      unit_, *deducedArguments, pattern, closureClass->location(),
      /*argsComplete=*/true);
  if (!instance) return nullptr;

  ASTRewriter::completeDeducedReturnType(unit_, instance);
  ASTRewriter::requireFunctionDefinition(unit_, instance);

  auto instanceType = type_cast<FunctionType>(instance->type());
  if (!instanceType) return nullptr;

  auto invoker = declareClosureInvoker(closureClass, instance, instanceType,
                                       closureClass->location());

  declareClosureFunctionPointerConversion(closureClass, invoker, instanceType,
                                          closureClass->location());

  for (auto existing : closureClass->find(
           control()->getConversionFunctionId(control()->getPointerType(
               traits.remove_function_qualifiers(instanceType))))) {
    if (auto function = symbol_cast<FunctionSymbol>(existing)) return function;
  }

  return nullptr;
}

void Binder::declareClosureFunctionPointerConversion(
    ClassSymbol* classSymbol, FunctionSymbol* invoker,
    const FunctionType* operatorType, SourceLocation loc) {
  auto pool = unit_->arena();
  operatorType = traits.remove_function_qualifiers(operatorType);

  auto pointerType = control()->getPointerType(operatorType);

  auto convFunc = declareClosureMemberFunction(
      classSymbol, control()->getConversionFunctionId(pointerType),
      control()->getFunctionType(pointerType, {}, false, CvQualifiers::kConst),
      loc);

  convFunc->addSymbol(control()->newFunctionParametersSymbol(convFunc, loc));

  auto reference = IdExpressionAST::create(pool);
  reference->unqualifiedId =
      NameIdAST::create(pool, name_cast<Identifier>(invoker->name()));
  reference->symbol = invoker;
  reference->type = operatorType;
  reference->valueCategory = ValueCategory::kLValue;

  auto addressOf = UnaryExpressionAST::create(pool);
  addressOf->op = TokenKind::T_AMP;
  addressOf->expression = reference;
  addressOf->type = pointerType;
  addressOf->valueCategory = ValueCategory::kPrValue;

  auto returnStatement = ReturnStatementAST::create(pool);
  returnStatement->expression = addressOf;

  auto block = CompoundStatementAST::create(pool);
  block->statementList = make_list_node<StatementAST>(pool, returnStatement);

  auto conversionId = ConversionFunctionIdAST::create(pool);

  attachSynthesizedBody(convFunc, conversionId,
                        CompoundStatementFunctionBodyAST::create(
                            pool, /*memInitializerList=*/nullptr, block));
}

void Binder::attachSynthesizedBody(FunctionSymbol* function,
                                   UnqualifiedIdAST* id,
                                   FunctionBodyAST* body) {
  auto pool = unit_->arena();

  auto idDeclarator = IdDeclaratorAST::create(pool);
  idDeclarator->unqualifiedId = id;

  auto functionChunk = FunctionDeclaratorChunkAST::create(pool);

  auto declarator = DeclaratorAST::create(
      pool, /*ptrOpList=*/nullptr, idDeclarator,
      make_list_node<DeclaratorChunkAST>(pool, functionChunk));

  auto definition = FunctionDefinitionAST::create(pool);
  definition->declarator = declarator;
  definition->functionBody = body;
  definition->symbol = function;
  function->setDeclaration(definition);
}

auto Binder::closureCallOperatorDefinition(LambdaExpressionAST* ast,
                                           FunctionSymbol* operatorFunc,
                                           CompoundStatementAST* body)
    -> FunctionDefinitionAST* {
  auto ar = unit_->arena();

  auto idDecl = IdDeclaratorAST::create(ar);
  idDecl->unqualifiedId =
      OperatorFunctionIdAST::create(ar, TokenKind::T_LPAREN);

  auto funcChunk = FunctionDeclaratorChunkAST::create(ar);
  if (ast->parameterDeclarationClause) {
    funcChunk->parameterDeclarationClause =
        ast->parameterDeclarationClause->clone(ar);
  }
  if (ast->trailingReturnType) {
    funcChunk->trailingReturnType = ast->trailingReturnType->clone(ar);
  }
  if (ast->exceptionSpecifier) {
    funcChunk->exceptionSpecifier = ast->exceptionSpecifier->clone(ar);
  }
  if (auto opFuncType = type_cast<FunctionType>(operatorFunc->type());
      opFuncType && has_const(opFuncType->cvQualifiers())) {
    funcChunk->cvQualifierList =
        make_list_node<SpecifierAST>(ar, ConstQualifierAST::create(ar));
  }

  auto funcDef = FunctionDefinitionAST::create(ar);
  funcDef->declarator = DeclaratorAST::create(
      ar, /*ptrOpList=*/nullptr, /*coreDeclarator=*/idDecl,
      /*declaratorChunkList=*/
      make_list_node<DeclaratorChunkAST>(ar, funcChunk));
  funcDef->functionBody = CompoundStatementFunctionBodyAST::create(
      ar, /*memInitializerList=*/nullptr, body);
  funcDef->symbol = operatorFunc;

  auto specifiers = &funcDef->declSpecifierList;
  if (operatorFunc->isStatic()) {
    *specifiers =
        make_list_node<SpecifierAST>(ar, StaticSpecifierAST::create(ar));
    specifiers = &(*specifiers)->next;
  }
  if (!ast->trailingReturnType) {
    *specifiers =
        make_list_node<SpecifierAST>(ar, AutoTypeSpecifierAST::create(ar));
  }

  return funcDef;
}

void Binder::completeLambdaBody(LambdaExpressionAST* ast) {
  auto classType = type_cast<ClassType>(ast->type);
  if (!classType) return;

  auto classSymbol = classType->symbol();
  auto ar = unit_->arena();

  if (!classSymbol->capturedThisField() &&
      (ast->captureDefault == TokenKind::T_AMP ||
       ast->captureDefault == TokenKind::T_EQUAL) &&
      usesImplicitThis(ast->statement)) {
    if (auto thisType = ast->symbol->thisType()) {
      auto capture =
          addImplicitThisCapture(classSymbol, thisType, ast->lbracketLoc);

      auto tail = &ast->captureList;
      while (*tail) tail = &(*tail)->next;
      *tail = make_list_node<LambdaCaptureAST>(ar, capture);

      auto status = buildRecordLayout(classSymbol);
      if (!status.has_value()) {
        error(ast->lbracketLoc, status.error());
      }
    }
  }

  addImplicitCaptures(ast, classSymbol);

  complete(classSymbol);

  auto operatorFunc = classSymbol->functionCallOperator();
  if (!operatorFunc) return;

  ScopeSymbol* bodyScope = operatorFunc;
  for (auto member : operatorFunc->members()) {
    if (auto params = symbol_cast<FunctionParametersSymbol>(member)) {
      bodyScope = params;
      break;
    }
  }

  BlockSymbol* previousBodyScope = nullptr;
  if (auto definition = operatorFunc->declaration()) {
    if (auto body = ast_cast<CompoundStatementFunctionBodyAST>(
            definition->functionBody)) {
      if (body->statement) previousBodyScope = body->statement->symbol;
    }
  }

  if (!previousBodyScope && ast->statement)
    previousBodyScope = ast->statement->symbol;

  TranslationUnit::ImmediateEscalationScope immediateEscalation{unit_};
  const auto memberCount = bodyScope->members().size();
  auto reboundBody = ast_cast<CompoundStatementAST>(
      ASTRewriter::paste(unit_, bodyScope, ast->statement));
  if (previousBodyScope && previousBodyScope->parent() == bodyScope &&
      reboundBody && reboundBody->symbol) {
    bodyScope->truncate(memberCount);
    reboundBody->symbol->setParent(bodyScope);
    bodyScope->replaceSymbol(previousBodyScope, reboundBody->symbol);
  }

  auto funcDef = closureCallOperatorDefinition(ast, operatorFunc, reboundBody);
  operatorFunc->setDeclaration(funcDef);

  if (auto templateDecl = operatorFunc->templateDeclaration())
    templateDecl->declaration = funcDef;

  if (!ast->trailingReturnType && !ast->symbol->isTemplate())
    finishAutoReturnType(operatorFunc, funcDef->functionBody);

  if (!inTemplate() && !ast->symbol->isTemplate()) {
    ASTRewriter::requireCompleteDefinitionTypes(unit_, operatorFunc);
    checkExpressionBody(unit_, ast);
  }

  if (auto opFuncType = type_cast<FunctionType>(operatorFunc->type());
      opFuncType && !ast->symbol->isTemplate() &&
      ast->captureDefault == TokenKind::T_EOF_SYMBOL && !ast->captureList) {
    auto invoker = declareClosureInvoker(classSymbol, operatorFunc, opFuncType,
                                         ast->lbracketLoc);
    declareClosureFunctionPointerConversion(classSymbol, invoker, opFuncType,
                                            ast->lbracketLoc);
  }

  auto closureName = name_cast<Identifier>(classSymbol->name());
  for (auto ctor : classSymbol->declaredConstructors()) {
    if (ctor->declaration()) continue;
    attachSynthesizedBody(ctor, NameIdAST::create(ar, closureName),
                          DefaultFunctionBodyAST::create(ar));
  }
}

auto Binder::bind(ConstevalBlockDeclarationAST* ast) -> LambdaExpressionAST* {
  auto ar = unit_->arena();

  auto expression = LambdaExpressionAST::create(ar);
  expression->lbracketLoc = ast->constevalLoc;

  auto specifiers = &expression->lambdaSpecifierList;
  for (auto kind : {TokenKind::T_STATIC, TokenKind::T_CONSTEVAL}) {
    auto specifier = LambdaSpecifierAST::create(ar);
    specifier->specifier = kind;
    *specifiers = make_list_node(ar, specifier);
    specifiers = &(*specifiers)->next;
  }

  auto returnType = TypeIdAST::create(ar);
  returnType->typeSpecifierList =
      make_list_node<SpecifierAST>(ar, VoidTypeSpecifierAST::create(ar));
  returnType->type = control()->getVoidType();
  expression->trailingReturnType = TrailingReturnTypeAST::create(ar);
  expression->trailingReturnType->typeId = returnType;

  bind(expression);
  bindLambdaSpecifiers(expression);
  complete(expression);

  ast->symbol = expression->symbol;
  if (auto closure = ast->symbol->closureType())
    closure->setConstevalBlockClosure(true);

  return expression;
}

void Binder::complete(ConstevalBlockDeclarationAST* ast,
                      LambdaExpressionAST* expression) {
  expression->statement = ast->statement;
  completeLambdaBody(expression);
}

void Binder::bind(ParameterDeclarationClauseAST* ast) {
  ast->functionParametersSymbol =
      control()->newFunctionParametersSymbol(scope(), {});
}

void Binder::bind(UsingDirectiveAST* ast, NamespaceSymbol* resolvedNamespace) {
  auto id = ast->unqualifiedId->identifier;

  NamespaceSymbol* namespaceSymbol = nullptr;
  if (ast->nestedNameSpecifier && ast->nestedNameSpecifier->symbol)
    namespaceSymbol =
        qualifiedLookupNamespace(ast->nestedNameSpecifier->symbol, id);
  else
    namespaceSymbol = resolvedNamespace;

  if (namespaceSymbol) {
    scope()->addUsingDirective(namespaceSymbol);
  } else {
    error(ast->unqualifiedId->firstSourceLocation(),
          std::format("'{}' is not a namespace name", id->name()));
  }
}

void Binder::bind(NamespaceAliasDefinitionAST* ast,
                  NamespaceSymbol* resolvedNamespace) {
  auto id = ast->unqualifiedId->identifier;

  NamespaceSymbol* namespaceSymbol = resolvedNamespace;
  if (ast->nestedNameSpecifier && ast->nestedNameSpecifier->symbol)
    namespaceSymbol =
        qualifiedLookupNamespace(ast->nestedNameSpecifier->symbol, id);

  if (!namespaceSymbol) {
    error(ast->unqualifiedId->firstSourceLocation(),
          std::format("'{}' is not a namespace name", id->name()));
    return;
  }

  auto scope = declaringScope();

  for (auto candidate : scope->find(ast->identifier)) {
    auto previous = symbol_cast<NamespaceAliasSymbol>(candidate);
    auto candidateNamespace = resolve_namespace_alias(candidate);
    if (candidateNamespace == namespaceSymbol) {
      if (previous) {
        ast->symbol = previous;
        return;
      }
      continue;
    }
    error(ast->identifierLoc,
          std::format("redefinition of namespace alias '{}'",
                      ast->identifier->name()));
    return;
  }

  auto symbol = control()->newNamespaceAliasSymbol(scope, ast->identifierLoc);
  symbol->setName(ast->identifier);
  symbol->setNamespaceSymbol(namespaceSymbol);
  ast->symbol = symbol;
  scope->addSymbol(symbol);
}

void Binder::bind(UsingEnumDeclarationAST* ast) {
  if (!ast || !ast->enumTypeSpecifier) return;

  auto spec = ast->enumTypeSpecifier;

  if (spec->nestedNameSpecifier && !spec->nestedNameSpecifier->symbol) {
    if (rejectsUnresolvedNestedNameSpecifier(spec->nestedNameSpecifier)) return;
  }

  const auto checkTemplates = unit_->config().checkTypes;
  auto symbol = resolve(spec->nestedNameSpecifier, spec->unqualifiedId,
                        checkTemplates, spec->symbol);

  symbol = resolve_using_declaration(symbol);

  ScopeSymbol* enumScope = nullptr;
  if (auto enumSymbol = symbol_cast<EnumSymbol>(symbol)) {
    enumScope = enumSymbol;
  } else if (auto scopedEnumSymbol = symbol_cast<ScopedEnumSymbol>(symbol)) {
    enumScope = scopedEnumSymbol;
  } else if (auto typeAlias = symbol_cast<TypeAliasSymbol>(symbol)) {
    auto unqualType = traits.remove_cv(typeAlias->type());
    if (auto enumType = type_cast<EnumType>(unqualType)) {
      enumScope = enumType->symbol();
    } else if (auto scopedEnumType = type_cast<ScopedEnumType>(unqualType)) {
      enumScope = scopedEnumType->symbol();
    }
  }

  if (!enumScope) {
    if (!inTemplate()) {
      auto missingName = get_name(control(), spec->unqualifiedId);
      error(spec->unqualifiedId->firstSourceLocation(),
            std::format("'{}' does not name an enumeration",
                        to_diag_string(missingName)));
    }
    return;
  }

  spec->symbol = enumScope;

  for (auto member : enumScope->members()) {
    if (auto enumerator = symbol_cast<EnumeratorSymbol>(member)) {
      injectUsing(scope(), enumerator->name(), enumerator, ast->usingLoc);
    }
  }
}

void Binder::bind(TypeIdAST* ast, const Decl& decl) {
  ast->type = getDeclaratorType(unit_, ast->declarator, decl.specs.type());
}

auto Binder::declareTypedef(DeclaratorAST* declarator, const Decl& decl)
    -> TypeAliasSymbol* {
  auto name = decl.getName();
  auto type = getDeclaratorType(unit_, declarator, decl.specs.type());
  auto targetScope = declaringScope();
  checkDeclarationSpecifiers(decl.specs, decl.location());
  auto symbol = control()->newTypeAliasSymbol(targetScope, decl.location());
  checkSpecifierPlacement(decl.specs, symbol, false, decl.location());
  applyAccessSpecifier(symbol);
  symbol->setName(name);
  symbol->setType(type);

  addTypeAliasToScope(symbol);

  giveTypedefNameForLinkage(symbol, decl.specs.typeSpecifier());

  return symbol;
}

namespace {

auto isEffectivelyUnboundedArray(TranslationUnit* unit, const Type* type)
    -> bool {
  if (!unit || !type) return false;
  if (unit->typeTraits().is_unbounded_array(type)) return true;

  return type_cast<UnresolvedBoundedArrayType>(type) != nullptr;
}

[[nodiscard]] auto indirectElementType(const Type* type) -> const Type* {
  if (auto pointer = type_cast<PointerType>(type))
    return pointer->elementType();
  if (auto reference = type_cast<LvalueReferenceType>(type))
    return reference->elementType();
  if (auto reference = type_cast<RvalueReferenceType>(type))
    return reference->elementType();
  return nullptr;
}

}  // namespace

namespace {

auto redeclarationTypesEquivalent(TranslationUnit* unit,
                                  const Type* existingType,
                                  const Type* incomingType,
                                  bool ignoresArrayBound) -> bool {
  if (!existingType || !incomingType) return false;

  if (unit->typeTraits().is_same(existingType, incomingType)) return true;

  auto existingQual = type_cast<QualType>(existingType);
  auto incomingQual = type_cast<QualType>(incomingType);
  if (existingQual || incomingQual) {
    if (!existingQual || !incomingQual) return false;
    if (existingQual->cvQualifiers() != incomingQual->cvQualifiers())
      return false;
    if (existingQual->addressSpace() != incomingQual->addressSpace())
      return false;
    return redeclarationTypesEquivalent(unit, existingQual->elementType(),
                                        incomingQual->elementType(),
                                        ignoresArrayBound);
  }

  auto existingReferencedType = indirectElementType(existingType);
  auto incomingReferencedType = indirectElementType(incomingType);
  if (existingReferencedType || incomingReferencedType) {
    if (!existingReferencedType || !incomingReferencedType) return false;
    if (existingType->kind() != incomingType->kind()) return false;
    return redeclarationTypesEquivalent(unit, existingReferencedType,
                                        incomingReferencedType,
                                        /*ignoresArrayBound=*/false);
  }

  auto existingExpansion = type_cast<PackExpansionType>(existingType);
  auto incomingExpansion = type_cast<PackExpansionType>(incomingType);
  if (existingExpansion || incomingExpansion) {
    if (!existingExpansion || !incomingExpansion) return false;
    return redeclarationTypesEquivalent(unit, existingExpansion->pattern(),
                                        incomingExpansion->pattern(),
                                        /*ignoresArrayBound=*/false);
  }

  auto existingUnresolved = type_cast<UnresolvedNameType>(existingType);
  auto incomingUnresolved = type_cast<UnresolvedNameType>(incomingType);
  if (existingUnresolved || incomingUnresolved) {
    if (!existingUnresolved || !incomingUnresolved) return false;
    return TemplateEquivalence{unit}.same(existingUnresolved,
                                          incomingUnresolved);
  }

  if (!unit->typeTraits().is_array(existingType)) return false;
  if (!unit->typeTraits().is_array(incomingType)) return false;

  auto existingElementType = unit->typeTraits().get_element_type(existingType);
  auto incomingElementType = unit->typeTraits().get_element_type(incomingType);
  if (!redeclarationTypesEquivalent(unit, existingElementType,
                                    incomingElementType, ignoresArrayBound)) {
    return false;
  }

  if (ignoresArrayBound) {
    if (isEffectivelyUnboundedArray(unit, existingType)) return true;
    if (isEffectivelyUnboundedArray(unit, incomingType)) return true;
  } else if (isEffectivelyUnboundedArray(unit, existingType) !=
             isEffectivelyUnboundedArray(unit, incomingType)) {
    return false;
  }

  auto existingBounded = type_cast<BoundedArrayType>(existingType);
  auto incomingBounded = type_cast<BoundedArrayType>(incomingType);
  if (!existingBounded || !incomingBounded) return true;
  return existingBounded->size() == incomingBounded->size();
}

}  // namespace

auto areRedeclarationTypesCompatible(TranslationUnit* unit,
                                     const Type* existingType,
                                     const Type* incomingType) -> bool {
  if (!unit || !existingType || !incomingType) return false;

  return redeclarationTypesEquivalent(unit, existingType, incomingType);
}

auto areFunctionSignaturesEquivalentForRedeclaration(
    TranslationUnit* unit, const Type* lhs, const Type* rhs,
    TemplateDeclarationAST* lhsHead, TemplateDeclarationAST* rhsHead) -> bool {
  if (!unit || !lhs || !rhs) return false;
  if (unit->typeTraits().is_same(lhs, rhs)) return true;

  auto lhsFn = type_cast<FunctionType>(lhs);
  auto rhsFn = type_cast<FunctionType>(rhs);
  if (!lhsFn || !rhsFn) return false;

  if (lhsHead && rhsHead && lhsHead->depth != rhsHead->depth) {
    int ownParameterCount = 0;
    for ([[maybe_unused]] auto parameter :
         ListView{rhsHead->templateParameterList})
      ++ownParameterCount;

    if (TemplateEquivalence{unit}.corresponds(
            lhs, rhs, {lhsHead->depth, rhsHead->depth, ownParameterCount}))
      return true;
  }

  const auto comparesReturnTypes = lhsHead || rhsHead;
  if (comparesReturnTypes &&
      !areRedeclarationTypesCompatible(unit, lhsFn->returnType(),
                                       rhsFn->returnType()) &&
      !TemplateEquivalence{unit}.corresponds(lhsFn->returnType(),
                                             rhsFn->returnType(), {}))
    return false;
  if (lhsFn->cvQualifiers() != rhsFn->cvQualifiers()) return false;
  if (lhsFn->refQualifier() != rhsFn->refQualifier()) return false;
  if (lhsFn->isVariadic() != rhsFn->isVariadic()) return false;

  const auto& lhsParams = lhsFn->parameterTypes();
  const auto& rhsParams = rhsFn->parameterTypes();
  if (lhsParams.size() != rhsParams.size()) return false;

  for (std::size_t i = 0; i < lhsParams.size(); ++i) {
    if (!areRedeclarationTypesCompatible(unit, unqualified_type(lhsParams[i]),
                                         unqualified_type(rhsParams[i]))) {
      return false;
    }
  }

  return true;
}

namespace {
auto preferredRedeclarationType(TranslationUnit* unit, const Type* existingType,
                                const Type* incomingType) -> const Type* {
  if (!unit || !existingType || !incomingType) return existingType;
  if (unit->typeTraits().is_same(existingType, incomingType))
    return existingType;

  if (isEffectivelyUnboundedArray(unit, existingType) &&
      unit->typeTraits().is_array(incomingType) &&
      !isEffectivelyUnboundedArray(unit, incomingType) &&
      areRedeclarationTypesCompatible(
          unit, unit->typeTraits().get_element_type(existingType),
          unit->typeTraits().get_element_type(incomingType))) {
    return incomingType;
  }

  return existingType;
}

}  // namespace

namespace {}  // namespace

void Binder::computeClassFlags(ClassSymbol* classSymbol) {
  bool polymorphic =
      views::any_function(classSymbol->members(),
                          [](FunctionSymbol* fn) { return fn->isVirtual(); });

  if (!polymorphic) {
    for (auto base : classSymbol->baseClasses()) {
      auto baseClass = symbol_cast<ClassSymbol>(base->symbol());
      if (baseClass && baseClass->isPolymorphic()) {
        polymorphic = true;
        break;
      }
    }
  }
  classSymbol->setPolymorphic(polymorphic);

  auto abstract = false;
  if (auto vtable = classSymbol->vtableLayout()) {
    for (const auto& table : vtable->main.tables) {
      abstract |=
          std::ranges::any_of(table.slots, [](const VTableLayout::Slot& slot) {
            return slot.function && slot.function->isPure();
          });
    }
  }
  classSymbol->setAbstract(abstract);

  auto dtor = classSymbol->destructor();
  classSymbol->setHasVirtualDestructor(dtor && dtor->isVirtual());
}

void Binder::checkRedeclaredAlignment(ClassSymbol* classSymbol, int requested,
                                      SourceLocation loc) {
  const auto declared = classSymbol->explicitAlignment();

  if (declared && declared != requested) {
    error(loc, std::format("redeclaration has a different alignment "
                           "requirement ({} vs {})",
                           requested, declared));
    return;
  }

  if (!declared && classSymbol->isComplete()) {
    error(loc,
          "'alignas' must be specified on the definition if it is specified "
          "on any declaration");
    return;
  }

  classSymbol->setExplicitAlignment(requested);
}

auto Binder::hasDependentAlignment(
    List<AttributeSpecifierAST*>* attributeList) const -> bool {
  for (auto specifier : ListView{attributeList}) {
    if (auto alignas_ = ast_cast<AlignasAttributeAST>(specifier)) {
      if (alignas_->isPack) return true;
      if (isDependent(unit_, alignas_->expression)) return true;
      continue;
    }

    if (auto alignas_ = ast_cast<AlignasTypeAttributeAST>(specifier)) {
      if (alignas_->isPack) return true;
      if (!alignas_->typeId) continue;
      if (isDependent(unit_, alignas_->typeId->type)) return true;
    }
  }

  return false;
}

auto Binder::validatedAlignment(std::optional<std::intmax_t> value,
                                SourceLocation loc) -> std::optional<int> {
  if (!value) {
    error(loc, "'aligned' attribute requires integer constant");
    return std::nullopt;
  }
  if (*value == 0) return std::nullopt;
  if (*value < 0 || (*value & (*value - 1)) != 0) {
    error(loc, "requested alignment is not a power of 2");
    return std::nullopt;
  }
  return static_cast<int>(*value);
}

auto Binder::alignedAttribute(std::span<const AttributeRef> attributes)
    -> std::optional<int> {
  auto found = std::ranges::find(attributes, AttributeKind::kAligned,
                                 &AttributeRef::kind);
  if (found == attributes.end()) return std::nullopt;
  const auto& attribute = *found;

  auto clause = attribute.argumentClause;
  if (!clause || !clause->expressionList)
    return static_cast<int>(
        control()->memoryLayout()->alignedAttributeAlignment());

  auto expression = clause->expressionList->value;
  if (isDependent(unit_, expression)) return std::nullopt;

  ASTInterpreter interp{unit_, scope()};
  auto value = interp.evaluate(expression);
  if (!value) return validatedAlignment(std::nullopt, attribute.location);
  return validatedAlignment(interp.toInt(*value), attribute.location);
}

void Binder::applyAlignedAttribute(Symbol* symbol,
                                   std::span<const AttributeRef> attributes) {
  auto requested = alignedAttribute(attributes);
  if (!requested) return;

  if (auto field = symbol_cast<FieldSymbol>(symbol)) {
    field->setExplicitAlignment(
        std::max(field->explicitAlignment(), *requested));
    return;
  }

  if (auto variable = symbol_cast<VariableSymbol>(symbol)) {
    variable->setExplicitAlignment(
        std::max(variable->explicitAlignment(), *requested));
  }
}

auto Binder::explicitAlignment(List<AttributeSpecifierAST*>* attributeList,
                               SourceLocation loc) -> std::optional<int> {
  std::optional<int> strictest;

  auto require = [&](std::optional<std::intmax_t> value, SourceLocation at) {
    auto alignment = validatedAlignment(value, at);
    if (!alignment) return;
    if (!strictest || *strictest < *alignment) strictest = *alignment;
  };

  for (auto specifier : ListView{attributeList}) {
    if (auto alignas_ = ast_cast<AlignasAttributeAST>(specifier)) {
      auto at = alignas_->alignasLoc ? alignas_->alignasLoc : loc;
      if (isDependent(unit_, alignas_->expression)) continue;
      ASTInterpreter interp{unit_, scope()};
      auto value = interp.evaluate(alignas_->expression);
      if (!value) {
        require(std::nullopt, at);
        continue;
      }
      require(interp.toInt(*value), at);
      continue;
    }

    if (auto alignas_ = ast_cast<AlignasTypeAttributeAST>(specifier)) {
      auto at = alignas_->alignasLoc ? alignas_->alignasLoc : loc;
      if (!alignas_->typeId) continue;
      auto type = alignas_->typeId->type;
      if (!type || isDependent(unit_, type)) continue;
      auto alignment = control()->memoryLayout()->alignmentOf(type);
      if (!alignment) {
        require(std::nullopt, at);
        continue;
      }
      require(static_cast<std::intmax_t>(*alignment), at);
    }
  }

  return strictest;
}

auto Binder::checkExplicitAlignment(int requested, const Type* type,
                                    SourceLocation loc) -> bool {
  auto natural = control()->memoryLayout()->alignmentOf(type);
  if (!natural) return true;
  if (static_cast<int>(*natural) <= requested) return true;

  error(loc, std::format("requested alignment is less than minimum alignment "
                         "of {} for type '{}'",
                         *natural, to_diag_string(type)));
  return false;
}

void Binder::applyExplicitAlignment(FieldSymbol* field, const Decl& decl) {
  auto requested = explicitAlignment(decl.specs.attributeList, decl.location());
  if (!requested) return;

  if (field->isBitField()) return;

  if (!checkExplicitAlignment(*requested, field->type(), decl.location()))
    return;

  field->setExplicitAlignment(*requested);
}

void Binder::applyExplicitAlignment(VariableSymbol* variable,
                                    const Decl& decl) {
  auto requested = explicitAlignment(decl.specs.attributeList, decl.location());
  if (!requested) return;

  if (!checkExplicitAlignment(*requested, variable->type(), decl.location()))
    return;

  variable->setExplicitAlignment(*requested);
}

auto Binder::declareField(DeclaratorAST* declarator, const Decl& decl)
    -> FieldSymbol* {
  auto name = decl.getName();
  auto type = declaredObjectType(
      getDeclaratorType(unit_, declarator, decl.specs.type()), decl.specs);

  if (name) {
    for (auto candidate : scope()->find(name)) {
      auto existingField = symbol_cast<FieldSymbol>(candidate);
      const bool collides = existingField ||
                            symbol_cast<FunctionSymbol>(candidate) ||
                            symbol_cast<OverloadSetSymbol>(candidate) ||
                            symbol_cast<EnumeratorSymbol>(candidate);
      if (!collides) continue;

      error(decl.location(),
            std::format("duplicate member '{}'", to_diag_string(name)));

      if (existingField) return existingField;
      break;
    }
  }

  auto fieldSymbol = control()->newFieldSymbol(scope(), decl.location());
  fieldSymbol->setTypeSpecifier(decl.specs.typeSpecifier());
  applySpecifiers(fieldSymbol, decl.specs);
  checkNonFunctionSpecifiers(decl.specs, decl.location());
  checkConstinitStorage(decl.specs, fieldSymbol, decl.location());
  fieldSymbol->setName(name);
  fieldSymbol->setType(type);
  fieldSymbol->setMutable(decl.specs.isMutable);
  checkSpecifierPlacement(decl.specs, fieldSymbol, false, decl.location());
  if (!fieldSymbol->isStatic() && !unit_->isInstantiatingTemplate())
    checkNonStaticDataMemberType(type, decl.location());
  if (declaresVariableLengthArray(declarator, type))
    error(decl.location(), isC() ? "member cannot have a variably modified type"
                                 : "array bound is not a constant expression");
  if (!decl.specs.isStatic && address_space(type))
    error(decl.location(),
          "non-static data member cannot have an address space qualifier");
  fieldSymbol->setNoUniqueAddress(decl.specs.isNoUniqueAddress);

  if (auto alignment = control()->memoryLayout()->alignmentOf(type)) {
    fieldSymbol->setAlignment(alignment.value());
  }

  if (decl.isBitField()) {
    fieldSymbol->setBitField(true);

    if (!traits.is_integral(type) && !traits.is_enum(type) && !inTemplate() &&
        !isDependent(unit_, type)) {
      error(decl.location(), "bit-field has non-integral type");
    }

    if (decl.bitfieldDeclarator && decl.bitfieldDeclarator->sizeExpression) {
      ASTInterpreter interp{unit_, scope()};
      auto value = interp.evaluate(decl.bitfieldDeclarator->sizeExpression);

      if (value) {
        fieldSymbol->setBitFieldWidth(*value);
        if (auto bitWidth = std::get_if<ConstInt>(&*value)) {
          const auto width = bitWidth->toIntMax();
          if (width < 0) {
            error(decl.location(), "bit-field width is negative");
          } else if (width == 0 && name) {
            error(decl.location(), "zero-width bit-field must be unnamed");
          } else if (isC()) {
            auto representation = traits.value_representation(type);
            if (representation && width > representation->bits) {
              error(decl.location(),
                    "width of bit-field exceeds width of its type");
            }
          }
        } else {
          error(decl.location(), "bit-field width is not an integer");
        }
      } else if (!inTemplate() &&
                 !isDependent(unit_, decl.bitfieldDeclarator->sizeExpression)) {
        error(decl.location(), "bit-field width is not a constant expression");
      }
    }
  }

  applyExplicitAlignment(fieldSymbol, decl);

  scope()->addSymbol(fieldSymbol);
  return fieldSymbol;
}

void Binder::declareAnonymousObject(ClassSpecifierAST* classSpecifier,
                                    const DeclSpecs& specs) {
  auto classSymbol = classSpecifier->symbol;
  if (!classSymbol) return;
  if (classSymbol->name()) return;

  if (!scope()->isClass()) {
    if (!classSymbol->isUnion()) return;
    auto variable =
        control()->newVariableSymbol(scope(), classSymbol->location());
    applySpecifiers(variable, specs);
    variable->setType(classSymbol->type());
    scope()->addSymbol(variable);
    TypeChecker checker{unit_};
    checker.setScope(scope());
    ExpressionAST* initializer = nullptr;
    checker.check_variable_initializer(variable, initializer,
                                       variable->location());
    variable->setInitializer(initializer);
    return;
  }

  auto fieldSymbol =
      control()->newFieldSymbol(scope(), classSymbol->location());
  fieldSymbol->setName(nullptr);
  fieldSymbol->setType(classSymbol->type());
  if (auto alignment =
          control()->memoryLayout()->alignmentOf(classSymbol->type())) {
    fieldSymbol->setAlignment(alignment.value());
  }
  scope()->addSymbol(fieldSymbol);
}

auto Binder::definedStaticDataMember(VariableSymbol* variable) -> FieldSymbol* {
  auto classSymbol = symbol_cast<ClassSymbol>(variable->parent());
  if (!classSymbol) return nullptr;
  for (auto field : classSymbol->find(variable->name()) | views::fields) {
    if (field->definition() == variable) return field;
  }
  return nullptr;
}

namespace {
[[nodiscard]] auto declaresStaticDataMemberInClass(VariableSymbol* variable)
    -> bool {
  if (variable->canonical() != variable) return false;
  if (!variable->parent() || !variable->parent()->isClass()) return false;
  return !static_data_member_of(symbol_cast<ClassSymbol>(variable->parent()),
                                variable->name());
}
}  // namespace

auto Binder::declaresVariableDefinition(VariableSymbol* variable) -> bool {
  if (variable->isExplicitSpecialization() && variable->parent()->isClass())
    return variable->initializer() != nullptr;
  if (auto canonical = variable->canonical();
      canonical != variable && canonical->isConstexpr() &&
      declaresStaticDataMemberInClass(canonical))
    return false;
  if (variable->definition() == variable) return true;
  if (declaresStaticDataMemberInClass(variable))
    return variable->isInline() || variable->isConstexpr();
  if (variable->isExtern()) return variable->initializer() != nullptr;
  return true;
}

auto Binder::isInitializedInClass(VariableSymbol* variable) -> bool {
  if (variable->initializer()) return true;
  auto field = static_data_member_of(
      symbol_cast<ClassSymbol>(variable->parent()), variable->name());
  return field && field->hasInitializer();
}

auto Binder::declaresVariableDefinition(FieldSymbol* field) -> bool {
  return field->isInline() || field->isConstexpr();
}

auto Binder::redefinesVariable(VariableSymbol* previous,
                               VariableSymbol* variable) const -> bool {
  if (isCxx()) return true;
  return previous->initializer() && variable->initializer();
}

void Binder::checkOutOfClassMemberRedeclaration(VariableSymbol* variable,
                                                const Decl& decl) {
  auto classSymbol = symbol_cast<ClassSymbol>(decl.getScope());
  if (!classSymbol || inExplicitInstantiation()) return;
  if (variable->isExplicitSpecialization()) return;
  if (!static_data_member_of(classSymbol, variable->name()) &&
      !variableMemberOf(classSymbol, variable->name()))
    return;
  if (declaresVariableDefinition(variable)) return;
  if (traits.is_redundant_static_data_member_redeclaration(variable)) return;
  reportOutOfClassMemberRedeclaration(decl.nameLocation(), variable->name());
}

void Binder::reportOutOfClassMemberRedeclaration(SourceLocation location,
                                                 const Name* name) {
  error(location, std::format("redeclaration of class member '{}' outside its "
                              "class definition is not a definition",
                              to_diag_string(name)));
}

void Binder::recordVariableDefinition(VariableSymbol* variable) {
  if (inExplicitInstantiation()) return;
  if (!declaresVariableDefinition(variable)) return;

  if (auto field = static_data_member_of(
          symbol_cast<ClassSymbol>(variable->parent()), variable->name()))
    recordStaticDataMemberDefinition(field, variable);

  auto canonical = variable->canonical();
  auto previous = canonical->definition();
  if (!previous && declaresVariableDefinition(canonical)) previous = canonical;

  if (previous && previous != variable &&
      redefinesVariable(previous, variable)) {
    error(variable->location(), std::format("redefinition of '{}'",
                                            to_diag_string(variable->name())));
    note(previous->location(), "previous definition is here");
    return;
  }

  if (previous) return;
  setDefinition(canonical, variable);
  if (canonical == variable) return;

  if (conflictsWithDeclaredType(canonical->type(), variable->type()))
    error(variable->location(), std::format("conflicting declaration of '{}'",
                                            to_diag_string(variable->name())));

  auto completedType =
      preferredRedeclarationType(unit_, canonical->type(), variable->type());
  setSpeculativeValue(
      canonical->type(), completedType,
      [canonical](const Type* value) { canonical->setType(value); });
}

void Binder::recordStaticDataMemberDefinition(FieldSymbol* field,
                                              VariableSymbol* definition) {
  Symbol* previous = field->definition();
  if (!previous && field->isInline() && !field->isConstexpr() &&
      !field->instantiationPattern())
    previous = field;

  if (previous && previous != definition) {
    error(definition->location(),
          std::format("redefinition of '{}'", to_diag_string(field->name())));
    note(previous->location(), "previous definition is here");
  }

  if (conflictsWithDeclaredType(field->type(), definition->type()))
    error(definition->location(), std::format("conflicting declaration of '{}'",
                                              to_diag_string(field->name())));

  setSpeculativeValue(
      field->definition(), definition,
      [field](VariableSymbol* value) { field->setDefinition(value); });
  inheritDeclarationAttributes(definition, field);
}

auto Binder::declaredObjectType(const Type* type, const DeclSpecs& specs) const
    -> const Type* {
  if (!specs.isConstexpr) return type;
  if (containsPlaceholderType(type)) return type;
  return traits.add_const(type);
}

auto Binder::conflictsWithDeclaredType(const Type* declaredType,
                                       const Type* redeclaredType) const
    -> bool {
  if (!declaredType || !redeclaredType) return false;
  if (containsPlaceholderType(declaredType)) return false;
  if (containsPlaceholderType(redeclaredType)) return false;
  if (isDependent(unit_, declaredType)) return false;
  if (isDependent(unit_, redeclaredType)) return false;
  return !areRedeclarationTypesCompatible(unit_, declaredType, redeclaredType);
}

auto Binder::conflictsWithDeclaredReturnType(
    FunctionSymbol* previous, FunctionSymbol* redeclaration) const -> bool {
  auto previousType = type_cast<FunctionType>(previous->type());
  auto redeclaredType = type_cast<FunctionType>(redeclaration->type());
  if (!previousType || !redeclaredType) return false;
  auto previousReturnType = previousType->returnType();
  auto redeclaredReturnType = redeclaredType->returnType();
  const auto previousIsUndeduced = containsPlaceholderType(previousReturnType);
  const auto previousUsesPlaceholder =
      previousIsUndeduced ||
      previous->placeholderDeduction() != PlaceholderDeduction::kNone;
  const auto redeclarationUsesPlaceholder =
      containsPlaceholderType(redeclaredReturnType);
  if (previousUsesPlaceholder != redeclarationUsesPlaceholder) return true;
  if (redeclarationUsesPlaceholder && !previousIsUndeduced) return false;
  if (areRedeclarationTypesCompatible(unit_, previousReturnType,
                                      redeclaredReturnType))
    return false;
  return !TemplateEquivalence{unit_}.corresponds(previousReturnType,
                                                 redeclaredReturnType, {});
}

void Binder::recordFunctionDefinition(FunctionSymbol* function) {
  auto canonical = function->canonical();

  FunctionSymbol* previous = canonical->definition();
  if (!previous && canonical->isDefined()) previous = canonical;
  const auto gnuInline =
      previous && previous->isInline() &&
      findAttribute(previous->attributes(), AttributeKind::kGnuInline);
  if (previous && previous != function && !gnuInline) {
    error(function->location(), std::format("redefinition of '{}'",
                                            to_diag_string(function->name())));
    note(previous->location(), "previous definition is here");
  }

  function->setDefined(true);
  if (canonical != function) setDefinition(canonical, function);
}

auto Binder::variableMemberOf(ClassSymbol* classSymbol, const Name* name)
    -> VariableSymbol* {
  if (!classSymbol) return nullptr;
  auto variables = classSymbol->find(name) | views::variables;
  if (variables.begin() == variables.end()) return nullptr;
  return *variables.begin();
}

void Binder::checkPlaceholderInitDeclaratorList(
    const DeclSpecs& specs, List<InitDeclaratorAST*>* initDeclaratorList) {
  if (!isCxx()) return;
  if (!initDeclaratorList || !initDeclaratorList->next) return;
  if (!containsPlaceholderType(specs.type())) return;

  for (auto initDeclarator : ListView{initDeclaratorList}) {
    auto symbol = initDeclarator->symbol;
    if (!symbol || symbol_cast<VariableSymbol>(symbol)) continue;
    error(initDeclarator->firstSourceLocation(),
          std::format("'{}' is not a variable, but an init-declarator-list "
                      "with a placeholder type shall declare only variables",
                      to_diag_string(symbol->name())));
  }
}

void Binder::checkLocalVariableDeclaration(const Decl& decl) {
  if (decl.specs.isExtern || decl.getScope()) return;

  auto block = symbol_cast<BlockSymbol>(declaringScope());
  if (!block) return;

  auto name = decl.getName();
  Symbol* previous = nullptr;
  if (block->isOutermostBlockScope() && block->parent()) {
    for (auto candidate : block->parent()->find(name)) {
      if (!symbol_cast<VariableSymbol>(candidate) &&
          !symbol_cast<ParameterSymbol>(candidate))
        continue;
      previous = candidate;
      break;
    }
  }

  if (!previous) {
    for (auto candidate : block->find(name)) {
      if (!symbol_cast<VariableSymbol>(candidate)) continue;
      previous = candidate;
      break;
    }
  }

  if (!previous) return;

  error(decl.location(),
        std::format("redefinition of '{}'", to_diag_string(name)));
  note(previous->location(), "previous definition is here");
}

auto Binder::declareVariable(DeclaratorAST* declarator, const Decl& decl,
                             bool addSymbolToParentScope,
                             const Type* declaratorType) -> VariableSymbol* {
  auto name = decl.getName();
  auto currentScope = declaringScope();
  auto qualifiedScope = decl.getScope();
  auto qualifiedClass = symbol_cast<ClassSymbol>(qualifiedScope);
  auto qualifiedNamespace = symbol_cast<NamespaceSymbol>(qualifiedScope);

  auto outOfClassMemberField = static_data_member_of(qualifiedClass, name);
  auto outOfClassMemberTemplate = variableMemberOf(qualifiedClass, name);

  const bool isOutOfClassStaticMemberDef = outOfClassMemberField != nullptr;
  const bool isOutOfClassMemberTemplateDef =
      outOfClassMemberTemplate != nullptr;
  const bool isOutOfNamespaceMemberDef = qualifiedNamespace != nullptr;

  auto targetScope =
      decl.specs.isExtern ? scopeForBlockDecl(currentScope) : currentScope;
  if (isOutOfNamespaceMemberDef) targetScope = qualifiedNamespace;
  if (qualifiedClass) targetScope = qualifiedClass;

  auto symbol = control()->newVariableSymbol(targetScope, decl.location());
  symbol->setTypeSpecifier(decl.specs.typeSpecifier());
  auto type = declaratorType;
  if (!type) type = getDeclaratorType(unit_, declarator, decl.specs.type());
  type = declaredObjectType(type, decl.specs);
  applySpecifiers(symbol, decl.specs);
  checkNonFunctionSpecifiers(decl.specs, decl.location());
  checkConstinitStorage(decl.specs, symbol, decl.location());
  checkSpecifierPlacement(decl.specs, symbol, false, decl.location());
  symbol->setName(name);
  symbol->setType(type);
  auto traits = unit_->typeTraits();
  const auto staticOrThreadStorage =
      traits.has_static_storage_duration(symbol) ||
      traits.has_thread_storage_duration(symbol);
  if (declaresVariableLengthArray(declarator, type) && staticOrThreadStorage)
    error(decl.location(), isC() ? "object with static or thread storage "
                                   "duration cannot have a variable length "
                                   "array type"
                                 : "array bound is not a constant expression");
  if (address_space(type) && !staticOrThreadStorage &&
      !is_threadgroup_variable(symbol))
    error(decl.location(),
          "automatic variable cannot have an address space qualifier");

  if (is_threadgroup_variable(symbol) &&
      !functionOfBody(currentScope->parent()))
    error(decl.location(),
          "threadgroup variable must be declared in the kernel's outermost "
          "block");

  if (control()->memoryLayout()->deviceProfile() ==
          DeviceProfile::kVulkan11F32 &&
      address_space(type) == kThreadgroupAddressSpace && staticOrThreadStorage)
    error(decl.location(),
          "threadgroup storage cannot have static or thread storage duration");

  if (qualifiedClass) symbol->setStatic(true);

  if (isOutOfClassStaticMemberDef) {
    inheritDeclarationAttributes(symbol, outOfClassMemberField);
    symbol->setInitializer(outOfClassMemberField->initializer());
  }

  if (isOutOfClassMemberTemplateDef &&
      !declaresVariableDefinition(outOfClassMemberTemplate->canonical()))
    symbol->setDefinition(symbol);

  if (auto classType = unqualified_cast<ClassType>(type)) {
    traits.require_complete_class(classType->symbol());
  }

  applyExplicitAlignment(symbol, decl);

  if (inExplicitInstantiation()) {
    instantiateVariableExplicitly(symbol, decl, outOfClassMemberField);
    return symbol;
  }

  if (!addSymbolToParentScope) return symbol;

  if (isOutOfClassStaticMemberDef) return symbol;

  if (isOutOfClassMemberTemplateDef) {
    addRedeclaration(outOfClassMemberTemplate->canonical(), symbol);
    return symbol;
  }

  if (qualifiedClass && !name_cast<TemplateId>(name)) {
    auto isNonstaticDataMember = [&traits](Symbol* candidate) {
      return traits.is_nonstatic_data_member(candidate);
    };
    if (std::ranges::any_of(qualifiedClass->find(name), isNonstaticDataMember))
      error(decl.nameLocation(),
            "a non-static data member cannot be redeclared "
            "outside its class definition");
    else
      reportNoCorrespondingDeclaration(decl.nameLocation(), name,
                                       qualifiedClass);
    return symbol;
  }

  if (qualifiedNamespace && !name_cast<TemplateId>(name)) {
    auto nominated = scopeDeclaringVariable(qualifiedNamespace, name);
    if (!nominated) {
      reportNoCorrespondingDeclaration(decl.nameLocation(), name,
                                       qualifiedNamespace);
      return symbol;
    }
    targetScope = nominated;
    symbol->setParent(nominated);
  }

  auto candidates = SymbolChainView{};
  if (!targetScope->isBlock() && !name_cast<TemplateId>(name))
    candidates = targetScope->find(name);
  auto redeclaresInTargetScope = false;
  for (auto candidate : candidates) {
    if (auto existing = symbol_cast<VariableSymbol>(candidate)) {
      if (!mergeVariableRedeclaration(existing, symbol)) continue;
      redeclaresInTargetScope = true;
      break;
    }
  }

  applyLanguageLinkage(symbol);
  if (symbol->canonical() == symbol) mergeWithLanguageLinkageEntity(symbol);
  recordCLanguageLinkageEntity(symbol->canonical());

  if (!redeclaresInTargetScope) {
    if (speculationDepth_) {
      auto count = targetScope->members().size();
      recordSpeculativeMutation(
          [targetScope, count] { targetScope->truncate(count); });
    }
    targetScope->addSymbol(symbol);
  }
  assignDiscriminator(symbol);

  auto canonical = symbol->canonical();
  if (targetScope != currentScope && !qualifiedScope) {
    if (canonical == symbol) symbol->setHidden(true);
    injectUsing(currentScope, name, canonical, decl.location());
    return symbol;
  }

  if (redeclaresInTargetScope && canonical->isHidden()) {
    setSpeculativeValue(canonical->isHidden(), false, [canonical](bool value) {
      canonical->setHidden(value);
    });
  }
  return symbol;
}

auto Binder::scopeDeclaringVariable(NamespaceSymbol* namespaceSymbol,
                                    const Name* name) -> ScopeSymbol* {
  for (auto scope : nominableScopes(namespaceSymbol)) {
    for (auto candidate : scope->find(name)) {
      if (symbol_cast<VariableSymbol>(candidate)) return scope;
    }
  }
  return nullptr;
}

auto Binder::mergeVariableRedeclaration(VariableSymbol* existing,
                                        VariableSymbol* symbol) -> bool {
  auto canon = existing->canonical();
  if (containsPlaceholderType(symbol->type())) {
    addRedeclaration(canon, symbol);
    return true;
  }

  if (!areRedeclarationTypesCompatible(unit_, existing->type(),
                                       symbol->type())) {
    error(symbol->location(), std::format("conflicting declaration of '{}'",
                                          to_diag_string(symbol->name())));
    return false;
  }

  auto mergedType =
      preferredRedeclarationType(unit_, canon->type(), symbol->type());
  setSpeculativeValue(canon->type(), mergedType,
                      [canon](const Type* value) { canon->setType(value); });
  symbol->setType(mergedType);
  addRedeclaration(canon, symbol);
  return true;
}

void Binder::applyLanguageLinkage(VariableSymbol* symbol) {
  auto declaredLinkage = declaredLanguageLinkage(symbol);
  auto canonical = symbol->canonical();
  if (canonical == symbol) {
    symbol->setLanguageLinkage(declaredLinkage.value_or(LanguageKind::kCXX));
    return;
  }

  checkLanguageLinkageRedeclaration(
      symbol, canonical, canonical->languageLinkage(), declaredLinkage);
  symbol->setLanguageLinkage(canonical->languageLinkage());
}

void Binder::mergeWithLanguageLinkageEntity(VariableSymbol* symbol) {
  auto existing =
      symbol_cast<VariableSymbol>(sameKindLanguageLinkageEntity(symbol));
  if (!existing) return;

  if (!mergeVariableRedeclaration(existing, symbol)) {
    note(existing->canonical()->location(), "previous declaration is here");
    return;
  }

  applyLanguageLinkage(symbol);
}

auto Binder::sameKindLanguageLinkageEntity(Symbol* declared) -> Symbol* {
  auto entity = languageLinkageEntityOf(declared);
  if (!entity || entity->kind() == declared->kind()) return entity;
  error(declared->location(),
        std::format("redefinition of '{}' as different kind of symbol",
                    to_diag_string(declared->name())));
  note(entity->location(), "previous definition is here");
  return nullptr;
}

auto Binder::languageLinkageEntityOf(Symbol* declared) -> Symbol* {
  if (isC() || !declared->name()) return nullptr;

  auto name = declared->name();
  auto globalScope = unit_->globalScope();
  auto entity = unit_->cLanguageLinkageEntity(name);
  if (entity == declared) entity = nullptr;

  if (unit_->typeTraits().has_c_language_linkage(declared)) {
    if (entity) return entity;
    if (declared->parent() == globalScope) return nullptr;
    for (auto variable : globalScope->find(name) | views::variables) {
      if (variable->canonical() == declared) continue;
      return variable->canonical();
    }
    return nullptr;
  }

  if (!symbol_cast<VariableSymbol>(declared)) return nullptr;
  if (declared->parent() != globalScope) return nullptr;
  return entity;
}

void Binder::recordCLanguageLinkageEntity(Symbol* entity) {
  if (isC() || !unit_->typeTraits().has_c_language_linkage(entity)) return;
  if (unit_->cLanguageLinkageEntity(entity->name())) return;
  unit_->addCLanguageLinkageEntity(entity);
  if (!speculationDepth_) return;
  recordSpeculativeMutation(
      [unit = unit_, entity] { unit->removeCLanguageLinkageEntity(entity); });
}

namespace {
[[nodiscard]] auto declared_template_id(IdDeclaratorAST* declaratorId)
    -> SimpleTemplateIdAST* {
  if (!declaratorId) return nullptr;
  return ast_cast<SimpleTemplateIdAST>(declaratorId->unqualifiedId);
}

[[nodiscard]] auto variable_template_named(ScopeSymbol* scope,
                                           SimpleTemplateIdAST* templateId,
                                           VariableSymbol* declared)
    -> VariableSymbol* {
  if (!scope || !templateId) return nullptr;
  for (auto candidate :
       scope->find(templateId->identifier) | views::variables) {
    if (candidate == declared) continue;
    if (!candidate->templateDeclaration()) continue;
    return candidate;
  }
  return nullptr;
}
}  // namespace

void Binder::declareVariableTemplate(VariableSymbol* symbol,
                                     IdDeclaratorAST* declaratorId,
                                     TemplateDeclarationAST* templateHead) {
  setTemplateHead(symbol, templateHead);
  if (!templateHead) return;

  checkTemplateParameterDefaultOrder(symbol->canonical()->templateParameters());

  auto templateId = declared_template_id(declaratorId);
  auto primary = variable_template_named(
      symbol_cast<ScopeSymbol>(symbol->parent()), templateId, symbol);
  if (!primary) return;

  auto templateArguments = Substitution(unit_, primary->templateDeclaration(),
                                        templateId->templateArgumentList)
                               .templateArguments();

  primary->addSpecialization(unit_, std::move(templateArguments), symbol);
}

void Binder::instantiateVariableExplicitly(VariableSymbol* declared,
                                           const Decl& decl,
                                           FieldSymbol* member) {
  if (member) {
    instantiateStaticDataMemberExplicitly(declared, member, decl.location());
    return;
  }

  auto templateId = declared_template_id(decl.declaratorId);
  ScopeSymbol* scope = decl.getScope();
  if (!scope) scope = symbol_cast<ScopeSymbol>(declared->parent());
  auto primary = variable_template_named(scope, templateId, declared);
  if (!primary) {
    error(decl.location(),
          std::format("explicit instantiation of '{}' does not name a "
                      "variable template specialization or a static data "
                      "member of a class template specialization",
                      to_diag_string(declared->name())));
    return;
  }

  const auto isDefinition = inExplicitInstantiationDefinition();
  if (!isDefinition) {
    auto existing = ASTRewriter::markExplicitInstantiationDeclared(
        unit_, templateId->templateArgumentList, primary);
    if (!checkExplicitInstantiationOrder(existing, isDefinition,
                                         decl.location()))
      return;
  }

  auto instance = symbol_cast<VariableSymbol>(ASTRewriter::instantiate(
      unit_, templateId->templateArgumentList, primary, decl.location()));
  if (!instance) return;
  if (!checkExplicitInstantiationType(declared, primary, instance->type(),
                                      decl.location()))
    return;
  if (!isDefinition) return;
  if (instance->isExplicitSpecialization()) return;
  if (!checkExplicitInstantiationOrder(instance, isDefinition, decl.location()))
    return;
  unit_->addExplicitInstantiationDefinition(instance);
  ASTRewriter::attachPatternDefinition(unit_, instance);
  ASTRewriter::requireVariableInitializer(unit_, instance);
}

void Binder::instantiateStaticDataMemberExplicitly(VariableSymbol* declared,
                                                   FieldSymbol* member,
                                                   SourceLocation location) {
  if (!member->instantiationPattern()) {
    error(location,
          std::format("explicit instantiation of '{}' does not name a member "
                      "of a class template specialization",
                      to_diag_string(member->name())));
    return;
  }

  if (!checkExplicitInstantiationType(declared, member, member->type(),
                                      location))
    return;

  if (!checkExplicitInstantiationOrder(
          member, inExplicitInstantiationDefinition(), location))
    return;

  if (!inExplicitInstantiationDefinition()) {
    unit_->addExplicitInstantiationDeclaration(member);
    return;
  }

  if (!ASTRewriter::hasInstantiableDefinition(member)) {
    error(location,
          std::format("explicit instantiation of undefined static data "
                      "member '{}'",
                      to_diag_string(member->name())));
    return;
  }

  ASTRewriter::requireExplicitInstantiationMember(unit_, member);
}

auto Binder::checkExplicitInstantiationType(VariableSymbol* declared,
                                            Symbol* entity,
                                            const Type* instantiatedType,
                                            SourceLocation location) -> bool {
  if (areRedeclarationTypesCompatible(unit_, instantiatedType,
                                      declared->type()))
    return true;
  error(location,
        std::format("type '{}' of explicit instantiation of '{}' does not "
                    "match the type '{}' of the instantiated variable",
                    to_diag_string(declared->type()),
                    to_diag_string(entity->name()),
                    to_diag_string(instantiatedType)));
  return false;
}

auto Binder::checkExplicitInstantiationOrder(Symbol* subject, bool isDefinition,
                                             SourceLocation location) -> bool {
  auto prior = prior_explicit_instantiation_definition(unit_, subject);
  if (!prior) return true;
  if (isDefinition) {
    error(location,
          std::format("duplicate explicit instantiation definition of '{}'",
                      to_diag_string(prior)));
    return false;
  }
  error(location,
        std::format("explicit instantiation declaration of '{}' follows its "
                    "explicit instantiation definition",
                    to_diag_string(prior)));
  return false;
}

void Binder::checkNonStaticDataMemberType(const Type* type,
                                          SourceLocation location) {
  if (!type || traits.is_reference(type) || isDependent(unit_, type)) return;

  auto element = traits.remove_cv(traits.remove_all_extents(type));

  if (auto classType = type_cast<ClassType>(element))
    traits.require_complete_class(classType->symbol());

  if (!traits.is_complete(element)) {
    unit_->error(location,
                 std::format("non-static data member has incomplete type '{}'",
                             to_diag_string(type)));
  } else if (traits.is_abstract(element)) {
    unit_->error(
        location,
        std::format("non-static data member has abstract class type '{}'",
                    to_diag_string(element)));
  }
}

auto Binder::declareMemberSymbol(DeclaratorAST* declarator, const Decl& decl,
                                 bool addSymbolToParentScope) -> Symbol* {
  if (decl.specs.isTypedef) return declareTypedef(declarator, decl);

  if (declaresFunction(declarator, decl.specs.type()))
    return declareFunction(declarator, decl, addSymbolToParentScope);

  return declareField(declarator, decl);
}

void Binder::checkNonFunctionSpecifiers(const DeclSpecs& specs,
                                        SourceLocation location) {
  if (unit_->isInstantiatingTemplate()) return;
  if (specs.isConsteval)
    error(location,
          "consteval can only be applied to a function or function template");
  if (specs.isVirtual)
    reportFunctionSpecifierOutsideFunctionDeclaration(location, "virtual");
  if (specs.explicitSpecifier)
    reportFunctionSpecifierOutsideFunctionDeclaration(location, "explicit");
  if (specs.isNoreturn)
    reportFunctionSpecifierOutsideFunctionDeclaration(location, "_Noreturn");
  if (specs.isInline && isC())
    reportFunctionSpecifierOutsideFunctionDeclaration(location, "inline");
}

void Binder::reportFunctionSpecifierOutsideFunctionDeclaration(
    SourceLocation location, std::string_view specifier) {
  error(location, std::format("'{}' can be used only in a function declaration",
                              specifier));
}

auto Binder::admitsDeclarationKeyword(ScopeSymbol* scope,
                                      bool parameterDeclaration,
                                      TokenKind keyword) const -> bool {
  if (!scope || isC()) return true;
  const auto parameter = parameterDeclaration || scope->isFunctionParameters();
  auto templateParameters = symbol_cast<TemplateParametersSymbol>(scope);
  const auto templated =
      !parameter && templateParameters &&
      !templateParameters->isExplicitTemplateSpecialization();
  auto declarationScope = scope;
  while (!parameter && declarationScope->isTemplateParameters())
    declarationScope = declarationScope->parent();
  switch (keyword) {
    case TokenKind::T_FRIEND:
    case TokenKind::T_MUTABLE:
    case TokenKind::T_VIRTUAL:
      return declarationScope->isClass();
    case TokenKind::T_EXPLICIT:
    case TokenKind::T_INLINE:
      return declarationScope->isClass() || declarationScope->isNamespace();
    case TokenKind::T_EXTERN:
      return declarationScope->isNamespace() || declarationScope->isBlock();
    case TokenKind::T_CONCEPT:
      return scope->isTemplateParameters() && declarationScope->isNamespace();
    case TokenKind::T_REQUIRES:
      return templated;
    case TokenKind::T_PRIVATE:
    case TokenKind::T_PROTECTED:
    case TokenKind::T_PUBLIC:
      return scope->isClass();
    case TokenKind::T_OPERATOR:
      return declarationScope->isClass();
    case TokenKind::T_STATIC_ASSERT:
      return scope->isNamespace() || scope->isClass() || scope->isBlock();
    case TokenKind::T_NAMESPACE:
    case TokenKind::T_ASM:
      return scope->isNamespace() || scope->isBlock();
    case TokenKind::T_TEMPLATE:
      return !parameter && !declarationScope->isBlock();
    case TokenKind::T_USING:
    case TokenKind::T_ALIGNAS:
      return !parameter;
    case TokenKind::T_TYPEDEF:
      return !parameter && !templated;
    case TokenKind::T_STATIC:
    case TokenKind::T_THREAD_LOCAL:
    case TokenKind::T_CONSTEXPR:
    case TokenKind::T_CONSTEVAL:
    case TokenKind::T_CONSTINIT:
      return !parameter;
    default:
      return true;
  }
}

auto Binder::admitsSpecifierOn(Symbol* declared, TokenKind keyword) const
    -> bool {
  if (!declared) return true;
  switch (keyword) {
    case TokenKind::T_THREAD_LOCAL:
      return traits.is_variable(declared);
    case TokenKind::T_STATIC:
      return !traits.is_function(declared) || !declaringScope()->isBlock();
    case TokenKind::T_EXTERN:
      return !is_class_member(declared);
    case TokenKind::T_MUTABLE: {
      if (!traits.is_nonstatic_data_member(declared)) return false;
      auto type = declared->type();
      return !traits.is_const(type) && !traits.is_reference(type);
    }
    default:
      return true;
  }
}

void Binder::checkSpecifierPlacement(const DeclSpecs& specs, Symbol* declared,
                                     bool parameterDeclaration,
                                     SourceLocation location) {
  if (unit_->isInstantiatingTemplate()) return;

  const std::array specifiers{
      std::pair{specs.isFriend, TokenKind::T_FRIEND},
      std::pair{specs.isInline, TokenKind::T_INLINE},
      std::pair{specs.isTypedef, TokenKind::T_TYPEDEF},
      std::pair{specs.isExtern, TokenKind::T_EXTERN},
      std::pair{specs.isStatic, TokenKind::T_STATIC},
      std::pair{specs.isMutable, TokenKind::T_MUTABLE},
      std::pair{specs.threadLocalKind != ThreadLocalKind::None,
                TokenKind::T_THREAD_LOCAL},
      std::pair{specs.isConstinit, TokenKind::T_CONSTINIT},
  };

  for (auto [specified, keyword] : specifiers) {
    if (!specified) continue;
    if (specs.isDirectlyInLinkageSpecification &&
        isStorageClassSpecifier(keyword)) {
      error(location, std::format("a declaration directly contained in a "
                                  "linkage-specification cannot have the "
                                  "storage-class-specifier '{}'",
                                  Token::spell(keyword)));
      continue;
    }
    if (admitsDeclarationKeyword(scope_, parameterDeclaration, keyword) &&
        admitsSpecifierOn(declared, keyword))
      continue;
    reportMisplacedSpecifier(location, keyword);
  }
}

auto Binder::isStorageClassSpecifier(TokenKind keyword) -> bool {
  switch (keyword) {
    case TokenKind::T_STATIC:
    case TokenKind::T_THREAD_LOCAL:
    case TokenKind::T_EXTERN:
    case TokenKind::T_MUTABLE:
      return true;
    default:
      return false;
  }
}

void Binder::reportMisplacedSpecifier(SourceLocation location,
                                      TokenKind keyword) {
  error(location, std::format("'{}' cannot appear in this declaration",
                              Token::spell(keyword)));
}

void Binder::checkConstinitStorage(const DeclSpecs& specs, Symbol* symbol,
                                   SourceLocation location) {
  if (!specs.isConstinit || unit_->isInstantiatingTemplate()) return;
  auto traits = unit_->typeTraits();
  if (traits.has_static_storage_duration(symbol)) return;
  if (traits.has_thread_storage_duration(symbol)) return;
  error(location,
        "constinit can only be applied to a variable with static or thread "
        "storage duration");
}

void Binder::checkDeclarationSpecifiers(const DeclSpecs& specs,
                                        SourceLocation location) {
  checkNonFunctionSpecifiers(specs, location);
  if (unit_->isInstantiatingTemplate()) return;
  if (specs.isConstexpr)
    error(location,
          "constexpr can only be applied to a variable, structured binding "
          "or function");
  if (specs.isConstinit)
    error(location,
          "constinit can only be applied to a variable with static or thread "
          "storage duration");
}

void Binder::applySpecifiers(FunctionSymbol* symbol, const DeclSpecs& specs) {
  applyAccessSpecifier(symbol);
  symbol->setStatic(specs.isStatic);
  symbol->setExtern(specs.isTreatedAsExtern());
  symbol->setFriend(specs.isFriend);
  symbol->setConstexpr(specs.isConstexpr);
  symbol->setConsteval(specs.isConsteval);
  symbol->setVirtual(specs.isVirtual);
  symbol->setExplicit(specs.isExplicit);
  if (specs.isNoreturn) symbol->setNoReturn(true);
}

void Binder::applySpecifiers(VariableSymbol* symbol, const DeclSpecs& specs) {
  applyAccessSpecifier(symbol);
  symbol->setStatic(specs.isStatic);
  symbol->setThreadLocalKind(specs.threadLocalKind);
  symbol->setExtern(specs.isTreatedAsExtern());
  symbol->setConstexpr(specs.isConstexpr);
  symbol->setConstinit(specs.isConstinit);
  symbol->setInline(specs.isInline);
}

void Binder::applySpecifiers(FieldSymbol* symbol, const DeclSpecs& specs) {
  applyAccessSpecifier(symbol);
  symbol->setStatic(specs.isStatic);
  symbol->setThreadLocalKind(specs.threadLocalKind);
  symbol->setConstexpr(specs.isConstexpr);
  symbol->setConstinit(specs.isConstinit);
  symbol->setInline(specs.isInline);
}

auto Binder::rejectsUnresolvedNestedNameSpecifier(NestedNameSpecifierAST* ast)
    -> bool {
  if (inTemplate() || isDependentTypeParameterSymbol(ast->symbol)) return false;

  if (ast->symbol) {
    error(ast->firstSourceLocation(),
          "nested name specifier must be a class or namespace");
  }

  return true;
}

struct Binder::NestedNameSpecifierEntity {
  Binder& binder;

  [[nodiscard]] auto operator()(ClassSymbol* symbol) const -> Symbol* {
    binder.traits.require_complete_class(symbol);
    return symbol;
  }

  [[nodiscard]] auto operator()(InjectedClassNameSymbol* symbol) const
      -> Symbol* {
    return (*this)(symbol->classSymbol());
  }

  [[nodiscard]] auto operator()(NamespaceSymbol* symbol) const -> Symbol* {
    return symbol;
  }

  [[nodiscard]] auto operator()(NamespaceAliasSymbol* symbol) const -> Symbol* {
    return resolve_namespace_alias(symbol);
  }

  [[nodiscard]] auto operator()(EnumSymbol* symbol) const -> Symbol* {
    return symbol;
  }

  [[nodiscard]] auto operator()(ScopedEnumSymbol* symbol) const -> Symbol* {
    return symbol;
  }

  [[nodiscard]] auto operator()(Symbol* symbol) const -> Symbol* {
    if (!is_type(symbol) || !symbol->type()) return nullptr;
    if (auto scope = binder.scopeOfType(symbol->type())) return scope;
    if (isDependent(binder.unit_, symbol->type())) return symbol;
    return nullptr;
  }
};

auto Binder::resolveNestedNameSpecifier(Symbol* symbol) -> Symbol* {
  if (!symbol) return nullptr;
  return visit(NestedNameSpecifierEntity{*this}, symbol);
}

auto Binder::enclosingNestedNameSpecifier(NestedNameSpecifierAST* ast)
    -> NestedNameSpecifierAST* {
  if (auto simple = ast_cast<SimpleNestedNameSpecifierAST>(ast))
    return simple->nestedNameSpecifier;
  if (auto templateId = ast_cast<TemplateNestedNameSpecifierAST>(ast))
    return templateId->nestedNameSpecifier;
  return nullptr;
}

auto Binder::nestedNameSpecifierComponentError(NestedNameSpecifierAST* prefix,
                                               Symbol* found,
                                               const Identifier* identifier,
                                               bool ambiguous) const
    -> std::optional<std::string> {
  if (ambiguous) {
    return std::format("reference to '{}' is ambiguous",
                       to_diag_string(identifier));
  }

  if (!found) {
    if (!prefix || !prefix->symbol || isDependent(unit_, prefix))
      return std::nullopt;
    return std::format("no member named '{}' in '{}'",
                       to_diag_string(identifier),
                       to_diag_string(prefix->symbol->type()));
  }

  if (!template_name_symbol(found)) return std::nullopt;

  return std::format(
      "template '{}' cannot be used prior to '::' without a template "
      "argument list",
      to_diag_string(identifier));
}

auto Binder::nonScopeQualifierMessage(const Type* type) -> std::string {
  return std::format(
      "type '{}' cannot be used prior to '::' because it has no members",
      to_diag_string(type));
}

auto Binder::findsNoDeclarationMessage(std::string_view name) -> std::string {
  return std::format("lookup for '{}' finds no declaration", name);
}

auto Binder::scopeOfType(const Type* type) -> ScopeSymbol* {
  auto scope = declaredScopeOfType(unqualified_type(type));
  if (auto classSymbol = symbol_cast<ClassSymbol>(scope))
    traits.require_complete_class(classSymbol);
  return scope;
}

auto Binder::overloadSetFor(ScopeSymbol* scope, const Name* name,
                            SourceLocation location) -> OverloadSetSymbol* {
  for (auto candidate : scope->find(name)) {
    if (auto overloadSet = symbol_cast<OverloadSetSymbol>(candidate))
      return overloadSet;

    if (!joinsFunctionOverloadSet(candidate)) continue;

    auto function = symbol_cast<FunctionSymbol>(candidate);
    auto usingDeclaration = symbol_cast<UsingDeclarationSymbol>(candidate);

    auto overloadSet = control()->newOverloadSetSymbol(scope, location);
    overloadSet->setName(name);
    if (function) overloadSet->addFunction(function);
    if (usingDeclaration) overloadSet->addUsingDeclaration(usingDeclaration);
    if (speculationDepth_) {
      recordSpeculativeMutation([scope, candidate, overloadSet] {
        scope->replaceSymbol(overloadSet, candidate);
      });
    }
    scope->replaceSymbol(candidate, overloadSet);
    return overloadSet;
  }

  auto overloadSet = control()->newOverloadSetSymbol(scope, location);
  overloadSet->setName(name);
  scope->addSymbol(overloadSet);
  return overloadSet;
}

void Binder::declareArgumentDependentCallee(IdExpressionAST* ast) {
  auto name = get_lookup_name(control(), ast->unqualifiedId);
  if (!name_cast<Identifier>(name) && !name_cast<OperatorId>(name)) return;

  auto callee = control()->newOverloadSetSymbol(declaringScope(),
                                                ast->firstSourceLocation());
  callee->setName(name);
  ast->symbol = callee;
}

void Binder::declareBuiltinFunctionCallee(IdExpressionAST* ast) {
  if (ast->nestedNameSpecifier &&
      ast->nestedNameSpecifier->symbol != unit_->globalScope())
    return;

  auto name = get_name(control(), ast->unqualifiedId);
  auto id = name_cast<Identifier>(name);
  if (!id) return;

  const auto kind = id->builtinFunction();
  if (kind == BuiltinFunctionKind::T_NONE) return;
  if (ast->symbol && !namesBuiltinFunction(ast->symbol, kind)) return;

  ast->symbol = resolveBuiltinFunctionSymbol(unit_, id, kind);
}

void Binder::bind(OperatorFunctionIdAST* ast) {
  declareImplicitAllocationFunctions(unit_, ast->op);
}

void Binder::bind(IdExpressionAST* ast, bool mayUseArgumentDependentLookup,
                  bool isCallee) {
  if (!ast->unqualifiedId) {
    error(ast->firstSourceLocation(),
          "expected an unqualified identifier in id expression");
    return;
  }

  if (ast->nestedNameSpecifier) {
    if (!ast->nestedNameSpecifier->symbol) {
      (void)rejectsUnresolvedNestedNameSpecifier(ast->nestedNameSpecifier);
      return;
    }

    if (!lookupQualifiedIdExpression(ast)) return;
  }

  if (mayUseArgumentDependentLookup) declareBuiltinFunctionCallee(ast);

  if (auto field = symbol_cast<FieldSymbol>(ast->symbol)) {
    if (auto entity = constantCaptureSource(field)) ast->symbol = entity;
  }

  if (!ast->symbol && !ast->nestedNameSpecifier &&
      mayUseArgumentDependentLookup) {
    declareArgumentDependentCallee(ast);
  }

  resolveIdExpression(ast, isCallee);
}

auto Binder::lookupQualifiedIdExpression(IdExpressionAST* ast) -> bool {
  auto qualifier = ast->nestedNameSpecifier->symbol;
  if (isDeferredDependentLookupContext(unit_, qualifier, scope())) return false;

  if (auto classSymbol = symbol_cast<ClassSymbol>(qualifier))
    traits.require_complete_class(classSymbol);

  auto componentName = get_lookup_name(control(), ast->unqualifiedId);

  bool ambiguous = false;
  ast->symbol = qualifiedLookupIncludingInlineNamespaces(
      control(), qualifier, componentName, &ambiguous);
  if (!ambiguous) return true;

  error(ast->unqualifiedId->firstSourceLocation(),
        std::format("reference to '{}' is ambiguous",
                    to_diag_string(componentName)));
  return false;
}

void Binder::qualifiedLookupIdExpression(IdExpressionAST* ast, bool isCallee) {
  if (!ast->unqualifiedId) return;
  if (!ast->nestedNameSpecifier || !ast->nestedNameSpecifier->symbol) return;
  if (!lookupQualifiedIdExpression(ast)) return;

  resolveIdExpression(ast, isCallee);

  if (auto function = designatedFunction(ast->symbol)) {
    ast->symbol = function;
    ast->type = function->type();
  }
}

void Binder::resolveIdExpression(IdExpressionAST* ast, bool isCallee) {
  if (isArgumentDependentCallee(ast->symbol)) return;

  if (unit_->config().checkTypes) {
    auto templateId = ast->unqualifiedId;
    if (auto templateIdName =
            name_cast<TemplateId>(get_name(control(), templateId))) {
      auto arguments = get_template_arguments(templateId);
      Symbol* templateSymbol = nullptr;
      bool instantiated = false;
      bool hasTemplateCandidate = false;
      bool hasDeferredFunctionTemplate = false;

      auto needsCallSiteDeduction =
          [&](TemplateDeclarationAST* templateDecl) -> bool {
        if (isCallee) return true;
        return !Substitution::make(unit_, templateDecl, arguments);
      };

      auto hasDependentArguments = [&]() -> bool {
        return hasDependentTemplateArguments(unit_, templateId);
      };

      if (symbol_cast<ConceptSymbol>(ast->symbol)) return;

      if (auto var = symbol_cast<VariableSymbol>(ast->symbol)) {
        if (var->isSpecialization()) return;
        if (var->templateDeclaration() &&
            (!inTemplate() || !hasDependentArguments())) {
          templateSymbol = var;
        }
      } else if (auto func = symbol_cast<FunctionSymbol>(ast->symbol)) {
        if (func->isSpecialization() && !func->templateDeclaration()) return;
        if (func->templateDeclaration()) {
          hasTemplateCandidate = true;
          if (!inTemplate() &&
              TemplateArity::matches(func->templateDeclaration(), arguments,
                                     /*isFunctionTemplate=*/true) &&
              isTemplateArgumentKindMatch(func->templateDeclaration(),
                                          arguments)) {
            if (needsCallSiteDeduction(func->templateDeclaration())) {
              hasDeferredFunctionTemplate = true;
            } else {
              templateSymbol = func;
            }
          }
        }
      } else if (auto ovl = symbol_cast<OverloadSetSymbol>(ast->symbol)) {
        const auto ovlFunctions = ovl->functions();

        int matchingTemplateCount = 0;
        for (auto func : ovlFunctions) {
          if (!func->templateDeclaration()) continue;
          if (TemplateArity::matches(func->templateDeclaration(), arguments,
                                     /*isFunctionTemplate=*/true) &&
              isTemplateArgumentKindMatch(func->templateDeclaration(),
                                          arguments)) {
            ++matchingTemplateCount;
          }
        }
        if (matchingTemplateCount > 1) return;

        for (auto func : ovlFunctions) {
          if (!func->templateDeclaration()) continue;
          hasTemplateCandidate = true;
          if (!TemplateArity::matches(func->templateDeclaration(), arguments,
                                      /*isFunctionTemplate=*/true) ||
              !isTemplateArgumentKindMatch(func->templateDeclaration(),
                                           arguments)) {
            continue;
          }
          if (needsCallSiteDeduction(func->templateDeclaration())) {
            hasDeferredFunctionTemplate = true;
            continue;
          }
          if (!templateSymbol) templateSymbol = func;
          if (inTemplate()) continue;
          auto instance = ASTRewriter::instantiate(unit_, arguments, func, {},
                                                   /*sfinaeContext=*/true,
                                                   /*argsComplete=*/false,
                                                   /*declarationOnly=*/true);
          if (instance) {
            ast->symbol = instance;
            templateSymbol = func;
            instantiated = true;
            break;
          }
        }
        if (instantiated) return;

        if (hasDeferredFunctionTemplate) return;

        if (templateSymbol && !inTemplate()) {
          if (isCallee) return;
          if (reportErrors_) {
            error(templateId->firstSourceLocation(),
                  std::format("invalid template-id '{}'",
                              to_diag_string(templateIdName)));
          }
          return;
        }
      }

      if (hasDeferredFunctionTemplate) return;

      if (!templateSymbol) {
        if (!inTemplate()) {
          if (hasTemplateCandidate) {
            if (isCallee) return;
            error(templateId->firstSourceLocation(),
                  std::format("invalid template-id '{}'",
                              to_diag_string(templateIdName)));
          } else {
            error(templateId->firstSourceLocation(),
                  std::format("not a template"));
          }
        }
      } else {
        if (inTemplate() && hasDependentArguments()) return;

        const bool isFuncTemplate =
            symbol_cast<FunctionSymbol>(templateSymbol) != nullptr;
        auto instance = ASTRewriter::instantiate(
            unit_, arguments, templateSymbol, templateId->firstSourceLocation(),
            /*sfinaeContext=*/isFuncTemplate, /*argsComplete=*/false,
            /*declarationOnly=*/isFuncTemplate);
        if (!instance) {
          if (!inTemplate()) {
            error(templateId->firstSourceLocation(),
                  std::format("invalid template-id '{}'",
                              to_diag_string(templateIdName)));
          }
          return;
        }

        ast->symbol = instance;
      }
    }
  }
}

auto Binder::resolveMemberTemplateId(MemberExpressionAST* ast) -> bool {
  if (!unit_->config().checkTypes) return false;
  if (!ast->symbol ||
      !name_cast<TemplateId>(get_name(control(), ast->unqualifiedId)))
    return false;
  if (!ast->baseExpression || isDependent(unit_, ast->baseExpression->type))
    return false;

  auto id = IdExpressionAST::create(unit_->arena());
  id->unqualifiedId = ast->unqualifiedId;
  id->symbol = ast->symbol;
  id->type = ast->type;

  resolveIdExpression(id, /*isCallee=*/false);

  if (id->symbol == ast->symbol) return false;
  if (!symbol_cast<FunctionSymbol>(id->symbol)) return false;

  ast->symbol = id->symbol;
  return true;
}

auto Binder::currentInstantiationOf(NestedNameSpecifierAST* nns,
                                    ClassSymbol* currentInstantiation)
    -> ClassSymbol* {
  if (!nns || !currentInstantiation) return nullptr;
  auto qualifier = symbol_cast<ClassSymbol>(nns->symbol);
  if (!qualifier) return nullptr;

  auto templateNns = ast_cast<TemplateNestedNameSpecifierAST>(nns);
  for (auto cls = currentInstantiation; cls; cls = cls->enclosingClass()) {
    if (!templateNns) {
      if (cls->canonical() == qualifier->canonical()) return cls;
      continue;
    }
    if (class_template_of(cls) != class_template_of(qualifier)) continue;
    if (names_current_instantiation(unit_, templateNns->templateId, cls))
      return cls;
  }
  return nullptr;
}

auto Binder::currentInstantiationOf(ScopeSymbol* scope) -> ClassSymbol* {
  if (auto classSymbol = symbol_cast<ClassSymbol>(scope)) return classSymbol;
  return scope->enclosingClass();
}

auto Binder::resolveMemberOfCurrentInstantiation(
    NestedNameSpecifierAST* nestedNameSpecifier,
    UnqualifiedIdAST* unqualifiedId, ClassSymbol* currentInstantiation)
    -> Symbol* {
  auto qualifier =
      currentInstantiationOf(nestedNameSpecifier, currentInstantiation);
  if (!qualifier) return nullptr;

  auto name = get_lookup_name(control(), unqualifiedId);
  auto member =
      qualifiedLookup(qualifier, name, [](Symbol* s) { return is_type(s); });
  if (!member) return nullptr;

  if (ast_cast<NameIdAST>(unqualifiedId)) return member;
  if (!ast_cast<SimpleTemplateIdAST>(unqualifiedId)) return nullptr;

  return resolve(nestedNameSpecifier, unqualifiedId, /*checkTemplates=*/true,
                 member);
}

void Binder::bind(TypenameSpecifierAST* ast) {
  auto nestedNameSpecifier = ast->nestedNameSpecifier;
  if (!nestedNameSpecifier || !nestedNameSpecifier->symbol) return;

  if (isDependent(unit_, nestedNameSpecifier)) {
    ast->symbol = resolveMemberOfCurrentInstantiation(
        nestedNameSpecifier, ast->unqualifiedId,
        currentInstantiationOf(scope()));
    return;
  }

  auto qualifier = nestedNameSpecifier->symbol->asScopeSymbol();
  if (!qualifier) return;

  if (auto classSymbol = symbol_cast<ClassSymbol>(qualifier)) {
    unit_->typeTraits().require_complete_class(classSymbol);
    if (auto definition = classSymbol->definition()) qualifier = definition;
  }

  Symbol* symbol = nullptr;
  const Identifier* identifier = nullptr;
  if (auto nameId = ast_cast<NameIdAST>(ast->unqualifiedId)) {
    identifier = nameId->identifier;
    symbol = qualifiedLookup(qualifier, identifier,
                             [](Symbol* s) { return is_type(s); });
  } else if (auto templateId =
                 ast_cast<SimpleTemplateIdAST>(ast->unqualifiedId)) {
    identifier = templateId->identifier;
    templateId->symbol = templated_symbol(qualifiedLookup(
        qualifier, identifier, [](Symbol* s) { return is_type(s); }));
    if (!templateId->symbol) {
      error(templateId->identifierLoc,
            std::format("'{}' does not name a type template",
                        to_diag_string(identifier)));
      return;
    }
    if (std::ranges::any_of(ListView{templateId->templateArgumentList},
                            TemplateArguments::isPackExpansion))
      return;
    symbol = resolve(nestedNameSpecifier, templateId, /*checkTemplates=*/true);
  }

  if (!symbol) {
    error(ast->unqualifiedId->firstSourceLocation(),
          std::format("no type named '{}' in '{}'", to_diag_string(identifier),
                      to_diag_string(qualifier->type())));
  }

  ast->symbol = symbol;
}

struct Binder::ResolveCurrentInstantiationMembers {
  Binder& binder;
  ClassSymbol* currentInstantiation = nullptr;

  [[nodiscard]] auto specifierList(List<SpecifierAST*>* list) -> bool {
    auto changed = false;
    for (auto specifier : ListView{list}) {
      changed |= visit(*this, specifier);
    }
    return changed;
  }

  void templateParameters(List<TemplateParameterAST*>* list) {
    for (auto parameter : ListView{list}) {
      if (auto templ = ast_cast<TemplateTypeParameterAST>(parameter)) {
        templateParameters(templ->templateParameterList);
        continue;
      }

      auto nonType = ast_cast<NonTypeTemplateParameterAST>(parameter);
      if (!nonType || !nonType->declaration) continue;
      auto symbol = symbol_cast<NonTypeParameterSymbol>(nonType->symbol);
      if (!symbol) continue;

      auto declaration = nonType->declaration;
      auto type = binder.resolveMemberOfCurrentInstantiation(
          declaration->type, currentInstantiation);
      if (type == declaration->type) continue;
      type = unqualified_type(
          TypeTraits::adjusted_parameter_type(binder.control(), type));
      declaration->type = type;
      symbol->setObjectType(type);
    }
  }

  [[nodiscard]] auto typeId(TypeIdAST* ast) -> bool {
    if (!ast) return false;
    if (!specifierList(ast->typeSpecifierList)) return false;
    DeclSpecs specs{binder.unit_};
    for (auto specifier : ListView{ast->typeSpecifierList}) {
      specs.accept(specifier);
    }
    specs.finish();
    ast->type = getDeclaratorType(binder.unit_, ast->declarator, specs.type());
    return true;
  }

  [[nodiscard]] auto expression(ExpressionAST* ast) -> bool {
    auto recheck = [&](TypeIdAST* operand) {
      if (!typeId(operand)) return false;
      auto typeChecker = TypeChecker{binder.unit_};
      typeChecker.setScope(binder.scope());
      typeChecker.setReportErrors(false);
      typeChecker.check(&ast);
      return true;
    };

    if (auto sizeofType = ast_cast<SizeofTypeExpressionAST>(ast))
      return recheck(sizeofType->typeId);

    if (auto alignofType = ast_cast<AlignofTypeExpressionAST>(ast))
      return recheck(alignofType->typeId);

    return false;
  }

  [[nodiscard]] auto templateId(SimpleTemplateIdAST* ast) -> bool {
    if (!ast) return false;
    auto changed = false;
    for (auto argument : ListView{ast->templateArgumentList}) {
      changed |= visit(*this, argument);
    }
    return changed;
  }

  [[nodiscard]] auto nestedNameSpecifier(NestedNameSpecifierAST* ast) -> bool {
    NestedNameSpecifierAST* outer = nullptr;
    SimpleTemplateIdAST* id = nullptr;
    const Identifier* name = nullptr;
    if (auto simple = ast_cast<SimpleNestedNameSpecifierAST>(ast)) {
      outer = simple->nestedNameSpecifier;
      name = simple->identifier;
    } else if (auto templateName =
                   ast_cast<TemplateNestedNameSpecifierAST>(ast)) {
      outer = templateName->nestedNameSpecifier;
      id = templateName->templateId;
      if (!id) return false;
      name = id->identifier;
    } else {
      return false;
    }

    auto changed = nestedNameSpecifier(outer);
    changed |= templateId(id);

    if (auto current = binder.currentInstantiationOf(ast, currentInstantiation);
        current && current != ast->symbol) {
      ast->symbol = current;
      changed = true;
    }

    auto owner = binder.currentInstantiationOf(outer, currentInstantiation);
    if (!owner) return changed;

    auto member = qualifiedLookupType(owner, name);
    if (id) member = templated_symbol(member);
    if (!member || (id && member == id->symbol)) return changed;

    auto resolved = binder.resolveNestedNameSpecifier(member);
    if (!resolved) return changed;
    if (id) {
      changed |= id->symbol != member;
      id->symbol = member;
    }
    changed |= ast->symbol != resolved;
    ast->symbol = resolved;
    return changed;
  }

  auto operator()(TypeTemplateArgumentAST* ast) -> bool {
    return typeId(ast->typeId);
  }

  auto operator()(ExpressionTemplateArgumentAST* ast) -> bool {
    return expression(ast->expression);
  }

  auto operator()(TypenameSpecifierAST* ast) -> bool {
    if (ast->symbol) return false;
    if (nestedNameSpecifier(ast->nestedNameSpecifier)) return true;
    if (templateId(ast_cast<SimpleTemplateIdAST>(ast->unqualifiedId))) {
      return true;
    }
    auto member = binder.resolveMemberOfCurrentInstantiation(
        ast->nestedNameSpecifier, ast->unqualifiedId, currentInstantiation);
    if (!member) return false;
    ast->symbol = member;
    return true;
  }

  auto operator()(NamedTypeSpecifierAST* ast) -> bool {
    if (!templateId(ast_cast<SimpleTemplateIdAST>(ast->unqualifiedId)))
      return false;
    auto symbol = binder.resolve(ast->nestedNameSpecifier, ast->unqualifiedId,
                                 /*checkTemplates=*/true);
    if (!symbol) return false;
    ast->symbol = symbol;
    return true;
  }

  auto operator()(SpecifierAST*) -> bool { return false; }
};

auto Binder::resolveMembersOfCurrentInstantiation(
    List<SpecifierAST*>* specifierList, ClassSymbol* currentInstantiation)
    -> bool {
  if (!currentInstantiation) return false;
  return ResolveCurrentInstantiationMembers{*this, currentInstantiation}
      .specifierList(specifierList);
}

struct Binder::MemberOfCurrentInstantiationType {
  Binder& binder;
  ClassSymbol* currentInstantiation;

  [[nodiscard]] auto control() const -> Control* { return binder.control(); }

  [[nodiscard]] auto resolve(const Type* type) const -> const Type* {
    return binder.resolveMemberOfCurrentInstantiation(type,
                                                      currentInstantiation);
  }

  [[nodiscard]] auto operator()(const UnresolvedNameType* type) const
      -> const Type* {
    auto member = binder.resolveMemberOfCurrentInstantiation(
        type->nestedNameSpecifier(), type->unqualifiedId(),
        currentInstantiation);
    if (!member || !member->type()) return type;
    return member->type();
  }

  [[nodiscard]] auto operator()(const QualType* type) const -> const Type* {
    auto elementType = resolve(type->elementType());
    if (elementType == type->elementType()) return type;
    return control()->getQualType(elementType, type->cvQualifiers(),
                                  type->addressSpace());
  }

  [[nodiscard]] auto operator()(const PointerType* type) const -> const Type* {
    auto elementType = resolve(type->elementType());
    if (elementType == type->elementType()) return type;
    return control()->getPointerType(elementType);
  }

  [[nodiscard]] auto operator()(const LvalueReferenceType* type) const
      -> const Type* {
    auto elementType = resolve(type->elementType());
    if (elementType == type->elementType()) return type;
    return control()->getLvalueReferenceType(elementType);
  }

  [[nodiscard]] auto operator()(const RvalueReferenceType* type) const
      -> const Type* {
    auto elementType = resolve(type->elementType());
    if (elementType == type->elementType()) return type;
    return control()->getRvalueReferenceType(elementType);
  }

  [[nodiscard]] auto operator()(const MemberObjectPointerType* type) const
      -> const Type* {
    auto classType = resolve(type->classType());
    auto elementType = resolve(type->elementType());
    if (classType == type->classType() && elementType == type->elementType())
      return type;
    return control()->getMemberObjectPointerType(classType, elementType);
  }

  [[nodiscard]] auto operator()(const MemberFunctionPointerType* type) const
      -> const Type* {
    auto classType = resolve(type->classType());
    auto functionType = resolve(type->functionType());
    if (classType == type->classType() && functionType == type->functionType())
      return type;
    return control()->getMemberPointerType(classType, functionType);
  }

  [[nodiscard]] auto operator()(const BlockPointerType* type) const
      -> const Type* {
    auto functionType = type_cast<FunctionType>(resolve(type->functionType()));
    if (!functionType || functionType == type->functionType()) return type;
    return control()->getBlockPointerType(functionType);
  }

  [[nodiscard]] auto operator()(const BoundedArrayType* type) const
      -> const Type* {
    auto elementType = resolve(type->elementType());
    if (elementType == type->elementType()) return type;
    return control()->getBoundedArrayType(elementType, type->size());
  }

  [[nodiscard]] auto operator()(const UnboundedArrayType* type) const
      -> const Type* {
    auto elementType = resolve(type->elementType());
    if (elementType == type->elementType()) return type;
    return control()->getUnboundedArrayType(elementType);
  }

  [[nodiscard]] auto operator()(const FunctionType* type) const -> const Type* {
    auto returnType = resolve(type->returnType());
    auto changed = returnType != type->returnType();
    std::vector<const Type*> parameterTypes;
    parameterTypes.reserve(type->parameterTypes().size());
    for (auto parameterType : type->parameterTypes()) {
      auto resolved = resolve(parameterType);
      changed = changed || resolved != parameterType;
      parameterTypes.push_back(resolved);
    }
    if (!changed) return type;
    return control()->getFunctionType(returnType, std::move(parameterTypes),
                                      type->isVariadic(), type->cvQualifiers(),
                                      type->refQualifier(),
                                      type->exceptionSpecification());
  }

  [[nodiscard]] auto operator()(const Type* type) const -> const Type* {
    return type;
  }
};

auto Binder::resolveMemberOfCurrentInstantiation(
    const Type* type, ClassSymbol* currentInstantiation) -> const Type* {
  if (!type || !currentInstantiation) return type;
  return visit(MemberOfCurrentInstantiationType{*this, currentInstantiation},
               type);
}

void Binder::resolveTemplateParameterTypes(TemplateDeclarationAST* head,
                                           ClassSymbol* currentInstantiation) {
  if (!head || !currentInstantiation) return;
  ResolveCurrentInstantiationMembers{*this, currentInstantiation}
      .templateParameters(head->templateParameterList);
}

auto isExplicitSpecializationHead(TemplateDeclarationAST* templateHead)
    -> bool {
  return templateHead && !templateHead->templateParameterList;
}

auto Binder::getFunction(ScopeSymbol* scope, const Name* name, const Type* type,
                         TemplateDeclarationAST* templateHead,
                         RequiresClauseAST* trailingRequiresClause)
    -> FunctionSymbol* {
  auto parentScope = scope;

  while (parentScope && parentScope->isTransparent()) {
    parentScope = parentScope->parent();
  }

  auto matches = [&](FunctionSymbol* function) {
    if (!areFunctionSignaturesEquivalentForRedeclaration(
            unit_, function->type(), type, function->templateDeclaration(),
            templateHead)) {
      return false;
    }
    if (!TemplateEquivalence{unit_}.same(function->trailingRequiresClause(),
                                         trailingRequiresClause))
      return false;
    return areFunctionTemplateHeadsEquivalentForRedeclaration(
        unit_, symbol_cast<ClassSymbol>(parentScope),
        function->templateDeclaration(), templateHead);
  };

  if (auto parentClass = symbol_cast<ClassSymbol>(parentScope);
      parentClass && parentClass->name() == name) {
    for (auto ctor : parentClass->declaredConstructors()) {
      if (matches(ctor)) return ctor;
    }
  }

  if (auto namespaceSymbol = symbol_cast<NamespaceSymbol>(parentScope)) {
    for (auto candidateScope : inlineNamespaceSet(namespaceSymbol)) {
      if (auto function =
              views::find_function(candidateScope->find(name), matches))
        return function;
    }
    return nullptr;
  }

  return views::find_function(scope->find(name), matches);
}

namespace {

[[nodiscard]] auto declaredTemplateHead(TranslationUnit* unit,
                                        ClassSymbol* enclosingClass,
                                        TemplateDeclarationAST* head)
    -> TemplateDeclarationAST* {
  TemplateEquivalence equivalence{unit};
  if (equivalence.specializesMemberOfImplicitInstantiation(enclosingClass,
                                                           head))
    return nullptr;
  return equivalence.ownFunctionTemplateHead(enclosingClass, head);
}

}  // namespace

auto areFunctionTemplateHeadsEquivalentForRedeclaration(
    TranslationUnit* unit, ClassSymbol* enclosingClass,
    TemplateDeclarationAST* existingHead, TemplateDeclarationAST* newHead)
    -> bool {
  existingHead = declaredTemplateHead(unit, enclosingClass, existingHead);
  newHead = declaredTemplateHead(unit, enclosingClass, newHead);
  return TemplateEquivalence{unit}.same(existingHead, newHead);
}
}  // namespace cxx
