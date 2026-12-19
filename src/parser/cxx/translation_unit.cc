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

#include <cxx/arena.h>
#include <cxx/const_value.h>
#include <cxx/control.h>
#include <cxx/dependent_types.h>
#include <cxx/lexer.h>
#include <cxx/literals.h>
#include <cxx/names.h>
#include <cxx/parser.h>
#include <cxx/preprocessor.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_traits.h>

#ifndef CXX_NO_FLATBUFFERS
#endif

#include <algorithm>
#include <limits>

namespace cxx {
TranslationUnit::TranslationUnit(DiagnosticsClient* diagnosticsClient)
    : control_(std::make_unique<Control>()) {
  diagnosticsClient_ = diagnosticsClient;
  reportingDiagnosticsClient_ = diagnosticsClient;
  arena_ = std::make_unique<Arena>();
  globalNamespace_ = control_->newNamespaceSymbol(nullptr, {});

  preprocessor_ =
      std::make_unique<Preprocessor>(control_.get(), diagnosticsClient_);

  if (diagnosticsClient_) {
    diagnosticsClient_->setSourceResolver(preprocessor_.get());
  }
}

TranslationUnit::~TranslationUnit() {}

auto TranslationUnit::typeTraits() -> TypeTraits { return TypeTraits{this}; }

auto TranslationUnit::diagnosticsClient() const -> DiagnosticsClient* {
  return diagnosticsClient_;
}

auto TranslationUnit::changeDiagnosticsClient(
    DiagnosticsClient* diagnosticsClient) -> DiagnosticsClient* {
  std::swap(diagnosticsClient_, diagnosticsClient);

  if (diagnosticsClient_) {
    diagnosticsClient_->setSourceResolver(preprocessor_.get());
    if (!diagnosticsClient_->isSfinae()) {
      reportingDiagnosticsClient_ = diagnosticsClient_;
    }
  }

  return diagnosticsClient;
}

void TranslationUnit::setSource(std::string source, std::string fileName) {
  beginPreprocessing(std::move(source), std::move(fileName));
  DefaultPreprocessorState state{*preprocessor_};
  while (state) {
    std::visit(state, continuePreprocessing());
  }
  endPreprocessing();
}

void TranslationUnit::beginPreprocessing(std::string source,
                                         std::string fileName) {
  fileName_ = std::move(fileName);
  preprocessor_->beginPreprocessing(std::move(source), fileName_, tokens_);
}

auto TranslationUnit::continuePreprocessing() -> PreprocessingState {
  return preprocessor_->continuePreprocessing(tokens_);
}

void TranslationUnit::endPreprocessing() {
  preprocessor_->endPreprocessing(tokens_);
  extractPackAlignments();
}

void TranslationUnit::extractPackAlignments() {
  const auto available =
      std::numeric_limits<unsigned>::max() - tokenSegmentBase_;

  if (tokens_.size() > available) {
    cxx_runtime_error("source location range overflows");
  }

  std::size_t out = 0;

  for (std::size_t index = 0; index < tokens_.size(); ++index) {
    const auto& token = tokens_[index];

    if (token.is(TokenKind::T_PRAGMA_PACK)) {
      packAlignments_.emplace_back(
          tokenSegmentBase_ + static_cast<unsigned>(out),
          token.value().intValue);
      continue;
    }

    tokens_[out] = token;
    ++out;
  }

  tokens_.resize(out);
}

auto TranslationUnit::packAlignmentAt(SourceLocation loc) const -> int {
  if (packAlignments_.empty()) return 0;

  auto index = tokenSegmentBase_;
  if (loc) index = loc.index();

  const auto it = std::upper_bound(
      packAlignments_.begin(), packAlignments_.end(), index,
      [](unsigned index, const std::pair<unsigned, int>& change) {
        return index < change.first;
      });

  if (it == packAlignments_.begin()) return 0;

  return std::prev(it)->second;
}

auto TranslationUnit::fatalErrors() const -> bool {
  return diagnosticsClient_->fatalErrors();
}

void TranslationUnit::setFatalErrors(bool fatalErrors) {
  diagnosticsClient_->setFatalErrors(fatalErrors);
}

auto TranslationUnit::blockErrors(bool blockErrors) -> bool {
  return diagnosticsClient_->blockErrors(blockErrors);
}

void TranslationUnit::error(SourceLocation loc, std::string message) const {
  report(diagnosticsClient_, loc, Severity::Error, std::move(message));
}

auto TranslationUnit::refersToImmediateObject(const Symbol* variable,
                                              const ConstValue& value) -> bool {
  auto [entry, inserted] = immediateObjectVariables_.try_emplace(variable);
  if (inserted) entry->second = isImmediateObject(value);
  return entry->second;
}

void TranslationUnit::deferImmediateEscalation(
    SourceLocation location, FunctionSymbol* escalatingFunction) {
  auto frame = std::span{pendingImmediateEscalations_}.subspan(
      immediateEscalationFrame_);
  if (std::ranges::contains(frame, location,
                            &PendingImmediateEscalation::location))
    return;
  pendingImmediateEscalations_.push_back({location, escalatingFunction});
}

void TranslationUnit::dischargeImmediateEscalations(SourceLocation first,
                                                    SourceLocation last) {
  if (!first || !last) return;
  auto frame = pendingImmediateEscalations_.begin() +
               static_cast<std::ptrdiff_t>(immediateEscalationFrame_);
  auto discharged = std::ranges::remove_if(
      frame, pendingImmediateEscalations_.end(),
      [&](const PendingImmediateEscalation& pending) {
        return first <= pending.location && pending.location <= last;
      });
  pendingImmediateEscalations_.erase(discharged.begin(), discharged.end());
}

void TranslationUnit::discardImmediateEscalations(std::size_t count) {
  if (count < immediateEscalationFrame_) return;
  if (count >= pendingImmediateEscalations_.size()) return;
  pendingImmediateEscalations_.resize(count);
}

TranslationUnit::ImmediateEscalationScope::ImmediateEscalationScope(
    TranslationUnit* unit)
    : unit_(unit),
      savedFrame_(std::exchange(unit->immediateEscalationFrame_,
                                unit->pendingImmediateEscalations_.size())),
      savedImmediateFunctionContext_(
          std::exchange(unit->immediateFunctionContext_, false)),
      savedDiscardedStatement_(std::exchange(unit->discardedStatement_, false)),
      savedDeferredInitializer_(std::exchange(unit->deferredInitializer_,
                                              DeferredInitializer::kNone)) {}

TranslationUnit::ImmediateEscalationScope::~ImmediateEscalationScope() {
  auto& pending = unit_->pendingImmediateEscalations_;
  for (auto index = unit_->immediateEscalationFrame_; index < pending.size();
       ++index) {
    auto [location, escalatingFunction] = pending[index];
    if (escalatingFunction) {
      escalatingFunction->setConsteval(true);
      continue;
    }
    unit_->error(location,
                 "immediate-escalating expression must appear in an "
                 "immediate-escalating function");
  }
  pending.resize(unit_->immediateEscalationFrame_);
  unit_->immediateEscalationFrame_ = savedFrame_;
  unit_->immediateFunctionContext_ = savedImmediateFunctionContext_;
  unit_->discardedStatement_ = savedDiscardedStatement_;
  unit_->deferredInitializer_ = savedDeferredInitializer_;
}

TranslationUnit::DeferredInitializerScope::DeferredInitializerScope(
    TranslationUnit* unit, DeferredInitializer kind)
    : unit_(unit),
      kind_(kind),
      savedFrame_(std::exchange(unit->immediateEscalationFrame_,
                                unit->pendingImmediateEscalations_.size())),
      saved_(unit->deferredInitializer_),
      savedField_(unit->defaultMemberInitializerField_) {
  if (kind_ != DeferredInitializer::kNone) unit_->deferredInitializer_ = kind_;
}

TranslationUnit::DeferredInitializerScope::DeferredInitializerScope(
    TranslationUnit* unit, Symbol* entity)
    : DeferredInitializerScope(unit, DeferredInitializer::kNone) {
  if (auto field = symbol_cast<FieldSymbol>(entity)) {
    if (!field->isStatic()) {
      kind_ = DeferredInitializer::kDefaultMemberInitializer;
      unit_->defaultMemberInitializerField_ = field;
    } else {
      kind_ = DeferredInitializer::kVariable;
    }
  } else if (symbol_cast<VariableSymbol>(entity)) {
    kind_ = DeferredInitializer::kVariable;
  }
  if (kind_ != DeferredInitializer::kNone) unit_->deferredInitializer_ = kind_;
}

TranslationUnit::DeferredInitializerScope::DeferredInitializerScope(
    TranslationUnit* unit, ParameterSymbol* parameter)
    : DeferredInitializerScope(unit, DeferredInitializer::kDefaultArgument) {
  parameter_ = parameter;
}

TranslationUnit::DeferredInitializerScope::~DeferredInitializerScope() {
  auto& pending = unit_->pendingImmediateEscalations_;
  const auto frame = unit_->immediateEscalationFrame_;
  if (kind_ != DeferredInitializer::kNone &&
      !unit_->defersImmediateEscalationToOwner()) {
    if (pending.size() > frame) {
      if (parameter_) parameter_->setImmediateEscalatingDefaultArgument(true);
      if (kind_ == DeferredInitializer::kDefaultMemberInitializer)
        unit_->defaultMemberInitializerField_
            ->setImmediateEscalatingInitializer(true);
    }
    pending.resize(frame);
  }
  unit_->immediateEscalationFrame_ = savedFrame_;
  unit_->deferredInitializer_ = saved_;
  unit_->defaultMemberInitializerField_ = savedField_;
}

void TranslationUnit::warning(SourceLocation loc, std::string message) const {
  report(diagnosticsClient_, loc, Severity::Warning, std::move(message));
}

void TranslationUnit::note(SourceLocation loc, std::string message) const {
  report(diagnosticsClient_, loc, Severity::Note, std::move(message));
}

void TranslationUnit::report(DiagnosticsClient* client, SourceLocation loc,
                             Severity severity, std::string message) const {
  client->report(tokenForDiagnostic(loc), severity, std::move(message), loc);
}

auto TranslationUnit::tokenLength(SourceLocation loc) const -> int {
  const auto& tk = tokenAt(loc);
  if (tk.kind() == TokenKind::T_IDENTIFIER) {
    const std::string* id = tk.value().stringValue;
    return static_cast<int>(id->size());
  }
  return static_cast<int>(Token::spell(tk.kind()).size());
}

auto TranslationUnit::identifier(SourceLocation loc) const
    -> const Identifier* {
  const auto& tk = tokenAt(loc);
  return tk.value().idValue;
}

auto TranslationUnit::literal(SourceLocation loc) const -> const Literal* {
  const auto& tk = tokenAt(loc);
  return tk.value().literalValue;
}

auto TranslationUnit::tokenText(SourceLocation loc) const
    -> const std::string& {
  // A prefix location has no token to spell: the spellings the semantic graph
  // still needs travel as snippets instead (6.8).
  if (prefixSourceLocationInfo(loc)) {
    static const std::string empty;
    return empty;
  }
  return tokenAt(loc).spell();
}

auto TranslationUnit::presumedTokenStartPosition(SourceLocation loc) const
    -> SourcePosition {
  if (auto info = prefixSourceLocationInfo(loc))
    return {info->presumedFileName, info->presumedLine, info->startColumn};
  return preprocessor_->presumedTokenStartPosition(tokenAt(loc));
}

auto TranslationUnit::tokenStartPosition(SourceLocation loc) const
    -> SourcePosition {
  if (auto info = prefixSourceLocationInfo(loc))
    return {info->fileName, info->startLine, info->startColumn};
  return preprocessor_->tokenStartPosition(tokenAt(loc));
}

auto TranslationUnit::tokenEndPosition(SourceLocation loc) const
    -> SourcePosition {
  if (auto info = prefixSourceLocationInfo(loc))
    return {info->fileName, info->endLine, info->endColumn};
  return preprocessor_->tokenEndPosition(tokenAt(loc));
}

void TranslationUnit::parse(ParserConfiguration config) {
  beginParsing(std::move(config));

  while (!std::holds_alternative<ParsingComplete>(continueParsing())) {
  }

  endParsing();
}

void TranslationUnit::beginParsing(ParserConfiguration config) {
  if (tokens_.empty()) cxx_runtime_error("translation unit has no tokens");

  if (ast_) {
    cxx_runtime_error("translation unit already parsed");
  }

  config_ = std::move(config);

  parser_ = std::make_unique<Parser>(this);
  parser_->beginParsing(ast_);
}

void TranslationUnit::resumeParsing(ParserConfiguration config) {
  if (tokens_.empty()) cxx_runtime_error("translation unit has no tokens");

  if (!prefixSourceMap_) {
    cxx_runtime_error("resumeParsing without an adopted prefix");
  }

  if (!ast_) {
    cxx_runtime_error("the adopted prefix contributed no AST");
  }

  config_ = std::move(config);

  parser_ = std::make_unique<Parser>(this);
  parser_->resumeParsing(ast_);
}

void TranslationUnit::resume(ParserConfiguration config) {
  resumeParsing(std::move(config));

  while (!std::holds_alternative<ParsingComplete>(continueParsing())) {
  }

  endParsing();
}

void TranslationUnit::adoptPrefix(SemanticArchiveRoots roots,
                                  std::unique_ptr<PrefixSourceMap> sourceMap) {
  globalNamespace_ = symbol_cast<NamespaceSymbol>(roots.globalScope);
  ast_ = roots.ast;
  prefixSourceMap_ = std::move(sourceMap);

  control_->setAnonymousIdCount(roots.anonymousIdCount);
  uniqueClosureCount_ = roots.uniqueClosureCount;

  setTokenSegmentBase(roots.prefixTokenCount);

  // The point of instantiation of a prefix request stays at the end of the
  // consumer's translation unit (9.2), so the queues are restored rather than
  // drained at the freeze boundary.
  pendingBodyCompletions_ = InsertionOrderedSet<FunctionSymbol*>{
      std::move(roots.pendingBodyCompletions)};
  pendingVariableDefinitions_ = InsertionOrderedSet<VariableSymbol*>{
      std::move(roots.pendingVariableDefinitions)};
  pendingMemberInstantiations_ = std::move(roots.pendingMemberInstantiations);
  pendingMemberInstantiationIndex_.clear();
  pendingMemberInstantiationIndex_.insert(pendingMemberInstantiations_.begin(),
                                          pendingMemberInstantiations_.end());

  for (auto instance : roots.instantiatedMemberClasses)
    instantiatedMemberClasses_.insert(instance);

  explicitInstantiationDefinitions_ =
      std::move(roots.explicitInstantiationDefinitions);
  explicitInstantiationClassDefinitions_ =
      std::move(roots.explicitInstantiationClassDefinitions);
  explicitInstantiationVariableDefinitions_ =
      std::move(roots.explicitInstantiationVariableDefinitions);
  explicitInstantiationMemberDeclarations_ =
      std::move(roots.explicitInstantiationMemberDeclarations);

  for (auto entity : roots.cLanguageLinkageEntities)
    addCLanguageLinkageEntity(entity);

  for (const auto& [key, text] : roots.snippets)
    snippets_.emplace(key, control_->getIdentifier(text));

  control_->setAlignValType(roots.alignValType);
  control_->setNothrowType(roots.nothrowType);
}

auto TranslationUnit::prefixSourceLocationInfo(SourceLocation loc) const
    -> std::optional<PrefixSourceLocationInfo> {
  if (!prefixSourceMap_) return std::nullopt;
  if (!loc) return std::nullopt;
  if (loc.index() >= tokenSegmentBase_) return std::nullopt;
  return prefixSourceMap_->positionOf(loc.index());
}

auto TranslationUnit::isMainFileLocation(SourceLocation loc) const -> bool {
  if (!loc) return false;
  if (!ownsLocation(loc)) return false;
  return tokenAt(loc).fileId() == preprocessor_->mainSourceFileId();
}

auto TranslationUnit::isBuiltinsLocation(SourceLocation loc) const -> bool {
  if (!loc) return false;

  if (auto info = prefixSourceLocationInfo(loc))
    return info->fileName == Preprocessor::kBuiltinsFileName;

  if (!ownsLocation(loc)) return false;

  return tokenAt(loc).fileId() == preprocessor_->builtinsFileId();
}

auto TranslationUnit::semanticArchiveRoots() -> SemanticArchiveRoots {
  SemanticArchiveRoots roots;

  roots.globalScope = globalScope();
  roots.ast = ast_;
  roots.anonymousIdCount = control_->anonymousIdCount();
  roots.uniqueClosureCount = uniqueClosureCount_;
  roots.prefixTokenCount = locationOfIndex(tokenCount()).index();
  roots.pendingBodyCompletions.assign(pendingBodyCompletions_.begin(),
                                      pendingBodyCompletions_.end());
  roots.pendingVariableDefinitions.assign(pendingVariableDefinitions_.begin(),
                                          pendingVariableDefinitions_.end());
  roots.pendingMemberInstantiations = pendingMemberInstantiations_;
  roots.instantiatedMemberClasses.assign(instantiatedMemberClasses_.begin(),
                                         instantiatedMemberClasses_.end());
  roots.explicitInstantiationDefinitions = explicitInstantiationDefinitions_;
  roots.explicitInstantiationClassDefinitions =
      explicitInstantiationClassDefinitions_;
  roots.explicitInstantiationVariableDefinitions =
      explicitInstantiationVariableDefinitions_;
  roots.explicitInstantiationMemberDeclarations =
      explicitInstantiationMemberDeclarations_;
  roots.cLanguageLinkageEntities = cLanguageLinkageEntities_;

  for (const auto& [key, text] : snippets_)
    roots.snippets.emplace_back(key, text->name());

  roots.alignValType = control_->getAlignValType();
  roots.nothrowType = control_->getNothrowType();

  std::ranges::sort(roots.snippets);

  // The archive bytes must not depend on hash iteration order (7.5).
  std::ranges::sort(
      roots.instantiatedMemberClasses, {},
      [](ClassSymbol* symbol) { return symbol->location().index(); });

  return roots;
}

auto TranslationUnit::continueParsing() -> ParsingState {
  if (!parser_) return ParsingComplete{};
  return parser_->continueParsing();
}

void TranslationUnit::endParsing() {
  if (!parser_) return;
  parser_->endParsing();
  parser_.reset();
  nonDependentTemplateArguments_ = {};
  placeholderReturnTypes_ = {};
}

auto TranslationUnit::language() const -> LanguageKind {
  return preprocessor_->language();
}

auto TranslationUnit::rejectsEnumerationArithmeticConversions() const -> bool {
  return preprocessor_->cplusplusVersion() > 202302L;
}

auto TranslationUnit::hasRewrittenComparisonCandidates() const -> bool {
  return preprocessor_->cplusplusVersion() >= 202002L;
}

auto TranslationUnit::hasChar8Type() const -> bool {
  if (language() == LanguageKind::kC) {
    return preprocessor_->stdcVersion() >= 202311L;
  }
  return preprocessor_->cplusplusVersion() >= 202002L;
}

auto TranslationUnit::config() const -> const ParserConfiguration& {
  return config_;
}

auto TranslationUnit::globalScope() const -> ScopeSymbol* {
  if (!globalNamespace_) return nullptr;
  return globalNamespace_;
}

void TranslationUnit::addPendingMemberInstantiation(ClassSymbol* instance) {
  if (!instance) return;
  if (instantiatedMemberClasses_.contains(instance)) return;
  if (!pendingMemberInstantiationIndex_.insert(instance).second) return;
  pendingMemberInstantiations_.push_back(instance);
}

void TranslationUnit::reopenMemberInstantiation(ClassSymbol* instance) {
  if (!instance) return;
  instantiatedMemberClasses_.erase(instance);
  addPendingMemberInstantiation(instance);
}

auto TranslationUnit::beginMemberInstantiation(ClassSymbol* instance) -> bool {
  if (!instance) return false;
  return instantiatedMemberClasses_.insert(instance).second;
}

auto TranslationUnit::cachedConstraintSatisfaction(
    Symbol* symbol, const std::vector<ExpressionAST*>& constraints,
    const std::vector<TemplateArgument>& arguments) -> std::optional<bool> {
  if (!symbol) return std::nullopt;
  auto cacheIt = constraintSatisfactionCaches_.find(symbol);
  if (cacheIt == constraintSatisfactionCaches_.end()) return std::nullopt;

  const auto& cache = cacheIt->second;
  auto index = findTemplateArguments(
      arguments, cache.entries.size(), cache.byArguments, cache.unkeyed,
      [&](std::size_t index) {
        const auto& entry = cache.entries[index];
        if (entry.constraints != constraints) return false;
        return compare_args(this, entry.arguments, arguments);
      });
  if (!index) return std::nullopt;
  return cache.entries[*index].value;
}

void TranslationUnit::cacheConstraintSatisfaction(
    Symbol* symbol, std::vector<ExpressionAST*> constraints,
    std::vector<TemplateArgument> arguments, bool value) {
  if (!symbol) return;
  auto& cache = constraintSatisfactionCaches_[symbol];
  auto position = static_cast<std::uint32_t>(cache.entries.size());
  indexTemplateArguments(arguments, position, cache.byArguments, cache.unkeyed);
  cache.entries.push_back(
      {std::move(constraints), std::move(arguments), value});
}

auto TranslationUnit::hasNonDependentTemplateArguments(
    UnqualifiedIdAST* templateId, TemplateParametersSymbol* parameters) const
    -> bool {
  auto remembered = nonDependentTemplateArguments_.find(templateId);
  return remembered && *remembered == parameters;
}

void TranslationUnit::addNonDependentTemplateArguments(
    UnqualifiedIdAST* templateId, TemplateParametersSymbol* parameters) {
  nonDependentTemplateArguments_.insert_or_assign(templateId, parameters);
}

auto TranslationUnit::placeholderReturnType(const ScopeSymbol* function) const
    -> const Type* {
  auto it = placeholderReturnTypes_.find(function);
  if (it == placeholderReturnTypes_.end()) return nullptr;
  return it->second;
}

void TranslationUnit::setPlaceholderReturnType(const ScopeSymbol* function,
                                               const Type* placeholder) {
  placeholderReturnTypes_.insert_or_assign(function, placeholder);
}

auto TranslationUnit::takePendingMemberInstantiations()
    -> std::vector<ClassSymbol*> {
  auto pending = std::move(pendingMemberInstantiations_);
  pendingMemberInstantiations_.clear();
  pendingMemberInstantiationIndex_.clear();
  return pending;
}

void TranslationUnit::addExplicitInstantiationDefinition(
    FunctionSymbol* function) {
  if (!function) return;
  if (std::ranges::contains(explicitInstantiationDefinitions_, function))
    return;
  explicitInstantiationDefinitions_.push_back(function);
}

auto TranslationUnit::explicitInstantiationDefinitions() const
    -> const std::vector<FunctionSymbol*>& {
  return explicitInstantiationDefinitions_;
}

auto TranslationUnit::isExplicitInstantiationDefinition(
    FunctionSymbol* function) const -> bool {
  if (!function) return false;
  return std::ranges::contains(explicitInstantiationDefinitions_, function);
}

void TranslationUnit::addExplicitInstantiationDefinition(
    ClassSymbol* classSymbol) {
  if (!classSymbol) return;
  classSymbol = classSymbol->resolvedDefinition();
  if (std::ranges::contains(explicitInstantiationClassDefinitions_,
                            classSymbol))
    return;
  explicitInstantiationClassDefinitions_.push_back(classSymbol);
}

auto TranslationUnit::isExplicitInstantiationDefinition(
    ClassSymbol* classSymbol) const -> bool {
  if (!classSymbol) return false;
  return std::ranges::contains(explicitInstantiationClassDefinitions_,
                               classSymbol->resolvedDefinition());
}

void TranslationUnit::addExplicitInstantiationDefinition(Symbol* variable) {
  auto subject = explicit_instantiation_subject(variable);
  if (!subject) return;
  if (std::ranges::contains(explicitInstantiationVariableDefinitions_, subject))
    return;
  explicitInstantiationVariableDefinitions_.push_back(subject);
}

auto TranslationUnit::isExplicitInstantiationDefinition(Symbol* variable) const
    -> bool {
  auto subject = explicit_instantiation_subject(variable);
  if (!subject) return false;
  return std::ranges::contains(explicitInstantiationVariableDefinitions_,
                               subject);
}

void TranslationUnit::addExplicitInstantiationDeclaration(Symbol* member) {
  auto declared = explicit_instantiation_member(member);
  if (!declared) return;
  if (std::ranges::contains(explicitInstantiationMemberDeclarations_, declared))
    return;
  explicitInstantiationMemberDeclarations_.push_back(declared);
}

auto TranslationUnit::isExplicitInstantiationDeclaration(Symbol* member) const
    -> bool {
  auto declared = explicit_instantiation_member(member);
  if (!declared) return false;
  return std::ranges::contains(explicitInstantiationMemberDeclarations_,
                               declared);
}

auto TranslationUnit::cLanguageLinkageEntity(const Name* name) const
    -> Symbol* {
  auto it = cLanguageLinkageEntityIndex_.find(name);
  if (it == cLanguageLinkageEntityIndex_.end()) return nullptr;
  return it->second;
}

void TranslationUnit::addCLanguageLinkageEntity(Symbol* entity) {
  if (!entity || !entity->name()) return;
  if (!cLanguageLinkageEntityIndex_.try_emplace(entity->name(), entity).second)
    return;
  cLanguageLinkageEntities_.push_back(entity);
}

void TranslationUnit::removeCLanguageLinkageEntity(Symbol* entity) {
  if (!entity) return;
  auto it = cLanguageLinkageEntityIndex_.find(entity->name());
  if (it == cLanguageLinkageEntityIndex_.end() || it->second != entity) return;
  cLanguageLinkageEntityIndex_.erase(it);
  std::erase(cLanguageLinkageEntities_, entity);
}

void TranslationUnit::addPendingBodyCompletion(FunctionSymbol* function,
                                               SourceLocation location,
                                               FunctionSymbol* caller) {
  if (!function) return;
  auto canonical = function->canonical();
  function = canonical->resolvedDefinition();
  if (!function->hasUninstantiatedBody()) return;
  if (!function->isDefinitionRequired() && !canonical->isDefinitionRequired())
    return;
  if (isEnclosedInDependentTemplate(this, function, true)) return;
  // The first request determines the depth even if the call site arrives later.
  auto [it, inserted] = pendingBodyCompletionRequests_.try_emplace(function);
  auto& request = it->second;
  if (inserted) request.depth = templateInstantiationDepth_;
  if (location && !request.location) {
    request.location = location;
    request.caller = caller;
  }
  pendingBodyCompletions_.insert(function);
}

auto TranslationUnit::takePendingBodyCompletions()
    -> std::vector<FunctionSymbol*> {
  auto pending = std::move(pendingBodyCompletions_).take();
  pendingBodyCompletions_ = {};
  return pending;
}

void TranslationUnit::addPendingVariableDefinition(VariableSymbol* variable) {
  if (!variable) return;
  pendingVariableDefinitions_.insert(variable->canonical());
}

auto TranslationUnit::takePendingVariableDefinitions()
    -> std::vector<VariableSymbol*> {
  auto pending = std::move(pendingVariableDefinitions_).take();
  pendingVariableDefinitions_ = {};
  return pending;
}

auto TranslationUnit::pendingBodyCompletionRequest(
    FunctionSymbol* function) const -> PendingBodyRequest {
  auto it = pendingBodyCompletionRequests_.find(function);
  if (it == pendingBodyCompletionRequests_.end()) return {};
  return it->second;
}

void TranslationUnit::markFunctionBodyUnparsed(
    FunctionDefinitionAST* definition) {
  if (definition) unparsedFunctionBodies_.insert(definition);
}

void TranslationUnit::markFunctionBodyParsed(
    FunctionDefinitionAST* definition) {
  if (definition) unparsedFunctionBodies_.erase(definition);
}

auto TranslationUnit::isFunctionBodyUnparsed(
    FunctionDefinitionAST* definition) const -> bool {
  return definition && unparsedFunctionBodies_.contains(definition);
}

void TranslationUnit::markDefaultArgumentUnparsed(ParameterSymbol* parameter,
                                                  ClassSymbol* outermostClass) {
  if (parameter && outermostClass)
    unparsedDefaultArguments_[parameter] = outermostClass;
}

void TranslationUnit::markDefaultArgumentParsed(ParameterSymbol* parameter) {
  unparsedDefaultArguments_.erase(parameter);
}

auto TranslationUnit::outermostClassOfUnparsedDefaultArgument(
    ParameterSymbol* parameter) const -> ClassSymbol* {
  auto it = unparsedDefaultArguments_.find(parameter);
  if (it == unparsedDefaultArguments_.end()) return nullptr;
  return it->second;
}

namespace {

auto snippetKey(SourceLocationRange range) -> std::uint64_t {
  auto [first, last] = range;
  return (std::uint64_t(first.index()) << 32) | last.index();
}

}  // namespace

void TranslationUnit::captureSnippet(SourceLocationRange range) {
  const auto key = snippetKey(range);
  if (snippets_.contains(key)) return;

  auto [first, last] = range;
  if (!first || !last || last < first) return;

  // A range outside this unit's token segment belongs to an adopted prefix,
  // whose snippets are restored from the archive rather than re-read (6.8).
  if (first && !ownsLocation(first)) return;
  if (last > locationOfIndex(tokenCount())) return;

  std::string text;

  for (auto loc = first; loc && loc != last; loc = loc.next()) {
    const auto& token = tokenAt(loc);
    if (loc != first && (token.leadingSpace() || token.startOfLine())) {
      text += ' ';
    }
    text += token.spell();
  }

  captureSnippet(range, text);
}

void TranslationUnit::captureSnippet(SourceLocationRange range,
                                     std::string_view text) {
  const auto key = snippetKey(range);
  if (snippets_.contains(key)) return;
  snippets_.emplace(key, control_->getIdentifier(text));
}

auto TranslationUnit::snippetText(SourceLocationRange range) const
    -> std::string_view {
  auto it = snippets_.find(snippetKey(range));
  if (it == snippets_.end()) return {};
  return it->second->name();
}

auto TranslationUnit::fileName() const -> const std::string& {
  return fileName_;
}

}  // namespace cxx
