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
#include <cxx/control.h>
#include <cxx/diagnostics_client.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/views/symbol_chain.h>

namespace cxx {
ASTRewriter::ASTRewriter(TranslationUnit* unit, ScopeSymbol* scope,
                         std::vector<TemplateArgument> templateArguments)
    : unit_(unit),
      templateArguments_(std::move(templateArguments)),
      binder_(unit) {
  binder_.setScope(scope);
}

ASTRewriter::~ASTRewriter() {}

auto ASTRewriter::shouldStopSubstitution() const -> bool {
  auto diagnostics = unit_->diagnosticsClient();
  if (!diagnostics || !diagnostics->isSfinae()) return false;
  return substitutionFailed_ || diagnostics->errorCount() != 0;
}

namespace {

[[nodiscard]] auto templateNameDenotes(Symbol* pattern, Symbol* instance)
    -> bool {
  if (primary_template_of(instance) != pattern) return true;
  return symbol_cast<ClassSymbol>(instance) != nullptr;
}

}  // namespace

void ASTRewriter::addSymbolRemap(Symbol* oldSym, Symbol* newSym) {
  if (!oldSym || !newSym || oldSym == newSym) return;
  if (!newSym->instantiationPattern()) newSym->setInstantiationPattern(oldSym);
  newSym->setDiscriminator(oldSym->discriminator());
  if (!templateNameDenotes(oldSym, newSym)) return;
  symbolRemap_.insert_or_assign(oldSym, newSym);
}

void ASTRewriter::remapStructuredBindingSymbols(
    StructuredBindingDeclarationAST* from,
    StructuredBindingDeclarationAST* to) {
  if (!from || !to) return;

  if (from->binding.hiddenVariable && to->binding.hiddenVariable) {
    addSymbolRemap(from->binding.hiddenVariable->symbol,
                   to->binding.hiddenVariable->symbol);
  }

  for (auto oldNode = from->binding.bindingDeclaratorList,
            newNode = to->binding.bindingDeclaratorList;
       oldNode && newNode; oldNode = oldNode->next, newNode = newNode->next) {
    addSymbolRemap(oldNode->value->symbol, newNode->value->symbol);
  }
}

auto ASTRewriter::remapSymbol(Symbol* sym) const -> Symbol* {
  if (!sym) return nullptr;
  if (auto remapped = symbolRemap_.find(sym)) return *remapped;

  if (auto ovl = symbol_cast<OverloadSetSymbol>(sym)) {
    for (auto func : ovl->functions()) {
      auto remappedFunction = symbolRemap_.find(func);
      if (!remappedFunction) continue;
      auto remapped = *remappedFunction;
      for (auto scope = remapped->parent(); scope; scope = scope->parent()) {
        if (scope->isTemplateParameters()) continue;
        for (auto candidate : scope->find(ovl->name())) {
          if (auto newOvl = symbol_cast<OverloadSetSymbol>(candidate)) {
            return newOvl;
          }
        }
        break;
      }
      return remapped;
    }
  }

  if (auto injected = symbol_cast<InjectedClassNameSymbol>(sym)) {
    if (auto remappedClass =
            symbol_cast<ClassSymbol>(remapSymbol(injected->classSymbol()))) {
      for (auto member : remappedClass->members()) {
        if (auto newInjected = symbol_cast<InjectedClassNameSymbol>(member)) {
          return newInjected;
        }
      }
      return remappedClass;
    }
  }

  return sym;
}

void ASTRewriter::pushLambdaCaptureFields(
    std::unordered_map<Symbol*, FieldSymbol*> fields) {
  lambdaCaptureFields_.push_back(std::move(fields));
}

void ASTRewriter::popLambdaCaptureFields() { lambdaCaptureFields_.pop_back(); }

auto ASTRewriter::lambdaCaptureField(Symbol* sym) const -> FieldSymbol* {
  if (!sym) return nullptr;

  FieldSymbol* field = nullptr;
  for (const auto& fields : lambdaCaptureFields_) {
    auto it = fields.find(sym);
    if (it == fields.end()) continue;
    field = it->second;
    sym = field;
  }
  return field;
}

auto ASTRewriter::control() const -> Control* { return unit_->control(); }

auto ASTRewriter::arena() const -> Arena* { return unit_->arena(); }

auto ASTRewriter::restrictedToDeclarations() const -> bool {
  return restrictedToDeclarations_;
}

void ASTRewriter::setRestrictedToDeclarations(bool restrictedToDeclarations) {
  restrictedToDeclarations_ = restrictedToDeclarations;
}

void ASTRewriter::warning(SourceLocation loc, std::string message) {
  binder_.warning(loc, std::move(message));
}

void ASTRewriter::note(SourceLocation loc, std::string message) {
  binder_.note(loc, std::move(message));
}

void ASTRewriter::error(SourceLocation loc, std::string message) {
  markSubstitutionFailure();
  binder_.error(loc, std::move(message));
}
}  // namespace cxx
