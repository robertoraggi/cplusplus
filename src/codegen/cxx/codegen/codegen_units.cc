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
#include <cxx/ast_visitor.h>
#include <cxx/attributes.h>
#include <cxx/binder.h>
#include <cxx/codegen/codegen.h>
#include <cxx/control.h>
#include <cxx/external_name_encoder.h>
#include <cxx/memory_layout.h>
#include <cxx/names.h>
#include <cxx/preprocessor.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/views/symbols.h>

namespace cxx {
namespace {
struct ForEachExternalDefinition final : ASTVisitor {
  std::function<void(FunctionDefinitionAST*)> functionCallback;
  std::function<void(AsmDeclarationAST*)> asmCallback;
  std::size_t functionDepth = 0;

  void visit(TemplateDeclarationAST* ast) override {
    if (ast->templateParameterList) return;
    ASTVisitor::visit(ast);
  }

  void visit(AsmDeclarationAST* ast) override {
    if (!functionDepth && asmCallback) asmCallback(ast);
  }

  void visit(FunctionDefinitionAST* ast) override {
    if (ast->symbol && ast->symbol->isTemplatePattern()) return;
    if (functionCallback) functionCallback(ast);
    ++functionDepth;
    ASTVisitor::visit(ast);
    --functionDepth;
  }
};
[[nodiscard]] auto framePointerAttribute(FramePointerKind kind)
    -> std::string_view {
  if (kind == FramePointerKind::kNone) return {};
  return to_string(kind);
}

}  // namespace

struct Codegen::UnitVisitor {
  Codegen& gen;
  std::vector<Symbol*> globalDefinitions;
  std::unordered_set<std::string_view> functionAliasees;

  auto operator()(TranslationUnitAST* ast) -> UnitResult;
  auto operator()(ModuleUnitAST* ast) -> UnitResult;

  [[nodiscard]] auto isEmittedWhenReferenced(Symbol* symbol) const -> bool {
    if (!symbol->instantiationPattern()) return false;
    return !gen.isExplicitInstantiationDefinition(symbol);
  }

  void visitStaticField(FieldSymbol* field) {
    if (auto definition = field->definition()) {
      if (isEmittedWhenReferenced(definition)) return;
      if (gen.emitsOnlyWhenReferenced(definition, definition->constValue()))
        return;
      globalDefinitions.push_back(definition);
      return;
    }
    if (!Binder::declaresVariableDefinition(field)) return;
    if (isEmittedWhenReferenced(field)) return;
    if (gen.emitsOnlyWhenReferenced(field, field->constValue())) return;
    globalDefinitions.push_back(field);
  }

  void emitStaticField(FieldSymbol* field) {
    auto global = gen.findOrCreateStaticField(field);
    if (gen.isNonLocalThreadLocal(field))
      (void)gen.findOrCreateThreadLocalWrapper(field, global);
  }

  void emitVariable(VariableSymbol* variable) {
    auto global = gen.findOrCreateGlobal(variable);
    if (!global) return;
    gen.emitGlobalVarInit(variable, *global);
    if (gen.isNonLocalThreadLocal(variable))
      (void)gen.findOrCreateThreadLocalWrapper(variable, *global);
  }

  void emitGlobalDefinitionsInOrder() {
    std::ranges::stable_sort(
        globalDefinitions, std::ranges::less{},
        [](Symbol* definition) { return definition->location().index(); });
    for (auto definition : globalDefinitions) {
      if (auto field = symbol_cast<FieldSymbol>(definition)) {
        emitStaticField(field);
      } else {
        emitVariable(symbol_cast<VariableSymbol>(definition));
      }
    }
  }

  void visitClassStatics(ClassSymbol* classSymbol) {
    if (classSymbol->isTemplatePattern()) {
      for (const auto& specialization : classSymbol->specializations()) {
        auto instance = symbol_cast<ClassSymbol>(specialization.symbol);
        visitClassStatics(instance->resolvedDefinition());
      }
      return;
    }
    visitFunctionAliases(classSymbol);
    for (auto member : classSymbol->members()) {
      if (auto field = symbol_cast<FieldSymbol>(member)) {
        visitStaticField(field);
        continue;
      }
      if (auto variable = symbol_cast<VariableSymbol>(member)) {
        visitVariable(variable);
        continue;
      }
      if (auto nestedClass = symbol_cast<ClassSymbol>(member))
        visitClassStatics(nestedClass);
    }
  }

  void visitVariable(VariableSymbol* var) {
    if (var->isTemplatePattern()) {
      for (const auto& specialization : var->specializations())
        visitVariable(symbol_cast<VariableSymbol>(specialization.symbol));
      return;
    }
    if (isEmittedWhenReferenced(var)) return;
    if (declaresImmediateObject(var)) return;
    if (!Binder::declaresVariableDefinition(var->resolvedDefinition())) return;
    if (gen.emitsOnlyWhenReferenced(var,
                                    var->resolvedDefinition()->constValue()))
      return;
    globalDefinitions.push_back(var->resolvedDefinition());
  }

  void visitGlobals(ScopeSymbol* scope) {
    auto ns = symbol_cast<NamespaceSymbol>(scope);
    if (!ns) return;

    visitFunctionAliases(ns);

    for (auto member : views::members(ns)) {
      if (auto var = symbol_cast<VariableSymbol>(member)) {
        visitVariable(var);
        continue;
      }

      if (auto nestedNs = symbol_cast<NamespaceSymbol>(member)) {
        visitGlobals(nestedNs);
        continue;
      }

      if (auto classSymbol = symbol_cast<ClassSymbol>(member))
        visitClassStatics(classSymbol);
    }
  }

  void visitFunctionAliases(ScopeSymbol* scope) {
    for (auto member : views::members(scope)) {
      for (auto function : views::declared_functions{member}) {
        if (auto target = attributeArgument(function->canonical()->attributes(),
                                            AttributeKind::kAlias)) {
          functionAliasees.insert(target->name());
          (void)gen.findOrCreateFunction(function);
        }
      }
    }
  }

  [[nodiscard]] auto requiresFunctionDefinition(FunctionSymbol* symbol)
      -> bool {
    auto function = gen.emittedFunctionSymbol(symbol);
    if (function->isUsed() || function->aliasName()) return true;
    if (!gen.hasVagueFunctionEmission(function) &&
        !gen.hasInternalLinkage(function))
      return true;
    return !functionAliasees.empty() &&
           functionAliasees.contains(
               ExternalNameEncoder{gen.unit_}.encode(function));
  }
};

auto Codegen::operator()(UnitAST* ast) -> UnitResult {
  if (!ast) return {};
  return visit(UnitVisitor{*this}, ast);
}

auto Codegen::UnitVisitor::operator()(TranslationUnitAST* ast) -> UnitResult {
  const auto configuredPositionIndependence =
      gen.control()->memoryLayout()->positionIndependence();
  const auto positionIndependence =
      configuredPositionIndependence.value_or(PositionIndependence{});
  const auto dataLayout = gen.control()->memoryLayout()->targetDataLayout();
  auto module = gen.emitter_.beginModule({
      .name = gen.unit_->fileName(),
      .sourceFile = gen.unit_->fileName(),
      .targetTriple = gen.control()->memoryLayout()->triple(),
      .dataLayout = dataLayout,
      .debugCompilationDirectory = gen.debugCompilationDirectory(),
      .framePointer = framePointerAttribute(
          gen.control()->memoryLayout()->framePointerKind()),
      .deviceProfile =
          gen.control()->memoryLayout()->deviceProfile() == DeviceProfile::kNone
              ? std::string_view{}
              : to_string(gen.control()->memoryLayout()->deviceProfile()),
      .relocationModel = configuredPositionIndependence
                             ? configuredPositionIndependence->relocationModel()
                             : std::string_view{},
      .picLevel = positionIndependence.picLevel,
      .pieLevel = positionIndependence.pieLevel,
  });

  visitGlobals(gen.unit_->globalScope());
  emitGlobalDefinitionsInOrder();

  ForEachExternalDefinition forEachExternalDefinition;

  forEachExternalDefinition.asmCallback = [&](AsmDeclarationAST* assembly) {
    (void)gen.declaration(assembly);
  };

  forEachExternalDefinition.functionCallback =
      [&](FunctionDefinitionAST* function) {
        if (requiresFunctionDefinition(function->symbol))
          (void)gen.declaration(function);
      };

  for (auto node : ListView{ast->declarationList}) {
    forEachExternalDefinition.accept(node);
  }

  for (auto function : gen.unit_->explicitInstantiationDefinitions()) {
    (void)gen.findOrCreateFunction(function);
  }

  gen.processPendingFunctions();

  gen.emitThreadLocalInitializers();
  gen.emitGlobalStructors();
  gen.emitter_.endModule();

  UnitResult result{module};
  return result;
}

auto Codegen::UnitVisitor::operator()(ModuleUnitAST* ast) -> UnitResult {
  auto module = gen.emitter_.beginModule({.name = gen.unit_->fileName()});

  auto globalModuleFragmentResult =
      gen.globalModuleFragment(ast->globalModuleFragment);

  auto moduleDeclarationResult = gen.moduleDeclaration(ast->moduleDeclaration);

  for (auto node : ListView{ast->declarationList}) {
    auto value = gen.declaration(node);
  }

  auto privateModuleFragmentResult =
      gen.privateModuleFragment(ast->privateModuleFragment);

  gen.emitThreadLocalInitializers();
  gen.emitGlobalStructors();
  gen.emitter_.endModule();

  UnitResult result{module};
  return result;
}

auto Codegen::globalModuleFragment(GlobalModuleFragmentAST* ast)
    -> GlobalModuleFragmentResult {
  if (!ast) return {};

  for (auto node : ListView{ast->declarationList}) {
    auto value = declaration(node);
  }

  return {};
}

auto Codegen::privateModuleFragment(PrivateModuleFragmentAST* ast)
    -> PrivateModuleFragmentResult {
  if (!ast) return {};

  for (auto node : ListView{ast->declarationList}) {
    auto value = declaration(node);
  }

  return {};
}

auto Codegen::moduleDeclaration(ModuleDeclarationAST* ast)
    -> ModuleDeclarationResult {
  if (!ast) return {};

  auto moduleNameResult = moduleName(ast->moduleName);

  auto modulePartitionResult = modulePartition(ast->modulePartition);

  for (auto node : ListView{ast->attributeList}) {
    auto value = attributeSpecifier(node);
  }

  return {};
}

auto Codegen::moduleName(ModuleNameAST* ast) -> ModuleNameResult {
  if (!ast) return {};

  auto moduleQualifierResult = moduleQualifier(ast->moduleQualifier);

  return {};
}

auto Codegen::moduleQualifier(ModuleQualifierAST* ast)
    -> ModuleQualifierResult {
  if (!ast) return {};

  auto moduleQualifierResult = moduleQualifier(ast->moduleQualifier);

  return {};
}

auto Codegen::modulePartition(ModulePartitionAST* ast)
    -> ModulePartitionResult {
  if (!ast) return {};

  auto moduleNameResult = moduleName(ast->moduleName);

  return {};
}

auto Codegen::importName(ImportNameAST* ast) -> ImportNameResult {
  if (!ast) return {};

  auto modulePartitionResult = modulePartition(ast->modulePartition);

  auto moduleNameResult = moduleName(ast->moduleName);

  return {};
}
}  // namespace cxx
