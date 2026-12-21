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

import { groupNodesByBaseType } from "./groupNodesByBaseType.ts";
import type { AST, Member } from "./parseAST.ts";
import { cpy_header } from "./cpy_header.ts";
import { call, cxxWriter, wrapInitializer } from "./cxxText.ts";
import * as fs from "node:fs";

export function gen_ast_printer_cc({
  ast,
  output,
}: {
  ast: AST;
  output: string;
}) {
  const { code, emit } = cxxWriter();

  const by_base = groupNodesByBaseType(ast);

  const toKebapName = (name: string) =>
    name.replace(/([A-Z]+)/g, "-$1").toLocaleLowerCase();

  const astName = (name: string) => toKebapName(name.slice(0, -3)).slice(1);

  const dumpMember = (member: Member, astName: string) => {
    const fieldName = toKebapName(member.name);

    const isTranslationOrModuleUnit =
      astName === "TranslationUnitAST" || astName === "ModuleUnitAST";

    if (member.kind === "node-list") {
      emit(`  if (ast->${member.name}) {`);
      emit(`    ++indent_;`);
      if (isTranslationOrModuleUnit) {
        emit(
          `    const auto builtinsFileId = unit_->preprocessor()->builtinsFileId();`,
        );
      }
      emit(`    out_ = std::format_to(out_, "{:{}}", "", indent_ * 2);`);
      emit(`    out_ = std::format_to(out_, "{}\\n", "${fieldName}");`);
      emit(`    for (auto node : ListView{ast->${member.name}}) {`);
      if (isTranslationOrModuleUnit) {
        emit(`      auto loc = firstSourceLocation(node);`);
        emit(
          `      if (unit_->tokenAt(loc).fileId() == builtinsFileId) continue;`,
        );
      }
      emit(`      accept(node);`);
      emit(`    }`);
      emit(`    --indent_;`);
      emit(`  }`);
    } else if (member.kind === "node") {
      emit(`  accept(ast->${member.name}, "${fieldName}");`);
    } else if (member.kind == "attribute" && member.type === "Identifier") {
      emit(`  accept(ast->${member.name}, "${fieldName}");`);
    } else if (member.kind == "attribute" && member.type === "bool") {
      emit(`  if (ast->${member.name}) {`);
      emit(`    ++indent_;`);
      emit(`    out_ = std::format_to(out_, "{:{}}", "", indent_ * 2);`);
      emit(
        wrapInitializer(
          `    out_`,
          call(
            "std::format_to",
            `out_`,
            `"${fieldName}: {}\\n"`,
            `ast->${member.name}`,
          ),
        ),
      );
      emit(`    --indent_;`);
      emit(`  }`);
    } else if (member.kind == "attribute" && member.type === "int") {
      emit(`  ++indent_;`);
      emit(`  out_ = std::format_to(out_, "{:{}}", "", indent_ * 2);`);
      emit(
        wrapInitializer(
          `  out_`,
          call(
            "std::format_to",
            `out_`,
            `"${fieldName}: {}\\n"`,
            `ast->${member.name}`,
          ),
        ),
      );
      emit(`  --indent_;`);
    } else if (member.kind == "attribute" && member.type.endsWith("Literal")) {
      emit(`  if (ast->${member.name}) {`);
      emit(`    ++indent_;`);
      emit(`    out_ = std::format_to(out_, "{:{}}", "", indent_ * 2);`);
      emit(
        wrapInitializer(
          `    out_`,
          call(
            "std::format_to",
            `out_`,
            `"${fieldName}: {}\\n"`,
            `ast->${member.name}->value()`,
          ),
        ),
      );
      emit(`    --indent_;`);
      emit(`  }`);
    } else if (
      member.kind == "attribute" &&
      member.type.endsWith("TokenKind")
    ) {
      emit(`  if (ast->${member.name} != TokenKind::T_EOF_SYMBOL) {`);
      emit(`    ++indent_;`);
      emit(`    out_ = std::format_to(out_, "{:{}}", "", indent_ * 2);`);
      emit(
        wrapInitializer(
          `    out_`,
          call(
            "std::format_to",
            `out_`,
            `"${fieldName}: {}\\n"`,
            `Token::spell(ast->${member.name})`,
          ),
        ),
      );
      emit(`    --indent_;`);
      emit(`  }`);
    } else if (
      member.kind == "attribute" &&
      member.type == "ImplicitCastKind"
    ) {
      emit(`  ++indent_;`);
      emit(`  out_ = std::format_to(out_, "{:{}}", "", indent_ * 2);`);
      emit(
        wrapInitializer(
          `  out_`,
          call(
            "std::format_to",
            `out_`,
            `"${fieldName}: {}\\n"`,
            `to_string(ast->${member.name})`,
          ),
        ),
      );
      emit(`  --indent_;`);
    }
  };

  by_base.forEach((nodes) => {
    nodes.forEach(({ name, base, members }) => {
      emit();
      emit(`void ASTPrinter::visit(${name}* ast) {`);
      if (base == "ExpressionAST") {
        emit(`  out_ = std::format_to(out_, "{}", "${astName(name)}");`);
        emit(`  if (ast->type) {`);
        emit(
          wrapInitializer(
            `    out_`,
            call(
              "std::format_to",
              `out_`,
              `" [{} {}]"`,
              `to_string(ast->valueCategory)`,
              `formatType(ast->type)`,
            ),
          ),
        );
        emit(`  }`);
        emit(`  out_ = std::format_to(out_, "{}", "\\n");`);
      } else {
        emit(`  out_ = std::format_to(out_, "{}\\n", "${astName(name)}");`);
      }

      const baseMembers = ast.baseMembers.get(base);

      baseMembers
        ?.filter((m) => m.kind === "attribute")
        ?.forEach((member) => dumpMember(member, name));

      members
        .filter((m) => m.kind === "attribute")
        .forEach((member) => dumpMember(member, name));

      baseMembers
        ?.filter((m) => m.kind !== "attribute")
        ?.forEach((member) => dumpMember(member, name));

      members
        .filter((m) => m.kind !== "attribute")
        .forEach((member) => dumpMember(member, name));
      emit(`}`);
    });
  });

  const out = `// Generated file by: gen_ast_printer_cc.ts
${cpy_header}
#include <cxx/ast_printer.h>

// cxx
#include <cxx/ast.h>
#include <cxx/literals.h>
#include <cxx/names.h>
#include <cxx/preprocessor.h>
#include <cxx/printing.h>
#include <cxx/translation_unit.h>

#include <algorithm>
#include <format>

namespace cxx {

ASTPrinter::ASTPrinter(TranslationUnit* unit, std::format_context::iterator out)
    : unit_(unit), out_(out) {}

void ASTPrinter::operator()(AST* ast) { accept(ast); }

void ASTPrinter::accept(AST* ast, std::string_view field) {
  if (!ast) return;
  ++indent_;
  out_ = std::format_to(out_, "{:{}}", "", indent_ * 2);
  if (!field.empty()) {
    out_ = std::format_to(out_, "{}: ", field);
  }
  ast->accept(this);
  --indent_;
}

void ASTPrinter::accept(const Identifier* id, std::string_view field) {
  if (!id) return;
  ++indent_;
  out_ = std::format_to(out_, "{:{}}", "", indent_ * 2);
  if (!field.empty()) out_ = std::format_to(out_, "{}: ", field);
  out_ = std::format_to(out_, "{}\\n", id->value());
  --indent_;
}

${code.join("\n").trimEnd()}

}  // namespace cxx
`;

  fs.writeFileSync(output, out);
}
