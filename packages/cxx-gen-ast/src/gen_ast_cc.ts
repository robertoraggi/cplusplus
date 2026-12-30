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

import { cpy_header } from "./cpy_header.ts";
import {
  call,
  cxxWriter,
  wrapInitializer,
  wrapDefinition,
  wrapFunction,
  wrapIf,
  wrapList,
} from "./cxxText.ts";
import { groupNodesByBaseType } from "./groupNodesByBaseType.ts";
import type { AST, Member } from "./parseAST.ts";
import * as fs from "node:fs";

export function gen_ast_cc({ ast, output }: { ast: AST; output: string }) {
  const { code, emit } = cxxWriter();

  const by_bases = groupNodesByBaseType(ast);

  const toKebapName = (name: string) =>
    name.replace(/([A-Z]+)/g, "-$1").toLocaleLowerCase();

  const astName = (name: string) => toKebapName(name.slice(0, -3)).slice(1);

  const sourceLocationQuery = (
    name: string,
    query: string,
    members: Member[],
  ) =>
    wrapDefinition(
      wrapFunction(`auto ${name}::${query}`, [], `SourceLocation`, ` {`),
      [
        ...members
          .filter((m) => m.kind !== "attribute")
          .map((m) =>
            wrapIf(`  if (auto loc = cxx::${query}(${m.name}))`, `return loc;`),
          ),
        `  return {};`,
      ],
    );

  ast.nodes.forEach(({ name, members }) => {
    emit();
    emit(sourceLocationQuery(name, "firstSourceLocation", members));

    emit();
    emit(
      sourceLocationQuery(name, "lastSourceLocation", [...members].reverse()),
    );
  });

  emit();
  emit(`namespace {`);
  emit(`std::string_view kASTKindNames[] = {`);
  by_bases.forEach((nodes, base) => {
    emit();
    emit(`    // ${base}`);
    nodes.forEach(({ name }) => {
      emit(`    "${astName(name)}",`);
    });
  });
  emit(`};`);
  emit(`}  // namespace`);
  emit(`auto to_string(ASTKind kind) -> std::string_view {`);
  emit(`  return kASTKindNames[int(kind)];`);
  emit(`}`);

  by_bases.forEach((nodes) => {
    nodes.forEach(({ name, base, members: classMembers }) => {
      const members = [...classMembers, ...(ast.baseMembers.get(base) ?? [])];

      let params: string[] = [];
      let paramsNoLoc: string[] = [];
      members.forEach((m) => {
        switch (m.kind) {
          case "node":
            params.push(`${m.type}* ${m.name}`);
            paramsNoLoc.push(`${m.type}* ${m.name}`);
            break;
          case "node-list":
            params.push(`List<${m.type}*>* ${m.name}`);
            paramsNoLoc.push(`List<${m.type}*>* ${m.name}`);
            break;
          case "token":
            params.push(`SourceLocation ${m.name}`);
            break;
          case "token-list":
            params.push(`List<SourceLocation>* ${m.name}`);
            break;
          case "attribute": {
            const cv = m.cv ? `${m.cv} ` : "";
            const s = `${cv}${m.type}${m.ptrOps} ${m.name}`;
            params.push(s);
            paramsNoLoc.push(s);
            break;
          }
        }
      });

      emit();
      emit(
        wrapFunction(`auto ${name}::clone`, [`Arena* arena`], `${name}*`, ` {`),
      );
      emit(`  auto node = create(arena);`);
      emit();
      members.forEach((m) => {
        switch (m.kind) {
          case "node":
            emit();
            emit(
              wrapIf(
                `  if (${m.name})`,
                `node->${m.name} = ${m.name}->clone(arena);`,
              ),
            );
            emit();
            break;
          case "node-list":
            emit();
            emit(`  if (${m.name}) {`);
            emit(`    auto it = &node->${m.name};`);
            emit(`    for (auto node : ListView{${m.name}}) {`);
            emit(
              wrapList(
                `      *it = make_list_node<${m.type}>(`,
                [`arena`, `node->clone(arena)`],
                `);`,
              ),
            );
            emit(`      it = &(*it)->next;`);
            emit(`    }`);
            emit(`  }`);
            emit();
            break;
          case "token":
            emit(`  node->${m.name} = ${m.name};`);
            break;
          case "token-list":
            throw new Error("not implemented");
          case "attribute": {
            emit(
              wrapInitializer(
                `  node->${m.name}`,
                call("cloneAttribute", `arena`, m.name),
              ),
            );
            break;
          }
        }
      });
      emit();
      emit(`  return node;`);
      emit(`}`);

      emit();
      emit(
        wrapFunction(
          `auto ${name}::create`,
          [`Arena* arena`],
          `${name}*`,
          ` {`,
        ),
      );
      emit(`  auto node = new (arena) ${name}();`);
      emit(`  return node;`);
      emit(`}`);

      if (params.length > 0) {
        emit();
        emit(
          wrapFunction(
            `auto ${name}::create`,
            [`Arena* arena`, ...params],
            `${name}*`,
            ` {`,
          ),
        );
        emit(`  auto node = new (arena) ${name}();`);
        members.forEach((m) => {
          switch (m.kind) {
            case "node":
            case "node-list":
            case "token":
            case "token-list":
            case "attribute": {
              emit(`  node->${m.name} = ${m.name};`);
              break;
            }
          }
        });
        emit(`  return node;`);
        emit(`}`);
      }

      if (paramsNoLoc.length && paramsNoLoc.length != params.length) {
        emit();
        emit(
          wrapFunction(
            `auto ${name}::create`,
            [`Arena* arena`, ...paramsNoLoc],
            `${name}*`,
            ` {`,
          ),
        );
        emit(`  auto node = new (arena) ${name}();`);
        members.forEach((m) => {
          switch (m.kind) {
            case "node":
            case "node-list":
            case "attribute":
              emit(`  node->${m.name} = ${m.name};`);
              break;
            default:
              break;
          } // switch
        });
        emit(`  return node;`);
        emit(`}`);
      }
    });
  });

  const out = `// Generated file by: gen_ast_cc.ts
${cpy_header}
#include <cxx/ast.h>

namespace cxx {

AST::~AST() = default;

${code.join("\n").trimEnd()}

auto to_string(ValueCategory valueCategory) -> std::string_view {
  switch (valueCategory) {
    case ValueCategory::kNone:
      return "none";
    case ValueCategory::kLValue:
      return "lvalue";
    case ValueCategory::kXValue:
      return "xvalue";
    case ValueCategory::kPrValue:
      return "prvalue";
    default:
      cxx_runtime_error("Invalid value category");
  }  // switch
}

auto to_string(ImplicitCastKind implicitCastKind) -> std::string_view {
  switch (implicitCastKind) {
    case ImplicitCastKind::kIdentity:
      return "identity";
    case ImplicitCastKind::kAddressSpaceConversion:
      return "address-space-conversion";
    case ImplicitCastKind::kLValueToRValueConversion:
      return "lvalue-to-rvalue-conversion";
    case ImplicitCastKind::kArrayToPointerConversion:
      return "array-to-pointer-conversion";
    case ImplicitCastKind::kFunctionToPointerConversion:
      return "function-to-pointer-conversion";
    case ImplicitCastKind::kIntegralPromotion:
      return "integral-promotion";
    case ImplicitCastKind::kFloatingPointPromotion:
      return "floating-point-promotion";
    case ImplicitCastKind::kIntegralConversion:
      return "integral-conversion";
    case ImplicitCastKind::kFloatingPointConversion:
      return "floating-point-conversion";
    case ImplicitCastKind::kFloatingIntegralConversion:
      return "floating-integral-conversion";
    case ImplicitCastKind::kPointerConversion:
      return "pointer-conversion";
    case ImplicitCastKind::kPointerToMemberConversion:
      return "pointer-to-member-conversion";
    case ImplicitCastKind::kDerivedToBaseConversion:
      return "derived-to-base-conversion";
    case ImplicitCastKind::kBaseToDerivedConversion:
      return "base-to-derived-conversion";
    case ImplicitCastKind::kBooleanConversion:
      return "boolean-conversion";
    case ImplicitCastKind::kFunctionPointerConversion:
      return "function-pointer-conversion";
    case ImplicitCastKind::kQualificationConversion:
      return "qualification-conversion";
    case ImplicitCastKind::kVectorSplat:
      return "vector-splat";
    case ImplicitCastKind::kVectorConversion:
      return "vector-conversion";
    case ImplicitCastKind::kAtomicToNonAtomic:
      return "atomic-to-non-atomic";
    case ImplicitCastKind::kNonAtomicToAtomic:
      return "non-atomic-to-atomic";
    case ImplicitCastKind::kRealToComplexConversion:
      return "real-to-complex-conversion";
    case ImplicitCastKind::kComplexToRealConversion:
      return "complex-to-real-conversion";
    case ImplicitCastKind::kComplexConversion:
      return "complex-conversion";
    case ImplicitCastKind::kTemporaryMaterializationConversion:
      return "temporary-materialization-conversion";
    case ImplicitCastKind::kUserDefinedConversion:
      return "user-defined-conversion";
    case ImplicitCastKind::kBlockPointerConversion:
      return "block-pointer-conversion";
    default:
      cxx_runtime_error("Invalid implicit cast kind");
  }  // switch
}

}  // namespace cxx
`;

  fs.writeFileSync(output, out);
}
