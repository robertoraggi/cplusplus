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

export const LINE_WIDTH = 80;

const fits = (text: string) =>
  text.split("\n").every((line) => line.length <= LINE_WIDTH);

export function cxxWriter() {
  const code: string[] = [];
  const emit = (line = "") => {
    if (line || code.at(-1)) code.push(line);
  };
  return { code, emit };
}

function fill(
  items: string[],
  column: number,
  tail = "",
  limit = LINE_WIDTH,
): string {
  let text = "";
  let width = column;
  items.forEach((item, i) => {
    const last = i === items.length - 1;
    const piece = last ? item : `${item},`;
    const needed = piece.length + (last ? tail.length : 0);
    const previous = items[i - 1];
    const isSplit = item.includes("\n") || previous?.includes("\n");
    if (i > 0 && (isSplit || width + 1 + needed > limit)) {
      text += `\n${" ".repeat(column)}`;
      width = column;
    } else if (i > 0) {
      text += " ";
      ++width;
    }
    text += piece;
    width += piece.length;
  });
  return text + tail;
}

interface Layout {
  text: string;
  cost: number;
}

const COMMA_BREAK = 41;
const CALL_BREAK = 41;
const SINGLE_ARGUMENT_BREAK = 59;
const PARAMETERS_BREAK = 140;
const RETURN_TYPE_BREAK = 40;
const INITIALIZER_BREAK = 22;
const LAMBDA_BREAK = 82;
const NESTING = 20;
const MEMBER_BREAK = 150;
const OVERFLOW = 10000;

const indentOf = (text: string) => text.search(/\S|$/);

const lineBreaks = (text: string) => text.split("\n").length - 1;

const overflow = (text: string) =>
  text
    .split("\n")
    .reduce((sum, line) => sum + Math.max(0, line.length - LINE_WIDTH), 0);

function cheapest(layouts: Layout[]): string {
  return layouts.reduce((best, layout) => {
    const excess = overflow(layout.text) - overflow(best.text);
    return (excess || layout.cost - best.cost) < 0 ? layout : best;
  }).text;
}

function listLayouts(
  head: string,
  items: string[],
  tail: string,
  openCost: number,
): Layout[] {
  const aligned = fill(items, head.length, tail);
  const indent = indentOf(head) + 4;
  const nested = fill(items, indent, tail);
  return [
    { text: head + aligned, cost: lineBreaks(aligned) * COMMA_BREAK },
    {
      text: `${head}\n${" ".repeat(indent)}${nested}`,
      cost: openCost + lineBreaks(nested) * COMMA_BREAK,
    },
  ];
}

export function wrapList(head: string, items: string[], tail: string): string {
  return cheapest(listLayouts(head, items, tail, CALL_BREAK));
}

export function wrapFunction(
  head: string,
  parameters: string[],
  returnType: string,
  tail: string,
): string {
  const open = `${head}(`;
  const result = `-> ${returnType}${tail}`;
  const indent = " ".repeat(indentOf(head) + 4);
  return cheapest([
    ...listLayouts(open, parameters, `) ${result}`, PARAMETERS_BREAK),
    ...listLayouts(open, parameters, `)`, PARAMETERS_BREAK).map((layout) => ({
      text: `${layout.text}\n${indent}${result}`,
      cost: layout.cost + RETURN_TYPE_BREAK,
    })),
  ]);
}

export function wrapVoidFunction(
  head: string,
  parameters: string[],
  tail: string,
): string {
  return cheapest(
    listLayouts(`${head}(`, parameters, `)${tail}`, PARAMETERS_BREAK),
  );
}

export type Expression = string | Call | Member | Lambda;

export interface Call {
  callee: string;
  args: Expression[];
}

export interface Member {
  object: Expression;
  member: string;
}

export interface Statement {
  readonly depth: number;
  flat(): string | undefined;
  layout(indent: string): Layout;
  unwrapped(indent: string): string;
}

export interface Lambda {
  introducer: string;
  body: Statement[];
  suffix: string;
}

export function call(callee: string, ...args: Expression[]): Call {
  return { callee, args };
}

export function member(object: Expression, name: string): Member {
  return { object, member: name };
}

export function lambda(
  introducer: string,
  body: Statement[],
  suffix = "",
): Lambda {
  return { introducer, body, suffix };
}

export function line(text: string): Statement {
  return {
    depth: 0,
    flat: () => text,
    layout: (indent) => ({ text: indent + text, cost: 0 }),
    unwrapped: (indent) => indent + text,
  };
}

export function evaluate(expression: Expression, prefix = ""): Statement {
  return {
    depth: lambdaDepth(expression),
    flat() {
      const text = flatText(expression);
      return text === undefined ? undefined : `${prefix}${text};`;
    },
    layout: (indent) => expressionLayout(indent + prefix, expression, ";"),
    unwrapped: (indent) =>
      `${indent}${prefix}${unwrappedText(expression, indent)};`,
  };
}

export const returns = (expression: Expression): Statement =>
  evaluate(expression, "return ");

export function initialize(target: string, value: Expression): Statement {
  return {
    depth: lambdaDepth(value),
    flat: () => undefined,
    layout: (indent) => initializerLayout(indent + target, value, ";"),
    unwrapped: (indent) =>
      `${indent}${target} = ${unwrappedText(value, indent)};`,
  };
}

export function forEach(element: string, range: Expression): Statement {
  return {
    depth: lambdaDepth(range),
    flat: () => undefined,
    layout(indent) {
      const head = `${indent}for (${element} :`;
      const text = `${head} ${flat(range)})`;
      if (text.length <= LINE_WIDTH) return { text, cost: 0 };
      const column = indent.length + "for (".length;
      return expressionLayout(head + newline(column), range, ")", column);
    },
    unwrapped: (indent) =>
      `${indent}for (${element} : ${unwrappedText(range, indent)})`,
  };
}

export function indented(statement: Statement): Statement {
  return {
    depth: statement.depth,
    flat: () => undefined,
    layout: (indent) => statement.layout(`${indent}    `),
    unwrapped: (indent) => statement.unwrapped(`${indent}  `),
  };
}

function renderStatements(statements: Statement[], indent: string): Layout {
  const layouts = statements.map((statement) => statement.layout(indent));
  return {
    text: layouts.map(({ text }) => text).join("\n"),
    cost: layouts.reduce((sum, { cost }) => sum + cost, 0),
  };
}

const isLambda = (expression: Expression): expression is Lambda =>
  typeof expression === "object" && "body" in expression;

function flatText(expression: Expression): string | undefined {
  if (typeof expression === "string") return expression;
  if ("object" in expression) {
    const object = flatText(expression.object);
    return object === undefined ? undefined : object + expression.member;
  }
  if ("callee" in expression) {
    const args = expression.args.map(flatText);
    if (args.includes(undefined)) return;
    return `${expression.callee}(${args.join(", ")})`;
  }
  const { introducer, body, suffix } = expression;
  const text = body.length === 1 ? body[0]!.flat() : undefined;
  if (text === undefined) return;
  return `${introducer} { ${text} }${suffix}`;
}

function unwrappedText(expression: Expression, indent: string): string {
  const text = flatText(expression);
  if (text !== undefined) return text;
  if (typeof expression === "string") return expression;
  if ("object" in expression)
    return unwrappedText(expression.object, indent) + expression.member;
  if ("callee" in expression) {
    const args = expression.args.map((item) => unwrappedText(item, indent));
    return `${expression.callee}(${args.join(", ")})`;
  }
  const { introducer, body, suffix } = expression;
  return [
    `${introducer} {`,
    ...body.map((statement) => statement.unwrapped(`${indent}  `)),
    `${indent}}${suffix}`,
  ].join("\n");
}

function lambdaDepth(expression: Expression): number {
  if (typeof expression === "string") return 0;
  if ("object" in expression) return lambdaDepth(expression.object);
  if ("callee" in expression)
    return Math.max(0, ...expression.args.map(lambdaDepth));
  return 1 + Math.max(0, ...expression.body.map((item) => item.depth));
}

export function renderUnwrapped(statement: Statement, indent: string): string {
  return [
    `${indent}// clang-format off`,
    statement.unwrapped(indent),
    `${indent}// clang-format on`,
  ].join("\n");
}

export function flat(expression: Expression): string {
  const text = flatText(expression);
  if (text === undefined)
    throw new Error("the expression does not have a single line form");
  return text;
}

const lambdaLayouts = new WeakMap<Lambda, Map<number, Layout>>();

function lambdaLayout(expression: Lambda, column: number): Layout {
  let layouts = lambdaLayouts.get(expression);
  if (!layouts) lambdaLayouts.set(expression, (layouts = new Map()));
  let layout = layouts.get(column);
  if (!layout) {
    const { introducer, body, suffix } = expression;
    const { text, cost } = renderStatements(body, " ".repeat(column + 2));
    layout = {
      text: `${introducer} {\n${text}${newline(column)}}${suffix}`,
      cost: cost + LAMBDA_BREAK,
    };
    layouts.set(column, layout);
  }
  return layout;
}

interface Position {
  column: number;
  indent: number;
  lineIndent: number;
  depth: number;
}

const newline = (column: number) => `\n${" ".repeat(column)}`;

const endColumn = (text: string, column: number) => {
  const start = text.lastIndexOf("\n") + 1;
  return start ? text.length - start : column + text.length;
};

const overflowCost = (width: number) =>
  Math.max(0, width - LINE_WIDTH) * OVERFLOW;

function keepCheapest(layouts: Layout[], column: number): Layout[] {
  const kept = new Map<string, Layout>();
  for (const layout of layouts) {
    const isSplit = layout.text.includes("\n");
    const key = `${endColumn(layout.text, column)} ${isSplit}`;
    const known = kept.get(key);
    if (known && known.cost <= layout.cost) continue;
    kept.delete(key);
    kept.set(key, layout);
  }
  return [...kept.values()];
}

function expressionLayouts(
  expression: Expression,
  position: Position,
  tail: string,
): Layout[] {
  const { column, indent, lineIndent, depth } = position;
  const text = flatText(expression);
  const layouts: Layout[] = [];
  if (text !== undefined) {
    const width = column + text.length + tail.length;
    layouts.push({ text: text + tail, cost: overflowCost(width) });
    if (width <= LINE_WIDTH || typeof expression === "string") return layouts;
  }
  if (typeof expression === "string") return layouts;
  if ("body" in expression) {
    const { text, cost } = lambdaLayout(expression, lineIndent);
    const firstLine = column + text.indexOf("\n");
    const lastLine = endColumn(text, column) + tail.length;
    const overflow = overflowCost(firstLine) + overflowCost(lastLine);
    layouts.push({ text: text + tail, cost: cost + overflow });
    return layouts;
  }
  if ("object" in expression) {
    const object = flat(expression.object);
    const suffix = expression.member + tail;
    layouts.push({
      text: object + newline(column + 4) + suffix,
      cost:
        MEMBER_BREAK +
        NESTING * depth +
        overflowCost(column + object.length) +
        overflowCost(column + 4 + suffix.length),
    });
    return layouts;
  }
  const open = `${expression.callee}(`;
  const start = column + open.length;
  const nested = indent + 4;
  const aligned = { column: start, indent, lineIndent, depth: depth + 1 };
  const broken = {
    column: nested,
    indent: nested,
    lineIndent: nested,
    depth: depth + 1,
  };
  const close = `)${tail}`;
  for (const { text, cost } of argumentLayouts(expression.args, aligned, close))
    layouts.push({ text: open + text, cost });
  const openBreak =
    expression.args.length > 1 ? CALL_BREAK : SINGLE_ARGUMENT_BREAK;
  const breakCost = openBreak + NESTING * depth + overflowCost(start);
  for (const { text, cost } of argumentLayouts(expression.args, broken, close))
    layouts.push({
      text: open + newline(nested) + text,
      cost: cost + breakCost,
    });
  return keepCheapest(layouts, column);
}

function argumentLayouts(
  args: Expression[],
  position: Position,
  tail: string,
): Layout[] {
  const { column, depth } = position;
  if (!args.length) return [{ text: tail, cost: 0 }];
  const commaBreak = COMMA_BREAK + NESTING * (depth - 1);
  let layouts: Layout[] = [{ text: "", cost: 0 }];
  args.forEach((arg, i) => {
    const isLast = i === args.length - 1;
    const end = isLast ? tail : ",";
    const next: Layout[] = [];
    if (i === 0) {
      layouts = expressionLayouts(arg, position, end);
      return;
    }
    const ownLine = { column, indent: column, lineIndent: column, depth };
    const ownLineLayouts = expressionLayouts(arg, ownLine, end);
    for (const previous of layouts) {
      const at = endColumn(previous.text, column) + 1;
      if (previous.text.endsWith(`${flatText(args[i - 1]!)},`)) {
        const sameLine = {
          column: at,
          indent: at,
          lineIndent: isLambda(arg) ? position.lineIndent : column,
          depth,
        };
        for (const { text, cost } of expressionLayouts(arg, sameLine, end))
          if (isLast || !text.includes("\n"))
            next.push({
              text: `${previous.text} ${text}`,
              cost: previous.cost + cost,
            });
      }
      for (const { text, cost } of ownLineLayouts)
        next.push({
          text: previous.text + newline(column) + text,
          cost: previous.cost + cost + commaBreak,
        });
    }
    layouts = keepCheapest(next, column);
  });
  return layouts;
}

const cheapestLayout = (layouts: Layout[]): Layout =>
  layouts.reduce((best, layout) => (layout.cost < best.cost ? layout : best));

function expressionLayout(
  head: string,
  expression: Expression,
  tail: string,
  indent = indentOf(head),
): Layout {
  const column = endColumn(head, 0);
  const position = { column, indent, lineIndent: indent, depth: 0 };
  const layouts = expressionLayouts(expression, position, tail);
  const { text, cost } = cheapestLayout(layouts);
  return { text: head + text, cost };
}

function initializerLayout(
  target: string,
  expression: Expression,
  tail: string,
): Layout {
  const nested = indentOf(target) + 4;
  const head = `${target} =${newline(nested)}`;
  const { text, cost } = expressionLayout(head, expression, tail, nested);
  return cheapestLayout([
    expressionLayout(`${target} = `, expression, tail),
    { text, cost: cost + INITIALIZER_BREAK },
  ]);
}

export function wrapExpression(
  head: string,
  expression: Expression,
  tail = ";",
): string {
  return expressionLayout(head, expression, tail).text;
}

export function wrapInitializer(
  target: string,
  expression: Expression,
  tail = ";",
): string {
  return initializerLayout(target, expression, tail).text;
}

export function wrapDefinition(signature: string, body: string[]): string {
  if (!body.length)
    return fits(`${signature}}`) ? `${signature}}` : `${signature}\n}`;
  const flat = `${signature} ${body[0]!.trim()} }`;
  if (body.length === 1 && !flat.includes("\n") && fits(flat)) return flat;
  return [signature, ...body, `${" ".repeat(indentOf(signature))}}`].join("\n");
}

export function wrapAfter(head: string, rest: string): string {
  const flat = `${head} ${rest}`;
  if (flat.length <= LINE_WIDTH) return flat;
  const indent = indentOf(head);
  return `${head}\n${" ".repeat(indent + 4)}${rest}`;
}

export function wrapIf(condition: string, statement: string): string {
  const flat = `${condition} ${statement}`;
  if (flat.length <= LINE_WIDTH) return flat;
  const indent = indentOf(condition);
  return `${condition}\n${" ".repeat(indent + 2)}${statement}`;
}

function splitLiteral(text: string, column: number, tail: string): string[] {
  const lines = [""];
  const words = text.split(/(?<= )/);
  words.forEach((word, i) => {
    const isLast = i === words.length - 1;
    const needed = JSON.stringify(word).length + (isLast ? tail.length : 0);
    const width = column + JSON.stringify(lines.at(-1)!).length - 2;
    if (width + needed > LINE_WIDTH) lines.push("");
    lines.push(lines.pop()! + word);
  });
  return lines.map((line) => JSON.stringify(line));
}

export function wrapLiteral(text: string, column: number, tail: string) {
  return splitLiteral(text, column, tail).join(`\n${" ".repeat(column)}`);
}

export function wrapString(head: string, text: string, tail: string): string {
  const column = head.length + 1;
  const indent = indentOf(head) + 4;
  const aligned = splitLiteral(text, column, tail);
  const nested = splitLiteral(text, indent, tail);
  return aligned.length <= nested.length
    ? `${head} ${aligned.join(`\n${" ".repeat(column)}`)}${tail}`
    : `${head}\n${" ".repeat(indent)}${wrapLiteral(text, indent, tail)}${tail}`;
}

export function wrapOperands(
  operands: string[],
  operator: string,
  column: number,
) {
  const flat = operands.join(` ${operator} `);
  if (column + flat.length < LINE_WIDTH) return flat;
  const lines = [""];
  operands.forEach((operand, i) => {
    const piece = i < operands.length - 1 ? `${operand} ${operator}` : operand;
    const line = lines.at(-1)!;
    const indent = column + (lines.length > 1 ? 4 : 0);
    if (line && indent + line.length + 1 + piece.length >= LINE_WIDTH)
      lines.push(piece);
    else lines.push([lines.pop(), piece].filter(Boolean).join(" "));
  });
  return lines.join(`\n${" ".repeat(column + 4)}`);
}

export function wrapMacroCall(items: string[]): string {
  const head = "  V(";
  return head + fill(items, head.length, ")", LINE_WIDTH - 2);
}

export function defineMacro(name: string, lines: string[]): string {
  const rows = [
    `#define ${name}`,
    ...lines.flatMap((line) => line.split("\n")),
  ];
  const width = Math.max(...rows.slice(0, -1).map((row) => row.length));
  return rows
    .map((row, i) => (i < rows.length - 1 ? `${row.padEnd(width)} \\` : row))
    .join("\n");
}

interface Columns {
  widths: number[];
  rowCount: number;
}

const MIN_COLUMN_ITEMS = 5;
const MAX_COLUMN_SLACK = 10;

function layoutColumns(
  items: string[],
  count: number,
  closing: number,
): Columns | undefined {
  const widths = new Array<number>(count).fill(0);
  const narrowest = new Array<number>(count).fill(Infinity);
  items.forEach((item, i) => {
    const column = i % count;
    const isInnerLast = i === items.length - 1 && column < count - 1;
    const length = item.length - (isInnerLast ? closing : 0);
    widths[column] = Math.max(widths[column]!, length);
    narrowest[column] = Math.min(narrowest[column]!, length);
  });
  const isRagged = widths
    .slice(0, -1)
    .some((width, i) => width - narrowest[i]! > MAX_COLUMN_SLACK);
  if (isRagged) return;
  return { widths, rowCount: Math.ceil(items.length / count) };
}

function packColumns(
  items: string[],
  column: number,
  closing = 0,
): string[] | undefined {
  const available = LINE_WIDTH - column;
  let best: Columns | undefined;
  const maxCount = Math.min(items.length, Math.floor(LINE_WIDTH / 3));
  for (let count = maxCount; count > 0; --count) {
    const columns = layoutColumns(items, count, closing);
    if (!columns) continue;
    const width = columns.widths.reduce((sum, w) => sum + w + 1, -1);
    if (width > available) continue;
    if (best && columns.rowCount > best.rowCount) break;
    best = columns;
  }
  if (!best) return;
  const { widths } = best;
  const rows: string[] = [];
  for (let i = 0; i < items.length; i += widths.length)
    rows.push(
      items
        .slice(i, i + widths.length)
        .map((item, k) => item.padEnd(widths[k]!))
        .join(" ")
        .trimEnd(),
    );
  return rows;
}

export function tableRows(items: string[]): string[] {
  const rows = items.map((item) => `${item},`);
  const packed =
    items.length >= MIN_COLUMN_ITEMS ? packColumns(rows, 4) : undefined;
  return (packed ?? rows).map((row) => `    ${row}`);
}

export function wrapBraces(
  head: string,
  items: string[],
  tail: string,
): string {
  const flat = `${head}{${items.join(", ")}}${tail}`;
  if (flat.length <= LINE_WIDTH) return flat;
  if (items.length <= MIN_COLUMN_ITEMS)
    return wrapList(`${head}{`, items, `}${tail}`);
  const pieces = items.map((item, i) =>
    i < items.length - 1 ? `${item},` : `${item}}${tail}`,
  );
  const indent = indentOf(head) + 4;
  const layoutAt = (open: string, column: number, cost: number) => {
    const rows = packColumns(pieces, column, tail.length + 1) ?? pieces;
    return {
      text: open + rows.join(`\n${" ".repeat(column)}`),
      cost: cost + (rows.length - 1) * COMMA_BREAK,
    };
  };
  return cheapest([
    layoutAt(`${head}{`, head.length + 1, 0),
    layoutAt(`${head}{\n${" ".repeat(indent)}`, indent, CALL_BREAK),
  ]);
}

export function openTable(
  type: string,
  name: string,
): { opening: string; indent: string } {
  const declaration = `${type} ${name}[] =`;
  if (declaration.length > LINE_WIDTH)
    return { opening: `${type}\n    ${name}[] = {`, indent: " ".repeat(8) };
  if (declaration.length + 2 > LINE_WIDTH)
    return { opening: `${declaration}\n    {`, indent: " ".repeat(8) };
  return { opening: `${declaration} {`, indent: " ".repeat(4) };
}

export function commentedRow(
  wrap: (tail: string) => string,
  comment: string,
): CommentedRow {
  const tail = `  // ${comment}`;
  return { code: wrap(`,${tail}`).slice(0, -tail.length), comment };
}

export interface CommentedRow {
  code: string;
  comment: string;
}

export function alignComments(rows: CommentedRow[]): string[] {
  const lines: string[] = [];
  let group: CommentedRow[] = [];
  let column = 0;
  let limit = LINE_WIDTH;
  const flush = () => {
    for (const { code, comment } of group)
      lines.push(`${code.padEnd(column)}// ${comment}`);
    group = [];
    column = 0;
    limit = LINE_WIDTH;
  };
  for (const { code, comment } of rows) {
    const split = code.lastIndexOf("\n") + 1;
    if (split) {
      flush();
      lines.push(code.slice(0, split - 1));
    }
    const line = code.slice(split);
    const first = line.length + 2;
    const last = Math.max(first, LINE_WIDTH - comment.length - 3);
    if (first > limit || last < column) flush();
    column = Math.max(column, first);
    limit = Math.min(limit, last);
    group.push({ code: line, comment });
  }
  flush();
  return lines;
}
