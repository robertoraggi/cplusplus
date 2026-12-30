import loadCxx from "cxx-frontend/node";
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { Linker } from "cxx-frontend";
import { LanguageServer } from "cxx-frontend/lsp";

await loadCxx();

const uri = "file:///main.cc";

const source = [
  "struct Widget { int value; void method(); };",
  "void ff() {",
  "  Widget w;",
  "  w.",
  "}",
  "",
].join("\n");

const files = new Map();

const resolvers = {
  exists: (path) => files.has(path),
  readFile: async (path) => files.get(path),
};

async function startServer() {
  const messages = [];

  const server = await LanguageServer.start({
    ...resolvers,
    onMessage: (message) => messages.push(message),
  });

  return { server, messages };
}

function responseOf(messages, id) {
  return messages.find((message) => message.id === id);
}

function notificationsOf(messages, method) {
  return messages.filter((message) => message.method === method);
}

function scheduled() {
  return new Promise((resolve) => setTimeout(resolve, 800));
}

function decodeSemanticTokens(data, legend) {
  const tokens = [];
  let line = 0;
  let character = 0;

  for (let index = 0; index < data.length; index += 5) {
    const deltaLine = data[index];
    line += deltaLine;
    if (deltaLine === 0) character += data[index + 1];
    else character = data[index + 1];

    tokens.push({
      line,
      character,
      length: data[index + 2],
      type: legend.tokenTypes[data[index + 3]],
      declaration: (data[index + 4] & 1) !== 0,
    });
  }

  return tokens;
}

test("LanguageServer completes the header names of #include directives", async () => {
  const headers = new Map([
    ["/include/vector", ""],
    ["/include/variant", ""],
    ["/include/stdio.h", ""],
    ["/include/sys/types.h", ""],
    ["/include/sys/stat.h", ""],
  ]);

  const readDirectory = (path) => {
    const prefix = path.endsWith("/") ? path : `${path}/`;
    const names = new Set();
    for (const file of headers.keys()) {
      if (!file.startsWith(prefix)) continue;
      const [head, ...rest] = file.slice(prefix.length).split("/");
      names.add(rest.length ? `${head}/` : head);
    }
    return [...names];
  };

  const messages = [];
  const server = await LanguageServer.start({
    exists: (path) => headers.has(path),
    readFile: async (path) => headers.get(path),
    readDirectory,
    systemIncludePaths: ["/include"],
    onMessage: (message) => messages.push(message),
  });

  const complete = async (id, text, character, triggerCharacter) => {
    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didOpen",
      params: {
        textDocument: { uri, languageId: "cpp", version: id, text },
      },
    });
    await server.receive({
      jsonrpc: "2.0",
      id,
      method: "textDocument/completion",
      params: {
        textDocument: { uri },
        position: { line: 0, character },
        ...(triggerCharacter && {
          context: { triggerKind: 2, triggerCharacter },
        }),
      },
    });
    return responseOf(messages, id).result;
  };

  try {
    await server.receive({ jsonrpc: "2.0", id: 1, method: "initialize" });

    const vee = await complete(2, "#include <ve", 12);
    assert.deepEqual(vee.map((item) => item.label).sort(), ["vector"]);
    assert.equal(vee[0].kind, 17);
    assert.deepEqual(vee[0].textEdit, {
      newText: "vector>",
      range: {
        start: { line: 0, character: 10 },
        end: { line: 0, character: 12 },
      },
    });

    const everything = await complete(3, "#include <", 10);
    assert.deepEqual(everything.map((item) => item.label).sort(), [
      "stdio.h",
      "sys/",
      "variant",
      "vector",
    ]);
    assert.equal(everything.find((item) => item.label === "sys/").kind, 19);

    const sys = await complete(4, "#include <sys/st>", 16);
    assert.deepEqual(
      sys.map((item) => item.label),
      ["stat.h"],
    );
    assert.equal(sys[0].textEdit.newText, "stat.h");
    assert.equal(sys[0].textEdit.range.start.character, 14);

    const closed = await complete(5, "#include <vector>", 17);
    assert.deepEqual(closed ?? [], []);

    const typedClosing = await complete(
      10,
      "#include <vector>\nint x;\n",
      17,
      ">",
    );
    assert.deepEqual(typedClosing ?? [], []);

    const typedClosingAgain = await complete(
      11,
      "#include <vector>\nint x;\n",
      17,
      ">",
    );
    assert.deepEqual(typedClosingAgain ?? [], []);

    const closedQuote = await complete(6, '#include "vector"', 17);
    assert.deepEqual(closedQuote ?? [], []);

    const opened = await complete(7, '#include "', 10, '"');
    assert.deepEqual(opened.map((item) => item.label).sort(), [
      "include/",
      "stdio.h",
      "sys/",
      "variant",
      "vector",
    ]);

    const comparison = await complete(
      8,
      "bool f(int a, int b) { return a < b; }",
      34,
      "<",
    );
    assert.deepEqual(comparison ?? [], []);

    const text = await complete(9, 'const char* s = "abc";', 17, '"');
    assert.deepEqual(text ?? [], []);
  } finally {
    server.dispose();
  }
});

test("LanguageServer answers initialize, diagnostics and completion", async () => {
  const { server, messages } = await startServer();

  try {
    await server.receive({ jsonrpc: "2.0", id: 1, method: "initialize" });

    const initialize = responseOf(messages, 1);
    assert.ok(initialize, "expected a response to initialize");
    assert.equal(initialize.result.serverInfo.name, "cxx-lsp");
    assert.ok(initialize.result.capabilities.completionProvider);
    assert.ok(initialize.result.capabilities.signatureHelpProvider);

    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didOpen",
      params: {
        textDocument: { uri, languageId: "cpp", version: 0, text: source },
      },
    });

    const [published] = notificationsOf(
      messages,
      "textDocument/publishDiagnostics",
    );

    assert.ok(published, "expected a publishDiagnostics notification");
    assert.equal(published.params.uri, uri);
    assert.ok(published.params.diagnostics.length > 0);
    assert.equal(published.params.diagnostics[0].severity, 1);

    await server.receive({
      jsonrpc: "2.0",
      id: 2,
      method: "textDocument/completion",
      params: {
        textDocument: { uri },
        position: { line: 3, character: 4 },
      },
    });

    const completion = responseOf(messages, 2);
    assert.ok(completion, "expected a response to textDocument/completion");

    const labels = completion.result.map((item) => item.label);
    assert.ok(labels.includes("value"), `expected 'value' in ${labels}`);
    assert.ok(labels.includes("method"), `expected 'method' in ${labels}`);

    const kindOf = (label) =>
      completion.result.find((item) => item.label === label)?.kind;

    assert.equal(kindOf("value"), 5);
    assert.equal(kindOf("method"), 2);
    assert.ok(!labels.includes("Widget"), `unexpected 'Widget' in ${labels}`);

    await server.receive({ jsonrpc: "2.0", id: 3, method: "shutdown" });
    assert.ok(responseOf(messages, 3), "expected a response to shutdown");

    await server.receive({ jsonrpc: "2.0", method: "exit" });
  } finally {
    server.dispose();
  }
});

test("LanguageServer preserves nested aliases per declaration", async () => {
  const { server, messages } = await startServer();
  const text = [
    "using Count = int;",
    "template<class A, class B> struct Pair {};",
    "Pair<Count, int> first;",
    "Pair<int, Count> second;",
    "void apply(void (*fn)(Count));",
  ].join("\n");
  try {
    await server.receive({ jsonrpc: "2.0", id: 1, method: "initialize" });
    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didOpen",
      params: { textDocument: { uri, languageId: "cpp", version: 0, text } },
    });
    for (const [id, line, character, expected] of [
      [2, 2, 17, "Pair<Count, int> first"],
      [3, 3, 17, "Pair<int, Count> second"],
      [4, 4, 5, "void apply(void (*)(Count))"],
    ]) {
      await server.receive({
        jsonrpc: "2.0",
        id,
        method: "textDocument/hover",
        params: { textDocument: { uri }, position: { line, character } },
      });
      assert.equal(
        responseOf(messages, id).result.contents.value,
        "```cpp\n" + expected + "\n```",
      );
    }
  } finally {
    server.dispose();
  }
});

test("LanguageServer provides semantic tokens, hover and document highlights", async () => {
  const { server, messages } = await startServer();
  const text = [
    "struct Widget { Widget* next; int value; };",
    "int read(Widget widget) { int value = 0; return widget.value + value; }",
    "// 😀 note",
    "",
  ].join("\n");

  try {
    await server.receive({ jsonrpc: "2.0", id: 1, method: "initialize" });

    const capabilities = responseOf(messages, 1).result.capabilities;
    assert.equal(capabilities.hoverProvider, true);
    assert.equal(capabilities.documentHighlightProvider, true);
    assert.equal(capabilities.semanticTokensProvider.full, true);
    assert.equal(capabilities.semanticTokensProvider.range, true);

    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didOpen",
      params: {
        textDocument: { uri, languageId: "cpp", version: 0, text },
      },
    });

    await server.receive({
      jsonrpc: "2.0",
      id: 2,
      method: "textDocument/semanticTokens/full",
      params: { textDocument: { uri } },
    });

    const semanticTokens = decodeSemanticTokens(
      responseOf(messages, 2).result.data,
      capabilities.semanticTokensProvider.legend,
    );

    assert.ok(
      semanticTokens.some(
        (token) =>
          token.line === 0 &&
          token.character === 7 &&
          token.type === "class" &&
          token.declaration,
      ),
    );
    assert.ok(
      semanticTokens.some(
        (token) =>
          token.line === 2 &&
          token.character === 0 &&
          token.length === 10 &&
          token.type === "comment",
      ),
    );
    assert.ok(
      semanticTokens.some(
        (token) =>
          token.line === 1 &&
          token.character === 55 &&
          token.type === "property" &&
          !token.declaration,
      ),
    );

    await server.receive({
      jsonrpc: "2.0",
      id: 3,
      method: "textDocument/semanticTokens/range",
      params: {
        textDocument: { uri },
        range: {
          start: { line: 1, character: 57 },
          end: { line: 1, character: 58 },
        },
      },
    });

    assert.deepEqual(
      decodeSemanticTokens(
        responseOf(messages, 3).result.data,
        capabilities.semanticTokensProvider.legend,
      ),
      [
        {
          line: 1,
          character: 55,
          length: 5,
          type: "property",
          declaration: false,
        },
      ],
    );

    await server.receive({
      jsonrpc: "2.0",
      id: 4,
      method: "textDocument/hover",
      params: {
        textDocument: { uri },
        position: { line: 1, character: 57 },
      },
    });

    assert.deepEqual(responseOf(messages, 4).result, {
      contents: { kind: "markdown", value: "```cpp\nint value\n```" },
      range: {
        start: { line: 1, character: 55 },
        end: { line: 1, character: 60 },
      },
    });

    await server.receive({
      jsonrpc: "2.0",
      id: 5,
      method: "textDocument/documentHighlight",
      params: {
        textDocument: { uri },
        position: { line: 1, character: 57 },
      },
    });

    assert.deepEqual(responseOf(messages, 5).result, [
      {
        kind: 1,
        range: {
          start: { line: 0, character: 34 },
          end: { line: 0, character: 39 },
        },
      },
      {
        kind: 1,
        range: {
          start: { line: 1, character: 55 },
          end: { line: 1, character: 60 },
        },
      },
    ]);

    await server.receive({
      jsonrpc: "2.0",
      id: 6,
      method: "textDocument/hover",
      params: {
        textDocument: { uri },
        position: { line: 0, character: 8 },
      },
    });

    assert.deepEqual(responseOf(messages, 6).result, {
      contents: { kind: "markdown", value: "```cpp\nclass Widget\n```" },
      range: {
        start: { line: 0, character: 7 },
        end: { line: 0, character: 13 },
      },
    });

    await server.receive({
      jsonrpc: "2.0",
      id: 7,
      method: "textDocument/documentHighlight",
      params: {
        textDocument: { uri },
        position: { line: 0, character: 8 },
      },
    });

    assert.deepEqual(responseOf(messages, 7).result, [
      {
        kind: 1,
        range: {
          start: { line: 0, character: 7 },
          end: { line: 0, character: 13 },
        },
      },
      {
        kind: 1,
        range: {
          start: { line: 0, character: 16 },
          end: { line: 0, character: 22 },
        },
      },
      {
        kind: 1,
        range: {
          start: { line: 1, character: 9 },
          end: { line: 1, character: 15 },
        },
      },
    ]);

    await server.receive({
      jsonrpc: "2.0",
      id: 8,
      method: "textDocument/semanticTokens/range",
      params: {
        textDocument: { uri },
        range: {
          start: { line: 1, character: 57 },
          end: { line: 1, character: 57 },
        },
      },
    });

    assert.deepEqual(responseOf(messages, 8).result.data, []);

    await server.receive({
      jsonrpc: "2.0",
      id: 9,
      method: "textDocument/documentHighlight",
      params: {
        textDocument: { uri },
        position: { line: 1, character: 24 },
      },
    });

    assert.deepEqual(responseOf(messages, 9).result, []);
  } finally {
    server.dispose();
  }
});

test("LanguageServer completes an unqualified identifier prefix", async () => {
  const headers = new Map([
    ["/inc/stdio.h", "int printf(const char*, ...);\n"],
  ]);
  const messages = [];

  const server = await LanguageServer.start({
    includePaths: ["/inc"],
    exists: (path) => headers.has(path),
    readFile: async (path) => headers.get(path),
    onMessage: (message) => messages.push(message),
  });

  try {
    await server.receive({ jsonrpc: "2.0", id: 1, method: "initialize" });

    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didOpen",
      params: {
        textDocument: {
          uri,
          languageId: "cpp",
          version: 0,
          text: "#include <stdio.h>\nint main() { auto value = pri\n}\n",
        },
      },
    });

    await server.receive({
      jsonrpc: "2.0",
      id: 2,
      method: "textDocument/completion",
      params: {
        textDocument: { uri },
        position: { line: 1, character: 29 },
        context: { triggerKind: 1 },
      },
    });

    const completion = responseOf(messages, 2);
    assert.ok(completion, "expected a response to textDocument/completion");

    const labels = completion.result.map((item) => item.label);
    assert.ok(labels.includes("printf"), `expected 'printf' in ${labels}`);

    const printf = completion.result.find((item) => item.label === "printf");
    assert.deepEqual(printf.textEdit, {
      newText: "printf",
      range: {
        start: { line: 1, character: 26 },
        end: { line: 1, character: 29 },
      },
    });
  } finally {
    server.dispose();
  }
});

test("LanguageServer exposes a message transport", async () => {
  const { server } = await startServer();

  try {
    const transport = server.messageTransport();

    assert.deepEqual(transport.state.value, { state: "open" });

    const received = [];
    transport.setListener((message) => received.push(message));

    await transport.send({ jsonrpc: "2.0", id: 1, method: "initialize" });

    assert.equal(received.length, 1);
    assert.equal(received[0].id, 1);

    const states = [];
    transport.state.onChange((state) => states.push(state));

    server.dispose();

    assert.deepEqual(states, [{ state: "closed", error: undefined }]);
    assert.deepEqual(transport.state.value, {
      state: "closed",
      error: undefined,
    });
  } finally {
    server.dispose();
  }
});

test("LanguageServer rejects non-object messages", async () => {
  const { server } = await startServer();

  try {
    await assert.rejects(() => server.receive(null), TypeError);
    await assert.rejects(() => server.receive([]), TypeError);
  } finally {
    server.dispose();
  }
});

test("LanguageServer emits the generated code", async () => {
  const { server, messages } = await startServer();

  try {
    await server.receive({ jsonrpc: "2.0", id: 1, method: "initialize" });

    const initialize = responseOf(messages, 1);
    assert.deepEqual(initialize.result.capabilities.experimental, {
      cxxEmitCode: true,
    });

    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didOpen",
      params: {
        textDocument: {
          uri,
          languageId: "cpp",
          version: 0,
          text: "int main() { return 42; }\n",
        },
      },
    });

    const expected = {
      cxxir: /^module @/m,
      mlir: /^module @/m,
      llvm: /^target triple = /m,
      asm: /\.functype\s+main/,
    };

    for (const [format, pattern] of Object.entries(expected)) {
      const id = `emit-${format}`;

      await server.receive({
        jsonrpc: "2.0",
        id,
        method: "cxx/emitCode",
        params: { textDocument: { uri }, format, debugInfo: false },
      });

      const response = responseOf(messages, id);
      assert.ok(response, `expected a response for the ${format} format`);
      assert.equal(response.result.format, format);
      assert.match(response.result.text, pattern);
    }

    await server.receive({
      jsonrpc: "2.0",
      id: "emit-debug",
      method: "cxx/emitCode",
      params: { textDocument: { uri }, format: "cxxir", debugInfo: true },
    });

    assert.match(responseOf(messages, "emit-debug").result.text, /\bloc\(/);
  } finally {
    server.dispose();
  }
});

test("cxx/emitCode reuses the parse that produced the diagnostics", async () => {
  const headers = new Map([["/inc/helper.h", "int helper();\n"]]);
  let reads = 0;

  const messages = [];

  const server = await LanguageServer.start({
    includePaths: ["/inc"],
    exists: (path) => headers.has(path),
    readFile: async (path) => {
      reads++;
      return headers.get(path);
    },
    onMessage: (message) => messages.push(message),
  });

  const text = "#include <helper.h>\nint main() { return helper(); }\n";

  try {
    await server.receive({ jsonrpc: "2.0", id: 1, method: "initialize" });

    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didOpen",
      params: {
        textDocument: { uri, languageId: "cpp", version: 0, text },
      },
    });

    const afterDidOpen = reads;
    assert.equal(afterDidOpen, 1);

    await server.receive({
      jsonrpc: "2.0",
      id: 2,
      method: "cxx/emitCode",
      params: { textDocument: { uri }, format: "cxxir" },
    });

    assert.equal(reads, afterDidOpen);

    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didChange",
      params: {
        textDocument: { uri, version: 1 },
        contentChanges: [{ text: `${text}int other() { return 1; }\n` }],
      },
    });

    await scheduled();

    const afterDidChange = reads;
    assert.equal(afterDidChange, 1);

    await server.receive({
      jsonrpc: "2.0",
      id: 3,
      method: "cxx/emitCode",
      params: { textDocument: { uri }, format: "cxxir" },
    });

    assert.equal(reads, afterDidChange);
    assert.match(responseOf(messages, 3).result.text, /other/);

    const published = notificationsOf(
      messages,
      "textDocument/publishDiagnostics",
    );

    assert.deepEqual(
      published.map(({ params }) => params.version),
      [0, 1],
    );
  } finally {
    server.dispose();
  }
});

test("document edits cancel active and queued parser requests", async () => {
  const header = "struct Widget { int value; };\n";
  let readCount = 0;
  let releaseFirstRead;
  let markFirstReadStarted;
  const firstReadStarted = new Promise((resolve) => {
    markFirstReadStarted = resolve;
  });
  const messages = [];
  const traces = [];

  const server = await LanguageServer.start({
    includePaths: ["/inc"],
    exists: (path) => path === "/inc/widget.h",
    readFile: async () => {
      readCount++;

      if (readCount === 1) {
        markFirstReadStarted();
        await new Promise((resolve) => {
          releaseFirstRead = resolve;
        });
      }

      return header;
    },
    onMessage: (message) => messages.push(message),
    onTrace: (message) => traces.push(message),
  });

  const source =
    "#include <widget.h>\nint main() { Widget widget; return widget.value; }\n";

  try {
    await server.receive({ jsonrpc: "2.0", id: 1, method: "initialize" });

    const opening = server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didOpen",
      params: {
        textDocument: { uri, languageId: "cpp", version: 0, text: source },
      },
    });

    await firstReadStarted;

    await server.receive({
      jsonrpc: "2.0",
      id: 2,
      method: "textDocument/completion",
      params: {
        textDocument: { uri },
        position: { line: 1, character: 30 },
      },
    });

    await server.receive({
      jsonrpc: "2.0",
      id: 3,
      method: "cxx/emitCode",
      params: { textDocument: { uri }, format: "cxxir" },
    });

    await server.receive({
      jsonrpc: "2.0",
      id: 4,
      method: "textDocument/signatureHelp",
      params: {
        textDocument: { uri },
        position: { line: 1, character: 30 },
      },
    });

    await server.receive({
      jsonrpc: "2.0",
      method: "$/cancelRequest",
      params: { id: 2 },
    });

    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didChange",
      params: {
        textDocument: { uri, version: 1 },
        contentChanges: [
          { text: `${source}int freshMarker() { return 7; }\n` },
        ],
      },
    });

    releaseFirstRead();
    await opening;
    await scheduled();

    assert.equal(readCount, 2);
    assert.equal(responseOf(messages, 2).result, null);
    assert.equal(responseOf(messages, 3).result, null);
    assert.equal(responseOf(messages, 4).result, null);
    assert.deepEqual(
      notificationsOf(messages, "textDocument/publishDiagnostics").map(
        ({ params }) => params.version,
      ),
      [1],
    );
    assert.ok(
      traces.some((trace) =>
        trace.includes("event=invalidated file=/main.cc version=1 cancelled=3"),
      ),
    );
    assert.ok(
      traces.some((trace) =>
        trace.includes("event=skipped kind=completion file=/main.cc version=0"),
      ),
    );
    assert.ok(
      traces.some((trace) =>
        trace.includes("event=request-cancelled id=2 matched=true"),
      ),
    );
    assert.ok(
      traces.some((trace) =>
        trace.includes("phase=preprocessing file=/main.cc version=0"),
      ),
    );
  } finally {
    releaseFirstRead?.();
    server.dispose();
  }
});

test("LanguageServer ignores the documents it does not speak", async () => {
  const { server, messages } = await startServer();

  try {
    await server.receive({ jsonrpc: "2.0", id: 1, method: "initialize" });

    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didOpen",
      params: {
        textDocument: {
          uri: "file:///main.mlir",
          languageId: "mlir",
          version: 0,
          text: "this is not C++ at all",
        },
      },
    });

    assert.deepEqual(
      notificationsOf(messages, "textDocument/publishDiagnostics"),
      [],
    );
  } finally {
    server.dispose();
  }
});

test("LanguageServer serves an editor session over a message transport", async () => {
  const { server, messages } = await startServer();
  const outputUri = "file:///main.mlir";

  const received = [];
  const transport = server.messageTransport();
  transport.setListener((message) => received.push(message));

  let nextId = 1;

  const request = async (method, params) => {
    const id = nextId++;
    await transport.send({ jsonrpc: "2.0", id, method, params });
    return received.find((message) => message.id === id);
  };

  const notify = (method, params) =>
    transport.send({ jsonrpc: "2.0", method, params });

  try {
    const initialize = await request("initialize", {
      processId: null,
      rootUri: null,
      capabilities: {},
    });

    assert.ok(initialize.result.capabilities.completionProvider);

    await notify("initialized", {});

    await notify("textDocument/didOpen", {
      textDocument: {
        uri,
        languageId: "cpp",
        version: 1,
        text: "struct Widget { int value; void method(); };\nvoid ff() {\n  Widget w;\n\n}\n",
      },
    });

    await notify("textDocument/didOpen", {
      textDocument: {
        uri: outputUri,
        languageId: "mlir",
        version: 1,
        text: "",
      },
    });

    assert.deepEqual(
      notificationsOf(messages, "textDocument/publishDiagnostics").map(
        ({ params }) => params.uri,
      ),
      [uri],
    );

    await notify("textDocument/didChange", {
      textDocument: { uri, version: 2 },
      contentChanges: [
        {
          range: {
            start: { line: 3, character: 0 },
            end: { line: 3, character: 0 },
          },
          rangeLength: 0,
          text: "  w.",
        },
      ],
    });

    await scheduled();

    const completion = await request("textDocument/completion", {
      textDocument: { uri },
      position: { line: 3, character: 4 },
      context: { triggerKind: 2, triggerCharacter: "." },
    });

    const labels = completion.result.map((item) => item.label);
    assert.ok(labels.includes("value"), `expected 'value' in ${labels}`);
    assert.ok(labels.includes("method"), `expected 'method' in ${labels}`);

    const untracked = await request("textDocument/completion", {
      textDocument: { uri: outputUri },
      position: { line: 0, character: 0 },
    });

    assert.equal(untracked.result, null);

    const untrackedCode = await request("cxx/emitCode", {
      textDocument: { uri: outputUri },
      format: "cxxir",
    });

    assert.equal(untrackedCode.result, null);

    await notify("textDocument/didChange", {
      textDocument: { uri, version: 3 },
      contentChanges: [
        {
          range: {
            start: { line: 3, character: 0 },
            end: { line: 3, character: 4 },
          },
          rangeLength: 4,
          text: "  w.method();",
        },
      ],
    });

    await notify("textDocument/didChange", {
      textDocument: { uri, version: 4 },
      contentChanges: [
        {
          range: {
            start: { line: 5, character: 0 },
            end: { line: 5, character: 0 },
          },
          rangeLength: 0,
          text: "int freshMarker() { return 7; }\n",
        },
      ],
    });

    await scheduled();

    const emitted = await request("cxx/emitCode", {
      textDocument: { uri },
      format: "cxxir",
    });

    assert.match(emitted.result.text, /freshMarker/);

    assert.deepEqual(
      notificationsOf(messages, "textDocument/publishDiagnostics").map(
        ({ params }) => params.version,
      ),
      [1, 2, 4],
    );
  } finally {
    server.dispose();
  }
});

test("LanguageServer reuses and replaces include preambles", async () => {
  const headers = new Map([
    ["/inc/one.h", "namespace library { struct One { int member; }; }\n"],
    ["/inc/two.h", "namespace library { struct Two {}; }\n"],
  ]);
  const messages = [];
  const traces = [];
  let reads = 0;
  const server = await LanguageServer.start({
    includePaths: ["/inc"],
    exists: (path) => headers.has(path),
    readFile: async (path) => {
      ++reads;
      return headers.get(path);
    },
    onMessage: (message) => messages.push(message),
    onTrace: (message) => traces.push(message),
  });
  let id = 0;
  async function complete() {
    const requestId = ++id;
    await server.receive({
      jsonrpc: "2.0",
      id: requestId,
      method: "textDocument/completion",
      params: {
        textDocument: { uri },
        position: { line: 1, character: 9 },
      },
    });
    return responseOf(messages, requestId).result.map((item) => item.label);
  }
  try {
    await server.receive({ jsonrpc: "2.0", id: ++id, method: "initialize" });
    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didOpen",
      params: {
        textDocument: {
          uri,
          languageId: "cpp",
          version: 0,
          text: "#include <one.h>\nlibrary::\n",
        },
      },
    });
    assert.ok((await complete()).includes("One"));
    assert.equal(reads, 1);
    assert.ok(traces.some((trace) => trace.includes("preamble event=reused")));
    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didChange",
      params: {
        textDocument: { uri, version: 1 },
        contentChanges: [{ text: "#include <one.h>\nlibrary::\nint other;\n" }],
      },
    });
    assert.ok((await complete()).includes("One"));
    assert.equal(reads, 1);
    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didChange",
      params: {
        textDocument: { uri, version: 2 },
        contentChanges: [{ text: "#include <two.h>\nlibrary::\n" }],
      },
    });
    const labels = await complete();
    assert.ok(labels.includes("Two"));
    assert.ok(!labels.includes("One"));
    assert.equal(reads, 2);
    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didClose",
      params: { textDocument: { uri } },
    });
    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didOpen",
      params: {
        textDocument: {
          uri,
          languageId: "cpp",
          version: 0,
          text: "#include <two.h>\nlibrary::\n",
        },
      },
    });
    assert.ok((await complete()).includes("Two"));
    assert.equal(reads, 3);
  } finally {
    server.dispose();
  }
});

test("LanguageServer invalidates preambles when watched headers change", async () => {
  let header = "namespace library { struct Before {}; }\n";
  const messages = [];
  let reads = 0;
  const server = await LanguageServer.start({
    includePaths: ["/inc"],
    exists: (path) => path === "/inc/header.h",
    readFile: async () => {
      ++reads;
      return header;
    },
    onMessage: (message) => messages.push(message),
  });
  try {
    await server.receive({ jsonrpc: "2.0", id: 0, method: "initialize" });
    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didOpen",
      params: {
        textDocument: {
          uri,
          languageId: "cpp",
          version: 0,
          text: "#include <header.h>\nlibrary::\n",
        },
      },
    });
    header = "namespace library { struct After {}; }\n";
    await server.receive({
      jsonrpc: "2.0",
      method: "workspace/didChangeWatchedFiles",
      params: { changes: [{ uri: "file:///inc/header.h", type: 2 }] },
    });
    await server.receive({
      jsonrpc: "2.0",
      id: 1,
      method: "textDocument/completion",
      params: { textDocument: { uri }, position: { line: 1, character: 9 } },
    });
    const labels = responseOf(messages, 1).result.map((item) => item.label);
    assert.ok(labels.includes("After"));
    assert.ok(!labels.includes("Before"));
    assert.equal(reads, 2);
  } finally {
    server.dispose();
  }
});

test("LanguageServer falls back for preamble diagnostics and non-include directives", async () => {
  for (const prefix of ["#define BEFORE 1\n", ""]) {
    const messages = [];
    let reads = 0;
    const server = await LanguageServer.start({
      includePaths: ["/inc"],
      exists: () => true,
      readFile: async () => {
        ++reads;
        return "#warning header warning\nint value;\n";
      },
      onMessage: (message) => messages.push(message),
    });
    try {
      await server.receive({ jsonrpc: "2.0", id: 0, method: "initialize" });
      await server.receive({
        jsonrpc: "2.0",
        method: "textDocument/didOpen",
        params: {
          textDocument: {
            uri,
            languageId: "cpp",
            version: 0,
            text: `${prefix}#include <header.h>\nint x = value;\n`,
          },
        },
      });
      const diagnostics = notificationsOf(
        messages,
        "textDocument/publishDiagnostics",
      ).at(-1).params.diagnostics;
      assert.ok(
        diagnostics.some((diagnostic) =>
          diagnostic.message.includes("header warning"),
        ),
      );
      assert.ok(reads >= 1);
    } finally {
      server.dispose();
    }
  }
});

test("LanguageServer keeps the preamble when the text after the includes changes", async () => {
  const headers = new Map([
    ["/inc/one.h", "namespace library { struct One { int member; }; }\n"],
  ]);
  const messages = [];
  const traces = [];
  const server = await LanguageServer.start({
    includePaths: ["/inc"],
    exists: (path) => headers.has(path),
    readFile: async (path) => headers.get(path),
    onMessage: (message) => messages.push(message),
    onTrace: (message) => traces.push(message),
  });
  let id = 0;
  let version = 0;
  async function edit(text, line, character) {
    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didChange",
      params: {
        textDocument: { uri, version: ++version },
        contentChanges: [{ text }],
      },
    });
    const requestId = ++id;
    const mark = traces.length;
    await server.receive({
      jsonrpc: "2.0",
      id: requestId,
      method: "textDocument/completion",
      params: { textDocument: { uri }, position: { line, character } },
    });
    return {
      labels: (responseOf(messages, requestId).result ?? []).map(
        (item) => item.label,
      ),
      events: traces
        .slice(mark)
        .filter((trace) => trace.startsWith("preamble event=")),
    };
  }
  try {
    await server.receive({ jsonrpc: "2.0", id: ++id, method: "initialize" });
    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didOpen",
      params: {
        textDocument: {
          uri,
          languageId: "cpp",
          version: 0,
          text: "#include <one.h> // io\n\n\n\nint value;\n",
        },
      },
    });
    for (const [gap, completes] of [
      ["#include <one.h> // io\n\nlibrary::\n\nint value;\n", true],
      ["#include <one.h> // io\n\n\n\nint value;\n", false],
      ["#include <one.h> // input output\n\nlibrary::\n\nint value;\n", true],
      ["#include <one.h>\n\nlibrary::\n\nint value;\n", true],
    ]) {
      const { labels, events } = await edit(gap, 2, 9);
      assert.equal(labels.includes("One"), completes, gap);
      assert.deepEqual(
        events.filter((event) => !event.startsWith("preamble event=reused")),
        [],
        gap,
      );
    }
  } finally {
    server.dispose();
  }
});

const sysroot = new URL(
  "../../../build.em/src/lib/wasi-sysroot",
  import.meta.url,
).pathname;

test(
  "cxx/emitCode links the executable format with the payloads of the linker",
  { skip: existsSync(sysroot) ? false : "the wasi sysroot is not built" },
  async () => {
    const readBinary = async (path) => {
      try {
        return await readFile(path);
      } catch {
        return undefined;
      }
    };

    const linker = await Linker.create({ sysroot, readFile: readBinary });
    const messages = [];
    const server = await LanguageServer.start({
      ...resolvers,
      linker,
      onMessage: (message) => messages.push(message),
    });

    try {
      await server.receive({ jsonrpc: "2.0", id: 1, method: "initialize" });

      const open = (version, text) =>
        server.receive({
          jsonrpc: "2.0",
          method:
            version === 0 ? "textDocument/didOpen" : "textDocument/didChange",
          params:
            version === 0
              ? {
                  textDocument: { uri, languageId: "cpp", version, text },
                }
              : {
                  textDocument: { uri, version },
                  contentChanges: [{ text }],
                },
        });

      const emit = async (id, format = "wasm", mlirPipeline = "") => {
        await server.receive({
          jsonrpc: "2.0",
          id,
          method: "cxx/emitCode",
          params: { textDocument: { uri }, format, mlirPipeline },
        });
        await scheduled();
        return responseOf(messages, id).result;
      };

      await open(
        0,
        'extern "C" int puts(const char*);\nint main() { puts("lsp"); }\n',
      );

      const linked = await emit(2);
      assert.equal(linked.format, "wasm");
      assert.equal(linked.error, undefined);

      const bytes = Buffer.from(linked.text, "base64");
      assert.deepEqual([...bytes.subarray(0, 4)], [0, 0x61, 0x73, 0x6d]);
      assert.ok(WebAssembly.validate(bytes));

      const transformed = await emit(
        "pipeline-executable",
        "wasm",
        "cxx.func(cxx-lift-cf-to-scf),convert-cxx-to-ptr",
      );
      assert.equal(transformed.error, undefined);
      assert.ok(WebAssembly.validate(Buffer.from(transformed.text, "base64")));

      await open(
        1,
        'extern "C" int missing();\nint main() { return missing(); }\n',
      );

      const failed = await emit(3);
      assert.equal(failed.text.length, 0);
      assert.match(failed.error, /undefined symbol: missing/);

      await open(2, "int main() { return undefined_name; }\n");

      const broken = await emit(4);
      assert.equal(broken.text.length, 0);
      assert.equal(broken.error, undefined);
    } finally {
      server.dispose();
      linker.dispose();
    }
  },
);

test("cxx/emitCode selects MLIR pipelines independently on a reused document", async () => {
  const { server, messages } = await startServer();
  try {
    await server.receive({ jsonrpc: "2.0", id: 1, method: "initialize" });
    await server.receive({
      jsonrpc: "2.0",
      method: "textDocument/didOpen",
      params: {
        textDocument: {
          uri,
          languageId: "cpp",
          version: 0,
          text: "int choose(int* p, int n) { if (n > 0) return p[1]; return p[0]; }",
        },
      },
    });
    for (const mlirPipeline of [
      "cxx.func(cxx-lift-cf-to-scf),convert-cxx-to-ptr",
      "cxx.func(cxx-lift-cf-to-scf)",
      "convert-cxx-to-ptr",
      "",
      "canonicalize",
      "unknown-pass",
      "",
    ]) {
      for (const format of ["cxxir", "mlir", "llvm"]) {
        const id = messages.length + "-" + format;
        await server.receive({
          jsonrpc: "2.0",
          id,
          method: "cxx/emitCode",
          params: { textDocument: { uri }, format, mlirPipeline },
        });
        const result = responseOf(messages, id).result;
        assert.equal(result.format, format);
        if (mlirPipeline === "unknown-pass") {
          assert.equal(result.text, "<error running MLIR pipeline>");
          assert.match(
            result.error,
            /unknown-pass.*does not refer to a registered pass/,
          );
        } else if (format === "cxxir") {
          assert.equal(
            /\bscf\./.test(result.text),
            mlirPipeline.includes("scf"),
            result.text,
          );
          assert.equal(
            /\bptr\.load\b/.test(result.text),
            mlirPipeline.includes("ptr"),
            result.text,
          );
        } else {
          assert.match(result.text, /choose/);
          assert.doesNotMatch(result.text, /\b(?:scf\.|ptr\.load)/);
        }
      }
    }
  } finally {
    server.dispose();
  }
});
