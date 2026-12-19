import loadCxx from "cxx-frontend/node";
import assert from "node:assert/strict";
import test from "node:test";
import { Parser, TraceEmitter } from "cxx-frontend";

await loadCxx();

test("address spaces survive the emitter protocol", async () => {
  const text = await trace(`
    using Zero = int __attribute__((address_space(0)));
    using One = int __attribute__((address_space(1)));
    using Two = int __attribute__((address_space(2)));
    One global = 7;
    Two* across(One* p) { return (Two*)p; }
    Zero* zero(int* p) { return (Zero*)p; }
    One& reference(int& value) { return (One&)value; }
    struct Record { int value; };
    using RecordOne = Record __attribute__((address_space(1)));
    One* member(RecordOne* p) { return &p->value; }
  `);
  assert.match(text, /ptr<i32, 1>/);
  assert.match(text, /ptr<i32, 2>/);
  assert.match(text, /ptr<i32, 0>/);
  assert.match(text, /AddressSpace/);
  assert.doesNotMatch(text, /PointerToInt/);
  assert.match(text, /global @global : i32 .*address_space\(1\)/);
  checkWellFormed(text);
});

test("class pointer address spaces survive the JavaScript emitter", async () => {
  const text = await trace(`
    namespace std { class type_info; }
    struct Base { int value; virtual int read() const { return value; } };
    struct Derived : virtual Base {};
    using BaseOne = Base __attribute__((address_space(1)));
    using DerivedOne = Derived __attribute__((address_space(1)));
    BaseOne* base(DerivedOne* value) { return value; }
    DerivedOne* derived(BaseOne* value) {
      return dynamic_cast<DerivedOne*>(value);
    }
    const std::type_info& info(BaseOne* value) { return typeid(*value); }
    int& data(DerivedOne* value, int Base::* member) { return value->*member; }
    BaseOne* null_pointer() { return nullptr; }
  `);
  assert.match(text, /ptr<ptr<i8>, 1>/);
  assert.match(text, /AddressSpace/);
  assert.match(text, /__dynamic_cast/);
  checkWellFormed(text);
});

async function trace(
  source,
  { path = "trace.cc", debugInfo = true, emitter = new TraceEmitter() } = {},
) {
  const parser = await Parser.parse({ path, source, debugInfo });
  try {
    const errors = parser.diagnostics.filter(
      (d) => d.severity === "error" || d.severity === "fatal",
    );
    assert.deepEqual(errors, [], "the source must compile cleanly");
    parser.emitWith(emitter);
    return emitter.trace;
  } finally {
    parser.dispose();
  }
}

function checkWellFormed(text) {
  const defined = new Set();
  const blocks = new Set();
  const branched = new Set();

  for (const line of text.split("\n")) {
    const block = line.match(/^\^bb(\d+)(?:\(([^)]*)\))?:/);
    if (block) {
      blocks.add(block[1]);
      for (const [, parameter] of (block[2] ?? "").matchAll(/%(\d+)/g))
        defined.add(parameter);
      continue;
    }

    const [, result, rest] = line.match(/^\s*%(\d+) = (.*)$/) ?? [
      undefined,
      undefined,
      line,
    ];

    for (const [, used] of rest.matchAll(/%(\d+)/g))
      assert.ok(
        defined.has(used),
        `%${used} is used before it is defined:\n${line}`,
      );

    for (const [, target] of rest.matchAll(/\^bb(\d+)/g)) branched.add(target);

    if (result) defined.add(result);
  }

  for (const target of branched)
    assert.ok(
      blocks.has(target),
      `^bb${target} is branched to but never opened`,
    );

  return { defined, blocks };
}

test("a function body reaches the emitter as a value trace", async () => {
  const text = await trace(`
int add(int a, int b) { return a + b; }
`);

  checkWellFormed(text);

  assert.match(text, /^module "trace\.cc"/m);
  assert.match(text, /func @_Z3addii : \(i32, i32\) -> \(i32\) External/);
  assert.match(text, /AddSignedInt %\d+, %\d+ : i32/);
  assert.match(text, /^\s*return %\d+$/m);
  assert.match(text, /^endmodule$/m);
});

test("weak base-object structors carry their comdat", async () => {
  const text = await trace(`
template <class T>
struct S {
  S() {}
  ~S() {}
};
template struct S<int>;
`);

  assert.match(text, /func @_ZN1SIiEC2Ev : .* WeakODR .*comdat "_ZN1SIiEC5Ev"/);
  assert.match(text, /func @_ZN1SIiED2Ev : .* WeakODR .*comdat "_ZN1SIiED5Ev"/);
  assert.match(text, /func @_ZN1SIiEC1Ev : .* WeakODR aliasee @_ZN1SIiEC2Ev/);
});

test("the module header carries a frontend-defined data layout", () => {
  const trace = new TraceEmitter();
  trace.beginModule({
    name: "kernel.cc",
    sourceFile: "kernel.cc",
    targetTriple: "spirv32-unknown-unknown",
    dataLayout: "e-p:32:32-i64:64-n8:16:32:64-G1",
    debugCompilationDirectory: "",
    framePointer: "none",
    picLevel: 0,
    pieLevel: 0,
  });
  assert.match(
    trace.trace,
    /^module "kernel\.cc" source "kernel\.cc" triple "spirv32-unknown-unknown" layout "e-p:32:32-i64:64-n8:16:32:64-G1"$/m,
  );
});

test("the module header carries the position independence levels", () => {
  const info = {
    name: "module.cc",
    sourceFile: "module.cc",
    targetTriple: "x86_64-unknown-linux-gnu",
    dataLayout: "",
    debugCompilationDirectory: "",
    framePointer: "none",
    picLevel: 2,
    pieLevel: 2,
  };

  const position = new TraceEmitter();
  position.beginModule(info);
  assert.match(
    position.trace,
    /^module "module\.cc" source "module\.cc" triple "x86_64-unknown-linux-gnu" pic 2 pie 2$/m,
  );

  const plain = new TraceEmitter();
  plain.beginModule({ ...info, picLevel: 0, pieLevel: 0 });
  assert.doesNotMatch(plain.trace, /\bpic\b|\bpie\b/);
});

test("function and call traces preserve ABI attributes", () => {
  const emitter = new TraceEmitter();
  const scalar = emitter.integerType(1);
  const pointer = emitter.pointerType(scalar);
  const plain = { kind: "Default", indirectType: 0, alignment: 0 };
  const extension = { ...plain, kind: "ZeroExtend" };
  const parameters = [
    { kind: "StructReturn", indirectType: scalar, alignment: 8 },
    { kind: "ByValue", indirectType: scalar, alignment: 16 },
    plain,
    extension,
  ];
  const info = {
    name: "attributes",
    type: emitter.functionType([pointer, pointer, scalar, scalar], [], false),
    linkage: "External",
    visibility: "Default",
    inlineKind: "Default",
    aliasee: "",
    importModule: "",
    importName: "",
    exportName: "",
    isUsed: false,
    parameters,
    resultAbi: plain,
  };
  emitter.declareFunction(0, info);
  const value = emitter.constant(0, scalar, {
    kind: "Integer",
    type: scalar,
    integer: 0n,
    floating: 0,
    bytes: new Uint8Array(),
    elements: [],
  });
  const address = emitter.allocate(0, pointer, value, 16);
  emitter.call(0, {
    kind: "Direct",
    callee: info.name,
    indirectCallee: 0,
    arguments: [address, address, value, value],
    results: [],
    parameters,
    resultAbi: plain,
    variadicCalleeType: 0,
  });
  const attributes =
    /args_abi\(sret\(i1\) align\(8\), byval\(i1\) align\(16\), default, zeroext\)/;
  assert.match(
    emitter.trace
      .split("\n")
      .find((line) => line.startsWith("func @attributes")),
    attributes,
  );

  emitter.declareFunction(0, {
    ...info,
    name: "boolean",
    type: emitter.functionType([scalar], [scalar], false),
    parameters: [extension],
    resultAbi: extension,
  });
  emitter.call(0, {
    kind: "Direct",
    callee: "boolean",
    indirectCallee: 0,
    arguments: [value],
    results: [scalar],
    parameters: [extension],
    resultAbi: extension,
    variadicCalleeType: 0,
  });
  const booleanAttributes = /args_abi\(zeroext\) result_abi\(zeroext\)/;
  assert.match(
    emitter.trace.split("\n").find((line) => line.startsWith("func @boolean")),
    booleanAttributes,
  );
  assert.match(
    emitter.trace.split("\n").find((line) => line.includes("call @boolean")),
    booleanAttributes,
  );
  checkWellFormed(emitter.trace);
  assert.match(
    emitter.trace.split("\n").find((line) => line.includes("call @attributes")),
    attributes,
  );

  const defaults = new TraceEmitter();
  defaults.declareFunction(0, { ...info, parameters: [], resultAbi: plain });
  assert.doesNotMatch(defaults.trace, /args_abi|result_abi/);
});

test("the wasm binding supplies result ABI descriptors", async () => {
  class CaptureEmitter extends TraceEmitter {
    functions = [];
    calls = [];
    declareFunction(loc, info) {
      this.functions.push(info);
      return super.declareFunction(loc, info);
    }
    call(loc, info) {
      this.calls.push(info);
      return super.call(loc, info);
    }
  }
  const emitter = new CaptureEmitter();
  await trace("int callee(); int caller() { return callee(); }", { emitter });
  for (const info of [...emitter.functions, ...emitter.calls])
    assert.deepEqual(info.resultAbi, {
      kind: "Default",
      indirectType: 0,
      alignment: 0,
    });
  assert.ok(emitter.functions.length >= 2);
  assert.ok(emitter.calls.length >= 1);
});

test("only signed arithmetic in a promoted type carries undefined overflow", async () => {
  const cases = [
    ["int f(int a, int b) { return a + b; }", /AddSignedInt/],
    ["long f(long a, long b) { return a - b; }", /SubSignedInt/],
    ["int f(int a, int b) { return a * b; }", /MulSignedInt/],
    ["int f(int a) { return -a; }", /SubSignedInt/],
    ["int f(int a) { return ++a; }", /AddSignedInt/],
    ["int f(int a) { return a--; }", /AddSignedInt/],
    ["int f(int& a, int b) { return a += b; }", /AddSignedInt/],
    [
      "unsigned f(unsigned a, unsigned b) { return a + b; }",
      /AddInt/,
      /(Add|Sub|Mul)SignedInt/,
    ],
    [
      "unsigned long f(unsigned long a) { a++; return a; }",
      /AddInt/,
      /(Add|Sub|Mul)SignedInt/,
    ],
    [
      "int f(int& a, unsigned b) { return a += b; }",
      /AddInt/,
      /(Add|Sub|Mul)SignedInt/,
    ],
    ["short f(short a, short b) { return a + b; }", /AddSignedInt/],
    ["void f(short& a) { a++; }", /AddInt/, /(Add|Sub|Mul)SignedInt/],
    ["void f(char& a) { ++a; }", /AddInt/, /(Add|Sub|Mul)SignedInt/],
  ];

  for (const [source, expected, forbidden] of cases) {
    const text = await trace(source);
    checkWellFormed(text);
    assert.match(text, expected, source);
    if (forbidden) assert.doesNotMatch(text, forbidden, source);
  }
});

test("volatile accesses cross the emitter protocol", async () => {
  const text = await trace(`
    struct Bits { volatile int field : 3; int plain : 3; };
    int read(volatile int* p) { return *p; }
    void write(volatile int& r, int v) { r = v; }
    void set(Bits& b) { b.field = 1; b.plain = 2; }
    int plain(int* p) { return *p; }
  `);
  checkWellFormed(text);
  assert.match(text, /= load %\d+ align 4 volatile : i32/);
  assert.match(text, /store %\d+ -> %\d+ align 4 volatile\n/);
  assert.match(text, /bits \[\d+, 3\] volatile/);
  assert.match(text, /store %\d+ -> %\d+ align \d+ bits \[\d+, 3\]\n/);
  const plain = text.slice(text.indexOf("func @_Z5plainPi"));
  assert.doesNotMatch(plain, / volatile/);
});

test("atomic operations cross the emitter protocol", async () => {
  const text = await trace(`
    int load(volatile int* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
    int add(int* p) { return __atomic_add_fetch(p, 2, __ATOMIC_RELAXED); }
    bool swap(int* p, int* e) {
      return __atomic_compare_exchange_n(p, e, 3, true, __ATOMIC_RELEASE,
                                         __ATOMIC_RELAXED);
    }
    void fence() { __atomic_signal_fence(__ATOMIC_SEQ_CST); }
  `);
  checkWellFormed(text);
  assert.match(text, /= atomic\.load %\d+ Acquire System volatile : i32/);
  assert.match(text, /= atomic\.Add %\d+ -> %\d+ Relaxed System : i32/);
  assert.match(
    text,
    /= atomic\.cmpxchg %\d+, %\d+, %\d+ Release Relaxed System weak : i32/,
  );
  assert.match(
    text,
    /fence SequentiallyConsistent Invocation storage, workgroup/,
  );
});

test("inline attributes reach the emitter", async () => {
  const text = await trace(`
__attribute__((noinline)) int kept(int a) { return a + 1; }
__attribute__((always_inline)) inline int forced(int a) { return a + 2; }
inline int hinted(int a) { return a + 3; }
int plain(int a) { return a + 4; }
int entry(int a) { return kept(a) + forced(a) + hinted(a) + plain(a); }
`);

  checkWellFormed(text);

  assert.match(text, /func @_Z4kepti : \(i32\) -> \(i32\) External noinline$/m);
  assert.match(text, /func @_Z6forcedi : .* alwaysinline$/m);
  assert.match(text, /func @_Z6hintedi : .* inlinehint$/m);
  assert.match(text, /func @_Z5plaini : \(i32\) -> \(i32\) External$/m);
});

test("control flow produces blocks that are opened before they are entered", async () => {
  const text = await trace(`
int clamp(int x) {
  if (x < 0) return 0;
  while (x > 100) x = x - 1;
  return x;
}
`);

  const { blocks } = checkWellFormed(text);

  assert.ok(blocks.size >= 4, `expected several blocks, got ${blocks.size}`);
  assert.match(text, /cond_br %\d+, \^bb\d+, \^bb\d+/);
  assert.match(text, /icmp\.Signed\w+ %\d+, %\d+ : i1/);
});

test("a switch reaches the emitter with its case values", async () => {
  const text = await trace(`
int pick(int x) {
  switch (x) {
    case 1: return 10;
    case 7: return 70;
    default: return 0;
  }
}
`);

  checkWellFormed(text);
  assert.match(text, /switch %\d+, default \^bb\d+ \[1: \^bb\d+, 7: \^bb\d+\]/);
});

test("calls, globals and member access reach the emitter", async () => {
  const text = await trace(`
struct Point { int x; int y; };

int counter;

int sum(Point p) { return p.x + p.y; }

int use() {
  Point p{1, 2};
  counter = sum(p);
  return counter;
}
`);

  checkWellFormed(text);

  assert.match(text, /global @counter : i32/);
  assert.match(text, /member %\d+\.\d+ : ptr<i32>/);
  assert.match(
    text,
    /call @_Z3sum5Point\(%\d+\) args_abi\(byval\(!Point\) align\(4\)\) : i32/,
  );
  assert.match(text, /addressof @counter : ptr<i32>/);
});

test("global traces distinguish thread-local storage", () => {
  const emitter = new TraceEmitter();
  const info = {
    name: "plain",
    type: emitter.integerType(32),
    linkage: "Internal",
    visibility: "Default",
    isConstant: false,
    alignment: 4,
    initializer: {
      kind: "Zero",
      type: 0,
      integer: 0n,
      floating: 0,
      bytes: new Uint8Array(),
      elements: [],
    },
    unknownLocation: false,
    isUsed: false,
    isThreadLocal: false,
  };
  emitter.declareGlobal(0, info);
  emitter.declareGlobal(0, { ...info, name: "local", isThreadLocal: true });
  assert.match(emitter.trace, /^global @plain : i32 Internal = /m);
  assert.match(emitter.trace, /^global @local : i32 Internal thread_local = /m);
});

test("thread-local objects and initialization guards cross the emitter protocol", async () => {
  class CaptureGlobals extends TraceEmitter {
    globals = [];
    declareGlobal(loc, info) {
      this.globals.push(info);
      return super.declareGlobal(loc, info);
    }
  }
  const emitter = new CaptureGlobals();
  const text = await trace(
    `
thread_local int counter;
int initialize() { return 7; }
int& depth() {
  thread_local int value = initialize();
  return value;
}
int use() { return ++counter + ++depth(); }
`,
    { emitter },
  );
  checkWellFormed(text);
  for (const name of ["counter", "_ZZ5depthvE5value", "_ZGVZ5depthvE5value"]) {
    const global = emitter.globals.find((info) => info.name === name);
    assert.ok(global, `missing global ${name}`);
    assert.equal(global.isThreadLocal, true);
  }
  assert.match(
    text,
    /global @_ZGVZ5depthvE5value : i8 Internal thread_local = /,
  );
  assert.match(
    text,
    /global @_ZZ5depthvE5value : i32 Internal thread_local = /,
  );
});

test("same-named local statics have distinct initialization guards", async () => {
  const text = await trace(`
int initialize(int n) { return n; }
int select(int branch) {
  if (branch) { static int value = initialize(1); return value; }
  static int value = initialize(2);
  return value;
}
`);
  checkWellFormed(text);
  assert.match(text, /global @_ZZ6selectiE5value : i32 Internal = /);
  assert.match(text, /global @_ZZ6selectiE5value_0 : i32 Internal = /);
  assert.match(text, /global @_ZGVZ6selectiE5value : i8 Internal = /);
  assert.match(text, /global @_ZGVZ6selectiE5value_0 : i8 Internal = /);
});

test("thread-local object destructors are registered for thread exit", async () => {
  const text = await trace(`
int destroyed;
struct Object { ~Object() { ++destroyed; } };
Object& object() { thread_local Object value; return value; }
`);
  checkWellFormed(text);
  assert.match(text, /call @__cxa_thread_atexit\(/);
  assert.doesNotMatch(text, /call @__cxa_atexit\(/);
});

test("floating point and casts keep their result types", async () => {
  const text = await trace(`
double scale(int n) { return n * 1.5; }
`);

  checkWellFormed(text);
  assert.match(text, /SignedIntToFloat %\d+ : f64/);
  assert.match(text, /MulFloat %\d+, %\d+ : f64/);
});

test("the wasm import and export attributes reach the emitter", async () => {
  const text = await trace(`
extern "C" __attribute__((import_module("host")))
__attribute__((import_name("host_add"))) int imported_add(int, int);

extern "C" __attribute__((export_name("add"))) int exported_add(int a, int b) {
  return imported_add(a, b);
}

[[gnu::used]] static int kept = 7;

int anchor() { return kept; }
`);

  checkWellFormed(text);

  assert.match(
    text,
    /func @imported_add : \(i32, i32\) -> \(i32\) External import_module "host" import_name "host_add"$/m,
  );
  assert.match(
    text,
    /func @exported_add : \(i32, i32\) -> \(i32\) External export_name "add" used$/m,
  );
  assert.match(text, /global @_ZL4kept : i32 Internal used = /);
});

test("the trace is stable across runs", async () => {
  const source = `
int fib(int n) {
  if (n < 2) return n;
  return fib(n - 1) + fib(n - 2);
}
`;

  assert.equal(await trace(source), await trace(source));
});

test("value and block handles are released at the end of each function", async () => {
  const parser = await Parser.parse({
    path: "scopes.cc",
    source: `
int a(int x) { int t = x + 1; return t + x; }
int b(int x) { int t = x + 2; return t + x; }
int c(int x) { int t = x + 3; return t + x; }
`,
  });

  try {
    const emitter = new TraceEmitter();
    parser.emitWith(emitter);

    const { values, blocks } = emitter.liveHandles;
    assert.equal(values, 0, "every value handle should have been released");
    assert.equal(blocks, 0, "every block handle should have been released");

    const defined = (emitter.trace.match(/^\s*%\d+ = /gm) ?? []).length;
    assert.ok(defined > 20, `expected a real trace, got ${defined} values`);
  } finally {
    parser.dispose();
  }
});

test("nothing is emitted for a translation unit with errors", async () => {
  const parser = await Parser.parse({
    path: "broken.cc",
    source: "int f() { return undeclared_name; }\n",
  });

  try {
    const emitter = new TraceEmitter();
    parser.emitWith(emitter);
    assert.equal(emitter.trace, "");
  } finally {
    parser.dispose();
  }
});

test("debug metadata crosses the WASM boundary as typed objects and handles", async () => {
  const emitter = new TraceEmitter();
  const text = await trace(
    `
struct Node {
  Node* next;
  const volatile int* value;
  int data[3];
  int method(int arg) { return data[0] + arg; }
};
enum class Choice : unsigned { one, two };
int inspect(Node* node, Choice choice, int Node::* member) {
  int result = node->method(2);
  { int nested = node->data[1]; result += nested; }
  return result + (choice == Choice::one) + node->*member;
}
`,
    { path: "debug.cc", emitter },
  );
  checkWellFormed(text);
  const types = [...emitter.debug.types.values()];
  const scopes = [...emitter.debug.scopes.values()];
  const variables = [...emitter.debug.variables.values()];
  const unit = scopes.find((record) => record.kind === "CompileUnit");
  assert.deepEqual(unit.info, {
    file: "debug.cc",
    directory: "",
    isCxx: true,
    appleNameTable: false,
  });
  const node = types.find(
    (record) =>
      record.kind === "Composite" &&
      record.info.name === "Node" &&
      record.info.elements.length,
  );
  assert.equal(node.info.kind, "Structure");
  assert.equal(node.info.sizeInBits, 160);
  assert.equal(node.info.alignInBits, 32);
  assert.deepEqual(node.info.location, {
    file: "debug.cc",
    line: 2,
    column: 8,
  });
  const members = node.info.elements.map((ref) => emitter.debug.types.get(ref));
  assert.deepEqual(
    members.map((record) => record.info.name),
    ["next", "value", "data"],
  );
  assert.deepEqual(
    members.map((record) => record.info.offsetInBits),
    [0, 32, 64],
  );
  const array = types.find((record) => record.kind === "Array");
  assert.equal(array.info.count, 3);
  assert.equal(array.info.countBitWidth, 32);
  assert.equal(array.info.sizeInBits, 96);
  assert.ok(
    types.some(
      (record) => record.kind === "Derived" && record.info.kind === "Const",
    ),
  );
  assert.ok(
    types.some(
      (record) => record.kind === "Derived" && record.info.kind === "Volatile",
    ),
  );
  const choice = types.find(
    (record) => record.kind === "Composite" && record.info.name === "Choice",
  );
  assert.equal(choice.info.kind, "Enumeration");
  assert.equal(choice.info.isScopedEnum, true);
  const memberPointer = types.find(
    (record) =>
      record.kind === "Derived" && record.info.kind === "MemberPointer",
  );
  assert.equal(
    emitter.debug.types.get(memberPointer.info.classType).info.name,
    "Node",
  );
  const method = scopes.find(
    (record) => record.kind === "Function" && record.info.name === "method",
  );
  assert.equal(emitter.debug.scopes.get(method.info.scope).kind, "Type");
  assert.equal(emitter.debug.types.get(method.info.type).info.types.length, 3);
  assert.ok(method.info.loc > 0);
  const objectParameter = variables.find((info) => info.name === "this");
  assert.equal(objectParameter.isObjectParameter, true);
  assert.equal(objectParameter.argument, 1);
  assert.equal(
    emitter.debug.scopes.get(objectParameter.scope).info.name,
    "method",
  );
  const arg = variables.find((info) => info.name === "arg");
  assert.equal(arg.argument, 2);
  const nested = variables.find((info) => info.name === "nested");
  const block = emitter.debug.scopes.get(nested.scope);
  assert.equal(block.kind, "Block");
  assert.equal(block.info.location.line, 11);
  assert.equal(
    emitter.debug.scopes.get(block.info.parent).info.name,
    "inspect",
  );
});

test("debug emission respects the parser debugInfo option", async () => {
  const emitter = new TraceEmitter();
  const text = await trace("int f(int value) { return value; }", {
    debugInfo: false,
    emitter,
  });
  assert.equal(emitter.debug.types.size, 0);
  assert.equal(emitter.debug.scopes.size, 0);
  assert.equal(emitter.debug.variables.size, 0);
  assert.doesNotMatch(text, /debug[.]/);
});

test("delegates can omit the optional debug emitter", async () => {
  const emitter = new TraceEmitter();
  const delegate = new Proxy(emitter, {
    get(target, property) {
      if (property === "debug") return undefined;
      const value = Reflect.get(target, property, target);
      return typeof value === "function" ? value.bind(target) : value;
    },
  });
  const text = await trace("int f(int value) { return value; }", {
    emitter: delegate,
  });
  checkWellFormed(text);
  assert.match(text, /func @_Z1fi/);
  assert.equal(emitter.debug.scopes.size, 0);
});

test("switch constants cross the generated delegate boundary as exact bigint values", async () => {
  class SwitchTrace extends TraceEmitter {
    caseValues = [];
    switchBranch(loc, flag, defaultDest, values, destinations) {
      this.caseValues.push(...values);
      super.switchBranch(loc, flag, defaultDest, values, destinations);
    }
  }
  const emitter = new SwitchTrace();
  const text = await trace(
    `
int classify(unsigned long long value) {
  switch (value) {
    case 9007199254740993ULL: return 1;
    case 18446744073709551615ULL: return 2;
    default: return 0;
  }
}
`,
    { emitter },
  );
  assert.deepEqual(emitter.caseValues, [9007199254740993n, -1n]);
  assert.match(text, /9007199254740993: \^bb\d+/);
});

test("half constant initializers preserve NaN payload bits", async () => {
  const text = await trace(`
    __fp16 payload = __builtin_bit_cast(__fp16, (unsigned short)0x7e55);
    __fp16 negative_zero = __builtin_bit_cast(__fp16, (unsigned short)0x8000);
  `);
  assert.match(text, /float_bits\(0x7e55\)/);
  assert.match(text, /float_bits\(0x8000\)/);
});
