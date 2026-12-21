# cxx-gen-ast

Source-driven compiler code generation and read-only JavaScript reflection.

`npm run cxx-gen-ast` parses the compiler headers and generates the AST supporting code, the persistence codec, and the TypeScript API.

`npm run cxx-dump-model` prints the semantic model as JSON.

The cxx-gen-ast requires cxx-frontend, it is a bit of a circular dependency, build it with:

```bash
npm ci
npm run build:cxx-frontend
```
