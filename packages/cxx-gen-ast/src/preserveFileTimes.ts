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

import * as crypto from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";

interface FileState {
  digest: string;
  atime: Date;
  mtime: Date;
}

const SOURCE_EXTENSIONS = new Set([".h", ".cc", ".ts"]);

function digestOf(file: string): string {
  return crypto.createHash("sha1").update(fs.readFileSync(file)).digest("hex");
}

function* sourceFiles(dir: string): Generator<string> {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const file = path.join(dir, entry.name);
    if (entry.isDirectory()) yield* sourceFiles(file);
    else if (SOURCE_EXTENSIONS.has(path.extname(entry.name))) yield file;
  }
}

export function snapshotFileStates(roots: string[]): Map<string, FileState> {
  const states = new Map<string, FileState>();
  for (const root of roots) {
    if (!fs.existsSync(root)) continue;
    for (const file of sourceFiles(root)) {
      const { atime, mtime } = fs.statSync(file);
      states.set(file, { digest: digestOf(file), atime, mtime });
    }
  }
  return states;
}

export function restoreUnchangedFileTimes(states: Map<string, FileState>) {
  for (const [file, state] of states) {
    if (!fs.existsSync(file)) continue;
    if (fs.statSync(file).mtimeMs === state.mtime.getTime()) continue;
    if (digestOf(file) !== state.digest) continue;
    fs.utimesSync(file, state.atime, state.mtime);
  }
}
