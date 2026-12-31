// Writes THIRD-PARTY-LICENSES.txt: the licences of the Rust crates compiled into this package's native modules.
//
//   node tools/third-party.js            write the file
//   node tools/third-party.js --check    fail if the file is not what would be written (make check runs this)
//
// A native module holds the code of every crate this one depends on: tenslib, tensserve, the libraries under them,
// napi-rs and the crates those use. Their licences (MIT, Apache-2.0, ISC, the BSD licences, Zlib, Unicode's, and
// CDLA-Permissive-2.0 for the web's root certificates that the downloads check against: all of which let the code and
// data be passed on) ask that their notices go with copies, compiled ones included, so the package carries this
// file. (tenslib-python's tools/third_party.py does the same for the wheels.)
//
// Which crates: those `cargo metadata` reaches from this one through normal dependencies, for any platform. Build
// dependencies and procedural macros are left out, since they run while compiling and leave no code in the module.
// Of a crate under a choice of licences the MIT text is taken where it has one (it names the copyright holders, and
// is short), and a NOTICE file is added where a crate has one.
"use strict"

const { execFileSync } = require("node:child_process")
const fs = require("node:fs")
const path = require("node:path")

const ROOT = path.resolve(__dirname, "..")
const OUT = path.join(ROOT, "THIRD-PARTY-LICENSES.txt")
// The licence file of a crate, most wanted first.
const NAMES = ["LICENSE-MIT", "LICENSE-MIT.md", "LICENSE-MIT.txt", "LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING"]
const NOTICES = ["NOTICE", "NOTICE.md", "NOTICE.txt"]
// Crates published without a licence file, whose repository holds the one that applies: its text, by repository.
// Any other crate without one stops the script, so that nothing goes out unlicensed by mistake.
const REPOSITORY_LICENCES = {
  // napi-rs's LICENSE (its crates are MIT; fetched from the repository's main branch on 2026-12-12).
  "https://github.com/napi-rs/napi-rs": `MIT License

Copyright (c) 2020-present LongYinan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

MIT License

Copyright (c) 2018 GitHub

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.`,
  // objc2's LICENSE-MIT.txt, for block2 and the objc2 crates of the Apple GPU module (each MIT, or MIT among others; from its main
  // branch, 2026-12-19).
  "https://github.com/madsmtm/objc2": `Copyright 2026 Mads Marquart

Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.`,
  // windows-rs's license-mit (the crates are MIT OR Apache-2.0; the MIT text is the one taken, as elsewhere here).
  "https://github.com/microsoft/windows-rs": `MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.`,
}

function linkedCrates() {
  const meta = JSON.parse(
    execFileSync("cargo", ["metadata", "--format-version", "1", "--locked", "--all-features"], { cwd: ROOT, encoding: "utf8", maxBuffer: 1 << 28 }),
  )
  const packages = new Map(meta.packages.map((p) => [p.id, p]))
  const nodes = new Map(meta.resolve.nodes.map((n) => [n.id, n]))
  const root = meta.resolve.root
  const seen = new Set()
  const todo = [root]
  while (todo.length) {
    const id = todo.pop()
    if (seen.has(id)) continue
    seen.add(id)
    for (const dep of nodes.get(id).deps) {
      const normal = dep.dep_kinds.some((k) => k.kind === null)
      const macro = packages.get(dep.pkg).targets.some((t) => t.kind.includes("proc-macro"))
      if (normal && !macro) todo.push(dep.pkg)
    }
  }
  seen.delete(root)
  return [...seen].map((id) => packages.get(id)).sort((a, b) => (a.name + "\0" + a.version < b.name + "\0" + b.version ? -1 : 1))
}

// The file of `dir` called `name`, whatever the case of its letters (windows-rs's crates carry `license-mit`): read
// from the directory's listing, so that Linux, whose file names keep case, and macOS and Windows, whose do not, find
// the same file.
function named(dir, name) {
  const files = new Map()
  for (const f of fs.readdirSync(dir).sort()) {
    if (fs.statSync(path.join(dir, f)).isFile()) files.set(f.toLowerCase(), f)
  }
  const found = files.get(name.toLowerCase())
  return found === undefined ? null : path.join(dir, found)
}

function text() {
  const parts = [
    "The licences of the Rust crates compiled into tenslib's native modules (the npm package `tenslib`, from the\n" +
      "repository tenslib-node). The package itself is under the MIT licence or the Apache License 2.0, at your\n" +
      "option (LICENSE-MIT, LICENSE-APACHE). The Rust standard library, compiled in as well, is under the MIT\n" +
      "licence or the Apache License 2.0 (https://www.rust-lang.org/policies/licenses). Written by\n" +
      "tools/third-party.js.\n",
  ]
  const rule = "=".repeat(100)
  for (const pkg of linkedCrates()) {
    const dir = path.dirname(pkg.manifest_path)
    const found = NAMES.map((n) => named(dir, n)).find((f) => f !== null)
    let licence
    if (found) {
      licence = fs.readFileSync(found, "utf8").trim()
    } else if (REPOSITORY_LICENCES[pkg.repository]) {
      licence = `(the licence file of ${pkg.repository}, which this crate's package does not carry)\n\n` +
        REPOSITORY_LICENCES[pkg.repository]
    } else {
      throw new Error(`${pkg.name} ${pkg.version} has no licence file in ${dir}`)
    }
    let head = `${rule}\n${pkg.name} ${pkg.version}\nlicence: ${pkg.license}`
    if (pkg.repository) head += `\n${pkg.repository}`
    parts.push(`${head}\n${rule}\n\n${licence}\n`)
    for (const name of NOTICES) {
      const f = named(dir, name)
      if (f !== null) {
        parts.push(`${"-".repeat(100)}\n${pkg.name}'s ${name}\n${"-".repeat(100)}\n\n${fs.readFileSync(f, "utf8").trim()}\n`)
      }
    }
  }
  return parts.join("\n")
}

const wanted = text()
if (process.argv[2] === "--check") {
  if (!fs.existsSync(OUT) || fs.readFileSync(OUT, "utf8") !== wanted) {
    console.error(`${path.basename(OUT)} is not what tools/third-party.js writes: run it, and commit the file`)
    process.exit(1)
  }
} else {
  fs.writeFileSync(OUT, wanted)
  console.log(`wrote ${path.basename(OUT)}: ${(wanted.split(rule()).length - 1) / 2} crates`)
}

function rule() {
  return "=".repeat(100)
}
