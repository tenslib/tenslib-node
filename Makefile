# Checks to run before every commit. `make check` runs them all, and any warning counts as an error.
#
#   fmt       the Rust code is formatted with rustfmt
#   ascii     comments and Markdown hold ASCII characters only (COMMENTING.md)
#   clippy    clippy and the crate's lints (see [lints] in Cargo.toml) pass
#   build     the native module is built (optimised) for this platform, beside index.js, which napi-rs writes
#   types     tenslib.d.ts is well-formed TypeScript, for a program with no other types than the language's own, and a program with
#             a browser's (which has AbortSignal and URL, as Node's types do) can use it (tests/types.ts)
#   test      the tests pass (node --test), and THIRD-PARTY-LICENSES.txt is what tools/third-party.js writes for the
#             crates the lock names
#
# `npm ci` installs the build's tools (napi-rs's command line, TypeScript) into node_modules; `make` does it when needed.

.PHONY: check fmt ascii clippy build types test

check: fmt ascii clippy build types test

fmt:
	cargo fmt --all -- --check

# A non-ASCII byte after a comment marker on a line of source, or anywhere in a Markdown file, is refused: the lines
# are printed. String literals and data files are not looked at (COMMENTING.md, "ASCII only"), nor index.js and
# index.d.ts, which napi-rs writes.
ascii:
	@! git ls-files '*.rs' '*.js' '*.ts' ':!index.js' ':!index.d.ts' | LC_ALL=C xargs grep -n '//.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.yml' '*.toml' Makefile | LC_ALL=C xargs grep -n '#.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.md' | LC_ALL=C xargs grep -n '[^[:print:][:space:]]' /dev/null

clippy:
	cargo clippy --all-targets -- -D warnings

node_modules/.bin/napi:
	npm ci --no-audit --no-fund

build: node_modules/.bin/napi
	npx napi build --platform --release

types: node_modules/.bin/napi
	npm run --silent types

test: build
	node tools/third-party.js --check
	node --test tests/model.test.js
