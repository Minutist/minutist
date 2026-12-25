# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Generate `resources/third-party-notices.txt`, the licence notices the app
shows from its About dialog.

Sources:

- Rust: `cargo metadata` for the `minutist` package with the release features,
  normal dependencies only, unioned over the shipped targets. Licence files are
  read from each crate's source directory, including bundled native code.
- npm: production entries of `ui/package-lock.json`, with licence files from
  `ui/node_modules` (run `npm ci` first).
- Native binaries and vendored code with no licence file in any package:
  `packaging/notices/manifest.toml`.
- Models: `resources/models.json`, plus the attribution text in `README.md` and
  the licence texts some models require in `packaging/notices/`.

A package that ships no licence file gets the standard SPDX text, taken from
`LICENSES/` or `packaging/notices/spdx/`. Generation fails if neither has it.

The output depends only on the inputs: no dates, absolute paths or app version.
`--check` exits 1 when the committed file differs from a fresh generation.
"""

import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "resources" / "third-party-notices.txt"
NOTICES = ROOT / "packaging" / "notices"

# Release targets and the GPU features their builds enable.
TARGETS = {
    "x86_64-pc-windows-msvc": "vulkan",
    "x86_64-unknown-linux-gnu": "vulkan",
    "aarch64-apple-darwin": "vulkan,metal",
    "x86_64-apple-darwin": "vulkan,metal",
}

LICENCE_FILE = re.compile(r"(?i)^(licen[sc]e|copying|notice|copyright|third[-_ ]?party)")
# A file that states the package's own terms (as opposed to notices about parts).
OWN_LICENCE_FILE = re.compile(r"(?i)^(licen[sc]e|copying)")
# Source, build and metadata files whose names merely look like licence files.
NOT_TEXT_SUFFIXES = {".rs", ".cmake", ".yml", ".spdx"}
# Directories holding test data or tooling that is not compiled into the app.
SKIP_DIRS = {
    ".github", "benches", "cmake", "examples", "node_modules", "target",
    "test", "test-data", "testdata", "tests",
}
SKIP_PATHS = {"mail-parser": ("resources/",)}
# Bundled sources compiled only when a non-default feature is enabled. They are
# skipped while the crate's enabled features are all in BASELINE_FEATURES.
FEATURE_GATED_PATHS = {
    "libdbus-sys": ("vendor/",),
    "libsql-ffi": ("bundled/SQLite3MultipleCiphers/", "bundled/sqlean/"),
}
BASELINE_FEATURES = {"default", "pkg-config"}

PERMISSIVE = {
    "0BSD", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "BSL-1.0",
    "CC0-1.0", "CDLA-Permissive-2.0", "ISC", "MIT", "MIT-0", "Python-2.0",
    "Unicode-3.0", "Unicode-DFS-2016", "Unlicense", "Zlib", "blessing",
    "bzip2-1.0.6",
}
# Which side of an "A OR B" expression supplies the fallback text.
FALLBACK_PREFERENCE = ["MIT", "Apache-2.0"]

MODEL_LICENCE_URLS = {
    "apache-2.0": "https://www.apache.org/licenses/LICENSE-2.0",
    "cc-by-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "mit": "https://opensource.org/license/mit",
    "openmdw-1.1": "https://openmdw.ai/license/1-1/",
}
# Models whose licence requires the agreement and notices to travel with them,
# as paths under packaging/notices/.
MODEL_TEXTS = {
    "nemotron-3-diarization-q8_0": [
        "nemotron-3-diarization/LICENSE",
        "nemotron-3-diarization/NOTICE",
    ],
}
# Attribution for CC BY models. Parakeet Ultra's comes from README.md.
MODEL_ATTRIBUTION = {
    "parakeet-tdt-0.6b-v3-q8_0": (
        "Parakeet TDT 0.6B v3 by NVIDIA "
        "(https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), licensed under "
        "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: "
        "converted and quantised to Q8_0 GGUF by Handy Computer."
    ),
}
README_ATTRIBUTION = {"parakeet-ultra-q8_0": "[Parakeet Ultra]("}

RULE = "=" * 78


def fail(message: str):
    sys.exit(f"generate-notices: {message}")


def read_text(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="latin-1")
    lines = (line.rstrip() for line in text.split("\n"))
    return "\n".join(lines).strip("\n")


# --- SPDX expressions -------------------------------------------------------

def parse_spdx(expression: str):
    """Parse into an id string or ("OR" | "AND", [nodes]). `/` means OR."""
    tokens = re.findall(r"\(|\)|[^\s()]+", expression.replace("/", " OR "))

    def chain(op, operand):
        nodes = [operand()]
        while tokens and tokens[0] == op:
            tokens.pop(0)
            nodes.append(operand())
        return nodes[0] if len(nodes) == 1 else (op, nodes)

    def atom():
        token = tokens.pop(0)
        if token == "(":
            node = either()
            tokens.pop(0)
            return node
        if tokens and tokens[0] == "WITH":
            tokens.pop(0)
            tokens.pop(0)
        return token

    def both():
        return chain("AND", atom)

    def either():
        return chain("OR", both)

    return either()


def is_permissive(node) -> bool:
    if isinstance(node, str):
        return node in PERMISSIVE
    op, nodes = node
    return (any if op == "OR" else all)(is_permissive(n) for n in nodes)


def spdx_path(licence_id: str) -> Path | None:
    for directory in (ROOT / "LICENSES", NOTICES / "spdx"):
        path = directory / f"{licence_id}.txt"
        if path.is_file():
            return path
    return None


def fallback_ids(node) -> list[str] | None:
    """Licence ids whose texts satisfy `node`, or None if a text is missing."""
    if isinstance(node, str):
        return [node] if spdx_path(node) else None
    op, nodes = node
    if op == "AND":
        parts = [fallback_ids(n) for n in nodes]
        if any(p is None for p in parts):
            return None
        return [i for p in parts for i in p]
    ranked = sorted(
        nodes,
        key=lambda n: FALLBACK_PREFERENCE.index(n)
        if n in FALLBACK_PREFERENCE
        else len(FALLBACK_PREFERENCE),
    )
    return next((ids for n in ranked if (ids := fallback_ids(n))), None)


# --- Packages ---------------------------------------------------------------

def fallback_texts(package: dict) -> list[tuple[str, str]]:
    label = f"{package['name']} {package['version']}"
    expression = package["license"]
    ids = fallback_ids(parse_spdx(expression)) if expression else None
    if not ids:
        fail(
            f"{label} ships no licence text and no SPDX text is available for "
            f"{expression!r}; add it to packaging/notices/spdx/"
        )
    authors = ", ".join(package["authors"]) or "not stated in package metadata"
    package["fallback"] = True
    return [
        (f"no licence file shipped; standard {i} text; authors: {authors}", read_text(spdx_path(i)))
        for i in ids
    ]


def cargo_metadata(target: str, features: str) -> dict:
    command = [
        "cargo", "metadata", "--locked", "--format-version", "1",
        "--manifest-path", str(ROOT / "src-tauri" / "Cargo.toml"),
        "--features", features, "--filter-platform", target,
    ]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    if result.returncode:
        fail(f"cargo metadata failed for {target}:\n{result.stderr}")
    return json.loads(result.stdout)


def crate_files(crate: dict) -> list[tuple[str, str]]:
    name = crate["name"]
    directory = Path(crate["manifest_path"]).parent
    skipped = SKIP_PATHS.get(name, ())
    if crate["enabled"] <= BASELINE_FEATURES:
        skipped += FEATURE_GATED_PATHS.get(name, ())

    found = set()
    for parent, subdirs, files in directory.walk():
        subdirs[:] = [d for d in subdirs if d.lower() not in SKIP_DIRS]
        in_licence_dir = parent.name == "LICENSES"
        for file in files:
            path = parent / file
            if path.suffix in NOT_TEXT_SUFFIXES:
                continue
            if in_licence_dir or LICENCE_FILE.match(file):
                found.add(path.relative_to(directory).as_posix())
    if crate["license_file"]:
        found.add(Path(crate["license_file"]).as_posix())
    found = sorted(f for f in found if not f.startswith(skipped))

    texts = [(f, read_text(directory / f)) for f in found]
    has_own = crate["license_file"] or any(
        f.startswith("LICENSES/") or ("/" not in f and OWN_LICENCE_FILE.match(f))
        for f in found
    )
    if not has_own:
        texts = fallback_texts(crate) + texts
    return texts


def rust_packages() -> list[dict]:
    crates: dict[tuple[str, str], dict] = {}
    for target, features in TARGETS.items():
        metadata = cargo_metadata(target, features)
        packages = {p["id"]: p for p in metadata["packages"]}
        nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
        members = set(metadata["workspace_members"])
        root = next(i for i in members if packages[i]["name"] == "minutist")
        seen = {root}
        queue = [root]
        while queue:
            for dep in nodes[queue.pop()]["deps"]:
                normal = any(k["kind"] is None for k in dep["dep_kinds"])
                if normal and dep["pkg"] not in seen:
                    seen.add(dep["pkg"])
                    queue.append(dep["pkg"])
        for package_id in seen - members:
            package = packages[package_id]
            crate = crates.setdefault((package["name"], package["version"]), package)
            crate.setdefault("enabled", set()).update(nodes[package_id]["features"])

    result = [crates[key] for key in sorted(crates)]
    for crate in result:
        crate["texts"] = crate_files(crate)
    return result


def npm_packages() -> list[dict]:
    lock = json.loads((ROOT / "ui" / "package-lock.json").read_text(encoding="utf-8"))
    packages: dict[tuple[str, str], dict] = {}
    for key, entry in lock["packages"].items():
        if not key or entry.get("dev"):
            continue
        directory = ROOT / "ui" / key
        if not (directory / "package.json").is_file():
            fail(f"ui/{key} is not installed; run `npm ci` in ui/")
        manifest = json.loads((directory / "package.json").read_text(encoding="utf-8"))
        if manifest["version"] != entry["version"]:
            fail(f"ui/{key} does not match the lock file; run `npm ci` in ui/")
        people = [manifest.get("author"), *manifest.get("contributors", [])]
        package = {
            "name": key.rpartition("node_modules/")[2],
            "version": entry["version"],
            "license": entry.get("license"),
            "authors": [p if isinstance(p, str) else p["name"] for p in people if p],
        }
        files = sorted(
            p.name
            for p in directory.iterdir()
            if p.is_file() and LICENCE_FILE.match(p.name) and p.suffix not in NOT_TEXT_SUFFIXES
        )
        package["texts"] = [(f, read_text(directory / f)) for f in files]
        if not any(OWN_LICENCE_FILE.match(f) for f in files):
            package["texts"] = fallback_texts(package) + package["texts"]
        packages[(package["name"], package["version"])] = package
    return [packages[key] for key in sorted(packages)]


def native_components(crates: list[dict]) -> list[dict]:
    with (NOTICES / "manifest.toml").open("rb") as f:
        components = tomllib.load(f)["component"]
    resolved = {f"{c['name']}@{c['version']}" for c in crates}
    for component in components:
        pin = component.get("crate")
        if pin and pin not in resolved:
            fail(
                f"packaging/notices/manifest.toml: {component['name']} is pinned to "
                f"{pin}, which is not a resolved dependency; review the entry"
            )
        if not component["files"] and "note" not in component:
            fail(f"{component['name']} has neither licence files nor a note")
        texts = []
        for file in component["files"]:
            path = NOTICES / file
            if not path.is_file():
                fail(f"missing licence file packaging/notices/{file}")
            texts.append((path.name, read_text(path)))
        component["texts"] = texts
    return components


# --- Models -----------------------------------------------------------------

def readme_paragraph(prefix: str) -> str:
    for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines():
        if line.startswith(prefix):
            return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", line)
    fail(f"README.md has no attribution paragraph starting {prefix!r}")


def models_section() -> tuple[list[str], list[dict]]:
    """The model list, and the models whose licence texts are reproduced."""
    catalogue = json.loads((ROOT / "resources" / "models.json").read_text(encoding="utf-8"))
    lines = [
        "These models are not part of the app package. Minutist downloads them",
        "separately, from the repositories listed here, each under its own licence.",
        "",
    ]
    with_texts = []
    for model in catalogue["models"]:
        model_id, licence = model["id"], model["license"]
        if licence not in MODEL_LICENCE_URLS:
            fail(f"model {model_id}: add a licence URL for {licence!r}")
        repositories = sorted({f["url"].partition("/resolve/")[0] for f in model["files"]})
        lines.append(model["display_name"])
        lines.append(f"  Licence: {licence} ({MODEL_LICENCE_URLS[licence]})")
        lines += [f"  Repository: {url}" for url in repositories]
        if model_id in README_ATTRIBUTION:
            lines.append(f"  Attribution: {readme_paragraph(README_ATTRIBUTION[model_id])}")
        elif model_id in MODEL_ATTRIBUTION:
            lines.append(f"  Attribution: {MODEL_ATTRIBUTION[model_id]}")
        elif licence.startswith("cc-by"):
            fail(f"model {model_id} is {licence} and has no attribution text")
        if model_id in MODEL_TEXTS:
            paths = [NOTICES / file for file in MODEL_TEXTS[model_id]]
            with_texts.append({
                "name": model["display_name"],
                "version": "model",
                "texts": [(path.name, read_text(path)) for path in paths],
            })
        lines.append("")
    return lines, with_texts


# --- Output -----------------------------------------------------------------

def heading(title: str) -> list[str]:
    return [RULE, title, RULE, ""]


def generate() -> tuple[str, list[dict], list[dict], list[dict]]:
    crates = rust_packages()
    npm = npm_packages()
    native = native_components(crates)

    out = [
        "Minutist third-party notices",
        "",
        "Minutist includes the third-party software listed below. Each item stays",
        "under its own licence. The licence texts and notices are in the last",
        "section, where identical texts appear once with every item that uses them.",
        "Source for the Rust crates is at https://crates.io and for the npm",
        "packages at https://www.npmjs.com, under the name and version listed.",
        "The list covers all platforms, so some items are not in every package.",
        "",
    ]
    out += heading("Models")
    model_lines, models = models_section()
    out += model_lines

    out += heading("Native libraries, vendored code and bundled models")
    for c in native:
        out.append(f"{c['name']}, {c['version']}")
        out.append(f"  Licence: {c['license']}")
        out.append(f"  Source: {c['source']}")
        if "note" in c:
            out.append(f"  {c['note']}")
        out.append("")

    for title, packages in (("Rust crates", crates), ("npm packages", npm)):
        out += heading(title)
        out += [f"{p['name']} {p['version']}: {p['license'] or 'see licence file'}" for p in packages]
        out.append("")

    # Texts that differ only in layout are one text; the first copy is printed.
    texts: dict[str, tuple[str, list[str]]] = {}
    for item in (*models, *native, *crates, *npm):
        for source, text in item["texts"]:
            _, users = texts.setdefault(" ".join(text.split()), (text, []))
            users.append(f"{item['name']} {item['version']} ({source})")

    out += heading("Licence texts and notices")
    for number, (text, users) in enumerate(texts.values(), 1):
        out += ["-" * 78, f"Text {number}. Used by:"]
        out += [f"  {user}" for user in users]
        out += ["-" * 78, "", text, ""]

    return "\n".join(out), crates, npm, native


def report(content: str, crates: list[dict], npm: list[dict], native: list[dict]):
    print(f"{OUTPUT.relative_to(ROOT)}: {len(content.encode())} bytes")
    print(f"{len(crates)} Rust crates, {len(npm)} npm packages, {len(native)} native components")
    packages = [*crates, *npm]
    print("Standard SPDX text used (no licence file shipped):")
    for p in packages:
        if p.get("fallback"):
            print(f"  {p['name']} {p['version']}: {p['license']}")
    print("Not permissive:")
    for p in (*native, *packages):
        expression = p["license"]
        # Parenthesised remarks in manifest entries are not SPDX syntax.
        plain = expression and re.sub(r" \(public domain\)", "", expression)
        if not plain or not is_permissive(parse_spdx(plain)):
            print(f"  {p['name']} {p['version']}: {expression}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the committed file is current")
    args = parser.parse_args()

    content, crates, npm, native = generate()
    encoded = content.encode("utf-8")
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_bytes() != encoded:
            print(f"{OUTPUT.relative_to(ROOT)} is out of date; run `make notices`", file=sys.stderr)
            return 1
        print(f"{OUTPUT.relative_to(ROOT)} is current")
        return 0
    OUTPUT.write_bytes(encoded)
    report(content, crates, npm, native)
    return 0


if __name__ == "__main__":
    sys.exit(main())
