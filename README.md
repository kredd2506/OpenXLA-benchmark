# OpenXLA Benchmark

Companion repository for the paper **"Technical Architecture and Systematic Benchmarking of the OpenXLA Ecosystem: A Cross-Platform Analysis of Modern ML Compilers"** (DRAFT v2 — April 2026).

> **Status:** The paper presents a *proposed research protocol*. The architectural analysis and benchmarking methodology are complete; experimental results are forthcoming pending hardware access.

## Contents

- [`paper1.pdf`](paper1.pdf) — compiled paper (NeurIPS 2026 preprint style).
- [`paper1.tex`](paper1.tex) — LaTeX source.
- [`neurips_2026.sty`](neurips_2026.sty) — NeurIPS 2026 style file.
- Jekyll site (served on the `gh-pages` branch) with posts summarising each section of the paper.

## What the paper covers

1. An architectural analysis of the OpenXLA compiler pipeline — from the IR hierarchy (CHLO, StableHLO, VHLO) through target-independent optimization passes to hardware-specific code generation via LLVM.
2. A characterization of three contemporary accelerator families: **TPU v6e (Trillium)**, **NVIDIA H200 (Hopper)**, and **AMD MI300X**, and how each interacts with the XLA compiler.
3. A comparative economic analysis of cross-platform deployment costs and energy efficiency.
4. A formal **3×3 benchmarking methodology** — three workloads (LLM inference, dense training, sparse embedding training) × three hardware backends, with explicit hypotheses on abstraction overhead, optimization transferability, and SPMD scaling efficiency.

## Building the paper

```
pdflatex paper1.tex
pdflatex paper1.tex   # second pass for cross-references
```

Requires a LaTeX distribution with the packages listed at the top of `paper1.tex` (`hyperref`, `booktabs`, `amsmath`, `adjustbox`, `draftwatermark`, etc.).

## Building the site locally

The site uses the [`white-paper`](https://github.com/vinitkumar/white-paper) Jekyll theme as a starting point.

```
bundle install
bundle exec jekyll serve
```

The site will be available at <http://127.0.0.1:4000>.

## Feedback

Comments on the methodology, hypotheses, and experimental design are welcome — open an issue or reach out via the contact link on the site.

## License

See [LICENSE](LICENSE).
