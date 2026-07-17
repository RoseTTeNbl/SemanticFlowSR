# Endpoint-Reward-Clocked Flow Matching

This directory is the canonical LaTeX project for the theory manuscript on
flow matching over product probability simplices. Each adaptation round
evaluates only the current field's endpoint samples. Their cached scalar
rewards define an endpoint-conditioned Fisher scale and a closed geodesic
clock from source to endpoint. Intermediate probability states require no
decoding, symbolic execution, reward query, ODE solve, or local metric fit.
Symbolic regression appears only as a later instantiation of the general theory.

## Layout

- `main.tex`: stable pdfLaTeX entry point and document preamble.
- `content.tex`: checked-in LaTeX body compiled by `main.tex`.
- `theory.md`: editable Markdown source for the mathematical manuscript.
- `references.bib`: BibTeX database.
- `Makefile`: reproducible PDF, source-refresh, and cleanup commands.
- `build/`: generated PDF, aux, bbl, blg, log, and latexmk state.

## Compile

Run commands from this directory:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

On this machine, `pdflatex` is installed under TinyTeX but may not be symlinked
into the default PATH. If the command above says `pdflatex: not found`, use:

```bash
PATH=/home/ywj/.TinyTeX/bin/x86_64-linux:$PATH \
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

Or use the provided Makefile:

```bash
make pdf
```

The compiled PDF will be at:

```text
build/main.pdf
```

To clean generated files:

```bash
latexmk -C -outdir=build main.tex
```

or:

```bash
make clean
```

## Updating the manuscript body

The normal PDF build does not require Pandoc. `content.tex` is checked in so
that `latexmk main.tex` is self-contained.

After editing `theory.md`, regenerate the body explicitly:

```bash
make refresh
make pdf
```

The refresh command uses native natbib citations. Bibliography resolution and
all required reruns are then handled by latexmk/BibTeX.

## Font choice

The project deliberately uses `CJKutf8` with the installed Arphic `gbsn`
Type1 font. The default ctex/Fandol route is not reliable under pdfLaTeX on
this TinyTeX installation. Do not switch the entry point back to the legacy
Pandoc/XeLaTeX preamble without re-running the rendering checks.
