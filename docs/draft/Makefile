TEXBIN ?= /home/ywj/.TinyTeX/bin/x86_64-linux
LATEXMK ?= latexmk
PANDOC ?= pandoc
TEXFLAGS ?= -pdf -interaction=nonstopmode -halt-on-error -outdir=build
PANDOCFLAGS ?= --from=markdown+tex_math_single_backslash+tex_math_dollars --to=latex --natbib --listings

.PHONY: pdf refresh clean

pdf:
	mkdir -p build
	PATH=$(TEXBIN):$(PATH) $(LATEXMK) $(TEXFLAGS) main.tex

refresh:
	$(PANDOC) theory.md $(PANDOCFLAGS) -o content.tex

clean:
	PATH=$(TEXBIN):$(PATH) $(LATEXMK) -C -outdir=build main.tex
