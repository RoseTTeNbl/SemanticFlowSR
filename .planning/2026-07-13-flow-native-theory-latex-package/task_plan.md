# Task Plan: Flow-Native Theory LaTeX Package

## Goal
Relocate the flow-native tempered semantic bridge manuscript into `docs/draft/` as a reproducible pdflatex/latexmk project whose canonical PDF is `build/main.pdf`.

## Current Phase
Phase 76 complete

## Phases

### Phase 1: Requirements & Discovery
- [x] Read repository instructions and existing paper build convention
- [x] Confirm TinyTeX latexmk/pdflatex availability
- [x] Identify the pdflatex Chinese-font constraint
- **Status:** complete

### Phase 2: Planning & Structure
- [x] Define `main.tex`, generated body, bibliography, Makefile, README, and build layout
- [x] Relocate canonical manuscript sources
- **Status:** complete

### Phase 3: Implementation
- [x] Create a pdflatex-compatible CJK preamble
- [x] Generate natbib-compatible LaTeX body
- [x] Add reproducible Makefile and compile documentation
- [x] Preserve legacy Pandoc artifacts outside the canonical build path
- **Status:** complete

### Phase 4: Testing & Verification
- [x] Run `make clean && make pdf` from `docs/draft`
- [x] Check build log for errors, missing references, and overfull boxes
- [x] Inspect representative PDF pages visually
- **Status:** complete

### Phase 5: Delivery
- [x] Confirm canonical paths and repository status
- [x] Deliver `docs/draft/build/main.pdf` and compile commands
- **Status:** complete

### Phase 6: Readability Audit
- [x] Identify the smallest mathematical spine needed in the main text
- [x] Separate explanatory claims from technical derivations
- [x] Preserve the current technical manuscript as an archive
- **Status:** complete

### Phase 7: Main-Text Rewrite
- [x] Rewrite the paper around the temperature-bridge process
- [x] Give a concrete train/adapt/sample algorithm
- [x] State task-conditioned test-time adaptation explicitly
- **Status:** complete

### Phase 8: Technical Appendices
- [x] Move KL, bridge, semantic-lift, and compatibility derivations to appendices
- [x] Keep notation consistent with the readable main text
- **Status:** complete

### Phase 9: Build & Readability Verification
- [x] Regenerate `content.tex` and compile the PDF
- [x] Check references, layout, and representative pages
- [x] Check that unexplained symbols and dense equations do not appear in the opening sections
- **Status:** complete

### Phase 10: Revised Delivery
- [x] Report the revised manuscript and PDF paths
- **Status:** complete

### Phase 11: Mathematical Spine Reconstruction
- [ ] Reconstruct the bridge-to-field derivation as one continuous argument
- [ ] Define semantic pushforward, minimum-action semantic velocity, and simplex lift
- [ ] Derive the self-consistent two-time conditional field correction
- **Status:** complete (superseded by the single-time endpoint-tilt formulation)

### Phase 12: Theory and Theorem Rewrite
- [ ] Put the bridge derivation, losses, theorem, and consequences in the main text
- [ ] Keep engineering details after the mathematical construction
- [ ] Preserve readable explanations before each equation
- **Status:** complete (superseded by the single-time endpoint-tilt formulation)

### Phase 13: Algorithm from Theory
- [ ] Derive the finite-particle training algorithm from the continuous equations
- [ ] Specify amortized training and bounded new-task adaptation
- **Status:** complete (superseded by the single-time endpoint-tilt formulation)

### Phase 14: Compile and Mathematical Audit
- [ ] Rebuild the PDF and inspect representative theory and algorithm pages
- [ ] Check notation, signs, boundary conditions, references, and layout
- **Status:** complete (superseded by the single-time endpoint-tilt formulation)

### Phase 15: Theory Revision Delivery
- [ ] Deliver the revised theory-plus-algorithm PDF and source
- **Status:** complete (superseded by the single-time endpoint-tilt formulation)

### Phase 16: Endpoint-Tilt Simplification
- [x] Remove temperature as a network coordinate and retain one generation time
- [x] Replace semantic manifold transport with a scalar semantic mobility
- [x] Derive endpoint tilt, endpoint displacement, and finite field modification
- **Status:** complete

### Phase 17: Compact Theory Rewrite
- [x] State the endpoint-tilt theorem, losses, and cumulative field update
- [x] Put the algorithm after the mathematical construction
- **Status:** complete

### Phase 18: Rebuild and Verify
- [x] Compile the compact manuscript and inspect theory pages
- [x] Check signs, notation, citations, and rendering
- **Status:** complete

### Phase 19: Compact Theory Delivery
- [x] Deliver the revised PDF and source
- **Status:** complete

### Phase 20: Finite Temperature Bridge Correction
- [x] Remove all superseded manuscript artifacts
- [x] Replace infinitesimal endpoint tilt with an exact finite temperature bridge
- [x] Keep temperature out of the network and update the field in place
- **Status:** complete

### Phase 21: Theory and Rendering Verification
- [x] Rebuild from a clean output directory
- [x] Verify derivation signs, finite-bridge endpoint law, and rendered pages
- **Status:** complete

### Phase 22: Final Delivery
- [x] Deliver only the canonical theory source and PDF
- **Status:** complete

### Phase 23: Computable Objective Rewrite
- [x] Replace continuous transport derivation with finite endpoint tilt and resampling
- [x] Derive the computable flow-matching loss from the endpoint target
- [x] Keep semantic information only in a cheap coupling correction
- **Status:** complete

### Phase 24: Minimal-Symbol Verification
- [x] Check that every symbol is introduced once and used by the algorithm
- [x] Clean-build and inspect the rendered PDF
- **Status:** complete

### Phase 25: Delivery
- [x] Deliver the canonical PDF and source
- **Status:** complete

### Phase 26: Unified Bridge Theory Reconstruction
- [x] Re-read the current simplex model, historical failures, and local SDDS/DiffuCO/RLFM/OT references
- [x] Fix one minimal notation system and one continuous mathematical narrative
- [x] Derive the discrete Boltzmann target, finite temperature bridge, and flow-native KL correspondence
- **Status:** complete

### Phase 27: Semantic OT Field Derivation
- [x] Define a cheap full-expression semantic ground cost without a learned semantic manifold
- [x] Derive the endpoint bridge coupling and its minimum-action velocity
- [x] Derive the induced conditional field correction and its computable projection loss
- **Status:** complete

### Phase 28: Manuscript Rewrite
- [x] Replace the report-like sections with a theory-paper structure
- [x] Put the main derivation and contribution in the body; retain only technical proofs in appendices
- [x] Remove remaining redundant prose and unused notation after the first build
- **Status:** complete

### Phase 29: Mathematical and Editorial Audit
- [x] Check assumptions, signs, marginal preservation, support conditions, and computability
- [x] Run a hostile theory review and revise any high-severity gaps
- [x] Apply the academic writing quality pass
- **Status:** complete

### Phase 30: Compile and Deliver
- [x] Regenerate LaTeX, clean-build the PDF, and inspect representative pages
- [x] Deliver the canonical source and PDF
- **Status:** complete

### Phase 31: Prescribed-Temperature Flow Reconstruction
- [x] Replace finite endpoint reweighting and semantic endpoint OT with one prescribed high-to-low-temperature marginal path
- [x] Derive the centered-energy density derivative, Fisher continuity equation, and minimum-action velocity
- [x] Fix a compact notation system shared by the theory and algorithm
- **Status:** complete

### Phase 32: Flow-Native Loss and Semantic Parameterization
- [x] Derive the weighted Poisson weak form and the standard FM regression form
- [x] Explain how hard decoded energy fixes the target law while soft node semantics parameterize the velocity
- [x] State the endpoint lift, support, and source-measure assumptions precisely
- **Status:** complete

### Phase 33: Executable Algorithm
- [x] Derive direct and sequential-tempering estimators from the same continuous path
- [x] Map every theoretical object to the current probability-edge graph implementation
- [x] Specify amortized conditional training, bounded task adaptation, and inference
- **Status:** complete

### Phase 34: Manuscript Rewrite and Audit
- [x] Rewrite the body as a continuous theory argument and move secondary proofs to appendices
- [x] Remove obsolete global endpoint OT, capacity assignment, and source-recoupling claims
- [x] Run mathematical, implementation, and writing-quality audits
- **Status:** complete

### Phase 35: Rebuild and Delivery
- [x] Regenerate `content.tex`, clean-build the PDF, and inspect all pages
- [x] Check references, equation signs, algorithm correspondence, and layout warnings
- [x] Deliver the canonical source and PDF
- **Status:** complete

### Phase 36: Minimal-Notation Theory Rewrite
- [x] Reduce the main notation to the graph state, energy, temperature path, potential, and velocity
- [x] Keep the bridge and minimum-action derivation while explaining each equation in plain language
- [x] Replace abstract operator notation with the row-wise categorical formula used by the implementation
- **Status:** complete

### Phase 37: Loss-to-Algorithm Alignment
- [x] Put the population loss, particle loss, teacher velocity, and field regression in one uninterrupted chain
- [x] Rewrite training, inference, and bounded new-task adaptation as explicit mathematical procedures
- [x] Move secondary proofs and qualifications to compact appendices
- **Status:** complete

### Phase 38: Rebuild and Readability Audit
- [x] Regenerate LaTeX and clean-build the PDF
- [x] Check notation, equations, citations, layout, and representative rendered pages
- [x] Deliver the revised theory source and PDF
- **Status:** complete

### Phase 39: Single-Field Mathematical Correction
- [x] Make generation time the only bridge coordinate and define beta as its fixed schedule
- [x] Derive one global time-integrated objective for a shared potential/velocity field
- [x] Prove that the global excess loss decomposes into per-time velocity error
- **Status:** complete

### Phase 40: Joint-Time Sampling and Algorithm
- [x] Remove time-band outer training and repeated field replacement
- [x] Separate target-marginal sampling from shared-field optimization
- [x] Give a practical random-time estimator and low-temperature sampling correction without a partition function
- **Status:** complete

### Phase 41: Manuscript Rewrite and Audit
- [x] Rewrite the narrative around one field trained jointly over all times
- [x] Keep the core derivation in the body and move technical sampling proofs to appendices
- [x] Audit notation, claims, implementation mapping, and prose
- **Status:** complete

### Phase 42: Rebuild and Delivery
- [x] Regenerate LaTeX and clean-build the PDF
- [x] Inspect representative pages and the final log
- [x] Deliver the corrected canonical manuscript and PDF
- **Status:** complete

### Phase 43: Representation and DiffuCO Audit
- [x] Verify the current fixed symbolic graph and probability-edge state directly from code
- [x] Explain why DiffuCO obtains a simpler path loss and which assumptions create that simplicity
- **Status:** complete

### Phase 44: Semantic-Consequence Geometry
- [x] Remove unnecessary row-level notation from the top-level theory
- [x] Derive a semantic-consequence metric from the differentiable fixed-graph executor
- [x] Compare hard constraint, soft metric, and potential-field formulations
- **Status:** complete

### Phase 45: Explanatory Answer
- [x] Define every retained object in plain language before using it
- [x] Answer all four user questions and identify which current draft claims should change
- **Status:** complete

### Phase 46: Related-Work Search
- [x] Search primary sources for annealed reward tilts mapped to deterministic velocity fields
- [x] Search stochastic interpolation and diffusion-to-flow constructions
- [x] Separate exact prescribed-marginal results from approximate particle methods
- **Status:** complete

### Phase 47: Executor and Complexity Audit
- [x] Verify which node, slot, and root semantic tensors the current executor materializes
- [x] Derive time and memory costs for soft execution, VJP, JVP, and explicit Jacobians
- [x] Determine whether expression sampling is needed as a fallback
- **Status:** complete

### Phase 48: General-Manifold Formulation
- [x] State the reward-independent upper-level bridge on a general probability manifold
- [x] Relate semantic pushforward constraints to stochastic interpolation and minimum action
- [x] Identify the simplest computable velocity objective
- **Status:** complete

### Phase 49: Research Synthesis
- [x] Answer the literature, semantic meaning, implementation, and cost questions with verified citations
- [x] Record theoretical limitations and recommended implementation tiers
- **Status:** complete

### Phase 50: Revision Intake and Architecture
- [x] Read the complete draft, bibliography, build files, and recent research findings
- [x] Define one common setup, one primary prescribed-marginal theory, and one endpoint-tilt boundary case
- [x] Map every theorem to an executable loss and every literature claim to a primary citation
- **Status:** complete

### Phase 51: Common Theory Rewrite
- [x] Correct the fixed symbolic probability-graph and soft semantic-map definitions
- [x] State the general-manifold exponential tilt without a task-specific fitness formula
- [x] Derive the common continuity and semantic pushforward identities
- **Status:** complete

### Phase 52: Prescribed-Marginal Theory
- [x] Derive semantic minimum action, potential equation, and score-free loss
- [x] Prove conservative scalar semantic offsets are unidentifiable and replace them with local semantic mobility
- [x] Give the practical VJP/JVP training algorithm and complexity
- **Status:** complete

### Phase 53: Endpoint-Tilt Boundary and Transferable Ideas
- [x] Derive stochastic-interpolant current velocity and Esscher endpoint-tilt update
- [x] Separate the induced intermediate law from the prescribed Gibbs family
- [x] Transfer only the conditional-covariance insight into the primary semantic-current interpretation
- **Status:** complete

### Phase 54: Related Work and Positioning
- [x] Add a primary-source account of Gibbs/KFR/LFIS, stochastic interpolants, Tilt Matching, NETS, Fisher Flow, and pullback flow
- [x] Integrate contribution boundaries into the mathematical narrative
- [x] Remove obsolete or misleading claims and terminology
- **Status:** complete

### Phase 55: Manuscript Build and Audit
- [x] Regenerate `content.tex` and clean-build `build/main.pdf`
- [x] Check citations, equation signs, references, encoding, and layout warnings
- [x] Visually inspect all pages, including representative and dense pages
- **Status:** complete

### Phase 56: Independent Review and Delivery
- [x] Run mathematical, implementation, citation, and prose audits
- [x] Resolve all high-severity issues and rebuild
- [x] Deliver the revised source and canonical PDF
- **Status:** complete

### Phase 57: Two-Branch Theory Reconstruction
- [x] Replace the previous single-primary-method architecture with two explicit branches
- [x] Derive the prescribed-density bridge on a constrained probability manifold
- [x] Derive endpoint-tilt velocity increments for an existing manifold flow
- [x] Keep one minimal notation set and separate general theory from SR semantics
- **Status:** complete

### Phase 58: Semantic Geometry and Algorithms
- [x] Specialize the general metric to the fixed symbolic probability graph
- [x] Explain the soft executor differential without materializing a full Jacobian
- [x] Derive one practical algorithm for each theoretical branch
- [x] Include bounded task-specific adaptation for unseen tasks
- **Status:** complete

### Phase 59: Manuscript Rewrite
- [x] Replace `docs/draft/theory.md` rather than extending the previous text
- [x] Update title and compile documentation to match the two-branch manuscript
- [x] Regenerate the checked-in LaTeX body
- **Status:** complete

### Phase 60: Mathematical, Editorial, and Rendering Audit
- [x] Check signs, tangent constraints, population minimizers, and implementation mapping
- [x] Remove redundant symbols, survey-like digressions, and AI writing patterns
- [x] Clean-build the PDF and inspect every rendered page
- **Status:** complete

### Phase 61: Discrete Residual Geometry
- [x] Define the hard-expression distribution induced by one probability graph
- [x] Derive the expected semantic residual and its Fisher natural gradient
- [x] Derive an unbiased score estimator that needs no symbolic differentiation
- [x] Build a residual-adaptive metric and prove its dissipation law
- **Status:** complete

### Phase 62: Re-derive Both Transport Branches
- [x] Insert the residual metric into the prescribed-density bridge action and loss
- [x] Insert the same metric into endpoint-tilt increment regression
- [x] Keep the two intermediate-marginal claims mathematically separate
- **Status:** complete

### Phase 63: Rewrite and Implementation Mapping
- [x] Reorder the manuscript so the original discrete geometry precedes related work
- [x] Replace soft-node Jacobian geometry with hard-residual sampling or a residual critic
- [x] Give bounded-cost training and unseen-task adaptation algorithms
- **Status:** complete

### Phase 64: Final Audit and Build
- [x] Audit natural-gradient signs, metric eigenvalues, bridge loss, and endpoint increment
- [x] Clean-build and visually inspect the canonical PDF
- [x] Update planning records and deliver the revised manuscript
- **Status:** complete

### Phase 65: Experimental Failure and Theory Reset
- [x] Read the new experiment memo, current draft, active mainline, and failure diagnostics
- [x] Separate failures of the complete-expression score estimator from failures of probability-manifold modeling
- [x] State the new mathematical target without endpoint-density, prescribed-marginal, or potential assumptions
- **Status:** complete

### Phase 66: Manifold-Dynamics Research
- [x] Verify primary work on Fisher--Rao gradient flows, replicator/exponential-tilt dynamics, discrete Wasserstein geometry, minimizing movements, and manifold flow matching
- [x] Identify which ingredients transfer structurally and which would only rename prior work
- [x] Record the exact novelty boundary for a constrained symbolic probability manifold
- **Status:** complete

### Phase 67: Reward-Induced Probability Geometry
- [x] Derive the unconstrained reward flow and its endogenous high-to-low-temperature clock
- [x] Pull the dynamics back to the fixed symbolic product manifold and characterize the projection error
- [x] Define a reward-sensitive metric whose geometry changes speed without requiring a target density or partition function
- [x] Derive monotonicity, stationary behavior, and finite-step variational updates
- **Status:** complete

### Phase 68: Learned Conditional Reaction Mechanism
- [x] Redefine reference particles as local geometry probes rather than endpoint assignments or raw REINFORCE labels
- [x] Derive a shared set-conditioned reaction operator and iterative field-update rule
- [x] Give amortized training and bounded unseen-task adaptation with explicit estimator and complexity assumptions
- **Status:** complete

### Phase 69: Manuscript Reconstruction and Audit
- [x] Replace the current two-branch narrative with the reward-induced manifold dynamics where justified
- [x] Keep all symbols load-bearing and move secondary proofs to appendices
- [x] Rebuild the PDF and run mathematical, novelty, implementation, citation, and rendering checks
- **Status:** complete

### Phase 70: Minimal Reward-Path Reconstruction
- [x] Replace the free-energy, semantic-operator, and curvature-splitting narrative with one reward-tilt path
- [x] Derive the exact Fisher velocity and reward-induced line element from the tilted family
- [x] Derive the product-graph flow as one Fisher projection problem
- **Status:** complete

### Phase 71: Loss and Algorithm Alignment
- [x] Derive conditional-reward supervision and its equivalence to Fisher velocity regression
- [x] Give one training algorithm and one bounded unseen-task adaptation procedure
- [x] Keep multi-particle sampling as mode coverage and estimation context only
- **Status:** complete

### Phase 72: Full Rewrite and Verification
- [x] Replace the manuscript, title, and compile description with the minimal theory
- [x] Remove coined operation names and every symbol not used by the final algorithm
- [x] Clean-build, audit the mathematics and citations, and inspect the PDF
- **Status:** complete

### Phase 73: Probability-Manifold and Semantic-Metric Reset
- [x] Make the graph probability state `q`, rather than the induced hard-expression law, the flow-manifold object
- [x] Define a fast deterministic semantic observation `z_D(q)` based on argmax or top-choice decoding
- [x] Derive a reward-dependent metric on the tangent space of `q` and state what it changes mathematically
- [x] Decide whether the metric supports a direct path construction or requires endpoint-tilt interpolation
- **Status:** complete

### Phase 74: Time-Dependent Flow-Matching Derivation
- [x] Introduce generation time `t`, a valid manifold interpolation, and its conditional target velocity
- [x] Derive how endpoint reward tilting changes the path velocity on the reward-distorted geometry
- [x] Obtain a computable weighted regression loss without sampling every intermediate marginal
- **Status:** complete

### Phase 75: Learned Conditional Response Mechanism
- [x] Separate the base field from the task-specific field modification
- [x] Derive how reference samples and task rewards identify a local geometry and velocity correction
- [x] Give amortized training plus bounded unseen-task adaptation of a small modifier
- **Status:** complete

### Phase 76: Manuscript Rewrite and Verification
- [x] Replace the current manuscript with the new time-dependent theory and algorithms
- [x] Keep the notation minimal and explain every metric, path, velocity, and loss before use
- [x] Rebuild the PDF, audit the mathematics and citations, and inspect every page
- **Status:** complete

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Use pdfLaTeX with `CJKutf8` and the installed `gbsn` Type1 font | The default ctex Fandol/fontset routes fail under pdfLaTeX on this TinyTeX installation, while CJKutf8 compiles successfully. |
| Keep Markdown as `theory.md` and pre-generate `content.tex` | The requested `latexmk main.tex` build must not depend on Pandoc at compile time. |
| Use natbib/BibTeX rather than citeproc-embedded references | This gives a conventional multi-pass LaTeX bibliography handled by latexmk. |
| Treat `build/main.pdf` as the only canonical PDF | Prevents stale root-level generated PDFs from being mistaken for the final artifact. |
| Remove global endpoint OT from the main method | Empirical endpoint OT only reallocates existing support and introduces population-dependent teachers that the conditional field cannot observe. |
| Derive and implement in square-root sphere coordinates | This matches the active graph state exactly and avoids the unexplained factor in probability-coordinate Fisher matrices. |
| Use the exponential reward family as the only distribution path | Differentiating the unnormalized tilt cancels the partition function and directly gives a tangent probability velocity. |
| Use Fisher geometry only where it is identified by the reward path | Pulling Fisher geometry onto the one-dimensional reward family gives the reward-dependent line element; no arbitrary full metric matrix is needed. |
| Obtain the graph field by one Fisher projection | The product graph induces an additive tangent score, so least-squares projection of the centered reward has the closed-form conditional-reward velocity. |
| Train conditional reward consequences rather than arbitrary velocities | The centered conditional-reward loss is exactly the Fisher squared error between predicted and optimal graph velocities. |

## Errors Encountered
| Error | Resolution |
|-------|------------|
| Generated ctexart source failed under pdflatex because the Fandol fontset was unavailable in pdfTeX mode | Use article + CJKutf8 + installed Arphic gbsn Type1 fonts. |
| ctex founder fontset expected missing FZSSK.TTF | Do not use the founder fontset; use the verified gbsn CJK family directly. |
| The first minimal-notation patch let JavaScript consume inline LaTeX escapes | Reconstructed the source with apply_patch, removed control bytes, regenerated LaTeX, and audited the final source. |
| Pandoc emitted an unavailable passthrough command for inline code spans | Removed nonessential inline code markup from the theory prose before rebuilding. |
| The completion checker was not executable directly | Invoked it through sh instead. |
| An invalid wait cell was polled accidentally | Ignored the no-op error and continued with direct code inspection. |
| The first broad web search returned an HTTP 404 from the search service | Logged the service failure and switched to directed primary-source/arXiv lookups plus local reference search. |
| A phase-extension patch failed because phases 50--56 had already been added | Re-read the active plan, preserved the existing phases, and narrowed Phase 53 from a second algorithm to a boundary analysis. |
| The integrated search endpoint again returned HTTP 404 for the reward-manifold literature query | Do not repeat the same request. Verify claims through direct official arXiv, proceedings, journal, and author URLs. |
| The integrated search endpoint returned HTTP 404 again for Metric Flow Matching, Tilt Matching, and Riemannian FM queries | Stopped using the search endpoint. Extracted the repository-local primary PDFs and downloaded the known Metric Flow Matching arXiv PDF directly. |
