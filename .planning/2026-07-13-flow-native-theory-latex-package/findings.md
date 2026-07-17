# Findings & Decisions

## Requirements
- The manuscript must live under `SFSR/SemanticFlowSR/docs/draft/`.
- The supported build is `latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex`.
- `make pdf` and `make clean` must mirror the direct commands.
- The canonical output is `build/main.pdf`.

## Research Findings
- The old standalone Pandoc source compiled with XeLaTeX but was not a conventional repository LaTeX project.
- TinyTeX's ctex Fandol path is unavailable in pdfTeX mode on this machine.
- The ctex founder fontset also fails because `FZSSK.TTF` is absent.
- `CJKutf8` with the installed Arphic `gbsn` Type1 font compiles reliably under pdfLaTeX.
- CJK bookmarks in hyperref fail under this pdfTeX/CJK combination; printed TOC and ordinary links remain reliable with bookmarks disabled.

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Check in `content.tex` | The normal LaTeX build remains independent of Pandoc. |
| Keep `make refresh` explicit | Markdown-to-LaTeX conversion is a source maintenance action, not part of PDF compilation. |
| Use natbib and plainnat | latexmk can resolve bibliography dependencies conventionally. |
| Ignore `build/*` except `.gitkeep` | Generated artifacts stay out of source tracking while the expected directory exists. |
| Unignore `docs/draft/**` in the repository root | The repository previously ignored all newly created documentation files. |
| Keep only the finite endpoint Gibbs bridge, probability-shape transport, and in-place field update in the mathematical line | This is sufficient to derive the method without making temperature a learned network coordinate. |
| Put exact KL, coupling, compatibility, and minimum-action derivations in appendices | The derivations remain checkable without interrupting the algorithmic narrative. |
| Treat new-task compute as bounded adaptation of the shared conditional field | This matches the intended deployment setting and avoids an unsupported zero-shot-only claim. |
| Do not condition the network on inverse temperature | Temperature is represented by repeated endpoint-tilt rounds; the model retains only generation time `t`. |
| Treat each endpoint as one deterministic expression | Multimodality belongs to the endpoint particle law, not to a semantic distribution inside one endpoint. |
| Use semantic distance only as bounded mobility | It changes how far a simplex region moves without requiring a semantic manifold, Jacobian lift, or second velocity field. |
| Define field correction by the corrected-path velocity residual | `Delta v = u_plus - v_k` gives a finite, directly trainable conditional modification. |
| Replace the previous field-correction calculus with endpoint projection | The exact tilt identity directly yields computable target samples; flow matching then gives the only required trainable loss. |
| Keep the original rollout source during projection | Permuting the resampled endpoint multiset preserves both endpoint mass and source lineage without introducing another sampling distribution. |
| Use semantics only in the pairing cost | It can make bad semantic regions move farther while leaving the reward-defined endpoint distribution unchanged. |

## Final Mathematical Spine
- Define the reward-tempered endpoint law.
- Divide two temperatures to obtain an exact finite tilt identity.
- Estimate that identity with self-normalized current-model samples, eliminating the partition function and endpoint density.
- Resample to obtain ordinary equal-weight target endpoints.
- Pair those endpoints with the original rollout sources and minimize one flow-matching loss.
- Under exact sampling and optimization, the learned field has the tilted endpoint law; repeated rounds accumulate the total inverse-temperature change.

## Superseding Finding: Endpoint Resampling Alone Is Not the Contribution
- A finite Gibbs tilt specifies the next endpoint marginal but does not specify how mass moves on the product simplex.
- The missing mathematical object is a bridge coupling selected by a semantic ground cost. Its minimum-action transport velocity is the endpoint correction.
- Keeping source identity and transporting the current endpoint yields a corrected source-endpoint coupling. Population flow matching projects this coupling into a full generation-time velocity field.
- The paper must prove this projection equivalence and, for small bridge steps, derive the field variation induced by the endpoint correction.

## Superseding Finding: Prescribed Temperature Path Replaces Endpoint OT
- DiffuCO does not obtain adjacent conditional probabilities from temperature marginals alone; it specifies a forward kernel and then derives a joint-path objective.
- The deterministic FM analogue starts from a prescribed marginal family
  `rho_t(dq) proportional to exp(-beta(t) U_D(q)) mu(dq)` and differentiates it.
- Centering the energy removes the partition function exactly:
  `partial_t rho_t = - beta_dot(t) (U_D - E_rho_t U_D) rho_t`.
- The corresponding probability flow satisfies a Fisher continuity equation. The marginal path determines only the weighted divergence of the velocity.
- Minimum Fisher kinetic energy selects a gradient velocity through a weighted Poisson equation. This is the useful OT/bridge principle; it does not require endpoint assignment or pairwise particle costs.
- The resulting variational loss uses only current-state energy values, a scalar centered baseline, and Fisher gradients. A standard FM square loss can distill the minimum-action teacher into the existing conditional field.
- The existing outer finite-temperature update is a numerical discretization of this continuous path, not a separate theory.
- Hard decoded reward defines the low-temperature law. Soft graph semantics and reachability supply state-dependent velocity features and must not redefine the endpoint energy.
- A smooth finite-time ODE requires an epsilon-soft endpoint/fiber lift; hard decoding remains the final projection.
- SDDS/DiffuCO supply KL and importance-sampling principles for an unnormalized discrete target; the flow-native endpoint lift, semantic bridge coupling, and bridge-to-field equivalence are the intended contribution.

## Current Model and Historical Constraints
- The public field is `v(q,D,t)` on a product simplex. It cannot use a route id, particle id, source id, or temperature input.
- Each endpoint deterministically decodes one complete trace. Multimodality belongs to the endpoint population, not to a blockwise mixture target.
- Historical direct GT-trace flow matching failed at the pure-noise end because equivalent trace families were collapsed into arbitrary deterministic routes.
- Historical same-particle Poisson correction specified a density derivative but did not solve the missing coupling problem across equivalent semantic modes.
- Full semantic execution inside every ODE step and high-dimensional semantic Jacobians are outside the acceptable cost envelope. Full-expression semantic descriptors may be computed once per endpoint population.

## Candidate Unified Mathematical Result
- Let the current endpoint law track a Gibbs law at inverse temperature `beta`. The exact finite ratio to `beta+eta` gives the next marginal from current-model samples.
- The Gibbs ratio determines only mass. A Kantorovich problem with fixed current and next marginals and a full-expression semantic pair cost selects how that mass moves.
- Because the semantic term appears only in the coupling cost, it cannot alter either marginal. It changes the transport plan and therefore the learned velocity, not the reward target.
- If the plan is Monge, its map `T` composes with the current endpoint map: `F_new,1 = T o F_old,1`. This preserves source identity and gives the exact next endpoint marginal.
- Varying the analytic source-endpoint bridge under the endpoint displacement gives the Eulerian field correction `partial_eta v = nabla_t J - nabla_J v`, with `J(0)=0` and `J(1)=g`. This is the bridge-to-field mathematical contribution.
- A finite residual target avoids explicit curvature/Jacobi computation while remaining a finite-difference realization of the same derivative.

## Flow-Native SDDS Correspondence
- Reverse KL on a flow endpoint law is the direct analogue of SDDS rKL-RL; forward KL uses self-normalized importance sampling from a full-support proposal, analogous to SDDS fKL-MC.
- The reverse-KL barycenter between the current endpoint law and the next Gibbs law is an exponential bridge. Under exact tracking it equals linear interpolation in inverse temperature.
- The forward-KL barycenter is a mixture bridge and therefore injects mass into target modes missing from the current model.
- Direct density-based KL requires a continuous non-atomic source and endpoint density evaluation. The practical bridge algorithm can avoid density evaluation under the tracking approximation by using the exact finite Gibbs ratio.

## Local Reference Audit
- DiffuCO defines the data-free target through Boltzmann free energy and trains a stochastic reverse diffusion by an upper bound on endpoint reverse KL using joint path KL.
- SDDS retains the same target and supplies two estimators: reverse-KL policy-gradient updates from model paths and forward-KL gradients estimated by self-normalized importance weights on path likelihoods.
- RL4FM proves that weighting endpoint demonstrations by a positive reward weight changes the learned endpoint density proportionally to that weight. It does not determine a source-to-endpoint coupling and cannot add mass outside the sampled support.
- OT-NFM shows that persistent non-independent coupling is essential for a direct flow-map parameterization; its theorem is not a proof that ordinary Eulerian flow matching always collapses. Its relevant lesson here is coupling consistency, not an endpoint-discovery mechanism.
- The old RASB draft already derived the DiffuCO path-KL line but split it into stochastic reverse discovery and deterministic flow distillation. The new manuscript will replace that split with a single variational bridge operator on the flow endpoint law.

## Representation Detail
- The active source construction is a high-entropy legal probability shape carrying a categorical token fingerprint. Some code paths add continuous random logits; the strict Monge theorem should assume a small continuous probability jitter so the source is non-atomic while preserving the token identity.
- Product-simplex Fisher geodesics are already analytic in square-root coordinates, so the bridge and teacher velocity require no new differential solver.

## User Clarification: SDDS Is a Derivation Template, Not the Flow Loss
- SDDS relies on stochastic diffusion joint likelihood, reverse kernels, and either policy-gradient or path-level importance ratios. These objects do not exist in the current deterministic FM parameterization.
- The transferable pattern is: start from an unnormalized temperature target, sample from the current parameter model, normalize a density ratio so the partition function cancels, then derive a trainable objective for that model class.
- For SFSR, the derived objective must be a fixed-source conditional FM loss, not an endpoint KL gradient.
- Naively reward-weighting the current source-endpoint coupling changes its source marginal to `d mu_w / d mu = w(F(q0))/E_rho w`. This violates the fixed noise prior except in the trivial constant-weight case.
- The correct construction is therefore: obtain the tilted endpoint marginal, recouple it to the original source marginal, and only then form the Fisher conditional FM or offset loss.
- Semantic OT is not an appended reward module. It appears because the fixed-source recoupling is non-unique; full-expression semantics selects among the admissible couplings.

## Issues Encountered
| Issue | Resolution |
|-------|------------|
| Long mixed Chinese/English tokens produced overfull boxes | Added CJK-aware spacing and tolerant paragraph layout; final log has no overfull boxes. |
| Legacy artifacts could be mistaken for the final result | Deleted all superseded manuscript/PDF/TeX artifacts; `build/main.pdf` is the sole canonical PDF. |

## Resources
- `docs/draft/README.md`
- `docs/draft/main.tex`
- `docs/draft/build/main.pdf`

## Minimal-Notation Rewrite
- The main text now uses q, p_t, E_D, mean energy, f, u, v_theta, and a_r as its recurring objects.
- The abstract mobility operator and named Poisson machinery were removed from the narrative. Their content is expressed by the row formula u_r = a_r B(q_r) grad f.
- The two executable losses are explicit: the particle bridge loss that solves for the reference velocity and the sphere-tangent regression loss that trains GraphVelocity.
- Semantic information enters only through the positive row scale a_r. The text states that this is a routing bias, not a theorem of pointwise monotonic speed.
- The algorithm follows rollout, hard evaluation, soft semantic scale, potential inner solve, teacher construction, field distillation, and rerollout.
- Density differentiation, the variational proof, self-normalized estimation, endpoint projection, and complexity remain in compact appendices.

## Single-Field Correction
- Generation time t and the annealing coordinate are the same variable. beta(t) prescribes the desired marginal at that time; it is not an outer optimization stage.
- One shared potential F(q,D,t) defines the velocity at every time. The training objective integrates the per-time bridge functional over randomly sampled t.
- The global excess objective equals the expected Fisher energy of the difference from the pointwise optimal velocity. This proves that joint-time training recovers all prescribed marginals without sequential field replacement.
- Sampling a target marginal p_t is a data-estimation problem, not a model-training loop. A p0-reversible Metropolis kernel cancels both p0 and the unknown partition function, leaving acceptance min(1, exp[-beta(t)(E_new-E_old)]).
- Current-flow rollouts can warm-start that marginal sampler. The sampler corrects the training states; it does not define the generative path and is not run during inference.
- The canonical theory uses one potential field. A practical shared encoder may add a direct tangent head and distill it jointly across random times, then discard the potential head at inference.

## Final Single-Field Result
- The manuscript now fixes the inverse temperature at time t to t beta_star. There is no separate temperature coordinate or temperature-conditioned model family.
- The one global objective samples tasks and t uniformly and trains one F_theta(q,D,t).
- The excess-risk identity proves that the global loss gap is the average row-wise Fisher energy of F_theta minus the per-time optimum.
- The terminal expression law suppresses an expression with excess error Delta by exp(-beta_star Delta), while retaining multiple equal-error expressions.
- Low-temperature sampling is separated from field learning. Source SNIS is the simple estimator; a p0-reversible fixed-time Metropolis kernel is an optional correction whose acceptance contains only the energy difference.
- The core algorithm deploys the potential gradient directly. The GraphVelocity tangent head is an optional jointly trained compatibility head, not a second stage.
- Independent mathematical and narrative audits confirmed the signs, excess-risk proof, Metropolis detailed balance, covariance estimator, and removal of the outer temperature loop.

## Fixed-Graph Representation Correction
- The active state is a fixed symbolic DAG determined by the task input count, depth, and primitive set. Operator identities and legal source nodes are fixed by `GraphSpec`; only incoming-edge probabilities are dynamic.
- A code-level `row` is only the normalization group for one operator argument slot, plus one root selector group. It is not a sequence token or construction action. The clearer term is `incoming-edge group`.
- The soft executor recursively mixes source-node probe outputs at each argument slot, applies the fixed operator, and returns the root probe-output vector. This is a differentiable relaxation, not generally the exact expectation of a randomly decoded hard graph.
- Current `row_mobility` is global soft-root correlation error multiplied by approximate root reachability. It is not a local semantic Jacobian, and `candidate_edge_curves` only recomputes the immediately affected operator rather than the complete downstream root consequence.

## Why DiffuCO Has a Simpler Objective
- DiffuCO explicitly chooses a forward Markov path and a factorized reverse path. Endpoint reverse KL is upper-bounded by joint path KL, whose log density decomposes into local transition, entropy, and endpoint-energy terms.
- Its apparent simplicity also uses a product mean-field reverse conditional and QUBO closed forms. Temperature marginals alone do not imply those conditionals.
- A deterministic marginal path fixes only `div(p_t u_t)`, not the full velocity. Therefore a flow method needs either an explicitly chosen coupling, a stochastic generator, or a gauge-selection principle such as minimum action. This underdetermination is the source of the extra derivation.
- Endpoint or particle assignment OT is unnecessary. The Eulerian minimum-action problem gives a local Poisson/potential formulation without an `N x N` coupling matrix.

## Semantic-Consequence Geometry
- In square-root coordinates `s_e = sqrt(q_e)`, each incoming-edge group lies on a positive sphere and legal velocities satisfy `s_g^T u_g = 0`. This matches the current implementation and removes the need to expose the row index, heuristic mobility, or the categorical inverse-Fisher matrix in the main derivation.
- Let `S_D(s)` be the fixed soft graph's root probe-output vector and `V_D(s) = 1/2 ||S_D(s)-y||_W^2`. Its tangent gradient `c_D = grad_M V_D` is computable by differentiating the fixed executor.
- For a small step, `V_D(s + dt u) = V_D(s) + dt c_D^T u + O(dt^2)`. Thus `c_D^T u` is the exact first-order semantic consequence of a probability-edge velocity.
- The prescribed Gibbs path fixes the population-average semantic derivative: `d E_p[V_D] / dt = -beta_star Cov_p(V_D,E_D)`. Any extra semantic condition must respect this compatibility and therefore must be local rather than another global average constraint.
- A compatible desired local rate is `h_t(s) = m_t - kappa (V_D(s)-E_p[V_D])`, with `m_t = -beta_star Cov_p(V_D,E_D)`. It requests faster semantic descent in high-error regions while preserving the average derivative required by the marginal bridge.
- The proposed canonical velocity minimizes `E_p[1/2 ||u||^2 + lambda/2 (c_D^T u-h_t)^2]` subject to the bridge continuity equation. The first term removes semantically invisible circulation; the second selects routes by their computable root-level consequence.
- The semantic rate must pair the ordinary tangent covector `b = grad_s V` with velocity as `b^T u`. If a nonidentity mobility `M` is retained, using the Riemannian gradient requires the metric pairing instead; the main text should avoid this extra convention by using square-root sphere coordinates.
- The potential is not assumed. It is the Lagrange multiplier of the continuity constraint. On the sphere tangent, with `G=(I+lambda b b^T)^{-1}`, stationarity gives `u=G(grad F+lambda h b)`. The rank-one inverse is analytic, so this semantic correction does not require a dense OT or Jacobian solve.
- A hard pointwise semantic-rate constraint is not generally feasible, even when its population mean is compatible with the bridge. It should remain a finite soft penalty. The continuity equation stays hard and therefore the semantic term selects a route without changing the prescribed marginal law.
- To reduce population statistics, an exactly mean-compatible target can be written directly as `h=-g V-kappa(V-E_p V)`, where `g=beta_star(E-Ebar)`. It adds only the scalar mean of `V`; setting `kappa=0` needs no extra statistic beyond the bridge energy mean.

## Related Work: Annealed Distributions to Velocity Fields
- Heng, Doucet, and Pokern, `Gibbs flow for approximate transport with applications to Bayesian computation` (2015; arXiv:1509.08787), constructs an ODE velocity along a path between reference and target using full conditional distributions. The velocity is tractable only after a coordinate/conditional approximation, and the resulting approximate flow is corrected or evaluated inside SMC. It is the earliest direct close analogue found so far.
- Maurais and Marzouk, `Sampling in Unit Time with Kernel Fisher-Rao Flow` (ICML 2024; arXiv:2401.03892), is a close precedent. It starts from an unnormalized target/reference density ratio, follows their geometric mixture, derives a mean-field ODE by solving a Poisson equation, and uses an RKHS ansatz to make the velocity tractable. The exact mean-field construction and its finite interacting-particle approximation must be distinguished.
- Arbel, Matthews, and Doucet, `Annealed Flow Transport Monte Carlo` (2021; arXiv:2102.07501), learns normalizing-flow transports between successive annealed targets inside AIS/SMC. It provides sampling consistency through the Monte Carlo correction, not a single exact time-conditioned deterministic field whose every marginal is prescribed.
- Matthews et al., `Continual Repeated Annealed Flow Transport Monte Carlo` (2022; arXiv:2201.13117), trains successive annealing transports by local KL objectives estimated from SMC particles. It is relevant computationally but retains an outer sequence of annealing transports, unlike the intended single-field formulation.
- These works show that the core `geometric tilt -> continuity/Poisson equation -> velocity approximation` line already exists in sampling. Novelty cannot be claimed for that generic derivation alone; SFSR-specific work must lie in the fixed symbolic probability graph, task conditioning, discrete hard-energy fibers, and computable semantic-consequence selection of the otherwise nonunique velocity.
- KFRFlow uses the exact path `pi_t proportional pi_0^(1-t) pi_1^t`, differentiates it, and obtains `-div(pi_t v_t)=pi_t(log(pi_1/pi_0)-E log(pi_1/pi_0))`. Minimum Euclidean kinetic energy yields `v_t=grad u_t` and a weighted Poisson equation. This is mathematically the same upper-level skeleton as the current prescribed-temperature derivation.
- KFRFlow's RKHS restriction makes the Poisson solve finite but changes exact transport into an approximation: the paper explicitly says the law of its mean-field ODE is approximately the prescribed path unless the function class is sufficient. Finite particles add Monte Carlo error and kernel matrix solves.
- Gibbs flow explicitly notes that the multivariate exact velocity involves integrals up to the full dimension. It replaces them by flows matching one-dimensional/full conditional distributions. This gains tractability but no longer guarantees the exact joint path; the paper bounds the resulting Liouville residual/error and uses the approximate flow inside SMC.
- Gibbs flow therefore supplies a useful warning for SFSR: per-edge or per-group conditional semantic updates can be cheap while failing to coordinate the joint symbolic graph. A full-root VJP preserves joint downstream dependence more faithfully than independent groupwise conditional flows.
- KFRFlow explicitly formulates the unique minimum-Euclidean-kinetic-energy solution of the geometric-path continuity equation before its RKHS approximation. Its exact functional problem is therefore essentially the same as the current potential derivation; the RKHS/particle approximation, not the Poisson equation itself, is its method-specific contribution.
- Additional close references identified from KFRFlow's primary bibliography are Wang and Nuesken, `Measure transport with kernel mean embeddings` (arXiv:2401.12967); Tian, Panda, and Lin, `Liouville Flow Importance Sampler` (ICML 2024); Vargas et al., `Transport meets Variational Inference: Controlled Monte Carlo Diffusions` (ICLR 2024); and Vargas, Grathwohl, and Doucet, `Denoising Diffusion Samplers` (ICLR 2023). Their exact relevance still requires primary-text verification before inclusion in the final comparison.
- Wang and Nuesken's primary abstract confirms a family of interacting particle systems that bridge prior and posterior through kernel mean embeddings, estimate the target score implicitly, and admit a regression-type variational formulation. It is another particle/kernel approximation to the same annealed-transport problem, not a simple amortized conditional FM result.
- The ICML proceedings page verifies `Liouville Flow Importance Sampler` by Tian, Panda, and Lin (PMLR 235, 2024); its exact method will be checked from the primary PDF before comparison.
- LFIS is the closest verified precedent for a neural direct-velocity loss. For an unnormalized prescribed path it derives `[div + score] . v = -partial_t centered_log_density` and trains the squared pointwise residual with automatic differentiation.
- LFIS proves existence but explicitly states non-uniqueness in dimension at least two. It trains fields sequentially at discrete times because later target-marginal samples are obtained by earlier learned fields, and it accumulates the PDE residual along trajectories as an importance weight when the learned flow is imperfect.
- LFIS requires the target score, velocity divergence, mixed input/parameter derivatives, and large target-time sample estimates; its experiments use up to `5e4` samples for the centered time derivative at one time. This is not a cheap fit for hard-decoded, piecewise-constant SFSR energy, but its residual/importance-correction logic is directly relevant.
- The primary LFIS paper itself traces its governing equation to Vaikuntanathan and Jarzynski (2008), Gibbs flow, and AFT, reinforcing that the general annealed Liouville equation is established prior work.

## Related Work: Stochastic Interpolation to Deterministic Flow
- Albergo, Boffi, and Vanden-Eijnden, `Stochastic Interpolants: A Unifying Framework for Flows and Diffusions` (2023; arXiv:2303.08797), proves that a chosen random interpolant between two endpoint laws has a density satisfying both a transport equation and tunable forward/backward Fokker-Planck equations. Its deterministic current velocity and stochastic drifts are learned as conditional-expectation minimizers of simple quadratic losses.
- This supplies a principled diffusion-to-flow conversion only after an interpolant and endpoint coupling are specified and sampleable. It does not derive the unknown velocity of an arbitrary prescribed Gibbs marginal family from those marginals alone.
- The stochastic-interpolant route can make the regression loss simple, but for SFSR it moves the hard question into how to sample low-temperature endpoints or path pairs without collapsing equivalent expression families.
- A typical stochastic interpolant has the form `X_t=I(t,X_0,X_1)+gamma(t)Z`. Its current velocity is `b_t(x)=E[partial_t I + gamma_dot Z | X_t=x]`, hence the quadratic regression target is sampleable when `(X_0,X_1,Z)` is sampleable. The deterministic ODE and a family of SDEs then share the same interpolant marginals at population optimum.
- This is not an automatic solver for the prescribed geometric-temperature family. The law of `X_t` is induced by the chosen interpolant; it generally differs from `p_0 exp(-beta(t)E)/Z`. To obtain that exact family, one would need a path sampler/coupling whose one-time laws already equal those tempered targets, or still solve the corresponding continuity/Fokker-Planck problem.
- Annealed Flow Transport's continuous limit contains an exact deterministic flow only in an idealized expressive-control limit. The practical algorithm learns separate incremental normalizing flows and relies on SMC importance/resampling/MCMC corrections, so it does not remove the outer annealing architecture intended to be avoided here.
- For a chosen stochastic interpolant, the exact current velocity is `b(t,x)=E[dX_t/dt | X_t=x]`, and the associated regression objective differs from `1/2 E||b_hat-b||^2` only by a constant. Thus diffusion-to-flow conversion can indeed yield a simple FM-like loss, but only when samples of the complete interpolant tuple are available.
- The primary theorem confirms the exact regression form: `L(b_hat)=E[1/2|b_hat(t,X_t)|^2-dot X_t . b_hat(t,X_t)]`; its unique population minimizer is the conditional current velocity. This is the cleanest available answer to the user's random-interpolation question.
- Potaptchik, Lee, and Albergo, `Tilt Matching for Scalable Sampling and Fine-Tuning` (arXiv:2512.21829), is an even more direct recent endpoint-reward-tilt construction. It updates a stochastic-interpolant velocity toward a reward-tilted endpoint through conditional exponential weighting/cumulants without reward gradients or trajectory backpropagation.
- Tilt Matching retains separate transport time and tilt strength. Its induced intermediate law is the chosen interpolant's law under endpoint reweighting, not the prescribed same-state geometric temperature path. It is therefore a strong alternative if SFSR relaxes that exact intermediate-marginal requirement, but not an equivalent derivation under the current requirement.
- Tilt Matching's exact Esscher identity is `b_{t,a+h}(x)=E[dot I_t^a exp(h r(X_1^a)) | I_t^a=x] / E[exp(h r(X_1^a)) | I_t^a=x]`; differentiating in tilt gives the conditional covariance between path velocity and endpoint reward. Its implicit fixed-point regression captures the entire cumulant expansion for finite tilt steps.
- The induced marginal is explicitly `rho_{t,a}(x) proportional rho_{t,0}(x) E[exp(a r(X_1)) | I_t=x]`. This formula proves, rather than merely suggests, that Tilt Matching's path is generally not the statewise Gibbs family `rho_0(x) exp(beta(t)r(x))`.
- For a particular diffusion coefficient, Tilt Matching's drift equals the probability-flow ODE of the endpoint Doob transform. This is the cleanest verified bridge between endpoint reward tilting, stochastic control, stochastic interpolation, and a deterministic field.
- Ding et al., `Sampling via Foellmer Flow` (arXiv:2311.03660), gives a unit-time ODE from a Gaussian reference to an unnormalized target with velocity evaluated analytically or by Gaussian Monte Carlo. It avoids target samples and OT, but uses the Foellmer/Gaussian interpolation and repeated target-density evaluations rather than the prescribed Gibbs temperature path.
- Woo and Ahn, `Iterated Energy-based Flow Matching for Sampling from Boltzmann Densities` (arXiv:2408.16249), constructs a marginal FM field from energy-weighted conditional velocities and estimates it with nested Monte Carlo. It is directly relevant as a simulation-free random-interpolation alternative; finite-sample ratio estimates introduce bias/variance, and the induced conditional path is not automatically the prescribed same-state Gibbs family.
- Albergo and Vanden-Eijnden, `NETS: A Non-Equilibrium Transport Sampler` (arXiv:2410.02711), augments an annealed stochastic process with a learned transport drift and retains Jarzynski/AIS weights for unbiasedness. It shows that adding diffusion can improve exploration and correction, but does not remove the transport equation.
- Song et al.'s probability-flow ODE identity converts an SDE with known marginals into an ODE using `v=f-(1/2)a score` (plus the diffusion-divergence correction for state-dependent `a`). It is exact only with the true score and an already constructed stochastic path.
- Diffusion Schrödinger Bridge Matching and simulation-free SB via score/flow matching use Markovian projections or conditional bridge regressions to retain a chosen bridge mixture's one-time marginals. They avoid a dense dynamic OT solve only when the endpoint coupling/bridge samples are already available; the true Schrödinger bridge still requires entropic OT or iterative projections.

## NETS Equation-Level Finding
- NETS writes the perfect added transport drift as the same annealed continuity equation used by KFRFlow/LFIS. An arbitrary approximate drift can be combined with annealed Langevin noise and an accumulated Jarzynski weight to retain unbiased estimates.
- NETS offers both an off-policy PINN residual and an Action-Matching potential loss. The former requires divergence and target score; the latter avoids explicit target score but requires correct samples from every annealed marginal. Diffusion improves exploration and enables correction, but cannot determine the missing transport current by itself.

## Additional Verified Transport Approximations
- Nuesken, `Stein transport for Bayesian inference` (arXiv:2409.01464), pushes particles along a predefined tempered curve using an RKHS vector field derived by kernel ridge regression/Stein geometry. It reaches finite time but incurs regularization and finite-particle approximation errors.
- Neklyudov et al., `Action Matching: Learning Stochastic Dynamics from Samples` (ICML 2023), learns minimum-action potentials from samples of time marginals with a simple objective. Its simplicity assumes access to samples from the intermediate and endpoint distributions, which is exactly the unavailable object in GT-free low-temperature SFSR.

## General-Manifold Precedent
- Chen and Lipman, `Flow Matching on General Geometries` (2023; arXiv:2302.03660), develops Riemannian Flow Matching on manifolds using geometry-dependent conditional paths/target fields. It supports expressing the upper SFSR theory on a general state manifold, while the fixed product-simplex/sphere construction remains a specialization.
- Riemannian FM still needs a chosen conditional path or premetric. It does not make an unnormalized reward-tempered marginal family determine a unique velocity for free.

## Primary-Source Verification
- Verified titles, authors, dates, and abstracts directly from arXiv pages for arXiv:2401.03892, 2102.07501, 2303.08797, and 1509.08787.

## Executor Audit: Preliminary
- `GraphVelocityConfig.probe_count` defaults to 8. Every `GraphVelocity._encode_edges` call invokes `execute_soft_graph` before constructing edge features, so the current field already pays for one whole-graph soft semantic forward pass per ODE/model evaluation.
- `SoftGraphOutput` materializes three packed tensors: `node_values[P,N]` for every fixed graph node, `row_arguments[P,R]` for every argument-slot incoming-edge group, and `root_values[P,B]` for every graph in the batch. The information needed for downstream full-root differentiation is already present in the autograd graph.
- The current `candidate_edge_curves[P,M]` adds a per-edge semantic tensor but only recomputes the immediately affected operator. It is more memory-intensive than the core node/slot tensors and is not a full downstream root consequence.
- The active large configurations use 5 layers, 12 fixed primitives, 1--5 variables, and only 4 probes. Hence node semantics are intentionally low-dimensional task signatures, not execution on all 100 training points.
- `_node_tokens` already consumes every node's `P`-vector and computes normalized shape, mean, standard deviation, correlation to target, NMSE, and finiteness. The model therefore already exposes and uses all fixed-node semantics, not only the root.
- The dominant current field cost is likely the edge GNN and per-edge candidate tensor, both scaling with packed edges and hidden width. Replacing local `candidate_edge_curves[P,M]` with one scalar full-root VJP would not require a per-edge forward execution and may reduce semantic-feature memory, though it adds one reverse-mode pass.
- No repository-local Python environment with PyTorch is available on the current shell path; `/usr/bin/python3` cannot import torch. Runtime microbenchmarks cannot be executed here, so the cost audit must use exact tensor shapes and operation counts from code rather than fabricated timings.
- For the active 5-layer/12-primitive graph there are 8 unary and 4 binary primitives. With `n` input variables, one graph has `N=n+62` nodes, `R=81` incoming-edge groups, and `M=32n+820` candidate edges. For `n=1..5`, this is only 63--67 nodes and 852--980 edges.
- With `P=4`, the core semantic state per graph is roughly `P(N+R)=576..592` floats, while `candidate_edge_curves` uses `P M=3408..3920` floats. The edge GNN's hidden tensors use `O(MH)` values (e.g. roughly 55k--63k floats at `H=64`), so all-node soft semantics are not the dominant tensor cost.

## Expression-Space Meaning of the Soft Executor
- An auxiliary expression distribution can be defined by independently drawing one candidate edge in each incoming-edge group, `C_g ~ Cat(q_g)`, then hard-decoding/pruning the resulting configuration. Its induced expression mass is `mu_q(z)=sum_{c:decode(c)=z} product_g q_g[c_g]`.
- The model's actual generative law is not `mu_q`: the ODE induces a population law over `q`, and each endpoint is decoded by argmax. `mu_q` is only a useful auxiliary interpretation of uncertainty inside one soft state.
- The code's soft executor is generally not `E_{z~mu_q}[f_z(X)]`. It computes each argument mean and then applies the operator. For a square node, `(q a+(1-q)b)^2` differs from `q a^2+(1-q)b^2` by the omitted variance; for multiplication it omits covariance. Nonlinear/shared subgraphs make exact recursive expectation require higher joint moments or exponential enumeration.
- The correct mathematical interpretation is a differentiable fuzzy circuit or repeated zeroth-order moment closure: each intermediate random semantic distribution is projected to its mean before the next operator. It is exact for suitable affine cases and converges to hard semantics as all relevant groups become one-hot.
- The exact auxiliary semantic expectation can be estimated by hard-expression Monte Carlo. Its directional derivative has a score-function form, avoiding an explicit Jacobian, but this adds sampling variance and should be used as a diagnostic/fallback or training-only correction rather than at every ODE step by default.

## General-Manifold Semantic Minimum Action
- Let `rho_t = rho_0 exp(alpha(t) R) / Z_t` on a Riemannian state manifold and `Phi:M->H` be any differentiable semantic map. The upper theory needs only the log tilt `R`; it need not define a domain-specific fitness.
- With `s_t=alpha_dot(R-E[R])`, exact marginals require `partial_t rho + div(rho u)=0`, equivalently `-div(rho u)=s_t rho`.
- The semantic pullback action `1/2 E[||u||_g^2 + lambda ||D Phi[u]||_h^2]` defines `A=I+lambda D Phi^* D Phi`. Constrained variation gives `u=A^{-1} grad F` and the score-free potential objective `J(F)=1/2 E[<grad F,A^{-1}grad F>] - E[s_t F]`.
- This metric-only semantic term does not point toward a semantic target. Because exact `rho_t` already fixes `Phi_# rho_t`, it selects the least wasteful semantic lift: less backtracking/cancellation and cheaper movement along semantic fibers.
- A directed target current `eta_t` gives `u=A^{-1}(grad F+lambda D Phi^* eta_t)`. Pointwise hard matching requires both `eta_t` to lie in the range of `D Phi` and a residual lift in `ker D Phi` that satisfies continuity. The weak necessary condition is `E[df(eta_t)] = alpha_dot Cov(f o Phi,R)` for every smooth semantic test function `f`.
- In finite semantic dimension, Woodbury reduces `A^{-1}` to a semantic-space solve. A primal saddle formulation can instead use one `D Phi[u]` JVP and avoid explicit Jacobians/inverses.

## Final Research Judgment
- If every generation time must equal the prescribed Gibbs/geometric tilt, the correct line is continuity/Liouville plus a velocity gauge such as semantic minimum action. KFRFlow and LFIS are the closest precedents; no random interpolation yields a free FM MSE for arbitrary prescribed marginals.
- If only the tilted endpoint is fixed and the intermediate path may be interpolant-induced, Tilt Matching is the cleaner and cheaper modern route. Its Esscher/covariance update and implicit fixed-point loss avoid OT and reward gradients, but it changes the intermediate marginal claim.
- For the current graph, default to the existing soft semantic map plus a reused scalar VJP or a velocity JVP. Use 4--16 active-ancestry hard-expression samples periodically to measure/correct moment-closure bias; do not replace every ODE evaluation with high-variance hard Monte Carlo.

## Revision Intake: Active Repository Contract
- The active research mainline is now `scripts/train_graph_mainline.py` with `configs/train/graph_semantic_annealing.yaml`; the old `train_graph_flow.py` and annealed-Poisson config are no longer the authoritative implementation mapping.
- The repository explicitly forbids adding another graph, planner, matching, diffusion, mutation, or archive implementation. The manuscript rewrite must describe changes within the existing probability-edge graph and current mainline only.
- The canonical draft package remains `docs/draft/theory.md -> content.tex -> main.tex`, with `build/main.pdf` as the sole PDF output.
- The current bibliography does not yet contain Gibbs Flow, KFRFlow, NETS, Tilt Matching, LFIS, Stochastic Interpolants, Action Matching, or the early Jarzynski/escort-flow source. These must be added with verified primary metadata before the rewrite can make its positioning claims.
- `main.tex` still titles the work as a generic single-field annealed FM note. The revised title should foreground semantic minimum-action transport on symbolic probability graphs, while retaining one time-conditioned field.
- The established build is conventional and should remain unchanged: Markdown is refreshed to checked-in `content.tex`, then pdfLaTeX/natbib builds `build/main.pdf` through the Makefile.

## Current Draft Problems to Remove
- The manuscript still describes `categorical rows`, token identity in the source, heuristic `a_r`, reachability mobility, and `B(q_r)` as the main geometry. This conflicts with the verified fixed symbolic graph and the desired general-manifold semantic differential.
- The semantic section currently treats a global soft-root error times reachability as the only semantic mechanism. It neither represents full-root edge consequence nor derives a semantic-space constraint.
- The current implementation table is stale: it says the potential head and marginal sampler do not exist and references obsolete candidate-aligned cache changes. It must be remapped to the active mainline before publication.
- The source-SNIS plus fixed-time Metropolis material occupies too much of the main narrative relative to the mathematical contribution. Sampling estimators should follow the field derivation and secondary proofs should move to appendices.
- The new manuscript should retain the valid single-time Gibbs path, continuity equation, score-free potential idea, all-time excess-risk theorem, and endpoint expression-family law, while replacing the row-mobility geometry with a semantic pullback metric.

## Search Infrastructure Note
- The integrated browser search endpoint returned service-level 404 errors, and Crossref/OpenAlex mostly returned 429. Semantic Scholar direct metadata succeeded for some exact-title queries. All included claims still require verification against the primary arXiv, proceedings, or journal pages before final synthesis.

## Revision Architecture Locked
- The revised manuscript has one deployment theory: `unnormalized log tilt -> prescribed marginal bridge -> continuity equation -> semantic pushforward identity -> semantic pullback minimum action -> potential loss -> VJP/JVP estimator`.
- The active state is a fixed symbolic DAG with 81 argument/root incoming-edge probability groups in the current five-layer configuration. The manuscript must not describe this as sequential token or action prediction.
- The hard decoder partitions the state manifold into expression cells. If the log tilt depends only on the decoded expression, the bridge changes cell masses but preserves the source conditional law inside each cell; this is the precise family-level replacement for a single GT trace.
- The soft executor is a differentiable barycentric graph relaxation, not the exact semantic expectation of an independently sampled hard-expression law. Its differential is nevertheless the exact first-order semantic consequence of the relaxed graph.
- The primary semantic action uses `A = I + lambda D Phi^* D Phi`. Its potential loss eliminates the unknown normalizer, target score, velocity divergence, particle assignment, and kernel matrix solve.
- The default practical approximation is a rank-one semantic discrepancy VJP. The full low-dimensional root map remains available through Woodbury with one JVP, one semantic-space solve, and one VJP.
- The active code already contains `GraphPotential` and one whole-graph soft execution per field call. It does not yet implement the proposed full-root pullback metric, direct-head distillation, fixed-time MCMC, Jarzynski correction, or hard-expression Monte Carlo calibration; the manuscript must label these as proposed rather than present functionality.
- Source SNIS is currently exact only when `rollout_steps = 0`, which the active config satisfies. If states are rolled out before weighting, proposal-density correction is required.

## Final Theory Result
- The final velocity gauge is a local positive-definite semantic mobility, not the earlier semantic-resistance metric or a fitted conservative offset:
  `M_V = I + eta(V) (grad V tensor grad V)/(epsilon + ||grad V||^2)`.
- Minimum `M_V^{-1}` action subject to the prescribed continuity equation gives `u = M_V grad F` and a single score-free potential loss.
- A new no-go result shows that any scalar linear correction `h(V)dV[u]` is fixed by the continuity equation and can be absorbed into the potential. It cannot alter the population optimum; this removes the invalid particle-moment-dependent algorithm.
- The deployed field is local in `(s,D,t)`. Training may use a task source bank, but inference needs no population moments.
- The finite-bank estimator is defined in two levels: weights and centered tilt over a reusable bank of size `B`, then categorical resampling of a network minibatch of size `N`.
- Low-ESS correction is a resample--move construction. Source weights are discarded after a `rho_t`-invariant pCN-MH move; moved particles are used with equal weights.
- The theoretical integrator uses a smooth positivity-preserving multiplicative retraction. The active clamp-plus-normalize RK2 remains a documented numerical approximation.
- The final contribution boundary is explicit: geometric tilt, continuity, and ordinary Poisson action are prior work; the SFSR-specific pieces are decoder-cell family laws, the fixed symbolic semantic chart, local semantic mobility, and the score-free bank estimator.

## Two-Branch Rewrite: Final Decisions (2026-07-15)
- The previous one-primary-method architecture is superseded. The manuscript now presents two separate, valid targets: a prescribed full marginal bridge and an endpoint-only tilt of an existing interpolant field.
- The common state is a point on a discrete probability manifold, with densities defined relative to a fixed reference volume. Semantic geometry changes the transport action but not the reward-tilted target measure.
- Branch A derives `partial_t rho = beta_dot (R-E[R]) rho`, the manifold continuity equation, minimum inverse-metric action, the potential equation, and the normalizer-free loss. Its excess loss is exactly the squared velocity error.
- Branch B derives the exact finite Esscher velocity increment and a reward-weighted residual FM loss. The population minimizer is `v_new-v_old`; the small-step limit is the conditional velocity--reward covariance.
- The SR specialization uses the full-root soft semantic differential `J` and semantic mobility `M = I + gamma J^T W J`. The action metric is `M^{-1}`, so directions with larger semantic consequence receive larger mobility rather than an arbitrary scalar reward multiplier.
- The semantic pushforward identity connects the spaces without estimating a semantic density: `d E[f(S)]/dt = E[grad f(S)^T Jv] = beta_dot Cov(f(S),R)`.
- Branch A is implemented by a shared task/time-conditioned potential loss or an optional finite-basis IPS teacher. Branch B is implemented by a frozen reference field plus a small additive delta head, with bounded unseen-task adaptation.
- The active code already supplies product-sphere constraints and one whole-graph soft execution. It still needs the full-root JVP/VJP mobility and the endpoint-tilt delta head; these are labeled as proposed changes, not existing features.
- The final manuscript deliberately omits the previous survey-like Gibbs/LFIS/NETS digressions, particle recoupling, pCN details, and auxiliary no-go theorem from the main line.

## Theory Reset from the 2026-07-15 Estimator Failures

- The current manuscript still treats an outer density over probability states as the object to transport. That choice recreates the hard part of KFRFlow: a prescribed marginal family, a continuity equation, and a potential/particle approximation. The endpoint branch similarly inherits Tilt Matching's interpolant identity. The project-specific residual geometry sits between two borrowed outer constructions instead of replacing them.
- Experiments isolate the practical failure. The complete-expression score estimator is unbiased but unusable at current dimension and budget: independent K=8 directions are nearly orthogonal, while K near 1024 is needed for partial stability. A scalar residual critic does not identify its Fisher gradient, and a population-dependent IPS teacher cannot be distilled without loss into a field that sees only one state and one task.
- Conditional completion and coherent-path interventions repair local semantic direction estimation, but they should serve as local geometry probes. They should not become endpoint assignments, hidden routes, or a second particle population.
- The new mathematical target is therefore a gradient dynamics on the discrete probability manifold itself. Reward must define the energy differential and a reward-sensitive metric/mobility; the integral curves should create the annealing path. No terminal density, prescribed intermediate marginal, partition function, Poisson potential, or endpoint coupling should be required by the primary construction.
- The promising structural fact is that Fisher--Rao gradient ascent of expected reward on a full categorical simplex is replicator dynamics. Its integral curve is the exponential reward tilt of the reference law. A reward-dependent conformal rescaling changes only the clock, so inverse temperature can be an endogenous accumulated time rather than a network input.
- On the fixed symbolic product manifold, the full-simplex replicator field must be projected onto the parameterized family. The resulting block conditional advantages are the exact tangent projection, while conditional completions and coherent secants estimate that projection with far lower variance than one-shot REINFORCE.
- Outer source particles and inner probes now have distinct mathematical roles. Source particles represent basins and provide a task-conditioned empirical chart of the current reward landscape. Inner interventions estimate local tangent responses and mobility. A shared set-conditioned reaction operator can learn how to modify a field from those observations without memorizing one field per task.

## Primary Literature and New Diagnostic Evidence

- Harper's replicator/information-geometry derivation confirms the canonical full-simplex field `p_dot(x)=p(x)(R(x)-E_p R)`. For fixed task reward its integral curve is an exponential family, so `p_beta(x) proportional p_0(x) exp(beta R(x))` can be derived from the manifold dynamics instead of postulated as a terminal or marginal law.
- Riemannian Flow Matching on General Geometries still assumes a target distribution and a chosen conditional path/premetric. Fisher Flow Matching and E-geodesic Flow Matching place categorical/product-simplex states on Fisher geometry, but they likewise regress endpoint-conditioned geodesics. They do not derive reward annealing from an unnormalized black-box reward.
- E-geodesic Flow Matching is especially close at the representation level: it studies a product assignment manifold embedded in the simplex of joint discrete laws. The SFSR novelty cannot be “product simplex plus Fisher flow”; it must lie in reward-generated dynamics, black-box coherent tangent probes, and task-conditioned reaction updates without target samples.
- The exact small-graph gate validates conditional completion as an estimator: at 16 contexts its exact-gradient cosine is 0.885 and cross-seed cosine is 0.773, versus 0.599/0.338 for raw score. The deterministic deep target also raises the complete-trace probability by 1.37x while all learnable active edges rise and inactive rows stay zero.
- The same estimator is not yet a practical global algorithm. On eight unseen tasks, two local conditional-completion steps improve mean expected fitted R2 by about 0.025 over no update but leave best-of-population R2 and task success unchanged, while requiring roughly one to two thousand hard graph evaluations per task/step in the present implementation.
- These results support the new division of labor: conditional completion supplies low-variance directional labels on selected coherent subspaces; the learned reaction operator must amortize them. The probes cannot be executed exhaustively at every ODE call.

## Current Implementation Boundary for the New Dynamics

- The active graph state already supplies the required product-simplex/square-root-sphere geometry, tangent projection, log map, Fisher distance, positive retraction, complete-choice sampling, hard decoding, active-row masks, fitted reward evaluation, and a task DeepSets encoder.
- `estimate_conditional_completion_residual` currently re-evaluates every legal action for each selected active row and shared context. It proves the estimator concept but does not cache the unaffected graph prefix/downstream path; this explains the thousand-scale hard evaluations in unseen-task probes.
- `semantic_fisher_descent_step` already implements a trust-region sphere retraction, but it updates directly from an estimated residual gradient. The redesigned algorithm should instead assemble an analytic free-energy reaction from predicted conditional rewards and a bounded SPD semantic mobility, then retract that legal tangent velocity.
- The current scalar residual critic is the wrong learned object for this theory. A consequence head should predict conditional reward differences or coherent directional responses; the analytic Fisher/free-energy formula should convert them into velocity.
- The existing task set encoder can be extended into a shared reaction context. To avoid the prior IPS observability error, any population statistic used during field modification must remain an explicit set input or be stored in a task adapter; it cannot disappear when the deployed field is evaluated.

## Locked intrinsic reaction theory

- Let a complete hard graph choice be `C` and let the fixed probability graph induce `P_q(C)=prod_g q_{g,C_g}`. Even though the symbolic executor and fitted reward are not differentiable as programs, `J_D(q)=E_{P_q}R_D(C)` is a finite multilinear polynomial in the categorical probabilities. Its first and mixed second derivatives are therefore exact conditional hard-graph consequences; no symbol-node derivative is required.
- On the full complete-choice simplex, use the unnormalized free energy `F_B(p)=KL(p||p_ref)-B E_p R_D`. Its Fisher--Rao gradient flow is autonomous, eliminates the unknown normalizer by centering, and from the reference follows `p_t proportional p_ref exp(B(1-exp(-t))R_D)`. This is the prior mother flow and supplies the high-to-low-temperature interpretation, not the claimed novelty.
- Pulling the full Fisher metric back through the product law gives exactly the rowwise categorical Fisher metric. Orthogonal projection of the full reward reaction gives the conditional reward advantages. The KL force is already additive, so the only projection loss is the higher-order reward interaction residual.
- If `mu_gk=E[R_D(C)|C_g=k]`, the product free-energy gradient is `g_gk=q_gk[(log(q_gk/q0_gk)-row_mean)-B(mu_gk-J)]`. The intrinsic flow is `q_dot=-g`; it dissipates free energy and has mean-field fixed point `q_gk proportional q0_gk exp(B mu_gk(q))`.
- The exact interaction decomposition is `R-J=sum_g(mu_g(C_g)-J)+epsilon`. Under the product law the terms are orthogonal, so `Var(R)=sum_g Var(mu_g(C_g))+E epsilon^2`. The squared Fisher projection error of the reward force is `B^2 E epsilon^2`. No positive metric can recover a missing direction when the projected gradient is zero.
- A stronger use of the discrete probability manifold is available for semantics. Choose a bounded hard semantic signature `phi_D(C)`; for SR use the fitted residual curve divided by `sqrt(tau^2+||residual||^2)`, so its norm increases with distance from the target but never exceeds one. Define the mean semantic state `m_D(q)=E phi_D(C)` and its differential `A_q u=E[phi_D(C) S_u(C)]`, where `S_u` is the product-law score of a tangent velocity.
- The bounded signature gives the contraction `||A_q u|| <= ||u||_F`. Hence, for `0<=alpha<1`, the discounted Fisher form `g_D(u,v)=<u,v>_F-alpha <A_q u,A_q v>` is automatically a positive metric with `(1-alpha)||u||_F^2 <= g_D(u,u) <= ||u||_F^2`. It exactly encodes the desired rule: among equal Fisher speeds, a direction that causes a larger observable semantic change costs less; near the target the semantic discount vanishes.
- This metric produces the semantic reaction flow `q_dot=-(I-alpha A_q^* A_q)^{-1} grad_F F_B(q)`. It preserves the simplex tangent, has the same stationary points as the baseline free-energy flow, and satisfies strict free-energy dissipation. It changes the intermediate path but does not claim exact Gibbs marginals after semantic deformation.
- Product structure makes the semantic solve explicit. Let `eta_gk=E[phi_D(C)|C_g=k]` and `m=E phi_D`. Then `A_q u=sum_gk u_gk(eta_gk-m)` and `(A_q^*z)_gk=q_gk <eta_gk-m,z>`. Woodbury reduces the inverse metric to a solve in semantic-feature dimension, not edge dimension. The same conditional completions estimate both scalar reward consequences `mu_gk` and vector semantic consequences `eta_gk`.
- The non-amortized solver and learned model are two implementations of this same reaction flow. The learned set-conditioned operator predicts centered reward and semantic consequences from the task, persistent source charts, and sparse local probes; an analytic layer builds the legal velocity. It does not regress an arbitrary endpoint-conditioned field.
- Higher-order interaction blindness is handled structurally rather than hidden in the metric. If the first-order product gradient is small but a coherent tangent direction has negative free-energy curvature, split one persistent product chart into two retracted branches. Since `J_D(q)` is multilinear, the symmetric finite difference is well-defined without differentiating symbols; a negative second variation proves that the average branch free energy decreases for a sufficiently small split. This gives multiple particles a precise role as mixture charts for correlations and modes.

## Verified Novelty Boundary

- Fisher--Rao reward ascent, exponential tilting, black-box natural gradients, product-categorical conditional advantages, and score estimators are already covered by replicator theory, IGO, and NES. Product Fisher geometry and deterministic probability-to-vertex flows also overlap Assignment Flow and categorical Fisher Flow Matching.
- A general state/task-dependent SPD metric followed by tangent projection is already a Riemannian game dynamic. A conformal reward metric only changes the clock. A nontrivial anisotropic metric changes the path, but the metric still cannot choose the high-reward equilibrium; the free-energy functional must supply that direction.
- The primary ideal dynamics should therefore use `F_B(p)=KL(p||p_ref)-B E_p R`. Its full-simplex Fisher--Rao flow reaches the reward-tilted equilibrium without evaluating the normalizer, and from the reference its closed-form orbit has effective inverse temperature `B(1-exp(-t))`. This is an acknowledged prior result and serves only as the complete-state mother flow.
- The defensible SFSR mathematical contributions are the exact Fisher projection of that mother flow onto the fixed symbolic product manifold, the high-order reward-interaction projection error, a hard-semantic pushforward/conditional-score geometry, its bounded low-rank coherent-secant mobility, and the persistent-particle reaction operator.
- The product projection error has an exact ANOVA form: reward variance equals the sum of per-row conditional-reward variances plus a higher-order interaction residual. No positive metric can recover a missing direction when the projected reward gradient is zero; mixture particles or a richer factor family are then structurally necessary.

## Readability reset: minimal reward path

- Remove the free-energy restoring term, semantic adjoint operator, Woodbury inverse, curvature split, and reaction terminology from the manuscript.
- Start from the single family P_beta(C) proportional P_0(C) exp(beta R_D(C)). Differentiation gives partial_beta log P_beta = R_D minus its current mean, so the unknown normalizer cancels.
- The same derivative is the Fisher natural gradient of expected reward. The tilted family is already a probability-manifold flow.
- Restricting Fisher geometry to this one-dimensional reward family gives the line element ds squared = Var(R_D) d beta squared. No arbitrary full metric matrix is required outside the direction that the objective identifies.
- A product-graph tangent velocity induces the complete-choice score S_v(C)=sum_g v_g,C_g/q_g,C_g. Project the exact tilt score by minimizing its squared difference from S_v.
- The minimizer is v_gk=q_gk(E[R_D given C_g=k] minus E[R_D]). Its residual error is total reward variance minus the conditional-reward variance visible to the graph.
- After row centering, conditional-reward regression is exactly Fisher velocity regression. The model only needs to predict complete-expression reward consequences for the current task and probability graph.
- Reward already evaluates the complete expression's fitted semantics. Residual curves may be model inputs, but the mathematical core needs no separate semantic metric.
- A hard residual observation channel gives a derivative-free semantic Fisher form `E[E(S_u|Y)E(S_v|Y)]`, bounded above by product Fisher through conditional Jensen. Coherent semantic secants provide a low-rank local approximation. Used as a cometric/Onsager mobility, it makes semantically consequential coherent directions easier to move while retaining a positive action metric.

## Correction after the minimal reward-path draft

- The state manifold must be the product probability manifold of graph states `q`. The induced law `P_q(C)` is a device for defining hard choices and endpoint rewards, not the manifold on which the learned ODE runs.
- The previous line element `Var(R) d beta^2` only measures one exponential-tilt curve in the complete-expression simplex. It does not define a reward-dependent metric on tangent vectors of `q`, so it cannot support the claimed geometry.
- A usable semantic observation must be deterministic and cheap at every visited `q`. The leading candidate is `z_D(q)`, obtained by argmax decoding each edge group, executing the resulting expression on task data, and returning its residual or prediction vector. A top-L softened variant can be used only if its cost stays bounded.
- The reward-dependent geometry should compare tangent perturbations of `q` through changes in `z_D(q)`. Since argmax decoding is piecewise constant, ordinary derivatives vanish inside a decision cell and fail on its boundaries. The metric must therefore use finite local secants or a cell-wise graph of neighboring argmax decisions, not a symbolic Jacobian.
- Flow matching requires a separate generation time `t`, a path `q_t` on the probability manifold, and a target tangent velocity `u_t=dq_t/dt`. Temperature or reward-tilt strength changes the endpoint law or the velocity field; it cannot replace generation time.
- The fallback route is an endpoint-tilt analogue of Tilt Matching on the `q` manifold: start with a base source-endpoint coupling, tilt the endpoint distribution by reward, use a manifold interpolation between source and endpoint, and derive the reward-weighted conditional velocity. The semantic metric changes the interpolation and the norm used in regression.
- The learned object should be a task-conditioned modifier of a base field. Reference samples reveal reward differences and local semantic secants; a small modifier predicts the corresponding velocity correction and can be adapted for a new task with a bounded number of reward evaluations.

## Active representation and geometry audit

- The implementation state is one product of categorical edge groups. It already uses square-root coordinates `s=sqrt(q)`, where each group lies on a positive unit sphere and ordinary Euclidean tangent lengths equal one quarter of Fisher lengths.
- `sphere_bridge` supplies an explicit generation-time path and target velocity: the row-wise great-circle from a source probability shape to an endpoint probability shape. The current model already accepts generation time `t`.
- `decode_graph` deterministically maps every probability shape to an expression by row-wise argmax followed by root-ancestry pruning. `execute_hard_choice_batch` can evaluate many hard neighboring choices in one packed pass.
- The proposed semantic observation can therefore be defined as the task residual vector of the argmax-decoded expression. It has a direct implementation and does not require sampling from `P_q(C)`.
- Argmax semantics partition the probability manifold into cells. The semantic observation is constant inside a cell and jumps when two edge probabilities exchange order. A local differential metric based on the ordinary Jacobian is therefore zero almost everywhere. The geometry must use finite moves that reach decision boundaries or a smooth top-choice relaxation whose cost is explicitly controlled.
- The existing great-circle bridge gives a clean baseline interpolation. A reward-dependent geometry can bend or rescale this path only after defining how finite semantic differences between nearby probability shapes enter path length.

## Active field and endpoint-tilt audit

- `GraphVelocity` already represents a shared task- and generation-time-conditioned sphere tangent field. Its edge features contain the current probabilities, entropy, time, task encoding, soft node curves, and local candidate-edge semantic summaries.
- The old semantic metric is a rank-one rescaling of a learned scalar residual gradient. It depends on a smooth critic built from the soft executor, so it does not satisfy the new requirement that geometry come from a deterministic hard semantic statistic of `q`.
- The current endpoint-tilt implementation trains additive heads or a task-local edge/time polynomial against selected candidate bridges. It selects explicit endpoint targets from a cache and therefore does not implement the exact endpoint Esscher tilt or its conditional velocity-increment identity.
- The new derivation can retain the existing model interface `v(q,D,t)` and additive correction architecture, but it must replace candidate-selected bridge targets with an exact reward-weighted residual target derived from current endpoint samples.
- The source code confirms a bounded adaptation path already exists: freeze the shared field and train a small edge/time residual. The revised theory should derive this residual as the endpoint-tilt velocity increment, rather than treating it as an arbitrary local fit.

## Primary-source derivation constraints

- Riemannian Flow Matching requires three separate objects: generation time `t`, a conditional path from source to endpoint, and its tangent velocity. Its premetric construction chooses the minimum-metric-norm velocity that contracts a chosen distance according to a schedule.
- This premetric result supplies a cheap alternative to solving reward-metric geodesics. On the `q` manifold, require the baseline Fisher distance to the endpoint to shrink as `1-t`, then solve a one-constraint minimum-norm problem under the reward-dependent metric.
- Tilt Matching separates transport time `t` from endpoint-tilt level `a`. Exponential endpoint reweighting gives an exact conditional velocity ratio, while the derivative in `a` is a conditional covariance between path velocity and endpoint reward.
- The Esscher identity extends to any deterministic manifold interpolant because its proof only reweights the endpoint variable inside the joint source-endpoint expectation. Linear Euclidean interpolation is not essential.
- Metric Flow Matching learns approximate geodesic interpolants under a data-dependent metric in a separate inner optimization. The SFSR construction should avoid that cost by deriving the conditional velocity directly from distance contraction and a low-rank metric built from cached semantic secants.
- If the metric is recomputed as the endpoint population changes, a continuous `a` derivative gains an extra path-change term. Freeze the metric during each finite tilt update. Recompute it only after the new field has produced a new reference set; each finite update then retains the exact endpoint-weighted velocity identity.

## Candidate closed mathematical line

- Let `G_D(q;S)` be the reward-dependent tangent metric and `M_D=G_D^{-1}`. For endpoint `q1`, set `xi=Log_q^F(q1)` and `d=d_F(q,q1)`.
- Enforce `d/dt [d_F(q_t,q1)] = -d_F(q_t,q1)/(1-t)` and choose the smallest `G_D`-norm tangent velocity. The unique solution is
  `u_t(q|q1)=d^2 M_D(q)xi / ((1-t)<xi,M_D(q)xi>_F)`.
- This formula implies `d_F(q_t,q1)=(1-t)d_F(q0,q1)` and reduces to the ordinary Fisher great-circle velocity when `G_D` equals Fisher.
- With endpoint law tilted by `rho_{1,a+h} proportional rho_{1,a} exp(h R_D)`, the exact updated marginal field under the frozen metric is the endpoint-reward-weighted conditional mean of `u_t`.
- Writing the new field as `b_{a+h}=b_a+delta`, the exact correction is the weighted conditional mean of `u_t-b_a`. Therefore a reward-weighted squared regression of this residual learns the finite field correction directly and removes the unknown normalizer.

## Finite-semantic metric selected for the rewrite

- For a current state `q`, cache a small task-specific reference set `S={(q_i,z_i,R_i)}`. Here `z_i` is the residual vector of the argmax-decoded hard expression and `R_i` is its scalar reward.
- Each reference point supplies a full-graph Fisher tangent secant `xi_i=Log_q^F(q_i)`. Its semantic slope is the squared residual change divided by the squared Fisher displacement, with a locality weight that suppresses distant references.
- Normalize these nonnegative slopes to weights `pi_i` whose sum is at most one, and let `H_q` be the weighted sum of the rank-one projectors along the normalized full-graph secants.
- Define the inverse reward metric by `M_D(q)=I+a_D(q)H_q`, where `a_D(q)` is a bounded increasing function of the current residual magnitude. The metric itself is `G_D=M_D^{-1}`.
- Since `0 <= H_q <= I`, the metric satisfies `(1+a_max)^(-1) ||u||_F^2 <= ||u||_G^2 <= ||u||_F^2`. It is positive definite and keeps the simplex tangent. Full-graph outer products couple multiple edge rows without differentiating any symbol.
- Directions whose finite movement changes task semantics more receive lower path cost; when the decoded expression is already close to the target, `a_D(q)` shrinks and the geometry returns toward Fisher for fine adjustment.
- The metric is symmetric and therefore cannot decide the sign of reward improvement. Endpoint exponential weights supply that direction. Encoding a preferred sign directly in a metric would violate `g_q(u,u)=g_q(-u,-u)`.

## Final endpoint-reward-clock construction

- Reward is evaluated only on the current field's K endpoint probability
  shapes. No intermediate probability state is decoded, executed, fitted, or
  assigned a reward.
- The empirical endpoint tilt gives probabilities p_i and mean-one speed
  factors m_i. Conditional on endpoint i, the metric is simply Fisher divided
  by m_i and stays unchanged along the full source-endpoint path.
- The path has the closed progress
  s_i(t)=1-(1-t) raised to m_i. One sphere Exp gives the intermediate state and
  one sphere Log gives its target velocity, so no ODE integration or local
  regression is needed.
- The Fisher distance to the endpoint equals its initial value times
  (1-t) raised to m_i. The endpoint-consistent energy, endpoint loss plus half
  squared Fisher distance, strictly decreases until it reaches the cached
  endpoint loss.
- Exact monotonicity of the unknown hard reward at intermediate states is
  impossible to prove from endpoint observations alone. The manuscript now
  states and proves this identifiability boundary rather than estimating a
  fictitious intermediate reward.
- Standard Fisher Conditional Flow Matching aggregates the reward-clocked
  conditional paths. A residual CFM objective trains the additive field
  modifier.

## Numerical checks of the proposed derivation

- Integrated the derived conditional ODE on a positive sphere with a piecewise argmax semantic metric. At `t=0.9`, the measured Fisher/sphere distance was `0.0909459316` versus the required `0.0909458723`; the maximum distance-law error over the trajectory was `3.85e-7`.
- Checked a finite conditional sample model with state-dependent positive metrics. The weighted residual correction satisfied `b_a+delta=b_{a+h}` to machine precision, and perturbing the correction increased the reward-weighted metric regression loss.

## Learned response and bounded adaptation

- Keep a shared base field `v_0(q,D,t)`. It may be the current GT-trained reference field; the tilt theory only assumes that it can generate endpoint probability shapes.
- At each correction round, roll out the current field to obtain endpoint shapes, hard-decode them once, and cache their residual vectors and rewards. Draw a fresh independent source set for conditional path construction so endpoint reweighting does not alter the source marginal.
- Freeze the geometry derived from the current reference set during that finite reward-tilt step. Sample one generation time per source-endpoint pair, integrate the closed conditional path only to that time, and compute its analytic target velocity.
- The shared response model receives the task, current state, generation time, and a permutation-invariant summary of the reference set. It predicts only the additive correction to the current field.
- Train the correction on `exp(hR)`-weighted residual targets `u_t-v_a`. The conditional optimum is the exact finite endpoint-tilt field increment when `v_a` is exact. No tilt level must be supplied to the network because the current field and reference set encode the current stage.
- Offline meta-training applies the same response model across tasks and a small number of correction rounds. New-task adaptation freezes the base field and updates only a task token, set encoder, or small correction head for a bounded number of steps.
- Deterministic top-alternative probability-shape probes may augment the reference set used by the metric. They do not enter the exact endpoint importance weights; their role is to reveal local semantic directions that the current endpoint particles have not yet explored.
- The theory gives two monotonic quantities with different clocks: Fisher distance to the chosen endpoint decreases with generation time `t`, while expected endpoint reward increases with inverse temperature `a`. Pointwise argmax reward need not be monotone along `t`, because it is piecewise constant and jumps at decision boundaries.
