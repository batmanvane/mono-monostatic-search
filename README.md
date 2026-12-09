# Searching for a mono-monostatic polyhedron with few faces

A uniform convex body is **mono-monostatic** if it has exactly one stable resting position and exactly one point on
which it could balance. The Gömböc is the smooth example. The open problem
[*Fewest faces of a homogeneous mono-monostatic polyhedron*](https://lefttosolve.com/physics/p/fewest-faces-homogeneous-mono-monostatic-polyhedron)
on Left to Solve asks for the smallest number of flat faces such a polyhedron can have. Proved: at least 6.
The first explicit example (September 2026) had 56,946 faces.

This repository holds the search code behind my contribution and a record of everything we tried afterwards, including
what did not work. The background, and what it was like to put my name under a result I had not worked through yet,
is in the essay [*My first physics proof, and I have no idea how it works*](https://batmanvane.github.io/essays/first-physics-proof/).

The code was written by Claude Code (Anthropic) in sessions that I directed; I chose the problem and the directions,
decided what counted as done, and checked results against the exact verifier.

## Result

| When (CET, 7 Dec 2026) | What | Faces |
|---|---|---|
| 13:40 | [pull request #221417](https://github.com/lefttosolve2/open-math-agents/pull/221417), first version | 266 |
| 17:12 | same pull request, updated | **123** |

- **266:** fifteen faces removed from the 281-face body of another participant (Oceanswave, pull request #219908),
  by repeated removal and repair.
- **123:** one face removed from the 124-face body of futurum-dev (pull request #222345). The shape is their work;
  the contribution is one face.
- **Context:** both were overtaken the same day; futurum-dev reached 116 faces at 22:42 (pull request #224987).
  As of 9 December no valid body with fewer than 116 faces is known to us.

Every claim is certified by a `run.py` that rebuilds the body from integer half-spaces and checks all equilibria in
exact integer and rational arithmetic (`search/make_submission.py`, `search/verifier_template.py`).

## Gallery

![Bodies met during the search](gallery/gallery.png)

All drawn the same way: resting face down, balancing corner (black dot) to the right, same volume. Round bodies
with about 270 faces, the long bodies of the 116–124 family, a 115-face body that is valid except for one flat hill,
a monostable needle, a degenerate 10-face body, and a smooth Gömböc-like body from the GPU search.

| Over the face count | The 123-face body coming to rest |
|---|---|
| ![From 280 to 116 faces](gallery/faces.gif) | ![Tipping to rest from four starts](gallery/rolling.gif) |

The left animation runs through our removal search (280 to 264 faces), then through the long family: 124
(futurum-dev), 123 (our pull request), 116 (futurum-dev). The right one starts the 123-face body in four ways; it
always ends on the same face. It is simplified: the body tips over the edge beyond which the point below its centre
of mass lies, without momentum.

Also: the [energy landscape](gallery/mono-monostatic-landscape.svg) of the 123-face body (every face as a dot at
the height of the centre of mass when the body lies on it, with the face it tips onto), the body
[cut open and laid flat](gallery/mono-monostatic-net.svg) along its tipping tree, and the
[claims of 7 December](gallery/mono-monostatic-day.svg) over the time of day. Bodies of other participants are
shown with credit; their data is not included. `search/gallery.py` renders the gallery.

## How a body is represented and judged

- **Planes:** the solid is `{x : b_i · x <= 1}`. After centring on the centroid G, with `a_i = b_i / (1 - b_i · G)`:
  - face *i* is not a resting face iff `a_j · a_i > |a_i|²` for some *j*;
  - vertex *k* is not a balancing point iff `v_l · v_k > |v_k|²` for an edge neighbour *l*.
- **Margins:** these inequalities, normalised, are the margins. A body is valid when all of them are positive except
  for one face and one vertex.
- **Evaluation:** convex hull (Qhull) and margins in float64 take about 0.4 ms for a body with 116 faces
  (`search/slp.py`).

## What we tried, and what happened

**Removal and repair (local)**
- *Greedy removal with LP repair* (`decimate2.py`, `slp.py`): 281 → 264 faces; stalls when about half of all margins
  are near their limit.
- *One removal from the 124-face body:* 124 → 123 (exactly one of 124 removals could be repaired).
- *The same on the 116-face body:* nothing. Neither single removals nor insert-one-remove-two worked, and neither did
  overshoot-and-prune with 2–6 extra planes (`overshoot.py`, `insert_boost.py`, `stage2.py`).
- *Joint optimisation of all planes through infeasible states* (`joint.py`: soft witnesses, L-BFGS with exact
  reverse-mode gradients): every removal ends with one extra unstable vertex and a 3–5 % violation.

**Population and targeted searches**
- *CMA-ES over all planes* (`popsearch.py`): from the 116-face body with one face removed it gets to a violation of
  about 1e-5, and with continuation to 6e-8.
- *Restricted CMA-ES around the tip and the violated vertices* (`tipsearch.py`) and an overnight orchestration
  (`night.py`): hundreds of bodies with 112–115 faces that satisfy everything except one defect, at about 3e-12.
- **The defect is always the same:** a flat "hill". Two extra unstable vertices sit at the ends of a tiny edge on the
  rounded end of the body. The search shrinks that edge until it has collapsed (1e-9 of the mean edge length), so both
  margins approach zero from below.
- *Remove the hill:* cut it with an extra plane (`hillfix.py`), delete a plane at it, or prescribe the ascent from
  the hill to the tip over the pass (`treefix.py`). The hill moves or comes back; two apparent 114-face bodies were
  exactly degenerate, and rounding to integers destroys them.
- *Anti-degeneracy regularisation* (minimum edge length and angle, `violation_reg` in `popsearch.py`): with the edge
  collapse forbidden, the hill stays as a genuine defect of about -9e-7. It is not a numerical artefact.
- *From the feasible side:* pushing a face outwards (`pushout.py`) or merging two neighbouring faces (`merge.py`)
  while keeping the body valid stalls after a few steps for every face and pair tried.

**Other body types**
- *Monostable bodies from scratch* (`monostable.py`, as Reshetov did for unistable bodies): needles with 20–31
  faces and one stable face are easy to find, but both ends are unstable vertices.
- *Growing and reshaping those needles* (`grow.py`) never removes the second end.
- *Direct searches from cone-shaped starts* collapse to about 20 faces and end in degenerate pairs.
- *A 10-face monostable candidate* was degenerate (two faces exactly on the threshold), so no record.

**Smooth bodies on the GPU** (`search/smooth/`, MLX on Apple silicon, CMA-ES)
- *Face-count proxy:* the integral of `1 / tan²(tilt)` over normal space (tilt = angle between normal and radius).
  It ranks the known polyhedra correctly (round 266: 475, 124: 311, 116: 282), but is off by a factor of about 1.4
  between round and long families.
- *Search:* finds smooth convex mono-monostatic (Gömböc-like) bodies within minutes, but they stay near-spherical
  (proxy about 640, median tilt 10° against 21° for the 116-face body).
- *Adding a flat base and a cone tip on a fixed mesh* creates non-convexity and spurious equilibria.

**Exact polytopes on the GPU** (`polygpu.py`, float32): fast, but too imprecise for the thin strips of these bodies.
The search therefore runs on the CPU in float64.

**Lower bound** (`search/graphc/`)
- *Structure:* in the 123-face body, the tipping tree of the faces and the ascent tree of the vertices together use
  every edge exactly once, and almost every witness is forced.
- *Six faces:* no body with 6 faces and only one stable face came near feasibility, even with a weakened centroid
  condition (gap at least 0.17 over 564 cases).
- *Rigorous proof:* a box-cover certificate would need about 1e8 boxes for a tiny neighbourhood of one case, so it is
  infeasible under the platform's 10-minute check.

**Running now:** an evolutionary search with repair (`evolve.py`).
- Selection: NSGA-II on face count, violation and degeneracy.
- Operators: remove, insert and swap planes, and a step along the reverse-mode (adjoint) gradient. Through the
  centroid that step moves planes far from the defect as well.
- Repair: local CMA-ES after every step.

## What we take from it

- **Why the bodies are long:** a face can only be about `2 · tan(tilt)` wide before it becomes a resting face of its
  own. Bodies with a large ratio of farthest to nearest face distance (long cones on a big flat face, sharp tip) need
  far fewer faces than round ones.
- **Why the searches stall:** every objective that measures violations has a cheap way out. It can flatten a pair of
  equilibria onto the threshold (a collapsing edge or nearly coincident faces), or flatten the whole body towards a
  sphere where all margins are zero. Local and population searches reliably end there. Getting past the threshold
  needs structural changes, not smaller steps.
- **The planar case** is impossible both smooth and polygonal: every uniform convex plate has at least two stable and
  two unstable positions (Domokos, Papadopoulos, Ruina 1994). In space it is possible, but only with small tilt, which
  is what makes it expensive in faces.

## Layout and use

```
search/            removal, repair, population and structure searches, verifier generation (Python)
search/smooth/     smooth-body search on the GPU (MLX)
search/graphc/     lower-bound study (tree structure, small cases, certificate pilot)
```

Requirements: Python 3.12, NumPy, SciPy (Qhull, HiGHS), JAX (CPU), `cma`; MLX only for `search/smooth/`.

- **Run from inside `search/`**; most scripts print their usage in the first lines.
- **Starting bodies** are the half-spaces of public submissions. Read them from a submission's `run.py` without
  executing it, with `search/extract124.py`. They are not included here.
- **Shared machine:** long runs pause while another heavy job is running if `YIELD_PATTERN` is set to a `pgrep -f`
  pattern for that job.
- **Linear programs** get a time limit; without one, a degenerate one can hang for hours.

## References

- G. Domokos, P. Várkonyi, Mono-monostatic bodies: the answer to Arnold's question, *Math. Intelligencer* 28 (2006).
- T. Schettini Gherardini, [An explicit mono-monostatic polyhedron](https://arxiv.org/abs/2609.07827) (2026).
- Z. Lángi, [A solution to some problems of Conway and Guy on monostable polyhedra](https://arxiv.org/abs/2008.02090).
- S. Bozóki, G. Domokos, D. Papp, K. Regős, [The smallest mono-unstable homogeneous convex polyhedron has at least 7 vertices](https://arxiv.org/abs/2401.17906).
- G. Domokos, F. Kovács, Z. Lángi, K. Regős, P. T. Varga, [Balancing polyhedra](https://arxiv.org/abs/1810.05382).
- F. Kovács, G. Domokos, [Conway's spiral and a discrete Gömböc with 21 point masses](https://arxiv.org/abs/2103.13727).
- B. Ludmány, Z. Lángi, G. Domokos, [Morse–Smale complexes on convex polyhedra](https://arxiv.org/abs/2106.11626).
- A. Reshetov, [A unistable polyhedron with 14 faces](https://research.nvidia.com/sites/default/files/pubs/2014-03_A-unistable-polyhedron/polytop-ijcga-rev2.pdf), *IJCGA* (2014).
- G. Domokos, J. Papadopoulos, A. Ruina, Static equilibria of planar, rigid bodies: is there anything new?, *J. Elasticity* 36 (1994).
