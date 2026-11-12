# MED decomposition: what each term means

**MED** (mirror energy difference) for a state of spin J in a T=1/2 mirror pair:

    MED(J) = Ex(J; Tz = -1/2, proton-rich) - Ex(J; Tz = +1/2, neutron-rich)

If isospin symmetry were exact, MED = 0. The calculator splits it into:

    MED(J) = E_EMSO(J) + E_ll(J) + E_Cr + E_CM(J)

The states of interest are negative-parity sd-pf cross-shell states: one 0f7/2
nucleon coupled to an sd-shell core. The 13/2- yrast state is the spin-stretched
(0d3/2)^2 x 0f7/2 configuration, close to pure single-particle (C2S of about 1).

## E_EMSO: electromagnetic spin-orbit
Relativistic (Foldy-Wouthuysen) spin-orbit shift from promoting a nucleon
0d3/2 -> 0f7/2, weighted by the single-particle strength:

    E_EMSO(J) = C2S(J) * Δκ_eff(A),   Δκ_eff = Δκ(0f7/2) - Δκ(0d3/2)

Δκ comes from harmonic-oscillator radial integrals. Its dominant uncertainty is
the charge-radius convention r0, with a range of 1.08-1.25 fm.

## E_ll: orbit-orbit (relativistic monopole)
Single-particle relativistic shift for crossing oscillator shells:

    E_ll(J) = C2S(J) * Δε_ll(orbit)

## E_Cr: Coulomb radial / core expansion
A Coulomb shift that appears because a nucleon occupies the larger 0f7/2 orbit.
It is a property of the configuration, so it is the same for every state in the band:

    E_Cr = α_r * [<V_C>_0f7/2 - <V_C>_core],   α_r = 0.108

α_r ("screening") is **fitted** on the A=35 and A=39 13/2- anchors, so those
states cannot test the model.

## E_CM: Coulomb multipole (k >= 2)
A two-body Coulomb term from recoupling proton pairs. It vanishes for the pure
13/2- configuration. For lower spins it needs full shell-model wavefunctions
(two-body transition densities), which one-body C2S values cannot give.
**Not calculated here (0).** This is the main reason lower-spin residuals are large.

## Not included
- TES (Thomas-Ehrman shift): bounded small for these bound states.
- E_INC (isospin non-conserving nuclear forces): not modelled.

Primary reference: Bentley & Lenzi, Prog. Part. Nucl. Phys. 59 (2007) 497.
