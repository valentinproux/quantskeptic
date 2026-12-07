# Questions for the maintainer

Agents add questions here when a decision needs a human (new dependency, deviation from a
paper, scope, public API change). Then they move on to another task — never wait.
The maintainer answers during the weekly review; an answered question is an instruction.

Template:

```
### Q<n> — <short title> (opened YYYY-MM-DD, task <ID>)
Context: ...
Options: A) ... B) ...
Agent recommendation: ...
**Answer:** _(maintainer)_
```

---

## Open

### Q1 — Harvey–Liu–Zhu simulation for Holm/BHY haircuts (opened 2026-12-03, task M2.2)
Context: Harvey & Liu (2015) compute Holm/BHY haircuts of a single strategy by simulating the
other N tests from the Harvey, Liu & Zhu (2016) model (with probability p0 a strategy has
zero mean, otherwise an exponential mean with scale λ; correlation ρ; σ = 15 %; 5 000 sets;
median adjusted p-value). `haircut_sharpe` currently either uses the other tests' p-values
supplied by the user, or a conservative upper bound (`m p`, `m c(m) p`), see DECISIONS D9.
The bound is far harsher than the paper for BH/BHY (≈ 0.08 vs 0.44 haircut SR in the
paper's Exhibit 5 example).
Options: A) keep the bound only (simple, model-free, never understates the haircut);
B) add an opt-in `simulate_others=True` mode with HLZ's Exhibit 7 parameters, which you
would need to supply or confirm (I could not extract them reliably from the PDF);
C) add the paper's independence formula `1 − (1 − p)^N` ("sidak") as a fifth method.
Agent recommendation: A now, C as a small follow-up if you want the paper's headline
example reproduced exactly; B only with verified parameters.
**Answer:** _(maintainer)_

### Q2 — Unblock the release checklist without the hypothesis pass? (opened 2026-12-08, task M6.4)
Context: M6.4 (release checklist) depends on every M6 task, including M6.3 (hypothesis
fuzzing), which is blocked because the scheduled sandbox has no network to install
`hypothesis` (nor `pandas-stubs`, `scipy-stubs`, `pytest-cov`, so `check.sh` never runs
end to end locally and remote CI is unreadable after the repository rename). M6.3a covered
the same goal with a deterministic catalog (238 cases, D25). M7 cannot start before M6.
Options: A) enable package installs / network for the scheduled sessions (unblocks M6.3 and
the full local gate); B) let M6.4 proceed now and move M6.3 to M7 (post-release);
C) both.
Agent recommendation: C — A restores the real quality gate, which matters more than M6.3.
**Answer:** _(maintainer)_

## Answered

_(none)_
