# TrueSkillThroughTime v2: development plan

Branch `upgrade/score-points`.
Goal: add the observation models of Guo et al. (2012) "Score-based Bayesian Skill Learning" (Ordinal, Continuous, Discrete) while keeping the results of the original TrueSkill Through Time.
The same work is done in TrueSkillThroughTime.jl, branch `upgrade/score-points`.

## Status

- `trueskillthroughtime/__init__.py` is the v2 rewrite and replaces v1.1.0.
- `test/runtest.py` holds the v2 tests (38 pass).
- Validation against v1.1.0 on the ATP data (447028 games, sigma = 1.6, gamma = 0.036, 2026-12-18):
  - with the same forgetting rule, the forward pass matches v1.1.0 up to 1e-6;
  - the only differences come from the cap on the forgetting, in 105 gaps longer than 15 years (reused ids such as `bf71` and `0000`);
  - the mean skill per decade and the peaks of Federer, Nadal and Djokovic match v1.1.0;
  - the results are the same as those of the Julia v2.

## History of this branch

- This branch was merged into master in PR #13 (merge `8d49285`) and master reverted that merge in `37089df`.
  Before merging this branch again, revert the revert (`git revert 37089df`), otherwise git does not reapply the commits that were already merged.
- Version 2.0.0 was uploaded to PyPI and then removed.
  PyPI does not accept a version number twice, so the next release must be 2.0.1 or later.
- The tag `v2.0.0` on GitHub points to `90c8cb4`, which is not the final version: decide whether to delete it.

## To do

- [ ] Forgetting cap: the uncertainty after forgetting must not exceed the player's prior, `min(sqrt(msg.sigma^2 + elapsed*gamma^2), prior.sigma)`.
  Today `_in_skills` caps only the added noise, at `1.67*self.sigma`.
  Apply the cap only in the forward pass: in the backward pass a message with no future games is N(0, inf), and capping it would invent information.
  Use the prior of each player (`self.priors`), not `self.sigma`.
- [ ] `add_history`:
  - the wrong condition `t in self.batches` was fixed (now `t in self.btimes`, and a new batch is inserted in time order), but it has no test yet;
  - the default times start at `last_t`, so the first new game joins the last batch (Julia starts at `last_t + 1`);
  - in offline mode it does not run `convergence` again (Julia does).
- [ ] The `History` constructor no longer runs the initial forward pass.
  Decide whether it runs it or the examples call `convergence` before `learning_curves`.
- [ ] The defaults of `History` changed (sigma = 3, gamma = 0.15; v1.1.0 used 6 and 0.03): decide and document.
- [ ] The docstring of `Game` says "lower is better", but the code sorts the results in decreasing order (higher is better).
- [ ] Review the examples (`example/example.py`, `example/atp_ground.py`) with the v2.
- [ ] Add the ATP comparison against v1.1.0 as a reproducible experiment.
- [ ] Update `RELEASE.md` and the version in `setup.py` (2.0.1 or later).
- [ ] When merging into master, delete `TODO.md`, which points to this branch.
