# slicebpm-runtime

Sextupole-mover corrections from slice-BPM scans, for the FACET-II slice-BPM block of 2026-12-04. Run on facet-srv01 from the console notebook, `console.ipynb`. It reads pySliceBPM scans and a model response file, and prints move tables that the operator types into the sextupole GUI.

**It writes nothing to the machine.** pyepics is used only in `machine.py`, and only to read (`caget`): the eight GUI setpoints, the eight mover pots, and, for `machine()`, the fit point's PVs. Scan files are opened read-only. Everything it writes goes into the work folder: `state.json` and `log.jsonl`. `tests/test_read_only.py` fails on a write call anywhere in the package.

**How a move is found.** The response file is the surrogate's beam at BPMs 3156 and 3218, per energy bin, at a fitted state of the 12-03 beam, together with its change per µm of each mover.
- A reference scan fixes the quantities: x and y at both BPMs in eight energy slices, and drive − witness per channel.
- A pair of scans (0, +h, 0, −h) on a mover settles its GUI→model sign and fits its column as c × the model's. If the model's shape fails, the measured column is used.
- Each step solves for the moves within a per-step trust region and the mover limits. After each move, the columns are corrected from what the next scan shows.
- The procedure and its reasons are in the notebook draft `lab-notebook/claude/analyses/2026-12-04_d1203-energy-budget-fit-and-slicebpm-block.md`, §8.

## Layout

| File | Contents |
|---|---|
| `console.ipynb` | The block in order: settings, checklists, one cell per call, figures |
| `slicebpm_runtime/block.py` | The calls the notebook makes: `check_env`, `machine`, `init`, `ref`, `pair`, `step`, `applied`, `sync`, `status`, `latest_scan(s)` |
| `slicebpm_runtime/figures.py` | The step figure and the pair figure |
| `slicebpm_runtime/pvs.py` | Every PV the package may read |
| `slicebpm_runtime/machine.py` | Channel Access reads (pyepics `caget`): setpoints, pots, the fit point's PVs; the pot check |
| `slicebpm_runtime/config.py` | Axes, channels, every threshold, the model's spacing sensitivity |
| `slicebpm_runtime/state.py` | The work folder: one call at a time (lock), `state.json` (atomic), `log.jsonl`, limits |
| `slicebpm_runtime/scans.py` | Finding the newest scans; reading a scan; each scan used once and in time order; checks against the reference |
| `slicebpm_runtime/measure.py` | Cut, slices, per-shot noise, measured quantities, IP offsets |
| `slicebpm_runtime/model.py` | The response bins lined up with a scan, model quantities, columns per GUI µm, spacing per GUI µm |
| `slicebpm_runtime/solve.py` | The step: least squares, trust region, mover limits, hold rows |
| `slicebpm_runtime/cmd_setup.py` | `init`, `ref` |
| `slicebpm_runtime/cmd_pair.py` | `pair` |
| `slicebpm_runtime/cmd_step.py` | `step` |
| `slicebpm_runtime/cmd_record.py` | `applied`, `sync`, `status` |
| `slicebpm_runtime/fitpoint.py`, `cmd_machine.py` | `machine`: the 12-03 fit point's PVs against their values now |
| `response/` | The response file for tonight (`5aa1d6ac…`), the spacing sensitivity it was paired with, and the fit point's PVs |
| `tests/` | Offline tests; never imported by the package |

The model side stays in `xtcav-gpsr-tuning`, because it needs the surrogate:
- `scripts/stageG_slicebpm_response.py` makes the response file.
- `scripts/stageG_d1203_mover_r56.py` makes the spacing sensitivity.
- `scripts/stageG_d1203_fit_point_pvs.py` makes the fit point's PVs from the 12-03 step records. With `--window RECORDS T0 T1` it also checks a window of new step records, such as the return trial's.
- `scripts/stageG_d1203_reanchor_tonight.sh` and `scripts/stageG_d1203_init_phases.py` give `init`'s L1/L2 from the block's first step records.

## The block, in order

`console.ipynb`, top to bottom:

| § | What | Calls |
|---|---|---|
| 1 | Settings, entered once: work folder, response file, L1/L2 from the re-anchor, `READ_PVS`, pair size, pair axes | |
| 2 | Which code and Python run, and today's scan folder | `block.check_env()` |
| 3 | The machine against the 12-03 fit point, after the return trial | `block.machine()` |
| 4 | Start the block | `block.init(WORK, RESPONSE, l1_deg=L1_DEG, l2_deg=L2_DEG, read_pvs=True)` |
| 5 | Reference from two scans | `block.ref(WORK, block.latest_scans(2))` |
| 6 | One pair per axis (0, +h, 0, −h) | `r = block.pair(WORK, axis, block.latest_scans(4), H_UM)`, `figures.pair(r)` |
| 7 | The detune, typed by hand | `block.sync(WORK, read_pvs=True)` |
| 8 | Return: scan, step, type, applied, repeat | `r = block.step(WORK, block.latest_scan(), "return", check_pvs=True)`, `figures.step(r)`, `block.applied(WORK, read_pvs=True)` |
| 9 | Sergei's `bunch_measure` before the overlap (his notebook) | |
| 10 | Overlap in y, then x and y | `block.step(..., "overlap")`, then `channels=["x1", "x2", "y1", "y2"]` |
| 11 | `bunch_measure` again; `machine` logged; back to the start setpoints | `block.machine(work=WORK)`, `block.status(WORK)` |
| 12 | After a dead kernel: settings, then status (the block is in the work folder) | `block.status(WORK)` |
| 13 | Every call and its options; what is refused, and why | |

`latest_scan()` / `latest_scans(n)` take the newest pySliceBPM files from `/u1/facet/matlab/data/YYYY/YYYY-MM/YYYY-MM-DD/` and print each with its age, so the operator sees which files a call uses. A refused call prints `REFUSED:` and why.

**Reading pySliceBPM's files** (checked against its code, Yiheng's `slicebpm2027_1204`, 12-04):
- Only continuous scans (`pySliceBPM_NNNNN_cont_<date>-<time>[-microseconds].h5`) are picked up.
- pySliceBPM saves every shot under `raw/` but only the shots its filters keep under `analyzed/`, in the same order. The reader lines the two up on each shot's energy (E0 + E_SLOPE × BPM 2445 x) and charge, and refuses a file where they do not line up.
- `z_target` may be a name (`'IPWS1'`); the number is read from `z_target_m`.
- A BPM offset set in pySliceBPM (e.g. its 1.35 mm on 3218 x) changes only its own `analyzed/` positions. The tool reads `raw/`, and its quantities (differences from the reference, drive − witness) do not depend on a constant offset.

Type the moves, run `applied`, and only then take the next scan. A scan that started before the last `applied` or `sync` is refused, as is a scan already used.

The step also compares what the scan shows with the change the last moves should make, and refuses below half of it. That only works when the predicted change is well above the noise (its error below 0.15). In the simulation, steps of about 100 µm never got there. For those steps, the setpoints each scan records (below) catch moves marked but never typed, and with `check_pvs=True` a GUI that differs from the tool's setpoints is refused before the scan is read.

## What each step prints and checks

- **The move table**, with the predicted miss after the step, the singular values, and the largest predicted change outside the objective (overlap).
- **IP offsets.** Witness − drive x, x′, y, y′ at the scan's `z_target` (IPWS1), in the convention of Sergei Kladov's `bunch_measure`, with his 20 µm / µrad target.
  - Per shot they come from BPMs 3156 and 3218 through the scan file's transport matrix, and equal pySliceBPM's own analysis.
  - They are averaged over the reference's energy windows, which are printed.
  - The drive is chirped, so the values depend on those windows. On 12-03, x′ moves by 120 µrad between drive windows ending at 10.00 and 10.155 GeV.
  - Follow them from scan to scan. Don't compare them with `bunch_measure`'s numbers, which use fixed jaw windows.
- **Spacing.** The model's change of the drive–witness spacing and of drive σz, for this step and since the start. x offsets in S2EL and S2ER change BC20's R56. Overlap holds the spacing change since the start to about 1 µm, softly (`spacing_tol_um`).
- **Pots.** `check_pvs=True` refuses while a mover's pot is more than 0.1 mm from its setpoint, after subtracting its offset at `init`. A refused scan is not used up; take a new one once the movers have arrived (1–12 s). `applied` and `sync` with `read_pvs=True` warn.
- **Transmission.** Each scan's TMIT 3218 / 2445 against the reference's, with a warning below 95 %.
- **The scan's own record of the movers.** Since 12-04 pySliceBPM records the 8 mover setpoints and the 4 sextupole strength readbacks at the end of each sweep. `ref`, `pair` and `step` refuse a scan whose setpoints differ from the tool's record by more than 5 µm; for a pair, from 0, +h, 0, −h on its axis. This catches what the change check misses on ordinary steps: moves marked `applied` but never typed (refused on all four simulated machines), a pair file out of place, a mover moved by hand. They also refuse a scan whose strengths differ from the reference's by more than 0.1 %. Older scans are noted, not checked.

**`machine()`, on demand.** It reads 130 PVs and flags any that differ from the 12-03 fit point. The fit took only L1, L2 and B5D36 from the machine; everything else is its fitted 12-03 state, so any other change moves us off the fit point.
- **What it reads:** the deploy's step-record groups.
  - Magnets: FF and spectrometer quads, FF correctors, LI19 launch quads, sextupole supplies.
  - Slow PVs: movers and pots, L2 klystrons, laser, gun water, the 2085 collimator.
  - Beam PVs: toroids, BPMs, injector RF, laser power. These are read 20 times, 0.25 s apart, and the median is used.
- **The rule** is the re-anchor's: a PV is flagged outside the 12-03 14:00–22:50 median ± max(0.1 %, its 5–95 % spread over steps).
  - Values that held steady on 12-03, such as the FF correctors and movers, flag on any change.
  - Beam PVs drifted on 12-03, so their tolerances are wide: charge at 2452 ±6.7 %, BPMs 0.04–0.5 mm.
  - Mover setpoints and pots are flagged once the block has moved them.
- **Example:** on the 12-04 02:17 return trial's records it flags XC1FF and XC3FF (changed since 12-03), plus LI13 klystron 4's amplitude and the gun's chilled-water temperature, both at 1.2–1.3 × their tolerance.
- It prints only, and refuses nothing.

## Offline

```
pixi run test        # all tests (about 20 s)
pixi run lint        # ruff: undefined names, unused imports, syntax
pixi run code-hash   # sha256 of the package source; check_env() prints it on the host
```

The environment is pinned to facet-srv01's `python3` (numpy 2.4.6, h5py 3.12.1, pyepics 3.5.8, Python 3.12) and the deploy's matplotlib (3.10.3).

What the tests cover:
- **`test_console.py`** runs the console's cells in order against a simulated machine (a dry run): between cells it does the operator's part (the scans, each pair's moves, the detune, typing each table), with a fake pyepics serving the simulated GUI and pots. It also checks that every call in the notebook matches its function's arguments.
- **`test_block.py`** runs the whole block (`tests/sim_machine.py`, calling `block.py`) against four simulated machines, each deliberately unlike the model:
  - a different L1/L2 grid point, a reshaped charge profile, an energy offset;
  - columns scaled 0.8–1.25 and mixed with a neighbour, with random GUI signs;
  - 5 % quadratic terms, BPM offsets, drift, and per-shot noise as on 12-03.

  The results must equal `tests/data/expected/` (made with the tool as reviewed on 12-04), so they detect a change rather than prove correctness; the success bar is the independent check.
  - Before each move is typed, every row of the printed move table is checked against the tool's proposal and the simulated GUI: the axes moved, each axis's GUI PV, and now, move and new.
  - The mover-pot checks (a fake pyepics) run on a copy of each machine's work folder.
  - Copies of a finished block test the refusals the block does not reach:
    - a 10 µm typo;
    - a scan showing none of a large predicted change;
    - a scan started before a `sync`;
    - a new reference;
    - a pair without signal.
- **The other test files** check one module each, mostly on the 12-03 10:57 scan in `tests/data/`.
- **`test_read_only.py` is a lint.** It catches a write call, a file change outside the work folder, or a dynamic import added by accident. It cannot catch one disguised on purpose.
- **Python 3.6:** the package also runs under it, and the simulated block gives identical results; run `tests/sim_machine.py` with a 3.6 interpreter.

## On facet-srv01

Delivered as a git bundle, like the deploy repo. Here:

```
git bundle create ../to_srv01/slicebpm.bundle HEAD main
../to_srv01/to_srv01.sh ../to_srv01/slicebpm.bundle          # to ~fphysics/rwu4, prints its sha256 there
```

On facet-srv01 the first time: `cd ~/rwu4 && git clone slicebpm.bundle slicebpm-runtime`. After a new bundle: `git fetch --prune && git checkout -B main origin/main`.

Start Jupyter for the console in its own tmux session, from the repo, in the ACR production Python environment (its `python3` is the LCLS anaconda `python3_rhel7_env` with numpy, h5py, pyepics and matplotlib; `/usr/bin/python3` has no numpy). Port 18872, so it does not clash with the deploy console's Jupyter:

```
tmux new -s rwu4-slicebpm
cd ~/rwu4/slicebpm-runtime && export JUPYTER_TOKEN=$(openssl rand -hex 24) && echo "token: $JUPYTER_TOKEN" && jupyter notebook --no-browser --ip=127.0.0.1 --port=18872 --port-retries=0
```

The token is set by hand because Jupyter on facet-srv01 hides the one it makes (12-03). Ctrl-b d detaches; `tmux attach -t rwu4-slicebpm` returns.

Then here: `../to_srv01/jupyter_tunnel_srv01.sh 18872`, and open `console.ipynb` with the token. From an OPI: `ssh -L 18872:localhost:18872` to facet-srv01, then `http://localhost:18872/?token=...`. Its `check_env()` cell prints the code hash: compare it with `pixi run code-hash` here.

## History

- The first commit is the single-file tool as copied to facet-srv01 on 12-04 05:05 (sha256 `978b0222…`).
- Mover pots, spacing prediction and hold, transmission; still one file (`1f667ca9…`). Reviewed.
- Split into the package with no change in behaviour (the same results and printed output on four simulated machines), and the pytest suite.
- IP offsets in `ref` and `step` (printout only).
- `machine`: the 12-03 fit point's PVs against their values now (on demand, printout only).
- The console notebook: `block.py` keyword functions replace the command line; figures; the newest scans; a dry run of the notebook in tests.
