# Kaggle submission — TransferPolicy V2/V3/V4

Selected V4 candidate: [v4/transfer_v4.ipynb](./v4/transfer_v4.ipynb), pressure-only (`transfer_v4_pressure`).
V3 backup: [v3/transfer_v3.ipynb](./v3/transfer_v3.ipynb).
V2 backup: [transfer_v2.ipynb](./transfer_v2.ipynb).

Each notebook embeds its selected local controller unchanged and adapts it to the
official `smart_buildings_inference_server.Policy` interface. It has no learned
weights and needs only NumPy plus Python's standard library for control decisions.
The gateway and simulator come from the competition input, not from this package.

Official reference: [Ayush Rai's TransferPolicy Notebook](https://www.kaggle.com/code/ayushrai1114/transferpolicy-notebook).

## Run on Kaggle

1. Log into Kaggle and ensure you have joined the competition and accepted its rules.
2. Create a private notebook for the competition and import [v4/transfer_v4.ipynb](./v4/transfer_v4.ipynb).
   The V3 and V2 notebooks above remain available as backups.
   Alternatively, copy the official reference notebook, then import this notebook.
3. Attach the **Smart Buildings Competition** input. The official mount is
   `/kaggle/input/competitions/neurips-2026-smart-buildings/`.
4. Select CPU and turn Internet **Off**. There is no `pip install` or download cell.
5. Run all cells / Save Version with Run All. The final cell starts the official
   inference server, following the organizer's reference notebook.
6. An ordinary run should evaluate the public example. Check for successful
   gateway completion and a finite reward. This is not a hidden-test score.
7. Do not click Submit until you intend to use a competition submission attempt.
8. After a successful saved version, submit that V4 version to the competition.
   Record its version, status and eventual public score. A sample gateway reward
   is not the leaderboard score. Submission evaluation may continue after the saved run.

The matching policy Python file and manifest are provenance/reproduction files; the notebook
already embeds the policy, so they do not have to be attached as separate inputs.
The manifest's NumPy version records the local build environment; it is not an
instruction to install packages in Kaggle.

## Rebuild and check locally

From the repository root, using its configured Python environment:

```powershell
& ./.venv/Scripts/python.exe build_submission.py
& ./.venv/Scripts/python.exe validate_submission.py
# V3 writes only under submission/v3; it preserves the V2 package above.
& ./.venv/Scripts/python.exe build_submission.py --version v3
& ./.venv/Scripts/python.exe validate_submission.py --version v3
# V4 writes only under submission/v4; preserves V2/V3 packages.
& ./.venv/Scripts/python.exe build_submission.py --version v4
& ./.venv/Scripts/python.exe validate_submission.py --version v4
```

Rebuilding refreshes the embedded policy and its source/notebook hashes. Run
validation again after every rebuild. `local_validation.json` describes the last
local check; it does not establish that the official Kaggle gateway has run.

Local validation checks syntax, source/embedded/notebook hashes, exact action equality
with the selected source controller, action bounds and
dtypes, and short real-simulator rollouts on three building layouts, with network
connections blocked. The adapter's base interface is checked with a small
stand-in because the official gateway is not supplied by the starter kit.
This stand-in is test-only and is not included in the submission notebook.

For V3/V4 the three local layouts are buildings 1, 4 and 2: four synthetic thermal
states plus 24 simulator steps per layout. `mean_packaged_action_ms` measures only
the packaged controller call; the comparison/validation timing is a separate field.
These short runs test packaging, not seven-day comfort or official runtime limits.
The V4 report also times Bang-Bang on the same observations. These local call
timings do not certify the competition's official end-to-end runtime limit.

V4 embeds V2 + V3 + only the selected pressure-only class. The two pressure
constants are read from the source and embedded as literal values, avoiding the
rejected hysteresis/dwell implementation. Hashes cover all three source files.
Details and evidence: [V4 team notes](../docs/transfer-policy-v4.md).

**V4 still needs a real Kaggle run:** official gateway transport, Kaggle notebook
execution, competition runtime limits and hidden-test scoring are not certified by
the local contract stand-in. This packaging step does not submit to Kaggle. The user previously
reported a successful V2 submission; its old manifests/reports are preserved rather
than rewritten to imply newly verified evidence. See the [V3 team notes](../docs/transfer-policy-v3.md).

The starter kit is Apache-2.0; preserve its [license](../LICENSE) and
[attribution notice](../NOTICE) when redistributing code.
