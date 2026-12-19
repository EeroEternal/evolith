# Offline Python candidate layer

Start from the approved parent and the isolated candidate workspace.
Use XEngineWorkspace.freeze_source to rebuild the pinned EvoKernels wheel.
Keep the original patch, parent and archive in the experiment lineage.

```python
from evolith.xengine.candidate_layer import build_layer
manifest = build_layer(
    frozen_archive, layer_tar,
    base_manifest_sha256=approved_image_digest,
    config_sha256=controller_config_digest,
)
with manifest_path.open("x") as output:
    output.write(manifest.model_dump_json(indent=2))
```

Both input digests are lowercase SHA-256 hex strings. Store the returned
manifest fingerprint separately on the controller. Apply the uncompressed
OCI tar only inside a fresh isolated worker container on the pinned base.
Use /opt/evolith/worker first on the worker Python import path. Never mount
the layer into Evalith. This layer covers Python and packaged kernel source.
Changes to the native server, bootstrap or dependencies need a separate build.

Before comparing performance collect observed imports, actual worker inventory
and wheel digests, config and layer digests, and serving path hits for every
rank independently. The worker inventory hash covers sorted JSON mapping
worker/xengine_worker paths to SHA-256 values with Python default separators.
Call require_rank_coverage with the pinned manifest, controller observations,
layer path, world size and nonempty runtime target paths relative to the
worker import root. Missing evidence blocks comparison. Never synthesize
observations from the expected manifest. A matching layer does not establish
execution. Existing policy execution audit, correctness and admission rules
still apply. This module does not deploy, update services or grant promotion.

Use verify_installed_worker on the controller with the signed-off manifest,
layer tar and a read-only snapshot of /opt/evolith/worker. Disable Python
bytecode writes in the worker and keep JIT output outside this immutable
tree. The check rejects additional files, changed sources, missing content,
symlinks and hardlinks. Never import worker modules into the judge.
