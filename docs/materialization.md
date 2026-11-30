# Spatial materialization

Since euler-loading 2.25.0, you can opt in to capturing crop and resize execution
and writing the resulting arrays as indexed datasets. The writer records verified
provenance in the `euler_transforms` 2.0 addon. Reload reads the stored data and
validates the records. Replay is a separate, explicit operation. Define the
operations and their inputs with a [serializable resize/crop plan](transform-descriptors.md).

Install euler-loading using the [README instructions](../README.md#install).
The package declares its compatible ds-crawler and euler-dataset-contract
dependencies in [pyproject.toml](../pyproject.toml). The example below uses the
`torch_cpu` backend, which requires PyTorch from the `[gpu]` extra.

For a config-driven exporter, use `euler-preprocess spatial`. This workflow
covers spatial export and reload. Evaluator pairing and benchmark alignment are
outside its scope. See the [euler-preprocess spatial guide](https://github.com/d-rothen/euler-preprocess/blob/main/docs/spatial.md).

```python
from euler_loading import SamplePreprocessor, execution_profile, output_encoding

# dataset is a MultiModalDataset with the actual source decoders and no opaque
# transforms. fields and image_planes are explicit descriptor bindings.
sources = dataset.describe_transform_sources(fields, revisions=source_revisions)
plan = SamplePreprocessor.from_config(preprocessing).export_descriptor(
    fields=fields, image_planes=image_planes, sources=sources,
    execution=execution_profile("torch_cpu"),
)
capture = dataset.enable_transform_capture({"default": plan})
ids = [dataset.sample_full_id(i, "rgb") for i in range(len(dataset))]
writer = dataset.create_output_writer(
    "rgb", "/output/rgb", derivation=plan,
    dataset_id="cropped_rgb", revision="export_v1",
    encoding=output_encoding("npy"), expected_full_ids=ids,
)
for i in range(len(dataset)):
    sample = dataset[i]  # values plus per-sample provenance, including in workers
    dataset.write_sample(i, {"rgb": sample["rgb"]}, writer,
                         provenance=sample["provenance"], sidecar=True)
writer.finalize()
```

Each selected output needs its own writer and distinct dataset ID. NPY stores
arrays exactly, including K and rays. For PNG, use `png_rgb8` with HWC float32
RGB in `[0, 1]`, `output_encoding("png_depth16", scale=0.001)` with HW float32
depth, or `png_mask8` with HW boolean masks. All depth outputs require decoded
values in `meter`. PNG rejects clipping and pins NumPy/Pillow versions. Output
profiles, dimensions, file types and depth scale come from the output codec,
and per-file encoding metadata is checked on reload.
Different variant sizes omit dataset-wide dimensions. The writer never uses
source metadata as encoder arguments.
PNG refuses quantization that changes invalid-pixel classification. Ordinary
source attributes are retained; current encoding and receipt metadata are rebuilt.
Validated ZIP destinations use the `.zip` suffix (also when `zip=True` is given).

To change output IDs, pass `output_full_ids={"rgb":"/scene/frame/crop_a"}` and
optionally `output_basenames={"rgb":"crop_a.png"}` to `write_sample`. By default,
`write_sample` keeps the source ID. The receipt always records the mapping.
For multiple geometries or calibrations, freeze `{variant_id: descriptor}` in
both capture and the writer, then use
`dataset.capture_sample(i, variant_id="crop_a")`. A variant is a declared recipe,
not a filename convention. More than one calibration requires an explicit
qualified selection. This API executes one concrete source plane per variant;
it does not guess layouts, sensor pairing or per-frame crop boxes.

`CalibrationView(plan, execution_receipt, "intrinsics")` provides a typed
`one_per_output` view, its pinned source and applicability. Its `resolve(K)`
method checks decoded identity and reproduces the calibrated matrix without
mutating source K. Alternatively, create a writer for the `intrinsics` field to
materialize per-frame K as its own output modality.

In this example, `original_K` and `original_sample` are the decoded inputs for
sample 0 before the crop or resize.

```python
from euler_loading import CalibrationView, replay_from_arrays

sample = dataset[0]
view = CalibrationView(plan, sample["provenance"]["execution"], "intrinsics")
K_out = view.resolve(original_K)
replayed = replay_from_arrays(plan, sample["provenance"]["execution"], original_sample)
# Also check files and their pinned source identities:
capture.replay(0, sample["provenance"])
```

Array replay checks the supplied decoded arrays, not independently supplied
file hashes. Standalone `execute_with_receipt` therefore emits metadata-only
provenance. Strict materialization requires `DatasetCapture`: it checks complete
source file manifests and the actual decoder identity, decodes the same checked
bytes, and replays again before publication. Metadata-only and unverified
immutable-snapshot sources are refused. This deliberate strict scan/replay cost
is opt-in. The low-level `create_dataset_writer_from_index` accepts the same
output options plus `capture=`; it refuses an unsupported verification context.

Failed encoders commit no entry. Finalization checks the expected qualified IDs,
receipts, actual bytes and source-backed replay before publication. Directory
resume uses `resume=True` with the identical frozen plan/revision; repeating a
write/save is idempotent, while changed values/attributes/recipes conflict. ZIPs
are private until finalization and support one owner/one finalization, without
resume. Reading a dataset uses crawler's validated generation pointer and never
executes persisted operations or installs code.

The common geometry helpers now use `K_out = C @ R @ K`, including skew under
nonuniform resize. This corrects the previous legacy skew discrepancy and can
change floating-point rounding slightly compared with elementwise arithmetic.
Resize/crop ordering, half-pixel centers and explicit depth/mask/ray policies
remain unchanged. Existing plain callables and files-only destinations retain
their ordinary APIs; they do not acquire strict replay claims automatically.
