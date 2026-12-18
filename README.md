# LeRobot training for Viam

A Viam custom training script (`lerobot-training/`) that trains a [LeRobot](https://github.com/huggingface/lerobot)
policy from a Viam **sequence dataset**, for the `viam-labs:vla:policy` module. Pipeline: sequence dataset,
LeRobot dataset (via `viam-sequence-to-lerobot`), `lerobot-train`, checkpoint. LeRobot is pinned to commit
`02655292c` in the container.

## Quick start

The script is public in the Viam registry as `viam-labs:lerobot-training`, and the container is public on Docker Hub,
so you don't need to build anything. Record a sequence dataset ([section 1](#1-record-demonstrations)), then, once
per org, register the container:

```sh
viam train containers register --org-id=<org-id> \
  --uri=docker.io/hipsterbrown/viam-lerobot-training:0.3.0-1 --description="LeRobot 02655292c training, converter v0.2.0"
viam train containers list --org-id=<org-id>    # note the container's id
```

and submit a job in the dataset's org (arguments in [section 2](#2-custom-arguments)):

```sh
viam train submit custom from-registry --dataset-id=<dataset-id> --org-id=<org-id> \
  --model-name=<name> --model-version=1 \
  --script-name=viam-labs:lerobot-training --version=0.3.0 --container-id=<container-id> \
  --args=arms=follower-arm,cameras="'overhead-cam wrist-cam'",image_size=224,policy=act
viam train logs --job-id=<job-id>
```

Deploy the trained model with the `viam-labs:vla` module ([Module config](#module-config)). Sections 3 to 5 are for
running locally or building and uploading your own copy.

## 1. Record demonstrations

For custom sensors or action vectors, see [custom layouts](#custom-layouts). For the standard layout,
configure the [capture control sensor](https://docs.viam.com/data/capture-sync/capture-on-demand/) with:
- each camera on `GetImages`;
- the follower arm on `JointPositions`;
- optionally one gripper on `DoCommand`, with a fixed `docommand_input` whose response holds its position as a number (under `position` unless you set `gripper_key`). The value is trained on unscaled unless you pass `gripper_open` / `gripper_closed` (below);
- optionally, a teleop leader arm on `JointPositions`.

Use the same frequency for all of them, e.g. 10 Hz. Every frame needs a reading from every component within 50 ms. Call
`start_capture` with `{"tags": ["cmd:<instruction>"]}` (or `task:<instruction>`) at the start of each
demonstration and `stop_capture` at the end. Each pair becomes one sequence, and each sequence becomes one
training episode. Add the sequences to a sequence dataset.

Give each task its own instruction, e.g. `cmd:open the box`. VLA policies (smolvla, pi0, pi05, cosmos3) learn one
policy that follows whichever instruction it is given; ACT and diffusion ignore the text and blend every task into one behavior.

## 2. Custom arguments

| arg | default | meaning |
|---|---|---|
| `layout` | unset | local path to a [custom layout](#custom-layouts) JSON file |
| `layout_b64` | unset | same JSON encoded for a Viam job, mutually exclusive with `layout` |
| `base_target` | `as_recorded` | optional `relative_pose` transform for planar base targets with π0.5 and GR00T |
| `tolerance_s` | `0.05` | maximum time offset in seconds for matching captured readings |
| `image_pad` | `false` | pad to a square of `image_size` pixels (default 224 when padding). GR00T always pads |
| `arms` (alias `arm`) | standard layout only, required | one or more follower arms, space-separated |
| `grippers` | unset | none, or one per arm in the same order, captured with `DoCommand` |
| `gripper_key` | `position` | numeric field of the gripper's `DoCommand` response |
| `gripper_open`, `gripper_closed` | unset | the gripper's raw reading fully open / fully closed (both, with `grippers`). State and action become 0 = open ... 1 = closed (clamped), what `vla:controller`'s `do_command` gripper feeds the policy. Without them the raw value is trained and the controller's scale won't match |
| `action_space` | `joints` | `ee` trains on the absolute end-effector pose plus gripper (needs `EndPosition` captured; not with a leader `action_source`) |
| `cameras` | standard layout only, required | space-separated camera components; the first is the frame clock for the standard layout |
| `action_source` | `next_state` | or a leader arm component whose `JointPositions` is the action (one arm, arm-only: not with a gripper) |
| `fps` | `10` | match capture `frequency_hz` for standard datasets, or choose the resampling rate for custom layouts |
| `image_size` | unset | downscale the longest image side. `224` makes jobs much faster |
| `vcodec` | `auto` | `auto` uses the first hardware encoder that works on the machine, else software |
| `workers` | half the cores with `image_size` | conversion processes; otherwise the converter's choice |
| `task` | unset | instruction for sequences without a `cmd:` or `task:` tag |
| `policy` | `act` | a curated name (below) or any LeRobot policy type |
| `pretrained` | the curated base | checkpoint to fine-tune (Hugging Face id, directory, or `viam:<org_id>/<model>@<version>`); the job downloads it |
| `steps` | LeRobot's | training steps |
| `batch_size` | LeRobot's | per device |
| `checkpoint` | `best` for `act`, else `last` | `best` packages the checkpoint with the lowest `eval_loss`; `last` packages the final one. See [Choosing a checkpoint](#choosing-a-checkpoint-when-to-trust-eval-loss) |
| `early_stop_patience` | (off) | stop after this many consecutive evals without improvement; opting in for diffusion, smolvla, pi0, pi05 or cosmos3 logs a warning, since their eval loss is a weak signal |
| `early_stop_min_delta` | `0` | an eval improves only if `eval_loss < best - min_delta` |
| `state_noise_std` | `0` | Gaussian noise added to `observation.state` in training, as a fraction of each dimension's std (e.g. `0.2`), so the policy leans on the cameras more |
| `state_dropout` | `0` | probability that a sample's `observation.state` is replaced by the dataset mean (e.g. `0.25`) |
| `extra` | unset | raw `lerobot-train` flags, applied last, e.g. `extra="'--policy.chunk_size=50 --policy.n_action_steps=50'"`. `--save_checkpoint` is rejected |

To fine-tune from a model already in the Viam registry (for example a previous SmolVLA run), pass
`pretrained=viam:<org_id>/<model_name>@<version>`. The job downloads the package with its own `API_KEY`/`API_KEY_ID`
and uses the folder holding its `config.json` as the base checkpoint.

Every run holds out 10% of episodes and reports `eval_loss` next to the training loss.

With `checkpoint=best`, eval loss picks the checkpoint and can stop the run (`early_stop_patience`). Checkpoints are
saved at every eval (`save_freq` follows `eval_steps`, 1000 unless `extra` changes it), and only the best and the
newest stay on disk. If you opt into `best` for pi0 or cosmos3, saving at every eval is costly (large checkpoints), so
they evaluate every 5000 steps (cosmos3_edge too; pi05 is LoRA, so its checkpoints stay small). You can set
`eval_steps` through `extra` for any policy. A `save_freq` in `extra` is kept, but the best checkpoint can then only
come from steps that have both a save and an eval. When `steps` is not a multiple of `eval_steps`, the final save has
no eval and is never a `best` candidate.

### Choosing a checkpoint: when to trust eval loss

`eval_loss` is the policy's own training loss, computed on the held-out 10% of episodes every `eval_steps`.

- **ACT** trains with an L1 loss on the actions, so eval loss tracks action quality. `checkpoint=best` and early
  stopping are sound there. In our pick-to-bin sim, eval loss flattened by about 10k steps (0.150) and stayed within
  0.147-0.157 through two 60k runs. A 20k run packaged its best checkpoint, step 18k, which succeeded on 24 of 30
  seeds; a 30k run with early stopping stopped at 28k with the same best step.
- **Diffusion and the flow-matching policies** (smolvla, pi0 (not yet tried in sim), pi05 (not yet tried in sim),
  cosmos3 (not yet tried in sim)) train on a denoising or flow-matching loss sampled at random noise levels and
  timesteps. It is a noisy estimate, its minimum can land very early, and it can rise while rollouts improve. In the
  same sim, diffusion's best eval loss was at step 2k and scored 0 of 30 (incoherent chunks); smolvla's eval loss rose
  from 0.258 at 1k to 0.642 at 11k, so best packaged step 1k, which also scored 0 of 30 (coherent but undertrained
  chunks). Trained for a fixed length and packaged at the last step instead, the same policies succeeded: smolvla at
  20k steps on 20 of 30 (its eval loss had risen to 0.88), diffusion at 100k steps on 16 of 30.

So those policies default to `checkpoint=last`: set `steps` yourself (LeRobot's default is 100k; follow the policy's
recipe) and the final checkpoint is packaged. Judge by rollouts. To choose a step count, train runs of different
lengths (or versions), deploy each to `vla:policy`, and compare task success over the same set of starting conditions.

### Curated policies

| `policy` | base checkpoint | notes |
|---|---|---|
| `act` | none (trained from scratch, ImageNet ResNet18 backbone) | ignores task text. Turns off DDP's unused-parameter search (`--accelerator.ddp.find_unused_parameters=false`), about 6% faster on 2 GPUs |
| `diffusion` | none | ignores task text |
| `smolvla` | `lerobot/smolvla_base` | loads SmolVLM2 weights (cached in the image) |
| `pi0` | `lerobot/pi0_base` | |
| `pi05` | `lerobot/pi05_base` | LoRA (rank 32, alpha 32, lr 2.5e-4 decaying to 2.5e-5): a full fine-tune does not fit one 40 GB GPU; the adapter is merged at packaging and saved in bf16. Chunk 20 / 20 steps (2 s at 10 Hz; LeRobot's LIBERO recipe is 50/10). The recipe sets bf16 and gradient checkpointing (the config defaults to float32 without it, which ran out of memory on a 40 GB A100 at batch 16 and 32 per device). Use `batch_size=16` per device (32 on 2 GPUs) until 32 is confirmed to fit on 40 GB; jobs can land on 40 GB GPUs. Size `steps` by epochs, e.g. about 10 epochs (LeRobot's LIBERO recipe is about 7). Needs the full container: the gated PaliGemma tokenizer is cached there |
| `cosmos3` | `lerobot/Cosmos3-Nano` | policy type `cosmos3_nano`; bf16, gradient checkpointing. 16.5B params: needs 80 GB GPUs (LoRA at batch 4 needs 64 GB); use `cosmos3_edge` on 40 GB. Selecting it logs a warning |
| `cosmos3_edge` | `lerobot/Cosmos3-Edge` | LoRA (rank 16, alpha 32, lr 5e-4), `use_state` on, chunk 16, bf16. Leaving out `steps` now defaults to 16000, and the lr schedule (warmup `min(500, steps/10)`, decay to `steps`) follows it unless `extra` sets them. `view_description`'s default assumes the camera order "third-person then wrist": pass cameras in that order |
| `cosmos3_edge_full` | `lerobot/Cosmos3-Edge` | `cosmos3_edge` without LoRA: every weight trained in bf16 at the recipe's lr 5e-5 (float32 weights, grads and Adam state need ~42 GB per GPU). Add `--ema.type=…` in `extra` to train EMA weights; packaging then ships `pretrained_model_ema` |
| `cosmos3_edge_full_fp32` | `lerobot/Cosmos3-Edge` | The same full fine-tune with float32 master weights, FSDP2 sharded over **exactly 2 GPUs** (`--parallelism.dp_shard=2`), bf16 compute and reduction |
| `groot` | `nvidia/GR00T-N1.7-3B` | GR00T N1.7 (Cosmos-Reason2-2B backbone). LeRobot's defaults: LLM and vision tower frozen, projector and action head tuned; GR00T normalizes state and action itself. Chunk 16 (its native horizon is 40), 20000 steps, eval every 5000. GR00T stacks its cameras into one array, so every camera is padded to `image_size` x `image_size` (224 unless set), black on the left and top; deploy it with the controller's `image_fit: "pad"`. Needs the full container: the gated Cosmos-Reason2-2B processor files are cached there. The job downloads GR00T's 6.9 GB of weights at start |
| `xvla` | `lerobot/xvla-base` | X-VLA 0.9B (Florence-2 backbone), LeRobot's fine-tune recipe: everything trained, bf16, 20000 steps, eval every 5000. The base's architecture fields are pinned (its Florence-2 config, `max_state_dim` and `max_action_dim` 20, so at most 20 state and action dims: two arms by joints fit, three don't; three views resized and padded to 224x224 inside the model, so no `image_pad` is needed). `action_mode=auto` (plain MSE over our action channels) rather than `ee6d`, whose fixed layout expects metres and BCE grippers; state and action are MEAN_STD-normalized. Chunk 30 (the base's), language padded to 64 tokens |

`evo1` is not curated: its recipe is two-stage (stage 1 from `--policy.type=evo1`, stage 2 from the stage-1
output) and there is no released LeRobot-format base checkpoint. Use `policy=evo1` with `extra` for the flags you need,
e.g. `policy=evo1,extra="'--policy.pretrained_path=<stage1-output> ...'"`. Any other LeRobot policy type works the same way.

## 3. Run locally

```sh
viam dataset export --dataset-id=<id> --destination=export/
cd export && unzip *.zip && cd ..    # parquets must sit next to binary_data/
docker run --rm --platform linux/amd64 --shm-size=2g -v "$PWD":/work -w /work \
  -e PYTHONPATH=/work/lerobot-training <image> python3 -m model.training \
  --binary_data_file=export/binary_data.parquet --tabular_data_file=export/tabular_data.parquet \
  --sequences_file=export/sequences.parquet --model_output_directory=out \
  --arms=follower-arm --cameras="overhead-cam wrist-cam" --image_size=224 --steps=2000
```

`viam training-script test-local` does not support sequence datasets.

Build a local `<image>` with
`docker buildx build --platform linux/amd64 -f container/Dockerfile --secret id=hf_token,src=$HOME/.cache/huggingface/token -t viam-lerobot-training:dev --load .`

Tests: `pip install -r requirements-dev.txt`, then `python -m pytest -q`. Tests marked `lerobot` need LeRobot installed
(`requirements-lerobot.txt`, or the container); the end-to-end smoke test trains a tiny ACT on CPU in about 10 s.

## 4. Build and register your own container

```sh
docker buildx build --platform linux/amd64 -f container/Dockerfile \
  --secret id=hf_token,src=$HOME/.cache/huggingface/token \
  -t docker.io/<user>/viam-lerobot-training:<version>-<n> --push .
viam train containers register --uri=docker.io/<user>/viam-lerobot-training:<version>-<n> \
  --description="LeRobot 02655292c training" --org-id=<org-id>
```

Override `--build-arg LEROBOT_REF=<commit>` or `--build-arg CONVERTER_REF=<commit-or-tag>` to change the pinned
LeRobot or `viam-sequence-to-lerobot` revision. The Docker Hub repo must be public. Never re-push a tag that's already registered; bump `<n>` instead.

Building needs a Hugging Face token (from `hf auth login`) whose account has accepted the terms of
`google/paligemma-3b-pt-224`; the image redistributes that tokenizer under the Gemma Terms of Use,
included at `/opt/licenses/GEMMA_TERMS.txt`.

## 5. Upload your own copy and train

```sh
COPYFILE_DISABLE=1 tar --exclude=__pycache__ -czf lerobot-training.tar.gz lerobot-training/
viam training-script upload --path=lerobot-training.tar.gz --org-id=<org-id> \
  --script-name=lerobot-training --version=1 --type=robot_policy \
  --framework=registry --module-resource=viam-labs:vla:policy \
  --url=<repo-url>
# Once, to describe the script in the registry (update requires --visibility):
viam training-script update --org-id=<org-id> --script-name=lerobot-training --visibility=private \
  --framework=registry --module-resource=viam-labs:vla:policy \
  --description="Train LeRobot policies on a Viam sequence dataset."
viam train submit custom from-registry --dataset-id=<dataset-id> --org-id=<org-id> \
  --model-name=<name> --model-version=1 --version=1 \
  --script-name=<org-id>:lerobot-training --container-id=<container-id> \
  --args=arms=follower-arm,cameras="'overhead-cam wrist-cam'",image_size=224,policy=act
viam train logs --job-id=<job-id>
```

Re-uploading the script? Bump `--version` on upload and submit together. `--module-resource` needs
`--framework=registry`, which deploys the trained model together with the policy module.
Run the job in the dataset's org: reading another org's images fails with `OSError: [Errno 5]` on `/gcs/...`.

### Outputs

Everything in `--model_output_directory` is published as the model version:
`config.json`, `model.safetensors`, the pre/post-processor files, `meta/info.json` (the model's feature keys and dimensions), `train_metadata.json` (flags, final losses, episode and frame counts, versions)
and `model_metrics.json` (charted on the job page).

## Module config

Deploy the trained model as an ML model package for the `viam-labs:vla:policy` service, then pair it with a
`viam-labs:vla:controller` (see the [module README](https://github.com/viam-labs/vla-inference-service)).
`cameras` is a `{feature_key: camera}` map and `state_joint_indices` is required: current `vla` rejects the list form
and does not infer either from `meta/info.json`. The feature keys are `observation.images.<camera>` with `-` and `.` in the
camera name replaced by `_`; `state_joint_indices` lists the arm joints in the state (`[0 .. n_joints-1]`, e.g. `[0,1,2,3,4]`).

```json
{
  "policy_service": "vla-policy",
  "arm": "follower-arm",
  "cameras": {"observation.images.overhead_cam": "overhead-cam", "observation.images.wrist_cam": "wrist-cam"},
  "state_joint_indices": [0, 1, 2, 3, 4],
  "task": "open the box"
}
```

For a VLA model, `{"command": "start", "task": "close the box"}` overrides the configured `task`.

### Several arms

`arms="'left-arm right-arm'"` with `grippers="'left-gripper right-gripper'"`. `joints` rows are each arm's joints then
its gripper, in order; `ee` rows are every arm's pose (its own base frame) then every grip, which is `vla:controller`
`ee-pose` with `reference_frame: <arm>_origin` per limb. `joints` with several arms deploys with `vla:controller`
`limbs`. `gripper_open`/`gripper_closed` apply to every gripper.

## Development

```sh
docker run --rm --platform linux/amd64 --shm-size=2g -v "$PWD":/work -w /work \
  -e PYTHONPATH=/work/lerobot-training:/work/tests <image> python3 -m pytest -q -m "not gpu"
```

Opt-in GPU smoke tests (`-m gpu`, need a CUDA device and large downloads): `LEROBOT_TEST_SMOLVLA=1` and
`LEROBOT_TEST_COSMOS3=1` (`policy=cosmos3_edge`) and `LEROBOT_TEST_PI05=1` (pi05 LoRA, through packaging) each turn on a
2-step run through `model.training.main`.

## Custom layouts

Use a [converter layout](https://github.com/viam-labs/viam-sequence-to-lerobot/blob/336635d/README.md#custom-capture-layouts)
when the state includes extra sensors or the action has a different width. This needs the
[container](#4-build-and-register-your-own-container) and [script](#5-upload-your-own-copy-and-train)
from this revision. The quick-start image contains an older converter.

For example, save the following as `layout.json` to observe a camera mount's pan, tilt
and range while predicting only pan and tilt. Use the component names and payload paths
from your own captures. The order of the fields determines the order of the channels.

```json
{
  "cameras": {"front": "overhead"},
  "state": [
    {"component": "ptz", "method": "Readings", "path": "readings.pan", "names": ["pan"]},
    {"component": "ptz", "method": "Readings", "path": "readings.tilt", "names": ["tilt"]},
    {"component": "ptz", "method": "Readings", "path": "readings.distance", "names": ["distance"]}
  ],
  "action": [
    {"component": "ptz", "method": "Readings", "path": "readings.pan", "names": ["pan"]},
    {"component": "ptz", "method": "Readings", "path": "readings.tilt", "names": ["tilt"]}
  ]
}
```

For a [local run](#3-run-locally), use `--layout=layout.json` in place of the component
flags. The trainer checks all referenced streams before staging images. Omit the standard
arm, camera, gripper and action mapping options. To use the same layout with the Viam CLI,
encode the file as unpadded URL-safe Base64 so commas and equals signs in JSON cannot
split the argument.

```sh
LAYOUT=$(python3 -c 'import base64, pathlib; print(base64.urlsafe_b64encode(pathlib.Path("layout.json").read_bytes()).decode().rstrip("="))')
viam train submit custom from-registry --dataset-id=<dataset-id> --org-id=<org-id> \
  --model-name=<name> --model-version=1 --version=1 \
  --script-name=<org-id>:lerobot-training --container-id=<container-id> \
  --args="layout_b64=$LAYOUT,fps=10,image_size=224,image_pad=true,policy=act"
```

### Relative planar base targets

For π0.5 or GR00T, `base_target=relative_pose` requires an extra feature named
`base_origin` with channels `x, y, yaw` and three trailing action channels named
`base.dx, base.dy, base.dyaw`. Map both groups to the same world pose fields in
meters and counterclockwise radians. The converter samples the origin at the current
tick and each target at the next tick. The trainer expresses every future target in
the frame of the first observation in the window and preserves all preceding action
channels. It fits base statistics on the training split and applies them to both splits.

Keep `policy.use_relative_actions` disabled and use a controller that understands the
resulting forward, left and yaw displacements. This mode requires a map-style dataset.
