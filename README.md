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

Configure the [capture control sensor](https://docs.viam.com/data/capture-sync/capture-on-demand/) with:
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
| `arms` (alias `arm`) | required | one or more follower arms, space-separated |
| `grippers` | unset | none, or one per arm in the same order, captured with `DoCommand` |
| `gripper_key` | `position` | numeric field of the gripper's `DoCommand` response |
| `gripper_open`, `gripper_closed` | unset | the gripper's raw reading fully open / fully closed (both, with `grippers`). State and action become 0 = open ... 1 = closed (clamped), what `vla:controller`'s `do_command` gripper feeds the policy. Without them the raw value is trained and the controller's scale won't match |
| `action_space` | `joints` | `ee` trains on the absolute end-effector pose plus gripper (needs `EndPosition` captured; not with a leader `action_source`) |
| `cameras` | required | space-separated camera components; the first is the frame clock |
| `action_source` | `next_state` | or a leader arm component whose `JointPositions` is the action (one arm, arm-only: not with a gripper) |
| `fps` | `10` | must match the capture `frequency_hz` |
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
| `state_noise_std` | `0` | Gaussian noise added to `observation.state` in training, as a fraction of each dimension's std (e.g. `0.2`), so the policy leans on the cameras more. **Currently has no effect** (a known bug: batched loading bypasses it); the job logs a warning |
| `state_dropout` | `0` | probability that a sample's `observation.state` is replaced by the dataset mean (e.g. `0.25`). **Currently has no effect**, for the same reason; the job logs a warning |
| `labels` | unset | `viam:<org_id>/<name>@<version>`: a package of timed labels and task paraphrases, see [Language labels](#language-labels). Needs `label_mode` |
| `label_mode` | unset | `language`, the only mode. Needs `labels` |
| `label_command_fraction` | `0` | 0 to 1: the share of frames that train on their current subtask label instead of the task, see [Training on the current command](#training-on-the-current-command). Needs `label_mode=language` and `policy=pi05`, `pi0` or `smolvla` |
| `relative_actions` | `false` | `true` or `false`; for `pi0` and `pi05` with `action_space=joints`. See [Relative actions](#relative-actions) |
| `extra` | unset | raw `lerobot-train` flags, applied last, e.g. `extra="'--policy.chunk_size 50 --policy.n_action_steps 50'"`. Put a space, not `=`, between a flag and its value: the viam CLI refuses a second `=` in an option, and commas. `--save_checkpoint` is rejected, and so is `--policy.path` (use `pretrained`) |

To fine-tune from a model already in the Viam registry (for example a previous SmolVLA run), pass
`pretrained=viam:<org_id>/<model_name>@<version>`. The job downloads the package with its own `API_KEY`/`API_KEY_ID`
and uses the folder holding its `config.json` as the base checkpoint.

Every run holds out 10% of each task's episodes (at least one per task) and reports `eval_loss` next to the training loss.
To hold none out, `extra` needs `--dataset.eval_split 0` and `--eval_steps 0` together: with `eval_split=0` alone,
LeRobot stops the job after conversion.

With `checkpoint=best`, eval loss picks the checkpoint and can stop the run (`early_stop_patience`). Checkpoints are
saved at every eval (`save_freq` follows `eval_steps`, 1000 unless `extra` changes it), and only the best and the
newest stay on disk. If you opt into `best` for pi0 or cosmos3, saving at every eval is costly (large checkpoints), so
they evaluate every 5000 steps (cosmos3_edge too; pi05 is LoRA: its adapter is about 283 MB by arithmetic, before optimizer state). You can set
`eval_steps` through `extra` for any policy. A `save_freq` in `extra` is kept, but the best checkpoint can then only
come from steps that have both a save and an eval. When `steps` is not a multiple of `eval_steps`, the final save has
no eval and is never a `best` candidate.

### Relative actions

With `relative_actions=true` the policy predicts each joint's offset from the current state instead of its absolute
position. Grippers stay absolute. The job turns on LeRobot's `use_relative_actions`, excludes each gripper's channel
(`<gripper>.<gripper_key>`), and after conversion replaces the dataset's `action` statistics with those of the offsets
over chunks of `chunk_size`, which `lerobot-train` doesn't do itself. For that reason `extra` can't turn relative
actions on, or set `relative_exclude_joints` alongside this argument. `train_metadata.json` records
`relative_actions`.

Try it when a `pi0` or `pi05` fine-tune heads for the right thing but misses it by a few degrees: the range to predict
is much smaller (2.4-4.4x on our demos). We have not measured whether it improves the success rate of either.

Inference needs no setting: the packaged model's processors add the current state back to the offsets. A
`viam-labs:vla:policy` with `rtc` on can't run such a model. A vla-inference-service version with that check refuses
it; on one without, leave `rtc` off.

It can't be combined with `state_noise_std` or `state_dropout`: the offsets are taken from `observation.state`, so
changing the state would change the targets. To fine-tune `pi0` or `pi05` from a model that was trained with relative
actions (`pretrained`), set `relative_actions=true` again: the job stops otherwise.

### Language labels

`labels=viam:<org_id>/<name>@<version>,label_mode=language` trains from timed labels and reworded tasks, for
`policy=pi05`, `pi0` or `smolvla`. The labels are an ML model package in the Viam registry, downloaded
with the job's `API_KEY`/`API_KEY_ID`, holding these files. Each sequence in the dataset needs one tag
`episode:<id>`, unique in the dataset, which is how the labels name it.

`sequence_annotations.parquet`, one row per labelled span:

| column | type | meaning |
|---|---|---|
| `episode` | string | the sequence's `episode:<id>` tag |
| `kind` | string | `subtask` or `motion` |
| `text` | string | e.g. `pick up the red block` |
| `start_time`, `end_time` | timestamp, microseconds, UTC | on the same clock as capture |
| `camera` | string, null | null for both kinds |

`task_paraphrases.parquet`, one row per wording. It needs at least one rewording, since the wordings are all a
full-task frame takes from the labels, unless `label_command_fraction=1`, where no frame reads the full task:

| column | type | meaning |
|---|---|---|
| `task` | string | exactly the sequence's task string |
| `text` | string | another way of saying it |

Every episode needs subtask labels; motion labels are optional. A span applies from its start until the next span of
its kind. The job stops, naming the episode, if an episode has no labels or no unique tag, spans of a kind overlap or
start on the same frame, a frame is more than 0.5 s from every span of a kind the episode has, a span ended more than
0.5 s before the first frame it would label, a kind is unknown, a text is empty, `camera` is set, or the paraphrase
file exists but lacks one of the dataset's tasks. Labels for episodes that aren't in the dataset are ignored. Before
conversion, the job logs a warning naming sequences without exactly one unique `episode:` tag or without labels.

The wordings are swapped in for the task as samples load. Subtask and motion labels are checked, but the policy gets
none of their text unless `label_command_fraction` is above 0, and then only subtasks.
`train_metadata.json` records `labels`: the package and the paraphrases per task.

`labels` can't be combined with `extra`'s `dataset.streaming`, or with several `arms` in `action_space=ee`. Until the
container's converter records each episode's frame times, a job with `labels` installs one that does from GitHub at
start.

#### Training on the current command

`label_command_fraction=0.5` makes half the frames of `pi05`, `pi0` or `smolvla` train on their current command,
the text of the `subtask` span they are in, instead of the full task. The choice is fixed per frame. On such a frame
the steps of the action chunk past the command's end are marked in `action_is_pad`: its span's `end_time`, or the
next span's start if that is sooner. A frame between the two keeps the command, and only its current step counts.
Motion labels aren't used.

The marked steps don't count in the loss, and their target actions, which are also model input, are replaced by
the last counted one. The mean is over counted steps, so a frame with one step left weighs one step. Full-task
frames train as they do without this option. It can't be combined with `extra`'s `policy.compile_model` or
`policy.rtc_training_max_delay`.

Episodes that have commands but no full task carry a placeholder task, listed in the package's
`command_tasks.json`, a JSON list of task strings:

```json
["follow the current command"]
```

Their frames always train on the command, and the placeholder needs no rows in `task_paraphrases.parquet`; every other
task still does. The placeholder must never reach the policy as text, so the job stops if the file is present and
`label_command_fraction` is 0, or if a placeholder is also a subtask or a wording. One package can serve a subset of
its episodes: a listed task that no episode has only logs a warning if every other task has a rewording, and otherwise
stops the job, since it may be misspelt. The job also stops if a command has fewer than 500 frames to train on. Only the
episodes LeRobot trains on count: `dataset.eval_split` (0.1 unless `extra` changes it) holds out the last
`ceil(eval_split × n)` of each task's `n` episodes, so at least one per task, and all command-only episodes with the
same placeholder count as one task. For that count, a point (` at [112, 87]`) is removed and block colours (red, green,
blue) and bin colours (grey, yellow) are counted together. `train_metadata.json` adds `command_fraction`,
`command_frames` (frames per command) and `command_share` (the share of training frames that use a command) to `labels`.

### Choosing a checkpoint: when to trust eval loss

`eval_loss` is the policy's own training loss, computed on the held-out 10% of episodes every `eval_steps`.

- **ACT** trains with an L1 loss on the actions, so eval loss tracks action quality. `checkpoint=best` and early
  stopping are sound there. In our pick-to-bin sim, eval loss flattened by about 10k steps (0.150) and stayed within
  0.147-0.157 through two 60k runs. A 20k run packaged its best checkpoint, step 18k, which succeeded on 24 of 30
  seeds; a 30k run with early stopping stopped at 28k with the same best step.
- **Diffusion and the flow-matching policies** (smolvla, pi0 (not yet tried in sim), pi05 (tried in sim on block tasks
  only), cosmos3 (not yet tried in sim)) train on a denoising or flow-matching loss sampled at random noise levels and
  timesteps. It is a noisy estimate, its minimum can land very early, and it can rise while
  rollouts improve. In the same sim, diffusion's best eval loss was at step 2k and scored 0 of 30 (incoherent chunks);
  smolvla's eval loss rose from 0.258 at 1k to 0.642 at 11k, so best packaged step 1k, which also scored 0 of 30
  (coherent but undertrained chunks). Trained for a fixed length and packaged at the last step instead, the same
  policies succeeded: smolvla at 20k steps on 20 of 30 (its eval loss had risen to 0.88), diffusion at 100k steps on 16
  of 30.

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
| `pi05` | `lerobot/pi05_base` | LoRA (rank 32, alpha 32, lr 2.5e-4 decaying to 2.5e-5) on the [wide targets](#lora-targets-for-pi05), 70.8M params: 2.92 s/step and 17.7 GB per GPU at batch 16 per GPU on A100s. LeRobot's narrower default targets took 1.45 s/step and 12.5 GB; the [`extra` that restores them](#lora-targets-for-pi05) is below. A full fine-tune does not fit one 40 GB GPU; the adapter is merged at packaging and saved in bf16. Chunk 20 / 20 steps (2 s at 10 Hz; LeRobot's LIBERO recipe is 50/10). The recipe sets bf16 and gradient checkpointing (the config defaults to float32 without it, which ran out of memory on a 40 GB A100 at batch 16 and 32 per device). Use `batch_size=16` per device (32 on 2 GPUs) until 32 is confirmed to fit on 40 GB; jobs can land on 40 GB GPUs. Size `steps` by epochs, e.g. about 10 epochs (LeRobot's LIBERO recipe is about 7). Needs the full container: the gated PaliGemma tokenizer is cached there |
| `cosmos3` | `lerobot/Cosmos3-Nano` | policy type `cosmos3_nano`; bf16, gradient checkpointing. 16.5B params: needs 80 GB GPUs (LoRA at batch 4 needs 64 GB); use `cosmos3_edge` on 40 GB. Selecting it logs a warning |
| `cosmos3_edge` | `lerobot/Cosmos3-Edge` | LoRA (rank 16, alpha 32, lr 5e-4), `use_state` on, chunk 16, bf16. Leaving out `steps` now defaults to 16000, and the lr schedule (warmup `min(500, steps/10)`, decay to `steps`) follows it unless `extra` sets them. `view_description`'s default assumes the camera order "third-person then wrist": pass cameras in that order |
| `cosmos3_edge_full` | `lerobot/Cosmos3-Edge` | `cosmos3_edge` without LoRA: every weight trained in bf16 at the recipe's lr 5e-5 (float32 weights, grads and Adam state need ~42 GB per GPU). Add `--ema.type …` in `extra` to train EMA weights; packaging then ships `pretrained_model_ema` |
| `cosmos3_edge_full_fp32` | `lerobot/Cosmos3-Edge` | The same full fine-tune with float32 master weights, FSDP2 sharded over **exactly 2 GPUs** (`--parallelism.dp_shard=2`), bf16 compute and reduction |
| `groot` | `nvidia/GR00T-N1.7-3B` | GR00T N1.7 (Cosmos-Reason2-2B backbone). LeRobot's defaults: LLM and vision tower frozen, projector and action head tuned; GR00T normalizes state and action itself. Chunk 16 (its native horizon is 40), 20000 steps, eval every 5000. GR00T stacks its cameras into one array, so every camera is padded to `image_size` x `image_size` (224 unless set), black on the left and top; deploy it with the controller's `image_fit: "pad"`. Needs the full container: the gated Cosmos-Reason2-2B processor files are cached there. The job downloads GR00T's 6.9 GB of weights at start |
| `xvla` | `lerobot/xvla-base` | X-VLA 0.9B (Florence-2 backbone), LeRobot's fine-tune recipe: everything trained, bf16, 20000 steps, eval every 5000. The base's architecture fields are pinned (its Florence-2 config, `max_state_dim` and `max_action_dim` 20, so at most 20 state and action dims: two arms by joints fit, three don't; three views resized and padded to 224x224 inside the model, so no `image_pad` is needed). `action_mode=auto` (plain MSE over our action channels) rather than `ee6d`, whose fixed layout expects metres and BCE grippers; state and action are MEAN_STD-normalized. Chunk 30 (the base's), language padded to 64 tokens |

`evo1` is not curated: its recipe is two-stage (stage 1 from `--policy.type=evo1`, stage 2 from the stage-1
output) and there is no released LeRobot-format base checkpoint. Use `policy=evo1` with `extra` for the flags you need,
e.g. `policy=evo1,extra="'--policy.pretrained_path <stage1-output> ...'"`. Any other LeRobot policy type works the same way.

#### LoRA targets for pi05

The preset adapts attention and feed-forward in both Gemmas (language model and action expert), the vision tower, its
projector and the action/time projections. LeRobot's default is narrower: the action expert's `q`/`v` attention and the
projections, 2.7M params. We compared the two with `pi05` on 308 simulated demos, same data and steps:

| targets | trainable | held-out loss at 10,000 steps | live success | s/step | GB per GPU |
|---|---|---|---|---|---|
| LeRobot's default | 2.7M | 0.0090 | 1 of 20 | 1.45 | 12.5 |
| wide (the preset) | 70.8M | 0.0053 | 15 of 20 | 2.92 | 17.7 |

That is one simulated block task, 20 scenes; time and memory are at batch 16 per GPU on A100s. The narrow model missed
by as much on its own training frames as on new scenes: it underfit. So a `pi05` job now takes 2.92 s/step and 17.7 GB
per GPU, where the same job with LeRobot's default targets (what this preset used before) took 1.45 s and 12.5 GB. The
wide `pi05` model was trained, merged, packaged and run live with these exact targets, passed through `extra`; only
their place in the preset is new.

To go back to the narrow set and its time and memory:

```sh
extra="'--peft.target_modules (.*[.]gemma_expert[.].*[.]self_attn[.](q|v)_proj|model[.](action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))'"
```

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

Override `--build-arg LEROBOT_REF=<commit>` or `CONVERTER_REF=<tag>` to change the pinned LeRobot commit or
`viam-sequence-to-lerobot` release. The Docker Hub repo must be public. Never re-push a tag that's already registered; bump `<n>` instead.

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
