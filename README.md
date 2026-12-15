# Stochastic JEPA World Model and MPC

Can a robot learn where moving obstacles **might** go when it sees only one future for each training example? This project trains a Joint Embedding Predictive Architecture (JEPA) on five images and one realized trajectory per example. A model predictive controller (MPC) uses the predicted probabilities to decide when to move, wait or detour.

On **4,096 held-out navigation episodes**, ten-step probabilistic MPC reached the goal in **96.58%** of episodes. Applying a 0.5 threshold to the same model's predictions gave **91.02%**. A reference planner with access to the motion rules achieved **96.83%**.

![Replay of case 1377. Both robots first move right. The hard-mask robot moves up into an obstacle. The probabilistic robot waits and reaches the goal on step seven.](figures/case-1377.png)

*Recorded episode 1377.* Both planners see the same obstacle motion. At step two, the thresholded map leaves the cell above the robot open. The obstacle moves into it. The probabilistic planner waits, moves left and reaches the goal in seven steps.

[Run the project](#run-the-project) · [Environment](#environment-and-data) · [Model](#training-the-world-model) · [Forecast results](#forecast-evaluation) · [MPC](#planning-with-probabilities) · [Planning results](#closed-loop-results)

## Run the project

Use Linux, Python 3.12 and a CUDA build of PyTorch compatible with your GPU driver. The optional comparison compiles the physics reference locally with a C++17 compiler (`g++`). The Pygame viewer needs a desktop session.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python generate_data.py
python train.py
python compare.py                    # Optional
python gui.py --device cuda          # Use --device cpu for a CPU viewer
```

The generator creates the model splits and MPC scenarios locally. Both comparison and visualization load `runs/k1/best.pt`. Skip the comparison to go straight to the GUI. Use **Random** to generate a scene, **Build scene** to edit obstacles, or `python gui.py --device cuda --case 1377` to replay the opening scenario with your own checkpoint.

### Automatic hardware selection

Training and comparison select one visible CUDA device when available. Use `CUDA_VISIBLE_DEVICES` to select a specific GPU. Use `--device cuda` to require a GPU or `--device cpu` to run on the CPU. CPU mode uses conservative RAM estimates and can be slow.

- **Training** tries microbatches of 64, 32, 16 and 8 in descending order. At each size it prefers to run without activation checkpointing, then searches for the largest exponential moving average (EMA) encoder chunk that fits, up to ten windows per example. Each CUDA probe uses a disposable model, two full AdamW updates and a validation batch. Probing leaves the training weights, random state and update counter untouched.
- **Comparison** probes the occupancy evaluator and closed-loop JEPA inference separately in FP32. The search grows the batch exponentially and refines the memory boundary to one example. Both training and comparison assume memory demand grows with batch size. The physics reference uses up to 16 CPU threads by default.
- Both automatic routines aim to leave **10% of currently available memory** free. Set `--reserve 0.15` for more headroom. The selection prioritizes capacity. A smaller batch can be faster when it avoids recomputation.
- During automatic CUDA training, an out-of-memory error triggers a smaller plan and a restart from the last saved update, or the initial seed before the first save. Automatic comparison halves the affected batch and retries that stage, reusing completed MPC chunks.

```bash
python train.py --resume                               # Restore runs/k1/last.pt and tune again
python train.py --reference                            # Original settings for a fresh run
python compare.py --reference                          # Test batch 32, MPC batch 64
python train.py --micro 8 --chunk 32 --recompute        # Fixed memory-saving plan
python compare.py --batch 8 --threads 4                 # Fixed inference and CPU settings
```

Choose one training command per run. To start over, move the existing `runs/k1/` directory aside. Microbatch changes preserve 64 examples per optimizer update and regularization groups of eight. Keep the original precision when resuming. Use `--fp32` to disable automatic BF16 on supported GPUs.

Training records the execution plan in `runs/k1/config.json`. Each comparison creates a directory under `runs/comparison/` containing `summary.json`, per-horizon scores, calibration bins, grouped outcomes, paired comparisons and replayable action traces. The summary records the final batch sizes.

## Environment and data

The robot has a global view of an **8 × 8 grid**. It can move one cell up, down, left or right, or wait. The simulator samples two to four connected groups of wall cells, each with one to four cells, and keeps the free space connected.

| Random variable | Distribution |
|---|---|
| Number of moving bodies | One or two, equally likely |
| Shape of each body | Single cell 50%, horizontal pair 25%, vertical pair 25% |
| Initial heading | Uniform over four cardinal directions |
| Intent per body per step | Forward 70%, turn left 10%, turn right 10%, pause 10% |

A turn changes the direction of translation. A two-cell body keeps its horizontal or vertical shape. A blocked move reflects once and stays in place if the reverse direction is blocked. If two bodies overlap or swap cells, moving bodies that have yet to reflect try reversing. If the conflict persists, both stay in place. A paused body retains its heading. **Heading and actual displacement can differ.**

The robot and obstacles move simultaneously. An episode ends on a collision, arrival at the goal, or after 32 actions. A collision takes priority over arrival. Obstacles move independently of the robot, so different policies can face exactly the same sequence of obstacle positions.

| Split | Unique maps | Starts per map | Examples |
|---|---:|---:|---:|
| Training | 16,384 | 8 | 131,072 |
| Validation | 256 | 8 | 2,048 |
| Forecast test | 512 | 8 | 4,096 |
| Navigation holdout | 512 | 8 | 4,096 |

Map splits exclude rotations and reflections of previously sampled wall layouts. Seeds are 42 for the model splits and 20261215 for navigation. Each example stores eight past frames and one 32-step future. The learner uses the last five frames and the next ten steps. The generator continues the physics after a navigation terminal so that every forecast horizon has a target.

**K1** means one sampled future for each particular history and action sequence. The eight starts on a map have different histories. Across many examples the per-cell binary cross-entropy rewards assigning probabilities that match how often a cell is occupied.

## Training the world model

![JEPA training architecture. An encoder produces 320 tokens, a shared action-conditioned predictor rolls them forward ten steps and a decoder reads six heads. An EMA teacher supplies training targets.](figures/jepa.png)

1. **Encoder.** Five 32 × 32 grayscale images become 320 tokens, one 4 × 4 patch per cell per frame. Eight Transformer blocks with six attention heads produce a latent state of shape `[5, 64, 384]`. Body IDs and heading labels are absent from the images.
2. **Predictor.** A shared eight-block Transformer receives the current action in every block and predicts a residual update to the latent state. The predicted state feeds the next transition for ten steps. Future images enter only the training targets.
3. **Probabilistic physical decoder.** The decoder fuses the five temporal features at each cell, mixes 64 spatial tokens through six Transformer blocks of width 512 with eight heads, and reads out six quantities. The same decoder handles the initial and predicted states.

| Output at one horizon | Shape | Supervision |
|---|---|---|
| Dynamic occupancy | 8 × 8 | Per-cell sigmoid and binary cross-entropy |
| Incoming motion | 8 × 8 × 5 | Four translations or stay, on occupied cells |
| Heading | 8 × 8 × 4 | Direction after the transition, on occupied cells |
| Robot | 64 | Categorical position |
| Static map | 8 × 8 | Class-balanced binary cross-entropy |
| Body count | 2 | One or two bodies, from pooled features |

The sum of the 64 dynamic probabilities estimates the **expected number of occupied cells**. For example, a single-cell obstacle and a two-cell obstacle occupy three cells. The model can distribute that mass across many possible locations. Its outputs are marginal probabilities with no constraint forcing an exact sum.

### Objective and training schedule

The decoder, encoder, predictor and projection head train jointly. An exponential moving average (EMA) copy of the encoder supplies targets for each five-frame window ending at a future step. Its momentum is 0.99. The training loss is

$$
\mathcal L = \frac{1}{10}\sum_{h=1}^{10} L_{\mathrm{phys},h} + 0.25 L_{\mathrm{phys},0} + L_{\mathrm{align}} + L_{\mathrm{var}} + 0.04 L_{\mathrm{cov}} + L_{\mathrm{sep}} .
$$

The physical loss weights are 1 for occupancy and walls, 0.5 for robot position, heading and motion, and 0.25 for body count. The occupancy, heading and motion sums are divided by the design mean of 2.25 occupied cells. Alignment uses mean squared error between projected predictions and detached EMA targets. The remaining terms encourage variance, reduce feature covariance and separate visually different patches. See [the loss implementation](jepa/losses.py).

The model has **53,464,590 trainable parameters** and **14,228,736 frozen EMA parameters**. AdamW uses weight decay 0.01, gradient clipping at 5 and 500 warm-up updates to a peak learning rate of 0.0002. Training stops at epoch six, after 12,288 updates on the original 49,152-update schedule with cosine decay after warm-up. Checkpoint selection minimizes mean validation occupancy BCE over H1–H10. The reference run selected update **12,288**. From epoch one to six, mean validation Brier fell from 1.9031 to 1.8430 and occupancy BCE fell from 7.3611 to 6.9918.

## Forecast evaluation

For each test history the model receives the recorded robot actions and predicts ten steps without intermediate observations. Let $p_{ihc}$ be the probability that cell $c$ is occupied at step $h$ in example $i$, and $y_{ihc}$ its observed binary outcome. The Brier score at one horizon is

$$
B_h=\frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{64}(p_{ihc}-y_{ihc})^2 .
$$

Lower is better. A cell forecast of 0.8 costs 0.04 if occupied and 0.64 if empty. Summing across the grid gives a score that can exceed one. The headline score averages H1 through H10 and excludes the current frame.

- **Uniform** spreads the visible occupied area equally over all non-wall cells. **Persistence** repeats the current binary mask.
- **Occupancy BCE** sums the binary log loss over cells. It penalizes confident mistakes heavily. **Area MAE** measures the absolute error between total predicted occupancy mass and the true number of occupied cells.
- **Calibration** compares predicted probabilities with empirical frequencies in bins of width 0.05. **Heading and motion accuracy** use only occupied cells and are averaged per example.

![Brier score rises from 1.00 at the first step to 2.06 at the tenth. The calibration plot compares pooled predictions with the observed occupancy rate.](figures/forecast.png)

| Horizon | JEPA Brier | Uniform | Persistence | BCE | Area MAE | Heading | Motion |
|---|---:|---:|---:|---:|---:|---:|---:|
| H1 | 1.0009 | 2.1343 | 3.2603 | 3.1833 | 0.0719 | 94.90% | 95.53% |
| H3 | 1.7334 | 2.1343 | 3.8394 | 6.0292 | 0.1161 | 83.14% | 77.01% |
| H5 | 1.9553 | 2.1343 | 3.9526 | 7.4189 | 0.1383 | 68.00% | 62.54% |
| H10 | 2.0574 | 2.1343 | 4.0024 | 8.3866 | 0.1218 | 44.21% | 40.46% |
| **Mean H1–H10** | **1.8193** | **2.1343** | **3.7934** | **6.9003** | **0.1181** | **67.11%** | **62.63%** |

JEPA reduced mean Brier by **14.76%** relative to uniform and **52.04%** relative to persistence. The paired difference from uniform was −0.3150 with a 95% interval of [−0.3251, −0.3052]. By H10 the relative improvement over uniform had narrowed to **3.60%**. Robot position and the complete static map were correct on 100% of evaluated future frames. Body count accuracy was 99.66%.

The calibration plot pools 2,621,440 cell predictions and weights each bin by its sample counts across horizons. In the 0.70–0.75 bin the average forecast was 73.04% and the empirical frequency was 69.90% across 6,013 predictions. A single realized future supports evaluation across many examples. It cannot reveal the exact conditional distribution of any one scene.

## Planning with probabilities

![At every step a static reference supplies actions to the JEPA rollout. Dynamic programming scores moves using vertex and edge-swap risk. The robot executes the first action, observes again and replans.](figures/mpc.png)

The planner extracts the current robot position and walls from the image and uses the supplied goal to compute a shortest static path. This path supplies ten reference actions to JEPA, padded with waits after arrival. One forecast serves all candidate robot paths at the current decision. The simulator's obstacles do not react to the robot, which motivates this approximation. The learned predictor can still be sensitive to its input actions.

For an obstacle arriving at cell $c$ with actual motion $m$, the decoder gives a joint probability

$$
F_h(c,m)=p_h(c)\,P_h(m\mid c\ \mathrm{occupied}) .
$$

For a robot move from $u$ to $v$, the **vertex** term is $p_h(v)$. The **edge-swap** term is the probability of an obstacle moving from $v$ to $u$ in the same step. Let $\bar a$ denote the reverse of the robot action.

$$
r_h(u,v)=\min\left(1,\ p_h(v)+\mathbf{1}_{u\ne v} F_h(u,\bar a)\right).
$$

Backward dynamic programming over the time-expanded grid minimizes a unit step cost plus $20\,r_h$ per move, with the static shortest distance to the goal as terminal cost. Walls and out-of-bounds moves are excluded. Reaching the goal ends the cost. The capped sum is a risk surrogate. Events may overlap and risks at different times are correlated, so the accumulated cost cannot be interpreted as a trajectory collision probability.

The robot executes only the first action and replans with the next observation. The planning horizon is capped by the remaining episode length. Even H1 planning includes the static distance to the goal.

## Closed-loop results

Every planner starts from the same 4,096 histories on 512 new maps and faces the same sampled obstacle motions. Each policy then observes its own robot trajectory. Success means arrival within 32 actions without a collision. The **Steps** column averages actions among successful episodes for that planner.

### Does retaining probabilities help?

| ID | Forecast used by the planner | Success | Collision | Timeout | Steps |
|---|---|---:|---:|---:|---:|
| A | Static shortest path | 3,273 (79.91%) | 823 (20.09%) | 0 (0.00%) | 5.35 |
| B | Current occupancy held fixed | 3,541 (86.45%) | 551 (13.45%) | 4 (0.10%) | 6.07 |
| C | JEPA, threshold 0.5 | 3,728 (91.02%) | 368 (8.98%) | 0 (0.00%) | 5.85 |
| C_area | JEPA, top cells by occupied area | 3,765 (91.92%) | 325 (7.93%) | 6 (0.15%) | 6.00 |
| **D** | **JEPA, full probabilities** | **3,956 (96.58%)** | **88 (2.15%)** | **52 (1.27%)** | **6.65** |
| E | Known physics, filtered state | 3,966 (96.83%) | 84 (2.05%) | 46 (1.12%) | 6.58 |

C and C_area convert probabilities into binary predictions and use the most likely incoming motion at each selected cell. C_area keeps the highest-ranked free cells up to the currently occupied area. The controller still prices their risk as a soft cost. E uses the known transition law, the spawn prior, elapsed time and five observed occupancy masks to infer hidden configurations. It has no access to future outcomes or true headings.

**D versus C.** Keeping probabilities increased success by **5.57 percentage points** [4.59, 6.54]. D recorded 280 fewer collisions and 52 more timeouts. In the 3,662 episodes both solved, D took 0.52 extra steps on average. D also outperformed C_area by 4.66 points [3.76, 5.52].

**D versus E.** The success difference was **−0.24 points** [−0.71, 0.20]. D alone solved 39 episodes and E alone solved 49. The interval includes zero and leaves room for a small difference in either direction. The two planners chose different first actions in 27.0% of episodes.

![Paired differences in H10 success versus alternatives and the relationship between success rate and mean steps for four planning horizons.](figures/planning.png)

### How much lookahead helps?

The H1, H3, H5 and H10 variants use the same forecasts and vary how many future steps the planner scores. All JEPA variants use the same H10-trained checkpoint.

| Planner | Lookahead | Success | Collision | Timeout | Steps |
|---|---:|---:|---:|---:|---:|
| D | H1 | **97.66%** | 1.34% | 1.00% | 7.04 |
| D | H3 | 97.39% | **1.27%** | 1.34% | 7.14 |
| D | H5 | 96.48% | 1.86% | 1.66% | 7.02 |
| D | H10 | 96.58% | 2.15% | 1.27% | **6.65** |
| E | H1 | 97.51% | 1.56% | 0.93% | 7.04 |
| E | H3 | **97.58%** | **1.27%** | 1.15% | 7.06 |
| E | H5 | 97.24% | 1.44% | 1.32% | 7.02 |
| E | H10 | 96.83% | 2.05% | 1.12% | **6.58** |

For D, H1 reached the goal 44 more times than H10, a gain of **1.07 points** [0.49, 1.71]. Across the 3,893 episodes both solved, H10 saved **0.27 steps** on average [0.19, 0.35]. H3 had the fewest collisions. The physics reference also performed well with short lookahead. The experiment leaves open how the result would change with larger maps, a different risk weight or more consequential early route choices.

### Do edge swaps matter?

Removing the reverse-edge term changes only the planner's cost. The simulator continues to count swaps as collisions.

| H10 planner | Success with swaps priced | Vertex-only success | Swap-only collisions with / without swap cost |
|---|---:|---:|---:|
| C | 91.02% | 87.01% | 54 / 210 |
| D | 96.58% | 93.95% | 9 / 118 |
| E | 96.83% | 94.63% | 13 / 107 |

For D, removing the swap term increased total collisions from 88 to 208. The incoming-motion head provides a way to price a collision that a destination-only occupancy map can miss.

### Scope and reproducibility

The reported numbers come from one training run on an RTX 3090 Ti with PyTorch `2.15.0+cu132`, BF16 training and FP32 evaluation. The original run used microbatch 16 and EMA chunk 64 in epoch one, then microbatch 32 and EMA chunk 320 in epochs two through six. Activation checkpointing was off. Use `--reference` to select these settings. Hardware, precision and reduction order can change the numerical results.

Intervals are paired 95% percentile bootstrap intervals. Each resample draws whole maps with their eight starts, using 2,000 resamples for Brier comparisons and 4,000 for navigation. They capture variation across maps for this checkpoint. They exclude variation across training seeds and are unadjusted for multiple comparisons.

On the 264 starts whose static shortest route exceeded ten steps, D at H10 achieved 89.02% success with 8.33% timeouts. On the other 3,832 starts, success was 97.10% with 0.78% timeouts. These results apply to globally visible grids, the specified motion distribution and a fixed risk weight. They leave partial observation, reactive obstacles and changes in the motion law for separate evaluation.
