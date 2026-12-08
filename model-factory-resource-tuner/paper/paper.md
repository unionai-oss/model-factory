<!--
paper.md: the editing copy of the RightSize Bench paper. Edit here, then from paper/:

  make sync    this file -> sections/*.tex
  make         sync, then build main.pdf
  make report  sync, build, and write the HTML report and PDF in ../benchmarks/
  make md      sections/*.tex -> this file (after editing the LaTeX, or to refresh the numbers shown)

Each "file:" comment starts the text of one LaTeX file; keep them. The dialect:

  # Title {#sec:label}         \section (## \subsection, ### \subsubsection); #### Title is \paragraph{Title}
  *word*  **word**  `code`     \emph, \textbf, \code
  [@key; @key2]                \citep (keys in refs.bib)
  @sec:label  @Sec:label       \cref and \Cref; several: @tab:a,fig:b
  {{rTestPoolDec|11.7}}        a number from generated/num_*.tex; the text after | is a preview and is ignored
  "quoted"  %  &               ``quoted'', \%, \&
  1. item / - item             enumerate / itemize; indent continuation lines
  ::: figure [tbp] {#fig:x}    a float; the plain lines inside are its caption, the ```latex blocks its body
  ```latex ... ```             LaTeX passed through unchanged
  $x$, ~, --, \, and any other LaTeX command pass through unchanged.

Line breaks are kept as they are, so a reflowed paragraph shows up as a diff in the LaTeX too.
-->

<!-- file: sections/abstract.tex -->
::: abstract
Before a batch pod runs on Kubernetes, someone has to choose its memory, CPU and GPU. Too little makes it fail
or run slowly, and too much wastes the cluster. We present RightSize Bench, which prices this choice: each request
is replayed against a measured run, failed attempts and throttling included, and its simulated cost is compared
with that of the cheapest request that would have run it. The benchmark has 32,082 measured runs of 33 families
of generated Python tasks, from dataframes to sharded language models, each presented both as a raw Kubernetes Job
and as a Flyte task. Checks in about 1,800 real pods found two label errors in our first release, and showed that
the simulator fails memory too strictly and under-prices throttling. We compare static requests and rules with
gradient-boosted quantile trees and a 1.7B decision model trained with cross-entropy and then with reinforcement
learning (RL) against the cost. On familiar programs at new sizes, the trained models cut mean
per-pod regret from 44.6% for a rule that scales earlier runs by input size to 6.7--12.8% when their distributions
are decoded by expected cost. Decoded this way, the supervised model beats RL: cost-awareness belongs in the
read-out, not in the training. On the reused held-out families no trained approach reliably beats the rule:
holding out each family in turn, the rule beats the trees on 20 of 33, and the decision model's 9.5-point lead over
it is not significant. On seven new families, scored once under a pre-registered protocol, trees that predict a
correction to the rule and are read out by expected cost beat it on every family (12.6% against 24.6%,
$p = 0.016$); about half of the gain survives a simulator recalibrated in real pods. Adding 33 new families (agentic, RL, data and
systems code; 9,795 runs) to training at the same language-model row budget lowers regret on held-out new families by
28 points for the trees and 11 for the decision model, both read out by expected cost, in a pre-registered three-fold
test; the residual trees do not improve, and the trees lose accuracy on k8s-2's own held-out families.
:::

<!-- file: sections/intro.tex -->
# Introduction {#sec:intro}

Every container that runs on Kubernetes asks for resources before it starts~[@k8sresources], and each
number fails differently. Memory is a hard limit: a container that uses more than it asked for is killed
and has to run again. CPU is a soft limit: a container that wants more cores than it was given is
throttled and finishes late. A GPU is a choice of machine. If the GPU is too small the task runs out of
device memory, if a GPU task gets none it fails at start, and if a CPU task gets one it pays for hardware
it never uses. Engineers usually pick these numbers by hand, once and generously, and large clusters run
well below what their jobs reserve~[@verma2015borg; @tirmazi2020borg].

Autoscalers that learn from usage history~[@rzadca2020autopilot; @k8svpa] work well for long-running
services. Batch work is harder, because the first run of a batch task has no history and later runs often
see inputs of a different size. Much of what decides the right request is still known before the pod
starts. A scheduler can read the code the pod will run, the size and format of its inputs, the way the
pod spec stages those inputs, and what earlier runs of the same task used. This paper asks how well
different approaches turn that information into a request, and measures the answer as simulated cost against
the cheapest request.

::: figure [t] {#fig:overview}
```latex
\centering
\includegraphics[width=\linewidth]{figures/diagrams/overview.pdf}
```
What RightSize Bench measures. An approach reads what a scheduler can see before a pod starts and
chooses a request on each axis. The benchmark replays the measured run under that request and prices the
result, failed attempts and throttling included, against the cheapest request that would have run it.
:::

We treat the Kubernetes pod as the unit of work. Teams submit pods in different ways. The most direct is a
`batch/v1` Job, a container image paired with a manifest. Another is to write a typed Python function
and let an orchestrator build the pod. We use Flyte~[@flyte] as the example of the second route: it
turns a function into a pod and adds typed inputs and outputs, caching, retries and durable execution. In
both cases the same user code runs in the same kind of pod. What differs is how inputs arrive, what else
shares the container, and what the monitoring history reports.

::: figure [t] {#fig:regret}
```latex
\centering
\includegraphics[width=\linewidth]{figures/fig_regret.pdf}
```
Mean per-pod regret against the cheapest request for every approach, on familiar families at new sizes (left), on
the seven reused held-out families (middle), and on seven new families kept private and scored once
(right; @sec:res-private, seed 1). Job pods, six-attempt scorer; points are means over three trainings and shaded
bars the range across them. "Stored read-out" is the read-out each model was released with,
"expected cost" decodes the same stored distributions by expected cost (@sec:res-decode), and "residual on the
rule" predicts a correction to the rules-sized request (@sec:res-decode; $^*$one training). The dashed line is
rules-sized. Bold: the lowest in each panel. Zero-shot is left out (scored on a sample; @sec:res-zs). Trained
approaches cut regret on familiar code by a factor of three to seven. On the reused held-out families the best of
them are about 13 points below the rule, a lead that does not hold up when each family is held out in turn
(@sec:res-lofo); on the private families the residual on the rule is 12 points below it, on every family.
:::

The contributions are a benchmark and a first set of models trained on it (@fig:overview).
1. **RightSize Bench.** 32,082 measured runs of 33 families of generated Python tasks covering
   dataframes, SQL, linear algebra, classical ML, PyTorch training and inference, and sharded language models,
   with measured peak memory, CPU use (the busiest 15 seconds, the resolution of cluster monitoring, for
   RightSizeCPU; mean cores for RightSizeMem), and peak GPU memory
   across seven machine shapes (@sec:dataset). Every run is presented as a raw Kubernetes Job, with one
   of four ways of staging its inputs, and as a Flyte task: 64,164 pods in all (@sec:twins).
2. **Labels checked in real pods.** We checked the derived labels in about 480 pods, reading
   each container's own cgroup counters (@sec:validation). The check found two errors in our first
   release: the Flyte runtime constant was 2.6 times too large, and some init containers were too small to
   hold the inputs they staged. A second probe replayed the approaches' own requests for 300 runs in about
   1,300 plain pods (@sec:sim2real). It shows that labels and the simulator's failure line should follow the
   container's cgroup peak rather than `ru_maxrss`, and that the simulator under-prices throttling.
3. **A cost-based evaluation.** One cost model covers memory, CPU and GPU together, and regret is
   measured against the cheapest request under that model (@sec:cost). Results carry intervals
   clustered by task and, for held-out families, by family; each approach's read-out is chosen on
   validation, except the gate's outer member; and every trained approach is trained three times, with
   headline numbers averaged over the three. We test the generalization claim by holding out each of the 33
   families in turn (@sec:res-lofo), and every ranking against 256 settings of the cost model's constants
   (@sec:res-robust).
4. **Baseline models.** Gradient-boosted quantile trees over 209 scheduler-visible features, and a
   decision model that puts three pointer heads on Qwen3-1.7B so that one forward pass scores every option
   written in the prompt, trained with cross-entropy and then with reinforcement learning against the cost
   (@sec:methods). We compare them with static requests, two rules, a zero-shot 27B model, opinion
   pools and a novelty gate (@sec:results). Read out by expected cost, the supervised model does better than
   the RL model, and so does every cost-targeted fine-tuning we tried, so RL is a baseline here, not an
   improvement (@sec:res-decode).
5. **An open release.** The dataset, with prompts, features and every approach's requests, and the
   trained models, with standalone inference code, will be released on the Hugging Face Hub, and the benchmark
   itself is a Flyte factory that rebuilds only what changed (@sec:release).

The models trained on Jobs read the pod spec: on first runs where only the volume medium changes, they move
their memory request by exactly the label's change on about half of the runs whose label moves, and their regret
on a memory-backed volume is within about four points of their regret on disk. On familiar programs at new sizes
the best of them have a mean per-pod regret of 12--15% against the cheapest request over three trainings, and
spend 18--41% more than the cheapest requests in total dollars. On held-out families the comparison with a
hand-written rule that scales earlier runs by input size and reads the manifest is not settled by the benchmark
alone: it depends on the read-out, on the cost model's constants, and on whether cost is simulated or measured in
real pods (@sec:res-lofo,sec:res-robust,sec:sim2real). On seven new families kept private and scored once under a
pre-registered protocol, trees that predict a correction to that rule beat it on every family (@sec:res-private).
@Fig:regret summarizes the comparison.

<!-- file: sections/background.tex -->
# Background: one pod, two ways to submit it {#sec:background}

#### Requests, limits and cgroups.
Each Kubernetes container declares a memory and CPU *request*, which the scheduler reserves on a node,
and a *limit*, which the kubelet enforces through the container's cgroup~[@k8sresources; @cgroupv2].
Under cgroup~v2, a container whose charged memory reaches its limit is OOM-killed. Anonymous memory and
shared memory (`shmem`) both count toward the limit. Clean page cache does not, because the kernel can
reclaim it first. A CPU limit is enforced as a CFS quota, so a container that exceeds it is slowed down
instead of killed. Accelerators are requested as whole devices on node pools that carry them. In this paper a
request also sets the limit, the usual choice for batch pods because it makes scheduling and failures
predictable.

#### How the pod spec changes a task's memory.
Three details of a pod spec change how much memory a batch task needs without any change to its code. The
first is the medium of the volume that holds its inputs. An `emptyDir` on node disk keeps files as page
cache, which the kernel reclaims under pressure. An `emptyDir` with `medium: Memory` is a tmpfs, and
every byte written to it is charged as `shmem`~[@k8svolumes], so staging a 2\,GiB input on tmpfs adds
2\,GiB to the pod's need. The second is who fetches the inputs. An init container runs to completion before the
main container starts and has its own limit, while a download inside the job runs in the job's container, so
the client library's memory counts against the job. The third is anything else that shares the container,
such as an orchestration runtime.

A tmpfs page is charged to the cgroup of the container that writes it, so pages an init container writes are
not charged to the main container. When the init container exits, its pages move to the pod's cgroup and still
count against the pod's limit. We confirm this in real pods in @sec:validation.

#### Raw Jobs.
A `batch/v1` Job runs a pod template until it succeeds. Its `backoffLimit` says how many failed pods
it replaces before giving up; batch teams often set it to zero and resubmit failures by hand or from an outer
scheduler. A Job stages its own inputs, with an init container or in the job's code.

#### Flyte.
Flyte~[@flyte] turns a typed Python function into a Kubernetes pod. A user writes
`@env.task async def f(x: File) -> dict`, and Flyte builds the image, renders the pod spec, moves typed
inputs and outputs through object storage, caches results by their inputs, retries failed attempts, and records
each execution so that a long pipeline can resume after a node is lost. None of this changes what the function
does inside the container. It changes the pod's edges: inputs arrive through Flyte's download, the container
also runs Flyte's runtime, and the execution history reports the container's peak with that runtime included.
We measure the runtime at 55\,MiB at rest and a median 70\,MiB above the same workload run as a plain Job
(@sec:validation). An approach that can size a Kubernetes pod should therefore be able to size a Flyte
task with the same knowledge plus the runtime.

<!-- file: sections/related.tex -->
# Related work {#sec:related}

#### Sizing from history.
Autopilot~[@rzadca2020autopilot] sets Google's container limits from the usage
history of a job's tasks, using moving-window and ML recommenders. Kubernetes' Vertical
Pod Autoscaler~[@k8svpa] recommends requests from a decaying histogram of observed
usage. Borg traces show that most jobs over-request~[@verma2015borg; @tirmazi2020borg].
Resource Central~[@cortez2017resourcecentral] predicts VM utilization from a
subscription's history. All of these size workloads that have run before, and run long
enough to observe. RightSize Bench reports first runs (no history) and runs with history
separately. Quasar~[@delimitrou2014quasar] classifies new workloads from short
profiling runs; RightSize Bench allows no profiling, only what a scheduler can read
before the pod starts.

#### Learned predictors.
Quantile regression~[@koenker1978quantile] with gradient-boosted
trees~[@friedman2001gbm; @ke2017lightgbm] is a standard way to predict a distribution
of resource need; it is the strongest classical approach here. Our decision model
replaces a language model's output layer with a pointer head~[@vinyals2015pointer]
that scores option tokens written in the prompt. It is adapted with LoRA~[@hu2022lora]
on Qwen3~[@qwen3].

#### Training on the objective.
Group-relative policy optimization (GRPO)~[@shao2024deepseekmath] drops PPO's value
network by normalizing rewards within a group of samples for the same prompt. We use that
group-normalized advantage with a single on-policy step per batch. Our policy is three
categorical distributions, so a group is sampled from one forward pass, and the reward is the
benchmark's own cost simulator.

#### Combining and routing models.
Logarithmic opinion pools~[@genest1986pools] combine calibrated distributions by a
weighted geometric mean. Temperature scaling~[@guo2017calibration] calibrates each
model before pooling. Distance to the $k$ nearest training points is a common
out-of-distribution signal~[@sun2022knnood]; our gate uses it to choose between two
models.

<!-- file: sections/problem.tex -->
# Problem {#sec:problem}

A *run* is one execution of a task on one set of inputs, in one pod. Before the pod starts, an approach
may look at three things. The first is the task's code as it was submitted: `job.py` and the Job manifest
for a raw Job, and the task module for a Flyte task (@sec:twins). The second is the metadata a scheduler
can read about this run's inputs: their sizes and formats and whatever the format's header exposes, such as
the row count and schema of a Parquet file or the shape and dtype of a `.npy` array. The third is what
earlier runs of the same task used: their peak memory, peak and mean cores, peak GPU memory and utilization,
wall time and input sizes. These are reported in each pod type's own units, the container's own peak for a Job
and the peak including the runtime for a Flyte task, but they are not what a monitoring stack would record. A
Job's history is derived from the earlier run's measurement with the same accounting as its label
(@sec:accounting), so it carries none of cAdvisor's noise or page cache, and a Flyte task's history is the
workload's `ru_maxrss` plus the constant 70\,MiB runtime. The trees read Flyte history without the runtime and
the language models read it with the runtime. GPU history is NVML sampled every half second, where a DCGM
exporter would sample every 30 seconds, and RightSizeMem's history has mean cores but no busiest window. The
history is also uncensored: every earlier run was measured under a generous limit, so its full peak is known,
whereas a deployed policy would see the history its own requests left behind, an OOM kill with no peak or a CPU
use capped at its limit. Earlier runs that failed are left out of the history.

An approach is never given the task's family, the hidden settings it was generated with, the corpus it came
from, or anything measured on the run itself. A unit test checks that changing those fields leaves the
features and the prompt unchanged. The code does identify the family in practice: each task is named after its
family, and each family's generator has a fixed function name and input schema. @Sec:res-manifest
re-scores with neutral names.

From what it can see, the approach chooses a request on three axes (@tab:grid). A GPU request lands on
the cheapest machine that can hold it (@tab:ladder). For a GPU task the host memory and cores come with
the instance, so they are not scored. A CPU task given a GPU is still scored on its memory and CPU request
(@sec:cost).

Three simplifications define the decision. The request is also the limit, so memory has one number rather than
a burstable request and limit, and a CPU limit always applies; without a CPU limit, the cheapest request's
deliberate throttling (@sec:cost) would not exist. A request is chosen for every run, which assumes a service
that sizes each submission, where teams often size a task once for all its runs. And regret is measured against
the cheapest *grid cell*, not the true need: adjacent cells are 1.33--1.5 times apart, so the floor itself sits
up to a cell above the need. The first simplification matters most for CPU, where the cheapest request throttles
on purpose; the second favours approaches that rescale every run by its input size, such as rules-sized with
history (@sec:res-cold).

We re-scored the stored requests under each alternative (six-attempt scorer of @sec:cost, three-training means).
Against the need priced exactly, the cheapest grid request is itself 3.2--3.5% above it on Job pods, every
approach's regret rises by 4--10 points, and no ranking changes. If a task is sized once, from its first evaluated
run, the rule's advantage with history disappears: on held-out families rules-sized rises from 43.5% to 77.7% and
the RL model read by decoding from 41.7% to 63.4%. With no CPU limit and pods priced by request, the cheapest
request always asks for the smallest CPU cell and the ranking becomes a ranking of who asks for the fewest cores,
so the CPU-axis conclusions do not carry over to clusters without CPU limits; scoring that case properly needs a
model of contention, not a change of price.

::: table [tbp] {#tab:grid}
```latex
\centering\small
```
The request grid.
```latex
\begin{tabular}{@{}lrl@{}}
\toprule
axis & cells & values \\
\midrule
memory & 17 & 256, 384, 512, 768\,Mi; 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64\,Gi (half powers of two) \\
CPU    & 16 & 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8 cores \\
GPU    & 18 & none, or peak GPU memory 1, 1.5, 2, 3, 4, 6, 8, 10, 12, 15, 22, 32, 44, 64, 88, 120, 176\,GiB \\
\bottomrule
\end{tabular}
```
:::

::: table [tbp] {#tab:ladder}
```latex
\centering\small
```
The GPU machine ladder: the cluster's GPU node pools, with on-demand `us-east-1` prices for the
whole node. Usable GiB is NVML's total, rounded down. The A10G is never the cheapest shape for any cell.
```latex
\begin{tabular}{@{}llrrr@{}}
\toprule
shape & instance & GPUs & usable GiB & \$/h \\
\midrule
T4      & g4dn.xlarge  & 1 & 15         & 0.526 \\
L4      & g6.2xlarge   & 1 & 22         & 0.978 \\
A10G    & g5.2xlarge   & 1 & 22         & 1.212 \\
L40S    & g6e.2xlarge  & 1 & 44         & 2.242 \\
4$\times$L4   & g6.12xlarge  & 4 & 4$\times$22 & 4.602 \\
8$\times$T4   & g4dn.metal   & 8 & 8$\times$15 & 7.824 \\
4$\times$L40S & g6e.12xlarge & 4 & 4$\times$44 & 10.493 \\
\bottomrule
\end{tabular}
```
:::

<!-- file: sections/dataset.tex -->
# Dataset {#sec:dataset}

The benchmark combines three corpora, each built by its own single-axis benchmark with the same recipe. We
wrote families of code generators, sampled tasks from each family, and measured several runs of each task at
different input sizes in Kubernetes pods. @Tab:corpora summarizes them, @fig:coverage shows the
range of labels they cover, and @app:families lists every family. These measurements describe the
workload itself. @Sec:twins works out what a Job pod and a Flyte pod each need from the same measurement.

::: table [tbp] {#tab:corpora}
```latex
\centering\small
```
The three corpora. RightSizeGPU's 2,052 unusable runs are 1,569 censored runs (out of memory on the
largest machine they reached), 51 failures, and 432 runs whose peak filled the device, which makes the measured
peak only a lower bound. Most censoring came from cluster capacity: every 4$\times$L4 shard and half of the
8$\times$T4 shards timed out in the queue, so runs that needed those machines never reached them.
RightSizeMem's 166 unusable runs exceeded its 20\,GiB guard or its 900\,s timeout.
```latex
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llrrrrrrl@{}}
\toprule
corpus & release & families & held out & tasks/fam. & runs/task & measured & usable & labels \\
\midrule
RightSizeMem & v2    & 12 & 2 & 400 & 3 & 14,400 & 14,234 & peak memory; mean cores \\
RightSizeCPU & big-1 & 11 & 2 & 450 & 2 &  9,900 &  9,900 & peak memory; busiest 15\,s \\
RightSizeGPU & big-2 & 10 & 3 & 500 & 2 & 10,000 &  7,948 & peak GPU memory, sharding \\
\midrule
combined     & k8s-2 & 33 & 7 &     &   & 34,300 & 32,082 & \\
\bottomrule
\end{tabular}}
```
:::

::: figure [tbp] {#fig:coverage}
```latex
\centering
\includegraphics[width=\linewidth]{figures/fig_coverage.pdf}
```
The labels of the 28,058 evaluation pods (validation, test and unseen), Job pods shown. Memory spans
256\,Mi to 24\,Gi, with RightSizeMem reaching the larger cells. CPU spans 0.25 to 8 cores; RightSizeMem's CPU
label is mean cores and RightSizeCPU's is the busiest 15 seconds. A GPU label is the cheapest machine the
run's peak fits; 4$\times$L4 labels come from the fit model, because no 4$\times$L4 shard ran.
:::

## Families, tasks and runs
A *family* is a Python generator. Given a seed, it writes a task function and the specification of its
inputs, and it draws a few hidden settings, which we call knobs, that decide how input bytes turn into resource
use. A pandas family decides whether to project columns, which dtype backend to use and whether to downcast
floats. A training family picks width, depth, batch size, mixed precision and checkpointing, and a CPU family
picks a thread-pool size or leaves it unset. The knobs show up only in the code an approach reads; we keep them
to slice results.

Several families have small knob spaces, so their tasks repeat. In RightSizeMem, `python_grouping` has 3
distinct programs across its 400 tasks and `jsonl_records` has 4, while `torch_train` has 327 among its usable
runs; @tab:vocab lists every family's count. Of
the 5,095 test Job pods, {{codeSeenN|4,135}} ({{codeSeenShare|81}}%) run code identical to some training task's, and differ
from it only in input sizes and history. By corpus, 90% of RightSizeMem, 97% of RightSizeCPU and 40% of RightSizeGPU
test Job pods do (@tab:seencorpus). We therefore
call the test split *familiar programs at new sizes*. The remaining {{codeNovelN|960}} test pods are new programs from
familiar families, though a new program typically differs from its nearest training program in one line (a changed
literal such as a width, depth or batch size), and 71% of them (685 of 960) are GPU pods. The
seven held-out families are
new kinds of code. @Sec:res-code reports all three.

Each run scales the leading dimension of the task's inputs by a factor drawn log-uniformly from $[0.25, 4]$ for
RightSizeMem and from $[0.5, 2]$ for the CPU and GPU corpora. Runs are shuffled, so a task's history can be
larger or smaller than the current run. The inputs are synthetic (normal floats, uniform integers,
dictionary-encoded categories, random strings, Zipf-distributed word ids, and random bytes for images), written
as Parquet, CSV, JSONL or `.npy`. CPU and GPU workloads loop until a per-task time budget runs out
(30--60\,s for CPU and 45--90\,s for GPU), while RightSizeMem workloads run to completion.

## RightSizeMem v2: peak memory
RightSizeMem has twelve families, chosen because they turn input bytes into memory in different ways: pandas
group-bys and joins, polars pipelines in eager, lazy and streaming modes, DuckDB queries with and without a
memory limit, chunked CSV and JSONL readers, NumPy linear algebra with optional memory mapping, scikit-learn
estimators, TF-IDF, a small PyTorch model on CPU, image batches and pure-Python grouping.

Each run uses three processes. A child process writes the inputs to a temporary directory, a fresh interpreter
runs the task body on those files, and the parent reads the child's `ru_maxrss` and CPU time from
`wait4`. BLAS and OpenMP are limited to one thread, and workloads set their own threads in code. The
workload's peak memory $w$ is its `ru_maxrss`. On Linux this value includes the measuring parent's own
peak at the time of `exec`, about 158\,MiB here, which raises the smallest workloads' labels. More generally,
`ru_maxrss` counts pages that the container's memory cgroup does not charge as anonymous or shared memory, so
a third to two fifths of the labels above the bottom cell are at least a cell higher than the cgroup needs
(@sec:validation,sec:sim2real).

## RightSizeCPU big-1: the busiest 15 seconds
RightSizeCPU has eleven families, chosen for how they use cores, since CPU need depends on parallelism more
than on input size. They cover NumPy BLAS with and without a thread cap, polars and DuckDB with explicit thread
settings, scikit-learn ensembles, serial pandas, Python thread pools that hold or release the GIL, process
pools, a CPU PyTorch model, pyarrow CSV parsing, an I/O-bound pool and a task with two phases.

CPU time for the whole process tree is sampled every second. Each pod runs two measurements side by side on
disjoint sets of seven cores; a check of 44 runs against single-run pods put all 44 within 25% of each other.
The CPU label is the busiest 15-second average, because Prometheus scraping cAdvisor every 15\,s sees a
container at that resolution. Peak memory is measured as in RightSizeMem.

## RightSizeGPU big-2: peak GPU memory across a machine ladder
RightSizeGPU has ten PyTorch families: a tabular MLP, a CNN, a CNN limited by its data loader, a GPT language
model, a transformer encoder, a recommender with sharded embeddings, blocked matrix multiplication,
nearest-neighbour search, fine-tuning of decoders from 0.6B to 7B parameters split across GPUs, and generation
with a KV cache. NVML reports memory and utilization on every visible GPU every half second. Each run starts on
a T4 and moves up the machine ladder (@tab:ladder) whenever it runs out of device memory, and a run that
runs out of memory on the largest machine it reached is censored. The label is the cheapest machine the run fits
on. For machines a run was not measured on, we model the fit from its per-GPU peak and, for sharded code, its
imbalance across GPUs. Single-GPU runs that outgrew a T4 were measured on an L40S, because L4 capacity was not
available, and their L4 labels come from that peak.

## Splits and history
Runs are split by task, never by run. A hash of the task id sends 70% of each family's tasks to training, 10% to
validation and 20% to test. Seven held-out families go entirely to a separate *unseen* split: DuckDB SQL
(in both RightSizeMem and RightSizeCPU), image batches, pyarrow CSV parsing, nearest-neighbour search, generation
with a KV cache, and the sharded recommender. Only DuckDB is a library no training family imports; the other five
use libraries the training families also use, in code the training families do not contain. Every setting an
approach tunes is chosen on validation, which has familiar families only.

The $k$-th run of a task carries the task's earlier runs as its history. A task's first run has no history, and
these cold starts make up 33--50% of each split (@tab:splits).

::: table [tbp] {#tab:splits}
```latex
\centering\small
```
Usable runs per split. Each run appears twice, as a Job and as a Flyte task, in the same split.
```latex
\begin{tabular}{@{}lrrrrl@{}}
\toprule
source & train & val & test & unseen & unseen families \\
\midrule
mem & 8,457 & 1,138 & 2,316 & 2,323 & duckdb\_sql, image\_batch \\
cpu & 5,628 &   838 & 1,634 & 1,800 & duckdb\_sql, pyarrow\_csv \\
gpu & 3,968 &   542 & 1,145 & 2,293 & recsys\_train, knn\_search, llm\_generate \\
\midrule
runs        & 18,053 & 2,518 &  5,095 &  6,416 & \\
pods (rows) & 36,106 & 5,036 & 10,190 & 12,832 & \\
\bottomrule
\end{tabular}
```
:::

<!-- file: sections/twins.tex -->
# Every run as a Job and as a Flyte task {#sec:twins}

The workload code was generated as Flyte tasks, and nothing in the body of a task
depends on Flyte. We use that to put every measured run into the benchmark twice, once as
a raw Kubernetes Job and once as a Flyte task, with the task body unchanged in both. To
make the Job version, `job.py`, we turn `File` parameters into paths, drop the
`flyte` import, and add a `__main__` block that stages the inputs, calls the
function and writes `result.json` for upload. A `batch/v1` manifest goes with
it, carrying the image, the input locations, the thread settings the measurement used,
the staging volume and an empty `resources` block, which is the request still to be
decided. @Fig:twin shows one task written both ways.

::: figure [tbp] {#fig:twin}
```latex
\centering
\begin{minipage}[t]{0.48\linewidth}
\textbf{\small Flyte task}
\lstinputlisting[style=python]{figures/ex_flyte.py}
\textbf{\small Job manifest (boto3-tmpfs)}
\lstinputlisting[style=yaml]{figures/ex_manifest.yaml}
\end{minipage}\hfill
\begin{minipage}[t]{0.50\linewidth}
\textbf{\small \code{job.py} (boto3 staging)}
\lstinputlisting[style=python]{figures/ex_job.py}
\end{minipage}
```
One RightSizeMem task, as a Flyte task and as a raw Job. The disk staging
differs from this manifest in one line, `emptyDir: {}`. The init-container
stagings add an `aws-cli` init container that copies the inputs to `/data`, and
`job.py` then reads them from `argv` (@app:prompt).
:::

## Stagings
How a Job's inputs reach its container is the biggest thing that changes its memory
need. Each task is assigned one of four stagings by a hash of its id, and all of its runs
share it (@tab:stagings). Inputs are fetched either by an init container running
`aws-cli` or by the job itself with boto3, and they land either on node disk or on a
memory-backed volume.

::: table [tbp] {#tab:stagings}
```latex
\centering\small
```
The four Job stagings.
```latex
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lrlll@{}}
\toprule
staging & share & who fetches the inputs & where they land & memory need beyond the workload \\
\midrule
init-disk   & 30\% & aws-cli init container & \code{emptyDir} on node disk & --- \\
init-tmpfs  & 20\% & aws-cli init container & \code{emptyDir}, \code{medium: Memory} & $+B$ (staged bytes) \\
boto3-disk  & 30\% & the job itself, boto3  & \code{emptyDir} on node disk & $+48$\,MiB (boto3) \\
boto3-tmpfs & 20\% & the job itself, boto3  & \code{emptyDir}, \code{medium: Memory} & $+48$\,MiB $+B$ \\
\bottomrule
\end{tabular}}
```
:::

## Label accounting {#sec:accounting}
Let $w$ be the workload's measured peak memory (@sec:dataset) and let $B$ be the
size of the staged inputs plus the result file, with each file rounded up to whole pages.
The two kinds of pod need
```latex
\begin{align*}
\text{Job:}\quad & 1.05\,\bigl(w + 48\,\text{MiB}\cdot[\text{boto3}] + B\cdot[\text{tmpfs}]\bigr),\\
\text{Flyte:}\quad & 1.05\,\bigl(w + R\bigr), \qquad R = 70\,\text{MiB},
\end{align*}
```
where the factor 1.05 is headroom and the memory label is the smallest grid cell at or
above the need. Files on a memory-backed volume are
charged to memory byte for byte, while the same files on node disk are reclaimable page
cache and add nothing, since the measured workloads already read local files. The boto3
client adds 48\,MiB to a workload's peak. Its download also runs inside the job, taking
$d = \text{bytes}/440\,\text{MB/s} + 0.4\,\text{s per object} + 0.7\,\text{s}$ at about
1.8 cores, so we prepend that window to the run's CPU series. For a light job with a large
input, the download can be the busiest 15 seconds of the run. The Flyte runtime $R$ is
70\,MiB, measured in real task pods (@sec:validation). Our first release used
180\,MiB, a value no probe had measured. Staging does not change GPU need.

A Flyte pod is therefore the Job's workload measurement plus a constant: no Flyte measurement enters a label, and
Flyte's own download is not added to the CPU series. The two pod types are one measured population under two
formulas, so the transfer results between them (@sec:res-training) partly follow from that construction, and
test whether a model learns the accounting more than whether platform data transfers.

The manifest sizes the init container at $256\,\text{MiB} + B$ for tmpfs stagings, so
that it can hold what it writes. Our first release used a flat 256\,Mi, which real pods
showed cannot work for larger inputs (@sec:validation). Histories are reported in
each interface's own units: a Job's earlier runs report the container's peak, and a Flyte task's
report the workload's `ru_maxrss` plus the runtime constant $R$ (the language models' prompts include $R$; the
trees' features do not). A Job's
history is computed with the same accounting as its label, so an earlier run's reported peak is
exactly its need without the headroom. Real cAdvisor peaks are noisier, and `max_usage`
also counts page cache. GPU history is NVML at half-second sampling, finer than a DCGM exporter's 30 seconds,
and RightSizeMem's history has mean cores only. Every history is uncensored, as @sec:problem describes. The
init container's own download time is not priced, while the boto3
stagings pay for theirs inside the job, which makes the init stagings slightly cheaper than they are.

The staging constants come from an in-cluster probe using boto3 1.43 under cgroup~v2. A
bare interpreter holds 11\,MiB. With boto3 imported, a client built and a file downloaded,
the process holds 74--80\,MiB, and it never peaks above that final level. Inside a real
workload boto3 adds only 48\,MiB at the median, because it shares modules the workload has
already loaded. Download throughput rises from 122\,MB/s for a 64\,MiB object to
417--431\,MB/s for a 4\,GiB one.

<!-- file: sections/validation.tex -->
# Checking the labels in real pods {#sec:validation}

The Job labels in @sec:accounting are derived from the workload's measurement, so we
checked them twice. The first check (rt-k8sval-2) re-ran 176 corpus runs both as Flyte
tasks and as their rendered `job.py`, as sibling processes inside one pod. It
confirmed the arithmetic of the accounting. Measured over predicted memory was
0.999--1.000 at the median for every staging, and tmpfs was charged at exactly the input
size. A pod with one container has one memory cgroup, so this check could not show
where the kernel charges pages when a pod has several containers.

The second check (rt-k8spod-1) used real pods. We took 100 runs (48 from RightSizeMem, 44
from RightSizeCPU, and 8 init-tmpfs runs with inputs over 300\,MiB) and gave each of them
pods of its own, about 480 in all (@tab:podprobe). Every container sampled its own
cgroup's memory counters every 50 milliseconds.

::: table [tbp] {#tab:podprobe}
```latex
\centering\small
```
The pods in the real-pod check (rt-k8spod-1).
```latex
\begin{tabular}{@{}lp{0.62\linewidth}@{}}
\toprule
pod & what it measures \\
\midrule
Flyte task & the run as a real Flyte task: the rendered module in a fresh task pod, with its inputs downloaded by Flyte \\
Job, generous limit & the pod the manifest describes, with each container reading its own cgroup \\
Job at its label & does the run fit when the job container's limit is set to the label? \\
Job one cell lower & does the cell below the label fail? \\
init-tmpfs extras & the first release's flat 256\,Mi init container, and the job at its label minus the staged bytes \\
\bottomrule
\end{tabular}
```
:::

#### The Flyte runtime.
Before a task's own module is imported, the Flyte task container already holds 55.0\,MiB
of anonymous memory, with almost no variation across the 100 runs (p10--p90
54.9--55.0\,MiB). Its peak is a median 70\,MiB above the same run's peak as a plain Job
(p10 53, p90 242\,MiB), so running a workload inside the runtime's process costs slightly
more than the runtime does on its own. With the first release's 180\,MiB, the Flyte label matched the real container's cell
for only 23% of runs and was one cell too high for 70%. With 70\,MiB, it matches for
58%, is one cell high for 33% and one cell low for 9%. The low ones are process pools,
where the container counts every worker process, and some DuckDB and polars runs. The
k8s-2 release uses 70\,MiB, which lowers 61% of the Flyte labels on CPU nodes by one
cell.

#### Where tmpfs pages are charged.
A tmpfs page is charged to the container that writes it. When the job downloads its own
inputs (boto3-tmpfs), the job container's shared memory grows by the staged size times
1.0001 at the median ($n=23$). When an init container stages them (init-tmpfs), the init
container's shared memory equals the staged size and the job container's stays at zero
($n=31$). The pages outlive the init container, however, and still count against the
pod. With its limit set to the label minus the staged bytes, the job was OOM-killed in 9
of 31 init-tmpfs pods, and with the full label 30 of 31 ran. Adding the staged bytes to the label is therefore correct; the pages are enforced
through the pod's limit, not the container's.

#### The first release's init containers.
With the flat 256\,Mi init container of the first release, every staging up to 162\,MiB
ran and none of 254\,MiB or more did. Ten of those were confirmed OOM-killed while staging,
and six more failed. In that release, 982 of the 2,756 evaluated init-tmpfs Jobs staged
more than 200\,MiB, which means 7% of all Job rows described pods that could never have
started. The k8s-2 release sizes the init container at 256\,MiB plus the staged bytes.

#### Labels as limits.
When we set the job container's limit to its label, 98 of 100 runs succeeded
(@tab:limits). Both failures were process pools, where the label records the largest
single process but the cgroup counts all of them together. A run whose label is the bottom
cell, 256\,Mi, has no cell below; 20 of the 100 runs are such runs, and through round 24 the
probe re-ran them at the label and counted them as surviving one cell below. Of the other
80, 77 started a pod one cell below the label, and 52 of those ran (68%, 95% CI 56--77%).

::: table [tbp] {#tab:limits}
```latex
\centering\small
```
Job pods with the limit at the label cell and one cell below it (rt-k8spod-1).
"Other" is a failure that was not an OOM kill. A pod at a 256\,Mi label has no cell below;
through round 24 the probe re-ran it at the label, so the one-cell-below columns count only the
80 runs with a cell below.
```latex
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{at label} & & \multicolumn{3}{c}{one cell below} \\
\cmidrule(lr){2-4}\cmidrule(l){6-8}
staging & ran & OOM & other & $n$ with a cell below & ran & OOM & other \\
\midrule
init-disk   & 22 & 1 & 0 & 14 &  8 & 5 & 1 \\
init-tmpfs  & 30 & 1 & 0 & 29 & 22 & 7 & 0 \\
boto3-disk  & 23 & 0 & 0 & 18 & 11 & 6 & 1 \\
boto3-tmpfs & 23 & 0 & 0 & 19 & 11 & 7 & 1 \\
\bottomrule
\end{tabular}
```
:::

#### Labels are sometimes a cell too generous.
We also compared each corpus label with the job container's measured peak of anonymous
plus shared memory, plus the same 5% headroom (@tab:cells). Depending on the
staging, the label falls in the same cell for 52--68% of runs and within one cell for
91--100%. It is higher for 26--48% of runs and lower for at most 6%; over the 80 runs whose
label is above the bottom cell it is higher for 39%. Two known effects push labels up. The
first is a quirk of `ru_maxrss`: on Linux, the value a parent reads
for its child through `wait4` includes the parent's own high-water mark at the moment
the child calls `exec`, because the kernel carries the old address space's peak into
the new one. The measuring parent in our corpora held about 158\,MiB, so even the smallest
workloads report at least that much. The second is memory-mapped input files, which RSS
counts but the kernel can reclaim; `numpy_linalg` and `image_batch` both map
their inputs. Neither explains most of the over-labels, which span families from scikit-learn
and PyTorch to pandas, polars and DuckDB: across families, `ru_maxrss` counts pages the container's
cgroup does not charge as anonymous or shared memory. We have not identified which pages these are.

The same comparison explains most of the survival one cell below the label. The label's 5%
headroom alone would let 17% of the 77 pods through; the cgroup peak fits the lower cell for 47%.
Outside init-tmpfs stagings, where the probe's waiting primary container gave the pod slack that a
plain Job would not have, 63% ran against 58% predicted by the cgroup peak. The simulator of
@sec:cost fails every request below the label, so for these pods the cheapest request it finds is
about a cell too generous, and regret is measured against a slightly generous floor. A larger probe in
plain single-container pods confirms this (@sec:sim2real): 43% of 225 pods one cell below their label ran,
and the cgroup peak predicted the outcome of 93% of them (96% over the pods one and two cells below).

::: table [tbp] {#tab:cells}
```latex
\centering\small
```
The corpus Job label compared with the job container's measured cgroup peak, in
grid cells.
```latex
\begin{tabular}{@{}lrrrrr@{}}
\toprule
staging & $n$ & same cell & within one & higher & lower \\
\midrule
init-disk   & 23 & 65\% &  91\% & 30\% & 4\% \\
init-tmpfs  & 31 & 68\% &  97\% & 26\% & 6\% \\
boto3-disk  & 23 & 52\% &  96\% & 48\% & 0\% \\
boto3-tmpfs & 23 & 52\% & 100\% & 48\% & 0\% \\
\bottomrule
\end{tabular}
```
:::

<!-- file: sections/cost.tex -->
# Cost model and metrics {#sec:cost}

We score a request by what it costs to get the pod to finish, counting failed attempts, retries and lateness,
all simulated from the run's measurements. Each axis fails the way it fails on Kubernetes. If memory is too
low, the container is OOM-killed when the run reaches its peak and is
retried with double the memory, for up to eight attempts. The time of the peak is measured for RightSizeMem,
except that runs too small to rise above the `ru_maxrss` floor (@sec:dataset) peak at the end; RightSizeCPU
records no time of peak, and its runs are given 0.5. If CPU is too low, the run is throttled: each second
that wanted $u$ cores takes $\max(1, u/\text{limit})$ seconds, replayed against the measured per-second series.
If the GPU is too small, the run hits a CUDA out-of-memory error and is retried on the next machine up, for up
to four attempts in the k8s-2 tables and six in the later analyses (see below). A GPU task given no GPU fails at
start and is retried on a T4. A CPU task given a GPU still
runs under its requested memory and CPU, failing or throttling as it would on a CPU node, and pays the whole GPU
node's price whether or not that node could hold the request; since every CPU-node label costs less than a T4,
this cannot make regret negative.

A CPU pod is priced by its dominant share of an `m6i.xlarge` (4 vCPU, 16\,GiB, \$0.192 per hour), that is
$p(m,c) = 0.192\cdot\max(c/4,\ \text{GiB}(m)/16)$, and a GPU pod pays the on-demand price of its machine. Every
attempt pays a start-up overhead: 0.02 hours on a CPU node and 0.05 hours on a GPU node, for image pull, device
initialization and reading inputs. We normalize every run to one nominal hour of work, so that short measured
runs stand in for longer production tasks. RightSizeCPU and RightSizeGPU workloads loop for a fixed time budget,
so a CPU limit lowers the work they do rather than lengthening them; for these runs the simulator's hours are
throughput-equivalent hours.

A run that exhausts its attempts pays for the attempts it made. The tables generated from the k8s-2 trainings
(@tab:leaderboard and the others built from the same analysis) cap the GPU ladder at four attempts, although the
ladder from a T4 to a 4$\times$L40S has six shapes, so a GPU request that exhausted four attempts could cost less
than one that succeeded on a later shape. Under that cap at most 0.56% of evaluated Job pods exhaust their attempts
for any approach (the static request; 0.41% for both rules, 0.32% for the gate and at most 0.15% for every trained
model). The analyses added after those tables (@sec:res-decode,sec:res-lofo,sec:res-robust and the tables marked
as three-training means) allow six attempts, so that no request exhausts. We call the two the *four-attempt* and
the *six-attempt scorer*. The change raises unseen regret by at most 0.8 points and test regret by at most 0.2,
changes no ranking by mean regret, and swaps one ranking by dollar regret within its interval (the gate and
rules-sized on unseen). We say which scorer a number uses wherever the two differ.

Two penalties price time. Each retry adds the cost of running the label request once, which stands for the
delay of running again, and each hour of lateness from throttling adds the same amount per hour. Pricing delay
at the label request's hourly cost is an assumption, not a measured cost of waiting; it ties the price of lateness
to the size of the pod. The label
request's cost is a fixed quantity for each run, so the penalties do not depend on the request being scored.
These defaults match an orchestrator that retries automatically. A raw Job with `backoffLimit: 0` fails and
waits for someone to resubmit it, so @sec:res-sens also scores every approach with retry penalties of 0,
5 and 20, and @sec:res-robust with a person who resubmits at the label. Doubling memory on each retry also makes
the cost non-monotone in how far a request falls short: for 8.5% of CPU-node pods (14.8% of RightSizeMem pods),
asking two cells short is cheaper than asking one cell short, because the doubled retry lands on the label.
Because costs include these penalties, the "dollars" in this paper are priced dollars, not a cloud
bill.

#### The cheapest request.
For each pod, the benchmark searches the grid for the request with the lowest cost under this model: every
memory and CPU cell with no GPU for a CPU task (272 requests), and every GPU cell for a GPU task. This is the
denominator of regret, and no request can beat it. It is often cheaper than the label, the smallest cell that
fits: asking for one CPU cell below the busiest 15 seconds only throttles that window, and the cores saved over
the rest of the run can cost less than the throttling. The cheapest request therefore throttles CPU on purpose,
and how often that pays depends on the 1-second throttle model and on the delay price above. Against the label, our
first release reported negative regret for some approaches on RightSizeCPU; against the cheapest request, regret is
never negative. The difference is not small. On test Job pods the label costs 13.9% more than the cheapest request
on RightSizeCPU rows and 3.0% more on RightSizeMem rows (7.4% and 2.7% on unseen), and nothing on GPU rows; on
RightSizeMem the gap is entirely throttling against a label of mean cores. The trees pooled with the decision model
have a regret of 6.6% against the label but {{rTestPoolDec|11.7}}% against the cheapest request on test Job pods.
Both gaps vanish if a throttled second costs 25% more than the fluid model says, and in real pods throttling below
the busiest window costs 10--15% more (@sec:sim2real), so the deliberate throttling the cheapest request relies on
is partly an artifact of the throttle model.

#### Metrics.
The headline metric is *mean per-pod regret*, the mean over pods of an approach's cost divided by the cheapest
request's cost, minus one; we call it regret for short. Every pod counts equally however much it costs, and this is
the quantity every approach tunes on validation. It is a mean of cost ratios over runs normalized to one hour, not
a share of spend. *Dollar regret* is total cost over total cheapest cost, minus one, so large and GPU jobs count
for more, and it ranks the approaches differently (@sec:res-sens); the leaderboard reports both. We also report the share of runs whose first attempt succeeds. For pairs of pods that come
from the same run but differ in one detail of the pod spec, we check whether an approach's memory request moves
in the same direction as the label (@sec:res-manifest), separately for pairs whose label moved and pairs
whose label did not.

#### Uncertainty.
Runs of the same task share code, and a run's Job and Flyte pods share a workload, so pods are not independent.
Intervals are 95% percentile intervals from a clustered Poisson bootstrap~[@efron1993bootstrap; @field2007clustered]
with 2,000 replicates. By default each task, with all of its runs and both pods of each run, gets one Poisson(1)
weight; this measures uncertainty about new tasks from the same families. A claim about new kinds of code has
only seven held-out families behind it, so for the unseen split we also cluster by family, which gives much
wider intervals. A bootstrap over seven clusters under-covers: in simulation its nominal 95% intervals cover
78--87% of the time. For comparisons between approaches on the unseen split we therefore also give an exact
sign-flip test across the seven families, whose smallest possible $p$ is $1/64$, and we test generalization on all
33 families by holding each out in turn (@sec:res-lofo). Differences between approaches and between pod types are
bootstrapped as paired differences on the same pods. Variation between trainings is reported separately, across
three seeds (@sec:res-seeds). For tables of three-training means, each pod's regret ratio is first averaged over the
three trainings, so their intervals do not include training variance.

<!-- file: sections/methods.tex -->
# Approaches {#sec:methods}

Every approach produces a full request for every pod. Settings that an approach tunes, including which of its
read-outs to report, are chosen on the validation split by mean regret; the reinforcement-learning settings are
fixed and listed with the rest in @app:hyper.

## Static requests and rules
**Static** gives every pod the same request: a training quantile of memory need and of CPU need, and no
GPU, so every GPU task fails at start and is retried on a T4.

**Rules** are what a platform team might write by hand. If the code mentions CUDA, the task gets a GPU sized
from its largest past GPU peak times a margin. Memory is the largest past peak, converted to this pod's units and
multiplied by a margin, or the static request if there is no history. CPU is the largest past peak in cores times
a margin; on a first run it falls back to the largest pool size the code declares (`max_workers=`,
`n_jobs=` and so on), or one core.

**Rules-sized** also reads input sizes and the pod spec. With history, it takes the earlier run closest in
input size and scales its peak by the ratio of input sizes. On a first run it estimates the workload's peak as
$a + k\cdot\text{input MiB}$, with $a$ and $k$ tuned on validation first runs, and adds the staging's cost as read
from the pod spec: 48\,MiB if `job.py` imports boto3, and the staged bytes if the manifest says
`medium: Memory`. It then converts that peak into the pod's need with the accounting of
@sec:accounting. Rules-sized therefore uses the benchmark's own accounting constants (the runtime, the
boto3 footprint, the headroom), which a learned model has to infer from data.

## Gradient-boosted quantile trees
The trees use 209 features a scheduler can compute. Twenty-seven describe the inputs and history: total bytes,
bytes by format, visible rows, column counts, array shapes, the number of earlier runs, their peaks, and the size
ratio to the closest earlier run. Another 173 mark API tokens in the code, such as `groupby`,
`TfidfVectorizer` or `ProcessPoolExecutor`, and numeric literals such as pool sizes, layer widths and
batch sizes. Four flag CUDA use, and five flag details of a Job's pod spec (`kind: Job`,
`initContainers`, `medium: Memory`, `import boto3` and `download_file`).

For each axis we fit 19 quantile regressors~[@koenker1978quantile] with scikit-learn's
`HistGradientBoostingRegressor` (quantiles 0.05 to 0.95, 300 rounds, learning rate 0.06, 31 leaves) on the
base-2 log of the need, plus a classifier that predicts whether the task needs a GPU. The predicted quantiles
define a piecewise-linear CDF, and each cell's probability is the CDF mass between its edges. The fit is
deterministic. Two ablations train on Job pods only or on Flyte pods only.

## Zero-shot 27B
A 27B-parameter Qwen instruction model, served with vLLM~[@kwon2023vllm], reads the prompt shown in
@app:prompt and answers in JSON at temperature zero. We read units as Kubernetes would (so `2 GiB`,
`2GB` and `500m` all parse) and round each value up onto the grid; an answer we cannot parse falls back
to 4\,Gi, one core and no GPU. The model writes plain-text reasoning before its answer even with thinking turned
off, so we give it up to 8,192 tokens, and we also score a variant whose decoding is constrained to the answer's
JSON schema with 256 tokens. Both are scored on a family-stratified sample of 150 runs per split, each run's Job
and Flyte pods, which leaves 130 test and 150 unseen Job pods. @Sec:res-zs compares every approach on that
same sample.

## Decision model: three pointer heads on one forward pass
The decision model reads the prompt and scores every option on every axis in one forward pass
(@fig:pointer). The options are written out at the end of the prompt. For each axis, a small head compares
the hidden state at the prompt's last token with the hidden state at each option's last token:
```latex
\begin{equation}
s_{\text{axis}}(j) = \frac{\langle W_{q,\text{axis}}\,\mathrm{LN}(a),\ W_{k,\text{axis}}\,\mathrm{LN}(k_j)\rangle}{\sqrt{256}},\qquad
P(\text{axis}=j) = \mathrm{softmax}_j\!\big(s_{\text{axis}}(j)/T_{\text{axis}}\big).
\end{equation}
```
Here $a$ is the last prompt token's hidden state, $k_j$ is option $j$'s, each axis has its own affine maps
$W_q, W_k$ from 2,048 to 256 dimensions, $\mathrm{LN}$ is one shared LayerNorm, and the temperature
$T_{\text{axis}}$ minimizes validation negative log-likelihood. This is a pointer
mechanism~[@vinyals2015pointer] over option tokens: the model reads the candidates in its context, so the
same heads work for any option list written in the same format.

::: figure [tbp] {#fig:pointer}
```latex
\centering
\includegraphics[width=\linewidth]{figures/diagrams/pointer.pdf}
```
The pointer decision model. Every prompt ends with the same options block and answer instruction, so
each option's last token sits at a fixed offset from the end, and one forward pass gives a distribution on all
three axes.
:::

The torso is Qwen3-1.7B~[@qwen3] without its language-model head, adapted with LoRA~[@hu2022lora]
(rank 16, $\alpha$ 32) on every projection of every layer. Prompts are cut from the left at 3,072 tokens, a length
no evaluated prompt reaches. The loss is the sum of the three axes' cross-entropies, leaving out memory and CPU for
GPU tasks. Training uses at most 5,000 rows per corpus and pod type, 27,936 rows in all, for one epoch with
micro-batches of 8, two accumulation steps, and AdamW at $2\times10^{-4}$ for the adapters and $10^{-3}$ for the
heads, on one NVIDIA L4. Two ablations train on one pod type only, on half the rows for two epochs, so that all
three variants take the same number of steps; each is calibrated on its own pod type's validation rows. The two
pod types are drawn from the same workloads: the sampler draws the same 13,968 runs for both, so the model
trained on both sees each run once as a Job and once as its Flyte twin, and a single-pod-type ablation sees each
run twice in the same form. The sample is also the same for all three seeds, which differ only in initialization
and batch order.

## Turning a distribution into a request
The trees, the decision models and the pools all give a distribution on each axis, and we read each one out in
two ways. The *argmax* read-out takes the most likely cell on each axis. The *decoded* read-out first
decides whether to give a GPU, choosing none when $P(\text{none})$ is at least a threshold $\theta$ tuned on
validation, and otherwise the GPU cell most likely to fall within 20% of the run's peak. For memory it picks the
cell with the lowest expected cost, $\arg\min_m \sum_j C[m,j]\,P(j)$, where $C[m,j]$ is RightSizeMem's memory
cost, in GiB-hours at a fixed CPU request, of requesting cell $m$ for a run that needs cell $j$, retries included
(a fixed matrix, not the per-run simulator, and not the dollar cost of @sec:cost). For CPU it picks the cell most
likely to fall within 25% of the busiest window. The CPU and GPU decoders thus choose by hit rate, and none of the
three implements the benchmark's dollar cost model. An OOM costs a retry, so decoding leans toward asking for more
memory. For each model, validation decides which read-out the leaderboard reports (@tab:readouts).

After the k8s-2 trainings we added a third read-out that does implement the cost model, applied to the stored
distributions without retraining (@sec:res-decode). The *expected-cost* read-out chooses the joint request with the
lowest expected cost ratio. It treats the three axes' distributions as independent, which is all the stored
distributions allow, and prices each possible label cell by the mean cost ratio of every request over the
validation pods that carry that label (by a synthetic pod at the cell's middle where fewer than three do). $\theta$
is re-tuned on validation regret.

## Reinforcement learning against the cost model
Matching the label misses two things the cost model cares about. The axes interact: memory and CPU are free on
a GPU node, while a GPU is the most expensive mistake on a CPU node. And asking for too little costs more than
asking for too much. The RL approach starts from the decision model and maximizes the cost model's reward
(@alg:grpo). Because the policy is three categorical distributions, a group of 16 joint requests comes from
one forward pass and no text is generated. Advantages are normalized within each group as in
GRPO~[@shao2024deepseekmath], and each batch takes one on-policy step, so the update is REINFORCE with a
group baseline and an exact KL penalty to the supervised model; there is no clipped ratio. It trains on 6,000
training prompts, 1,827 of them (30.5%) unseen by the supervised model, for one epoch (375 steps) with a KL
coefficient of 0.05, which we did not vary, and the reward capped at 20.

Two details make RL's objective differ from the metric it is scored on. Normalizing the advantage by each group's
standard deviation weights every prompt equally, whether its 16 requests cost within 1% of each other or differ
forty-fold, so RL does not minimize mean regret. And the reward is capped at 20 label costs while the evaluation is
uncapped, so a T4 and a 4$\times$L40S given to a small CPU task earn the same reward, though these are the pods that
dominate the metric's tail.
\iffalse
TODO(round-25 P0.18): RL curve figure from meta[curve] (mean_reward and kl per step, stations.py), in the appendix.
\fi

The fitted temperatures of every RL model sit at or near the top of the search range (5.0), so its decoded
read-out is set by that bound. The RL policy moves probability away from the label cell on purpose, so
calibrating it against the label is the wrong target, and validation prefers its argmax read-out. Chosen on
validation regret instead, the temperature for the decoded read-out is 1.0 on every training (@sec:res-gate).

A single reward across three axes could let a GPU sampled for a CPU task swamp the memory and CPU signal in its
group. It does not arise here: on validation CPU tasks the supervised model puts at most $9\times10^{-5}$ on any GPU,
so at most 0.14% of the 16-sample groups on such prompts contain a GPU sample.

::: figure [tbp] {#alg:grpo}
```latex
\begin{lstlisting}[style=pseudo]
pi_ref = the supervised model's distributions, computed once before any update
for each batch of 8 prompts:
    one forward pass -> pi(.|x) on each axis
    sample K = 16 joint requests a^k = (m, c, g) from the three heads        # no text is generated
    r^k = - min( cost(x, a^k) / label_cost(x), 20 )                            # the benchmark's simulator
    A^k = (r^k - mean_k r) / (std_k r + 1e-3)                                  # group-normalized
    L   = - mean_k[ A^k * sum_{axis in S(x)} log pi(a^k_axis | x) ] + 0.05 * sum_{axis in S(x)} KL(pi || pi_ref)
    S(x) = {gpu} for a GPU task, else all three axes
\end{lstlisting}
```
RL without generation. The reward divides by a fixed cost per run, so the best request for each run is
the cheapest one whichever denominator is used. The KL term is exact over the categorical distributions.
:::

## Opinion pools
The trees and the language models make different mistakes. The trees read numbers exactly and have nothing to go
on for code they have never seen; the language models read code well and treat numbers as tokens. A logarithmic
opinion pool~[@genest1986pools] combines their calibrated distributions on each axis:
```latex
\begin{equation}
p_{\text{pool}}(j) \propto p_{\text{trees}}(j)^{w}\,p_{\text{LM}}(j)^{1-w}.
\end{equation}
```
One weight $w$ is shared across the three axes and tuned on validation together with $\theta$, for the decoded
read-out; nothing is retrained. A model trained on one pod type is pooled with trees trained on the same pod type.

A tighter combination writes the trees' estimate into the decision model's prompt and trains on it. On the
benchmark that preceded k8s-2 (Flyte-style pods only, scored against the label request), that stacked model,
trained further with RL and read by argmax, had the lowest familiar-family regret we have measured (3.2%) and was
the worst learned approach on the held-out families (102%): the hint is right in nearly every training example, so
the model learns to follow it, and it is wrong on new families. We did not train a stacked model for k8s-2. Hints
from trees fit without the run's family, which could make the hint as unreliable in training as on new families,
are untested.

## A novelty gate
In our first release, the pooled RL model read by argmax was the best approach on familiar code and one of the
worst on new code, while the RL model read out by decoding was the reverse. The gate sends each pod to one or the
other by its distance from the training data:
```latex
\begin{equation}
s(x) = \tfrac{1}{10}\textstyle\sum_{i=1}^{10}\lVert z(x) - z(x_{(i)})\rVert_2,\qquad
\text{request} = \begin{cases}\text{pool}\times\text{RL, argmax} & \text{if } s(x)\le\tau,\\ \text{RL, decoded} & \text{otherwise.}\end{cases}
\end{equation}
```
Here $z$ standardizes the trees' 209 features by their training mean and standard deviation, $x_{(i)}$ are the ten
nearest training pods, and $\tau$ is the 95th percentile of $s$ on validation. Validation has familiar families
only, so it cannot tune the gate: the threshold sends 5% of familiar pods to the RL model by construction, and
validation regret falls steadily as fewer pods are routed. We chose the members, the signal and the threshold after
seeing the first release's unseen results, and fixed them before training k8s-2 at new seeds. k8s-2 has the same
seven held-out families, so it tests whether the choice holds up after relabelling and retraining, not whether it
generalizes to new families.

Our first release divided a feature that never varied in training by $10^{-9}$, so any pod with an unseen import
landed effectively infinitely far away. Such features now keep their raw units; the old scaling remains as a
comparison. We also compare two other signals: kNN on the 27 numeric features alone, and the Jensen--Shannon
divergence between the trees' and the RL model's predictions.

## A Flyte-to-Job adapter
A team whose history is all Flyte tasks has no Job pods to train on. The adapter shifts a Flyte-trained model's
memory distribution with the accounting of @sec:accounting: each cell's representative need $n_j$ (its
geometric middle) becomes $(n_j/1.05 - R + 48[\text{boto3}] + B[\text{tmpfs}])\times1.05$, using the manifest's
volume medium, whether `job.py` imports boto3, and the input sizes. CPU and GPU come from the model's own
reading of the Job's prompt. Its memory distribution can come from the model's reading of the Job's prompt (the
variant a scheduler can deploy) or of the same run's Flyte task, which a scheduler holding only a raw Job does not
have. We report both.

<!-- file: sections/setup.tex -->
# Experimental setup {#sec:setup}

The benchmark runs as one Flyte factory on an EKS cluster: a graph of cached tasks, each of which publishes a
versioned artifact (@fig:factory). The trees and rules fit on a CPU pod, each decision model and the RL model
train on one NVIDIA L4, and the zero-shot model runs as a shared vLLM service in the same cluster. Each of these is
itself a batch pod that someone had to size.

::: figure [tbp] {#fig:factory}
```latex
\centering
\includegraphics[width=0.9\linewidth]{figures/diagrams/factory.pdf}
```
The benchmark as a Flyte factory. The three measured corpora are sources published by their own
factories; every box below them is a cached task whose output is a versioned artifact partitioned by release
(and by approach, for the per-approach boxes).
:::

We trained k8s-2 three times on the same data (`rsk-k8s-2`, `-s2` and `-s3`). The seed controls
data order, LoRA initialization and RL sampling; GPU kernels are not bit-for-bit deterministic, so even the same
seed would not reproduce a model exactly. The zero-shot model is scored once. The text quotes means over the
three trainings and states a ranking only where it holds on all three. The tables generated from the k8s-2
analysis show seed 1 with its bootstrap interval unless they say otherwise, and the leaderboard adds the mean and
range over the three seeds; the tables added in the re-analysis show three-training means. Seed 1 is the best or
tied-best test seed for 6 of the 11 trained read-outs, and on unseen it is the worst seed for the gate and for
decoded RL; @sec:res-seeds reports all three. @App:runs lists every cluster run.

The analyses after the leaderboard re-read what the trainings stored: each approach's request for every pod and
each model's per-pod distributions, at five decimals. They re-price, re-decode and re-tune without retraining any
language model, in small read-only tasks on the same cluster.

<!-- file: sections/results.tex -->
# Results {#sec:results}

\input{generated/num_pairs}
\input{generated/num_cf}

We report Job pods first, because they are the plain Kubernetes case, with no orchestrator to absorb mistakes.
Flyte pods follow, and so does the comparison between the two. Numbers are mean per-pod regret in percent against
the cheapest request on Job pods, averaged over the three trainings, with 95% intervals clustered by task, unless
noted. Numbers from the k8s-2 tables use the four-attempt scorer and the later analyses the six-attempt scorer
(@sec:cost).

## Leaderboard {#sec:res-lead}

@Tab:leaderboard,fig:tradeoff give the main results. On familiar programs at new sizes, the trees pooled
with the decision model have the lowest mean regret, {{mTestPoolDec|11.9}}% over three trainings ({{rTestPoolDec|11.7}}%
{{ciTestPoolDec|[10.8, 12.7]}} on seed 1). No approach is best, however, by the standard we hold a claim to: the lowest
mean under random reweightings of families and of first runs, with a probability of at least 0.8, and a lead
that holds with intervals clustered by family (@tab:rank). Clustered by family, the pooled decision model cannot be
separated from RL read by argmax ({{mTestRLArg|13.4}}%; difference +1.5 points [$-1.7$, +5.1], sign-flip $p = 0.38$) or
from the trees pooled with the RL model and read by argmax ({{mTestPoolRLArg|14.0}}%; +2.2 [$-0.5$, +4.5], $p = 0.12$), and
all three are in the top three under every reweighting. It is separated by family from the gate
({{mTestGate|15.0}}%; +3.2 [+0.7, +5.5]), the trees alone ({{mTestTrees|16.8}}%), the decision model alone
({{mTestDec|18.9}}%) and the rules ({{mTestSized|44.5}}% for rules-sized, {{mTestRules|49.2}}% for rules). The zero-shot model is
at {{rTestZS|58.5}}% on its 130-pod sample, where rules-sized is at {{zsTestSized|34.0}}% (@sec:res-zs). A static request
costs about twice the cheapest one. In total dollars the order is different (@sec:res-sens): the pooled RL model
read by argmax spends 17.8% more than the cheapest requests, the gate 23.0%, and the pooled decision model, the
leader in mean regret, 31.1%.

On the seven held-out families the order changes, and no approach is best. Rules-sized goes from
{{mTestSized|44.5}}% on familiar code to {{mUnseenSized|42.7}}% and the rules from {{mTestRules|49.2}}% to {{mUnseenRules|53.3}}%, while every
trained approach loses ground. The gate has the lowest three-training mean, {{mUnseenGate|41.1}}%, equal to the decoded
RL model it routes these pods to, and rules-sized is 1.6 points behind it. On seed 1 the two are level
({{rUnseenSized|42.7}}% and {{rUnseenGate|42.8}}%); on seeds 2 and 3 the gate is ahead by 1.4 and 4.1 points (six-attempt
scorer). The gate's rank interval clustered by family is 1--4, and under random reweightings of the seven families
it has the lowest regret 38% of the time, rules-sized 49%. By an exact sign-flip test across the families, only the
static request ($p = 1/64$) and, marginally, the trees pooled with RL ($p = 0.047$) are worse than the gate. The
read-outs validation chose for the other trained models are further behind on average: RL read by argmax reaches
{{mUnseenRLArg|49.0}}%, the decision model {{mUnseenDec|53.6}}%, the pooled decision model {{mUnseenPoolDec|59.9}}%, and the trees
{{mUnseenTrees|73.8}}%. The zero-shot model is at {{rUnseenZS|45.8}}% on its smaller sample. Clustered by family, the intervals on
this split are wide: on seed 1 rules-sized spans {{ciFamUnseenSized|[27.8, 60.4]}} and RL read by argmax
{{ciFamUnseenRLArg|[22.0, 83.5]}}. In total dollars on this split, the trees (86.9%) and the pooled decision model (88.1%)
spend least. Which of the rule and the trained approaches does better on new code depends on the read-out, the
cost model's constants and the simulator itself (@sec:res-decode,sec:res-lofo,sec:res-robust,sec:sim2real).

::: table [tbp] {#tab:leaderboard}
```latex
\centering\small
```
Mean per-pod regret (%) on Job pods for seed 1, with 95% intervals clustered by task, and for the unseen split also
by family; regret on Flyte pods; dollar regret on Job pods; and the mean and range of Job regret over three
trainings. Each trained model is shown with the read-out validation chose (@tab:readouts). Bold marks the
approaches whose paired difference from the column's best includes zero; on the unseen split that difference is
clustered by task, not by family. By an exact sign-flip test across the seven families, every approach but the
static request and the pooled RL model is level with the best on unseen (@tab:rank). Each split has 5,095 Job pods for test
and 6,416 for unseen. Four-attempt scorer (@sec:cost). $^\dagger$Zero-shot is scored on a sample of 130 test and 150
unseen Job pods (@tab:zs) and is not compared for bold.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_leaderboard}}
```
:::

::: table [tbp] {#tab:rank}
```latex
\centering\small
```
How firmly each approach ranks, Job pods, three-training means, six-attempt scorer. $P_1$: the probability of the
lowest mean regret under the task bootstrap ("task") and under Dirichlet(1) reweightings of the families ("Dir");
$P_3$: of a place in the top three under the same reweightings. Rank: the 95% rank interval under the family
bootstrap. "vs best": the paired difference from the column's lowest mean, clustered by program on test and by
family on unseen, and the exact sign-flip $p$ across families.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_o5_rank}}
```
:::

::: figure [tbp] {#fig:tradeoff}
```latex
\centering
\includegraphics[width=\linewidth]{figures/fig_tradeoff.pdf}
```
Regret on familiar families against regret on held-out families, Job pods, seed 1 (log scales). Gray:
static request, rules and zero-shot (hollow: scored on a sample). Blue: trees. Orange: language models. Green:
pools and the gate. No approach is in the lower left: the approaches that lead on familiar code fall behind a
sized rule on new code, or at best draw level with it.
:::

The gate is the only trained approach near the top on both splits. On seed 1 it costs
{{diffTestGatePoolRLArg|+0.9}} points on familiar code {{diffTestGatePoolRLArgCI|[+0.6, +1.3]}} against its familiar-code member and
saves {{diffUnseenGatePoolRLArg|-41.4}} points on new code {{diffUnseenGatePoolRLArgCI|[-45.2, -37.6]}}, where it is level with rules-sized
({{diffUnseenSizedGate|-0.1}} points {{diffUnseenSizedGateCI|[-1.6, +1.3]}}). Its members were chosen with the same held-out families in
view, and its number on new code depends on where the RL model's temperature was fitted (@sec:res-gate).

## Decoding by expected cost, and what RL adds {#sec:res-decode}

The decoded read-outs of @sec:methods choose by hit rate or by a fixed memory matrix, not by the benchmark's
cost. Read out by expected cost instead (@sec:methods), every model's stored distributions give lower regret
(@tab:decode, six-attempt scorer). Validation selects this read-out over the per-axis ones for every model on every
training, and ranks the read-outs as test does. On familiar code the decision model goes from 17.9--20.3% to
9.0--10.1%, the trees from 16.8% to 7.2%, and the trees pooled with the decision model from 11.7--12.0% to
6.4--7.2%.

Decoded this way, the supervised decision model is below RL read by argmax on every training, by 3.1--4.6
points with task-clustered intervals that exclude zero, and below RL decoded the same way by 3.1--3.7 points. The
RL stage's gain over the supervised model on familiar code is therefore an artifact of the read-out: RL learned
part of what a cost-aware read-out does, and the supervised model read that way does better. On held-out families
the two are level (RL 0.3--2.1 points behind). We keep RL as a baseline; it is not an improvement in the model, and
fine-tuning toward the cost does not help either. Starting from the same supervised model, with RL's prompts and
steps, we trained two alternatives (@tab:costtrain). Cross-entropy to the cheapest request is worse at every
read-out (27.3% by argmax, 16.8% by expected cost on familiar code). Minimizing the exact expected cost over the
full request space, with no sampling, reproduces RL: by argmax it is 1.3--1.8 points behind RL, and decoded by
expected cost it beats RL by 1.0--3.4. Capping the cost ratio at 20 makes no difference, and weighting rows by
their dollar cost gives the steadiest expected-cost read-out. None of them beats the supervised model it started
from once both are read by expected cost: on familiar code the order is the supervised model (9.0--10.1%), exact
expected cost (10.2--12.2%), RL (12.3--13.8%) and the cheapest-request target (16.8%), on all three trainings, and
on held-out families they are level. Sampled RL is therefore not part of the method; cost-sensitivity belongs in
the read-out.

Two other heads test where the remaining gains are (seed 1, Job pods, six-attempt scorer). A mixture-density
head, a four-component log-normal per axis decoded by exact expected cost, is the best calibrated of any model on
held-out families (its central 80% interval covers the label for 51--77% of pods) but decodes to 34.2% on familiar
code and 70.7% on held-out families: wide distributions cost money under an expected-cost read-out, so calibration
alone is not enough, and one epoch left its loss still falling. A residual on the rule does better. The trees,
fitted to the log-ratio of the need to the rules-sized request and shrunk toward the rule by the kNN novelty
signal with a strength chosen on leave-family-out folds (never on the held-out families), reach 6.9% on familiar
code, the lowest of any approach, and 32.2% on held-out families, level with the supervised model read by expected
cost (32.1%) and 11.4 points below rules-sized; the family-clustered interval of that difference, $-24.0$ to
$+2.9$, still includes zero, and under the recalibrated scorer it is 1.9 points behind the supervised model. The
trees that predict the need directly and are read by expected cost reach 60.1% there, so predicting a correction to
the size-scaled history peak, not the need, is what transfers. The same residual on the decision model is the only
read-out whose family-clustered interval against rules-sized lies below zero ($-8.8$, [$-17.4$, $-0.1$]), at 15.6%
on familiar code.

The training-data comparison of @sec:res-training also depends on the read-out. A Job-only model trained on all
18,053 training Job rows, matched in rows to the model trained on both pod types, is level with it on Job pods
(test $-0.1$ / $+0.1$ / $-1.7$, held-out families $-3.8$ / $+0.5$ / $-1.1$ points; the family-clustered interval
excludes zero on one training) and 3.5--4.8 points behind on Flyte pods. Read by expected cost, the 8--12-point
held-out advantage of the model trained on both pod types becomes $-3.4$ / $+2.5$ / $+1.6$. The Flyte twin helps
Flyte pods, not Jobs.

::: table [tbp] {#tab:costtrain}
```latex
\centering\small
```
Fine-tuning the supervised decision model toward the cost (seed 1 / 2 / 3; the cheapest-request target seed 1
only, not within 2 points of the leader). Job regret (%), six-attempt scorer; every model starts from the same
supervised checkpoint and uses RL's 6,000 prompts and step count.
```latex
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llll@{}}
\toprule
training after the supervised stage & read-out & test & unseen \\
\midrule
none (supervised) & expected cost & \textbf{9.2 / 9.0 / 10.1} & 32.1 / 29.0 / 29.9 \\
RL (sampled, K = 16) & argmax & 13.5 / 13.6 / 13.1 & 50.9 / 51.5 / 45.5 \\
 & expected cost & 12.3 / 12.3 / 13.8 & 32.4 / 30.2 / 31.9 \\
cross-entropy to the cheapest request & argmax & 27.3 & 66.4 \\
 & expected cost & 16.8 & 36.2 \\
exact expected cost, ratio capped at 20 & argmax & 14.8 / 15.2 / 14.9 & --- \\
 & expected cost & 10.4 / 10.3 / 12.2 & 31.1 / 29.2 / 30.3 \\
exact expected cost, uncapped & argmax & 14.7 / 15.4 / 14.9 & --- \\
 & expected cost & 10.4 / 10.4 / 12.2 & 31.0 / 29.1 / 30.3 \\
exact expected cost, dollar-weighted & argmax & 17.5 / 17.8 / 16.6 & --- \\
 & expected cost & 10.2 / 10.2 / 10.4 & 30.7 / 31.1 / 30.0 \\
\bottomrule
\end{tabular}}
```
:::

Two caveats limit the read-out. The first is how it prices outcomes. Pricing each label cell by a synthetic pod
instead of the validation pods gives the decision model 14.5--15.6%, level with RL read by argmax or just above it,
and per-axis cost matrices give 17.1--18.2%. The result rests on pricing the joint request by the cost model's
empirical behaviour per label cell, with the axes taken as independent, which they are not for a CPU task's memory
and CPU. The second is when it was built: after the unseen results of every other read-out had been seen. On
held-out families it puts the decision model at 29.0--32.1%, 11--15 points below rules-sized (the
family-clustered interval excludes zero on two trainings and touches it on the third) and 10--13 points below the
gate. That is the largest gain on new code in this paper, and the result most exposed to adaptive analysis
(@sec:limitations). Retraining the decision model with each of the other 26 families held out
(@sec:res-lofo) does not confirm it: there the gain is 9.5 points, not significant.

The calibration of the distributions behind these read-outs is in @tab:calib. On familiar code the decision
model is calibrated (expected calibration error at most 3% on each axis); the RL model at its temperature bound is
not on CPU (31%), because RL moved CPU probability below the label, toward the cheapest request. On held-out
families every model is overconfident on memory: its central 80% interval covers the label for only 45--56% of
pods.

::: table [tbp] {#tab:decode}
```latex
\centering\small
```
Read-outs of the stored distributions, Job regret (%) on each of the three trainings (seed 1 / 2 / 3), six-attempt
scorer. "Decoded": the k8s-2 read-out of @sec:methods. "Expected cost": the read-out of @sec:res-decode; "synthetic
pricing" prices every label cell by a synthetic pod; "per axis" decodes each axis by its own cost matrix.
```latex
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llll@{}}
\toprule
model & read-out & test & unseen \\
\midrule
decision & decoded (k8s-2) & 17.9 / 18.6 / 20.3 & 52.3 / 48.3 / 61.0 \\
 & expected cost & \textbf{9.2 / 9.0 / 10.1} & \textbf{32.1 / 29.0 / 29.9} \\
 & expected cost, synthetic pricing & 14.5 / 14.6 / 15.6 & 35.3 / 31.6 / 32.3 \\
 & per-axis cost & 17.3 / 17.1 / 18.2 & 39.3 / 36.5 / 37.3 \\
\midrule
RL & argmax (k8s-2) & 13.5 / 13.6 / 13.1 & 50.9 / 51.5 / 45.5 \\
 & expected cost & 12.3 / 12.3 / 13.8 & 32.4 / 30.2 / 31.9 \\
\midrule
pool $\times$ decision & decoded (k8s-2) & 11.7 / 11.9 / 12.0 & 61.0 / 56.3 / 62.5 \\
 & expected cost & 6.6 / 6.4 / 7.2 & 28.8 / 30.7 / 31.4 \\
\midrule
trees & decoded (k8s-2) & 16.8 & 73.8 \\
 & expected cost & 7.2 & 60.1 \\
\midrule
gate & as in \cref{tab:leaderboard} & 13.4 / 13.3 / 18.4 & 43.6 / 42.1 / 39.4 \\
rules-sized & --- & 44.6 & 43.5 \\
\bottomrule
\end{tabular}}
```
:::

## Every family held out in turn {#sec:res-lofo}

Seven held-out families leave the unseen split with few degrees of freedom. The trees and the rules need no GPU to
retrain, so we held out each of the 33 families in turn. For each, the trees and the rules are refitted on the
other 32, and every choice an approach makes (its tuned settings, read-out, gate threshold, history router, and
which approach to deploy) is re-made by an inner cross-validation, grouped by family, that never sees the held-out
family (@tab:lofo, six-attempt scorer). For the approaches it covers, this is the paper's primary test of
generalization; the seven unseen families remain the case where the language models can be compared.

Rules-sized has a mean regret of 48.6% [21.0, 76.2] over the 33 held-out families (median 26.8%), against 83.6%
[39.0, 128.2] for the trees (median 39.9%). It is better on 20 of the 33 families, and the paired difference,
$-35.0$ points [$-64.0$, $-5.9$], is significant by an exact sign-flip test across families ($p = 0.004$). This
agrees with the seven-family result, where the same comparison ($-36.1$ points under the paper's protocol) cannot be
separated from zero ($p = 0.25$, four of seven families), and makes it significant. The difference sits in a tail:
the trees lose heavily on a few families (`python_threadpool` 380% against 53%, `recsys_train` 350% against 45%,
`tfidf_text` 225% against 96%, `pyarrow_csv` 153% against 32%) and win by small margins on twelve, so the median
paired difference is only 7.8 points. One family, `cpu:io_bound`, costs every approach 450--575%; without it the
family means are 36.0% for rules-sized and 68.2% for the trees. @Tab:lofofam gives every family.

The seven unseen families are a typical draw, not a hard one. Under the paper's protocol the trees' family mean is
81.8% on the seven and 77.9% on the 26 training families held out the same way, and on those 26 the trees' regret
goes from 16.8% with the family in training to a family mean of 77.7% without it. The familiar-code leaderboard is a
within-family result.

Selection is where a learned approach loses. Choosing on validation, which holds familiar families only, picks the
trees in 32 of 33 folds, and the approach it deploys then loses 29.9 points to rules-sized on the held-out family.
Chosen by leave-family-out instead, a gate between the trees and rules-sized, and a router that sends runs with
history to rules-sized, both collapse onto rules-sized ($-0.4$ points [$-1.5$, +0.7]), because the kNN signal
sends every pod of 27 of the 33 held-out families to the robust arm (@sec:res-gate). The decision models, pools and
language-model gates could be held out only on the seven unseen families, since holding them out family by family
needs a GPU training per fold.

The language models can be put through the same test by retraining them. We trained the decision model five
more times, each time without one fifth of the 26 training families, with the k8s-2 recipe and no RL; with the
k8s-2 model holding out the seven unseen families, every one of the 33 families is held out exactly once, and every
read-out, pool weight, gate and router is chosen by leave-family-out among the families left in training. Read by
expected cost, the decision model averages 39.4% over the 33 families [20.5, 58.3] against 48.8% for rules-sized,
$-9.4$ points [$-21.9$, $+3.1$] (sign-flip $p = 0.14$, ahead on 18 of 33). On the 26 families that the expected-cost
read-out was not designed on, the difference is $-9.5$ [$-25.3$, $+6.3$] ($p = 0.25$, ahead on 13 of 26, median
$-2.0$), and $-0.5$ [$-17.4$, $+16.5$] under the recalibrated scorer. Its lead comes from the memory corpus (all ten
families, by about 26 points); on CPU families it loses the median family by 16.6 points, and it wins no GPU
family; `cpu:io_bound` alone is 60% of the gap. Read the paper's way, the decision model is 20.4 points worse than
rules-sized over the 33 families ($p = 0.017$), which the seven-family test understated. The pool, the gate and the
history router, now with language-model members, average 40.8%, 41.7% and 41.6%; the pool alone is separable from
rules-sized ($-8.0$, $p = 0.047$), and none of these gains survives the recalibrated scorer (best $-2.4$,
$p = 0.65$). The kNN gate still separates held-out families almost perfectly (AUROC above 0.99), so on new code it
always hands over to its outer member.

::: table [tbp] {#tab:lofo}
```latex
\centering\small
```
Each of the 33 families held out in turn, Job pods, regret (%), six-attempt scorer. Trees and rules are refitted
without the family, and every choice is re-made by an inner family-grouped cross-validation. Family mean: the mean
over the 33 families' own means, with a $t_{32}$ interval. The last two columns split the family mean into the
seven unseen families and the 26 training families.
```latex
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lrrrrr@{}}
\toprule
approach & family mean & median & IQR & 7 unseen & 26 training \\
\midrule
static & 108.7\,{\scriptsize[86.1, 131.3]} & 125.5 & 43.8--153.3 & 128.8 & 103.3 \\
rules & 53.3\,{\scriptsize[23.1, 83.5]} & 32.3 & 20.2--53.0 & 54.7 & 52.9 \\
rules-sized & \textbf{48.6}\,{\scriptsize[21.0, 76.2]} & \textbf{26.8} & 17.9--46.3 & 45.6 & 49.4 \\
trees & 83.6\,{\scriptsize[39.0, 128.2]} & 39.9 & 15.5--86.8 & 105.5 & 77.7 \\
trees, argmax & 103.6\,{\scriptsize[56.9, 150.3]} & 57.8 & 32.3--108.0 & 155.5 & 89.6 \\
gate (trees, else rules-sized) & 49.0\,{\scriptsize[21.5, 76.6]} & 27.4 & 19.9--46.1 & 45.6 & 50.0 \\
router (rules-sized with history, trees otherwise) & 71.1\,{\scriptsize[37.0, 105.2]} & 32.3 & 20.6--83.7 & 92.6 & 65.3 \\
approach chosen by leave-family-out & 49.0\,{\scriptsize[21.5, 76.6]} & 27.4 & 19.9--46.1 & 45.6 & 49.9 \\
\midrule
rules-sized $-$ trees, paired & $-35.0$\,{\scriptsize[$-64.0$, $-5.9$]} & \multicolumn{4}{l}{better on 20 of 33 families; sign-flip $p = 0.004$} \\
\bottomrule
\end{tabular}}
```
:::

## A private holdout {#sec:res-private}

The unseen split has been scored since the first release, and the gate, the expected-cost read-out, the residual on
the rule and rules-sized itself were all designed after its results were seen. To test them on code nothing in the
project had seen, we wrote a pre-registration before generating any data: the question, the approaches (frozen),
the metric, the tests and the decision rules, with a single look. The primary question was whether the residual
trees of @sec:res-decode (novelty quantile 0.9, shrinkage 0.3, as fixed on leave-family-out folds) beat rules-sized;
they win only if the family-clustered 95% interval of the paired difference lies below zero and an exact sign-flip
test across families gives $p < 0.05$.

We then wrote generators for seven new CPU-node families and committed them before measuring anything. Each uses
libraries and identifiers that training already contains (pyarrow, polars, sqlite3, SciPy sparse matrices,
`multiprocessing`, zlib and bz2, NumPy and SciPy FFTs), but its memory or CPU is set by a mechanism no training
family has: filter and projection pushdown in a dataset scan, the build side of a join, where a SQLite database is
stored, the fill-in of a sparse Gram matrix, shared memory against pickled chunks in a process pool, backpressure
in a compression pipeline, and FFT padding. Each family has 250 tasks run at two input sizes, with RightSizeCPU's
harness and k8s-2's labels, stagings and histories: 3,462 runs measured (38 SQLite runs failed and are dropped, as in
k8s-2), 6,924 pods. The rows were published only to private artifacts, and a sealed in-cluster scorer returned
aggregates; no per-pod row left the cluster. The frozen trees were refitted from the same data and code, which
reproduces the stored picks exactly on k8s-2 test pods, and the language models were re-run from their weights, with
argmax agreeing with the stored distributions on 98.5--99.3% of pods. Seeds 2 and 3 were not scored.

The residual trees beat rules-sized on all seven families (@tab:private): 12.6% against 24.6% on Job pods, a
difference of $-11.9$ points [$-15.6$, $-8.1$] (sign-flip $p = 2/128 = 0.016$), so the pre-registered rule for a win
fired. The difference holds on Flyte pods ($-9.5$, $p = 0.016$) and on first runs ($-15.3$, $p = 0.016$), and in total
dollars (13.4% against 21.8%), with first attempts failing on 0.03% of Job pods against 1.3%. Under the scorer
recalibrated in real pods (@sec:sim2real) it is about half as large, $-6.6$ [$-11.1$, $-1.6$] ($p = 0.047$), and one
family, `stream_compress`, reverses.

Two secondary results qualify it. First, the trees that predict the need directly, read by expected cost, are level
with the residual trees here ($+0.2$ [$-2.5$, $+3.0$]), and the pool of the trees with the decision model read the
same way is close behind (14.3%); on the reused unseen families the same direct trees were 28 points worse
(@sec:res-decode). What transfers to these families is the expected-cost read-out of a tree distribution; the
residual is what makes it robust across both sets. The new families are also kinder to the rules than the reused
ones (rules-sized 24.6% against 43.5%). Second, every read-out that validation chose before the expected-cost
read-out existed is far behind: RL read by argmax (82.6%), the gate (68.4%), which sends every private pod to RL
because its detector flags all of them as new, and the trees' stored read-out (79.3%) fail the first attempt on
22--27% of Job pods. The decision model read by expected cost is level with the rule (24.5%, $p = 1.0$).

::: table [tbp] {#tab:private}
```latex
\centering\small
```
The private holdout: seven new families, 3,462 Job pods, one look, six-attempt scorer. Regret (%) under the default
and the recalibrated scorer, dollar regret and first-attempt failures on Job pods, and the paired difference from
rules-sized with its family-clustered 95% interval and exact sign-flip $p$ (two-sided, seven families). All
approaches frozen; language models seed 1.
```latex
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lrrrrl@{}}
\toprule
approach & regret & recalibrated & \$ regret & 1st fail (\%) & vs rules-sized \\
\midrule
residual on the rule (trees) & \textbf{12.6} & 16.8 & \textbf{13.4} & 0.0 & $-11.9$\,{\scriptsize[$-15.6$, $-8.1$]}, $p = 0.016$ \\
trees, expected cost & 12.9 & \textbf{16.3} & 14.9 & 0.0 & $-11.7$\,{\scriptsize[$-16.3$, $-5.9$]}, $p = 0.031$ \\
pool $\times$ decision, expected cost & 14.3 & 18.4 & 14.5 & 0.0 & $-10.3$\,{\scriptsize[$-16.1$, $-3.0$]}, $p = 0.062$ \\
rules & 22.9 & 22.2 & 21.0 & 0.8 & $-1.7$\,{\scriptsize[$-4.6$, $+0.6$]}, $p = 0.34$ \\
decision, expected cost & 24.5 & 28.6 & 20.4 & 0.2 & $-0.0$\,{\scriptsize[$-13.6$, $+22.7$]}, $p = 1.0$ \\
rules-sized & 24.6 & 23.4 & 21.8 & 1.3 & --- \\
gate & 68.4 & 71.9 & 52.1 & 22.5 & $+43.9$\,{\scriptsize[$+6.7$, $+101.7$]}, $p = 0.13$ \\
static & 77.7 & 127.6 & 128.3 & 0.8 & $+53.1$\,{\scriptsize[$+25.0$, $+82.3$]}, $p = 0.016$ \\
trees (stored read-out) & 79.3 & 76.2 & 62.8 & 26.8 & $+54.8$\,{\scriptsize[$+16.9$, $+101.1$]}, $p = 0.031$ \\
RL, argmax & 82.6 & 78.6 & 59.0 & 27.3 & $+58.0$\,{\scriptsize[$+8.8$, $+131.8$]}, $p = 0.13$ \\
\midrule
\multicolumn{6}{@{}l}{per family, residual / rules-sized: \code{arrow\_scan} 22.9 / 40.3, \code{fft\_filter} 0.0 / 10.2, \code{polars\_join} 9.4 / 16.1, \code{shm\_reduce} 16.3 / 27.8,} \\
\multicolumn{6}{@{}l}{\code{sparse\_cooccur} 3.4 / 21.1, \code{sqlite\_query} 13.3 / 30.0, \code{stream\_compress} 23.1 / 26.9} \\
\bottomrule
\end{tabular}}
```
:::

## More families: the k8s-3 addendum {#sec:res-k8s3}

Every held-out result so far rests on models trained on 26 families. To ask whether more families help, we kept
k8s-2 unchanged and added 33 new families, chosen over four rounds of design review for mechanisms no k8s-2 family
has: agentic workflows (a growing context, tool fan-out, sandboxed subprocesses, a memory store, an evaluation
harness, local inference, a synthetic-data pipeline), reinforcement learning (a replay buffer, PPO rollouts, MCTS
self-play, evolution strategies), and data and systems code (histogram boosting in XGBoost and LightGBM, glibc malloc
arenas, fork copy-on-write, BLAS thread oversubscription, one-hot expansion, record linkage, MinHash deduplication,
XML parsing, partitioned writes, sequence alignment, $k$-mer counting, hash pipelines, per-series fits, Monte Carlo
risk, $k$-d tree pair counts). Six run on one GPU: GRPO on a small language model, league self-play snapshots,
allocator fragmentation, diffusion inference, GNN neighbour sampling and XGBoost on CUDA. Task, function and file names
are neutral, never the family's. Many of these programs start workers, so the harness labels memory from the whole
process tree: the need is the larger of `ru_maxrss` and the tree's anonymous and shared proportional set size plus its
largest file-backed resident set. Each family has 150 tasks run at two disjoint input sizes; 9,795 of 9,900 runs were
measured. One faulty L40S node lost 21 shards, so the largest GPU runs are missing. Measured twice, 98.8% of 326 runs
land in the same memory cell, and 550 k8s-2 runs re-measured with the new harness keep their stored cell on 98.4%
(`ru_maxrss`), with one exception: k8s-2's process-pool labels are too small (a median $0.81$ $\log_2$ units under the
tree label), so its process-pool training rows are left out of every k8s-3 model.

The protocol was pre-registered after a pilot and before the full measurement. The new families are split into three
folds; each fold's models train on k8s-2's training rows and the other two folds' new-family training rows, and are
scored on the families the fold holds out, so every new family is scored by models that never saw it. The decision
model keeps k8s-2's recipe and its row budget per source and platform, drawn evenly over families, so it sees more
families, not more rows. The k8s-2 models are scored on the same pods. Three tests on the 27 CPU-node families were
fixed in order, each counted only if the previous ones held: whether the residual trees still beat rules-sized, and
whether the k8s-3 trees and the k8s-3 decision model, both read out by expected cost, beat their k8s-2 counterparts.

All three hold (@tab:k8s3): the residual beats the rule by $61.1$ points [$-83.8$, $-39.6$], and training on the new
families lowers the trees' regret by $27.9$ points [$-41.4$, $-16.1$] (24 of 27 families) and the decision model's by
$10.6$ [$-19.6$, $-4.0$] ($p = 0.001$, 22 of 27). Each keeps its sign and its significance under the recalibrated
scorer and under the `ru_maxrss` label. On the six GPU families all three differences are within two points of zero
and none is distinguishable from it.

Four results qualify this. First, the residual trees gain nothing from the new families: the k8s-3 and k8s-2 residual
trees are level ($+0.8$ [$-3.5$, $+6.6$]), and the k8s-2 residual already beats the rule by 63 points on these
families. What more families improve is the models that predict the need directly. Second, the gain comes from the
families, not from rows: trees subsampled to k8s-2's row count are level with the full k8s-3 trees ($-0.3$), and on
random subsets of 0, 6, 12 and 22 new training families the trees' regret on held-out CPU families falls from 29.2% to
15.7%, still falling at 22 ($-0.58$ points per family [$-1.11$, $-0.19$]). Third, the new families cost something on
the old ones: on k8s-2's test pods every trained k8s-3 model is about one point worse, and on k8s-2's seven unseen families the
k8s-3 trees read by expected cost double their regret (60.1% to 122.1%) while the decision model improves (32.1% to
29.7%). Fourth, the new families are harder for the scaling rule than H-2's (rules-sized 67.8% here, 24.6% there), so
the size of the residual's lead says as much about the rule as about the trees. H-2's sealed families, which the
pre-registration allows one more look at with these models, have not been scored with them.

::: table [tbp] {#tab:k8s3}
```latex
\centering\small
```
The k8s-3 addendum. Top: the pre-registered ordered tests and two secondary contrasts on the 27 CPU-node new
families, each scored by the fold that held it out (Job pods, six-attempt scorer): paired difference in regret
(points) with its family-clustered 95% interval and exact sign-flip $p$, under the default scorer, the recalibrated
scorer and the `ru_maxrss` label. Bottom: regret (%) on Job pods for k8s-3 and k8s-2 models on all 33 new held-out
families (9,757 pods), k8s-2 test (15,285) and k8s-2 unseen (19,248); k8s-3 rows pooled over the three folds. The
k8s-2 trees are refitted on k8s-2's rows with the k8s-3 features, as pre-registered (the stored trees score 24.8,
expected cost, and 15.5, residual, on the new families). Language models seed 1.
```latex
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llll@{}}
\toprule
contrast & default & recalibrated & \code{ru\_maxrss} label \\
\midrule
Q-A: residual (k8s-3) $-$ rules-sized & $-61.1$\,{\scriptsize[$-83.8$, $-39.6$]}, $p < 10^{-4}$ & $-50.6$\,{\scriptsize[$-71.9$, $-30.6$]}, $p < 10^{-4}$ & $-49.7$\,{\scriptsize[$-72.9$, $-28.8$]}, $p < 10^{-4}$ \\
Q-B: trees exp.\ cost, k8s-3 $-$ k8s-2 & $-27.9$\,{\scriptsize[$-41.4$, $-16.1$]}, $p < 10^{-4}$ & $-28.4$\,{\scriptsize[$-41.5$, $-16.6$]}, $p < 10^{-4}$ & $-24.2$\,{\scriptsize[$-38.1$, $-12.1$]}, $p = 0.0001$ \\
Q-C: decision exp.\ cost, k8s-3 $-$ k8s-2 & $-10.6$\,{\scriptsize[$-19.6$, $-4.0$]}, $p = 0.001$ & $-9.7$\,{\scriptsize[$-18.7$, $-2.9$]}, $p = 0.007$ & $-8.8$\,{\scriptsize[$-17.8$, $-2.6$]}, $p = 0.006$ \\
residual, k8s-3 $-$ k8s-2 & $+0.8$\,{\scriptsize[$-3.5$, $+6.6$]}, $p = 0.87$ & & \\
trees exp.\ cost, rows-matched $-$ all rows & $-0.3$\,{\scriptsize[$-1.8$, $+1.0$]}, $p = 0.69$ & & \\
\bottomrule
\end{tabular}}

\vspace{0.6em}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
 & \multicolumn{2}{c}{new, held out} & \multicolumn{2}{c}{k8s-2 test} & \multicolumn{2}{c}{k8s-2 unseen} \\
approach & k8s-3 & k8s-2 & k8s-3 & k8s-2 & k8s-3 & k8s-2 \\
\midrule
pool $\times$ decision, expected cost & \textbf{12.3} & 13.2 & 7.8 & \textbf{6.6} & 31.2 & \textbf{28.8} \\
decision, expected cost & 12.4 & 21.5 & 10.5 & 9.2 & 29.7 & 32.1 \\
trees, expected cost & 14.7 & 37.9 & 8.3 & 7.3 & 122.1 & 60.1 \\
residual on the rule (trees) & 17.1 & 16.4 & 7.8 & 7.1 & 32.3 & 32.3 \\
rules & 27.4 & 29.2 & 47.9 & 49.3 & 51.6 & 54.1 \\
rules-sized & 67.8 & 67.8 & 44.6 & 44.6 & 43.5 & 43.5 \\
static & 85.0 & 86.6 & 91.7 & 98.0 & 115.9 & 121.9 \\
\bottomrule
\end{tabular}
```
:::

## Seen code, new programs and new families {#sec:res-code}

Most familiar-family test tasks are programs the models have seen. {{codeSeenShare|81}}% of test Job pods run code
identical to a training task's (90% of RightSizeMem, 97% of RightSizeCPU and 40% of RightSizeGPU pods), and differ
only in input sizes and history. @Tab:code splits the test split in two. The halves differ in composition as well as in novelty: new programs are mostly one-literal variants, and
mostly GPU (@sec:dataset), so the contrast is partly a contrast between corpora; the rules, which do not read the
code, go from {{seenRules|52.0}}% to {{novelRules|36.7}}%. On the {{codeNovelN|960}} pods with new programs, regret rises for every trained approach. The decision model
goes from {{seenDec|14.0}}% to {{novelDec|34.3}}%. The trees pooled with the RL model and read by argmax barely move
({{seenPoolRLArg|12.4}}% to {{novelPoolRLArg|13.2}}%), and the gate goes from {{seenGate|12.6}}% to {{novelGate|16.8}}%. The held-out families
are the larger step: on new programs from familiar families every trained approach stays within 13--35% of the
cheapest request, while every trained approach is at about 43% or worse on the new families. Rules-sized reads only sizes and the pod spec, so it is the same on both halves.
By corpus (@tab:seencorpus, three-training means), the pooled decision model goes from 11.4% on seen code to
19.8% on new programs in RightSizeMem and from 9.0% to 19.5% in RightSizeGPU, and stays at 9.0% on RightSizeCPU's
48 new-program pods: the seen-against-new contrast is mostly a GPU contrast.

#### Is the familiar leaderboard memorization?
A `code-lookup` baseline copies the request of the training run with the same code that is nearest in input
size, scales its memory by input size through the platform's accounting with a margin chosen on validation, and
falls back to rules-sized when no training run shares the code. 81% of test Job pods have such a match, and no
unseen pod does. On seen code it scores 28.4% [25.1, 31.9] clustered by program, and 20.7% when it defers to
rules-sized wherever the pod has history. Every trained leader is 5--18 points ahead of both, with program-clustered
intervals that exclude zero (@tab:lookup), so copying does not explain the familiar leaderboard as a whole. It does
on RightSizeCPU. There, a lookup that copies the training run's cheapest CPU cell scores 8.2% [5.6, 11.0] on the
1,586 seen-code pods, level with the pooled decision model ($-0.8$ points [$-3.7$, +2.2]) and RL read by argmax
(+1.3 [$-1.5$, +4.3]) and 3--5 points better than the trees, the decision model alone, the pooled RL model and the
gate. On RightSizeCPU's familiar code, the leaderboard measures memorization plus size scaling; its new-program
column, 48 pods, is too small to stand in for it. Elsewhere this is one crude memorizer, and a per-program size
regression could close more of the gap, so the converse, that the models do not memorize, is not shown either.

Intervals on test clustered by program (1,107 programs) are about 1.3 times as wide as those clustered by task,
and those clustered by the 26 families about 2.6 times (@tab:clusters).

::: table [tbp] {#tab:lookup}
```latex
\centering\small
```
The `code-lookup` baseline on the 4,135 test Job pods with seen code, three-training means, six-attempt scorer.
Differences are the baseline's regret minus the approach's, in points, with intervals clustered by program.
```latex
\begin{tabular}{@{}lrrr@{}}
\toprule
approach & regret & code-lookup $-$ approach & code-lookup with history $-$ approach \\
\midrule
trees & 15.7 & +12.7\,{\scriptsize[+9.7, +16.0]} & +5.0\,{\scriptsize[+2.7, +7.4]} \\
decision & 15.4 & +13.0\,{\scriptsize[+10.3, +15.8]} & +5.3\,{\scriptsize[+3.3, +7.4]} \\
RL, argmax & 11.3 & +17.1\,{\scriptsize[+14.7, +19.7]} & +9.5\,{\scriptsize[+7.5, +11.5]} \\
pool $\times$ decision & 10.2 & +18.2\,{\scriptsize[+15.3, +21.5]} & +10.5\,{\scriptsize[+8.5, +12.9]} \\
pool $\times$ RL, argmax & 14.1 & +14.3\,{\scriptsize[+11.2, +17.6]} & +6.6\,{\scriptsize[+4.0, +9.1]} \\
gate & 14.4 & +14.0\,{\scriptsize[+10.8, +17.5]} & +6.4\,{\scriptsize[+3.7, +9.0]} \\
rules-sized & 44.5 & $-16.1$\,{\scriptsize[$-23.4$, $-9.7$]} & $-23.8$\,{\scriptsize[$-30.8$, $-17.6$]} \\
\midrule
code-lookup itself & & 28.4 & 20.7 \\
\bottomrule
\end{tabular}
```
:::

::: table [tbp] {#tab:code}
```latex
\centering\small
```
Job regret (%) on test pods whose task code appears in training (seen) and on those whose code does
not (new), with the unseen families for comparison, for seed 1.
```latex
\input{generated/tab_code}
```
:::

Part of the gap between test and unseen comes from the corpus mix: GPU runs are 36% of unseen pods and 22% of
test pods. @Tab:corpus in @app:extra breaks results down by corpus. The trees' weakness on new code is
concentrated in CPU and GPU families ({{cUnseenCpuTrees|87.3}}% and {{cUnseenGpuTrees|103.3}}%), and rules-sized is strongest on the
held-out CPU families ({{cUnseenCpuSized|24.5}}%).

## Does a model need to see Jobs? {#sec:res-training}

@Tab:training trains the trees, the decision model and the pool three ways: on both pod types, on Jobs alone,
and on Flyte tasks alone. Both pod types are derived from the same workload measurement (@sec:accounting), so
these comparisons test how well a model learns the accounting that relates them more than how platform data
transfers. On familiar programs, Flyte data does not make the models better on Jobs. A decision model trained only on Jobs
scores {{rTestDecJob|18.5}}% on Job test pods, against {{rTestDec|17.9}}% for one trained on both, a difference of
{{diffTestDecDecJob|-0.6}} points {{diffTestDecDecJobCI|[-1.9, +0.7]}}; on seed 3 the Job-only model is better. The trees and the pool
behave the same way. The reverse transfer does not work. A model trained only on Flyte tasks scores {{rTestDecFlyte|43.6}}%
on Job pods, and the pool built on it reaches {{rTestPoolDecFlyte|30.6}}% where the pool trained on both reaches
{{rTestPoolDec|11.7}}%. A model trained only on Jobs also does worse on Flyte pods ({{rFTestDecJob|25.9}}% against {{rFTestDec|16.4}}%),
by less, because a Flyte task is closer to a Job with a small fixed runtime added than the other way around. On the
unseen families the order reverses: the model trained on both pod types is ahead by {{diffUnseenDecDecJob|-8.4}} points
{{diffUnseenDecDecJobCI|[-10.5, -6.3]}}, and by 9.3 and 12.5 points on seeds 2 and 3. Both models saw the same
workloads (@sec:methods), so this is not more distinct data: the comparison is a Flyte twin of each Job row against
a second epoch of the same Job row. On familiar programs the twin adds nothing for Jobs; on new families it helps
on every seed with the paper's read-out. Read by expected cost, the gap is $-3.4$ / $+2.5$ / $+1.6$ points, and a
Job-only model trained on all training Jobs, matched in rows, is level with the model trained on both pod types on
Job pods (@sec:res-decode): the twin helps Flyte pods, not Jobs.

::: table [tbp] {#tab:training}
```latex
\centering\small
```
What the training data includes. Regret (%) on Job and Flyte pods, and the share of Job pods whose first
attempt succeeds, for seed 1.
```latex
\input{generated/tab_training}
```
:::

A model trained on both pod types treats them almost the same. The paired difference between a run's Job pod and
its Flyte pod is under two points on familiar code for every trained language model and pool (@tab:gap), and for the
RL model it is indistinguishable from zero; the trees do 3.0 points better on Jobs. On new code, the decision model and
its pool do about five points worse on Jobs than on Flyte tasks, while RL and the gate do about a point better.

#### The adapter.
The adapter of @sec:methods shifts a Flyte-trained model's memory distribution through the staging
accounting. The variant that reads the run's Flyte task cuts the Flyte-only model's Job regret from
{{rTestDecFlyte|43.6}}% to {{rTestDecAdapt|34.6}}% on seed 1, from 40.1% to 28.1% on seed 2, and from 44.2% to 34.9% on seed 3.
The variant a scheduler can deploy, which reads only the Job's prompt, does not help (44.9%, 40.2% and 43.4%),
though pooling it with Flyte-trained trees does (29.6%, 26.1% and 26.9%). On familiar code the adapter stays short
of a model that has seen Jobs (17--20%), and replacing one axis at a time with the cheapest request's cell shows
why (six-attempt scorer). Memory, the only axis the adapter shifts, still carries 5.5--8.3 points of the gap for the
variant that reads the Flyte task (about 17 for the deployable variant), and CPU and GPU, which come unadapted from
a model that never saw a Job prompt, carry another 3.5--8.1 and up to 5.9 points. On held-out families the variant
that reads the Flyte task is level with the Job-trained model ($-2.7$ to +1.7 points). Applying the accounting
closes part of the gap; the rest is on the axes the adapter does not adapt.

## Does a model read the manifest? {#sec:res-manifest}

A model could do well on Jobs by learning only that a Job's numbers run lower than a Flyte task's, because a Job
does not carry the runtime. We test this two ways.

#### Run and Job pairs.
Of the {{pairsN|3,950}} test pairs of a run's Flyte pod and its Job pod on CPU nodes, the memory label differs in
{{pairsMoved|29.9}}%. In {{pairsUp|638}} pairs the Job needs more, because it stages its inputs on tmpfs, and in {{pairsDown|543}} it
needs less, because it has no runtime. A model that ignores the pod type keeps the same request for both pods,
which scores 100% on the pairs whose label stays the same and 0% on those whose label moves. Models trained on
both pod types move the right way on 56--67% of the pairs that move, and on 75--83% of upward moves
(@tab:pairs). The rules move the right way on 25%.

#### A controlled counterfactual.
The pairs above mix the effect of the manifest with the effect of the runtime. To isolate the manifest, we took
{{cfRuns|1,189}} first runs from the test and unseen splits and rendered each one as a Job under all four stagings,
holding the task, code and inputs fixed ({{cfRend|4,756}} pods). Only the manifest and the way the job fetches its inputs
change, and with no history, the manifest is the only evidence of the staging. Switching the volume from disk to
tmpfs moves the label in {{cfMediumMovedTest|48.6}}% of test pairs and {{cfMediumMovedOod|74.2}}% of unseen pairs, and switching
the fetcher from an init container to boto3 moves it in about a fifth.

::: figure [tbp] {#fig:counterfactual}
```latex
\centering
\includegraphics[width=\linewidth]{figures/fig_counterfactual.pdf}
```
The staging counterfactual, seed 1: the same first runs rendered as Jobs with the inputs on node disk and
on a memory-backed volume. Filled: among pairs whose label moved, the share where the request moved the same way.
Hollow: among pairs whose label stayed, the share where the request stayed too. Static requests and rules never
move on a first run.
:::

The models trained on Jobs read the manifest, but less precisely than the direction of their moves suggests
(@fig:counterfactual,tab:cf,tab:medium). We re-scored the counterfactual of all three trainings against each pod's
cheapest request, with rules-sized added (six-attempt scorer). The boto3 pair, boto3-disk against boto3-tmpfs, is the
only pair that changes the medium alone; on the init pair the init container's printed limit ($256\,\text{MiB} + B$)
changes too. On the boto3 pair the label moves on 50.1% of test and 74.7% of unseen first runs. When it moves, the
trained models move their request the right way on 66--82% of test pairs and 56--79% of unseen pairs, but a rule
that adds one cell whenever the volume is tmpfs would score 100% on that measure. They move it by exactly the
label's change on 40--64% of moved test pairs and 32--51% of unseen ones, and by too many cells on another 7--15%
of moved test pairs. Rules-sized, which reads the manifest by construction, moves the right way on 39% and 43% and
exactly on 24% and 30%. When the label does not move, which mostly means the staged inputs were small, the models
keep their request on 62--80% of test pairs but only 19--57% of unseen pairs: on new code they change it on
43--81% of the pairs where they should not. The Flyte-only model, which has never seen a manifest, moves the right
way on about 3% of the boto3 pairs (21% over both fetchers on seed 1). Static requests and rules never move on a
first run, because they have only fixed defaults.

The regret a request pays on tmpfs beyond what it pays on disk is the cleaner measure. A request that ignores the
medium pays 8.2 points more on tmpfs on test and 15.5 on unseen (the static request and the rules), and the
Flyte-only model pays 38--51 points more. For every model trained on Jobs, and for rules-sized, the difference on
test is within $-1.1$ to +4.4 points. On unseen, the trained models are mostly cheaper on tmpfs than on disk ($-25$
to +6 points, negative in 18 of 21 model and training cells): their expensive unseen first runs are on disk, so the
medium is not where their unseen regret comes from. Excluding runs that memory-map their inputs changes none of these
numbers by more than about two points. The models pick up the fetcher less reliably (31--47% moved right on test,
seed 1), which fits boto3's 48\,MiB only sometimes crossing a cell.

::: table [tbp] {#tab:medium}
```latex
\centering\small
```
The boto3 pair of the staging counterfactual (boto3-disk against boto3-tmpfs, first runs), three trainings,
six-attempt scorer. Right and exact: shares of the pairs whose label moved where the request moved the same way,
and by exactly the label's change. Kept: share of unmoved pairs where the request stayed. tmpfs $-$ disk: regret on
the tmpfs rendition minus regret on the disk rendition, points, seed 1. Ranges are over the three trainings.
```latex
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
& \multicolumn{4}{c}{test} & \multicolumn{4}{c}{unseen} \\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
approach & right & exact & kept & tmpfs $-$ disk & right & exact & kept & tmpfs $-$ disk \\
\midrule
static, rules & 0 & 0 & 100 & +8.2 & 0 & 0 & 100 & +15.5 \\
rules-sized & 39.0 & 23.7 & 84.4 & $-1.1$ & 43.3 & 29.7 & 63.8 & +0.0 \\
trees & 71.2 & 48.1 & 75.2 & +2.0 & 75.4 & 42.4 & 25.7 & $-15.6$ \\
decision & 74.9--77.6 & 48.5--54.9 & 64.3--68.4 & $-0.5$ & 65.9--72.3 & 44.9--49.3 & 29.6--44.7 & $-8.2$ \\
decision, Flyte-only & 2.4--3.4 & 1.0 & 93.2--96.3 & +38.3 & 2.7--3.6 & 2.2 & 92.8--97.4 & +41.0 \\
RL, decoded & 69.5--75.3 & 40.0--44.7 & 62.2--65.7 & $-0.8$ & 59.2--71.4 & 42.2--48.2 & 34.2--56.6 & $-6.6$ \\
RL, argmax & 66.4--75.6 & 43.1--50.2 & 65.0--74.2 & +2.3 & 56.3--69.9 & 36.4--44.4 & 34.9--53.3 & $-8.8$ \\
pool $\times$ decision & 77.3--78.0 & 51.5--53.9 & 72.4--73.8 & +1.3 & 73.7--79.0 & 46.9--51.1 & 19.1--30.9 & $-12.6$ \\
pool $\times$ RL, argmax & 75.9--81.7 & 55.3--64.4 & 76.9--79.9 & +2.1 & 62.5--75.0 & 32.1--38.2 & 30.9--46.1 & $-9.0$ \\
\bottomrule
\end{tabular}}
```
:::

#### The task's name.
Generated tasks are named after their family (for example `pandas-join`), and the name appears in the code and
the manifest. We re-scored the counterfactual's first runs with each name replaced by a hash, without retraining
(@tab:names). On familiar code, regret changes by less than a point for every trained approach except the
Flyte-only model (+1.8). On new code, re-scored against each pod's cheapest request, the neutral name changes regret
by $-5.0$ to +3.8 points across the three trainings and the leaderboard's read-outs (seed 1: +0.5 to +3.8; seed 3's
decision model does 5.0 points [$-9.6$, $-1.2$] better with the neutral name), so its effect is not consistently
in one direction. Only the environment name and the manifest's
`generateName` change: each family's fixed function name, parameter names and input schema stay in place, so the
test bounds the name's effect without removing the family's identity from the code. @Tab:names shows seed 1 as the
counterfactual station scored it, against the label request, so it is not comparable with the other tables.

## The gate {#sec:res-gate}

@Tab:gate compares the gate's signal with the alternatives. Correcting the first release's kNN scaling changed
nothing: the corrected distance still separates unseen families from validation with an AUROC of 0.999, sends every
unseen pod to RL, and gives exactly the same requests. The held-out families are far from the training data in code
tokens, though only one of them imports a library no training family uses (@sec:dataset). With code tokens
removed the AUROC falls to 0.67 and unseen regret rises to 66.4%. The detector's job is easy on this
benchmark, and the benchmark cannot test it on new code built from familiar tokens. Every family, held out or not,
renders a single function name and has core tokens no other family uses (@tab:vocab), and the held-out families
share no less of their vocabulary with the training families than the training families share with each other
(0.54--0.85 against a median of 0.77). An AUROC of 0.999 therefore shows that the signal detects a family's
fingerprint, which any held-out family of this benchmark would carry, not that it would flag new code written with
familiar tokens.

::: table [tbp] {#tab:gate}
```latex
\centering\small
```
Gate signals for seed 1. AUROC measures how well each signal ranks unseen pods above validation pods. The
middle columns give the share of pods routed to the RL model, and the last two the gate's regret on Job pods. All
gates use the 0.95 quantile except the disagreement gate, shown at 0.5.
```latex
\input{generated/tab_gate}
```
:::

Over three trainings, the gate averages {{mTestGate|15.0}}% on familiar code ({{loTestGate|13.3}}--{{hiTestGate|18.4}}%) and
{{mUnseenGate|41.1}}% on new code ({{loUnseenGate|38.7}}--{{hiUnseenGate|42.8}}%). Seed 3's familiar-code number is higher because its
familiar-code member, the pooled RL model read by argmax, was worse on that seed (17.5%). On new code the gate always
equals the decoded RL model, whose temperature sits at its search bound (@sec:methods); validation would have
chosen that model's argmax read-out, which is about eight points worse on new code ({{diffUnseenRLArgRL|+7.8}} points
{{diffUnseenRLArgRLCI|[+6.2, +9.5]}}).

The gate's number on new code is therefore a property of where the temperature fit stopped. Choosing the RL
model's temperature on validation regret instead selects $T = 1$ on every training, and the gate's unseen regret is
then 47.5%, 45.4% and 40.2% instead of 43.4%, 42.1% and 39.6% (six-attempt scorer, $\theta$ re-tuned). With the
expected-cost read-out the temperature matters little: the gate is at 31--34% on unseen either way.

Held out family by family (@sec:res-lofo), the kNN signal sends every pod of 27 of the 33 held-out families to
the robust arm, and 72--99.9% of the pods of the other six: it detects a family's fingerprint, not how hard a pod is.
The paper's threshold was fixed in advance at the 0.95 quantile of validation. Chosen on validation, it would go to
the top of its range ($q = 1$), and that gate loses 12 points to rules-sized across held-out families. On the seven
unseen families, where the language models can be compared, choosing among 144 language-model gates by
leave-one-of-seven-out overfits: the chosen gate is at 55.5--57.0%, 12--15 points worse than the paper's. The router
of @sec:res-cold, rules-sized on pods with history and the gate otherwise, survives the same selection. It is chosen
in every fold of every training and reaches 40.1%, 37.5% and 37.3%, 3--6 points below rules-sized, separable from it
on one training of three (seed 3: 6.2 points [0.5, 12.8], family bootstrap). The gain is consistent but small, and
the router was proposed after the unseen split had been seen. Disagreement between the three RL trainings is the
weakest novelty signal we tried (AUROC 0.61, against 0.67 for kNN on the numeric features alone and 0.73 for the
divergence between the trees and RL).

## First runs and runs with history {#sec:res-cold}

First runs are where the approaches differ most (@tab:cold). With history, most trained approaches do well on
familiar code (6--13%), and rules-sized reaches 16.8%. On first runs the rules lose most of their accuracy
(72--82%), while the pooled decision model holds at 16.4%. On new code, history does most of the work. On new
families with history, rules-sized (16.9% over three trainings) is 6--21 points below every trained approach
(23.2--37.6%; @tab:cold3), because scaling the nearest earlier run by input size is a strong prior when a task's
runs differ only in size. Clustered by task each of these gaps excludes zero; across trainings the smallest is 2.3
points (seed 3, RL read by argmax); and clustered by family none is separable (closest, the gate: $-6.3$ points
[$-15.4$, +1.5], sign-flip $p = 0.17$). Without history, no approach does well on new code; the best are the
zero-shot model, on its sample, and the gate.

The benchmark's history is noiseless and uncensored (@sec:problem), which favours that prior. We rebuilt the
history of every test and unseen task from what an approach's own requests would have recorded, replaying its runs
in order: CPU capped at the limit, memory from the attempt that succeeded, and nothing from a run that never did
(six-attempt scorer). Rules-sized rises only from 16.9% to 17.8% on unseen runs with history and stays 5.4 points
[$-7.2$, $-3.6$] below every language model, whose own histories cannot be rebuilt without running them again; the
trees, refitted and re-predicted on their own censored history, lose 7.5 points (37.6% to 45.1%), because a capped
CPU history moves their whole CPU distribution down. Under self-generated history 23% of unseen CPU-node Job tasks
with two or more runs settle into a ratchet, asking on every run for the CPU limit they were throttled at. This
cost model prices that cheaply, because the cheapest request itself throttles a little on purpose; under a stricter
delay price the ratchet would cost more. Measurement noise matters more than censoring: noise at the level the
re-measures of @sec:validation show costs rules-sized 3.4 points, and at three times that level it loses its lead
(28.9% against 23.2%).

::: table [tbp] {#tab:cold}
```latex
\centering\small
```
Job regret (%) on first runs and on runs with history, for seed 1.
```latex
\input{generated/tab_cold}
```
:::

## Dollars, tails and risk {#sec:res-sens}

Mean per-pod regret counts every pod equally, while dollar regret is dominated by large jobs, and the two rank
the approaches differently on both splits and on every training (@tab:metrics; three-training means, six-attempt
scorer). On familiar code the pooled RL model read by argmax has the lowest dollar regret, 17.8% [13.6, 22.4] more
than the cheapest requests in total, followed by the gate at 23.0%; the pooled decision model, which leads in mean
regret, spends 31.1% more. On new code the trees (86.9%) and the pooled decision model (88.1%) have the lowest dollar
regret, because they size the largest jobs better even though their mean regret is among the worst, while the gate
and rules-sized, the leaders in mean regret, spend 131.2% and 132.9% more. Clustered by family these dollar
intervals all overlap (rules-sized [34.1, 186.3], trees [39.6, 120.9]). Under the four-attempt scorer the gate and
rules-sized swap (120.5% and 119.4%), within their intervals. The pool built on the Job-only decision model, an
ablation, is lower still on seed 1 ({{dUnseenPoolDecJob|80.7}}%). On seed 1 the trees cost \${{usdUnseenTrees|959}} per 1,000
unseen Job runs, against \${{usdUnseenSized|1,126}} for rules-sized, \${{usdUnseenGate|1,177}} for the gate, and
\${{usdCheapUnseen|513}} for the cheapest requests. On the zero-shot model's sample (@tab:zsdollar) the zero-shot model has
the lowest unseen dollar regret (30.5%, family interval [21.0, 68.3]), though by family it separates from none of
the approaches except, marginally, the static request.

Mean regret is a tail statistic. The median pod gets the cheapest request under every approach except the static
request, the trees on unseen (20.5%) and the pooled RL model on unseen (17.1%), and the worst tenth of pods carries
most of the mean (CVaR$_{0.9}$ from 85% to 493%). No trained approach has a single Job pod above ten times the
cheapest cost on either split, and none gives a CPU task a GPU on more than 0.11% of pods; the rules' tail, 26--27
CPU over-asks on `cpu:io_bound` test pods, carries 16--18% of their test regret. On familiar code the trained
approaches fail their first attempt on 4--6% of pods against 7--9% for the rules; on new code the trained models
fail on 17--20% and the gate on 14%, against 10.3% for rules-sized, which pays for that by over-provisioning
60--68% of pods. Replacing one axis at a time with the cheapest request's cell (@tab:axis) shows where the regret
sits: on familiar code it is spread over the three axes for the trained approaches and sits mostly on CPU and memory
for the rules; on new
code the trained models lose mostly on memory and GPU, and the gate and rules-sized lose on all three. @Tab:famtest,tab:famunseen
break every approach down by family. On unseen every approach wins somewhere, and rules-sized has the lowest
worst-family regret (99.2%, `llm_generate`), the gate the next lowest (101.2%).

::: table [tbp] {#tab:metrics}
```latex
\centering\small
```
Metrics beside mean regret, Job pods, three-training means, six-attempt scorer. \$: dollar regret with a joint
task-clustered interval. Median, p95 (as a cost ratio) and CVaR$_{0.9}$ (mean regret of the worst 10% of pods) describe
the tail. 1st fail: share of pods whose first attempt fails; over: the over-provisioning rate; $>$10: pods above ten
times the cheapest cost. @Tab:risk has capped and geometric regret and
failure rates by cause.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_o4_metrics}}
```
:::

#### The price of a retry.
A raw Job with `backoffLimit: 0` does not retry: it fails, and someone resubmits it. That makes an OOM much more
expensive than our default penalty. @Fig:penalty,tab:sens re-score every approach with penalties of 0, 5 and
20 times the label request's cost per retry. Every approach was tuned at the default penalty of 1, so this measures
how fixed requests hold up when failures get dearer, not how well each approach could adapt. On familiar code the
pooled decision model has the lowest regret at every penalty from 1 to 20 ({{pTwentyTestPoolDec|95.3}}% at 20), though at 20
the pooled RL model is within {{sdTwentyTestPoolDecPoolRLArg|-13.4}} points {{sdTwentyTestPoolDecPoolRLArgCI|[-27.2, +0.7]}}. On new code,
rules-sized has the lowest regret at penalties of 5 and 20 ({{pFiveUnseenSized|116.1}}% and {{pTwentyUnseenSized|391.4}}%), ahead of RL
decoded, which on unseen is the gate ({{pFiveUnseenGate|140.1}}% and {{pTwentyUnseenGate|505.1}}%), and of RL read by argmax
({{pFiveUnseenRLArg|162.8}}% and {{pTwentyUnseenRLArg|583.9}}%). Clustered by task, that lead is clear
({{sdTwentyUnseenSizedGate|-113.7}} points {{sdTwentyUnseenSizedGateCI|[-129.8, -97.4]}} at 20); clustered by the seven families, it is not
({{sdFamTwentyUnseenSizedGateCI|[-263.7, +15.9]}}). The sign holds on all three trainings; clustered by task the lead excludes zero on two of
the three (seed 2: $-16.4$ points [$-35.9$, +3.3] at 20), and clustered by family on none (@tab:sens3). Re-pricing
fixed requests at a higher penalty is a crude model of a Job that is not retried; @sec:res-robust replaces it with a
person who resubmits the failed Job at its label, which gives the same answer. For teams that run raw Jobs without
retries, the evidence favours a rule that scales by input size and reads the manifest on code nobody has seen
before, and does not rule out the trained models.

::: figure [tbp] {#fig:penalty}
```latex
\centering
\includegraphics[width=\linewidth]{figures/fig_penalty.pdf}
```
Job regret as an OOM retry gets more expensive, seed 1 (log scale). Every approach was tuned at a penalty
of 1. On familiar code the trained approaches stay far ahead of rules-sized; on held-out families the lines cross,
and rules-sized has the lowest regret once a retry costs 5 or more.
:::

::: table [tbp] {#tab:sens}
```latex
\centering\small
```
Job regret (%) when each OOM retry costs 0, 1 (the default), 5 or 20 times the label request's cost.
Higher penalties stand for a Job that fails outright and has to be resubmitted.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_sens}}
```
:::

## How much the rankings depend on the cost model {#sec:res-robust}

Every number above comes from one simulator with fixed constants. We re-priced every approach's stored requests,
re-searching the cheapest request each time, under changes to those constants (six-attempt scorer). Read-outs
stay as validation chose them under the default unless we say they were re-tuned.

#### One constant at a time.
@Tab:onefactor gives Kendall's $\tau$ between each setting's leaderboard and the default's, and the unseen
difference between rules-sized and the best trained approach, on each training. Attempt overhead, the time of the
peak for RightSizeCPU and Fargate pricing leave both rankings unchanged ($\tau \ge 0.93$). Three constants do not.
The delay price: at 0.3 times the label's hourly cost, the gate leads rules-sized on unseen by 5--10 points on
every training; at 3 times, rules-sized leads by 3--8. The throttle model: if throttled time below the busiest
window is 25% longer than the fluid model says, rules-sized leads every trained approach on unseen by 8--13 points on
every training, the gate falls from 43.6% to 64.0% because its unseen member under-asks CPU, and the pooled decision
model falls from 11.7% to 27.1% on test. The failure line: moved from the need to the need without its headroom,
the pooled RL model overtakes the pooled decision model on test on two trainings of three. Clustered by family, no
setting separates rules-sized from the gate on unseen, except a delay price of 0.3 on seed 3.

#### The whole constant space.
We drew 256 settings by Latin hypercube over the OOM penalty (0 to 20), the delay price (0.1 to 10 times the
label's hourly cost), the attempt overhead (0.005 to 0.5\,h), the CPU node's shape (`m6i`, `c5`, `r6i` or Fargate
pricing), the escalation policy (below), the headroom (1.0 to 1.2) and a throttle inflation (1.0 to 1.5). At each
setting the cheapest request is recomputed, and every approach is re-decoded and re-tuned on validation and scored
on all three trainings (@tab:gsa). With the paper's decoders, rules-sized has the lowest unseen regret in 82% of the
space (73% on every training) and is in the top three in 98%; the best trained approach at each setting, whichever
it is, leads on every training in 12%. The median difference is 13.1 points in rules-sized's favour, but the 5th to
95th percentiles run from 61.7 points in its favour to 10.4 against. The delay price explains most of the variance
(first-order index 0.23), then the OOM penalty (0.19) and the escalation policy (0.18): with delay priced above the
label's hourly cost rules-sized leads in 95% of settings, below it in 69%, and cheap retries ($\times$1.5) favour the
RL model's decoded read-out. On familiar code the trained approaches lead in 94% of the space (93% on every training).
With the expected-cost read-out (64 settings), rules-sized's unseen lead shrinks to 64% of the space (23% on every
training), and the decision model read that way is the best trained approach on unseen in 55% of settings.

Re-tuning against the cheapest request rather than the label, as the approaches were tuned, selects the same
settings, so no number moves. $\theta = 0.3$ sits on a plateau: every $\theta$ from 0.01 to 0.3 gives the same
validation regret. Widening the grids past their edges moves rules-sized's cold-start base from 512\,MiB to 3,072\,MiB,
again the top of the new grid, which lowers its regret by 4.5 points on test and 3.0 on unseen. It moves the RL
temperature to 2.5, which lowers RL's test regret by 3.2 points and raises its unseen regret by 1.8, so the bound at
5 was not hiding a better unseen number.

#### Escalation.
The simulator doubles a failed pod's memory automatically, which no Kubernetes controller does. @Tab:escalation
re-prices the stored requests under four other policies, with the cheapest request recomputed under each: memory
$\times$1.5 or $\times$4 per retry, `human` (one failure, then a person resubmits at the label after a delay that
costs twice the cheapest request), and `same` (the same request retried, two attempts in all). Under `human`, the
setting that matches a raw Job with `backoffLimit: 0`, rules-sized leads unseen by 6.4 points (54.5% against 60.9%
for RL read by decoding, the gate's unseen member), and the top of the familiar-code ranking is unchanged ($\tau$
0.92). Without a failure penalty, `same` lets 10--14% of unseen pods never succeed and charges them only for their
failed attempts, so we report it with the penalty. Re-tuned under each policy, rules-sized leads unseen under all
five. Under $\times$4, an under-ask of four cells costs less on average than an under-ask of one.

#### Exclusions and compressibility.
Dropping memory-mapped runs, process pools, or the GPU pods whose label device was modelled rather than measured
swaps no pair of approaches whose difference was separable; every pair that swaps was within noise.
The modelled GPU labels (105 test and 314 unseen pods) lower every approach's unseen regret by 6--7 points when
excluded, which changes levels, not order. The synthetic inputs compress uniformly across tasks, which flatters a
rule that reads bytes. Giving each task its own Parquet compression factor (log-uniform on [1, 8], with 10% jitter
per run) moves the comparison of rules-sized with the gate on unseen by at most 1.3 points, with every interval still
containing zero, and costs the rules' cold start 6--7 points on familiar code; compressing every format, including
memory-sized `.npy` inputs, favours the gate by 5--8 points, not separably, with the language models not re-prompted
on the changed sizes.

#### A noise floor.
Re-measuring 176 runs and scoring each replicate's own label as a request costs 1.0 regret point on Job pods with
the corpus's instrument, and up to about 5 with another; this floor is for memory only. In real pods, two
re-measures of 300 CPU-node runs differ by 3.1 points on RightSizeMem and 0.8 on RightSizeCPU (@sec:sim2real). The
familiar-code top four on seed 1 span 1.8 points ({{rTestPoolDec|11.7}}% to {{rTestRLArg|13.5}}%), and the unseen contrast between
rules-sized and the gate is 0.1 points, so neither order is claimed.

::: table [tbp] {#tab:onefactor}
```latex
\centering\small
```
One cost constant changed at a time, six-attempt scorer, each training (seed 1 / 2 / 3). $\tau$: Kendall's
$\tau$-b of the setting's leaderboard against the default's. Unseen difference: rules-sized minus the best trained
approach, in points (negative: rules-sized ahead), with the seed-1 interval clustered by family.
```latex
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lllll@{}}
\toprule
setting & $\tau$, test & $\tau$, unseen & unseen difference & seed 1, by family \\
\midrule
default & 1.00 / 1.00 / 1.00 & 1.00 / 1.00 / 1.00 & $-$0.1 / +1.4 / +4.1 & {\scriptsize[$-$12.6, +11.7]} \\
OOM line at need / 1.05 & 0.96 / 0.94 / 0.89 & 0.93 / 0.94 / 0.94 & +2.3 / +3.8 / +4.5 & {\scriptsize[$-$6.8, +11.3]} \\
throttled time $\times$1.25 below the window & 0.85 / 0.83 / 0.61 & 0.74 / 0.61 / 0.83 & $-$12.5 / $-$12.0 / $-$7.9 & {\scriptsize[$-$45.1, +11.9]} \\
throttled time $\times$1.5 below the window & 0.85 / 0.78 / 0.56 & 0.60 / 0.50 / 0.67 & $-$18.3 / $-$16.7 / $-$14.2 & {\scriptsize[$-$55.5, +8.1]} \\
excess delay $\times$1.5 at every limit & 0.85 / 0.78 / 0.83 & 0.96 / 0.94 / 0.89 & $-$6.0 / $-$4.6 / $-$2.2 & {\scriptsize[$-$19.7, +5.3]} \\
no CPU-axis cost on RightSizeMem & 0.78 / 0.83 / 0.78 & 0.49 / 0.44 / 0.56 & +17.7 / +22.4 / +19.6 & {\scriptsize[$-$33.2, +82.8]} \\
delay price 0.3 & 0.64 / 0.83 / 0.94 & 0.93 / 1.00 / 0.94 & +4.9 / +6.2 / +9.8 & {\scriptsize[$-$7.3, +18.1]} \\
delay price 3 & 0.85 / 0.78 / 0.72 & 0.64 / 0.72 / 0.83 & $-$7.6 / $-$7.3 / $-$2.7 & {\scriptsize[$-$37.2, +17.4]} \\
c5.4xlarge prices & 0.89 / 0.94 / 0.94 & 0.85 / 0.94 / 0.94 & +0.2 / +0.4 / +3.6 & {\scriptsize[$-$12.4, +13.8]} \\
Fargate prices & 0.96 / 1.00 / 1.00 & 0.96 / 1.00 / 1.00 & $-$0.7 / +0.8 / +3.2 & {\scriptsize[$-$11.5, +8.8]} \\
attempt overhead $\times$0.25 & 1.00 / 1.00 / 1.00 & 1.00 / 1.00 / 1.00 & $-$0.1 / +1.3 / +4.0 & {\scriptsize[$-$12.6, +11.7]} \\
attempt overhead $\times$4 & 1.00 / 1.00 / 1.00 & 0.96 / 1.00 / 1.00 & +0.1 / +1.6 / +4.4 & {\scriptsize[$-$12.5, +12.0]} \\
RightSizeCPU \code{t\_peak\_frac} 0.1 & 0.96 / 1.00 / 1.00 & 0.96 / 0.94 / 0.94 & +0.8 / +2.5 / +4.2 & {\scriptsize[$-$9.9, +12.0]} \\
RightSizeCPU \code{t\_peak\_frac} 0.9 & 1.00 / 1.00 / 1.00 & 0.93 / 0.94 / 0.94 & $-$1.0 / +0.2 / +4.0 & {\scriptsize[$-$15.5, +11.7]} \\
\bottomrule
\end{tabular}}
```
:::

::: table [tbp] {#tab:gsa}
```latex
\centering\small
```
The whole constant space: 256 Latin-hypercube settings, three trainings, everything re-decoded and re-tuned at
each setting, Job pods, six-attempt scorer. Difference: rules-sized minus the best trained approach at that
setting, in points (negative: rules-sized ahead), over the 256 settings.
```latex
\begin{tabular}{@{}lrr@{}}
\toprule
& unseen & test \\
\midrule
rules-sized has the lowest mean, three-training mean & 0.82 & 0.06 \\
\quad on every training & 0.73 & 0.04 \\
rules-sized in the top three & 0.98 & 0.13 \\
the best trained approach is lower on every training & 0.12 & 0.93 \\
difference: median & $-13.1$ & +24.6 \\
\quad 5th--95th percentile & $-61.7$ to +10.4 & $-1.1$ to +52.0 \\
\midrule
with the expected-cost read-out (64 settings): rules-sized lowest & 0.64 & --- \\
\quad on every training & 0.23 & --- \\
\bottomrule
\end{tabular}
```
:::

::: table [tbp] {#tab:escalation}
```latex
\centering\small
```
Escalation policies, Job regret (%) on test / unseen, stored requests, the cheapest request recomputed under each
policy, three-training means, six-attempt scorer. `same` is shown with a failure penalty: a request that never
succeeds pays for a person resubmitting it at the label.
```latex
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llllll@{}}
\toprule
approach & $\times$2 (default) & $\times$1.5 & $\times$4 & \code{human} & \code{same} + penalty \\
\midrule
static & 98.0 / 121.9 & 98.0 / 121.9 & 98.7 / 119.2 & 138.9 / 178.7 & 169.9 / 225.8 \\
rules & 49.3 / 54.1 & 50.1 / 54.8 & 48.4 / 52.1 & 61.0 / 68.0 & 73.9 / 85.0 \\
rules-sized & 44.6 / 43.5 & 45.1 / 44.2 & 42.6 / \textbf{42.1} & 52.9 / \textbf{54.5} & 62.9 / \textbf{66.3} \\
trees & 16.8 / 73.8 & 16.9 / 74.5 & 26.4 / 75.8 & 25.4 / 105.7 & 31.3 / 130.5 \\
decision & 18.9 / 53.9 & 19.1 / 55.1 & 26.4 / 57.2 & 28.8 / 86.8 & 36.1 / 113.0 \\
RL, decoded (= gate on unseen) & 21.4 / \textbf{41.7} & 21.3 / \textbf{42.1} & 27.9 / 44.6 & 29.8 / 60.9 & 35.7 / 77.7 \\
RL, argmax & 13.4 / 49.3 & 13.5 / 49.7 & 17.7 / 51.2 & 22.4 / 81.2 & 29.9 / 107.5 \\
pool $\times$ decision & \textbf{11.9} / 59.9 & \textbf{11.9} / 61.1 & 20.6 / 63.5 & \textbf{19.9} / 91.9 & \textbf{25.3} / 116.0 \\
pool $\times$ RL, argmax & 14.0 / 94.6 & 14.3 / 95.6 & \textbf{16.6} / 95.4 & 22.2 / 132.3 & 29.5 / 162.6 \\
\midrule
Kendall $\tau$ against $\times$2, test / unseen & --- & 1.00 / 0.97 & 0.82 / 0.92 & 0.92 / 0.87 & 0.79 / 0.82 \\
\bottomrule
\end{tabular}}
```
:::

## Controlling the OOM rate {#sec:res-oom}

An approach can also be held to an OOM rate. Conformal risk control picks, for each approach, the smallest shift of
its memory request (in grid cells) whose calibrated first-attempt OOM rate on CPU-node pods is at most $\varepsilon$,
for $\varepsilon$ of 1, 2 and 5% (seed 1, six-attempt scorer). Calibrated on validation, it holds $\varepsilon$ plus
one point on test for every approach, but not on held-out families, where the learned approaches fail their first
attempt on 11--22% of pods at $\varepsilon = 5\%$ (trees 22%, RL read by argmax 21%, the pooled decision model 19%, the
gate 11%) while rules-sized stays below $\varepsilon$: its errors do not depend on the family. Calibrated on
out-of-family predictions instead (the trees' leave-one-family-out residuals on the 26 training families, or the
other six unseen families for the language models), it holds $\varepsilon$ plus three points on unseen for every
learned approach except the decision model and RL read by argmax at one $\varepsilon$ each. For the learned
approaches one extra memory cell costs nothing on familiar code, and helps: RL read by argmax goes from 11.2% to
7.5% and the gate from 13.9% to 9.4%, so their read-outs ask for less memory than the cost model's own optimum. At
an equal 5% OOM rate on unseen, the trees calibrated out of family are at 37.3% and rules-sized at 47.2%.

## Three trainings {#sec:res-seeds}

The static request, both rules and the trees give identical results on every seed. The trained models vary, more on
new code than on familiar code (@tab:seeds). On familiar code the top is stable: the pooled decision model ranges
from {{loTestPoolDec|11.7}}% to {{hiTestPoolDec|12.0}}% and RL read by argmax from {{loTestRLArg|13.1}}% to {{hiTestRLArg|13.6}}%. The pooled RL
model read by argmax ranges from {{loTestPoolRLArg|12.1}}% to {{hiTestPoolRLArg|17.5}}%. On new code, the decision model ranges from
{{loUnseenDec|48.3}}% to {{hiUnseenDec|60.7}}% and the pooled RL model read by argmax from {{loUnseenPoolRLArg|83.5}}% to
{{hiUnseenPoolRLArg|116.0}}%, while the gate varies least ({{loUnseenGate|38.7}}--{{hiUnseenGate|42.8}}%). Rankings on new code within about
ten points of each other are not stable across trainings, which is why the text quotes three-training means and
states a ranking only where it holds on all three.

::: table [tbp] {#tab:seeds}
```latex
\centering\small
```
Job regret (%) for each of the three trainings. The static request, the rules and the trees give identical
results on every seed.
```latex
\input{generated/tab_seeds}
```
:::

## Zero-shot {#sec:res-zs}

With room to finish its reasoning, the 27B model answers almost every prompt. @Tab:zs scores every approach on
the zero-shot model's own sample, so the comparison is like for like. On familiar code the zero-shot model
({{zsTestZS|58.5}}%) is worse than rules-sized ({{zsTestSized|34.0}}%; paired difference
{{diffTestZSSized|+24.4}} points {{diffTestZSSizedCI|[+5.9, +45.7]}}); against the plain rules ({{zsTestRules|39.1}}%) the difference,
{{diffTestZSRules|+19.4}} points {{diffTestZSRulesCI|[-1.5, +41.2]}}, includes zero. It is far behind the trained models
({{zsTestRLArg|12.0}}% for RL read by argmax). On
new code it is level with the best approaches on that sample ({{zsUnseenZS|45.8}}% against {{zsUnseenSized|40.4}}% for rules-sized and
{{zsUnseenGate|43.5}}% for the gate), with intervals of about $\pm$15 points. Constraining it to the JSON schema makes little
difference on Jobs and helps on Flyte tasks ({{rFTestZSJ|27.7}}% on familiar code).

# The simulator against real pods {#sec:sim2real}

Every result so far is scored by the simulator of @sec:cost, which had been checked only at the label and one cell
below it (@sec:validation). We therefore replayed the approaches' own requests in real pods (rt-k8sval-3). The
sample is 300 test and unseen Job runs from CPU nodes (139 test, 161 unseen; seed 1), stratified to over-sample
DuckDB, process pools, memory-mapped inputs, boto3-tmpfs stagings and runs whose cheapest CPU cell is below their
busiest window, with inverse-probability weights per stratum. GPU runs are left out, because the GPU escalation
ladder needs L40S and 4$\times$L4 shapes the cluster could not provide, so every comparison in this section is on
CPU-node pods. Each measured run is its own container with request equal to limit, and its inputs are staged inside
that container, so every staged page, tmpfs included, is charged to the job's own cgroup, as the label's accounting
assumes. The containers recorded the cgroup's anonymous plus shared memory every 50\,ms, `memory.peak`, the job's
own `ru_maxrss`, `cpu.stat` throttling, a one-second CPU series, wall time and how the run ended. The replay,
boundary and throttle legs ran in 1,293 pods and a throughput re-measure in 669 more; none was lost.

## Replaying the approaches' requests

Each run was replayed at the requests of rules-sized, the trees, the pooled decision model, the gate, the cheapest
request and the label, under a controller that implements the simulator's doubling of memory on an OOM kill. A
request on the same run and cell was measured once and shared by every approach whose ladder reached it. The
realized attempts were priced with the benchmark's prices on measured times. RightSizeCPU workloads run for a fixed
time budget, so a CPU limit lowers the work they complete, and their stretch is the passes they complete at a
generous limit divided by the passes at the request; RightSizeMem workloads do fixed work, and their stretch is the
ratio of wall times. Realized regret needs a realized cheapest cost, and we give two: the cheapest of the six
realized costs (*min*), which lower-bounds the realized oracle but is pulled down by noise, and the realized cost of
the simulator's cheapest request (*ch*), which is unbiased under noise.

On the OOM side the simulator is close (@tab:replay). The first-attempt OOM rates simulated and realized are 5.0%
and 3.0% for rules-sized, 18.8% and 17.8% for the trees, 16.1% and 16.4% for the pooled decision model, and 9.1% and
11.7% for the gate; the label and the cheapest request OOM on 6.4--6.7% of pods, all of them process pools.
Re-priced with only the measured OOMs, unseen regret falls by 4--21 points per approach, in the direction of a looser
failure line. The throttling side is not close. On unseen pods the trained approaches under-ask CPU for DuckDB and
`pyarrow_csv` jobs, their realized slowdown is much larger than the fluid model predicts, and their realized regret
roughly doubles (trees 77.7% to 128.3%, the gate 41.8% to 89.3% with the *min* denominator), while rules-sized asks for
more CPU and barely moves (49.6% to 51.9%).

On unseen pods the simulator puts the gate ahead of rules-sized. Realized with the *min* denominator,
rules-sized is first, 37.5 points [$-93.0$, +1.2] below the gate where the simulator had it 7.9 points [$-3.1$, +18.5]
above; with the *ch* denominator rules-sized (32.1%) and the gate (36.0%) are close, and the trees and the pooled
decision model are well behind under both. On test the pooled decision model stays at or near the top under every
denominator. Kendall's $\tau$ between the simulated and realized rankings of the six requests is $-0.33$ on test and
0.47 on unseen, and per pod the Spearman correlation between simulated and realized cost ratios is 0.49 (0.29 on
test, 0.61 on unseen). For every approach and slice, realized regret differs from simulated by more than three
points. Noise explains part of that on second-long RightSizeMem jobs, whose wall times repeat only to within 24% at
the 90th percentile, but not the 33--51 points the trained approaches gain on unseen.

::: table [tbp] {#tab:replay}
```latex
\centering\small
```
Simulated and realized regret (%) of the replayed requests on CPU-node Job pods (rt-k8sval-3; 138 test and 160
unseen runs with a complete replay; unweighted means). Real (min): against the cheapest of the six realized costs;
real (ch): against the realized cost of the simulator's cheapest request. On unseen, "OOM" re-prices with the
measured OOMs and simulated stretch, and "stretch" with the simulated ladder and the measured stretch.
```latex
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{test} & \multicolumn{5}{c}{unseen} \\
\cmidrule(lr){2-4}\cmidrule(l){5-9}
request & sim & real (min) & real (ch) & sim & OOM & stretch & real (min) & real (ch) \\
\midrule
rules-sized & 32.1 & 36.5 & 18.2 & 49.6 & 45.6 & 55.7 & \textbf{51.9} & \textbf{32.1} \\
trees & 13.0 & 36.6 & 6.8 & 77.7 & 56.4 & 156.9 & 128.3 & 61.6 \\
pool $\times$ decision & 11.5 & 32.8 & 3.5 & 64.2 & 48.2 & 116.1 & 96.8 & 48.6 \\
gate & 11.5 & 33.9 & 3.9 & \textbf{41.8} & 37.4 & 95.3 & 89.3 & 36.0 \\
\midrule
cheapest & 0.0 & 37.4 & 0.0 & 0.0 & 4.1 & 66.7 & 70.9 & 0.0 \\
label & 4.1 & 38.5 & 2.6 & 4.6 & 8.9 & 63.1 & 67.6 & 1.8 \\
\bottomrule
\end{tabular}}
```
:::

## The memory boundary

75 runs from 21 families whose label is above the bottom cell ran at the label and one and two cells below it,
three times each, in plain single-container pods (@tab:boundary). At the label 211 of 225 pods ran (93.8%, Wilson
interval 89.8--96.3%), short of the 98% we required of a label used as a limit. Nine of the 14 failures are three
process-pool runs, whose container peaks at 1.7--2.2 times the label because the label counts the largest process,
not the pool; without them 208 of 213 ran (97.7%). The other failures peak within 1--10% of their cell. One cell
below, 43% ran, against 17% that the label's headroom alone would let through and 45% whose cgroup peak fits the
lower cell. The cgroup peak predicts the outcome below the label for 96% of pods, against 72% for the simulator's
line at the need and 80% for the best line of the form need$/d$ ($d = 1.06$). Against the cgroup peak with the same
5% headroom, the label is in the same cell for 47 of the 75 runs, a cell higher for 21, two higher for 3 and two lower
for 3 (the process pools). Labels, and the simulator's failure line, should come from the container's cgroup peak of
anonymous plus shared memory, with a process pool counted at the pool's peak, not from `ru_maxrss`.

DuckDB does not behave as a fixed threshold. Inside containers limited to 512\,Mi, 1, 2 and 4\,Gi, DuckDB 1.5.6
sets its `memory_limit` to 80% of the cgroup limit and its thread count to the CPU limit, and spills rather than
growing. `duckdb_sql` survived one cell below its label in 12 of 15 pods and two cells below in none of 6, so its
labels still work as thresholds, with a cell of slack.

::: table [tbp] {#tab:boundary}
```latex
\centering\small
```
Pods at and below the label in plain single-container Jobs (rt-k8sval-3; 75 runs above the bottom cell, three
repeats). Headroom band: the share the label's 5% headroom alone would let through. Cgroup fits: the share whose
cgroup peak at a generous limit fits the cell. Cgroup predicts: the share of outcomes that rule gets right.
```latex
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
cells below the label & pods & ran & Wilson 95\% & headroom band & cgroup fits & cgroup predicts \\
\midrule
0 (the label) & 225 & 93.8\% & [89.8, 96.3] & 100\% & 96.0\% & 97.8\% \\
1 & 225 & 42.7\% & [36.4, 49.2] & 17.3\% & 45.3\% & 92.9\% \\
2 & 168 & 8.9\% & [5.5, 14.2] & 0\% & 8.9\% & 100\% \\
\bottomrule
\end{tabular}
```
:::

## Throttling

133 runs (93 RightSizeCPU, 40 RightSizeMem) ran with the CPU limit at the label, at the cheapest request's CPU
cell, one cell below that, and at half the label, twice each, with memory a cell above the label: 1,047 successful
pods (@tab:throttle). The measured stretch over the fluid model's prediction has a median of 1.10 overall, 1.05 at or
above the busiest window, and 1.14 for RightSizeCPU below it. The fluid model is right at the busiest window and
10--15% optimistic below it, which is where the cheapest request and the trained approaches' unseen requests sit.
Repeats differ by 5% at the median and 23% at the 90th percentile. Fitted as stretch $= 1 + k(\text{fluid} - 1)$, the
slowdown has $k = 1.56$ for RightSizeCPU and 1.10 for RightSizeMem (1.38 pooled). Under $k = 1.38$ the cheapest
request's CPU cell moves for 9.3% of the sampled runs.

::: table [tbp] {#tab:throttle}
```latex
\centering\small
```
Measured stretch over the fluid model's predicted stretch, CPU-node Job pods (rt-k8sval-3). For RightSizeCPU the
stretch is a ratio of completed work, for RightSizeMem a ratio of wall times.
```latex
\begin{tabular}{@{}lrrrr@{}}
\toprule
CPU limit & pods & median & p10 & p90 \\
\midrule
all & 1,047 & 1.10 & 0.90 & 1.35 \\
at or above the busiest window & 374 & 1.05 & 0.91 & 1.28 \\
below the busiest window & 673 & 1.12 & 0.90 & 1.38 \\
\quad RightSizeCPU & 493 & 1.14 & 0.96 & 1.39 \\
\quad RightSizeMem & 180 & 1.05 & 0.81 & 1.26 \\
at the label & 265 & 1.05 & 0.91 & 1.28 \\
at half the label & 266 & 1.17 & 0.87 & 1.41 \\
\bottomrule
\end{tabular}
```
:::

## Re-measurement noise

The replay's two generous reference pods for each run give a test--retest pair. Scored as each other's request,
they cost 3.1 regret points [1.1, 5.6] on RightSizeMem and 0.8 [0.0, 2.4] on RightSizeCPU (2.1 over all 300 runs).
Memory peaks repeat to within 0.2% at the median, and the memory cell agrees for 99% of runs. The noisy part is
RightSizeMem's CPU label, mean cores over a run of seconds, whose cell agrees for 85%. Against these real-pod
replicates the corpus memory cell agrees for 94% of runs and the CPU cell for 60%. A GPU test--retest leg and a
leg running Flyte tasks at their labels were planned and not run.

## What changes

Two conclusions follow. Labels and the failure line should come from the container's cgroup peak, and the ranking
of rules-sized against the trained approaches on held-out families depends on how throttling is priced, so the
paper states that ranking conditionally. A recalibrated scorer fails a request at the cgroup peak times 1.05 (at
need$/1.06$ for rows without a cgroup measurement) and stretches throttled time with $k = 1.56$ for RightSizeCPU and
1.10 for RightSizeMem. The corpora record the job process's peak, not the cgroup peak, so on the benchmark the
recalibrated failure line is need$/1.06$ for every row; it moves the line one cell below the label for 13.7% of
CPU-node pods.

@Tab:recal re-scores every stored request under the recalibrated scorer, re-tuning the pool weights, the GPU
threshold and the rule margins on validation. Against the six-attempt default, Kendall $\tau$ is 0.94 on test and
1.00 on unseen for the paper's approaches. Two orderings change. On familiar programs, pool $\times$ decision and
RL read by argmax are level (12.6% and 12.4%), where pool $\times$ decision led before. On held-out families the
gate and rules-sized are level (42.6% and 42.7%, difference $+0.1$ [$-1.2$, $+1.4$]), where the gate led by 2.0
points [$+0.7$, $+3.4$]; under family reweighting rules-sized is most often first (0.55). The expected-cost
read-outs lead both splits, as in @sec:res-decode, and carry the same caveat: they were built after the held-out
families were seen.

Recalibration does not close the gap to real pods. On the 222 replayed rows whose cheapest request does not move,
the per-pod Spearman correlation rises only from 0.49 to 0.51, and the gap between simulated and realized regret
(against the realized cost of the simulator's cheapest request) falls from 6.6--12.1 points to 2.1--5.1 for the
trained approaches but stays at 9.8 for rules-sized, which real pods price lower than the simulator does. The
need$/1.06$ line also under-predicts the trained approaches' first-attempt OOMs (trees 12.4% simulated, 17.8%
real); the cgroup line matches them but needs a re-measured corpus.

::: table [tbp] {#tab:recal}
```latex
\centering\small
```
Regret (%) of Job pods under the scorer recalibrated on real pods (rt-k8sval-3 constants), re-tuned on validation,
mean of three trainings with task-clustered 95% intervals; the unseen family-clustered interval and P(top-1) under
family reweighting (test / unseen, the paper's read-outs only) in the last columns. Italics: expected-cost
read-outs built after the held-out families were seen.
```latex
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lrrrr@{}}
\toprule
approach & test & unseen & unseen, by family & P(top-1) \\
\midrule
static & 106.5 [102.8, 110.7] & 116.6 [113.2, 119.9] & [80.1, 161.6] & 0 / 0 \\
rules & 54.0 [49.6, 58.6] & 51.4 [48.8, 54.0] & [30.3, 75.1] & 0 / 0 \\
rules-sized & 42.4 [38.8, 46.4] & \textbf{42.7} [40.6, 44.8] & [27.6, 59.4] & 0 / 0.55 \\
trees & 18.1 [16.8, 19.4] & 72.1 [69.0, 74.9] & [31.6, 123.2] & 0 / 0 \\
decision & 18.7 [17.7, 19.9] & 49.8 [48.0, 51.7] & [28.3, 74.4] & 0 / 0 \\
RL, argmax & \textbf{12.4} [11.2, 13.6] & 43.9 [42.0, 46.0] & [22.6, 68.2] & 0.38 / 0.33 \\
pool $\times$ decision & \textbf{12.6} [11.7, 13.5] & 55.3 [53.1, 57.4] & [26.1, 91.4] & 0.49 / 0.01 \\
pool $\times$ RL, argmax & 15.0 [13.7, 16.3] & 113.0 [108.1, 117.8] & [45.1, 206.8] & 0.13 / 0 \\
gate & 15.9 [14.7, 17.2] & \textbf{42.6} [40.7, 44.4] & [26.9, 61.2] & 0 / 0.12 \\
\midrule
\textit{decision, expected cost} & \textit{9.5} [8.6, 10.4] & \textit{30.7} [29.0, 32.4] & [18.1, 48.9] & -- \\
\textit{pool $\times$ decision, expected cost} & \textit{7.1} [6.3, 7.8] & \textit{42.4} [40.4, 44.2] & [18.4, 73.4] & -- \\
\bottomrule
\end{tabular}}
```
:::

<!-- file: sections/release.tex -->
# Release {#sec:release}

The benchmark and the models will be released on the Hugging Face Hub, in the `unionai` organization's
"RightSize Bench" collection; as of this draft they are staged but not yet public. The code that builds and scores
them is at <https://github.com/unionai-oss/model-factory>. The repositories described below are the planned release.

#### The dataset
(`unionai/rightsize-bench`, CC-BY-4.0) has one row per pod, 64,164 in all, split into
train, validation, test and unseen. Each row holds what an approach may read (the task code, the Job manifest, the
input metadata, the history, and the rendered prompt), the labels as grid cells and as option text, the cheapest
request and its cost, and the columns the cost simulator replays. Configurations give the Job and Flyte pods
separately, the 209 tree features, the counterfactual renditions, and every reported approach's request and cost
for each pod and seed, so a new approach can be compared with ours pod by pod. The simulator is
`resource_tuner/bench_all/scoring.py`; it runs on the published rows unchanged.

#### The models
(Apache-2.0) are the trees, in scikit-learn's `skops` format; the decision model and
the RL model; and the two training-data ablations:
- `unionai/rightsize-trees`
- `unionai/rightsize-decision-qwen3-1.7b` and `unionai/rightsize-rl-qwen3-1.7b`
- `unionai/rightsize-decision-qwen3-1.7b-job-only` and `-flyte-only`
Each decision-model repository holds
the LoRA adapter, the pointer heads in `safetensors`, the calibration, and a standalone inference file
that needs only `transformers` and `peft`; seeds 2 and 3 are branches. A unit test checks that the
inference file reproduces the training code's scores exactly in fp32.

#### Intended use.
The benchmark is for comparing ways of choosing a pod's resource request before it runs.
It is not a model of any production cluster: the workloads are generated and short, prices are list prices, and the
labels have the biases of @sec:validation. The models are baselines for that comparison and have not been
tested on production workloads.

#### Contamination.
The test and unseen labels will be public. A model trained on them, or on this paper's
predictions, is no longer evaluated on new tasks. The seven private families of @sec:res-private will not be
released; their scorer returns only aggregates.

#### Maintenance.
Every release will be a tagged revision of each repository (this one `k8s-2`), and
its factory run is recorded in the project's research log. The earlier releases (RightSizeMem v2, RightSizeCPU big-1,
RightSizeGPU big-2, and k8s-1) are described in @app:runs.

#### Environment.
Runs were measured on Amazon EKS under cgroup~v2, on spot `c5.4xlarge` nodes for the
CPU corpora and on the GPU shapes of @tab:ladder, with pandas 3.0.5, polars 2.0.0, DuckDB 1.5.6, PyTorch
2.14.0 and scikit-learn 1.9.0. The inputs are synthetic and contain no personal data.

<!-- file: sections/discussion.tex -->
# Discussion {#sec:discussion}

#### One measurement, two kinds of pod.
The user code is the same whichever way a pod is submitted, so one measurement of the workload can label both a
raw Job and a Flyte task, as long as the accounting for the pod's edges is right. Getting it right took real pods.
Sibling processes in one pod confirmed the arithmetic. Only per-container cgroups showed where tmpfs pages are
charged, that the first release's init containers could not hold their inputs, and that the Flyte runtime was less
than half the size we had assumed. Labels derived this way should be checked against the cgroup, since a second RSS
measurement repeats the first one's biases. Replaying requests in plain pods showed that this is not only a
check: `ru_maxrss` itself over-states the cgroup's charge for a third to two fifths of runs, so the next release
should label from the cgroup peak.

#### What a model learns from Jobs.
A model trained on Jobs reads the manifest. It changes its memory request when the volume medium changes, on first
runs where nothing else gives the staging away, by exactly the label's change about half the time, and on new code
it also changes it, on many pods, when it should not. Flyte tasks add little to that model's accuracy on Jobs, and a
Flyte-only model transfers poorly; an adapter that applies the memory accounting closes part of the gap, and the
rest is on CPU and GPU, which it does not adapt. For a team that submits pods both ways, the practical advice is to
train on the pods it actually runs.

#### Familiar code, new programs and new families.
The benchmark separates three levels of novelty, and the models handle them differently. Most familiar-family test
tasks repeat a training program at a new input size, which every trained approach handles well, and better than
copying the request of the same program, except on RightSizeCPU, where copying is as good. New programs from
familiar families cost the decision model the most and the pooled RL model almost nothing. New families cost every
trained approach. Holding out each of the 33 families in turn, a rule that reads input sizes and the pod spec beats
the trees on most of them, and selecting a learned approach on familiar families is what makes it lose. Against the
language models, which only seven families can test, the answer turns on the read-out and on the cost model: with
the read-outs validation chose the rule leads in most of the constant space and in real pods, and with a read-out by
expected cost the decision model leads in simulation. On seven private families, scored once, tree distributions
read by expected cost, and a residual on the rule read that way, beat the rule on every family. Pooling the trees with a language model helps on familiar
code and hurts on new families, because the pool's weight is tuned on familiar families. A gate can recover the
better approach on each split when its detector works, and on this benchmark the detector's job is easy: it detects
each family's fingerprint. A benchmark with held-out families built only from familiar code tokens would test it
properly.

#### Cost, not accuracy.
The read-out that matches labels best is not the one that costs least. Decoding the same distributions by expected
cost removes most of the regret on familiar code, and removes the advantage RL training appeared to give; an
evaluation that compares training methods has to hold the read-out fixed, or optimize it for each. The label itself
is not the cheapest request: one CPU cell below the busiest window is often cheaper, which is why our first release,
scored against the label, reported negative regret, though real pods show that the throttling this relies on costs
more than the fluid model says. And the ranking on new code moves with the price of delay, the cost of a failure,
the escalation policy and the throttle model. A benchmark for this decision has to score money, say what a failure
costs, and show which conclusions survive when those prices change.

# Limitations {#sec:limitations}

#### The tasks.
The workloads are synthetic. They use real libraries and real code paths, but the tasks are generated, the data is
random, and runs take seconds to minutes. Several families have only a handful of distinct programs, so most of the
familiar-family test split repeats training code. The seven held-out families were chosen by hand, two of them are
DuckDB families from different corpora, and only DuckDB is a library the training families never import. The code
names the family through task names, function names and input schemas; the neutral-name test removes only the
first. The people who wrote the generators also wrote the tree features and the rules. Inputs are random data whose
compressibility is the same across tasks, which flatters rules that read bytes; a per-task compression factor costs
the rules' cold start 6--7 points on familiar code and does not reorder the unseen comparison (@sec:res-robust).

#### The labels.
`ru_maxrss` exceeds the container cgroup's charge, so a third to two fifths of the memory labels above the bottom
cell are at least a cell larger than the cgroup needs, and 43% of plain pods one cell below their label run
(@sec:sim2real); on tmpfs stagings a mapped input may be counted twice. Process pools are labelled by their largest
process, so their pods fail at the label (two of 100 real pods in the first probe, nine of 225 in the second). DuckDB
sizes its own memory limit to 80% of the container's, and spills. RightSizeMem has no per-second CPU series, so its
throttling is modelled from mean cores, and its CPU label is the noisy part of a re-measure (3.1 regret points of
test--retest noise, against 0.8 for RightSizeCPU). The Job labels and the Job history are derived from the workload
measurement with the same accounting, and were checked on 100 runs in real pods, 176 in one pod and 300 more in plain
pods; no Flyte pod was run with its limit at its label, and GPU runs were not re-measured as Jobs. Most multi-GPU
runs were censored because the cluster had no capacity for them, single-GPU runs that outgrew a T4 were measured on
an L40S, and fits on unmeasured machines are modelled, so the GPU labels above a T4 rest partly on the fit model;
excluding the pods whose label device was modelled lowers every approach's unseen regret by 6--7 points and swaps no
separable pair.

#### The evaluation.
The cost model uses list prices with no spot discounts or bin-packing, and every approach was tuned at a retry penalty
of 1. We varied its constants afterwards (@sec:res-robust), and the unseen ranking between rules-sized and the best
trained approach moves with the delay price, the escalation policy and the throttle model. The simulator's throttle
model is optimistic below the busiest window and its failure line is a cell strict for many pods (@sec:sim2real); a
recalibrated re-score is pending. The k8s-2 tables and the later analyses use two versions of the scorer that differ
on GPU pods by up to 0.8 points (@sec:cost). History in the benchmark is an oracle history; rebuilt from the rules'
own requests it costs rules-sized about a point, and the language models' self-generated history was not rebuilt.
Each run is sized afresh, which a deployment that sizes a task once would not do (@sec:problem). Through k8s-2, the
Job URIs carried a run index that reveals a failed earlier run for 1.9% of evaluated Job pods (2.9% of unseen, 6.4%
of unseen GPU pods); later prompts hash it. Generalization to new kinds of code rests on seven families for the
language models and on 33 for the trees and rules, so family-clustered intervals on the unseen split are wide. The
unseen split is also a reused holdout: it has been scored in every round since the first RightSize Bench release, and
several design choices were made after its results were seen, namely the gate's members and its distance signal,
reading the gate's outer member by decoding, the rules-sized baseline, scoring against the cheapest request rather
than the label, the history router, and the expected-cost read-out. No interval accounts for that adaptive analysis.
The private holdout (@sec:res-private) does for one comparison, but it has seven families, all on CPU nodes, written
by the same people as the training families, and one look; its result is about half as large under the recalibrated
scorer. The RL model's calibration temperature sits at its search bound, and validation
regret would choose a different one. We trained three times, enough to show that rankings on new code within about
ten points are not stable and not enough to bound that variation; intervals on three-training means do not include
training variance. The zero-shot model was scored once, on 130 test and 150 unseen Job pods.

# Conclusion {#sec:conclusion}

RightSize Bench scores the request a scheduler makes before a Kubernetes pod runs, by its simulated cost against
the cheapest request, across 33 families of task code submitted both as raw Jobs and through Flyte. Checking its
labels in real pods fixed two errors and measured Flyte's runtime at about 70\,MiB; replaying requests in real pods
showed that labels should come from the container's cgroup peak and that the simulator under-prices throttling
below the busiest window. Gradient-boosted trees pooled with a small decision model have the lowest mean per-pod
regret on familiar programs at new sizes, 12% over three trainings (31% in total dollars), though by family they
cannot be separated from two other trained approaches, and the decision model reads the manifest. Read out by
expected cost, the supervised model alone does better still, and the gain we had credited to RL training came from
its read-out. On held-out families, holding out each of the 33 families in turn puts a careful rule well ahead of
the trees. Whether it is ahead of the language models depends on the read-out, on the cost model's constants (it
leads in 82% of the space we sampled with the read-outs validation chose, and 64% with the expected-cost read-out)
and on whether cost is simulated or measured, where real pods favour the rule. Re-priced without re-tuning, the rule
has the lowest regret on held-out families when retries cost 5 to 20 times more, clustered by task but not by
family, and when a failed Job is resubmitted by a person instead of retried with doubled memory. On seven new
families kept private and scored once under a pre-registered protocol, trees that predict a correction to the rule
and are read out by expected cost beat it on every family, by 12 points in simulation and about 7 under the
recalibrated scorer. Training on 33 more families, at the same row budget, makes the trees and the decision model
read by expected cost better on families they have not seen (by 28 and 11 points), but not the residual trees, and the
trees get worse on the old held-out families (@sec:res-k8s3). The open problems are GPU families and families written by other people for a private holdout,
a benchmark whose held-out code does not announce itself through new tokens, and a simulator calibrated in real
pods. The factory
that builds the benchmark is public, and the dataset and the models will be released with it.

<!-- file: sections/appendix.tex -->
# Task families {#app:families}

@Tab:families lists every family with its resource driver and one sample input,
rendered as an approach sees it (seed 7). "Unseen" families are held out of training
and validation. "Sharded" families spread over every visible GPU. Lines is the
length of the sample's function body.

::: table [h] {#tab:families}
```latex
\centering\small
```
The 33 task families.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_families}}
```
:::

@Tab:vocab shows how distinct each family's code is. Every family renders exactly one function name, and every
held-out family has core tokens that no other family uses: `.fetchall` and `ledger_path` for DuckDB in
RightSizeCPU, `.df` in RightSizeMem; `.ReadOptions`, `block_size=` and `use_threads=` for `pyarrow_csv`;
`.cdist`, `.topk` and `largest=` for `knn_search`; `caches` and `prompts_path` for `llm_generate`;
`.SparseAdam`, `RowSharded` and `sparse=` for `recsys_train`; and `.bincount` and `minlength=` for
`image_batch`. The held-out families share 0.54--0.85 of their core vocabulary with the training families, against
a median of 0.77 for a training family's share with the other training families, so they are no more lexically new
than the training families are to each other. What sets each family apart is a small fingerprint of its own
tokens, which is what the gate's code-token distance detects (@sec:res-gate).

::: table [h] {#tab:vocab}
```latex
\centering\small
```
How distinct each family's code is. Programs: distinct task programs among the family's regenerated tasks, before
the usability filter (so `torch_train` shows 340 where its usable runs have 327). Core tokens: identifiers,
attributes, keywords and short string constants that appear in at least 20% of a sample of the family's tasks
(60 regenerated tasks per family). Shared with training: the share of those core tokens that also appear in the core
of some training family other than this one. Every family renders a single function name.
```latex
\begin{tabular}{@{}llrrr@{}}
\toprule
corpus & family & programs & core tokens & shared with training \\
\midrule
RightSizeMem & \code{csv\_chunked} & 16 & 26 & 0.65 \\
 & \code{jsonl\_records} & 4 & 33 & 0.67 \\
 & \code{numpy\_linalg} & 14 & 35 & 0.77 \\
 & \code{pandas\_groupby} & 117 & 48 & 0.58 \\
 & \code{pandas\_join} & 8 & 36 & 0.53 \\
 & \code{polars\_pipeline} & 9 & 31 & 0.77 \\
 & \code{python\_grouping} & 3 & 24 & 0.50 \\
 & \code{sklearn\_fit} & 35 & 38 & 0.79 \\
 & \code{tfidf\_text} & 18 & 33 & 0.58 \\
 & \code{torch\_train} & 340 & 75 & 0.69 \\
 & \code{duckdb\_sql (unseen)} & 76 & 19 & 0.63 \\
 & \code{image\_batch (unseen)} & 8 & 35 & 0.74 \\
\midrule
RightSizeCPU & \code{io\_bound} & 60 & 30 & 0.83 \\
 & \code{mixed\_phases} & 36 & 26 & 0.96 \\
 & \code{numpy\_blas} & 72 & 42 & 0.67 \\
 & \code{pandas\_serial} & 12 & 42 & 0.71 \\
 & \code{polars\_groupby} & 45 & 37 & 0.81 \\
 & \code{process\_pool} & 71 & 32 & 0.72 \\
 & \code{python\_threadpool} & 48 & 33 & 0.73 \\
 & \code{sklearn\_ensemble} & 118 & 35 & 0.86 \\
 & \code{torch\_cpu} & 129 & 47 & 0.98 \\
 & \code{duckdb\_sql (unseen)} & 45 & 24 & 0.54 \\
 & \code{pyarrow\_csv (unseen)} & 30 & 32 & 0.62 \\
\midrule
RightSizeGPU & \code{blocked\_gemm} & 30 & 37 & 0.86 \\
 & \code{cnn\_train} & 368 & 71 & 0.90 \\
 & \code{encoder\_infer} & 405 & 57 & 0.74 \\
 & \code{gpt\_train} & 482 & 100 & 0.89 \\
 & \code{lm\_finetune} & 492 & 113 & 0.82 \\
 & \code{loader\_bound} & 206 & 78 & 0.79 \\
 & \code{mlp\_tabular} & 426 & 70 & 0.99 \\
 & \code{knn\_search (unseen)} & 36 & 40 & 0.70 \\
 & \code{llm\_generate (unseen)} & 417 & 92 & 0.85 \\
 & \code{recsys\_train (unseen)} & 339 & 87 & 0.76 \\
\bottomrule
\end{tabular}
```
:::

# A complete prompt {#app:prompt}

The prompt every language-model approach reads, here for the init-tmpfs Job of a
k8s-2 test task. The init container's memory limit is 281\,Mi: 256\,Mi plus the
25\,MiB it stages onto the memory-backed volume. A Flyte pod's prompt shows the task
module in place of `job.py` and the manifest, and reports history peaks with the
runtime included.

\noindent**\small System**
\lstinputlisting[style=prompt]{figures/prompt_system.txt}
\noindent**\small User**
\lstinputlisting[style=prompt]{figures/prompt_user.txt}

# Hyperparameters and tuned settings {#app:hyper}

::: table [h] {#tab:hyper}
```latex
\centering\small
```
Settings. Tuned values are seed 1's; where a value is at the edge of the grid it was searched over, the
grid is given.
```latex
\begin{tabular}{@{}llp{0.58\linewidth}@{}}
\toprule
approach & setting & value \\
\midrule
static & quantiles (tuned) & memory 0.9 (3\,Gi), CPU 0.5 (1.25 cores), from \{0.5, 0.75, 0.9, 0.95\} \\
rules & margins (tuned) & memory 1.5, CPU 1.0, GPU 1.0; first-run GPU quantile 0.5 \\
rules-sized & cold start (tuned) & $512\,\text{MiB} + 4\times$ input MiB (512 is the grid's largest base); margin 1.5 with history \\
trees & quantile models & 19 per axis, $\tau=0.05\ldots0.95$; 300 rounds, lr 0.06, 31 leaves; $\theta=0.3$ (the grid's smallest) \\
zero-shot & generation & 27B Qwen (vLLM), temperature 0; 8,192 tokens free-form, or 256 tokens JSON-schema constrained; 16 concurrent requests \\
decision & torso & Qwen3-1.7B, LoRA $r$ 16, $\alpha$ 32 on q, k, v, o, gate, up, down; prompt $\le$ 3,072 tokens \\
decision & head & shared LayerNorm; per axis $W_q, W_k$: 2,048 $\to$ 256 \\
decision & optimization & 1 epoch over 27,936 rows (2 epochs over 13,968 for single-pod-type ablations); batch 8$\times$2; AdamW $2\times10^{-4}$ (LoRA) / $10^{-3}$ (head); 5\% warm-up, cosine; the three cross-entropies summed with equal weight \\
decision & calibration & $T$ = 1.09 / 1.04 / 1.04 (memory / CPU / GPU); seed 2: 1.14 / 1.14 / 1.09; seed 3: 1.04 / 1.09 / 1.09; $\theta=0.3$ \\
RL & group-normalized REINFORCE & $K=16$, 6,000 prompts, 1 epoch, batch 8$\times$2, AdamW $3\times10^{-5}$ / $10^{-4}$, KL $\beta$ 0.05, reward cap 20 (fixed, not tuned) \\
RL & calibration & $T$ = 5.0 / 5.0 / 5.0, the top of the search range $[0.3, 5]$ (seed 2's GPU: 4.13); validation regret would choose 1.0 for the decoded read-out \\
pools & $w$ on trees (tuned) & $\times$ decision 0.5; $\times$ RL 0.6 (seed 3: 0.8); $\times$ Job-only 0.6 (seed 2: 0.4); $\times$ Flyte-only 0.4; $\theta=0.3$ \\
gate & signal & kNN, $k=10$, Euclidean on train-standardized features; $q=0.95$ of validation \\
cost & constants & CPU node: 0.02\,h per attempt, 8 attempts; GPU node: 0.05\,h per attempt, 4 attempts in the k8s-2 tables and 6 in the later analyses; OOM and delay penalties 1 (in label-request costs); no-GPU failure 0.05\,h \\
\bottomrule
\end{tabular}
```
:::

# Runs {#app:runs}

Every cluster run behind this paper is listed below. They ran in the project
`resource-tuner-model-factory` on Union's demo cluster, <https://demo.hosted.unionai.cloud>. The three corpora were built in earlier rounds:
RightSizeMem v2 (`rsb-v2-corpus-2`), RightSizeCPU big-1 (`rsc-big-1`) and
RightSizeGPU big-2 (`rsg-big2-1`).

```latex
\begin{table}[h]
\centering\small
\begin{tabular}{@{}lp{0.68\linewidth}@{}}
\toprule
run & what \\
\midrule
\code{rt-k8sprobe-1} & staging probe: boto3 footprint and throughput, tmpfs charging \\
\code{rt-k8sval-2} & 176 runs as a Flyte task and as \code{job.py}, as sibling processes in one pod \\
\code{rt-k8spod-pilot-1..3} & real-pod probe pilots: LimitRange CPU limits, harness fixes, init-tmpfs failures found \\
\code{rt-k8spod-1} & real-pod probe: 100 runs, about 480 pods (\cref{sec:validation}) \\
\code{rsk-k8s-1}, \code{rsk-k8s-1-gate} & the first release (180\,MiB runtime, flat init containers), two trainings \\
\code{rsk-k8s-2} & k8s-2, seed 1: every approach, the counterfactual and the name test \\
\code{rsk-k8s-2-s2}, \code{-s3} & k8s-2, seeds 2 and 3: every approach except zero-shot \\
\code{rt-paper-k2s*} & exports of every request per pod, for the offline analysis \\
\code{rt-paper-k2s1-audit} & code audit: which test tasks repeat a training program, and what each family imports \\
\code{rt-hub-k8s-2-*} & staging the release for the Hugging Face Hub (\cref{sec:release}); not yet pushed \\
\code{rt-paper-k2s*-probs} & every model's per-pod distributions, requests and costs, for the re-analysis \\
\code{rt-osim-*} & re-pricing under one changed constant at a time (\cref{sec:res-robust}) \\
\code{rt-omet-*} & metrics, families, program clusters and the code-lookup baseline \\
\code{rt-o12-*} & read-outs, temperatures and the counterfactual re-scored (\cref{sec:res-decode}) \\
\code{rt-olofo-*} & every family held out in turn, compressibility, OOM control (\cref{sec:res-lofo,sec:res-oom}) \\
\code{rt-ocost-*} & the constant space, escalation, self-generated history (\cref{sec:res-robust,sec:res-cold}) \\
\code{rt-k8sval-3-*} & replaying requests in about 1,300 plain pods, and 669 more for throughput (\cref{sec:sim2real}) \\
\bottomrule
\end{tabular}
\end{table}
```

# Supporting tables {#app:extra}

::: table [h] {#tab:gap}
```latex
\centering\small
```
The difference between a run's Job pod and its Flyte pod, paired on the same runs
(Job minus Flyte, in percentage points), for seed 1.
```latex
\input{generated/tab_gap}
```
:::

::: table [h] {#tab:pairs}
```latex
\centering\small
```
Test pairs of a run's Flyte pod and its Job pod on CPU nodes ({{pairsN|3,950}} pairs, of
which {{pairsMoved|29.9}}% have different labels). The first three columns give the share of
moved pairs where the request moved the same way as the label; "unmoved, kept" gives the
share of unmoved pairs where the request also stayed the same.
```latex
\input{generated/tab_pairs}
```
:::

::: table [h] {#tab:names}
```latex
\centering\small
```
Regret (%) on the counterfactual's first runs and their real Jobs, with the
task's own name and with a neutral one, for seed 1. No model was retrained. These pods exist only inside the
counterfactual station, so this table's regret is measured against the label request, as the station scored it.
```latex
\input{generated/tab_names}
```
:::

::: table [h] {#tab:staging}
```latex
\centering\small
```
Job regret (%) on test CPU-node pods, by staging, for seed 1.
```latex
\input{generated/tab_staging}
```
:::

::: table [h] {#tab:readouts}
```latex
\centering\small
```
Both read-outs of each trained model, Job and Flyte regret (%) for seed 1. Validation (Job and Flyte pods
together) chooses the read-out the leaderboard reports.
```latex
\input{generated/tab_readouts}
```
:::

::: table [h] {#tab:corpus}
```latex
\centering\small
```
Job regret (%) by corpus, for seed 1.
```latex
\input{generated/tab_corpus}
```
:::

::: table [h] {#tab:zs}
```latex
\centering\small
```
Every approach on the zero-shot model's sample: 130 test and 150 unseen Job pods, seed 1.
```latex
\input{generated/tab_zs}
```
:::

::: table [h] {#tab:cf}
```latex
\centering\small
```
The staging counterfactual for seed 1, as scored by the counterfactual station. "Moved, right": among
pairs whose label moved when the volume switched from disk to tmpfs, the share where the memory request moved the
same way. "Unmoved, kept": among pairs whose label stayed, the share where the request stayed. "Fetcher moved":
the first measure for a switch from an init container to boto3.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_cf}}
```
:::

# The re-analysis in detail {#app:reanalysis}

The tables below support @sec:res-lead to @sec:res-oom. They are three-training means under the six-attempt
scorer unless a caption says otherwise: each pod's regret ratio is averaged over the three trainings before the
cluster bootstrap, so the intervals do not include training variance. The zero-shot model ran once.

::: table [h] {#tab:seencorpus}
```latex
\centering\small
```
Job regret (%) on test pods whose task code appears in training (seen) and on those whose code does
not (new), by corpus, with the number of pods in each cell.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_o6_seen_corpus}}
```
:::

::: table [h] {#tab:clusters}
```latex
\centering\small
```
Test Job regret (%) with 95% intervals clustered by task (2,186 clusters), by program (1,107) and by
family (26).
```latex
\input{generated/tab_o6_clusters}
```
:::

::: table [h] {#tab:risk}
```latex
\centering\small
```
Companions to @tab:metrics, Job pods. Capped: regret with each pod's cost ratio capped at 20. Geo: geometric-mean
regret. OOM 1st: share of pods whose first attempt is OOM-killed. Exhaust: share that exhaust their attempts under
the six-attempt scorer, and (exh. HEAD) under the four-attempt scorer of the k8s-2 tables. GPU/CPU: share of CPU
tasks given a GPU.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_o4_risk}}
```
:::

::: table [h] {#tab:axis}
```latex
\centering\small
```
Where the regret sits, Job pods: the regret each approach loses when one axis at a time is set to the
cheapest request's cell. The three need not sum to the total.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_o21_axis}}
```
:::

::: table [h] {#tab:calib}
```latex
\centering\small
```
Calibration of each model's distributions against the label cell, Job pods: negative log-likelihood (nats),
expected calibration error (%), and the share of labels inside the central 80% and 95% intervals; for GPU need, the
Brier score of needing a GPU at all. RL is at its fitted temperature, the top of its search range.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_o21_calib}}
```
:::

::: table [h] {#tab:cold3}
```latex
\centering\small
```
Job regret (%) on first runs and on runs with history, with intervals clustered by task on test and by
family on unseen.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_o22_cold}}
```
:::

::: table [h] {#tab:sens3}
```latex
\centering\small
```
Job regret (%) when each OOM retry costs 5 or 20 times the label request's cost, with intervals clustered by
task on test and by family on unseen.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_o22_sens}}
```
:::

::: table [h] {#tab:famtest}
```latex
\centering\small
```
Job regret (%) by family on the test split. Bold: the lowest in the row. The last row is each approach's
worst family.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_o5_family_test}}
```
:::

::: table [h] {#tab:famunseen}
```latex
\centering\small
```
Job regret (%) by family on the unseen split. Bold: the lowest in the row. The last row is each approach's
worst family.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_o5_family_unseen}}
```
:::

::: table [h] {#tab:zsdollar}
```latex
\centering\small
```
Mean and dollar regret (%) of every approach on the zero-shot model's sample (130 test and 150 unseen Job
pods), seed 1, six-attempt scorer; on unseen the dollar regret has an interval clustered by family.
```latex
\input{generated/tab_o4_zs}
```
:::

::: table [h] {#tab:lofofam}
```latex
\centering\small
```
Every family held out in turn (@sec:res-lofo), Job regret (%), six-attempt scorer. Nested: refit without the
family, every choice re-made by an inner family-grouped cross-validation. Chosen: the approach the inner
cross-validation deploys ("router": rules-sized on runs with history, the trees-to-rules-sized gate otherwise).
Flat: the paper's protocol, choices made on validation. $^*$One of the seven unseen families.
```latex
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lrrrrrlrr@{}}
\toprule
& \multicolumn{6}{c}{nested} & \multicolumn{2}{c}{flat} \\
\cmidrule(lr){2-7}\cmidrule(l){8-9}
family & static & rules & rules-sized & trees & chosen & which & rules-sized & trees \\
\midrule
\code{cpu:duckdb\_sql}$^*$ & 114.1 & 17.4 & 17.4 & 15.0 & 17.4 & rules-sized & 17.4 & 11.8 \\
\code{cpu:io\_bound} & 213.5 & 499.0 & 452.8 & 574.5 & 452.8 & router & 452.8 & 540.8 \\
\code{cpu:mixed\_phases} & 52.1 & 24.7 & 24.7 & 15.5 & 24.7 & router & 24.7 & 18.6 \\
\code{cpu:numpy\_blas} & 163.2 & 17.8 & 17.9 & 43.3 & 17.9 & router & 17.9 & 44.9 \\
\code{cpu:pandas\_serial} & 23.2 & 5.7 & 5.7 & 13.5 & 5.7 & router & 5.7 & 22.2 \\
\code{cpu:polars\_groupby} & 126.7 & 14.2 & 14.4 & 46.1 & 31.3 & router & 14.4 & 54.8 \\
\code{cpu:process\_pool} & 127.2 & 20.2 & 20.2 & 13.9 & 20.2 & router & 20.2 & 23.9 \\
\code{cpu:pyarrow\_csv}$^*$ & 158.1 & 32.3 & 31.6 & 152.7 & 31.6 & router & 31.6 & 162.7 \\
\code{cpu:python\_threadpool} & 126.5 & 53.0 & 53.0 & 380.0 & 53.0 & router & 53.0 & 328.1 \\
\code{cpu:sklearn\_ensemble} & 132.0 & 10.6 & 10.6 & 14.7 & 10.6 & router & 10.6 & 13.2 \\
\code{cpu:torch\_cpu} & 192.5 & 3.5 & 12.5 & 27.4 & 12.5 & router & 12.5 & 25.1 \\
\code{gpu:blocked\_gemm} & 147.6 & 44.2 & 44.2 & 40.9 & 44.2 & rules-sized & 44.2 & 40.9 \\
\code{gpu:cnn\_train} & 157.0 & 28.6 & 28.6 & 39.9 & 28.6 & rules-sized & 28.6 & 39.2 \\
\code{gpu:encoder\_infer} & 144.1 & 21.8 & 21.8 & 32.1 & 21.8 & rules-sized & 21.8 & 32.2 \\
\code{gpu:gpt\_train} & 153.3 & 26.5 & 26.5 & 34.7 & 26.5 & rules-sized & 26.5 & 30.8 \\
\code{gpu:knn\_search}$^*$ & 125.5 & 24.2 & 24.2 & 52.2 & 24.2 & rules-sized & 24.2 & 47.5 \\
\code{gpu:llm\_generate}$^*$ & 233.8 & 99.2 & 99.2 & 86.8 & 99.2 & rules-sized & 99.2 & 121.8 \\
\code{gpu:lm\_finetune} & 231.6 & 98.8 & 98.8 & 103.5 & 98.8 & rules-sized & 98.8 & 91.4 \\
\code{gpu:loader\_bound} & 100.5 & 0.0 & 0.0 & 0.0 & 0.0 & rules-sized & 0.0 & 0.0 \\
\code{gpu:mlp\_tabular} & 129.2 & 15.0 & 15.0 & 19.2 & 15.0 & rules-sized & 15.0 & 22.6 \\
\code{gpu:recsys\_train}$^*$ & 161.3 & 45.0 & 45.0 & 350.3 & 45.0 & rules-sized & 45.0 & 159.0 \\
\code{mem:csv\_chunked} & 22.0 & 27.5 & 23.5 & 12.3 & 23.5 & router & 23.5 & 12.4 \\
\code{mem:duckdb\_sql}$^*$ & 28.7 & 45.1 & 46.3 & 32.1 & 46.1 & gate & 46.3 & 17.0 \\
\code{mem:image\_batch}$^*$ & 80.1 & 119.8 & 55.9 & 49.3 & 55.9 & router & 55.9 & 52.5 \\
\code{mem:jsonl\_records} & 39.2 & 44.7 & 27.4 & 93.2 & 27.4 & router & 27.4 & 97.9 \\
\code{mem:numpy\_linalg} & 84.3 & 94.8 & 48.3 & 48.1 & 47.9 & router & 55.2 & 102.7 \\
\code{mem:pandas\_groupby} & 28.4 & 45.1 & 26.8 & 15.1 & 26.8 & router & 26.8 & 12.3 \\
\code{mem:pandas\_join} & 21.8 & 32.6 & 19.9 & 42.3 & 19.9 & gate & 19.9 & 43.3 \\
\code{mem:polars\_pipeline} & 43.8 & 54.7 & 38.4 & 27.9 & 34.9 & router & 38.4 & 35.5 \\
\code{mem:python\_grouping} & 18.5 & 21.2 & 11.2 & 22.3 & 11.2 & gate & 11.2 & 26.0 \\
\code{mem:sklearn\_fit} & 34.7 & 37.0 & 35.3 & 14.3 & 35.3 & gate & 35.3 & 19.7 \\
\code{mem:tfidf\_text} & 79.5 & 73.4 & 96.0 & 224.7 & 96.0 & gate & 101.7 & 220.1 \\
\code{mem:torch\_train} & 93.6 & 61.8 & 111.8 & 120.4 & 111.8 & gate & 111.8 & 127.1 \\
\bottomrule
\end{tabular}}
```
:::
