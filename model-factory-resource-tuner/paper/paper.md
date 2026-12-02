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
Before a batch pod runs on Kubernetes, someone has to decide how much memory and CPU it gets and whether
it gets a GPU. Too little makes it fail or run slowly, and too much wastes the cluster. We present
RightSize Bench, a benchmark that prices this decision: each request is replayed against a measured run,
failed attempts and throttling included, and its simulated cost is compared with that of the cheapest request
that would have run it. The benchmark has 32,082 measured runs of 33 families of generated Python tasks that
use real libraries, from dataframes and SQL to PyTorch training and sharded language models. Every run appears
twice, as a raw Kubernetes Job whose inputs are staged in one of four ways, and as a task submitted
through Flyte, an orchestrator whose runtime we measure at about 70\,MiB per pod. We checked the derived labels
in about 480 real pods, which found two errors in our first release.

We will release the benchmark with a set of baseline models: gradient-boosted quantile trees, and a 1.7B
decision model whose pointer heads score the request options written in its prompt, trained with
cross-entropy and then with reinforcement learning against the cost. On familiar programs at new sizes,
the trees pooled with the decision model have a mean per-pod regret of {{rTestPoolDec|11.7}}% against the cheapest
request on Job pods, against {{rTestSized|44.5}}% for a rule that scales earlier runs by input size and reads the pod
spec; in total dollars they spend {{dTestPoolDec|30.2}}% more than the cheapest requests, and the trees pooled with the
RL model spend {{dTestPoolRLArg|18.1}}% more. On a 130-pod sample of the same split, a zero-shot 27B model is at
{{zsTestZS|58.5}}% against {{zsTestSized|34.0}}% for the rule. On seven held-out families the trained models degrade
while the rules do not, and no trained approach has a lower mean regret than the rule ({{rUnseenSized|42.7}}%),
though in total dollars the trees cost less ({{dUnseenTrees|86.9}}% against {{dUnseenSized|119.4}}%); with intervals
clustered by the seven families, only the static request separates from the rule. Models trained on Jobs move their memory request
with the volume medium in the manifest about three times in four. {{codeSeenShare|81}}% of the test pods share
their exact code with a training task, so the held-out families are the benchmark's test of new code.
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
   hold the inputs they staged.
3. **A cost-based evaluation.** One cost model covers memory, CPU and GPU together, and regret is
   measured against the cheapest request under that model (@sec:cost). Results carry intervals
   clustered by task and, for held-out families, by family; each approach's read-out is chosen on
   validation, except the gate's outer member; and every trained approach is trained three times.
4. **Baseline models.** Gradient-boosted quantile trees over 209 scheduler-visible features, and a
   decision model that puts three pointer heads on Qwen3-1.7B so that one forward pass scores every option
   written in the prompt, trained with cross-entropy and then with reinforcement learning against the cost
   (@sec:methods). We compare them with static requests, two rules, a zero-shot 27B model, opinion
   pools and a novelty gate (@sec:results).
5. **An open release.** The dataset, with prompts, features and every approach's requests, and the
   trained models, with standalone inference code, will be released on the Hugging Face Hub, and the benchmark
   itself is a Flyte factory that rebuilds only what changed (@sec:release).

The models trained on Jobs read the pod spec: on first runs where only the volume medium changes, they move
their memory request the right way about three times in four. On familiar programs at new sizes the best of them
have a mean per-pod regret of 12--14% against the cheapest request, and spend 18--38% more than the cheapest
requests in total dollars. On held-out families, no trained model has a lower mean regret than a hand-written
rule that scales earlier runs by input size and reads the manifest, though the trees cost less in total.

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
from it only in input sizes and history. By corpus, 90% of RightSizeMem, 97% of RightSizeCPU and 39% of RightSizeGPU
test tasks repeat a training program (shares of regenerated test tasks, before the usability filter). We therefore
call the test split *familiar programs at new sizes*. The remaining {{codeNovelN|960}} test pods are new programs from
familiar families, though a new program typically differs from its nearest training program in one line (a changed
literal such as a width, depth or batch size), and 76% of the regenerated new-program test runs are GPU runs. The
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
peak at the time of `exec`, about 158\,MiB here, which raises about a third of the smaller workloads'
labels by one cell (@sec:validation).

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
\lstinputlisting[language=Python]{figures/ex_flyte.py}
\textbf{\small Job manifest (boto3-tmpfs)}
\lstinputlisting{figures/ex_manifest.yaml}
\end{minipage}\hfill
\begin{minipage}[t]{0.50\linewidth}
\textbf{\small \code{job.py} (boto3 staging)}
\lstinputlisting[language=Python]{figures/ex_job.py}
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
single process but the cgroup counts all of them together. One cell below the label, 25
of the 97 runs that started were OOM-killed.

::: table [tbp] {#tab:limits}
```latex
\centering\small
```
Job pods with the limit at the label cell and one cell below it (rt-k8spod-1).
"Other" is a failure that was not an OOM kill.
```latex
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{at label} & \multicolumn{3}{c}{one cell below} \\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
staging & ran & OOM & other & ran & OOM & other \\
\midrule
init-disk   & 22 & 1 & 0 & 17 & 5 & 1 \\
init-tmpfs  & 30 & 1 & 0 & 24 & 7 & 0 \\
boto3-disk  & 23 & 0 & 0 & 16 & 6 & 1 \\
boto3-tmpfs & 23 & 0 & 0 & 15 & 7 & 1 \\
\bottomrule
\end{tabular}
```
:::

#### Labels are sometimes a cell too generous.
We also compared each corpus label with the job container's measured peak of anonymous
plus shared memory, plus the same 5% headroom (@tab:cells). Depending on the
staging, the label falls in the same cell for 52--68% of runs and within one cell for
91--100%. It is higher for 26--48% of runs and lower for at most 6%. Two things push
labels up. The first is a quirk of `ru_maxrss`: on Linux, the value a parent reads
for its child through `wait4` includes the parent's own high-water mark at the moment
the child calls `exec`, because the kernel carries the old address space's peak into
the new one. The measuring parent in our corpora held about 158\,MiB, so even the smallest
workloads report at least that much. The second is memory-mapped input files, which RSS
counts but the kernel can reclaim; `numpy_linalg` and `image_batch` both map
their inputs. Neither effect makes a run fail at its label, and together they make about a third of
labels one cell larger than necessary. The same comparison explains why 72 of the 97 Job pods
that started one cell below their label still ran: for many of them the label is one cell high.
The simulator of @sec:cost replays the measured need, so the cheapest request it finds
inherits the same bias, and regret is measured against a slightly generous floor.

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
to four attempts. A GPU task given no GPU fails at start and is retried on a T4. A CPU task given a GPU still
runs under its requested memory and CPU, failing or throttling as it would on a CPU node, and pays the whole GPU
node's price whether or not that node could hold the request; since every CPU-node label costs less than a T4,
this cannot make regret negative.

A CPU pod is priced by its dominant share of an `m6i.xlarge` (4 vCPU, 16\,GiB, \$0.192 per hour), that is
$p(m,c) = 0.192\cdot\max(c/4,\ \text{GiB}(m)/16)$, and a GPU pod pays the on-demand price of its machine. Every
attempt pays a start-up overhead: 0.02 hours on a CPU node and 0.05 hours on a GPU node, for image pull, device
initialization and reading inputs. We normalize every run to one nominal hour of work, so that short measured
runs stand in for longer production tasks. A run that exhausts its attempts pays for the attempts it made; this
happens for fewer than 0.4% of evaluated pods for any approach.

Two penalties price time. Each retry adds the cost of running the label request once, which stands for the
delay of running again, and each hour of lateness from throttling adds the same amount per hour. Pricing delay
at the label request's hourly cost is an assumption, not a measured cost of waiting; it ties the price of lateness
to the size of the pod. The label
request's cost is a fixed quantity for each run, so the penalties do not depend on the request being scored.
These defaults match an orchestrator that retries automatically. A raw Job with `backoffLimit: 0` fails and
waits for someone to resubmit it, so @sec:res-sens also scores every approach with retry penalties of 0,
5 and 20. Because costs include these penalties, the "dollars" in this paper are priced dollars, not a cloud
bill.

#### The cheapest request.
For each pod, the benchmark searches the grid for the request with the lowest cost under this model: every
memory and CPU cell with no GPU for a CPU task (272 requests), and every GPU cell for a GPU task. This is the
denominator of regret, and no request can beat it. It is often cheaper than the label, the smallest cell that
fits: asking for one CPU cell below the busiest 15 seconds only throttles that window, and the cores saved over
the rest of the run can cost less than the throttling. The cheapest request therefore throttles CPU on purpose,
and how often that pays depends on the 1-second throttle model and on the delay price above. Against the label, our
first release reported negative regret for some approaches on RightSizeCPU; against the cheapest request, regret is
never negative. The difference is not small: the label costs about 5% more than the cheapest request on average, all
of it on RightSizeCPU rows, and the trees pooled with the decision model have a regret of 6.6% against the label but
{{rTestPoolDec|11.7}}% against the cheapest request on test Job pods.
\iffalse
TODO(round-25 P0.21): give the label-vs-cheapest regret gap by corpus once O-2 has run.
\fi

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
wider intervals. Differences between approaches and between pod types are bootstrapped as paired differences on
the same pods. Variation between trainings is reported separately, across three seeds (@sec:res-seeds).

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
calibrating it against the label is the wrong target, and validation prefers its argmax read-out.

::: figure [tbp] {#alg:grpo}
```latex
\begin{lstlisting}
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
seed would not reproduce a model exactly. The zero-shot model is scored once. Tables show seed 1 with its
bootstrap interval unless they say otherwise, and the leaderboard adds the mean and range over the three seeds.
Seed 1 is the best or tied-best test seed for 6 of the 11 trained read-outs, and on unseen it is the worst seed
for the gate and for decoded RL;
@sec:res-seeds reports all three. @App:runs lists every cluster run.

<!-- file: sections/results.tex -->
# Results {#sec:results}

\input{generated/num_pairs}
\input{generated/num_cf}

We report Job pods first, because they are the plain Kubernetes case, with no orchestrator to absorb mistakes.
Flyte pods follow, and so does the comparison between the two. Numbers are mean per-pod regret in percent against
the cheapest request, seed 1, with 95% intervals clustered by task, unless noted.

## Leaderboard {#sec:res-lead}

@Tab:leaderboard,fig:tradeoff give the main results. On familiar programs at new sizes, the trees pooled
with the decision model are best at {{rTestPoolDec|11.7}}% {{ciTestPoolDec|[10.8, 12.7]}}. The trees pooled with the RL model and read by
argmax ({{rTestPoolRLArg|12.5}}%) cannot be separated from it (paired difference {{vbTestPoolRLArg|+0.8}} points
{{vbTestPoolRLArgCI|[-0.2, +1.9]}}). The gate ({{rTestGate|13.4}}%) and RL read by argmax ({{rTestRLArg|13.5}}%) are about two points behind.
All four are ahead of the trees alone ({{rTestTrees|16.8}}%) and the decision model alone ({{rTestDec|17.9}}%), and far ahead of
the rules ({{rTestSized|44.5}}% for rules-sized, {{rTestRules|49.2}}% for rules). The zero-shot model is at {{rTestZS|58.5}}%
on its 130-pod sample, where rules-sized is at {{zsTestSized|34.0}}% (@sec:res-zs). A static
request costs about twice the cheapest one. In total dollars the order is different: the pooled RL model read by
argmax spends {{dTestPoolRLArg|18.1}}% more than the cheapest requests, the gate {{dTestGate|21.9}}%, and the pooled decision
model, the leader in mean regret, {{dTestPoolDec|30.2}}% (@sec:res-sens).

On the seven held-out families the trained models do worse and the rules do not. Rules-sized goes from
{{rTestSized|44.5}}% to {{rUnseenSized|42.7}}%, the rules from {{rTestRules|49.2}}% to {{rUnseenRules|53.3}}%, and the zero-shot model,
on its sample, from {{rTestZS|58.5}}% to {{rUnseenZS|45.8}}%, while every trained approach loses ground, so the order
changes. Rules-sized ({{rUnseenSized|42.7}}%) and
the gate ({{rUnseenGate|42.8}}%) have the lowest regret, and the gate equals the decoded RL model it routes those pods to.
The read-outs validation chose for the trained models do worse: RL read by argmax reaches {{rUnseenRLArg|50.6}}%, the
decision model {{rUnseenDec|51.9}}%, the pools {{rUnseenPoolDec|61.0}}--{{rUnseenPoolRLArg|84.1}}%, and the trees {{rUnseenTrees|73.8}}%. The
zero-shot model is at {{rUnseenZS|45.8}}% on its smaller sample. Clustered by family, the intervals on this split are
wide: rules-sized spans {{ciFamUnseenSized|[27.8, 60.4]}} and RL read by argmax {{ciFamUnseenRLArg|[22.0, 83.5]}}, and of the approaches in
@tab:leaderboard only the static request is clearly worse than rules-sized. In total dollars on this split, the
trees ({{dUnseenTrees|86.9}}%) spend less than rules-sized ({{dUnseenSized|119.4}}%).

::: table [tbp] {#tab:leaderboard}
```latex
\centering\small
```
Mean per-pod regret (%) on Job pods for seed 1, with 95% intervals clustered by task, and for the unseen split also
by family; regret on Flyte pods; dollar regret on Job pods; and the mean and range of Job regret over three
trainings. Each trained model is shown with the read-out validation chose (@tab:readouts). Bold marks the
approaches whose paired difference from the column's best includes zero; on the unseen split that difference is
clustered by task, not by family. Each split has 5,095 Job pods for test
and 6,416 for unseen. $^\dagger$Zero-shot is scored on a sample of 130 test and 150 unseen Job pods
(@tab:zs) and is not compared for bold.
```latex
\resizebox{\linewidth}{!}{\input{generated/tab_leaderboard}}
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
sized rule on new code.
:::

The gate is the only trained approach near the top on both splits, at a cost of
{{diffTestGatePoolRLArg|+0.9}} points on familiar code {{diffTestGatePoolRLArgCI|[+0.6, +1.3]}} against its familiar-code member and a
saving of {{diffUnseenGatePoolRLArg|-41.4}} points on new code {{diffUnseenGatePoolRLArgCI|[-45.2, -37.6]}}. It does not beat rules-sized on
new code ({{diffUnseenSizedGate|-0.1}} points {{diffUnseenSizedGateCI|[-1.6, +1.3]}}), and its members were chosen with the same held-out
families in view (@sec:res-gate).

## Seen code, new programs and new families {#sec:res-code}

Most familiar-family test tasks are programs the models have seen. {{codeSeenShare|81}}% of test Job pods run code
identical to a training task's, and differ only in input sizes and history. @Tab:code splits the test split
in two. The halves differ in composition as well as in novelty: new programs are mostly one-literal variants, and
mostly GPU (@sec:dataset), so the contrast is partly a contrast between corpora; the rules, which do not read the
code, go from {{seenRules|52.0}}% to {{novelRules|36.7}}%. On the {{codeNovelN|960}} pods with new programs, regret rises for every trained approach. The decision model
goes from {{seenDec|14.0}}% to {{novelDec|34.3}}%. The trees pooled with the RL model and read by argmax barely move
({{seenPoolRLArg|12.4}}% to {{novelPoolRLArg|13.2}}%), and the gate goes from {{seenGate|12.6}}% to {{novelGate|16.8}}%. The held-out families
are the larger step: on new programs from familiar families every trained approach stays within 13--35% of the
cheapest request, while every trained approach is at about 43% or worse on the new families. Rules-sized reads only sizes and the pod spec, so it is the same on both halves.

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
on every seed. A Job-only model trained on as many distinct Job rows as the both-pod-types model saw rows would
separate workload diversity from the twin's information; we have not trained it.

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
though pooling it with Flyte-trained trees does (29.6%, 26.1% and 26.9%). Either way the adapter stays well short
of a model that has seen Jobs (17--20%): platform data matters even when the accounting is known.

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

The models trained on Jobs read the manifest (@fig:counterfactual,tab:cf). When the label moves, the
decision model, the trees, RL and the pools move their request the right way on 72--78% of familiar-code pairs and
64--78% of unseen pairs. The Flyte-only model, which has never seen a manifest, does so on 21%. Static requests and
rules never move, because on a first run they have only fixed defaults. On new code the models overreact: when the
label does not move, which mostly means the staged inputs were small, they still change their request on 57--80% of
unseen pairs. They pick up the fetcher less reliably (31--47% on test), which fits boto3's 48\,MiB only sometimes
crossing a cell.

#### The task's name.
Generated tasks are named after their family (for example `pandas-join`), and the name appears in the code and
the manifest. We re-scored the counterfactual's first runs with each name replaced by a hash, without retraining
(@tab:names). On familiar code, regret changes by less than a point for every trained approach except the
Flyte-only model (+1.8); on new code it rises by 0.5--3.6 points. Only the environment name and the manifest's
`generateName` change: each family's fixed function name, parameter names and input schema stay in place, so the
test bounds the name's effect without removing the family's identity from the code. These pods exist only inside
the counterfactual station, so the regret in @tab:names is measured against the label request, not the cheapest
request, and is not comparable with the other tables.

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

## First runs and runs with history {#sec:res-cold}

First runs are where the approaches differ most (@tab:cold). With history, most trained approaches do well on
familiar code (6--13%), and rules-sized reaches 16.8%. On first runs the rules lose most of their accuracy
(72--82%), while the pooled decision model holds at 16.4%. On new code, history does most of the work: on new
families with history, rules-sized (16.9%) beats every trained approach by 6--21 points (23.3--37.6%), because
scaling the nearest earlier run by input size is a strong prior when a task's runs differ only in size. The
benchmark's history is noiseless and uncensored (@sec:problem), which favours that prior. Without history, no
approach does well on new code; the best are the zero-shot model, on its sample, and the gate.

::: table [tbp] {#tab:cold}
```latex
\centering\small
```
Job regret (%) on first runs and on runs with history, for seed 1.
```latex
\input{generated/tab_cold}
```
:::

## Dollars and the price of a retry {#sec:res-sens}

Mean per-pod regret counts every pod equally, while dollar regret is dominated by large jobs, and the two rank
the approaches differently. On familiar code the pooled RL model read by argmax has the lowest dollar regret,
{{dTestPoolRLArg|18.1}}% more than the cheapest requests in total, followed by the gate at {{dTestGate|21.9}}%; the pooled
decision model, which leads in mean regret, spends {{dTestPoolDec|30.2}}% more. On new code the trees have the lowest
dollar regret of the leaderboard's full-split approaches ({{dUnseenTrees|86.9}}%, against {{dUnseenSized|119.4}}% for rules-sized),
because they size the largest jobs better even though their mean regret is among the worst; the pool built on the
Job-only decision model, an ablation, is lower still ({{dUnseenPoolDecJob|80.7}}%), and zero-shot's {{dUnseenZS|30.5}}% is on
its 150-pod sample only. The trees cost \${{usdUnseenTrees|959}} per 1,000 unseen Job
runs, against \${{usdUnseenSized|1,126}} for rules-sized, \${{usdUnseenGate|1,177}} for the gate, and \${{usdCheapUnseen|513}} for the
cheapest requests.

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
({{sdFamTwentyUnseenSizedGateCI|[-263.7, +15.9]}}). For teams that run raw Jobs without retries, the evidence favours a rule that scales
by input size and reads the manifest on code nobody has seen before, and does not rule out the trained models.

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

## Three trainings {#sec:res-seeds}

The static request, both rules and the trees give identical results on every seed. The trained models vary, more on
new code than on familiar code (@tab:seeds). On familiar code the top is stable: the pooled decision model ranges
from {{loTestPoolDec|11.7}}% to {{hiTestPoolDec|12.0}}% and RL read by argmax from {{loTestRLArg|13.1}}% to {{hiTestRLArg|13.6}}%. The pooled RL
model read by argmax ranges from {{loTestPoolRLArg|12.1}}% to {{hiTestPoolRLArg|17.5}}%. On new code, the decision model ranges from
{{loUnseenDec|48.3}}% to {{hiUnseenDec|60.7}}% and the pooled RL model read by argmax from {{loUnseenPoolRLArg|83.5}}% to
{{hiUnseenPoolRLArg|116.0}}%, while the gate varies least ({{loUnseenGate|38.7}}--{{hiUnseenGate|42.8}}%). Rankings on new code within about
ten points of each other are not stable across trainings.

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
predictions, is no longer evaluated on new tasks; this release has no private held-out set.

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
measurement repeats the first one's biases.

#### What a model learns from Jobs.
A model trained on Jobs reads the manifest. It changes its memory request when the volume medium changes, on first
runs where nothing else gives the staging away. Flyte tasks add little to that model's accuracy on Jobs, and a
Flyte-only model transfers poorly; an adapter that applies the accounting helps only when it can also see the run's
Flyte task. For a team that submits pods both ways, the practical advice is to train on the pods it actually runs.

#### Familiar code, new programs and new families.
The benchmark separates three levels of novelty, and the models handle them differently. Most familiar-family test
tasks repeat a training program at a new input size, which every trained approach handles well. New programs from
familiar families cost the decision model the most and the pooled RL model almost nothing. New families cost every
trained approach, and there no trained approach has a lower mean regret than a rule that reads input sizes and the
pod spec, though the trees cost less in total dollars. Pooling the
trees with a language model helps on familiar code and hurts on new families, because the pool's weight is tuned
on familiar families. A gate can recover the better approach on each split when its detector works, and on this
benchmark the detector's job is easy. A benchmark with held-out families built only from familiar code tokens
would test it properly.

#### Cost, not accuracy.
The read-out that matches labels best is not the one that costs least. Cost-aware decoding over-asks memory on purpose. The
label itself is not the cheapest request: one CPU cell below the busiest window is often cheaper, which is why
our first release, scored against the label, reported negative regret. And the ranking on new code flips when
retries get expensive. A benchmark for this
decision has to score money, and it has to say what a failure costs.

# Limitations {#sec:limitations}

#### The tasks.
The workloads are synthetic. They use real libraries and real code paths, but the tasks are generated, the data is
random, and runs take seconds to minutes. Several families have only a handful of distinct programs, so most of the
familiar-family test split repeats training code. The seven held-out families were chosen by hand, two of them are
DuckDB families from different corpora, and only DuckDB is a library the training families never import. The code
names the family through task names, function names and input schemas; the neutral-name test removes only the
first. The people who wrote the generators also wrote the tree features and the rules.

#### The labels.
The `ru_maxrss` floor and memory-mapped inputs make about a third of memory labels one cell larger than needed;
on tmpfs stagings a mapped input may be counted twice. Process pools are labelled by their largest process, which is
why two of 100 real pods failed at their label. RightSizeMem has no per-second CPU series, so its throttling is
modelled from mean cores. The Job labels and the Job history are derived from the workload measurement with the
same accounting, and were checked on 100 runs in real pods and 176 in one pod; no Flyte pod was run with its limit at
its label, and GPU runs were not re-measured as Jobs. Most multi-GPU runs were censored because the cluster had no
capacity for them, single-GPU runs that outgrew a T4 were measured on an L40S, and fits on unmeasured machines are
modelled, so the GPU labels above a T4 rest partly on the fit model.

#### The evaluation.
The cost model uses list prices with no spot discounts or bin-packing, and every approach was tuned at a retry penalty
of 1; we re-priced fixed requests at other penalties without re-tuning. Delay is priced at the label request's hourly
cost and throttling with a 1-second fluid model, and neither was varied. Generalization to new kinds of code rests on
seven families, so family-clustered intervals on the unseen split are wide. The unseen split is also a reused
holdout: it has been scored in every round since the first RightSize Bench release, and several design choices were made
after its results were seen, namely the gate's members and its distance signal, reading the gate's outer member
by decoding, the rules-sized baseline, and scoring against the cheapest request rather than the label. No interval
accounts for that adaptive analysis. The RL model's calibration temperature sits at its search bound. We trained three times,
enough to show that rankings on new code within about ten points are not stable and not enough to bound that
variation. The zero-shot model was scored once, on 130 test and 150 unseen Job pods.

# Conclusion {#sec:conclusion}

RightSize Bench scores the request a scheduler makes before a Kubernetes pod runs, by its simulated cost against
the cheapest request, across 33 families of task code submitted both as raw Jobs and through Flyte. Checking its
labels in real pods fixed two errors and measured Flyte's runtime at about 70\,MiB. Gradient-boosted trees pooled
with a small decision model have a mean per-pod regret of 12% on familiar programs at new sizes (30% in total
dollars), and the decision model reads the manifest. On held-out families no model we trained has a lower mean
regret than a careful rule, though the trees cost less in total dollars. Re-priced without re-tuning, the rule
has the lowest regret on held-out families when retries cost 5 to 20 times more, clustered by task; clustered by
family, that difference is not resolved. The open problems are new programs and new families, and a benchmark
whose held-out code does not announce itself through new tokens. The factory that builds the benchmark is public,
and the dataset and the models will be released with it.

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
\lstinputlisting{figures/prompt_system.txt}
\noindent**\small User**
\lstinputlisting{figures/prompt_user.txt}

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
RL & calibration & $T$ = 5.0 / 5.0 / 5.0, the top of the search range $[0.3, 5]$ (seed 2's GPU: 4.13) \\
pools & $w$ on trees (tuned) & $\times$ decision 0.5; $\times$ RL 0.6 (seed 3: 0.8); $\times$ Job-only 0.6 (seed 2: 0.4); $\times$ Flyte-only 0.4; $\theta=0.3$ \\
gate & signal & kNN, $k=10$, Euclidean on train-standardized features; $q=0.95$ of validation \\
cost & constants & CPU node: 0.02\,h per attempt, 8 attempts; GPU node: 0.05\,h per attempt, 4 attempts; OOM and delay penalties 1 (in label-request costs); no-GPU failure 0.05\,h \\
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
