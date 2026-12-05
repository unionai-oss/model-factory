"""RL families (CPU).

The design (r4 §3) lists four: ``rl_replay_buffer`` (lazy_commit), ``rl_ppo``
(phase_alternation), ``mcts_selfplay`` (tree_growth), ``evolution_strategies`` (population);
reserve ``rl_vector_env``. None is implemented yet: each is a ``make(rng) -> dict`` plus a
``Family(..., category="rl")`` entry in ``FAMILIES`` below, following ``fam_agentic.agent_context``
and the contract in ``kit``'s docstring.
"""

from __future__ import annotations

from .kit import Family

FAMILIES: tuple[Family, ...] = ()
