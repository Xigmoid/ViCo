"""Stage-2 RL (GRPO via verl) for ViCo.

The training loop lives in :mod:`vico.rl.agent_loop` and requires ``verl`` plus
the GPU stack (``torch``, ``transformers``, ``vllm``, ``opencv-python``).  This
package itself is intentionally import-light so the dataset and SFT tooling keep
working without those dependencies; import submodules directly, e.g.::

    python -m vico.rl.prepare_data --help
    python -m vico.rl.eval --help
"""
