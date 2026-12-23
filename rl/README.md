# Reinforcement Learning (TODO)

Stage-2 **Multi-step RL (MSRL)** of ViCo is not released yet.

Planned contents (TODO):

- Multi-step RL training loop for the coder–verifier reflection trajectories
- Counterfactual baseline / hierarchical Shapley value credit assignment across
  decision cycles and sub-steps (reflection vs. coding)
- Consistency-based reward (style / geometry / semantic alignment) used for
  large-scale training
- Training configs and evaluation scripts

The Stage-1 self-supervised warm-up (dataset + SFT trajectory synthesis) is
available under `vico/data` and `vico/sft`; the released trajectory data lives at
<https://www.modelscope.cn/datasets/Pay4Begger/vico-trajectory>.
