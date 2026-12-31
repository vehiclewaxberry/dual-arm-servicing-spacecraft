"""Comparison VLA / VLW Baselines for Benchmarking and Ablation Studies.

Implements:
  1. `ACTChunkingPolicy` (BC / ACT Action-Chunking Baseline): Direct deterministic/CVAE-style
     MLP-Transformer chunk regression without Flow Matching or Latent World Model.
  2. `FlowVLANoWM` (Flow-Matching VLA without World Model): Same multi-view vision-language
     backbone + OT-CFM flow head, but NO world-model representation regularization and
     NO inference-time counterfactual guidance.
  3. `StaticWorldVLA` (WorldVLA without Dynamic Assembly Graph G_k & Momentum Conservation):
     Has a latent world model and counterfactual rollout selection, but masks out the growing
     truss graph G_k (assumes stationary initial topology G_0) and omits L_mom. Directly tests
     Theorem 1 (multi-step dynamics drift as assembled truss topology grows).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .topo_vlw import (
    ACTION_DIM,
    CHUNK_HORIZON,
    LANG_DIM,
    STATE_DIM,
    ConditionalFlowMatchingHead,
    SpatialSoftmaxCNN,
    TopoVLWConfig,
    TopoVLWModel,
)


class StandardBatchNormCNN(nn.Module):
    """Standard BatchNorm2d CNN backbone used in conventional terrestrial BC/ACT policies."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 4)),
        )
        self.proj = nn.Sequential(
            nn.Linear(24 * 12 * 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )

    def forward(self, rgb_multiview: torch.Tensor) -> torch.Tensor:
        B, V, C, H, W = rgb_multiview.shape
        feat = self.conv(rgb_multiview.reshape(B * V, C, H, W))
        return self.proj(feat.reshape(B, -1))


class ACTChunkingPolicy(nn.Module):
    """Action-Chunking BC/ACT Baseline (direct multi-step action chunk regression)."""

    def __init__(self, chunk_horizon: int = CHUNK_HORIZON, action_dim: int = ACTION_DIM):
        super().__init__()
        self.chunk_horizon = chunk_horizon
        self.action_dim = action_dim
        self.vis_enc = StandardBatchNormCNN(out_dim=64)
        self.mlp = nn.Sequential(
            nn.Linear(64 + STATE_DIM + LANG_DIM, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, chunk_horizon * action_dim),
        )

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        v = self.vis_enc(batch["rgb"])
        x = torch.cat([v, batch["state"], batch["lang"]], dim=-1)
        pred = self.mlp(x)
        target = batch["action_chunk"].reshape(pred.shape[0], -1)
        succ_w = batch.get("expert_succ_mask", torch.ones((pred.shape[0],), device=pred.device, dtype=pred.dtype)).unsqueeze(-1)
        denom = succ_w.sum() * target.shape[-1] + 1e-6
        loss = ((pred - target).abs() * succ_w).sum() / denom + 0.5 * ((pred - target).pow(2) * succ_w).sum() / denom
        return {"total": loss, "cfm": loss, "wm_state": torch.zeros_like(loss), "mom": torch.zeros_like(loss)}

    @torch.no_grad()
    def predict_action_chunk(self, obs_tensors: dict[str, np.ndarray], device: torch.device, **_: object) -> np.ndarray:
        self.eval()
        rgb = torch.as_tensor(obs_tensors["rgb"], dtype=torch.float32, device=device).unsqueeze(0)
        state = torch.as_tensor(obs_tensors["state"], dtype=torch.float32, device=device).unsqueeze(0)
        lang = torch.as_tensor(obs_tensors["lang"], dtype=torch.float32, device=device).unsqueeze(0)
        v = self.vis_enc(rgb)
        out = self.mlp(torch.cat([v, state, lang], dim=-1))[0]
        return out.reshape(self.chunk_horizon, self.action_dim).cpu().numpy()


class FlowVLANoWM(nn.Module):
    """Flow-Matching VLA Baseline WITHOUT Latent World Model or Counterfactual Guidance."""

    def __init__(self, cfg: TopoVLWConfig | None = None):
        super().__init__()
        self.cfg = cfg or TopoVLWConfig()
        self.vis_enc = SpatialSoftmaxCNN(out_dim=64)
        self.state_enc = nn.Sequential(
            nn.Linear(STATE_DIM, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.lang_enc = nn.Sequential(nn.Linear(LANG_DIM, 32), nn.SiLU())
        flat_act = self.cfg.chunk_horizon * self.cfg.action_dim
        self.flow_head = ConditionalFlowMatchingHead(64 + 96 + 32, flat_act)

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cond = torch.cat([
            self.vis_enc(batch["rgb"]),
            self.state_enc(batch["state"]),
            self.lang_enc(batch["lang"]),
        ], dim=-1)
        a_gt = batch["action_chunk"].reshape(cond.shape[0], -1)
        tau = torch.rand((cond.shape[0], 1), device=cond.device, dtype=cond.dtype)
        eps = torch.randn_like(a_gt) * 0.35
        a_tau = (1.0 - tau) * eps + tau * a_gt
        v_pred = self.flow_head(a_tau, tau, cond)
        succ_w = batch.get("expert_succ_mask", torch.ones((cond.shape[0],), device=cond.device, dtype=cond.dtype)).unsqueeze(-1)
        loss = ((v_pred - (a_gt - eps)).pow(2) * succ_w).sum() / (succ_w.sum() * a_gt.shape[-1] + 1e-6)
        z = torch.zeros_like(loss)
        return {"total": loss, "cfm": loss, "wm_state": z, "mom": z}

    @torch.no_grad()
    def predict_action_chunk(self, obs_tensors: dict[str, np.ndarray], device: torch.device, **_: object) -> np.ndarray:
        self.eval()
        rgb = torch.as_tensor(obs_tensors["rgb"], dtype=torch.float32, device=device).unsqueeze(0)
        state = torch.as_tensor(obs_tensors["state"], dtype=torch.float32, device=device).unsqueeze(0)
        lang = torch.as_tensor(obs_tensors["lang"], dtype=torch.float32, device=device).unsqueeze(0)
        cond = torch.cat([self.vis_enc(rgb), self.state_enc(state), self.lang_enc(lang)], dim=-1)
        flat_dim = self.cfg.chunk_horizon * self.cfg.action_dim
        a = torch.zeros((1, flat_dim), device=device)
        dt_flow = 1.0 / float(self.cfg.flow_steps)
        for s_idx in range(self.cfg.flow_steps):
            tau = torch.full((1, 1), (s_idx + 0.5) * dt_flow, device=device)
            a = a + self.flow_head(a, tau, cond) * dt_flow
        return a[0].reshape(self.cfg.chunk_horizon, self.cfg.action_dim).cpu().numpy()


class StaticWorldVLA(TopoVLWModel):
    """Static-Topology WorldVLA Ablation Baseline (WITHOUT Dynamic Assembly Graph G_k & L_mom).

    Identical parameter count to `TopoVLWModel`, except the graph input is frozen to the
    empty initial topology G_0 (zero adjacency, zero added mass) and L_mom is disabled.
    Directly isolates the contribution of dynamic graph conditioning e(G_k) + L_mom (Theorem 1).
    """

    @staticmethod
    def _zero_graph(
        node_feats: torch.Tensor, adj: torch.Tensor, graph_phys: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nf0 = node_feats.clone()
        nf0[..., 3:] = 0.0  # Mask active node & degree changes
        adj0 = torch.zeros_like(adj)
        gp0 = torch.zeros_like(graph_phys)
        return nf0, adj0, gp0

    def encode(
        self,
        rgb: torch.Tensor,
        state: torch.Tensor,
        lang: torch.Tensor,
        node_feats: torch.Tensor,
        adj: torch.Tensor,
        graph_phys: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nf0, adj0, gp0 = self._zero_graph(node_feats, adj, graph_phys)
        return super().encode(rgb, state, lang, nf0, adj0, gp0)

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        z_t, e_g, cond = self.encode(
            batch["rgb"], batch["state"], batch["lang"],
            batch["node_feats"], batch["adj"], batch["graph_phys"],
        )
        with torch.no_grad():
            z_next_target, _, _ = self.encode(
                batch["rgb_next"], batch["state_next"], batch["lang"],
                batch["node_feats_next"], batch["adj_next"], batch["graph_phys_next"],
            )
        a_gt = batch["action_chunk"].reshape(z_t.shape[0], -1)
        tau = torch.rand((z_t.shape[0], 1), device=z_t.device, dtype=z_t.dtype)
        eps = torch.randn_like(a_gt) * 0.35
        a_tau = (1.0 - tau) * eps + tau * a_gt
        succ_w = batch.get("expert_succ_mask", torch.ones((z_t.shape[0],), device=z_t.device, dtype=z_t.dtype)).unsqueeze(-1)
        loss_cfm = ((self.flow_head(a_tau, tau, cond) - (a_gt - eps)).pow(2) * succ_w).sum() / (succ_w.sum() * a_gt.shape[-1] + 1e-6)

        wm_out = self.world_model(z_t, a_gt, e_g)
        loss_latent = F.mse_loss(wm_out["z_next"], z_next_target)
        loss_state = F.mse_loss(wm_out["pred_state_next"], batch["state_next"])
        loss_jam = F.binary_cross_entropy_with_logits(self.world_model.jam_risk_head(wm_out["z_next"].detach()).squeeze(-1), batch["jam_label"])
        loss_prog = F.mse_loss(wm_out["progress_pred"], batch["progress_target"])
        # Stationary G_0 wheel-rate supervision WITHOUT dynamic G_k or generalized momentum conservation L_mom_cons!
        loss_rw_g0 = 0.20 * F.mse_loss(wm_out["pred_rw_mom"], batch["rw_mom_next"])

        total = 1.60 * loss_cfm + 0.35 * (loss_latent + loss_state) + 0.20 * (loss_jam + loss_prog) + loss_rw_g0
        return {
            "total": total,
            "cfm": loss_cfm,
            "wm_state": loss_state,
            "mom": torch.zeros_like(total),
            "jam": loss_jam,
        }
