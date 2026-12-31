"""Topo-VLW: Dual-Scale Mega-Truss Topology-Conditioned Momentum-Conserving Vision-Language-World Model.

Core neural components:
  1. `DualScaleMegaTrussGAT` (`AssemblyGraphGAT`): 2-layer Masked Graph Attention Network over
     the 8-node dual-scale mega-truss graph G_k = (V_k, E_k) (macro 10m+ ULSS sectors + active
     frontier stations with spatially-varying modal stiffness, ring-closure jumps, and 3D sub-module inertia),
     producing embedding e(G_k) and FiLM dynamics modulators (gamma, beta).
  2. `SpatialSoftmaxCNN`: Shared spatial-softmax CNN across 3 onboard RGB cameras
     (`cam_bus_overview`, `cam_wrist_A`, `cam_wrist_B`) with illumination-invariant GroupNorm.
  3. `GraphMomentumWorldModel`: Latent kinodynamic transition model f_theta(z_t, A_t, e(G_k))
     regularized by Coupled Spacecraft–ULSS Generalized Angular Momentum Conservation (L_mom)
     + jam-risk & assembly-progress heads.
  4. `ConditionalFlowMatchingHead`: Optimal-Transport Conditional Flow Matching (OT-CFM)
     13-D multi-station action-chunk generator enhanced at inference by Counterfactual World-Model Guidance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from orbital_truss_env.features import (
    ACT_AXIAL_B,
    ACT_LEAD,
    ACT_WPGATE,
    ACTION_DIM,
    CHUNK_HORIZON,
    GRAPH_PHYS_DIM,
    IDX_HELD_B,
    IDX_IMP_XY_START,
    LANG_DIM,
    NODE_DIM,
    STATE_DIM,
)


@dataclass
class TopoVLWConfig:
    latent_dim: int = 128
    graph_dim: int = 64
    chunk_horizon: int = CHUNK_HORIZON
    action_dim: int = ACTION_DIM
    flow_steps: int = 8
    guidance_candidates: int = 7
    guidance_lr: float = 0.035


class DualScaleMegaTrussGAT(nn.Module):
    """2-Layer Masked Graph Attention Network over growing 8-node dual-scale mega-truss G_k = (V_k, E_k)."""

    def __init__(self, in_dim: int = NODE_DIM, phys_dim: int = GRAPH_PHYS_DIM, hidden_dim: int = 48, out_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.att1 = nn.Linear(2 * hidden_dim, 1, bias=False)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.att2 = nn.Linear(2 * hidden_dim, 1, bias=False)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 2 + phys_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def _gat_layer(self, h: torch.Tensor, mask: torch.Tensor, fc: nn.Linear, att: nn.Linear) -> torch.Tensor:
        Wh = fc(h)
        B, N, H = Wh.shape
        hi = Wh.unsqueeze(2).expand(B, N, N, H)
        hj = Wh.unsqueeze(1).expand(B, N, N, H)
        e = F.leaky_relu(att(torch.cat([hi, hj], dim=-1)).squeeze(-1), 0.2)
        e = e.masked_fill(mask <= 0.0, -1e9)
        alpha = F.softmax(e, dim=-1)
        return F.elu(torch.bmm(alpha, Wh))

    def forward(self, node_feats: torch.Tensor, adj: torch.Tensor, graph_phys: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(adj.shape[-1], device=adj.device, dtype=adj.dtype).unsqueeze(0)
        mask = torch.clamp(adj + eye, 0.0, 1.0)
        h1 = self._gat_layer(node_feats, mask, self.fc1, self.att1)
        h2 = self._gat_layer(h1, mask, self.fc2, self.att2) + h1
        pooled = torch.cat([h2.mean(dim=1), h2.max(dim=1).values, graph_phys], dim=-1)
        return self.readout(pooled)


AssemblyGraphGAT = DualScaleMegaTrussGAT


class SpatialSoftmaxCNN(nn.Module):
    """Illumination-invariant GroupNorm + Spatial-Softmax visual backbone for 3 RGB cameras."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(6, 24),
            nn.SiLU(),
            nn.Conv2d(24, 24, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(6, 24),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(24 * 2 * 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, rgb_multiview: torch.Tensor) -> torch.Tensor:
        B, V, C, H, W = rgb_multiview.shape
        x = rgb_multiview.reshape(B * V, C, H, W)
        feat = self.conv(x)
        _, K, Hf, Wf = feat.shape
        prob = F.softmax(feat.reshape(B * V, K, Hf * Wf), dim=-1).reshape(B * V, K, Hf, Wf)
        gy = torch.linspace(-1.0, 1.0, Hf, device=feat.device, dtype=feat.dtype).view(1, 1, Hf, 1)
        gx = torch.linspace(-1.0, 1.0, Wf, device=feat.device, dtype=feat.dtype).view(1, 1, 1, Wf)
        exp_x = (prob * gx).sum(dim=(-2, -1))
        exp_y = (prob * gy).sum(dim=(-2, -1))
        coords = torch.cat([exp_x, exp_y], dim=-1).reshape(B, V * K * 2)
        return self.proj(coords)


class GraphMomentumWorldModel(nn.Module):
    """Topology-FiLM-Modulated Latent Kinodynamic World Model with Momentum Conservation Head."""

    def __init__(self, latent_dim: int = 128, graph_dim: int = 64, flat_act_dim: int = CHUNK_HORIZON * ACTION_DIM):
        super().__init__()
        self.film = nn.Linear(graph_dim, 2 * latent_dim)
        self.dyn_net = nn.Sequential(
            nn.Linear(latent_dim + flat_act_dim + graph_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, latent_dim),
        )
        self.mom_head = nn.Sequential(
            nn.Linear(latent_dim + graph_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 6),
        )
        self.state_pred_head = nn.Linear(latent_dim, STATE_DIM)
        self.jam_risk_head = nn.Sequential(nn.Linear(latent_dim, 48), nn.SiLU(), nn.Linear(48, 1))
        self.progress_head = nn.Sequential(nn.Linear(latent_dim, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(
        self, z_t: torch.Tensor, flat_action_chunk: torch.Tensor, e_graph: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        gamma, beta = self.film(e_graph).chunk(2, dim=-1)
        dz = self.dyn_net(torch.cat([z_t, flat_action_chunk, e_graph], dim=-1))
        z_next = z_t + (1.0 + 0.25 * torch.tanh(gamma)) * dz + 0.15 * beta
        mom_out = self.mom_head(torch.cat([z_next, e_graph], dim=-1))
        return {
            "z_next": z_next,
            "pred_state_next": self.state_pred_head(z_next),
            "pred_rw_mom": mom_out[:, 0:3],
            "pred_sys_angmom": mom_out[:, 3:6],
            "jam_logit": self.jam_risk_head(z_next).squeeze(-1),
            "progress_pred": self.progress_head(z_next).squeeze(-1),
        }


class ConditionalFlowMatchingHead(nn.Module):
    """OT-CFM Continuous Vector Field v_phi(A_tau, tau | z_t, e(G_k), lang)."""

    def __init__(self, cond_dim: int, flat_act_dim: int = CHUNK_HORIZON * ACTION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(flat_act_dim + cond_dim + 16, 320),
            nn.LayerNorm(320),
            nn.SiLU(),
            nn.Linear(320, 320),
            nn.LayerNorm(320),
            nn.SiLU(),
            nn.Linear(320, flat_act_dim),
        )
        freqs = torch.arange(1, 9, dtype=torch.float32) * np.pi
        self.register_buffer("freqs", freqs)

    def _time_embed(self, tau: torch.Tensor) -> torch.Tensor:
        ang = tau * self.freqs.unsqueeze(0)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def forward(self, a_tau: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_emb = self._time_embed(tau)
        return self.net(torch.cat([a_tau, t_emb, cond], dim=-1))


class TopoVLWModel(nn.Module):
    """Full Dual-Scale Mega-Truss Topology-Conditioned Vision-Language-World Model (`Topo-VLW`)."""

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
        self.graph_enc = DualScaleMegaTrussGAT(
            in_dim=NODE_DIM, phys_dim=GRAPH_PHYS_DIM, hidden_dim=48, out_dim=self.cfg.graph_dim
        )

        self.fusion = nn.Sequential(
            nn.Linear(64 + 96 + 32 + self.cfg.graph_dim, self.cfg.latent_dim),
            nn.LayerNorm(self.cfg.latent_dim),
            nn.SiLU(),
        )
        flat_act = self.cfg.chunk_horizon * self.cfg.action_dim
        self.world_model = GraphMomentumWorldModel(self.cfg.latent_dim, self.cfg.graph_dim, flat_act)
        self.flow_head = ConditionalFlowMatchingHead(self.cfg.latent_dim + self.cfg.graph_dim + 32, flat_act)

    def encode(
        self,
        rgb: torch.Tensor,
        state: torch.Tensor,
        lang: torch.Tensor,
        node_feats: torch.Tensor,
        adj: torch.Tensor,
        graph_phys: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v = self.vis_enc(rgb)
        s = self.state_enc(state)
        l = self.lang_enc(lang)
        g = self.graph_enc(node_feats, adj, graph_phys)
        z = self.fusion(torch.cat([v, s, l, g], dim=-1))
        cond = torch.cat([z, g, l], dim=-1)
        return z, g, cond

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

        # 1. OT-CFM Conditional Flow Matching Action Loss
        tau = torch.rand((z_t.shape[0], 1), device=z_t.device, dtype=z_t.dtype)
        eps = torch.randn_like(a_gt) * 0.35
        a_tau = (1.0 - tau) * eps + tau * a_gt
        v_pred = self.flow_head(a_tau, tau, cond)
        succ_w = batch.get("expert_succ_mask", torch.ones((z_t.shape[0],), device=z_t.device, dtype=z_t.dtype)).unsqueeze(-1)
        loss_cfm = ((v_pred - (a_gt - eps)).pow(2) * succ_w).sum() / (succ_w.sum() * a_gt.shape[-1] + 1e-6)

        # 2. Topology-Conditioned Latent & Physical State World-Model Loss
        wm_out = self.world_model(z_t, a_gt, e_g)
        loss_latent = F.mse_loss(wm_out["z_next"], z_next_target)
        loss_state = F.mse_loss(wm_out["pred_state_next"], batch["state_next"])

        # 3. Generalized Momentum Conservation Loss (gated to plume-free zero-RCS fine assembly frames!)
        rcs_mag = batch["action_chunk"][:, :, 0:3].abs().amax(dim=(1, 2))
        plume_free_w = (rcs_mag < 0.02).float().unsqueeze(-1)
        pf_denom = plume_free_w.sum() * 3.0 + 1e-6
        loss_rw = F.mse_loss(wm_out["pred_rw_mom"], batch["rw_mom_next"])
        loss_sys = F.mse_loss(wm_out["pred_sys_angmom"], batch["sys_angmom_next"])
        tot_next_pred = wm_out["pred_sys_angmom"] + wm_out["pred_rw_mom"]
        tot_curr = batch["sys_angmom"] + batch["rw_mom"]
        loss_mom_cons = ((tot_next_pred - tot_curr).pow(2) * plume_free_w).sum() / pf_denom
        loss_mom = loss_rw + loss_sys + 1.5 * loss_mom_cons

        # 4. Jam Risk & Progress Prediction Loss
        loss_jam = F.binary_cross_entropy_with_logits(
            self.world_model.jam_risk_head(wm_out["z_next"].detach()).squeeze(-1), batch["jam_label"]
        )
        loss_prog = F.mse_loss(wm_out["progress_pred"], batch["progress_target"])

        total = 2.50 * loss_cfm + 0.25 * (loss_latent + loss_state) + 0.75 * loss_mom + 0.12 * (loss_jam + loss_prog)
        return {
            "total": total,
            "cfm": loss_cfm,
            "wm_state": loss_state,
            "mom": loss_mom,
            "jam": loss_jam,
        }

    @torch.no_grad()
    def predict_action_chunk(
        self,
        obs_tensors: dict[str, np.ndarray],
        device: torch.device,
        use_wm_guidance: bool = True,
    ) -> np.ndarray:
        """Sample H_a x 13 multi-station action chunk via Flow Matching ODE + Counterfactual World-Model Guidance."""
        self.eval()
        K = self.cfg.guidance_candidates if use_wm_guidance else 1
        rgb = torch.as_tensor(obs_tensors["rgb"], dtype=torch.float32, device=device).unsqueeze(0)
        state = torch.as_tensor(obs_tensors["state"], dtype=torch.float32, device=device).unsqueeze(0)
        lang = torch.as_tensor(obs_tensors["lang"], dtype=torch.float32, device=device).unsqueeze(0)
        nf = torch.as_tensor(obs_tensors["node_feats"], dtype=torch.float32, device=device).unsqueeze(0)
        adj = torch.as_tensor(obs_tensors["adj"], dtype=torch.float32, device=device).unsqueeze(0)
        gp = torch.as_tensor(obs_tensors["graph_phys"], dtype=torch.float32, device=device).unsqueeze(0)

        z_t, e_g, cond = self.encode(rgb, state, lang, nf, adj, gp)
        flat_dim = self.cfg.chunk_horizon * self.cfg.action_dim

        a_mean = torch.zeros((1, flat_dim), device=device)
        dt_flow = 1.0 / float(self.cfg.flow_steps)
        for s_idx in range(self.cfg.flow_steps):
            tau = torch.full((1, 1), (s_idx + 0.5) * dt_flow, device=device)
            a_mean = a_mean + self.flow_head(a_mean, tau, cond) * dt_flow

        if K > 1:
            z_rep = z_t.expand(K, -1)
            g_rep = e_g.expand(K, -1)
            a_rs = a_mean.view(1, self.cfg.chunk_horizon, self.cfg.action_dim).repeat(K, 1, 1)

            is_positive_insert = (
                (float(obs_tensors["state"][IDX_HELD_B]) > 0.5)
                and (float(a_mean[0, ACT_WPGATE].item()) < 0.5)
                and (float(a_mean[0, ACT_AXIAL_B].item()) > 0.20)
            )
            if not is_positive_insert:
                best_a = a_mean[0]
            else:
                imp_xy = torch.as_tensor(
                    obs_tensors["state"][IDX_IMP_XY_START : IDX_IMP_XY_START + 2],
                    dtype=torch.float32,
                    device=device,
                )
                imp_norm = float(torch.linalg.norm(imp_xy).item())
                seat_boosts = [0.00, 0.10, 0.18, 0.25, 0.30, 0.22, 0.28]
                lead_scales = [1.00, 0.96, 0.92, 0.88, 0.85, 0.90, 0.86]
                relief_gains = [0.00, 0.00, 0.025, 0.045, 0.020, 0.035, 0.055]
                for ki in range(1, K):
                    a_rs[ki, :, ACT_AXIAL_B] = torch.clamp(
                        a_rs[ki, :, ACT_AXIAL_B] + seat_boosts[ki % len(seat_boosts)], 0.18, 0.618
                    )
                    a_rs[ki, :, ACT_LEAD] = torch.clamp(
                        a_rs[ki, :, ACT_LEAD] * lead_scales[ki % len(lead_scales)], 0.12, 1.00
                    )
                    if imp_norm > 0.18:
                        rg = relief_gains[ki % len(relief_gains)]
                        a_rs[ki, :, 6] = torch.clamp(a_rs[ki, :, 6] - rg * imp_xy[0], -1.0, 1.0)
                        a_rs[ki, :, 7] = torch.clamp(a_rs[ki, :, 7] - rg * imp_xy[1], -1.0, 1.0)

                a = torch.clamp(a_rs.view(K, flat_dim), -1.15, 1.15)
                wm = self.world_model(z_rep, a, g_rep)
                jam_prob = torch.sigmoid(wm["jam_logit"])
                rw_peak_est = wm["pred_rw_mom"].abs().max(dim=-1).values
                rw_over = F.relu(rw_peak_est - 0.0365) * 28.0
                dev_from_mean = (a - a[0:1]).pow(2).mean(dim=-1)
                score = wm["progress_pred"] - 1.35 * jam_prob - rw_over - 1.10 * dev_from_mean
                best_idx = int(torch.argmax(score).item())
                best_a = a[best_idx]
        else:
            best_a = a_mean[0]

        return best_a.reshape(self.cfg.chunk_horizon, self.cfg.action_dim).cpu().numpy()
