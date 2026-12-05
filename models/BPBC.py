import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.Adapter import SASRecPLUS, Bert4RecPLUS, GRU4RecPLUS
from models.utils import FastCalibrationLoss


class BPBCMixin:
    """Base-preserving boundary calibration for LLM-enhanced recommenders."""

    def _init_bpbc(self, args):
        self.bpbc_alpha = float(getattr(args, "bpbc_candcalib_alpha", 0.0))
        self.bpbc_num = int(getattr(args, "bpbc_candcalib_num", 16))
        self.bpbc_pool = int(getattr(args, "bpbc_candcalib_pool", 128))
        self.bpbc_dim = int(getattr(args, "bpbc_candcalib_dim", 64))
        self.bpbc_temp = float(getattr(args, "bpbc_candcalib_temp", 1.0))
        self.bpbc_warmup_steps = int(getattr(args, "bpbc_candcalib_warmup_steps", 0))
        self.bpbc_ramp_steps = int(getattr(args, "bpbc_candcalib_ramp_steps", 0))
        self.bpbc_delta_cap = float(getattr(args, "bpbc_candcalib_delta_cap", 0.0))
        self.bpbc_delta_l2 = float(getattr(args, "bpbc_candcalib_delta_l2", 0.0))
        self.bpbc_gap_cutoff = float(getattr(args, "bpbc_candcalib_gap_cutoff", 2.5))
        self.bpbc_gap_temp = float(getattr(args, "bpbc_candcalib_gap_temp", 1.0))
        self.bpbc_boundary_low = float(getattr(args, "bpbc_candcalib_boundary_low", 0.0))
        self.bpbc_boundary_high = float(getattr(args, "bpbc_candcalib_boundary_high", 0.0))
        self.bpbc_boundary_temp = float(getattr(args, "bpbc_candcalib_boundary_temp", 1.0))
        self.bpbc_min_pop = float(getattr(args, "bpbc_candcalib_min_pop", 0.0))
        self.bpbc_max_pop = float(getattr(args, "bpbc_candcalib_max_pop", 0.0))
        self.bpbc_pop_temp = float(getattr(args, "bpbc_candcalib_pop_temp", 0.5))

        self.bpbc_tail_alpha = float(getattr(args, "bpbc_tailrescue_alpha", 0.0))
        self.bpbc_tail_num = int(getattr(args, "bpbc_tailrescue_num", self.bpbc_num))
        self.bpbc_tail_pool = int(getattr(args, "bpbc_tailrescue_pool", self.bpbc_pool))
        self.bpbc_tail_dim = int(getattr(args, "bpbc_tailrescue_dim", self.bpbc_dim))
        self.bpbc_tail_temp = float(getattr(args, "bpbc_tailrescue_temp", 1.0))
        self.bpbc_tail_delta_cap = float(getattr(args, "bpbc_tailrescue_delta_cap", 0.0))
        self.bpbc_tail_delta_l2 = float(getattr(args, "bpbc_tailrescue_delta_l2", 0.0))
        self.bpbc_tail_max_pop = float(getattr(args, "bpbc_tailrescue_max_pop", 10.0))
        self.bpbc_tail_pop_temp = float(getattr(args, "bpbc_tailrescue_pop_temp", 0.5))
        self.bpbc_tail_gap_cutoff = float(getattr(args, "bpbc_tailrescue_gap_cutoff", 0.0))
        self.bpbc_tail_gap_temp = float(getattr(args, "bpbc_tailrescue_gap_temp", 1.0))
        self.bpbc_tail_warmup_steps = int(getattr(args, "bpbc_tailrescue_warmup_steps", 0))
        self.bpbc_tail_ramp_steps = int(getattr(args, "bpbc_tailrescue_ramp_steps", 0))

        self.register_buffer("_bpbc_train_steps", torch.zeros((), dtype=torch.long), persistent=False)
        self._load_item_popularity(getattr(args, "bpbc_item_pop_file", ""))

        self.filter_init_modules.extend(
            ["bpbc_query", "bpbc_item", "bpbc_mlp", "bpbc_tail_query", "bpbc_tail_item", "bpbc_tail_mlp"]
        )
        self.bpbc_query = nn.Linear(self.hidden_size, max(1, self.bpbc_dim), bias=False)
        self.bpbc_item = nn.Linear(self.hidden_size, max(1, self.bpbc_dim), bias=False)
        self.bpbc_mlp = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))

        self.bpbc_tail_query = nn.Linear(self.hidden_size, max(1, self.bpbc_tail_dim), bias=False)
        self.bpbc_tail_item = nn.Linear(self.hidden_size, max(1, self.bpbc_tail_dim), bias=False)
        self.bpbc_tail_mlp = nn.Sequential(nn.Linear(6, 24), nn.GELU(), nn.Linear(24, 1))

        nn.init.xavier_uniform_(self.bpbc_query.weight)
        nn.init.xavier_uniform_(self.bpbc_item.weight)
        nn.init.xavier_uniform_(self.bpbc_tail_query.weight)
        nn.init.xavier_uniform_(self.bpbc_tail_item.weight)
        nn.init.zeros_(self.bpbc_mlp[-1].weight)
        nn.init.zeros_(self.bpbc_mlp[-1].bias)
        nn.init.zeros_(self.bpbc_tail_mlp[-1].weight)
        nn.init.zeros_(self.bpbc_tail_mlp[-1].bias)

    def _load_item_popularity(self, pop_file):
        pop = torch.ones(self.item_num + 2, dtype=torch.float32)
        if pop_file and os.path.exists(pop_file):
            with open(pop_file, "r") as f:
                raw_pop = json.load(f)
            for key, value in raw_pop.items():
                try:
                    item_id = int(key)
                    if 0 <= item_id < pop.numel():
                        pop[item_id] = max(float(value), 0.0)
                except (TypeError, ValueError):
                    continue
        self.register_buffer("bpbc_item_pop", pop, persistent=False)
        self.register_buffer("bpbc_log_pop_scale", torch.log1p(torch.max(pop)).clamp_min(1.0), persistent=False)

    def _ramped_weight(self, alpha, warmup_steps, ramp_steps):
        if alpha <= 0:
            return 0.0
        step = int(self._bpbc_train_steps.item())
        if warmup_steps > 0 and step <= warmup_steps:
            return 0.0
        if ramp_steps <= 0:
            return alpha
        ramp_step = max(0, step - warmup_steps)
        return alpha * min(1.0, ramp_step / max(1, ramp_steps))

    def _bpbc_weight(self):
        if self.bpbc_delta_cap <= 0:
            return 0.0
        return self._ramped_weight(self.bpbc_alpha, self.bpbc_warmup_steps, self.bpbc_ramp_steps)

    def _bpbc_tail_weight(self):
        if self.bpbc_tail_delta_cap <= 0:
            return 0.0
        return self._ramped_weight(self.bpbc_tail_alpha, self.bpbc_tail_warmup_steps, self.bpbc_tail_ramp_steps)

    def _bpbc_sequence_features(self, seq, positions):
        try:
            return self.log2feats(seq, positions)
        except TypeError:
            return self.log2feats(seq)

    def _bpbc_final_feature(self, seq, positions):
        return self._bpbc_sequence_features(seq, positions)[:, -1, :]

    @staticmethod
    def _bpbc_target_items(pos):
        return pos if pos.dim() == 1 else pos[:, -1]

    def _sample_candidate_pool(self, seq, target_items, pool_num):
        pool = torch.randint(1, self.item_num + 1, (target_items.shape[0], pool_num), device=seq.device)
        for _ in range(2):
            conflict = pool.eq(target_items.unsqueeze(1))
            conflict = conflict | (pool.unsqueeze(-1) == seq.unsqueeze(1)).any(dim=-1)
            if not conflict.any():
                break
            pool = torch.where(
                conflict,
                torch.randint(1, self.item_num + 1, pool.shape, device=seq.device),
                pool,
            )
        return pool

    def _hard_candidates(self, seq, target_items, final_feat, neg_num, pool_num):
        pool = self._sample_candidate_pool(seq, target_items, max(neg_num, pool_num))
        pool_embs = self._get_embedding(pool).detach()
        pool_logits = (pool_embs * final_feat.unsqueeze(1)).sum(dim=-1)
        hard_idx = torch.topk(pool_logits, k=max(1, neg_num), dim=-1).indices
        return torch.gather(pool, 1, hard_idx)

    def _pop_gate(self, candidates, min_pop, max_pop, temp, dtype, device):
        if min_pop <= 0 and max_pop <= 0:
            return None
        pop = self.bpbc_item_pop[candidates.long()].to(dtype=dtype, device=device)
        log_pop = torch.log1p(pop)
        gate = torch.ones_like(log_pop)
        if min_pop > 0:
            cutoff = torch.log1p(torch.tensor(min_pop, dtype=dtype, device=device))
            gate = gate * torch.sigmoid((log_pop - cutoff) / max(temp, 1e-6))
        if max_pop > 0:
            cutoff = torch.log1p(torch.tensor(max_pop, dtype=dtype, device=device))
            gate = gate * torch.sigmoid((cutoff - log_pop) / max(temp, 1e-6))
        return gate

    def _semantic_scores(self, final_feat, item_embs, query_layer, item_layer):
        query = F.normalize(query_layer(final_feat), dim=-1)
        item = F.normalize(item_layer(item_embs), dim=-1)
        return (query.unsqueeze(1) * item).sum(dim=-1)

    def _bpbc_features_and_gate(self, final_feat, item_embs, candidates, base_logits):
        logits = base_logits.detach()
        z = (logits - logits.mean(dim=1, keepdim=True)) / logits.std(dim=1, keepdim=True).clamp_min(1e-6)
        gap = logits.max(dim=1, keepdim=True).values - logits
        gap_scaled = gap / max(self.bpbc_gap_cutoff, 1e-6)
        boundary_gate = torch.sigmoid((self.bpbc_gap_cutoff - gap) / max(self.bpbc_gap_temp, 1e-6))
        pop = self.bpbc_item_pop[candidates.long()].to(dtype=logits.dtype, device=logits.device)
        log_pop = torch.log1p(pop) / self.bpbc_log_pop_scale.to(dtype=logits.dtype, device=logits.device).clamp_min(1e-6)
        emb_norm = item_embs.detach().norm(dim=-1) / (self.hidden_size ** 0.5)
        semantic = self._semantic_scores(final_feat.detach(), item_embs.detach(), self.bpbc_query, self.bpbc_item)
        semantic = semantic - semantic.mean(dim=1, keepdim=True)
        tailness = 1.0 - log_pop
        features = torch.stack(
            [z, gap_scaled, boundary_gate, log_pop, emb_norm, semantic, tailness * semantic, z * semantic],
            dim=-1,
        )
        pop_gate = self._pop_gate(
            candidates,
            self.bpbc_min_pop,
            self.bpbc_max_pop,
            self.bpbc_pop_temp,
            logits.dtype,
            logits.device,
        )
        if pop_gate is not None:
            boundary_gate = boundary_gate * pop_gate
        return features, boundary_gate

    def _bpbc_delta(self, final_feat, item_embs, candidates, base_logits):
        features, gate = self._bpbc_features_and_gate(final_feat, item_embs, candidates, base_logits)
        raw_delta = self.bpbc_mlp(features).squeeze(-1)
        return gate * self.bpbc_delta_cap * torch.tanh(raw_delta)

    def _bpbc_row_weight(self, base_logits):
        if self.bpbc_boundary_high <= self.bpbc_boundary_low:
            return None
        pos_base = base_logits[:, :1].detach()
        pos_rank = (base_logits[:, 1:].detach() > pos_base).sum(dim=1).to(dtype=base_logits.dtype)
        low = torch.tensor(self.bpbc_boundary_low, dtype=base_logits.dtype, device=base_logits.device)
        high = torch.tensor(self.bpbc_boundary_high, dtype=base_logits.dtype, device=base_logits.device)
        temp = max(self.bpbc_boundary_temp, 1e-6)
        return torch.sigmoid((pos_rank - low) / temp) * torch.sigmoid((high - pos_rank) / temp)

    def _bpbc_candidate_loss(self, seq, pos, positions):
        weight = self._bpbc_weight()
        if weight <= 0:
            return None, 0.0

        target_items = self._bpbc_target_items(pos)
        valid = target_items != 0
        if self.bpbc_min_pop > 0:
            target_pop = self.bpbc_item_pop[target_items.long()].to(device=target_items.device)
            valid = valid & (target_pop >= self.bpbc_min_pop)
        if self.bpbc_max_pop > 0:
            target_pop = self.bpbc_item_pop[target_items.long()].to(device=target_items.device)
            valid = valid & (target_pop <= self.bpbc_max_pop)
        if not valid.any():
            return pos.sum() * 0.0, weight

        seq_v = seq[valid]
        positions_v = positions[valid]
        target_v = target_items[valid]
        final_feat = self._bpbc_final_feature(seq_v, positions_v).detach()
        hard_items = self._hard_candidates(seq_v, target_v, final_feat, self.bpbc_num, self.bpbc_pool)

        candidates = torch.cat([target_v.unsqueeze(1), hard_items], dim=1)
        cand_embs = self._get_embedding(candidates).detach()
        base_logits = (cand_embs * final_feat.unsqueeze(1)).sum(dim=-1)
        delta = self._bpbc_delta(final_feat, cand_embs, candidates, base_logits)
        logits = (base_logits.detach() + delta) / max(self.bpbc_temp, 1e-6)
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        per_row_loss = F.cross_entropy(logits, labels, reduction="none")
        row_weight = self._bpbc_row_weight(base_logits)
        if row_weight is None:
            loss = per_row_loss.mean()
        else:
            loss = (per_row_loss * row_weight).sum() / row_weight.sum().clamp_min(1e-6)
        if self.bpbc_delta_l2 > 0:
            delta_l2 = delta.pow(2).mean() if row_weight is None else (
                delta.pow(2).mean(dim=1) * row_weight
            ).sum() / row_weight.sum().clamp_min(1e-6)
            loss = loss + self.bpbc_delta_l2 * delta_l2
        return loss, weight

    def _bpbc_tail_delta(self, final_feat, item_embs, candidates, base_logits):
        logits = base_logits.detach()
        z = (logits - logits.mean(dim=1, keepdim=True)) / logits.std(dim=1, keepdim=True).clamp_min(1e-6)
        gap = logits.max(dim=1, keepdim=True).values - logits
        gap_scaled = gap / max(self.bpbc_gap_cutoff, 1e-6)
        pop = self.bpbc_item_pop[candidates.long()].to(dtype=logits.dtype, device=logits.device)
        log_pop = torch.log1p(pop) / self.bpbc_log_pop_scale.to(dtype=logits.dtype, device=logits.device).clamp_min(1e-6)
        semantic = self._semantic_scores(final_feat.detach(), item_embs.detach(), self.bpbc_tail_query, self.bpbc_tail_item)
        semantic = semantic - semantic.mean(dim=1, keepdim=True)
        tailness = 1.0 - log_pop
        features = torch.stack([z, gap_scaled, log_pop, semantic, tailness * semantic, z * semantic], dim=-1)

        gate = self._pop_gate(
            candidates,
            0.0,
            self.bpbc_tail_max_pop,
            self.bpbc_tail_pop_temp,
            logits.dtype,
            logits.device,
        )
        if gate is None:
            gate = torch.ones_like(logits)
        if self.bpbc_tail_gap_cutoff > 0:
            gap_gate = torch.sigmoid(
                (self.bpbc_tail_gap_cutoff - gap) / max(self.bpbc_tail_gap_temp, 1e-6)
            )
            gate = gate * gap_gate
        raw_delta = self.bpbc_tail_mlp(features).squeeze(-1)
        return gate * self.bpbc_tail_delta_cap * torch.tanh(raw_delta)

    def _bpbc_tail_candidate_loss(self, seq, pos, positions):
        weight = self._bpbc_tail_weight()
        if weight <= 0:
            return None, 0.0

        target_items = self._bpbc_target_items(pos)
        valid = target_items != 0
        if self.bpbc_tail_max_pop > 0:
            target_pop = self.bpbc_item_pop[target_items.long()].to(device=target_items.device)
            valid = valid & (target_pop <= self.bpbc_tail_max_pop)
        if not valid.any():
            return pos.sum() * 0.0, weight

        seq_v = seq[valid]
        positions_v = positions[valid]
        target_v = target_items[valid]
        final_feat = self._bpbc_final_feature(seq_v, positions_v).detach()
        hard_items = self._hard_candidates(seq_v, target_v, final_feat, self.bpbc_tail_num, self.bpbc_tail_pool)

        candidates = torch.cat([target_v.unsqueeze(1), hard_items], dim=1)
        cand_embs = self._get_embedding(candidates).detach()
        base_logits = (cand_embs * final_feat.unsqueeze(1)).sum(dim=-1)
        delta = self._bpbc_tail_delta(final_feat, cand_embs, candidates, base_logits)
        logits = (base_logits.detach() + delta) / max(self.bpbc_tail_temp, 1e-6)
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits, labels)
        if self.bpbc_tail_delta_l2 > 0:
            loss = loss + self.bpbc_tail_delta_l2 * delta.pow(2).mean()
        return loss, weight

    def _bpbc_auxiliary_loss(self, loss, seq, pos, positions):
        calib_loss, calib_weight = self._bpbc_candidate_loss(seq, pos, positions)
        if calib_loss is not None and calib_weight > 0:
            loss = loss + calib_weight * calib_loss
        tail_loss, tail_weight = self._bpbc_tail_candidate_loss(seq, pos, positions)
        if tail_loss is not None and tail_weight > 0:
            loss = loss + tail_weight * tail_loss
        return loss

    def _bpbc_predict_logits(self, final_feat, item_indices):
        item_embs = self._get_embedding(item_indices)
        logits = item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1)
        if self.bpbc_delta_cap > 0:
            logits = logits + self._bpbc_delta(final_feat, item_embs, item_indices, logits)
        if self.bpbc_tail_delta_cap > 0:
            logits = logits + self._bpbc_tail_delta(final_feat, item_embs, item_indices, logits)
        return logits


class BPBCSASRec(BPBCMixin, SASRecPLUS):

    def __init__(self, user_num, item_num, device, args):
        super().__init__(user_num, item_num, device, args)
        self.args = args
        self._init_bpbc(args)
        self.calibration_loss_func = FastCalibrationLoss(t=args.tau, co_occurrence_file=os.getenv("CO_OCCURRENCE_FILE"))
        self.alpha_calib = args.alpha
        self.filter_init_modules.append("kl_emb")
        self._init_weights()

    def forward(self, seq, pos, neg, positions, **kwargs):
        if self.training:
            self._bpbc_train_steps += 1
        base_loss = super().forward(seq, pos, neg, positions, **kwargs)
        indices = pos != 0
        if indices.any():
            pos_final_embs = self._get_embedding(pos[indices].unsqueeze(1)).squeeze(1)
            calibration_loss = self.calibration_loss_func(pos_final_embs, pos[indices])
            base_loss = base_loss + self.alpha_calib * calibration_loss
        return self._bpbc_auxiliary_loss(base_loss, seq, pos, positions)

    def predict(self, seq, item_indices, positions, **kwargs):
        final_feat = self._bpbc_final_feature(seq, positions)
        return self._bpbc_predict_logits(final_feat, item_indices)


class BPBCBert4Rec(BPBCMixin, Bert4RecPLUS):

    def __init__(self, user_num, item_num, device, args):
        super().__init__(user_num, item_num, device, args)
        self.args = args
        self._init_bpbc(args)
        self.calibration_loss_func = FastCalibrationLoss(t=args.tau, co_occurrence_file=os.getenv("CO_OCCURRENCE_FILE"))
        self.alpha_calib = args.alpha
        self.filter_init_modules.append("kl_emb")
        self._init_weights()

    def forward(self, seq, pos, neg, positions, **kwargs):
        if self.training:
            self._bpbc_train_steps += 1
        loss = super().forward(seq, pos, neg, positions, **kwargs)
        indices = pos != 0
        if indices.any():
            pos_final_embs = self._get_embedding(pos[indices].unsqueeze(1)).squeeze(1)
            calibration_loss = self.calibration_loss_func(pos_final_embs, pos[indices])
            loss = loss + self.alpha_calib * calibration_loss
        return self._bpbc_auxiliary_loss(loss, seq, pos, positions)

    def predict(self, seq, item_indices, positions, **kwargs):
        log_seqs = torch.cat([seq, self.mask_token * torch.ones(seq.shape[0], 1, device=self.dev)], dim=1)
        pred_position = positions[:, -1] + 1
        positions = torch.cat([positions, pred_position.unsqueeze(1)], dim=1)
        final_feat = self.log2feats(log_seqs[:, 1:].long(), positions[:, 1:].long())[:, -1, :]
        return self._bpbc_predict_logits(final_feat, item_indices)


class BPBCGRU4Rec(BPBCMixin, GRU4RecPLUS):

    def __init__(self, user_num, item_num, device, args):
        super().__init__(user_num, item_num, device, args)
        self.args = args
        self._init_bpbc(args)
        self.calibration_loss_func = FastCalibrationLoss(t=args.tau, co_occurrence_file=os.getenv("CO_OCCURRENCE_FILE"))
        self.alpha_calib = args.alpha
        self.filter_init_modules.append("kl_emb")
        self._init_weights()

    def forward(self, seq, pos, neg, positions, **kwargs):
        if self.training:
            self._bpbc_train_steps += 1
        loss = super().forward(seq, pos, neg, positions, **kwargs)
        indices = pos != 0
        if indices.any():
            pos_final_embs = self._get_embedding(pos[indices].unsqueeze(1)).squeeze(1)
            calibration_loss = self.calibration_loss_func(pos_final_embs, pos[indices])
            loss = loss + self.alpha_calib * calibration_loss
        return self._bpbc_auxiliary_loss(loss, seq, pos, positions)

    def predict(self, seq, item_indices, positions, **kwargs):
        final_feat = self._bpbc_final_feature(seq, positions)
        return self._bpbc_predict_logits(final_feat, item_indices)
