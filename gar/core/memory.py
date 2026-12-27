import torch


def _unit(v):
    return v / (v.norm(dim=-1, keepdim=True) + 1e-12)


class EpisodicMemory:
    @torch.no_grad()
    def __init__(self, cfg_memory: dict, action_dim: int, d_k: int, d_z=None, device: str = "cuda"):
        self.device = torch.device(device)
        self.action_dim = int(action_dim)
        self.d_k = int(d_k)
        self.d_z = int(d_z) if d_z is not None else int(d_k)
        self.max_notes = int(cfg_memory.get("max_notes", 20000))
        self.k_neighbors = int(cfg_memory.get("k_neighbors", 10))
        self.sigma_k = float(cfg_memory.get("sigma_k", 0.15))
        self.gamma = float(cfg_memory.get("gamma", 0.95))
        self.merge_dist = float(cfg_memory.get("merge_dist", 0.002))
        self.alpha_steady = float(cfg_memory.get("alpha_steady", 0.1))
        self.alpha_surprise = float(cfg_memory.get("alpha_surprise", 0.3))

        m, dev = self.max_notes, self.device
        self.keys = torch.zeros(m, self.d_k, dtype=torch.float32, device=dev)
        self.actions = torch.zeros(m, dtype=torch.int64, device=dev)
        self.Q = torch.zeros(m, dtype=torch.float32, device=dev)
        self.r_bar = torch.zeros(m, dtype=torch.float32, device=dev)
        self.k_next = torch.zeros(m, self.d_k, dtype=torch.float32, device=dev)
        self.z_next_feat = torch.zeros(m, self.d_z, dtype=torch.float32, device=dev)
        self.p_done = torch.zeros(m, dtype=torch.float32, device=dev)
        self.n = torch.zeros(m, dtype=torch.int64, device=dev)
        self.last_t = torch.zeros(m, dtype=torch.int64, device=dev)
        self.chapter = torch.zeros(m, dtype=torch.int64, device=dev)
        self._a_arange_3d = torch.arange(self.action_dim, device=dev).view(1, self.action_dim, 1)
        self.size = 0
        self.evicted_visits = 0
        self.total_writes = 0

    @torch.no_grad()
    def query_batch(self, k_queries, current_chapter=0, chapter_bonus=0.25, use_chapter_tags=False):
        b = k_queries.shape[0]
        dev = self.device
        if self.size == 0:
            return (
                torch.zeros(b, self.action_dim, dtype=torch.float32, device=dev),
                torch.full((b,), 1e9, dtype=torch.float32, device=dev),
                torch.zeros(b, self.action_dim, dtype=torch.float32, device=dev),
                torch.zeros(b, self.action_dim, dtype=torch.bool, device=dev),
            )

        # Batched exact per-action k-NN; chunk large query batches to stay L2-cache friendly
        # (row-wise query computation is independent so chunking is value-exact).
        kq = k_queries.to(device=dev, dtype=self.keys.dtype)
        act_ids = self.actions[:self.size]
        mismatch = (act_ids.view(1, 1, -1) != self._a_arange_3d)  # [1, A, size]
        k_eff = min(self.k_neighbors, self.size)
        chunk_rows = max(1, min(b, 2_000_000 // max(self.size, 1)))
        qm_parts, d1_parts, sq_parts, cov_parts = [], [], [], []
        for s0 in range(0, b, chunk_rows):
            sub_k = kq[s0 : s0 + chunk_rows]
            nb = sub_k.shape[0]
            d1_mat = 1.0 - sub_k @ self.keys[:self.size].T
            d1_parts.append(d1_mat.min(dim=1).values)
            sub_d = d1_mat.unsqueeze(1).expand(nb, self.action_dim, self.size).masked_fill(mismatch, float("inf"))
            vals, pos = torch.topk(sub_d.view(nb * self.action_dim, self.size), k=k_eff, dim=1, largest=False)
            vals = vals.view(nb, self.action_dim, k_eff)
            pos = pos.view(nb, self.action_dim, k_eff)
            finite = torch.isfinite(vals)
            cov_parts.append(finite[:, :, 0])
            w = torch.exp(-(vals.clamp_max(10.0) ** 2) / (2.0 * self.sigma_k ** 2)) * finite.to(vals.dtype)
            if use_chapter_tags:
                ch = self.chapter[:self.size][pos]
                w = w * torch.where(ch == current_chapter, 1.0 + float(chapter_bonus), 1.0)
            q = self.Q[:self.size][pos]
            w_sum = w.sum(dim=2) + 1e-8
            qm = (w * q).sum(dim=2) / w_sum
            var = (w * (q - qm.unsqueeze(2)) ** 2).sum(dim=2) / w_sum
            qm_parts.append(qm)
            sq_parts.append(torch.sqrt(var))
        if len(qm_parts) == 1:
            return qm_parts[0], d1_parts[0], sq_parts[0], cov_parts[0]
        return torch.cat(qm_parts, 0), torch.cat(d1_parts, 0), torch.cat(sq_parts, 0), torch.cat(cov_parts, 0)

    @torch.no_grad()
    def scout_transition(self, k_t, a_t):
        """Compute neighbor candidates before learning (no CPU sync; enables single-step fusion)."""
        a = int(a_t) if not torch.is_tensor(a_t) else int(a_t.item())
        kt = _unit(k_t.float().reshape(-1).to(self.device))
        if self.size == 0:
            return None
        d_row = 1.0 - self.keys[:self.size] @ kt
        mask_a = self.actions[:self.size] != a
        d_masked = d_row.masked_fill(mask_a, float("inf"))
        k_eff = min(self.k_neighbors, self.size)
        vals, pos = torch.topk(d_masked, k=k_eff, largest=False)
        finite = torch.isfinite(vals)
        return (kt, vals, pos, finite)

    @torch.no_grad()
    def learn_transition(self, k_t, a_t, r_t, z_next_feat, k_next, term_for_boot, v_next_max,
                         alpha, step, current_chapter=0, precomputed=None):
        a = int(a_t) if not torch.is_tensor(a_t) else int(a_t.item())
        if precomputed is not None:
            kt, vals, pos, finite, j_star_scout, d_jstar_scout, cov_scout = precomputed
            kn = _unit(k_next.float().reshape(-1).to(self.device))
            zn = z_next_feat.float().reshape(-1).to(self.device)
            rt = float(r_t.item()) if torch.is_tensor(r_t) else float(r_t)
            td = float(term_for_boot.item()) if torch.is_tensor(term_for_boot) else float(term_for_boot)
            vn_t = v_next_max.to(device=self.device, dtype=torch.float32).reshape(()) if torch.is_tensor(v_next_max) else float(v_next_max)
            al = float(alpha.item()) if torch.is_tensor(alpha) else float(alpha)
            st = int(step.item()) if torch.is_tensor(step) else int(step)
            ch = int(current_chapter)
            y = rt + self.gamma * (1.0 - td) * vn_t
            finite_f = finite.to(vals.dtype)
            w = torch.exp(-(vals.clamp_max(10.0) ** 2) / (2.0 * self.sigma_k ** 2)) * finite_f
            self.Q[pos] += al * w * (y - self.Q[pos])
            j_star = j_star_scout
            d_jstar = d_jstar_scout
            can_merge = cov_scout and (d_jstar < self.merge_dist)
            if can_merge and j_star >= 0:
                n_old_t = self.n[j_star].float() + 0.0
                n_new_t = n_old_t + 1.0
                self.r_bar[j_star] = (n_old_t * self.r_bar[j_star] + rt) / n_new_t
                self.z_next_feat[j_star] = (n_old_t * self.z_next_feat[j_star] + zn) / n_new_t
                self.p_done[j_star] = (n_old_t * self.p_done[j_star] + td) / n_new_t
                self.k_next[j_star] = _unit(n_old_t * self.k_next[j_star] + kn)
                self.n[j_star] = self.n[j_star] + 1
                self.last_t[j_star] = st
                self.chapter[j_star] = ch
            else:
                if self.size < self.max_notes:
                    slot = self.size
                    self.size += 1
                else:
                    slot = int(torch.argmin(self.last_t[:self.size]).item())
                    self.evicted_visits += int(self.n[slot].item())
                self.keys[slot] = kt
                self.actions[slot] = a
                self.Q[slot] = y
                self.r_bar[slot] = rt
                self.k_next[slot] = kn
                self.z_next_feat[slot] = zn
                self.p_done[slot] = td
                self.n[slot] = 1
                self.last_t[slot] = st
                self.chapter[slot] = ch
            self.total_writes += 1
            return
        kt = _unit(k_t.float().reshape(-1).to(self.device))
        kn = _unit(k_next.float().reshape(-1).to(self.device))
        zn = z_next_feat.float().reshape(-1).to(self.device)
        rt = float(r_t.item()) if torch.is_tensor(r_t) else float(r_t)
        td = float(term_for_boot.item()) if torch.is_tensor(term_for_boot) else float(term_for_boot)
        vn_t = v_next_max.to(device=self.device, dtype=torch.float32).reshape(()) if torch.is_tensor(v_next_max) else float(v_next_max)
        al = float(alpha.item()) if torch.is_tensor(alpha) else float(alpha)
        st = int(step.item()) if torch.is_tensor(step) else int(step)
        ch = int(current_chapter)
        y = rt + self.gamma * (1.0 - td) * vn_t  # tensor or float scalar on GPU

        d_jstar = float("inf")
        j_star = -1
        can_merge = False
        if self.size > 0:
            d_row = 1.0 - self.keys[:self.size] @ kt
            mask_a = self.actions[:self.size] != a
            d_masked = d_row.masked_fill(mask_a, float("inf"))
            k_eff = min(self.k_neighbors, self.size)
            vals, pos = torch.topk(d_masked, k=k_eff, largest=False)
            finite = torch.isfinite(vals)
            w = torch.exp(-(vals.clamp_max(10.0) ** 2) / (2.0 * self.sigma_k ** 2)) * finite.to(vals.dtype)
            self.Q[pos] += al * w * (y - self.Q[pos])
            # pos[0] is the nearest same-action note iff its distance is finite.
            # One scalar transfer for both coverage, nearest slot, and nearest distance.
            flags_and_dist = torch.stack([
                finite[0].to(torch.float32), pos[0].to(torch.float32), vals[0].to(torch.float32)
            ]).tolist()
            if flags_and_dist[0] > 0.5:
                j_star = int(flags_and_dist[1])
                d_jstar = flags_and_dist[2]
                can_merge = d_jstar < self.merge_dist

        if can_merge and j_star >= 0:
            n_old_t = self.n[j_star].float() + 0.0
            n_new_t = n_old_t + 1.0
            self.r_bar[j_star] = (n_old_t * self.r_bar[j_star] + rt) / n_new_t
            self.z_next_feat[j_star] = (n_old_t * self.z_next_feat[j_star] + zn) / n_new_t
            self.p_done[j_star] = (n_old_t * self.p_done[j_star] + td) / n_new_t
            self.k_next[j_star] = _unit(n_old_t * self.k_next[j_star] + kn)
            self.n[j_star] = self.n[j_star] + 1
            self.last_t[j_star] = st
            self.chapter[j_star] = ch
        else:
            if self.size < self.max_notes:
                slot = self.size
                self.size += 1
            else:
                slot = int(torch.argmin(self.last_t[:self.size]).item())
                self.evicted_visits += int(self.n[slot].item())
            self.keys[slot] = kt
            self.actions[slot] = a
            self.Q[slot] = y
            self.r_bar[slot] = rt
            self.k_next[slot] = kn
            self.z_next_feat[slot] = zn
            self.p_done[slot] = td
            self.n[slot] = 1
            self.last_t[slot] = st
            self.chapter[slot] = ch
        self.total_writes += 1

    @torch.no_grad()
    def consolidate_merge(self, merge_dist=None):
        md = self.merge_dist if merge_dist is None else float(merge_dist)
        old_size = self.size
        if old_size == 0:
            return 0
        work_q = self.Q[:old_size].clone()
        work_rb = self.r_bar[:old_size].clone()
        work_pd = self.p_done[:old_size].clone()
        work_zn = self.z_next_feat[:old_size].clone()
        work_kn = self.k_next[:old_size].clone()
        work_n = self.n[:old_size].clone()
        work_lt = self.last_t[:old_size].clone()
        surv_list = []

        for a in range(self.action_dim):
            idx_a = torch.nonzero(self.actions[:old_size] == a, as_tuple=False).squeeze(1)
            cnt = int(idx_a.numel())
            if cnt == 0:
                continue
            # Vectorized sort by (n desc, last_t desc) without per-element GPU syncs.
            order_t = torch.argsort(self.last_t[idx_a], descending=True, stable=True)
            order_t = order_t[torch.argsort(self.n[idx_a][order_t], descending=True, stable=True)]
            ord_slots = idx_a[order_t]
            ord_slots_list = ord_slots.tolist()
            n_cpu = work_n[ord_slots].tolist()
            lt_cpu = work_lt[ord_slots].tolist()
            center_slots = []
            center_last = []
            center_buf = torch.empty((cnt, self.d_k), device=self.device, dtype=torch.float32)

            for pos in range(cnt):
                slot = ord_slots_list[pos]
                ki = self.keys[slot]
                if center_slots:
                    dists = 1.0 - center_buf[:len(center_slots)] @ ki
                    dmin, which = torch.min(dists, dim=0)
                    if float(dmin.item()) < md:
                        ci = int(which.item())
                        c_slot = center_slots[ci]
                        nc = int(work_n[c_slot].item())
                        ni = n_cpu[pos]
                        nt = nc + ni
                        work_q[c_slot] = (nc * work_q[c_slot] + ni * work_q[slot]) / nt
                        work_rb[c_slot] = (nc * work_rb[c_slot] + ni * work_rb[slot]) / nt
                        work_pd[c_slot] = (nc * work_pd[c_slot] + ni * work_pd[slot]) / nt
                        work_zn[c_slot] = (nc * work_zn[c_slot] + ni * work_zn[slot]) / nt
                        work_kn[c_slot] = _unit(nc * work_kn[c_slot] + ni * work_kn[slot])
                        work_n[c_slot] = nt
                        lt_c = max(center_last[ci], lt_cpu[pos])
                        center_last[ci] = lt_c
                        work_lt[c_slot] = lt_c
                        continue
                center_buf[len(center_slots)].copy_(ki)
                center_slots.append(slot)
                center_last.append(lt_cpu[pos])
                surv_list.append(slot)

        new_size = len(surv_list)
        if new_size > 0:
            slots_t = torch.tensor(surv_list, dtype=torch.long, device=self.device)
            self.keys[:new_size].copy_(self.keys[slots_t])
            self.actions[:new_size].copy_(self.actions[slots_t])
            self.Q[:new_size].copy_(work_q[slots_t])
            self.r_bar[:new_size].copy_(work_rb[slots_t])
            self.p_done[:new_size].copy_(work_pd[slots_t])
            self.z_next_feat[:new_size].copy_(work_zn[slots_t])
            self.k_next[:new_size].copy_(work_kn[slots_t])
            self.n[:new_size].copy_(work_n[slots_t])
            self.last_t[:new_size].copy_(work_lt[slots_t])
            self.chapter[:new_size].copy_(self.chapter[slots_t])
        self.size = new_size
        return old_size - new_size

    @torch.no_grad()
    def soft_visit_count_batch(self, k_queries, sigma_visit):
        if self.size == 0:
            return torch.zeros(k_queries.shape[0], dtype=torch.float32, device=self.device)
        d = 1.0 - k_queries @ self.keys[:self.size].T
        return (self.n[:self.size].float().unsqueeze(0) * torch.exp(-(d ** 2) / (2.0 * sigma_visit ** 2))).sum(dim=1)

    def state_dict(self):
        return {
            "keys": self.keys.clone(),
            "actions": self.actions.clone(),
            "Q": self.Q.clone(),
            "r_bar": self.r_bar.clone(),
            "k_next": self.k_next.clone(),
            "z_next_feat": self.z_next_feat.clone(),
            "p_done": self.p_done.clone(),
            "n": self.n.clone(),
            "last_t": self.last_t.clone(),
            "chapter": self.chapter.clone(),
            "size": self.size,
            "evicted_visits": self.evicted_visits,
            "total_writes": self.total_writes,
        }

    @torch.no_grad()
    def load_state_dict(self, sd):
        for name in ("keys", "actions", "Q", "r_bar", "k_next", "z_next_feat", "p_done", "n", "last_t", "chapter"):
            getattr(self, name).copy_(sd[name])
        self.size = int(sd["size"])
        self.evicted_visits = int(sd["evicted_visits"])
        self.total_writes = int(sd["total_writes"])
