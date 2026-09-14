# SPDX-License-Identifier: Apache-2.0
"""Approximate Speculative Decoding (ASD, arXiv 2608.03447) - ledger state for the rejection sampler.

The rule itself lives in ``vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py``
(``_rejection_kernel``). Only the sampling branch is changed; greedy and block-verification
keep the stock code. With ``VLLM_ASD_B=0`` the kernel is the exact Leviathan rule.

  base : p(x) > u * q(x)                                   accept, costs nothing
  ASD  : only when base rejects. regret r = log p(y*) - log p(x) >= 0 on the PROCESSED logits
         (after the request's temperature / top-k / top-p, so a token outside the sampling
         support has r = +inf and can never be accepted). Accept the exception iff
             r <= g * q_i   and   r <= RMAX   and   N_exceptions < M   and   spent + r <= B
         with q_i = K - i draft tokens remaining; the per-request ledger ``spent`` lives on
         the GPU and is reset when the request slot is (re)assigned (Sampler.add_request).
  extras (all off by default): FLy deferred verification, MARS dynamic g, post-EOS budget,
         refill, trace dump. They are kept because the ablations in the report used them.

Verified with ``airace/tools/asd_test.py``: B=0 is bitwise identical to the stock kernel;
B>0 matches a NumPy reference (same u via tl_rand32) on accepted length, tokens and ledger.
Shipped: (B, g, M) = (16, 0.25, 2), regret=argmax.
"""

import math

import torch

from vllm.airace import env_flag, env_float, env_int, env_str, log

B = env_float("VLLM_ASD_B", 16.0)
G = env_float("VLLM_ASD_G", 0.25)
M = env_int("VLLM_ASD_M", 2)
RMAX = env_float("VLLM_ASD_RMAX", 1e30)
GREEDY = env_flag("VLLM_ASD_GREEDY", False)
LOG_EVERY = env_int("VLLM_ASD_LOG", 2000)
FORCE = env_flag("VLLM_ASD_FORCE", False)
REGRET = env_str("VLLM_ASD_REGRET", "argmax")
assert REGRET in ("argmax", "nll"), REGRET

FLY_W = env_int("VLLM_ASD2_FLY_W", 0)
FLY_PTOP = env_float("VLLM_ASD2_FLY_PTOP", 0.60)
FLY_RMAX = env_float("VLLM_ASD2_FLY_RMAX", 2.5)
FLY_CHARGE = env_float("VLLM_ASD2_FLY_CHARGE", 1.0)
FLY_TAIL = env_int("VLLM_ASD2_FLY_TAIL", 0)
MARS = env_flag("VLLM_ASD2_MARS", False)
MARS_LO = env_float("VLLM_ASD2_MARS_LO", 0.35)
MARS_HI = env_float("VLLM_ASD2_MARS_HI", 0.90)
MARS_GLO = env_float("VLLM_ASD2_MARS_GLO", 0.7)
MARS_GHI = env_float("VLLM_ASD2_MARS_GHI", 1.8)
FREE_EPS = env_float("VLLM_ASD2_FREE_EPS", 0.0)
REFILL = env_float("VLLM_ASD2_REFILL", 0.0)
PE_B = env_float("VLLM_ASD2_POSTEOS_B", 0.0)
PE_G = env_float("VLLM_ASD2_POSTEOS_G", 9.0)
PE_M = env_int("VLLM_ASD2_POSTEOS_M", 7)
TRACE = env_str("VLLM_ASD2_TRACE", "")
TRACE_MAX = env_int("VLLM_ASD2_TRACE_MAX", 400000)
TRACE_EVERY = env_int("VLLM_ASD2_TRACE_EVERY", 4000)

TRACE_HDR = 6  # req_state_idx | scanned | accepted_length | ledger before | ledger after | step
TRACE_FLD = 6  # draft | target_argmax | log p(draft) | log p(y*) | u | base_accept


class AsdState:
    """Ledger + counters + optional trace buffer on the GPU."""

    def __init__(self):
        self.B, self.G, self.M, self.RMAX = B, G, M, RMAX
        self.on = B > 0
        self.greedy = GREEDY and B > 0
        self.nll = REGRET == "nll"
        self.fly = FLY_W > 0 and self.on
        self.fly_w1 = FLY_W + 1
        self.fly_logptop = math.log(max(FLY_PTOP, 1e-12))
        self.fly_rmax = FLY_RMAX
        self.fly_charge = FLY_CHARGE
        self.fly_tail = FLY_TAIL == 1
        self.mars = MARS and self.on
        self.mars_lo, self.mars_hi, self.mars_glo, self.mars_ghi = MARS_LO, MARS_HI, MARS_GLO, MARS_GHI
        self.posteos = None
        self.pe_b, self.pe_g, self.pe_m = PE_B, PE_G, PE_M
        self.posteos_on = PE_B > 0 and self.on
        self.free_eps = FREE_EPS
        self.free_on = FREE_EPS > 0 and self.on
        self.refill = REFILL
        self.refill_on = REFILL > 0 and self.on
        self.trace_on = bool(TRACE)
        self.trace_max = TRACE_MAX if self.trace_on else 0
        self.state = None
        self.stat = None
        self.fstat = None
        self.trace = None
        self.trace_cnt = None
        self.trace_rec = 0
        self.trace_dumped = 0
        self.trace_file = None
        self.reset_file = None
        self.pending: list[int] = []
        self.calls = 0
        self.max_num_reqs = 0
        self.announced = False

    @property
    def active(self) -> bool:
        """The modified kernel path is used (ledger, stats) - else stock rejection sampling."""
        return self.on or FORCE or self.trace_on

    def prepare(self, temperature: torch.Tensor, num_speculative_steps: int) -> None:
        if not self.announced:
            self.announced = True
            log("asd", "B=%g g=%g M=%d RMAX=%g greedy=%d regret=%s | fly_w=%d mars=%d posteos_b=%g free_eps=%g refill=%g trace=%s (on=%s)"
                % (self.B, self.G, self.M, self.RMAX, self.greedy, REGRET, FLY_W if self.fly else 0, int(self.mars),
                   PE_B, FREE_EPS, REFILL, TRACE or "off", self.on))
        if self.state is None or self.state.device != temperature.device or self.max_num_reqs != temperature.shape[0]:
            self.max_num_reqs = int(temperature.shape[0])
            dev = temperature.device
            self.state = torch.zeros(self.max_num_reqs, dtype=torch.float32, device=dev)
            self.stat = torch.zeros(8, dtype=torch.int32, device=dev)
            self.fstat = torch.zeros(1, dtype=torch.float32, device=dev)
            self.posteos = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=dev)
        if self.trace_on and self.trace is None:
            self.trace_rec = TRACE_HDR + TRACE_FLD * int(num_speculative_steps)
            self.trace = torch.zeros(TRACE_MAX, self.trace_rec, dtype=torch.float32, device=temperature.device)
            self.trace_cnt = torch.zeros(1, dtype=torch.int32, device=temperature.device)
            self.trace_file = open(TRACE + ".f32", "wb")
            self.reset_file = open(TRACE + ".reset", "w")
            log("asd", "trace -> %s.f32 (rec=%d float32, max=%d)" % (TRACE, self.trace_rec, TRACE_MAX))
        if self.pending:
            idx = torch.tensor(self.pending, dtype=torch.int64, device=temperature.device)
            self.state.index_fill_(0, idx, 0.0)
            if self.posteos is not None:
                self.posteos.index_fill_(0, idx, 0)
            if self.reset_file is not None:
                self.reset_file.write("".join("%d %d\n" % (self.calls + 1, i) for i in self.pending))
            self.pending.clear()
        self.calls += 1
        if self.trace_on and self.calls % TRACE_EVERY == 0:
            self.flush_trace()
        if LOG_EVERY > 0 and self.calls % LOG_EVERY == 0:
            self.report()

    def on_add_request(self, req_idx: int) -> None:
        """Sampler.add_request: the slot's ledger is reset before the next rejection_sample call."""
        self.pending.append(int(req_idx))

    def flush_trace(self) -> None:
        if self.trace is None or self.trace_file is None:
            return
        n = min(int(self.trace_cnt.item()), TRACE_MAX)
        if n > self.trace_dumped:
            self.trace_file.write(self.trace[self.trace_dumped:n].contiguous().cpu().numpy().tobytes())
            self.trace_file.flush()
            self.trace_dumped = n
        if self.reset_file is not None:
            self.reset_file.flush()
        if self.trace_dumped >= TRACE_MAX:
            self.trace_cnt.zero_()
            self.trace_dumped = 0

    def report(self) -> None:
        st = self.stat.tolist()
        cost = float(self.fstat.item())
        dr = max(st[2], 1)
        log("asd", "calls=%d exceptions=%d (fly=%d) accepted=%d drafts=%d (accept %.1f%%, exc %.2f%% of drafts) "
            "budget_blocked=%d cost=%.1f nats (%.3f/exception) B=%g g=%g M=%d regret=%s"
            % (st[4], st[0], st[5], st[1], st[2], 100.0 * st[1] / dr, 100.0 * st[0] / dr, st[3], cost,
               cost / max(st[0], 1), self.B, self.G, self.M, "nll" if self.nll else "argmax"))


ASD = AsdState()
