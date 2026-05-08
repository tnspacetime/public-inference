from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Literal, Deque, Tuple, Dict, Optional
from collections import deque
import torch

# -------------------------
# Simple vocab
# -------------------------

VOCAB = (
    "0123456789"
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    " .,!?;:-\n"
)

# -------------------------
# Tokenizer
# -------------------------

class CharTokenizer:
    def __init__(self, vocab: str):
        self.unk_token = "�"
        self.id_to_ch = [self.unk_token] + list(sorted(set(vocab)))
        self.ch_to_id = {ch: i for i, ch in enumerate(self.id_to_ch)}


    @classmethod
    def from_text(cls, vocab = VOCAB) -> "CharTokenizer":
        return cls(vocab)

    def encode(self, s: str) -> List[int]:
        return [self.ch_to_id.get(ch, 0) for ch in s]

    def decode(self, token_ids: List[int]) -> str:
        out = []
        for t_id in token_ids:
            if 0 <= t_id < len(self.id_to_ch):
                out.append(self.id_to_ch[t_id])
            else:
                out.append('�')
        return "".join(out)

# -------------------------
# Various configs
# -------------------------

@dataclass
class ModelConfig:
    vocab_size: int = len(sorted(set(VOCAB))) + 1 # The unknown token
    num_layers: int = 6
    num_heads: int = 4
    head_dim: int = 8
    max_seq_len: int = 256


@dataclass
class EngineConfig:
    max_num_seqs: int = 8
    max_num_batched_tokens: int = 256
    device: Literal["cpu", "mps"] = "cpu"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)

@dataclass
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 128


# -------------------------
# Sampler
# -------------------------

class Sampler:
    @torch.no_grad()
    def sample(self, logits: torch.Tensor, *, temperatures: torch.Tensor) -> List[int]:
        x = logits.detach().float().cpu()
        temps = temperatures.detach().float().cpu().clamp_min(1e-10)
        x = x / temps.view(-1, 1)
        probs = torch.softmax(x, dim=-1)
        return [int(torch.multinomial(probs[i], num_samples=1).item()) for i in range(probs.size(0))]

# -------------------------
# Sequence
# -------------------------

class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()

class Sequence:
    def __init__(self, seq_id: int, prompt_token_ids: List[int], sp: SamplingParams):
        assert prompt_token_ids
        self.seq_id = int(seq_id)
        self.status = SequenceStatus.WAITING

        self.token_ids: List[int] = list(prompt_token_ids)
        self.num_prompt_tokens: int = len(prompt_token_ids)
        self.num_cached_tokens: int = 0

        self.temperature = sp.temperature
        self.max_tokens = sp.max_tokens

        self.slot_id: Optional[int] = None


    def __len__(self):
        return len(self.token_ids)

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self) -> int:
        return len(self.token_ids) - self.num_prompt_tokens

    @property
    def completion_token_ids(self) -> List[int]:
        return self.token_ids[self.num_prompt_tokens:]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)

# -------------------------
# Slot Manager
# -------------------------

class SlotManager:
    def __init__(self, max_slots: int):
        assert max_slots > 0
        self.free: Deque[int] = deque(range(max_slots))

    def can_acquire(self) -> bool:
        return bool(self.free)

    def acquire(self) -> int:
        assert self.free
        return int(self.free.popleft())

    def release(self, slot_id: int) -> None:
        self.free.append(int(slot_id))


# -------------------------
# Scheduler
# -------------------------

class Scheduler:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.waiting: Deque[Sequence] = deque()
        self.running: Deque[Sequence] = deque()
        self.slots = SlotManager(cfg.engine.max_num_seqs)

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def remove(self, seq: Sequence):
        if seq in self.waiting:
            self.waiting.remove(seq)
        if seq in self.running:
            self.running.remove(seq)


    # Return a list of sequences, with info on phase (prefill or decode)
    def schedule(self) -> Tuple[List[Sequence], bool]:
        cfg = self.cfg

        scheduled: List[Sequence] = []
        num_seqs = 0
        num_tokens = 0

        # Prefill
        while self.waiting and num_seqs < cfg.engine.max_num_seqs and self.slots.can_acquire():
            seq = self.waiting[0]
            assert len(seq) <= cfg.model.max_seq_len


            if num_tokens + len(seq) > cfg.engine.max_num_batched_tokens:
                break
            seq.slot_id = self.slots.acquire()
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)

            scheduled.append(seq)
            num_seqs += 1
            num_tokens += len(seq)

        if scheduled:
            return scheduled, True

        # Decode
        scheduled = list(self.running)[: cfg.engine.max_num_seqs]
        assert scheduled
        return scheduled, False

    def postprocess(self, seqs: List[Sequence], token_ids: List[int]) -> List[Sequence]:
        cfg = self.cfg
        assert len(seqs) == len(token_ids)

        finished: List[Sequence] = []
        for seq, token_id in zip(seqs, token_ids):
            seq.append_token(token_id)
            seq.num_cached_tokens = len(seq) - 1 # Re-lagging by 1

            if seq.num_completion_tokens >= seq.max_tokens or len(seq) >= cfg.model.max_seq_len:
                seq.status = SequenceStatus.FINISHED
                finished.append(seq)

        for seq in finished:
            self.running.remove(seq)
            if seq.slot_id is not None:
                self.slots.release(seq.slot_id)
                seq.slot_id = None
        return finished

# -------------------------
# Context
# -------------------------

@dataclass
class Context:
    is_prefill: bool
    batch_slots: torch.Tensor
    token_slots: torch.Tensor
    token_positions: torch.Tensor
    context_lens: torch.Tensor
    cu_seqlens: torch.Tensor

class Attention:
    def __init__(self, *, cfg: Config, device: Literal["cpu", "mps"]):
        self.cfg = cfg
        self.device = device

    def forward(self, input_ids: torch.Tensor, ctx: Context, *, k_cache: torch.Tensor, v_cache: torch.Tensor):
        self._write_kv(input_ids, ctx, k_cache=k_cache, v_cache=v_cache)
        return self._read_kv(ctx, k_cache=k_cache, v_cache=v_cache)

    def _write_kv(
            self,
            input_ids: torch.Tensor,
            ctx: Context,
            *,
            k_cache: torch.Tensor,
            v_cache: torch.Tensor
    ) -> None:
        cfg = self.cfg
        input_ids = input_ids.to(torch.long)
        sidx = ctx.token_slots.to(torch.long)
        pos = ctx.token_positions.to(torch.long)

        assert input_ids.ndim == sidx.ndim == pos.ndim == 1
        assert input_ids.numel() == sidx.numel() == pos.numel()


        l, s, t, h, d = k_cache.shape

        assert (l, t, h, d) == (cfg.model.num_layers, cfg.model.max_seq_len, cfg.model.num_heads, cfg.model.head_dim)
        assert k_cache.shape == v_cache.shape

        n = input_ids.numel()
        for layer in range(cfg.model.num_layers):
            base = (layer + 1) * 10000 + sidx * 100 + pos * 10 + input_ids
            base_f = base.to(torch.float32)

            k = base_f.view(n, 1, 1).expand(n, h, d).contiguous()
            v = (base_f + 1).view(n, 1, 1).expand(n, h, d).contiguous()
            k_cache[layer][sidx, pos] = k
            v_cache[layer][sidx, pos] = v

    def _read_kv(self, ctx: Context, *, k_cache: torch.Tensor, v_cache: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        b = int(ctx.context_lens.numel())
        lens = ctx.context_lens.to(torch.long).clamp(min=0, max=cfg.model.max_seq_len)
        slots = ctx.batch_slots.to(torch.long)

        k = k_cache[:, slots, :, 0, 0].to(torch.int64)
        v = v_cache[:, slots,:, 0, 0].to(torch.int64)

        # In a real engine, cu_seqlens is utilized, not merely for assert
        assert ctx.cu_seqlens[-1].item() == ctx.token_slots.numel()

        t = torch.arange(cfg.model.max_seq_len, device=self.device).view(1, 1, cfg.model.max_seq_len)
        mask = (t < lens.view(b, 1)).view(1, b, cfg.model.max_seq_len)

        sig = (k * mask).sum(dim=(0, 2)) + (v * mask).sum(dim=(0, 2))
        return sig


class Model:
    def __init__(self, cfg: Config, device: Literal["cpu", "mps"]):
        self.cfg = cfg
        self.device = device
        self.attn = Attention(cfg=cfg, device=device)


    @torch.no_grad()
    def forward(
            self,
            *,
            input_ids: torch.Tensor,
            ctx: Context,
            k_cache: torch.Tensor,
            v_cache: torch.Tensor
    ):
        b = ctx.context_lens.numel()
        if ctx.is_prefill:
            assert input_ids.numel() >= 1
        else:
            assert input_ids.numel() == b

        sig = self.attn.forward(input_ids, ctx=ctx, k_cache=k_cache, v_cache=v_cache)
        vocab_size = self.cfg.model.vocab_size
        target = (sig % (vocab_size - 1)) + 1
        target = target.to(torch.long)


        logits = torch.full((b, vocab_size), -50.0, dtype=torch.float32, device=self.device)
        logits[torch.arange(b, device=self.device), target] = 0.0
        return logits



# -------------------------
# ModelRunner
# -------------------------

class ModelRunner:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = cfg.engine.device
        self.model = Model(cfg, self.device)
        self.sampler = Sampler()

        s = cfg.engine.max_num_seqs
        self.k_cache = torch.empty(
            (cfg.model.num_layers, s, cfg.model.max_seq_len, cfg.model.num_heads, cfg.model.head_dim),
            device=self.device
        )
        self.v_cache = torch.empty_like(self.k_cache)

    @torch.no_grad()
    def run(self, seqs: List[Sequence], is_prefill: bool) -> List[int]:
        if is_prefill:
            input_ids, ctx, temps = self._pack_prefill(seqs)
        else:
            input_ids, ctx, temps = self._pack_decode(seqs)

        logits = self.model.forward(
            input_ids=input_ids,
            ctx=ctx,
            k_cache=self.k_cache,
            v_cache=self.v_cache
        )
        next_ids = self.sampler.sample(logits, temperatures=temps)

        for seq in seqs:
            seq.num_cached_tokens = len(seq)

        return next_ids

    # Return: input_ids, context, and temperatures
    def _pack_prefill(self, seqs: List[Sequence]) -> Tuple[torch.Tensor, Context, torch.Tensor]:
        input_ids: List[int] = []
        token_slots: List[int] = []
        token_positions: List[int] = []
        cu_seqlens = [0]

        batch_slots: List[int] = []
        for seq in seqs:
            assert seq.num_cached_tokens == 0
            assert len(seq) <= self.cfg.model.max_seq_len

            token_ids = seq.token_ids
            input_ids.extend(token_ids)
            token_slots.extend([seq.slot_id] * len(token_ids))
            token_positions.extend(list(range(0, len(token_ids))))
            cu_seqlens.append(cu_seqlens[-1] + len(token_ids))

            batch_slots.append(seq.slot_id)

        ctx = Context(
            is_prefill=True,
            batch_slots=torch.tensor(batch_slots, dtype=torch.long, device=self.device),
            token_slots=torch.tensor(token_slots, dtype=torch.long, device=self.device),
            token_positions=torch.tensor(token_positions, dtype=torch.long, device=self.device),
            context_lens=torch.tensor([len(s) for s in seqs], dtype=torch.long, device=self.device),
            cu_seqlens=torch.tensor(cu_seqlens, dtype=torch.int32, device=self.device)
        )
        return (torch.tensor(input_ids, dtype=torch.long, device=self.device),
                ctx,
                torch.tensor([s.temperature for s in seqs], dtype=torch.float32, device="cpu"))

    def _pack_decode(self, seqs: List[Sequence]) -> Tuple[torch.Tensor, Context, torch.Tensor]:
        input_ids: List[int] = []
        token_slots: List[int] = []
        token_positions: List[int] = []
        cu_seqlens = [0]

        batch_slots: List[int] = []
        for seq in seqs:
            assert seq.num_cached_tokens == len(seq) - 1
            assert len(seq) <= self.cfg.model.max_seq_len

            input_ids.append(seq.token_ids[-1])
            token_slots.append(seq.slot_id)
            token_positions.append(len(seq) - 1)
            cu_seqlens.append(cu_seqlens[-1] + 1)

            batch_slots.append(seq.slot_id)

        ctx = Context(
            is_prefill=False,
            batch_slots=torch.tensor(batch_slots, dtype=torch.long, device=self.device),
            token_slots=torch.tensor(token_slots, dtype=torch.long, device=self.device),
            token_positions=torch.tensor(token_positions, dtype=torch.long, device=self.device),
            context_lens=torch.tensor([len(s) for s in seqs], dtype=torch.long, device=self.device),
            cu_seqlens=torch.tensor(cu_seqlens, dtype=torch.int32, device=self.device)
        )
        return (torch.tensor(input_ids, dtype=torch.long, device=self.device),
                ctx,
                torch.tensor([s.temperature for s in seqs], dtype=torch.float32, device="cpu"))



# -------------------------
# Engine
# -------------------------

class EngineEventType(str, Enum):
    token = "token"
    finish = "finish"

@dataclass(frozen=True)
class TokenEvent:
    type: EngineEventType
    seq_id: int
    token_id: int


@dataclass(frozen=True)
class FinishEvent:
    type: EngineEventType
    seq_id: int
    reason: Literal["length", "ctx", "cancelled", "na"]

EngineEvent = TokenEvent | FinishEvent

class Engine:
    def __init__(self, cfg: Config, tokenizer: CharTokenizer):
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.runner = ModelRunner(cfg)
        self.scheduler = Scheduler(cfg)
        self._next_seq_id = 0
        self._seq_by_id: Dict[int, Sequence] = {}


    def _alloc_seq_id(self) -> int:
        sid = self._next_seq_id
        self._next_seq_id += 1
        return sid

    def add_request(self, prompt_token_ids: List[int], sp: SamplingParams) -> int:
        assert prompt_token_ids
        assert len(prompt_token_ids) <= self.cfg.model.max_seq_len

        seq_id = self._alloc_seq_id()
        seq = Sequence(seq_id, prompt_token_ids, sp)
        self._seq_by_id[seq_id] = seq
        self.scheduler.add(seq)
        return seq.seq_id


    def step(self) -> List[EngineEvent]:
        events: List[EngineEvent] = []

        if self.scheduler.is_finished():
            return events

        seqs, is_prefill = self.scheduler.schedule()

        for s in seqs:
            if is_prefill:
                assert s.num_cached_tokens == 0
            else:
                assert s.num_cached_tokens == len(s) - 1

        token_ids = self.runner.run(seqs, is_prefill)

        for seq, token_id in zip(seqs, token_ids):
            events.append(TokenEvent(type=EngineEventType.token, seq_id=seq.seq_id, token_id=int(token_id)))

        finished = self.scheduler.postprocess(seqs, token_ids)
        for seq in finished:
            last_token_id = seq.token_ids[-1]
            reason = "na"
            if len(seq) >= self.cfg.model.max_seq_len:
                reason = "ctx"
            elif seq.num_completion_tokens >= seq.max_tokens:
                reason = "length"

            events.append(FinishEvent(type=EngineEventType.finish, seq_id=seq.seq_id, reason=reason))
            self._seq_by_id.pop(seq.seq_id, None)

        return events


# -------------------------
# Serving
# -------------------------

# To be continued


if __name__ == "__main__":
    pass