"""Conservative frozen PyVene donor-row cache; no partial repacking."""
from collections import OrderedDict


class FrozenDonorRowLRU:
    """Default off. A mixed hit/miss captures the *entire* original batch."""

    def __init__(self, torch, *, signature, batch_size, prompt_width,
                 hidden_size, dtype, device="cpu", capacity=0):
        if type(capacity) is not int or not 0 <= capacity <= 3000:
            raise ValueError("capacity must be an integer from 0 to 3000")
        if capacity and capacity < batch_size:
            raise ValueError("enabled capacity must hold at least one batch")
        self.t = torch
        self.signature = signature
        self.shape = (batch_size, prompt_width)
        self.rep_shape = (batch_size, 1, hidden_size)
        self.dtype = dtype
        self.device = str(torch.device(device))
        self.capacity = capacity
        self.entries = OrderedDict()

    def keys(self, source, hooks, signature):
        if signature != self.signature:
            self.entries.clear()
            raise ValueError("frozen donor execution scope changed")
        if set(source) != {"input_ids", "attention_mask", "position_ids"}:
            raise ValueError("unknown source layout")
        for t in source.values():
            if (tuple(t.shape) != self.shape or t.is_floating_point() or t.is_complex()
                    or str(t.device) != self.device):
                raise ValueError("source geometry, dtype or device changed")
        if len(hooks) != self.shape[0]:
            raise ValueError("one position per source row required")
        if any(type(h) is not int or not 0 <= h < self.shape[1] or not bool(source["attention_mask"][i,h])
               for i,h in enumerate(hooks)):
            raise ValueError("invalid or masked source hook")
        data = {k: v.detach().cpu().contiguous() for k,v in sorted(source.items())}
        return tuple((hooks[i], tuple((k, str(v.dtype), v[i].numpy().tobytes())
                                      for k,v in data.items()))
                     for i in range(self.shape[0]))

    def acquire(self, source, hooks, *, signature, capture):
        """Return (tensor or None, status).

        Disabled callers use the ordinary native source path. Enabled calls
        pass returned tensor in a new {sorted_intervention_key: tensor} dict.
        The callback receives exact source tensor mapping and hook list.
        """
        if not self.capacity:
            return None, {"mode":"disabled","hits":0,"captures":0}
        keys = self.keys(source,hooks,signature)
        hits = sum(key in self.entries for key in keys)
        if hits == len(keys):
            for key in keys:
                self.entries.move_to_end(key)
            return self.t.stack([self.entries[key] for key in keys]), {
                "mode":"all_hit","hits":hits,"captures":0}
        fresh = capture(source,hooks)
        if (tuple(fresh.shape) != self.rep_shape or fresh.dtype != self.dtype
                or str(fresh.device) != self.device or fresh.requires_grad):
            raise ValueError("invalid captured donor representation")
        updates = {}
        for key,value in zip(keys,fresh):
            for prior in (updates.get(key),self.entries.get(key)):
                if prior is not None and not self.t.equal(prior,value):
                    self.entries.clear()
                    raise ValueError("identical donor key diverged during same-shape capture")
            updates[key] = value
        for key,value in updates.items():
            self.entries[key] = value.detach().clone()
            self.entries.move_to_end(key)
            while len(self.entries)>self.capacity:
                self.entries.popitem(last=False)
        # Never stitch stale and new rows on a miss. Independent clones in the
        # store prevent pyvene callers mutating returned donor values.
        return fresh, {"mode":"whole_batch_miss","hits":hits,"captures":1}
