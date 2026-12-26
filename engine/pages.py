"""Single-writer KV page table. Only complete, immutable prompt pages are shared."""
from collections import OrderedDict
from math import ceil

import torch


class PageTable:
    def __init__(self, slots, context, size=16):
        self.size = size
        self.capacity = slots * ceil(context / size)
        self.free = list(reversed(range(self.capacity)))
        self.refs = [0] * self.capacity
        self.tables = [[] for _ in range(slots)]
        self.index = OrderedDict()
        self.keys = {}
        self.reused = self.prompt = self.evicted = 0

    def release(self, slot):
        self.trim(slot, 0)

    def trim(self, slot, blocks):
        for page in self.tables[slot][blocks:]:
            self.refs[page] -= 1
            if not self.refs[page] and page not in self.keys:
                self.free.append(page)
        del self.tables[slot][blocks:]

    def _allocate(self):
        if self.free:
            return self.free.pop()
        # The capacity can accommodate every slot at maximum context. When
        # no page is free, at least one retained prefix is unpinned.
        page = next(p for p in self.index.values() if not self.refs[p])
        del self.index[self.keys.pop(page)]
        self.evicted += 1
        return page

    def match(self, slot, ids, namespace=""):
        self.release(slot)
        self.prompt += len(ids)
        # Always recompute at least the last token to produce its logits.
        for end in range(self.size, len(ids), self.size):
            key = (namespace, tuple(ids[:end]))
            if key not in self.index:
                break
            page = self.index[key]
            self.index.move_to_end(key)
            self.tables[slot].append(page)
            self.refs[page] += 1
        hit = len(self.tables[slot]) * self.size
        self.reused += hit
        return hit

    def publish(self, slot, ids, namespace=""):
        # Publish only after every layer completed successfully.
        for end in range(self.size, len(ids) + 1, self.size):
            key = (namespace, tuple(ids[:end]))
            if key not in self.index:
                page = self.tables[slot][end // self.size - 1]
                self.index[key] = page
                self.keys[page] = key

    def addresses(self, slots, offsets, width):
        """Map logical token positions to physical indices, padding with valid data."""
        ends = [start + width for start in offsets]
        length = max(ends)
        maps = []
        for slot, end in zip(slots, ends):
            table = self.tables[slot]
            while len(table) * self.size < end:
                page = self._allocate()
                self.refs[page] = 1
                table.append(page)
            maps.append(table + [table[0]] * (ceil(length / self.size) - len(table)))
        base = torch.tensor(maps)[:, :, None] * self.size
        indices = (base + torch.arange(self.size)).flatten(1)[:, :length]
        # Do not read unused tails of pages even though they are masked.
        return torch.where(torch.arange(length) < torch.tensor(ends)[:, None],
                           indices, indices[:, :1])

    def stats(self):
        active = sum(r > 0 for r in self.refs)
        return dict(page_tokens=self.size, capacity_pages=self.capacity,
                    active_pages=active, shared_pages=sum(r > 1 for r in self.refs),
                    idle_pages=self.capacity - len(self.free) - active,
                    evictions=self.evicted, prompt_tokens=self.prompt,
                    reused_tokens=self.reused)
