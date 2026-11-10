"""Method-aware batch sampler for the MNRL LoRA (plan section 6): <= 1 anchor per method per batch, batches of up to `batch_size`
anchors (bigger classes first), batches with < min_batch anchors dropped. The number of batches is deterministic."""
import numpy as np


def plan_batches(methods: list[str], batch_size: int, rng: np.random.Generator, min_batch: int = 4) -> list[list[int]]:
    """Row indices grouped into batches. Each round takes one anchor from each of the `batch_size` methods with the most
    anchors left (random tie-break); stops when fewer than `min_batch` methods are left (tail dropped)."""
    queues: dict[str, list[int]] = {}
    for i, m in enumerate(methods):
        queues.setdefault(m, []).append(i)
    for q in queues.values():
        rng.shuffle(q)
    batches = []
    while True:
        left = [m for m, q in queues.items() if q]
        if len(left) < min_batch:
            break
        noise = rng.random(len(left))
        order = sorted(range(len(left)), key=lambda k: (-len(queues[left[k]]), noise[k]))
        batches.append([queues[left[k]].pop() for k in order[:batch_size]])
    return batches


def make_sampler_factory(methods: list[str], min_batch: int = 4):
    """Returns a callable for SentenceTransformerTrainingArguments(batch_sampler=...): row i of the dataset has method methods[i]."""
    from sentence_transformers.base.sampler import DefaultBatchSampler

    class MethodBatchSampler(DefaultBatchSampler):
        def __init__(self, dataset, batch_size, drop_last, valid_label_columns=None, generator=None, seed=0):
            super().__init__(dataset, batch_size=batch_size, drop_last=drop_last, valid_label_columns=valid_label_columns,
                             generator=generator, seed=seed)
            assert len(dataset) == len(methods), "sampler methods do not match the dataset rows"
            self.min_batch = min_batch
            self._n = len(plan_batches(methods, batch_size, np.random.default_rng(seed), min_batch))

        def __iter__(self):
            yield from plan_batches(methods, self.batch_size, np.random.default_rng(self.seed + self.epoch), self.min_batch)

        def __len__(self):
            return self._n

    def factory(dataset, batch_size, drop_last, valid_label_columns=None, generator=None, seed=0):
        return MethodBatchSampler(dataset, batch_size, drop_last, valid_label_columns, generator, seed)

    return factory
