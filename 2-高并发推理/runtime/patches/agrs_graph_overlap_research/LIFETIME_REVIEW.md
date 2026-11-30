# Capture event and tensor lifetime review

Inspected installed PyTorch source on this server:

- torch/cuda/streams.py:159-191: Event defaults to external=False. During graph
  capture this creates internal cross-stream dependencies, not external event
  record/wait nodes. GraphReceipt creates new default events per operation;
  record and wait are inside the same capture. The receipt is retained through
  its callback until its compute receiver inserts the done wait.
- torch/_tensor_docs.py:3964-4045: record_stream registers non-creation-stream
  uses with the allocator. It is lifetime tracking, not execution ordering.
  Ready/done events provide the actual execution dependencies in this adapter.

Input activations, route metadata and scales are held by receipt.keepalive until
the receiver joins the collective. They are recorded on the communication
stream. Gather outputs are returned to the caller and recorded on the compute
stream, where expert kernels consume them. Removing record_stream for gathered
outputs would require a later compute-to-creation-stream join after the final
expert consumer, which the prepare receiver cannot safely infer.

CombineStorage is already persistent and partitioned by ubatch/workspace lane
and graph/eager domain. The candidate does not save capture events into it.
Every finalize receiver joins its comm operation before the same lane can reuse
that storage. Each operation has its own events, preventing capture-time
re-recording of an event that belongs to a different operation.

The graph holds captured tensor allocations in its pool. The qualification
script keeps graph objects, captured snapshots, inputs and outputs alive until
all replays finish, changes input and router tensors between replays, interleaves
eager references, and then synchronizes before releasing graph references.

Limit: source-level review cannot prove allocator/driver behavior on this
machine. The real four-rank test is still required. record_stream can increase
graph memory pressure; removing it requires explicit complete consumer lifetime
tracking, and is not part of this candidate. No speedup or GPU pass is claimed.
