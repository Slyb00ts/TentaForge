# Crates that no binary links, on purpose

`E146` refuses a card that claims to have delivered while naming a crate nothing ships, unless the
card says so in its `## Outcome`. Some crates are unshipped **by argument**, not by neglect, and
repeating that argument on every card that touches them would be noise. They are listed here once.

A line is read as an entry when it begins with `` - ` `` and the backticked name is a workspace
package. Everything else on the line is the argument, and it is for a reader.

## Entries

- `tenta-reference` — the exact CPU reference. `ADR-0002` says it stops being a reference the moment
  it shares code with a backend, so it is a `[dev-dependencies]` edge everywhere and must never
  become a normal one. Unshipped is the requirement, not the gap.
- `tenta-conformance` — the conformance matrix. Same argument: it compares backends and cannot be
  reachable from one.
- `tenta-backend-nvidia`, `tenta-backend-intel`, `tenta-backend-apple-ane`,
  `tenta-backend-qualcomm`, `tenta-backend-vulkan`, `tenta-backend-webgpu`,
  `tenta-backend-amd-xdna`, `tenta-backend-amd-xdna-native`, `tenta-backend-amd-xdna-xrt`,
  `tenta-backend-amd-xdna-hrx` — declared-absent backends. Each is a target gate and
  `CAPABILITIES_IMPLEMENTED = false`; a binary that linked one would be claiming a backend it does
  not have. See `PLAYBOOK-HARDWARE.md` for what each has to deliver before it stops being a
  placeholder.

## What is deliberately **not** here

`tenta-transport`, `tenta-collectives`, `tenta-distributed`, `tenta-kernels`, `tenta-compiler`,
`tenta-ir-verifier`, `tenta-autotune`, `tenta-model-runtime`, `tenta-adapters`,
`tenta-architectures`, `tenta-graph`, `tenta-speculative`. These are real implementations with no
caller, which is the thing `TF-P02-044` names and `PLAN.md` phases B, E and F exist to fix. Putting
them here would turn a gap into a policy.

`tenta-backend-cpu` stood at the head of that list until 2026-09-26, when `tools/tenta` began to
link it for `tenta placement --backend cpu` (TF-P02-068 phase C, slice S6). It has a caller now, and
one command's worth of one: it runs no model until phase D.

`tenta-backend-apple-gpu` left the declared-absent list on 2026-10-03, when `tools/tenta` began to
link it behind its `apple-gpu` feature for `tenta placement --backend apple-gpu` (TF-P02-077). It
is registered behind the Plugin ABI for memory, queues and placement and still runs no model, so
its `CAPABILITIES_IMPLEMENTED` stays `false`.
