// =============================================================================
// File: radix.rs
// Description: The prefix cache: nodes over logical state, blocks shared by lease, and a fork that
//              goes through the global State Runtime.
// Example: let child = radix.fork(&runtime, parent, safe_point, committed)?;
// =============================================================================

//! A node of this tree says "these tokens, under this window policy, are already computed, and the
//! state that holds them is *that* logical state at *that* version". Every word of that is a
//! logical fact. There is no address in a node, no representation identifier, and no block pointer:
//! a representation can be relocated, evicted or rebuilt underneath a node without the node knowing,
//! which is the whole reason chapter 18 says a node holds a logical state reference.
//!
//! Three rules from chapter 17.2 are enforced here rather than restated:
//!
//! **A fork goes through the runtime.** [`RadixCache::fork`] does not construct a child handle; it
//! calls [`StateRuntime::fork`], which checks that the version is the published one, that the safe
//! point named that version, and freezes the prefix before a child exists. If any of those fails
//! there is no node. Nothing in this file can publish a version.
//!
//! **A fork takes a lease on every prefix block.** Sharing without a lease is sharing until
//! somebody collects, so the blocks a child inherits have their lease count raised, and
//! [`RadixCache::evict`] refuses a node whose blocks are leased.
//!
//! **The first write to a tail materialises a private block.** The child and the parent share the
//! tail block until one of them writes; the write copies it and drops the lease, so the parent's
//! view of its own prefix never changes.
//!
//! An append is the runtime's too: [`RadixCache::extend`] hands the expected version and the writer
//! lease to [`StateRuntime::append`], and the new version becomes visible when that compare-and-swap
//! says so. The backend supplies bytes and a ticket, and nothing else.
//!
//! **Capacity is refused before the publication, never after it.** [`RadixCache::extend`] admits
//! the span it is about to write against [`CacheGeometry`] before it materialises a tail and before
//! it hands anything to the runtime, because chapter 17.2 point 6 leaves a *failed*
//! compare-and-swap two legal outcomes and a *published* one none at all: a refusal raised after
//! the runtime published would leave the node naming the version before it, and a node whose
//! expected version is one behind the runtime's loses every append it ever makes again.
//!
//! **Nothing is removed or replaced without the generation it was observed at.** [`NodeObservation`]
//! is the third protection chapter 18 names beside the refcount and the lease: a caller that read a
//! node at generation three and comes back to extend or evict it after somebody else extended it
//! loses the compare, because the node it observed is not the node that is there. Both mutating
//! entry points take one, so the stale holder cannot win by not asking.
//!
//! **A hit is authorised before it is a hit.** [`RadixCache::lookup`] is the only way to find a node
//! by what it holds rather than by an identifier the caller was already given, and it applies
//! [`authorize`] — the same rule [`crate::namespace::NamespacedCache::admit`] applies — before it
//! reads the tree. A foreign tenant's lookup of a present prefix and of an absent one produce the
//! same refusal, so the presence of an entry is not the answer to a question nobody may ask.

use crate::canonical::{CanonicalWriter, schema};
use crate::capacity::CacheGeometry;
use crate::error::{CacheRefusal, CacheResult};
use crate::namespace::{ResponseAlignment, SharingPolicy, authorize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tenta_core_types::{ContentHash, StateVersion, TenantId};
use tenta_state::backend::{StateAppend, StateRepresentationBackend, StateRepresentationHandle};
use tenta_state::identity::{SafePointId, StateRange};
use tenta_state::lease::{StateReadLease, StateWriterLease};
use tenta_state::runtime::StateRuntime;
use tenta_state::window::{LayerWindowPolicies, WindowShift};
use tenta_state::{LogicalStateHandle, StateRefusal};

/// What is holding an entry, for the refusal that says it cannot be evicted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum EntryHold {
    /// A caller took a reference and has not given it back.
    Refcount,
    /// A submit is reading it.
    ReadLease,
    /// A child node inherited its blocks.
    BlockLease,
}

impl fmt::Display for EntryHold {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Refcount => "references",
            Self::ReadLease => "read leases",
            Self::BlockLease => "block leases",
        })
    }
}

/// The identity of a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrefixNodeId(u64);

impl PrefixNodeId {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for PrefixNodeId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "node {}", self.0)
    }
}

/// The identity of a prefix block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrefixBlockId(u64);

impl PrefixBlockId {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// A node as a caller saw it: which node, and at which generation.
///
/// Every operation that removes or replaces a node takes one. It is not a convenience — it is the
/// compare a stale holder loses: the generation moves on every change to the node's own content, so
/// an observation taken before somebody else's append no longer names the node that is there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeObservation {
    node: PrefixNodeId,
    generation: u64,
}

impl NodeObservation {
    #[must_use]
    pub const fn node(&self) -> PrefixNodeId {
        self.node
    }

    /// The generation the node was at when it was observed.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }
}

/// The answer to an authorised prefix lookup.
///
/// It carries the alignment as well as the hit, because a shared namespace whose policy asks for
/// time alignment asks for it exactly here: the difference between a hit and a miss is what the
/// side channel would carry, so whoever answers has to know which discipline applies before it
/// knows which of the two it is holding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixLookup {
    hit: Option<NodeObservation>,
    alignment: ResponseAlignment,
}

impl PrefixLookup {
    /// The node, at the generation it was found at, or nothing.
    #[must_use]
    pub const fn hit(&self) -> Option<NodeObservation> {
        self.hit
    }

    /// The time discipline the answer is held to. Enforced by `TF-P02-024`.
    #[must_use]
    pub const fn alignment(&self) -> ResponseAlignment {
        self.alignment
    }
}

/// One block of a prefix: the tokens it covers and how many nodes hold a lease on it.
#[derive(Clone, Debug)]
struct PrefixBlock {
    tokens: Vec<u32>,
    leases: usize,
}

/// One node of the prefix tree.
///
/// Every field is logical. There is no representation, no generation of a representation, no
/// address, and no way to put one here from outside this crate: the fields are private and the type
/// is only ever built by [`RadixCache`].
#[derive(Clone, Debug)]
pub struct PrefixNode {
    id: PrefixNodeId,
    parent: Option<PrefixNodeId>,
    state: LogicalStateHandle,
    version: StateVersion,
    blocks: Vec<PrefixBlockId>,
    window: LayerWindowPolicies,
    shift: WindowShift,
    fingerprint: ContentHash,
    refcount: usize,
    read_leases: BTreeSet<u64>,
    /// Raised whenever the node's own content changes. A node a submit resolved at generation three
    /// is not the node at generation four even if the tokens happen to match again.
    generation: u64,
}

impl PrefixNode {
    #[must_use]
    pub const fn id(&self) -> PrefixNodeId {
        self.id
    }

    #[must_use]
    pub const fn parent(&self) -> Option<PrefixNodeId> {
        self.parent
    }

    /// The logical state this node's tokens are computed into.
    #[must_use]
    pub const fn state(&self) -> &LogicalStateHandle {
        &self.state
    }

    /// The version the node was published at.
    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    /// The semantic fingerprint: the tokens **and** the window policy that produced them.
    #[must_use]
    pub const fn fingerprint(&self) -> &ContentHash {
        &self.fingerprint
    }

    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub const fn refcount(&self) -> usize {
        self.refcount
    }

    #[must_use]
    pub fn read_leases(&self) -> usize {
        self.read_leases.len()
    }

    #[must_use]
    pub fn blocks(&self) -> &[PrefixBlockId] {
        &self.blocks
    }
}

/// The prefix tree, over one geometry's block size.
///
/// The block size is not a second opinion: it is [`CacheGeometry::block_positions`], so the unit a
/// prefix is shared in is the unit the cache is laid out in.
#[derive(Debug)]
pub struct RadixCache {
    geometry: CacheGeometry,
    nodes: BTreeMap<u64, PrefixNode>,
    blocks: BTreeMap<u64, PrefixBlock>,
    next_node: u64,
    next_block: u64,
}

impl RadixCache {
    #[must_use]
    pub fn new(geometry: CacheGeometry) -> Self {
        Self {
            geometry,
            nodes: BTreeMap::new(),
            blocks: BTreeMap::new(),
            next_node: 1,
            next_block: 1,
        }
    }

    #[must_use]
    pub const fn geometry(&self) -> CacheGeometry {
        self.geometry
    }

    /// Records a computed prefix under a logical state.
    ///
    /// The tokens are cut into blocks of [`CacheGeometry::block_positions`], and every position is
    /// validated against the geometry on the way in — so a prefix longer than the cache is refused
    /// here rather than discovered when something writes it.
    pub fn insert_root(
        &mut self,
        state: &LogicalStateHandle,
        version: StateVersion,
        tokens: &[u32],
        window: &LayerWindowPolicies,
        shift: WindowShift,
    ) -> CacheResult<PrefixNodeId> {
        let blocks = self.cut(tokens)?;
        let fingerprint = Self::fingerprint_of(tokens, window, shift, state.logical_range())?;
        let id = PrefixNodeId(self.next_node);
        self.next_node = self
            .next_node
            .checked_add(1)
            .ok_or(CacheRefusal::UnknownNode { node: u64::MAX })?;
        self.nodes.insert(
            id.get(),
            PrefixNode {
                id,
                parent: None,
                state: state.clone(),
                version,
                blocks,
                window: window.clone(),
                shift,
                fingerprint,
                refcount: 0,
                read_leases: BTreeSet::new(),
                generation: 1,
            },
        );
        Ok(id)
    }

    /// Forks a node's prefix, in chapter 17.2's order.
    ///
    /// The runtime does the checking and the freezing; this function's whole contribution is the
    /// bookkeeping that follows a fork the runtime allowed. If the runtime refuses — the version is
    /// not the published one, the safe point named a different version, there is no safe point —
    /// nothing here changes.
    pub fn fork(
        &mut self,
        runtime: &StateRuntime,
        backend: &dyn StateRepresentationBackend,
        source: &StateRepresentationHandle,
        node: PrefixNodeId,
        at: SafePointId,
        committed: StateVersion,
    ) -> CacheResult<(PrefixNodeId, StateRepresentationHandle)> {
        let parent = self.node(node)?.clone();
        if parent.version != committed {
            return Err(CacheRefusal::ForkOfUncommittedVersion);
        }
        // The runtime is the only thing that may create a child handle, and it refuses a fork of a
        // version that is not published or a point that is not a safe point. The physical fork
        // happens after, for a child that already exists — chapter 17.2's order, and the reason the
        // backend is not asked first.
        let child_handle = runtime
            .fork(&parent.state, at, committed)
            .map_err(CacheRefusal::from)?;
        let child_representation = backend
            .fork_representation(source, &child_handle)
            .map_err(CacheRefusal::from)?;
        runtime
            .register_representation(&child_representation)
            .map_err(CacheRefusal::from)?;

        // Every block the child inherits gains a lease. A child sharing a block that nothing holds
        // is a child sharing a block until the next collection.
        for block in &parent.blocks {
            let held = self
                .blocks
                .get_mut(&block.get())
                .ok_or(CacheRefusal::UnknownNode { node: block.get() })?;
            held.leases = held.leases.saturating_add(1);
        }
        let id = PrefixNodeId(self.next_node);
        self.next_node = self
            .next_node
            .checked_add(1)
            .ok_or(CacheRefusal::UnknownNode { node: u64::MAX })?;
        let fingerprint = parent.fingerprint.clone();
        self.nodes.insert(
            id.get(),
            PrefixNode {
                id,
                parent: Some(node),
                state: child_handle,
                version: committed,
                blocks: parent.blocks.clone(),
                window: parent.window.clone(),
                shift: parent.shift,
                fingerprint,
                refcount: 0,
                read_leases: BTreeSet::new(),
                generation: 1,
            },
        );
        // A parent with a child is held: collecting it would collect the blocks the child reads.
        self.node_mut(node)?.refcount += 1;
        Ok((id, child_representation))
    }

    /// Appends tokens to a node's tail.
    ///
    /// The first write after a fork materialises a private block, which is what keeps the parent's
    /// prefix bit for bit what it was. The version comes from [`StateRuntime::append`] and from
    /// nowhere else: the expected version and the writer lease go in, and a published version comes
    /// out, or nothing does.
    ///
    /// The node is named by a [`NodeObservation`] rather than an identifier, so an append is a
    /// compare-and-swap on the node's generation as well as on the state's version: a writer that
    /// observed the node before another writer extended it is refused with
    /// [`CacheRefusal::EntryGenerationMoved`] and changes nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn extend(
        &mut self,
        runtime: &StateRuntime,
        backend: &dyn StateRepresentationBackend,
        representation: &StateRepresentationHandle,
        observed: &NodeObservation,
        writer: &StateWriterLease,
        tokens: &[u32],
        payload: Vec<u8>,
    ) -> CacheResult<StateVersion> {
        // The generation compare comes first: replacing a node's content on top of somebody else's
        // append is the replacement the invariant forbids, and it has to lose before any of it
        // happens rather than after.
        let node = self.confirm(observed)?;
        if tokens.is_empty() {
            return Err(CacheRefusal::Capacity(
                crate::capacity::CapacityRefusal::OffsetOverflow { at: 0 },
            ));
        }
        // The geometry bound is next, and it is here rather than further down for a reason worth
        // stating. It used to live only in [`Self::push_tokens`], which runs *after*
        // [`StateRuntime::append`] has published: a prefix one position too long was refused after
        // the version that held it had already become visible, so the node kept naming version `N`
        // while the runtime held `N + 1` and every later append of that node lost the
        // expected-version compare for ever. The card says capacity is refused before any dispatch
        // and before any write, and chapter 17.2 point 6 gives a failed compare-and-swap two
        // outcomes and a succeeded one none.
        let existing = self.tokens_of(node)?;
        self.geometry.span(existing.len(), tokens.len())?;
        let (handle, expected) = {
            let current = self.node(node)?;
            (current.state.clone(), current.version)
        };
        // Materialise before the append, so a refused append leaves a private block rather than a
        // shared one that was written under. Copying a block nobody else holds is a no-op.
        self.materialize_tail(node)?;

        let append = StateAppend::new(tokens.len() as u64, payload).map_err(CacheRefusal::from)?;
        let (next_handle, _ticket) = runtime
            .append(backend, &handle, representation, expected, writer, append)
            .map_err(|error| match error {
                StateRefusal::FrozenPrefix { at } => CacheRefusal::FrozenPrefixWrite { at },
                other => CacheRefusal::from(other),
            })?;
        let published = next_handle.version();

        // The node adopts the published version before anything else touches it. Everything that
        // could refuse ran above; what is left below is bookkeeping, and if any of it ever did
        // refuse the node would still name the version the runtime holds rather than the one it
        // has moved past. A node that survives a refusal by naming `N` against a runtime at
        // `N + 1` is a node that is wedged, not a node that failed.
        let current = self.node_mut(node)?;
        current.state = next_handle;
        current.version = published;
        current.generation = current.generation.saturating_add(1);
        self.push_tokens(node, tokens)?;
        // The token list is the one the bound above was taken against, so it is built from that
        // rather than read back: reading it back would be a second answer to a question already
        // answered, which is the shape of defect this crate exists for.
        let mut tokens_now = existing;
        tokens_now.extend_from_slice(tokens);
        let current = self.node(node)?;
        let fingerprint = Self::fingerprint_of(
            &tokens_now,
            &current.window,
            current.shift,
            current.state.logical_range(),
        )?;
        self.node_mut(node)?.fingerprint = fingerprint;
        Ok(published)
    }

    /// Takes a reference to a node.
    pub fn acquire(&mut self, node: PrefixNodeId) -> CacheResult<()> {
        let current = self.node_mut(node)?;
        current.refcount = current.refcount.saturating_add(1);
        Ok(())
    }

    /// Gives a reference back.
    pub fn release(&mut self, node: PrefixNodeId) -> CacheResult<()> {
        let current = self.node_mut(node)?;
        current.refcount = current.refcount.saturating_sub(1);
        Ok(())
    }

    /// Pins a node for a submit that is reading it.
    ///
    /// It takes the lease the runtime issued rather than an identifier, because a pin is only worth
    /// anything if something is actually holding the state underneath it.
    pub fn pin(&mut self, node: PrefixNodeId, lease: &StateReadLease) -> CacheResult<()> {
        self.node_mut(node)?.read_leases.insert(lease.id().get());
        Ok(())
    }

    /// Unpins a node.
    pub fn unpin(&mut self, node: PrefixNodeId, lease: &StateReadLease) -> CacheResult<()> {
        self.node_mut(node)?.read_leases.remove(&lease.id().get());
        Ok(())
    }

    /// Removes a node, refusing one anything still holds.
    ///
    /// Three things refuse, which is the whole of the invariant: an active generation, a reference,
    /// and a read lease. The generation goes first — a caller whose observation is stale is asking
    /// to remove a node that no longer exists in the form it saw — and a reference and a read lease
    /// each refuse by name, so a caller that gets `2 references still hold this entry` knows which
    /// of them to go and look at. A node's blocks do not refuse here: eviction gives up this node's
    /// leases on them, and a block another node still holds simply stays — which is
    /// [`Self::collect_block`]'s refusal rather than this one's.
    pub fn evict(&mut self, observed: &NodeObservation) -> CacheResult<()> {
        let node = self.confirm(observed)?;
        let current = self.node(node)?;
        if current.refcount > 0 {
            return Err(CacheRefusal::EntryStillHeld {
                held: EntryHold::Refcount,
                count: current.refcount,
            });
        }
        if !current.read_leases.is_empty() {
            return Err(CacheRefusal::EntryStillHeld {
                held: EntryHold::ReadLease,
                count: current.read_leases.len(),
            });
        }
        let blocks = current.blocks.clone();
        for block in blocks {
            if let Some(held) = self.blocks.get_mut(&block.get()) {
                held.leases = held.leases.saturating_sub(1);
                if held.leases == 0 {
                    self.blocks.remove(&block.get());
                }
            }
        }
        let parent = self.node(node)?.parent;
        self.nodes.remove(&node.get());
        if let Some(parent) = parent {
            let held = self.node_mut(parent)?;
            held.refcount = held.refcount.saturating_sub(1);
        }
        Ok(())
    }

    /// Frees a block, refusing one a node still leases.
    ///
    /// This is the other half of the rule: a node gives up its leases when it is evicted, and the
    /// bytes go only when the last one is gone. A collector that took a block because it looked
    /// unused would be taking the prefix a forked child is reading.
    pub fn collect_block(&mut self, block: PrefixBlockId) -> CacheResult<()> {
        let held = self
            .blocks
            .get(&block.get())
            .ok_or(CacheRefusal::UnknownNode { node: block.get() })?;
        if held.leases > 0 {
            return Err(CacheRefusal::EntryStillHeld {
                held: EntryHold::BlockLease,
                count: held.leases,
            });
        }
        self.blocks.remove(&block.get());
        Ok(())
    }

    /// Reads a node's current generation, so a later removal or replacement can be compared to it.
    pub fn observe(&self, node: PrefixNodeId) -> CacheResult<NodeObservation> {
        Ok(NodeObservation {
            node,
            generation: self.node(node)?.generation,
        })
    }

    /// Finds a prefix by what it holds, for a tenant that is allowed to ask.
    ///
    /// This is the only way into the tree that does not start from an identifier the caller was
    /// already handed, so it is the only place the hit/miss side channel of chapter 18 exists — and
    /// the order here is the answer to it. [`authorize`] runs first, against the holder's tenant and
    /// the fingerprint being asked about, and it is the same function
    /// [`crate::namespace::NamespacedCache::admit`] uses. A tenant with no policy admitting it gets
    /// [`CacheRefusal::CrossTenantLookup`] whether the prefix is there or not; a tenant under an
    /// allowlist gets [`CacheRefusal::PrefixNotOnAllowlist`] for anything not on the list, again
    /// whether it is there or not. Only a lookup that has already been admitted reads
    /// [`Self::nodes`].
    pub fn lookup(
        &self,
        policy: &SharingPolicy,
        asking: TenantId,
        holder: TenantId,
        fingerprint: &ContentHash,
    ) -> CacheResult<PrefixLookup> {
        let alignment = authorize(policy, asking, holder, fingerprint)?;
        let mut hit = None;
        for node in self.nodes.values() {
            if node.state.tenant() != holder {
                continue;
            }
            if node
                .fingerprint
                .try_equals(fingerprint)
                .map_err(CacheRefusal::from)?
            {
                hit = Some(NodeObservation {
                    node: node.id,
                    generation: node.generation,
                });
                break;
            }
        }
        Ok(PrefixLookup { hit, alignment })
    }

    /// Turns an observation back into a node, refusing one whose content moved since.
    fn confirm(&self, observed: &NodeObservation) -> CacheResult<PrefixNodeId> {
        let active = self.node(observed.node)?.generation;
        if active != observed.generation {
            return Err(CacheRefusal::EntryGenerationMoved {
                observed: observed.generation,
                active,
            });
        }
        Ok(observed.node)
    }

    /// A node, for a caller that wants to read its logical facts.
    pub fn node(&self, id: PrefixNodeId) -> CacheResult<&PrefixNode> {
        self.nodes
            .get(&id.get())
            .ok_or(CacheRefusal::UnknownNode { node: id.get() })
    }

    /// The tokens a node covers, in order.
    pub fn tokens_of(&self, id: PrefixNodeId) -> CacheResult<Vec<u32>> {
        let node = self.node(id)?;
        let mut tokens = Vec::new();
        for block in &node.blocks {
            let held = self
                .blocks
                .get(&block.get())
                .ok_or(CacheRefusal::UnknownNode { node: block.get() })?;
            tokens.extend_from_slice(&held.tokens);
        }
        Ok(tokens)
    }

    /// How many nodes hold a lease on a block.
    pub fn block_leases(&self, block: PrefixBlockId) -> CacheResult<usize> {
        self.blocks
            .get(&block.get())
            .map(|held| held.leases)
            .ok_or(CacheRefusal::UnknownNode { node: block.get() })
    }

    /// The semantic fingerprint of a prefix.
    ///
    /// The tokens are not enough and that is the point: the same tokens under a sliding window, a
    /// trimmed range or a shifted one are a different prefix, and calling them the same is a hit
    /// that returns state computed over history this request does not have.
    pub fn fingerprint_of(
        tokens: &[u32],
        window: &LayerWindowPolicies,
        shift: WindowShift,
        range: StateRange,
    ) -> CacheResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("radix-prefix");
        writer.u64(tokens.len() as u64);
        for token in tokens {
            writer.u32(*token);
        }
        writer.digest(
            &window
                .fingerprint(range, shift)
                .map_err(CacheRefusal::from)?,
        );
        writer.hash(schema("cache-radix-prefix", 1)?)
    }

    fn node_mut(&mut self, id: PrefixNodeId) -> CacheResult<&mut PrefixNode> {
        self.nodes
            .get_mut(&id.get())
            .ok_or(CacheRefusal::UnknownNode { node: id.get() })
    }

    /// Cuts tokens into blocks, validating every position against the geometry.
    fn cut(&mut self, tokens: &[u32]) -> CacheResult<Vec<PrefixBlockId>> {
        if !tokens.is_empty() {
            self.geometry.span(0, tokens.len())?;
        }
        let mut blocks = Vec::new();
        for chunk in tokens.chunks(self.geometry.block_positions()) {
            blocks.push(self.new_block(chunk.to_vec())?);
        }
        Ok(blocks)
    }

    fn new_block(&mut self, tokens: Vec<u32>) -> CacheResult<PrefixBlockId> {
        let id = PrefixBlockId(self.next_block);
        self.next_block = self
            .next_block
            .checked_add(1)
            .ok_or(CacheRefusal::UnknownNode { node: u64::MAX })?;
        self.blocks
            .insert(id.get(), PrefixBlock { tokens, leases: 1 });
        Ok(id)
    }

    /// Gives a node a private tail block if it is sharing one.
    ///
    /// This is copy-on-write and it is done before the write rather than after: the copy is what
    /// makes the parent's prefix immutable, so it has to exist before anything can be appended.
    fn materialize_tail(&mut self, node: PrefixNodeId) -> CacheResult<()> {
        let Some(tail) = self.node(node)?.blocks.last().copied() else {
            return Ok(());
        };
        let shared = self
            .blocks
            .get(&tail.get())
            .ok_or(CacheRefusal::UnknownNode { node: tail.get() })?;
        if shared.leases <= 1 {
            return Ok(());
        }
        let copy = shared.tokens.clone();
        let private = self.new_block(copy)?;
        if let Some(held) = self.blocks.get_mut(&tail.get()) {
            held.leases = held.leases.saturating_sub(1);
        }
        let current = self.node_mut(node)?;
        if let Some(last) = current.blocks.last_mut() {
            *last = private;
        }
        Ok(())
    }

    /// Appends tokens to a node's own blocks, opening a new block when the tail is full.
    ///
    /// It does not check the geometry and must not: this runs after [`StateRuntime::append`] has
    /// published, and a refusal there is a refusal with nowhere to go. [`Self::extend`] admits the
    /// span against the geometry before the append, which is the one place the bound lives on this
    /// path.
    fn push_tokens(&mut self, node: PrefixNodeId, tokens: &[u32]) -> CacheResult<()> {
        let block_positions = self.geometry.block_positions();
        for token in tokens {
            let tail = self.node(node)?.blocks.last().copied();
            let room = match tail {
                Some(block) => {
                    let held = self
                        .blocks
                        .get(&block.get())
                        .ok_or(CacheRefusal::UnknownNode { node: block.get() })?;
                    held.tokens.len() < block_positions && held.leases == 1
                }
                None => false,
            };
            if room {
                let block = tail.ok_or(CacheRefusal::UnknownNode { node: 0 })?;
                if let Some(held) = self.blocks.get_mut(&block.get()) {
                    held.tokens.push(*token);
                }
            } else {
                let block = self.new_block(vec![*token])?;
                self.node_mut(node)?.blocks.push(block);
            }
        }
        Ok(())
    }
}
