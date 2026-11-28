// =============================================================================
// File: pinned_pool.rs
// Description: The page-locked pages one workspace's asynchronous snapshot publications copy into: every page of the
//              budget allocated, touched and registered when the budget is set, on several threads, and held until
//              the budget changes or the workspace goes.
// Example: pool.configure(budget, page, Some(maker)); let filled = pool.fill(); let page = pool.take();
// =============================================================================

//! **A pool is its budget.** When `set_snapshot_budget` sets a budget, every page it holds is allocated, written and
//! registered at once, on [`FILL_THREADS`] threads, outside any publication; no page-locked page is allocated or
//! freed later, so no publication pays a registration and no growth stalls the serving thread. `serve`'s `--ram`
//! bounds the sum of every model's budget (`--prefix-snapshot-ram`), so the pool keeps no cap of its own; a one-shot
//! command (`run`, `bench`, `gate`) page-locks the budget its plan states, the snapshot default at most.
//!
//! **A page the system will not page-lock is never a refused start**: it is an ordinary page, a count only (it holds
//! no memory until used): a publication that finds no page-locked page free is the synchronous copy into a heap page
//! it always was, allocated by that publication and freed when its handle leaves the store. [`Filled`] names how many
//! pages were registered and why the others were not.

use crate::engine::EngineError;

/// The threads a pool's pages are allocated on (the 27B's thirty pages of 83 MB: 324 ms on four).
pub(crate) const FILL_THREADS: u64 = 4;

/// **What allocates one workspace's page-locked pages**, from any thread.
pub(crate) trait PinnedPageSource: Clone + Send + 'static {
    type Page: Send + 'static;

    /// One page.
    ///
    /// # Errors
    /// An allocation or a registration the driver refused.
    fn make(&self) -> Result<Self::Page, EngineError>;
}

/// **What a fill made of a budget's pages**: the pages the budget holds, those registered, and the first refusal's
/// words where any page is ordinary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Filled {
    pub(crate) pages: u64,
    pub(crate) registered: u64,
    pub(crate) reason: Option<String>,
}

impl Filled {
    /// The budget's pages that are not page-locked.
    pub(crate) const fn ordinary(&self) -> u64 {
        self.pages - self.registered
    }
}

/// **The page-locked pages of one workspace**, allocated through `S` (a card's [`crate::driver::PinnedPageMaker`]; the
/// tests use a host stand-in).
pub(crate) struct PinnedPagePool<S: PinnedPageSource> {
    free: Vec<S::Page>,
    /// Pages lent to a handle and not given back (a page whose copy failed never is: its memory stays pinned).
    lent: u64,
    /// The pages the budget holds.
    budget_pages: u64,
    /// The budget's pages the fill could not page-lock: their publications copy synchronously.
    ordinary: u64,
    /// What allocates the pages: `None` for an engine with none to offer (every page ordinary).
    source: Option<S>,
}

impl<S: PinnedPageSource> Default for PinnedPagePool<S> {
    fn default() -> Self {
        Self {
            free: Vec::new(),
            lent: 0,
            budget_pages: 0,
            ordinary: 0,
            source: None,
        }
    }
}

impl<S: PinnedPageSource> PinnedPagePool<S> {
    /// Every page of the pool: free, lent, or ordinary.
    #[cfg(test)]
    pub(crate) fn pages(&self) -> u64 {
        self.free.len() as u64 + self.lent + self.ordinary
    }

    #[cfg(test)]
    pub(crate) fn free_pages(&self) -> u64 {
        self.free.len() as u64
    }

    /// **A new budget**: `budget_bytes` of `page_bytes` pages, with no page lent (the store holds no snapshot when
    /// its budget changes). Every page of the earlier budget is freed; [`Self::fill`] allocates the new one's.
    pub(crate) fn configure(&mut self, budget_bytes: u64, page_bytes: u64, source: Option<S>) {
        self.free.clear();
        self.lent = 0;
        self.budget_pages = budget_bytes.checked_div(page_bytes).unwrap_or(0);
        self.ordinary = 0;
        self.source = source.filter(|_| page_bytes != 0);
    }

    /// **Allocates every page of the budget**, on [`FILL_THREADS`] threads at most. A page the source refuses (or a
    /// thread that could not run) is an ordinary page; with no source every page is.
    pub(crate) fn fill(&mut self) -> Filled {
        let pages = self.budget_pages;
        let Some(source) = self.source.clone() else {
            self.ordinary = pages;
            return Filled {
                pages,
                registered: 0,
                reason: (pages > 0).then(|| "the engine copies its snapshots synchronously".into()),
            };
        };
        let threads = FILL_THREADS.min(pages);
        let made: Vec<Result<S::Page, EngineError>> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads)
                .map(|t| {
                    // thread t makes the pages t, t + threads, ...
                    let share = (pages - t).div_ceil(threads);
                    let source = source.clone();
                    std::thread::Builder::new()
                        .name("tenta-pinned-fill".into())
                        .spawn_scoped(scope, move || {
                            (0..share).map(|_| source.make()).collect::<Vec<_>>()
                        })
                        .map_err(|error| (share, error))
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|worker| match worker {
                    Ok(worker) => worker.join().unwrap_or_else(|_| {
                        vec![Err(EngineError("the pinned page fill panicked".into()))]
                    }),
                    Err((share, error)) => (0..share)
                        .map(|_| Err(EngineError(format!("no fill thread: {error}"))))
                        .collect(),
                })
                .collect()
        });
        let mut reason = None;
        for page in made {
            match page {
                Ok(page) => self.free.push(page),
                Err(error) => {
                    reason.get_or_insert(error.0);
                }
            }
        }
        // a panicked thread answers one refusal for its whole share: what it did not hand back is ordinary
        self.ordinary = pages - self.free.len() as u64;
        Filled {
            pages,
            registered: self.free.len() as u64,
            reason,
        }
    }

    /// **A page for a publication**: a free page-locked page, or `None` (the synchronous copy).
    pub(crate) fn take(&mut self) -> Option<S::Page> {
        let page = self.free.pop()?;
        self.lent += 1;
        Some(page)
    }

    /// **A lent page back** once no copy writes or reads it (a publication that did not keep it, or a handle that
    /// left the store).
    pub(crate) fn give_back(&mut self, page: S::Page) {
        debug_assert!(self.lent > 0, "a page given back that was never lent");
        self.lent = self.lent.saturating_sub(1);
        self.free.push(page);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    /// A page of 100 bytes.
    const PAGE: u64 = 100;

    /// A host stand-in for a card: counts the pages it made, refuses every page from the `refuse_from`-th.
    #[derive(Clone)]
    struct Pages {
        made: Arc<AtomicU64>,
        refuse_from: u64,
    }

    impl Pages {
        fn new(refuse_from: u64) -> Self {
            Self {
                made: Arc::new(AtomicU64::new(0)),
                refuse_from,
            }
        }

        fn made(&self) -> u64 {
            self.made.load(Ordering::Acquire)
        }
    }

    impl PinnedPageSource for Pages {
        type Page = u32;

        fn make(&self) -> Result<u32, EngineError> {
            let n = self.made.fetch_add(1, Ordering::AcqRel);
            if n >= self.refuse_from {
                return Err(EngineError("out of pinned memory".into()));
            }
            Ok(7)
        }
    }

    type Pool = PinnedPagePool<Pages>;

    fn fill(budget_pages: u64, pages: &Pages) -> (Pool, Filled) {
        let mut pool = Pool::default();
        pool.configure(budget_pages * PAGE + PAGE / 2, PAGE, Some(pages.clone()));
        let filled = pool.fill();
        (pool, filled)
    }

    /// **A budget's pages are all made at the fill, and never again**: a budget of 30 pages (and half a page, which
    /// holds none) makes 30, on four threads; 30 publications take them and the 31st is the synchronous copy; pages
    /// given back are taken again with nothing made. **Mutation.** Make one page fewer per thread (`share - 1`): 26
    /// pages, and this fails.
    #[test]
    fn a_pool_is_its_budget_made_at_the_fill() {
        let pages = Pages::new(u64::MAX);
        let (mut pool, filled) = fill(30, &pages);
        assert_eq!(
            filled,
            Filled {
                pages: 30,
                registered: 30,
                reason: None
            }
        );
        assert_eq!(
            (pool.pages(), pool.free_pages(), pages.made()),
            (30, 30, 30)
        );
        let mut store: Vec<_> = (0..31).map(|_| pool.take()).collect();
        assert!(store[..30].iter().all(Option::is_some));
        assert!(store[30].is_none(), "past the budget: synchronous");
        assert_eq!((pool.pages(), pool.free_pages()), (30, 0));
        for page in store.drain(..10).flatten() {
            pool.give_back(page);
        }
        assert_eq!((pool.pages(), pool.free_pages()), (30, 10));
        assert!(pool.take().is_some());
        assert_eq!(pages.made(), 30, "nothing made after the fill");
    }

    /// **A page the source refuses is an ordinary page, never a refused fill**: of 30 pages the source makes 12; the
    /// pool counts 30, 12 registered and 18 ordinary, with the refusal's words; the 13th publication is the
    /// synchronous copy. A budget smaller than the threads uses one thread a page.
    #[test]
    fn a_refused_page_is_ordinary_and_named() {
        let pages = Pages::new(12);
        let (mut pool, filled) = fill(30, &pages);
        assert_eq!(
            (filled.pages, filled.registered, filled.ordinary()),
            (30, 12, 18)
        );
        assert_eq!(filled.reason.as_deref(), Some("out of pinned memory"));
        assert_eq!((pool.pages(), pool.free_pages()), (30, 12));
        let taken: Vec<_> = (0..13).map(|_| pool.take()).collect();
        assert!(taken[..12].iter().all(Option::is_some) && taken[12].is_none());

        let (_, two) = fill(2, &Pages::new(u64::MAX));
        assert_eq!((two.pages, two.registered), (2, 2));
    }

    /// **An engine with no page-locked page keeps every page ordinary**, and a budget of zero holds none.
    #[test]
    fn no_source_or_no_budget_is_synchronous() {
        let mut none = Pool::default();
        none.configure(26 * PAGE, PAGE, None);
        let filled = none.fill();
        assert_eq!((filled.pages, filled.registered, none.pages()), (26, 0, 26));
        assert!(filled.reason.is_some());
        assert!(none.take().is_none());

        let mut off = Pool::default();
        off.configure(0, PAGE, Some(Pages::new(u64::MAX)));
        assert_eq!(
            off.fill(),
            Filled {
                pages: 0,
                registered: 0,
                reason: None
            }
        );
    }

    /// A new budget frees every page of the old one before the fill makes the new one's.
    #[test]
    fn a_new_budget_frees_the_pool() {
        let pages = Pages::new(u64::MAX);
        let (mut pool, _) = fill(8, &pages);
        pool.configure(3 * PAGE, PAGE, Some(pages.clone()));
        assert_eq!(pool.pages(), 0);
        pool.fill();
        assert_eq!((pool.pages(), pages.made()), (3, 11));
        pool.configure(0, PAGE, Some(pages));
        assert_eq!(pool.pages(), 0);
    }
}
