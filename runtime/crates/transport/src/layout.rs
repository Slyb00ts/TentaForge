// =============================================================================
// File: layout.rs
// Description: The one mechanism this crate uses to describe a byte layout: a single list that
//              expands into the field enum, the wire-order table, every width and every offset.
// Example: wire_layout! { pub enum GreetingField; ... fields { Challenge => 32, "challenge" } }
// =============================================================================

/// Expands one list of fields into a complete, self-checking byte layout.
///
/// The frame header had this mechanism from the start (`frame_fields!`); the handshake body did
/// not, and the 2026-08-24 verification found four hand-written offsets across four functions
/// parsing untrusted bytes **before** the peer is authenticated. Rather than give the handshake a
/// second copy of the same macro, the macro moved here and both layouts expand from it.
///
/// What one invocation produces:
///
/// - the field enum, with one variant per listed field;
/// - the wire-order table, whose length comes from the list rather than from a hand-written number;
/// - `width()` and `as_str()`, matched exhaustively over the same list;
/// - `offset()`, computed by summing the widths before a field — never written down;
/// - one `const _: usize = Field::<variant>.offset()` per variant, so a variant the table does not
///   list is `error[E0080]` at build time rather than a run-time panic;
/// - the total byte count, as the sum of the table;
/// - a `const` block asserting the table tiles that total exactly: no gap, no overlap.
macro_rules! wire_layout {
    (
        $(#[$enum_doc:meta])*
        pub enum $field:ident;
        $(#[$table_doc:meta])*
        pub const $table:ident;
        $(#[$bytes_doc:meta])*
        pub const $bytes:ident;
        fields { $($variant:ident => $width:literal, $name:literal),+ $(,)? }
    ) => {
        $(#[$enum_doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $field {
            $($variant,)+
        }

        $(#[$table_doc])*
        pub const $table: [$field; { [$(stringify!($variant)),+].len() }] =
            [$($field::$variant),+];

        impl $field {
            /// How many bytes the field occupies.
            #[must_use]
            pub const fn width(self) -> usize {
                match self {
                    $(Self::$variant => $width,)+
                }
            }

            /// The field's name, for a refusal a human has to read.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $name,)+
                }
            }

            /// Where the field starts: the sum of the widths of everything before it in the table.
            ///
            /// Computed, never written down. An offset written down twice is the pair this tree has
            /// been punished for five times.
            #[must_use]
            #[allow(
                clippy::indexing_slicing,
                reason = "`<[T]>::get` is not const; the index is bounded by the loop condition"
            )]
            #[allow(
                clippy::panic,
                reason = "the state is unreachable by construction and the alternative is worse: \
                          the enum and the table are expanded from one `wire_layout!` list, so a \
                          variant outside the table cannot be written, and the per-variant `const` \
                          items below make the compiler evaluate this function for every variant \
                          the list names; returning some offset instead would silently overlay one \
                          field on another"
            )]
            pub const fn offset(self) -> usize {
                let mut index = 0;
                let mut offset = 0;
                while index < $table.len() {
                    // The index is bounded by the loop condition, and there is no `get` in const
                    // context here.
                    let field = $table[index];
                    if field as u8 == self as u8 {
                        return offset;
                    }
                    offset += field.width();
                    index += 1;
                }
                panic!(concat!(
                    stringify!($table),
                    " does not list every ",
                    stringify!($field),
                    " variant"
                ))
            }
        }

        // One item per variant, and the reason they exist is the compiler, not the reader:
        // `offset()` is a `const fn`, so each of these forces it to be evaluated at compile time
        // for that variant. A variant the table did not receive would walk the table, find
        // nothing, and hit the `panic!` **during compilation** — `error[E0080]`, not a run-time
        // surprise.
        $(
            const _: usize = $field::$variant.offset();
        )+

        $(#[$bytes_doc])*
        #[allow(
            clippy::indexing_slicing,
            reason = "same const-context bound as the generated `offset`"
        )]
        pub const $bytes: usize = {
            let mut index = 0;
            let mut total = 0;
            while index < $table.len() {
                total += $table[index].width();
                index += 1;
            }
            total
        };

        /// Compile-time proof that the table tiles its total exactly: every field starts where the
        /// sum of the widths before it says it does, with no gap and no overlap, and the last one
        /// ends at the generated byte count.
        #[allow(
            clippy::indexing_slicing,
            reason = "same const-context bound as the generated `offset`"
        )]
        const _: () = {
            let mut index = 0;
            let mut cursor = 0;
            while index < $table.len() {
                let field = $table[index];
                assert!(
                    field.offset() == cursor,
                    concat!(
                        "a field of ",
                        stringify!($table),
                        " does not start where the widths before it put it"
                    )
                );
                cursor += field.width();
                index += 1;
            }
            assert!(
                cursor == $bytes,
                concat!(stringify!($table), " does not tile ", stringify!($bytes))
            );
        };
    };
}

pub(crate) use wire_layout;
