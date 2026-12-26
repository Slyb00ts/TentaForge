//! Writes the PTX of the trial package's programs: nano_dump <dir>.
use tenta_backend_nvidia::{
    emitter::kernels::nemochonk::{block, router, sparse::partial::units},
    kernel::Target,
};
fn main() {
    let dir = std::env::args().nth(1).unwrap();
    for (target, name) in [(Target::Sm121a, "121"), (Target::Sm86, "86")] {
        let write = |what: &str, text: &str| {
            std::fs::write(format!("{dir}/{what}-{name}.ptx"), text).unwrap();
        };
        write(
            "attend",
            units::nano_row_attend(target).unwrap().image.text(),
        );
        write(
            "router",
            router::nano_router_rows(target).unwrap().image.text(),
        );
        write(
            "state",
            block::nano_recurrence_halves(target).unwrap().image.text(),
        );
        write(
            "history",
            block::nano_history_halves(target).unwrap().image.text(),
        );
    }
}
