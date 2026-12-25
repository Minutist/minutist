//! Panics that the caller expects and handles.
//!
//! A panic hook runs even when the panic is caught. [`is_expected`] lets the
//! hook tell a handled panic from a crash.

use std::cell::Cell;

thread_local! {
    static EXPECTED: Cell<bool> = const { Cell::new(false) };
}

/// Whether a panic on this thread is inside [`catch`].
pub fn is_expected() -> bool {
    EXPECTED.get()
}

/// Run `op` and return `None` if it panics. The caller must discard anything a
/// panicking `op` may have left half changed.
pub fn catch<T>(op: impl FnOnce() -> T) -> Option<T> {
    let outer = EXPECTED.replace(true);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(op));
    EXPECTED.set(outer);
    result.ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_caught_panic_is_expected_only_while_it_runs() {
        assert!(!is_expected());
        assert_eq!(catch(is_expected), Some(true));
        assert_eq!(catch(|| -> u8 { panic!("handled") }), None);
        assert!(!is_expected());
    }
}
