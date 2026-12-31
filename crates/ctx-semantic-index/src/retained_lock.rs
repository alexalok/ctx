use std::{
    fs::File,
    io,
    time::{Duration, Instant},
};

/// One search shares this wait allowance across manifest reads, validation
/// and any retry after a concurrent publication. Mapping time is not charged.
#[derive(Default)]
pub struct RetainedLockBudget {
    waited: Duration,
    #[cfg(test)]
    on_wait: Option<Box<dyn FnOnce()>>,
}

impl RetainedLockBudget {
    /// Share the same bounded allowance across query-service calls and any
    /// publication retry. A remote peer can only decrease available time.
    pub fn spent_nanos(&self) -> u64 {
        self.waited.as_nanos().min(1_000_000_000) as u64
    }

    pub fn account_spent_nanos(&mut self, spent: u64) {
        self.waited = self.waited.max(Duration::from_nanos(spent));
    }

    pub(crate) fn lock_shared(&mut self, file: &File) -> io::Result<()> {
        let start = Instant::now();
        self.acquire(
            || fs2::FileExt::try_lock_shared(file),
            |offset| {
                std::thread::sleep(offset.saturating_sub(start.elapsed()));
                start.elapsed()
            },
        )
    }

    // Offsets are measured from the first attempt at this checkpoint. Retry
    // only the lock syscall, never the open, identity checks or payload scan.
    fn acquire(
        &mut self,
        mut try_lock: impl FnMut() -> io::Result<()>,
        mut wait_until: impl FnMut(Duration) -> Duration,
    ) -> io::Result<()> {
        let remaining = Duration::from_secs(1).saturating_sub(self.waited);
        let mut elapsed = Duration::ZERO;
        let mut result = try_lock();
        for ms in [100, 200, 400, 600, 800] {
            if elapsed >= remaining
                || !matches!(&result, Err(e) if e.raw_os_error() == fs2::lock_contended_error().raw_os_error())
            {
                break;
            }
            let offset = Duration::from_millis(ms).min(remaining);
            if offset <= elapsed {
                continue;
            }
            #[cfg(test)]
            if let Some(release) = self.on_wait.take() {
                release();
            }
            elapsed = wait_until(offset);
            result = try_lock();
        }
        self.waited += elapsed;
        result
    }

    #[cfg(test)]
    pub(crate) fn on_wait(&mut self, release: impl FnOnce() + 'static) {
        self.on_wait = Some(Box::new(release));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retries_use_elapsed_offsets_and_share_one_second_across_acquisitions() {
        let mut budget = RetainedLockBudget::default();
        for expected in [&[100, 200, 400, 600, 800][..], &[100, 200], &[]] {
            let mut offsets = Vec::new();
            let result = budget.acquire(
                || Err(fs2::lock_contended_error()),
                |offset| {
                    offsets.push(offset.as_millis());
                    offset
                },
            );
            assert!(result.is_err());
            assert_eq!(offsets, expected);
        }
        // Expired wait allowance still permits the immediate probe.
        budget
            .acquire(|| Ok(()), |_| panic!("unexpected wait"))
            .unwrap();
    }

    #[test]
    fn oversleep_consumes_the_budget_and_skips_missed_offsets() {
        let mut budget = RetainedLockBudget::default();
        let mut offsets = Vec::new();
        let _ = budget.acquire(
            || Err(fs2::lock_contended_error()),
            |offset| {
                offsets.push(offset.as_millis());
                offset + Duration::from_millis(350)
            },
        );
        assert_eq!(offsets, [100, 600]);
        let _ = budget.acquire(
            || Err(fs2::lock_contended_error()),
            |offset| {
                assert_eq!(offset, Duration::from_millis(50));
                offset
            },
        );
        assert_eq!(budget.waited, Duration::from_secs(1));
    }

    #[test]
    fn other_io_failures_do_not_consume_the_budget() {
        let mut budget = RetainedLockBudget::default();
        let error = budget
            .acquire(
                || Err(io::ErrorKind::PermissionDenied.into()),
                |_| panic!("unexpected wait"),
            )
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(budget.waited, Duration::ZERO);
    }
}
