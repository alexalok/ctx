use super::*;

impl VerifiedIndex {
    /// Returns the newest live Core event timestamp in this pinned generation,
    /// or `None` if no event is timestamped. Never loads stored Core records.
    pub fn latest_event_timestamp_unix_ms(&self) -> Result<Option<i64>> {
        let field = fields_from_schema(self.searcher.schema())?.event_range_order;
        let segments = self.searcher.segment_readers();
        let inverted_indexes = segments
            .iter()
            .map(|segment| segment.inverted_index(field))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        // Class one starts the undated tail. This bound includes i64::MAX.
        let streams = inverted_indexes
            .iter()
            .map(|inverted| inverted.terms().range().lt([1_u8]).backward().into_stream())
            .collect::<std::io::Result<Vec<_>>>()?;
        // Stop at the first globally live key, even if older segments have
        // long runs of deleted events at the top of their local ranges.
        let mut merged = OrderedTermMerger::Descending(ReverseTermMerger::new(streams));
        while merged.advance()? {
            #[cfg(any(test, feature = "test-support"))]
            EVENT_RANGE_ORDER_TERM_VISITS
                .set(EVENT_RANGE_ORDER_TERM_VISITS.get().saturating_add(1));
            for (segment_ord, term_info) in merged.current_segment_ords_and_term_infos() {
                if let Some(alive) = segments[segment_ord].alive_bitset() {
                    let postings = inverted_indexes[segment_ord]
                        .read_postings_from_terminfo(&term_info, IndexRecordOption::Basic)?;
                    if postings.doc_freq_given_deletes(alive) == 0 {
                        continue;
                    }
                }
                return Ok(EventRangeOrderKey::decode(merged.key())?.occurred_at_unix_ms());
            }
        }
        Ok(None)
    }
}
