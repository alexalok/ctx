use super::*;

impl VerifiedIndex {
    /// Opens exactly the generation held by a process-scoped read lease using
    /// only an existing publication-time physical certification and bounded
    /// metadata validation. If a writer changes hard-link metadata, it hashes
    /// against the published digest. It never installs, refreshes, or recovers
    /// durable index state; unavailable or stale certification fails closed.
    #[doc(hidden)]
    pub fn open_generation_read_lease(
        root: impl AsRef<Path>,
        lease: &GenerationReadLease,
    ) -> Result<Self> {
        Self::open_generation_read_lease_with_verification(
            root.as_ref(),
            lease,
            ReopenPhysicalVerification::ReadOnly,
            false,
        )
        .map(|(index, _)| index)
    }

    fn open_generation_read_lease_with_verification(
        root: &Path,
        lease: &GenerationReadLease,
        physical_verification: ReopenPhysicalVerification,
        lazy_manifest: bool,
    ) -> Result<(
        Self,
        Option<(ActiveGenerationPointer, CertifiedPhysicalIntegrity)>,
    )> {
        let control_directory =
            DurableMmapDirectory::open(root).map_err(tantivy::TantivyError::from)?;
        let root = control_directory.root_path().to_path_buf();
        if lease.root() != root {
            return Err(IndexError::InvalidGenerationRetentionLease);
        }
        let first_pointer = load_active_generation_pointer(&root)?
            .ok_or(IndexError::MissingActiveGenerationPointer)?;
        let first_result = Self::open_slot_with_certification(
            &root,
            &first_pointer,
            lease.target(),
            physical_verification,
            lazy_manifest,
            |actual_generation_id| IndexError::PinnedGenerationMismatch {
                expected_generation_id: lease.generation_id().to_owned(),
                actual_generation_id,
            },
        );
        let observed_pointer = load_active_generation_pointer(&root)?
            .ok_or(IndexError::MissingActiveGenerationPointer)?;
        if observed_pointer == first_pointer {
            return first_result
                .map(|(index, proof)| (index, proof.map(|proof| (first_pointer, proof))));
        }

        let retry_result = Self::open_slot_with_certification(
            &root,
            &observed_pointer,
            lease.target(),
            physical_verification,
            lazy_manifest,
            |actual_generation_id| IndexError::PinnedGenerationMismatch {
                expected_generation_id: lease.generation_id().to_owned(),
                actual_generation_id,
            },
        );
        if load_active_generation_pointer(&root)?.as_ref() != Some(&observed_pointer) {
            return Err(IndexError::ConcurrentGenerationChange);
        }
        retry_result.map(|(index, proof)| (index, proof.map(|proof| (observed_pointer, proof))))
    }

    /// Moves this reader's already selected retained-peer lease into a peer
    /// reader.
    #[doc(hidden)]
    pub fn take_retained_generation_peer_for_reader(&mut self) -> Result<Option<Self>> {
        let Some((lease, verification)) = self
            ._reader_leases
            .as_mut()
            .and_then(|leases| leases.peer.take())
        else {
            return Ok(None);
        };
        Self::open_owned_lease(lease, self.lazy_manifest, verification).map(Some)
    }

    /// Releases the active reader before opening its already-pinned peer.
    /// Compact output needs only bounded ID-prefix results from the active
    /// generation, so its searcher and manifest need not overlap the peer's.
    #[doc(hidden)]
    pub fn into_retained_generation_peer_for_reader(self) -> Result<Option<Self>> {
        let Self {
            searcher,
            manifest,
            generation_id,
            semantic_eligibility_postings,
            _reader_leases,
            lazy_manifest,
            ..
        } = self;
        let (peer, target) = match _reader_leases {
            Some(ReaderLeaseBundle { target, peer }) => (peer, Some(target)),
            None => (None, None),
        };
        drop_generation_backed_resources_before_target_lease(
            searcher,
            semantic_eligibility_postings,
            None::<GenerationReadLease>,
            target,
        );
        drop((manifest, generation_id));
        peer.map(|(lease, verification)| Self::open_owned_lease(lease, lazy_manifest, verification))
            .transpose()
    }

    /// Open the exact durable target, retaining its reclamation lease through
    /// the last read. Never recover or refresh physical certification on disk.
    pub fn open_retained_read_only(
        root: &Path,
        authority: &GenerationRetentionLease,
    ) -> Result<Self> {
        let lease = acquire_retained_generation_read_lease(root, authority)?;
        Self::open_owned_lease(lease, true, ReopenPhysicalVerification::RetainedReadOnly)
    }

    fn open_owned_lease(
        lease: GenerationReadLease,
        lazy_manifest: bool,
        verification: ReopenPhysicalVerification,
    ) -> Result<Self> {
        let (mut peer, recertified) = lease
            .with_root_access(|root| {
                Self::open_generation_read_lease_with_verification(
                    root,
                    &lease,
                    verification,
                    lazy_manifest,
                )
            })
            .map_err(IndexError::from)??;
        if let Some((pointer, certified)) = recertified {
            let _ = cache_recertified_physical_integrity(
                lease.root(),
                &pointer,
                lease.target(),
                peer.searcher.index(),
                &certified,
            );
        }
        peer._reader_leases = Some(ReaderLeaseBundle {
            target: lease,
            peer: None,
        });
        Ok(peer)
    }
}
