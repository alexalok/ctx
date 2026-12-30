use super::{publication, Result};

pub fn active_generation_id_from_pointer(root: &std::path::Path) -> Result<Option<String>> {
    Ok(publication::load_active_generation_pointer(root)?
        .map(|pointer| pointer.active().generation_id().to_owned()))
}

/// Identifies a job overtaken by one publication without opening another index.
pub fn previous_generation_id_from_pointer(root: &std::path::Path) -> Result<Option<String>> {
    Ok(
        publication::load_active_generation_pointer(root)?.and_then(|pointer| {
            pointer
                .previous()
                .map(|slot| slot.generation_id().to_owned())
        }),
    )
}

pub fn active_generation_has_previous_from_pointer(root: &std::path::Path) -> Result<bool> {
    Ok(publication::load_active_generation_pointer(root)?
        .is_some_and(|pointer| pointer.previous().is_some()))
}
