//! Meeting data is private from the first write, including files made by ffmpeg.
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

/// Called once at process entry, before GTK, threads or child processes.
pub fn init() {
    unsafe { libc::umask(0o077) };
}

/// Only for the recorder's own directories. Never walk or chmod their contents.
pub fn private_dir(path: &Path) -> io::Result<()> {
    DirBuilder::new().recursive(true).mode(0o700).create(path)?;
    let dir = File::options()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path)?;
    if dir.metadata()?.permissions().mode() & 0o777 != 0o700 {
        dir.set_permissions(fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Reserve the leaf in one mkdir. Number collisions, including concurrent imports.
pub fn reserve(preferred: &Path) -> io::Result<PathBuf> {
    let parent = preferred.parent().ok_or(io::ErrorKind::InvalidInput)?;
    private_dir(parent)?;
    let name = preferred.file_name().ok_or(io::ErrorKind::InvalidInput)?;
    let mut candidate = preferred.to_owned();
    for n in 2u64.. {
        match DirBuilder::new().mode(0o700).create(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                let mut numbered = name.to_owned();
                numbered.push(format!(" {n}"));
                candidate = parent.join(numbered);
            }
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

pub fn create(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
}

/// A full disk must not truncate the last good transcript or recovery note.
pub fn write(path: impl AsRef<Path>, contents: impl AsRef<[u8]>) -> io::Result<()> {
    let path = path.as_ref();
    let dir = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    tmp.write_all(contents.as_ref())?;
    tmp.as_file().sync_all()?;
    tmp.persist(path)?;
    File::open(dir)?.sync_all()
}

/// A successful encoder exit alone is not enough to discard the source.
pub fn verify(path: &Path) -> io::Result<()> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(io::Error::other(format!(
            "empty output: {}",
            path.display()
        )));
    }
    file.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_minute_and_title_never_reuse_a_meeting_or_staging_folder() {
        let temp = tempfile::tempdir().unwrap();
        for leaf in ["Meetings/202612281230 Weekly", "cache/123456"] {
            let preferred = temp.path().join(leaf);
            let first = reserve(&preferred).unwrap();
            write(first.join("audio.ogg"), b"original").unwrap();
            let next = reserve(&preferred).unwrap();
            assert_ne!(first, next);
            assert!(crate::ui::folder_is_for(&next, &preferred));
            assert!(!next.join("audio.ogg").exists());
            assert_eq!(fs::read(first.join("audio.ogg")).unwrap(), b"original");
        }
    }

    #[test]
    fn private_from_creation_with_permissive_parent() {
        // Never change the umask of the parallel test runner.
        if std::env::var_os("OMR_UMASK_CHILD").is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "storage::tests::private_from_creation_with_permissive_parent",
                ])
                .env("OMR_UMASK_CHILD", "1")
                .status()
                .unwrap();
            assert!(result.success());
            return;
        }
        unsafe { libc::umask(0) };
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("Meetings");
        fs::create_dir(&root).unwrap();
        let meeting = reserve(&root.join("Weekly")).unwrap();
        let stage = reserve(&temp.path().join("cache/123")).unwrap();
        let raw = stage.join("mic.raw");
        create(&raw).unwrap();
        let transcript = meeting.join("transcript.md");
        write(&transcript, "test").unwrap();
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        for dir in [&root, &meeting, &stage] {
            assert_eq!(mode(dir), 0o700);
        }
        assert_eq!(mode(&raw), 0o600);
        assert_eq!(mode(&transcript), 0o600);
        init();
        let track = meeting.join(".tracks");
        private_dir(&track).unwrap();
        let encoded = track.join("mic.ogg");
        assert!(
            std::process::Command::new("ffmpeg")
                .args(["-v", "error", "-f", "lavfi", "-i", "anullsrc", "-t", "0.1"])
                .arg(&encoded)
                .status()
                .unwrap()
                .success()
        );
        assert_eq!(mode(&track), 0o700);
        assert_eq!(mode(&encoded), 0o600);
    }
}
