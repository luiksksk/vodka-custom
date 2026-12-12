//! Compiled host pipelines kept on disk, one cached blob each.
//!
//! Each host pipeline's own cache, `GetCachedBlob`, is kept in a file of
//! its own, named by a hash of all that its host description holds
//! ([`name`]: kind, root signature, the translated shaders' code, which
//! changes when a translation does, and the graphics state), and handed
//! back at creation as `D3D12_CACHED_PIPELINE_STATE`. A pipeline is
//! written once, when it is made, and nothing written is written again.
//!
//! The host's pipeline library, which this replaced, is written whole at
//! every save: 5.35 GB with the pipelines of earlier translations in it,
//! over 79 s under Proton, and a run that ended before a save did lost all
//! it had compiled (two runs compiled the same 2,500 one after
//! the other).
//!
//! - An entry is `blobs/<first two hex digits>/<the rest>` beside the
//!   library's file: a header of ours (a tag, the blob's length and a hash
//!   of it), then the host's blob. A file that is short, of another tag or
//!   whose hash does not match is counted as damaged and taken as absent.
//! - Entries are written by sharded workers (at the compiling workers'
//!   priority while the title is held for its pipelines, below normal in
//!   play), to a temporary name and renamed when complete: a
//!   file under an entry's name is always whole. The locks shared with
//!   creation are the map of blobs still queued, held for a lookup, an
//!   insert or a removal and never over a disk call, and the count of
//!   bytes queued ([`ByteGate`]), which a pipeline worker waits on, before
//!   it takes the map, while the queue is full (at most 256 MiB, or an
//!   eighth of the commit headroom); a title thread does not wait, and its
//!   blob is then not kept. What the queue holds
//!   when the process is killed is lost and compiled again by the next run.
//! - The host refuses a blob of another adapter, driver or vkd3d-proton
//!   build (`D3D12_ERROR_ADAPTER_NOT_FOUND`, `D3D12_ERROR_DRIVER_VERSION_MISMATCH`,
//!   also for a blob it finds damaged) or of another description
//!   (`E_INVALIDARG`): vkd3d-proton's `d3d12_cached_pipeline_state_validate`.
//!   The pipeline is then created without it, the code counted, and the
//!   entry replaced.
//!   Under vkd3d-proton each such host has a folder of its own
//!   ([`vkd3d_host`]), so only a blob it finds damaged is refused there.
//! - Under vkd3d-proton a pipeline made without a library has a
//!   `VkPipelineCache` of its own, and its blob holds that cache's data and
//!   the pipeline's SPIR-V, while vkd3d-proton keeps no cache of its own
//!   ([`prepare_host`]); with its own cache a blob holds no driver data.
//! - The list of the title's creations (`created`) is appended to by the
//!   writer (at most every 20 s, from the sweep), and at the end.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

/// The cache's folder for pipelines: the entries in `blobs/` under it, the
/// lists of the title's creations (`super::created`) beside them.
static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps compiled pipelines and the lists of the title's creations in
/// `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder they are kept in, if any.
pub(crate) fn dir() -> Option<&'static PathBuf> {
    DIR.get()
}

/// The entries' folder: one of its own with the GPU capture library in
/// the process, which the host takes no other run's pipelines with
/// (`crate::pix`), and under vkd3d-proton one for each host the blobs are
/// made for ([`vkd3d_host`]).
fn entries() -> Option<&'static Path> {
    static ENTRIES: OnceLock<PathBuf> = OnceLock::new();
    let dir = DIR.get()?;
    Some(
        ENTRIES
            .get_or_init(|| {
                if crate::pix::capturing() {
                    dir.join("blobs-pix")
                } else if let Some(host) = vkd3d_host() {
                    dir.join(format!("blobs-{host}"))
                } else {
                    dir.join("blobs")
                }
            })
            .as_path(),
    )
}

/// Under vkd3d-proton, what it takes a cached blob by, as 16 hex digits:
/// a hash of the blob header's version, vendor and device, its build, its
/// shader interface key and the driver's cache UUID
/// (`struct vkd3d_pipeline_blob`, `d3d12_cached_pipeline_state_validate`:
/// a blob that differs in one of them is refused), read from the blob of
/// a pipeline of our own (`crate::indirect::own_pipeline`). `None` on
/// Windows, where a blob's layout is the driver's own, and if that
/// pipeline or its blob is not to be had.
///
/// The entries of each such host are in a folder of their own, so a run
/// of one neither is refused the other's nor writes its own over them:
/// the interface key differs by `VKD3D_CONFIG` (`fault`,
/// `descriptor_qa_checks`) and by the extensions left to vkd3d-proton
/// (`VKD3D_DISABLE_EXTENSIONS`), the UUID by driver version. In one folder,
/// 818 compute pipelines of one run were refused the blobs an earlier run
/// of another interface key had written under their names, and compiled
/// for 5 s each at the load.
fn vkd3d_host() -> Option<&'static str> {
    static HOST: OnceLock<Option<String>> = OnceLock::new();
    HOST.get_or_init(|| {
        if !crate::host::on_wine() {
            return None;
        }
        let Some(pso) = crate::indirect::own_pipeline() else {
            tracing::warn!("pipeline blobs: no pipeline of ours to read the host from, the entries are in `blobs`");
            return None;
        };
        // SAFETY: a live pipeline; the header is copied out before the blob is let go.
        let header = unsafe { pso.GetCachedBlob() }.ok().and_then(|blob| {
            // SAFETY: the blob's own bytes, alive until it is released.
            let bytes =
                unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
            // Version, vendor, device (12 bytes), a checksum of the
            // contents (4), then build, interface key and UUID (32).
            (bytes.len() >= 48).then(|| [&bytes[..12], &bytes[16..48]].concat())
        });
        let Some(header) = header else {
            tracing::warn!("pipeline blobs: no cached blob of our own pipeline to read the host from, the entries are in `blobs`");
            return None;
        };
        // FNV-1a, 64 bits.
        let hash = header.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        let word = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap_or_default());
        let host = format!("{hash:016x}");
        tracing::info!(
            folder = %format!("blobs-{host}"),
            build = %format!("{:x}", word(12)),
            interface_key = %format!("{:x}", word(20)),
            cache_uuid = %header[28..44].iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "pipeline blobs: this host's entries (vkd3d-proton's build, its shader interface key and the driver's cache UUID)"
        );
        Some(host)
    })
    .as_deref()
}

/// Appends the title's creations the list on disk lacks
/// (`super::created::save`), and says so.
pub(crate) fn save_created() {
    static CREATED_SAVE_LOCK: Mutex<()> = Mutex::new(());
    let _guard = CREATED_SAVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match super::created::save() {
        Some(Ok((new, listed))) if new > 0 => {
            tracing::debug!(new, listed, "pipeline creations: listed for the next start")
        }
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline creations: the list for the next start is not saved"),
        _ => {}
    }
    match super::manifest::flush() {
        Some(Ok(entries)) => tracing::debug!(entries, "pipeline warm manifest: saved for the next start"),
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline warm manifest: not saved"),
        None => {}
    }
}

/// The option of vkd3d-proton's `VKD3D_CONFIG` that has it keep compiled
/// pipelines in the application's library.
const APP_CACHE: &str = "pipeline_library_app_cache";

/// Called before the host device is made: under Wine (vkd3d-proton), with
/// pipelines kept on disk, asks vkd3d-proton to keep no cache of its own,
/// so that a pipeline's cached blob holds what it is made from.
///
/// vkd3d-proton keeps a shader cache of its own (`vkd3d-proton.cache` in
/// the working folder) and then gives the application a library of names
/// only: it enforces `global_pipeline_cache` (`device_workarounds.c`,
/// "shader_cache is used, global_pipeline_cache is enforced"), with which
/// `CreatePipelineLibrary` stores neither the SPIR-V nor the driver's
/// compiled pipeline (`d3d12_device_CreatePipelineLibrary`). Its own cache
/// on an NVIDIA card holds shader module identifiers only (2,407 entries of
/// 200 bytes in one), which answer only while the driver's cache
/// still has the pipeline; else the DXIL is converted and compiled again.
/// Measured offline under Proton on the RTX 5090 with the driver's cache
/// off, 11 compute pipelines, made by one process and loaded by the next:
/// as before, a library of 1,816 bytes and every load as slow as a compile
/// (1.7-2.6 s for the 300 KB programs); with this option, 4.2 MB and each
/// load 1-23 ms. A pipeline made without a library then has a
/// `VkPipelineCache` of its own, and its cached blob holds that cache's
/// data and the pipeline's SPIR-V (`vkd3d_serialize_pipeline_state`).
/// vkd3d-proton reads `VKD3D_CONFIG` once, when the first
/// device is made, from this process's environment.
pub(crate) fn prepare_host() {
    if DIR.get().is_none() || !crate::host::on_wine() {
        return;
    }
    let config = std::env::var("VKD3D_CONFIG").unwrap_or_default();
    if config.split([',', ';']).any(|o| o.trim() == APP_CACHE) {
        return;
    }
    let config = if config.trim().is_empty() { APP_CACHE.to_owned() } else { format!("{config},{APP_CACHE}") };
    // SAFETY: on Windows the standard library sets the variable under its
    // own lock with SetEnvironmentVariableW, which is safe to call while
    // other threads run; nothing holds a pointer into the environment.
    unsafe { std::env::set_var("VKD3D_CONFIG", &config) };
    tracing::info!(
        config,
        "vkd3d-proton: keeps compiled pipelines in their cached blobs, not in a cache of its own"
    );
}

/// Host pipelines made, and created from their blobs, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);

/// The pipeline creations running now: thread, what (load, make), the
/// pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next: its shaders.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// The pipeline this thread is making ([`label`]).
fn label_now() -> String {
    LABEL.with(|l| l.borrow().clone())
}

/// A creation of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64, #[allow(dead_code)] larp_tracy::Zone);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    let zone = larp_tracy::Zone::at(match what {
        "load" => larp_tracy::location!("pipeline: load"),
        _ => larp_tracy::location!("pipeline: create"),
    });
    zone.text(format_args!("{label}"));
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since, zone)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the pipeline creations
/// running at that moment.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipelines: ");
    let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
    if calls.is_empty() {
        text.push_str("no creation running");
    }
    for (i, (thread, what, name, since)) in calls.iter().enumerate() {
        let _ = write!(
            text,
            "{}{what} of {name} running for {:.1} ms on thread {thread}",
            if i == 0 { "" } else { ", " },
            now.saturating_sub(*since) as f64 / 1000.0
        );
    }
    text
}

/// A pipeline's name on disk: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// The entry's file for the pipeline named `name` ([`name`], 32 hex
/// digits).
fn path_of(dir: &Path, name: &str) -> PathBuf {
    let split = name.len().min(2);
    dir.join(&name[..split]).join(&name[split..])
}

/// An entry's header: [`TAG`], the blob's length (u64, little-endian) and
/// the first 16 bytes of its blake3 hash; the blob follows.
const TAG: &[u8; 8] = b"VICBLOB1";
const HEADER: usize = 8 + 8 + 16;

fn header(blob: &[u8]) -> [u8; HEADER] {
    let mut header = [0u8; HEADER];
    header[..8].copy_from_slice(TAG);
    header[8..16].copy_from_slice(&(blob.len() as u64).to_le_bytes());
    header[16..].copy_from_slice(&blake3::hash(blob).as_bytes()[..16]);
    header
}

fn validated_payload(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.len() <= HEADER || &bytes[..8] != TAG {
        return None;
    }
    let payload = &bytes[HEADER..];
    let expected = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    (expected == payload.len() as u64
        && bytes[16..HEADER] == blake3::hash(payload).as_bytes()[..16])
        .then_some(payload)
}

fn hex_pair(pair: &[u8; 2]) -> Option<u8> {
    let digit = |b: u8| char::from(b).to_digit(16).map(|n| n as u8);
    Some((digit(pair[0])? << 4) | digit(pair[1])?)
}

fn parse_hex<const N: usize>(hex: &str) -> Option<[u8; N]> {
    let (pairs, remainder) = hex.as_bytes().as_chunks::<2>();
    if pairs.len() != N || !remainder.is_empty() {
        return None;
    }
    let mut bytes = [0; N];
    for (byte, pair) in bytes.iter_mut().zip(pairs) {
        *byte = hex_pair(pair)?;
    }
    Some(bytes)
}

/// The 256 pipeline key prefixes. The scan records candidate files from
/// directory metadata; a normal load verifies the header and payload hash.
struct DiskIndex([RwLock<HashSet<[u8; 16]>>; 256]);

impl DiskIndex {
    fn scan(dir: &Path) -> Self {
        let index = Self(std::array::from_fn(|_| RwLock::new(HashSet::new())));
        let Ok(entries) = std::fs::read_dir(dir) else {
            return index;
        };
        let buckets: Vec<_> = entries
            .flatten()
            .filter_map(|entry| {
                if !entry.file_type().ok()?.is_dir() {
                    return None;
                }
                let [prefix] = parse_hex(entry.file_name().to_str()?)?;
                Some((prefix, entry.path()))
            })
            .collect();

        let next = AtomicUsize::new(0);
        let scan_buckets = || {
            while let Some((prefix, path)) = buckets.get(next.fetch_add(1, Relaxed)) {
                let Ok(entries) = std::fs::read_dir(path) else {
                    continue;
                };
                let keys: Vec<_> = entries
                    .flatten()
                    .filter_map(|entry| {
                        let name = entry.file_name();
                        let suffix: [u8; 15] = parse_hex(name.to_str()?)?;
                        if !entry
                            .metadata()
                            .is_ok_and(|m| m.is_file() && m.len() > HEADER as u64)
                        {
                            return None;
                        }
                        let mut key = [0; 16];
                        key[0] = *prefix;
                        key[1..].copy_from_slice(&suffix);
                        Some(key)
                    })
                    .collect();
                index.0[usize::from(*prefix)]
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(keys);
            }
        };
        std::thread::scope(|scope| {
            for _ in 1..buckets.len().min(8) {
                let _ = std::thread::Builder::new().spawn_scoped(scope, &scan_buckets);
            }
            scan_buckets();
        });
        index
    }

    fn contains(&self, key: &[u8; 16]) -> bool {
        self.0[usize::from(key[0])]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(key)
    }

    fn insert(&self, key: [u8; 16]) {
        self.0[usize::from(key[0])]
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key);
    }

    fn remove(&self, key: &[u8; 16]) {
        self.0[usize::from(key[0])]
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key);
    }
}

static DISK_INDEX: OnceLock<DiskIndex> = OnceLock::new();

fn disk_index(dir: &Path) -> &'static DiskIndex {
    DISK_INDEX.get_or_init(|| DiskIndex::scan(dir))
}

fn invalidate_indexed(name: &str) {
    if let (Some(dir), Some(key)) = (entries(), parse_hex(name)) {
        disk_index(dir).remove(&key);
    }
}

/// The archive's files and records: `blobs.pack` (a magic, then each blob's
/// record appended) and `blobs.idx` (an entry each), beside the loose
/// entries (`blobs/<xx>/<rest>`), which are still read and still written when
/// the archive cannot be.
const PACK_FILE: &str = "blobs.pack";
const PACK_IDX_FILE: &str = "blobs.idx";
const PACK_MAGIC: &[u8; 8] = b"VICPKB01";
const PACK_IDX_MAGIC: &[u8; 8] = b"VICPKI01";
/// A record: its magic, the key, the blob's length and CRC-32, then the blob.
const PACK_REC_MAGIC: &[u8; 4] = b"PKS0";
const PACK_REC_HEADER: usize = 4 + 16 + 4 + 4;
/// An index entry: the key, the record's offset, the blob's length and its
/// CRC-32.
const PACK_IDX_ENTRY: usize = 16 + 8 + 4 + 4;

/// Where one blob is in `blobs.pack`.
#[derive(Clone, Copy)]
struct PackLoc {
    offset: u64,
    len: u32,
    crc32: u32,
}

/// What a lookup in the archive found.
enum PackRead {
    /// The blob, from a record that verified.
    Blob(Arc<[u8]>),
    /// No record of the key.
    Miss,
    /// A record that does not verify (its key, length or CRC-32).
    Damaged,
}

/// What appending to the archive did.
enum PackStore {
    /// The record and its index entry are written.
    Stored,
    /// The key has a record already and this write did not replace it.
    AlreadyThere,
    /// A name that is not 32 hex digits or a blob over 4 GiB: not for the
    /// archive, the loose file is written as before.
    Unsupported,
}

/// The archive's writer: the file handles and the lengths written so far,
/// held only over an append.
struct PackWriter {
    pack: std::fs::File,
    idx: std::fs::File,
    pack_len: u64,
    idx_len: u64,
}

/// `blobs.pack` and its index: looked up by key, appended to by the writers.
struct Pack {
    index: Mutex<HashMap<[u8; 16], PackLoc>>,
    writer: Mutex<PackWriter>,
    read: std::fs::File,
}

impl Pack {
    /// One-shot migration. Keep the loose files as fallback and never
    /// supersede a newer driver blob already in the pack.
    fn import_loose(&self, dir: &Path, index: &DiskIndex) -> std::io::Result<usize> {
        let mut imported = 0;
        for bucket in &index.0 {
            let keys: Vec<_> = bucket.read().unwrap_or_else(|e| e.into_inner()).iter().copied().collect();
            for key in keys {
                if self.contains(&key) {
                    continue;
                }
                let name = format!("{:032x}", u128::from_be_bytes(key));
                if let Found::Blob(blob) = read_entry(None, Some(dir), &name)
                    && matches!(self.store(&name, &blob, false)?, PackStore::Stored)
                {
                    imported += 1;
                }
            }
        }
        Ok(imported)
    }

    #[cfg(windows)]
    fn prefetch(&self) -> bool {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::{Foundation::CloseHandle, System::{Memory::*, Threading::GetCurrentProcess}};
        let bytes = self.writer.lock().unwrap_or_else(|e| e.into_inner()).pack_len.min(768 << 20) as usize;
        // SAFETY: the live pack file backs this read-only view. It is
        // unmapped before publication so later appends can extend the file.
        unsafe {
            let map = CreateFileMappingW(self.read.as_raw_handle(), std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null());
            if map.is_null() {
                return false;
            }
            let view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, bytes);
            CloseHandle(map);
            if view.Value.is_null() {
                return false;
            }
            let range = WIN32_MEMORY_RANGE_ENTRY { VirtualAddress: view.Value, NumberOfBytes: bytes };
            let ok = PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0) != 0;
            UnmapViewOfFile(view);
            ok
        }
    }

    /// Opens the archive in `dir`, or makes it. A torn last index entry is
    /// cut off, and entries the pack's length cannot hold are not read. The
    /// next append writes over a record a kill cut short (the index never
    /// named it).
    fn open(dir: &Path) -> Option<Pack> {
        let pack_path = dir.join(PACK_FILE);
        let idx_path = dir.join(PACK_IDX_FILE);
        let mut pack = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&pack_path)
            .ok()?;
        let mut pack_len = pack.metadata().ok()?.len();
        let mut pack_valid = false;
        if pack_len >= PACK_MAGIC.len() as u64 {
            let mut magic = [0u8; 8];
            if pack.read_exact(&mut magic).is_ok() && &magic == PACK_MAGIC {
                pack_valid = true;
            }
        }
        if !pack_valid {
            pack.set_len(0).ok()?;
            pack.seek(SeekFrom::Start(0)).ok()?;
            pack.write_all(PACK_MAGIC).ok()?;
            pack_len = PACK_MAGIC.len() as u64;
        }
        let mut idx = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&idx_path)
            .ok()?;
        let mut idx_bytes = Vec::new();
        idx.read_to_end(&mut idx_bytes).ok()?;
        let mut index = HashMap::new();
        let idx_len;
        if !pack_valid
            || idx_bytes.len() < PACK_IDX_MAGIC.len()
            || &idx_bytes[..PACK_IDX_MAGIC.len()] != PACK_IDX_MAGIC
        {
            idx.set_len(0).ok()?;
            idx.seek(SeekFrom::Start(0)).ok()?;
            idx.write_all(PACK_IDX_MAGIC).ok()?;
            idx_len = PACK_IDX_MAGIC.len() as u64;
        } else {
            // A kill mid-append leaves a torn entry: the whole ones stand.
            let entries = (idx_bytes.len() - PACK_IDX_MAGIC.len()) / PACK_IDX_ENTRY;
            let whole = PACK_IDX_MAGIC.len() + entries * PACK_IDX_ENTRY;
            if idx_bytes.len() > whole {
                idx.set_len(whole as u64).ok()?;
            }
            for entry in idx_bytes[PACK_IDX_MAGIC.len()..whole].chunks_exact(PACK_IDX_ENTRY) {
                let Ok(key) = <[u8; 16]>::try_from(&entry[..16]) else { continue };
                let Ok(offset) = <[u8; 8]>::try_from(&entry[16..24]) else { continue };
                let Ok(len) = <[u8; 4]>::try_from(&entry[24..28]) else { continue };
                let Ok(crc32) = <[u8; 4]>::try_from(&entry[28..32]) else { continue };
                let offset = u64::from_le_bytes(offset);
                let len = u32::from_le_bytes(len);
                let end = offset
                    .checked_add(PACK_REC_HEADER as u64)
                    .and_then(|at| at.checked_add(u64::from(len)));
                if offset >= PACK_MAGIC.len() as u64 && end.is_some_and(|end| end <= pack_len) {
                    // The last entry of a key wins.
                    index.insert(key, PackLoc { offset, len, crc32: u32::from_le_bytes(crc32) });
                }
            }
            idx_len = whole as u64;
        }
        let read = std::fs::File::open(&pack_path).ok()?;
        Some(Pack {
            index: Mutex::new(index),
            writer: Mutex::new(PackWriter { pack, idx, pack_len, idx_len }),
            read,
        })
    }

    fn contains(&self, key: &[u8; 16]) -> bool {
        self.index.lock().unwrap_or_else(|e| e.into_inner()).contains_key(key)
    }

    /// The record of `key`, verified; a damaged one leaves the index, so the
    /// loose file is read in its place.
    fn read(&self, key: &[u8; 16]) -> PackRead {
        let loc = {
            let index = self.index.lock().unwrap_or_else(|e| e.into_inner());
            index.get(key).copied()
        };
        let Some(loc) = loc else { return PackRead::Miss };
        let total = PACK_REC_HEADER + loc.len as usize;
        let mut record = vec![0u8; total];
        if seek_read_exact(&self.read, loc.offset, &mut record).is_ok()
            && &record[..4] == PACK_REC_MAGIC
            && &record[4..20] == key
            && u32::from_le_bytes(record[20..24].try_into().unwrap_or_default()) == loc.len
            && u32::from_le_bytes(record[24..28].try_into().unwrap_or_default()) == loc.crc32
            && zlib_rs::crc32::crc32(0, &record[PACK_REC_HEADER..]) == loc.crc32
        {
            return PackRead::Blob(Arc::from(&record[PACK_REC_HEADER..]));
        }
        self.index.lock().unwrap_or_else(|e| e.into_inner()).remove(key);
        PackRead::Damaged
    }

    /// Appends `blob` for the pipeline named `name`, unless it is there and
    /// `replace` is false: the record, then its index entry, or neither.
    fn store(&self, name: &str, blob: &[u8], replace: bool) -> std::io::Result<PackStore> {
        let Some(key) = parse_hex::<16>(name) else { return Ok(PackStore::Unsupported) };
        let Ok(len) = u32::try_from(blob.len()) else { return Ok(PackStore::Unsupported) };
        let mut writer = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        if !replace && self.contains(&key) {
            return Ok(PackStore::AlreadyThere);
        }
        let crc32 = zlib_rs::crc32::crc32(0, blob);
        let offset = writer.pack_len;
        let began = Instant::now();
        let mut record = Vec::with_capacity(PACK_REC_HEADER);
        record.extend_from_slice(PACK_REC_MAGIC);
        record.extend_from_slice(&key);
        record.extend_from_slice(&len.to_le_bytes());
        record.extend_from_slice(&crc32.to_le_bytes());
        let written = writer.pack.seek(SeekFrom::Start(offset)).and_then(|_| {
            writer.pack.write_all(&record)?;
            writer.pack.write_all(blob)
        });
        if let Err(e) = written {
            let _ = writer.pack.set_len(offset);
            COUNTS.write.add(began.elapsed());
            return Err(e);
        }
        let mut entry = [0u8; PACK_IDX_ENTRY];
        entry[..16].copy_from_slice(&key);
        entry[16..24].copy_from_slice(&offset.to_le_bytes());
        entry[24..28].copy_from_slice(&len.to_le_bytes());
        entry[28..32].copy_from_slice(&crc32.to_le_bytes());
        let idx_at = writer.idx_len;
        let indexed = writer.idx.seek(SeekFrom::Start(idx_at)).and_then(|_| writer.idx.write_all(&entry));
        if let Err(e) = indexed {
            let _ = writer.idx.set_len(idx_at);
            let _ = writer.pack.set_len(offset);
            COUNTS.write.add(began.elapsed());
            return Err(e);
        }
        writer.pack_len += (PACK_REC_HEADER + blob.len()) as u64;
        writer.idx_len += PACK_IDX_ENTRY as u64;
        COUNTS.write.add(began.elapsed());
        COUNTS.written.fetch_add(1, Relaxed);
        COUNTS.written_bytes.fetch_add((PACK_REC_HEADER + blob.len()) as u64, Relaxed);
        drop(writer);
        self.index.lock().unwrap_or_else(|e| e.into_inner()).insert(key, PackLoc { offset, len, crc32 });
        Ok(PackStore::Stored)
    }
}

/// Reads exactly `buf.len()` bytes of `file` at `offset`.
fn seek_read_exact(file: &std::fs::File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = file.seek_read(buf, offset)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "a blobs.pack record is cut short",
                ));
            }
            offset += n as u64;
            buf = &mut buf[n..];
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::fs::FileExt;
        while !buf.is_empty() {
            let n = file.read_at(buf, offset)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "a blobs.pack record is cut short",
                ));
            }
            offset += n as u64;
            buf = &mut buf[n..];
        }
        Ok(())
    }
}

/// Whether entries go to the archive: in every run but tests, where the
/// loose files' tests stand (`Pack` is exercised directly).
#[cfg(test)]
fn pack_enabled() -> bool {
    false
}

/// Whether entries go to the archive: in every run but tests, where the
/// loose files' tests stand (`Pack` is exercised directly).
#[cfg(not(test))]
fn pack_enabled() -> bool {
    true
}

static PACK: OnceLock<Option<Pack>> = OnceLock::new();

/// The archive, opened on first use, if the entries have a folder.
fn pack() -> Option<&'static Pack> {
    PACK.get_or_init(|| {
        if !pack_enabled() {
            return None;
        }
        let dir = entries()?;
        let began = Instant::now();
        match Pack::open(dir) {
            Some(pack) => {
                if std::env::var("LARP_IMPORT_LOOSE").as_deref() == Ok("1") {
                    match pack.import_loose(dir, disk_index(dir)) {
                        Ok(imported) => tracing::info!(imported, "pipeline blobs: imported loose entries"),
                        Err(e) => tracing::warn!(%e, "pipeline blobs: import interrupted, originals retained"),
                    }
                }
                #[cfg(windows)]
                if std::env::var("LARP_PREFETCH_PACK").as_deref() == Ok("1") {
                    let ok = pack.prefetch();
                    tracing::info!(ok, "pipeline blobs: prefetch requested");
                }
                let entries = pack.index.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::debug!(
                    dir = %dir.display(),
                    entries,
                    ms = began.elapsed().as_millis() as u64,
                    "pipeline blobs: opened blobs.pack"
                );
                Some(pack)
            }
            None => {
                tracing::warn!(
                    dir = %dir.display(),
                    "pipeline blobs: blobs.pack could not be opened, entries are written loose"
                );
                None
            }
        }
    })
    .as_ref()
}

/// Puts `blob` in `blobs.pack` when the archive is open; `false` when it is
/// not (tests), the name is not 32 hex digits, the blob is over 4 GiB, or
/// the append failed, and the loose file is written as before.
fn store_packed(name: &str, blob: &[u8], replace: bool) -> bool {
    let Some(pack) = pack() else { return false };
    match pack.store(name, blob, replace) {
        Ok(PackStore::Stored | PackStore::AlreadyThere) => true,
        Ok(PackStore::Unsupported) => false,
        Err(e) => {
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, Relaxed) {
                tracing::warn!(
                    error = %e,
                    "pipeline blobs: an entry was not appended to blobs.pack, it is written loose"
                );
            }
            false
        }
    }
}

thread_local! {
    /// This thread makes a pipeline only for its blob ([`unless_on_disk`]),
    /// and whether [`pipeline`] passed one over because it had one.
    static WARMING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
    /// The name of the pipeline [`pipeline`] was last asked for on this
    /// thread ([`take_last_name`]).
    static LAST_NAME: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// The name of the pipeline [`pipeline`] was last asked for on this
/// thread, made, loaded or passed over, taken (so `None` until it is asked
/// for another): what `super::manifest` keeps against a title pipeline's key.
pub(crate) fn take_last_name() -> Option<String> {
    LAST_NAME.with(|name| name.borrow_mut().take())
}

/// The folder this run's blobs are kept in, if a cache folder is configured.
pub(crate) fn entries_dir() -> Option<&'static Path> {
    entries()
}

/// `make`'s result and whether it was passed over: with `warming`, a
/// graphics or mesh pipeline [`pipeline`] is asked for on this thread
/// meanwhile is not created if its entry is on disk or queued for the
/// writer ([`on_disk`]); `make` then sees the creation fail, and says
/// nothing of it ([`passed_over`]). For a pipeline made at the menu for
/// its blob alone (`super::make`): at a start after the first, every one.
pub(crate) fn unless_on_disk<T>(warming: bool, make: impl FnOnce() -> T) -> (T, bool) {
    WARMING.set((warming, false));
    let made = make();
    let (_, passed) = WARMING.replace((false, false));
    (made, passed)
}

/// Whether [`pipeline`] passed over the creation it was last asked for on
/// this thread ([`unless_on_disk`]): not a failure, and not to be tried
/// another way.
pub(crate) fn passed_over() -> bool {
    WARMING.get().1
}

/// Checks the cache during warming, before building the host description.
pub(crate) fn pass_over_if_on_disk(name: &str) -> bool {
    LAST_NAME.with(|last| *last.borrow_mut() = Some(name.to_owned()));
    if WARMING.get().0 && on_disk(name) {
        WARMING.set((true, true));
        return true;
    }
    false
}

/// Whether the entry named `name` is queued for the writer or on disk at
/// its full header's length (a damaged one is found when it is read).
pub(crate) fn on_disk(name: &str) -> bool {
    if QUEUED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|q| q.contains_key(name)) {
        return true;
    }
    if let Some(pack) = pack()
        && let Some(key) = parse_hex::<16>(name)
        && pack.contains(&key)
    {
        return true;
    }
    let Some(dir) = entries() else { return false };
    if let Some(key) = parse_hex(name) {
        return disk_index(dir).contains(&key);
    }
    std::fs::metadata(path_of(dir, name)).is_ok_and(|m| m.is_file() && m.len() > HEADER as u64)
}

/// What [`read`] found for a pipeline.
enum Found {
    /// The host's blob.
    Blob(Arc<[u8]>),
    /// No entry.
    Absent,
    /// An entry that is short, of another tag or whose hash does not match.
    Damaged,
}

/// The entry named `name`: still in the writer's queue, in the archive, or
/// as a loose file.
fn read(name: &str) -> Found {
    if let Some(blob) = QUEUED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|q| q.get(name)) {
        return Found::Blob(blob.clone());
    }
    let _zone = larp_tracy::zone!("pipeline blob: read");
    let began = Instant::now();
    let found = read_entry(pack(), entries(), name);
    COUNTS.read.add(began.elapsed());
    found
}

/// `name` from the archive first, then the loose file a run before the
/// archive kept (or one the archive could not take).
fn read_entry(pack: Option<&Pack>, dir: Option<&Path>, name: &str) -> Found {
    let mut damaged = false;
    if let Some(pack) = pack
        && let Some(key) = parse_hex::<16>(name)
    {
        match pack.read(&key) {
            PackRead::Blob(blob) => return Found::Blob(blob),
            PackRead::Damaged => damaged = true,
            PackRead::Miss => {}
        }
    }
    let Some(dir) = dir else { return if damaged { Found::Damaged } else { Found::Absent } };
    let found = match std::fs::read(path_of(dir, name)) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if damaged { Found::Damaged } else { Found::Absent }
        }
        Err(_) => Found::Damaged,
        Ok(bytes) => validated_payload(&bytes)
            .map_or(Found::Damaged, |payload| Found::Blob(Arc::from(payload))),
    };
    found
}

/// A time measured many times: how many, the total and the longest, in
/// microseconds.
struct Timed([AtomicU64; 3]);

impl Timed {
    const fn new() -> Timed {
        Timed([const { AtomicU64::new(0) }; 3])
    }

    fn add(&self, took: Duration) {
        let us = took.as_micros() as u64;
        self.0[0].fetch_add(1, Relaxed);
        self.0[1].fetch_add(us, Relaxed);
        self.0[2].fetch_max(us, Relaxed);
    }

    fn n(&self) -> u64 {
        self.0[0].load(Relaxed)
    }

    /// "<n> in <total> ms, longest <longest> ms".
    fn text(&self) -> String {
        let ms = |i: usize| self.0[i].load(Relaxed) as f64 / 1e3;
        format!("{} in {:.1} ms, longest {:.1} ms", self.n(), ms(1), ms(2))
    }
}

/// The kinds of pipeline [`pipeline`] is given.
const KINDS: [&str; 3] = ["compute", "graphics", "mesh"];

struct Counts {
    /// Pipelines whose entry was not on disk, was damaged, or was refused
    /// by the host (and created without it).
    absent: AtomicU64,
    damaged: AtomicU64,
    /// Entries written, and their bytes (header included); writes that
    /// failed; `GetCachedBlob` calls that failed.
    written: AtomicU64,
    written_bytes: AtomicU64,
    write_failed: AtomicU64,
    blob_failed: AtomicU64,
    /// Entries in the writer's queue now, and the most at once.
    queue: AtomicU64,
    queue_peak: AtomicU64,
    /// The most bytes queued at once ([`QUEUED_BYTES`]); blobs not kept
    /// for want of room; the workers' waits for room (of a millisecond or
    /// more).
    queue_bytes_peak: AtomicU64,
    no_room: AtomicU64,
    room_wait: Timed,
    write: Timed,
    get_blob: Timed,
    read: Timed,
    /// Creation by kind ([`KINDS`]): with a blob (accepted), and without.
    with_blob: [Timed; 3],
    without: [Timed; 3],
    /// The bytes of the blobs pipelines were created with, by kind: what a
    /// pipeline kept alive holds on the host's side is about its blob.
    blob_bytes: [AtomicU64; 3],
}

static COUNTS: Counts = Counts {
    absent: AtomicU64::new(0),
    damaged: AtomicU64::new(0),
    written: AtomicU64::new(0),
    written_bytes: AtomicU64::new(0),
    write_failed: AtomicU64::new(0),
    blob_failed: AtomicU64::new(0),
    queue: AtomicU64::new(0),
    queue_peak: AtomicU64::new(0),
    queue_bytes_peak: AtomicU64::new(0),
    no_room: AtomicU64::new(0),
    room_wait: Timed::new(),
    write: Timed::new(),
    get_blob: Timed::new(),
    read: Timed::new(),
    with_blob: [const { Timed::new() }; 3],
    without: [const { Timed::new() }; 3],
    blob_bytes: [const { AtomicU64::new(0) }; 3],
};

/// Blobs the host refused at creation, by result code.
static REFUSED: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());

/// Pipelines not created because their entry was there ([`unless_on_disk`]).
pub(crate) static PASSED_OVER: AtomicU64 = AtomicU64::new(0);

/// Blobs handed to the writer and not on disk yet, by name: a second
/// pipeline of the same name meanwhile is given this one.
static QUEUED: Mutex<Option<HashMap<String, Arc<[u8]>>>> = Mutex::new(None);

/// The pipeline named `name`, of `kind`: by `create` with its cached blob
/// if there is one, else (or if the host refuses it) by `create(None)`,
/// its blob then queued for the writer. Returned once made; queuing waits
/// only on a pipeline worker while the writers' queue is full ([`queue`]),
/// at most [`ROOM_PATIENCE`], and never on a title thread.
pub(crate) fn pipeline(
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    LAST_NAME.with(|last| *last.borrow_mut() = Some(name.to_owned()));
    if kind != "compute" && pass_over_if_on_disk(name) {
        return Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT));
    }
    let kind = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
    let began = Instant::now();
    let (found, replace) = match read(name) {
        Found::Blob(blob) => {
            let created = Instant::now();
            let made = {
                let _call = call("load", name);
                create(Some(&blob))
            };
            match made {
                Ok(pso) => {
                    COUNTS.with_blob[kind].add(created.elapsed());
                    COUNTS.blob_bytes[kind].fetch_add(blob.len() as u64, Relaxed);
                    LOADED.fetch_add(1, Relaxed);
                    crate::host::trail(|| {
                        format!(
                            "pipeline blobs: created {} from its blob in {:.1} ms",
                            label_now(),
                            began.elapsed().as_secs_f64() * 1e3
                        )
                    });
                    return Ok(pso);
                }
                Err(e) => {
                    invalidate_indexed(name);
                    let first = {
                        let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
                        let first = refused.is_empty();
                        *refused.entry(e.code().0).or_default() += 1;
                        first
                    };
                    if first {
                        tracing::debug!(
                            error = %e,
                            "pipeline blobs: the host refused a cached blob (another driver, adapter or vkd3d-proton \
                             build, or a damaged blob), the pipeline is made without it and its entry replaced; the \
                             counts line has them by code"
                        );
                    }
                    (format!("its blob refused: {e}"), true)
                }
            }
        }
        Found::Absent => {
            if let (Some(index), Some(key)) = (DISK_INDEX.get(), parse_hex(name)) {
                index.remove(&key);
            }
            COUNTS.absent.fetch_add(1, Relaxed);
            ("no blob".to_owned(), false)
        }
        Found::Damaged => {
            invalidate_indexed(name);
            COUNTS.damaged.fetch_add(1, Relaxed);
            ("its blob damaged".to_owned(), true)
        }
    };
    let created = Instant::now();
    let pso = {
        let _call = call("make", name);
        create(None)?
    };
    COUNTS.without[kind].add(created.elapsed());
    MADE.fetch_add(1, Relaxed);
    crate::host::trail(|| {
        format!(
            "pipeline blobs: made {} in {:.1} ms ({found})",
            label_now(),
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    if DIR.get().is_none() {
        return Ok(pso);
    }
    let asked = Instant::now();
    let getting = larp_tracy::zone!("pipeline blob: get from the host");
    // SAFETY: a live pipeline; the blob is copied out before it is let go.
    let blob = unsafe { pso.GetCachedBlob() }.map(|blob| {
        // SAFETY: the blob's own bytes, alive until it is released.
        let bytes = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
        Arc::<[u8]>::from(bytes)
    });
    drop(getting);
    COUNTS.get_blob.add(asked.elapsed());
    match blob {
        Ok(blob) if !blob.is_empty() => queue(name, blob, replace),
        Ok(_) => {
            COUNTS.blob_failed.fetch_add(1, Relaxed);
        }
        Err(e) => {
            if COUNTS.blob_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, "pipeline blobs: the host gave none for a pipeline, it is compiled again by the next run");
            }
        }
    }
    Ok(pso)
}

/// What the writer is given.
enum Job {
    /// An entry: written unless one is there already, or over it
    /// (`replace`: the one there was refused or damaged).
    Entry { name: String, blob: Arc<[u8]>, replace: bool },
    /// Wakes a writer to save the list of the title's creations, and say
    /// the counts' line after it ([`CREATED_WANTED`], [`run_writer`]).
    Created,
}

/// The bytes of the blobs handed to the writers and not written yet, and
/// the creating threads waiting for room among them ([`queue`]).
///
/// Unbounded, the queue outgrew the writers: up to 24 compiling workers at
/// normal priority against 2 to 4 writers below it, each blob held in
/// memory until written, and the commit charge rose with them (issue #129).
struct ByteGate {
    bytes: Mutex<u64>,
    room: Condvar,
}

impl ByteGate {
    const fn new() -> ByteGate {
        ByteGate { bytes: Mutex::new(0), room: Condvar::new() }
    }

    /// Counts `len` bytes in once they fit under `cap`, waiting up to
    /// `patience` for the writers to make room: whether they were. A blob
    /// larger than `cap` goes when nothing else is queued, so no blob waits
    /// for room that can never be.
    fn acquire(&self, len: u64, cap: u64, patience: Duration) -> bool {
        let deadline = Instant::now() + patience;
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if *bytes == 0 || bytes.saturating_add(len) <= cap {
                *bytes += len;
                return true;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            bytes = self.room.wait_timeout(bytes, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// `len` bytes were written (or will never be): room for those waiting.
    fn release(&self, len: u64) {
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        *bytes = bytes.saturating_sub(len);
        self.room.notify_all();
    }

    fn queued(&self) -> u64 {
        *self.bytes.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The blobs' bytes queued for the writers ([`ByteGate`]).
static QUEUED_BYTES: ByteGate = ByteGate::new();

/// The most bytes queued for the writers at once, and at least what an
/// eighth of the commit headroom allows ([`queue_cap`]).
const QUEUE_CAP: u64 = 256 << 20;
const QUEUE_FLOOR: u64 = 16 << 20;

/// How long a pipeline worker (`super::make`) waits for room before its
/// blob is not kept. Bounds the wait where a writer has stopped or the
/// disk does not answer. A blob not kept is compiled again: by the next
/// run, and in this one too for a graphics pipeline made only for its
/// blob and released (`super::make`), at its first draw.
const ROOM_PATIENCE: Duration = Duration::from_secs(5);

thread_local! {
    /// This thread is a pipeline worker, which waits for room ([`waits_for_room`]).
    static WAITS_FOR_ROOM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Called by each pipeline worker as it starts: its blobs wait up to
/// [`ROOM_PATIENCE`] for room in the writers' queue. Every other thread
/// (the title's, making a pipeline a draw waits for) waits for none: with
/// the queue full, its blob is not kept.
pub(crate) fn waits_for_room() {
    WAITS_FOR_ROOM.set(true);
}

/// How long this thread's blobs wait for room ([`waits_for_room`]).
fn room_patience() -> Duration {
    if WAITS_FOR_ROOM.get() { ROOM_PATIENCE } else { Duration::ZERO }
}

/// What the writers' queue may hold: an eighth of the commit headroom
/// (`crate::host::available_commit_headroom`), between [`QUEUE_FLOOR`] and
/// [`QUEUE_CAP`]; the cap if the headroom is not known.
fn queue_cap(headroom: Option<u64>) -> u64 {
    headroom.map_or(QUEUE_CAP, |h| (h / 8).clamp(QUEUE_FLOOR, QUEUE_CAP))
}

/// Set by [`save_soon`]: the next writer to take a job appends the list of
/// the title's creations first, ahead of the entries queued before it.
static CREATED_WANTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A writer's loop: each job, and before it the list's save if one is
/// wanted (`created`), once for all writers. On shard 0's channel the save
/// waited behind every entry queued there before it, and the title's
/// creations noted meanwhile stayed in memory (`super::created`); a
/// [`Job::Created`] now only wakes an idle writer. Ends when the channel's
/// senders are gone.
fn run_writer(
    jobs: std::sync::mpsc::Receiver<Job>,
    created: &std::sync::atomic::AtomicBool,
    mut entry: impl FnMut(String, Arc<[u8]>, bool),
    mut save: impl FnMut(),
) {
    for job in jobs {
        if created.swap(false, AcqRel) {
            save();
        }
        if let Job::Entry { name, blob, replace } = job {
            entry(name, blob, replace);
        }
    }
}

static FLUSH: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());
static CREATED_DIRS: OnceLock<RwLock<HashSet<PathBuf>>> = OnceLock::new();
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn writer_count(logical: usize) -> usize {
    (logical / 4).clamp(2, 4)
}

fn shard(name: &str, count: usize) -> usize {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hash = DefaultHasher::new();
    name.hash(&mut hash);
    hash.finish() as usize % count
}

fn created_dirs() -> &'static RwLock<HashSet<PathBuf>> {
    CREATED_DIRS.get_or_init(|| RwLock::new(HashSet::new()))
}

fn ensure_parent_dir(parent: &Path) -> std::io::Result<()> {
    let cache = created_dirs();
    if !cache
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(parent)
    {
        std::fs::create_dir_all(parent)?;
        cache
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(parent.to_path_buf());
    }
    Ok(())
}

/// Hands `blob` to the writer, once the writers' queue has room for it
/// ([`QUEUED_BYTES`]): waited for here, before [`QUEUED`] is taken, so the
/// lookups of other creating threads go on meanwhile. A blob that finds no
/// room in this thread's patience ([`room_patience`]: a worker's
/// [`ROOM_PATIENCE`], none for a title thread) is not kept.
fn queue(name: &str, blob: Arc<[u8]>, replace: bool) {
    let len = blob.len() as u64;
    let cap = queue_cap(crate::host::available_commit_headroom());
    let patience = room_patience();
    let began = Instant::now();
    let room = QUEUED_BYTES.acquire(len, cap, patience);
    let waited = began.elapsed();
    if waited >= Duration::from_millis(1) {
        COUNTS.room_wait.add(waited);
    }
    if !room {
        if COUNTS.no_room.fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                queued_mb = QUEUED_BYTES.queued() / 1_000_000,
                cap_mb = cap / 1_000_000,
                waited_ms = patience.as_millis() as u64,
                "pipeline blobs: the writers' queue had no room for a blob, it is not kept and is compiled again \
                 (the first; the counts line has them all)"
            );
        }
        return;
    }
    COUNTS.queue_bytes_peak.fetch_max(QUEUED_BYTES.queued(), Relaxed);
    let mut queued = QUEUED.lock().unwrap_or_else(|e| e.into_inner());
    queued
        .get_or_insert_with(HashMap::new)
        .insert(name.to_owned(), Arc::clone(&blob));
    COUNTS
        .queue_peak
        .fetch_max(COUNTS.queue.fetch_add(1, Relaxed) + 1, Relaxed);
    // Keep insertion and submission in the same order for jobs sharing a key.
    let sent = send(Job::Entry {
        name: name.to_owned(),
        blob: Arc::clone(&blob),
        replace,
    });
    drop(queued);
    if !sent {
        forget(name, &blob);
    }
}

/// Removes a finished job's entry if a later job has not replaced it, and
/// gives its bytes back to the queue ([`QUEUED_BYTES`]): by its own blob,
/// which a replacement under the same name does not change.
fn forget(name: &str, blob: &Arc<[u8]>) {
    QUEUED_BYTES.release(blob.len() as u64);
    if let Some(queued) = QUEUED.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        && queued
            .get(name)
            .is_some_and(|entry| Arc::ptr_eq(entry, blob))
    {
        queued.remove(name);
    }
    if COUNTS.queue.fetch_sub(1, AcqRel) == 1 {
        let (lock, done) = &FLUSH;
        let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Sends `job` to a writer shard, starting the pool on first use.
fn send(job: Job) -> bool {
    static WRITERS: OnceLock<Vec<Sender<Job>>> = OnceLock::new();
    let writers = WRITERS.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let count = writer_count(logical);
        let mut writers = Vec::with_capacity(count);
        for i in 0..count {
            let (sender, jobs) = channel();
            let worker = std::thread::Builder::new().name(format!("larp-pipeline-blobs-{i}")).spawn(move || {
                // At the compiling workers' priority while the title is held
                // for its pipelines, so the queue they fill is written as
                // fast; below the title's threads in play
                // (`super::make::sync_worker_priority`).
                let mut current_bulk = None;
                super::make::sync_worker_priority(super::make::bulk_building(), &mut current_bulk);
                run_writer(
                    jobs,
                    &CREATED_WANTED,
                    |name, blob, replace| {
                        super::make::sync_worker_priority(super::make::bulk_building(), &mut current_bulk);
                        if let Some(dir) = entries() {
                            if !store_packed(&name, &blob, replace) {
                                write(dir, disk_index(dir), &name, &blob, replace);
                            }
                        }
                        forget(&name, &blob);
                    },
                    || {
                        save_created();
                        say("a save of the list");
                    },
                );
            });
            match worker {
                Ok(_) => writers.push(sender),
                Err(error) => tracing::warn!(%error, worker = i, "pipeline blobs: writer thread did not start"),
            }
        }
        writers
    });
    if writers.is_empty() {
        return false;
    }
    let index = match &job {
        Job::Entry { name, .. } => shard(name, writers.len()),
        Job::Created => 0,
    };
    writers[index].send(job).is_ok()
}

/// Writes to a unique temporary path beside the entry, then renames it when whole.
fn write(dir: &Path, index: &DiskIndex, name: &str, blob: &[u8], replace: bool) {
    let _zone = larp_tracy::zone!("pipeline blob: write");
    let path = path_of(dir, name);
    let key = parse_hex(name);
    if !replace && std::fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() > HEADER as u64) {
        if let Some(key) = key {
            index.insert(key);
        }
        return;
    }
    let began = Instant::now();
    let seq = TMP_SEQ.fetch_add(1, Relaxed);
    let tmp = path.with_extension(format!("{}.{seq}.tmp", std::process::id()));
    let written = (|| -> std::io::Result<()> {
        let parent = path.parent().expect("blob path has a parent");
        ensure_parent_dir(parent)?;
        let mut file = match std::fs::File::create(&tmp) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                created_dirs()
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(parent);
                ensure_parent_dir(parent)?;
                std::fs::File::create(&tmp)?
            }
            result => result?,
        };
        use std::io::Write;
        thread_local! {
            static WRITE_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        }
        WRITE_BUF.with(|buf| {
            let mut buf = buf.borrow_mut();
            buf.reserve(HEADER + blob.len());
            buf.extend_from_slice(&header(blob));
            buf.extend_from_slice(blob);
            let result = file.write_all(&buf);
            buf.clear();
            if buf.capacity() > (4 << 20) {
                buf.shrink_to(1 << 20);
            }
            result
        })?;
        drop(file);
        std::fs::rename(&tmp, &path)
    })();
    COUNTS.write.add(began.elapsed());
    match written {
        Ok(()) => {
            if let Some(key) = key {
                index.insert(key);
            }
            COUNTS.written.fetch_add(1, Relaxed);
            COUNTS.written_bytes.fetch_add((HEADER + blob.len()) as u64, Relaxed);
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            if COUNTS.write_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, path = %path.display(), "pipeline blobs: an entry was not written");
            }
        }
    }
}

/// Called once a second by the host's sweep: at most
/// every 20 s, when the title created pipelines the list lacks or
/// entries were written since the last time, the writer appends to the
/// list and says the counts.
pub(crate) fn save_soon() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static WRITTEN: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now < LAST.load(Relaxed) + 20_000 {
        return;
    }
    let written = COUNTS.written.load(Relaxed);
    if !super::created::waiting() && WRITTEN.load(Relaxed) == written {
        return;
    }
    LAST.store(now, Relaxed);
    WRITTEN.store(written, Relaxed);
    // The flag has the next writer to take a job save first
    // ([`run_writer`]); the job wakes one if all are idle.
    CREATED_WANTED.store(true, Release);
    send(Job::Created);
}

/// At the end (`end_title`): waits up to 2 s for the
/// writer's queue to be written, then says the counts.
pub(crate) fn end() {
    let (lock, done) = &FLUSH;
    let held = lock.lock().unwrap_or_else(|e| e.into_inner());
    drop(
        done.wait_timeout_while(held, Duration::from_secs(2), |_| {
            COUNTS.queue.load(Acquire) > 0
        })
        .unwrap_or_else(|e| e.into_inner()),
    );
    say("the end");
}

/// The counts' line, said `at` a save of the list, the end, or the
/// diagnostics report.
fn say(at: &str) {
    let refused = {
        let refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
        let n: u64 = refused.values().sum();
        let codes: Vec<String> = refused.iter().map(|(code, n)| format!("{n} with {:#x}", *code as u32)).collect();
        if codes.is_empty() { "0".to_owned() } else { format!("{n} ({})", codes.join(", ")) }
    };
    let by_kind = |timed: &[Timed; 3]| {
        KINDS.iter().zip(timed).map(|(kind, t)| format!("{kind} {}", t.text())).collect::<Vec<_>>().join("; ")
    };
    let blob_mb = KINDS
        .iter()
        .zip(&COUNTS.blob_bytes)
        .map(|(kind, b)| format!("{kind} {:.0}", b.load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join("; ");
    let loaded: u64 = COUNTS.with_blob.iter().map(Timed::n).sum();
    let made: u64 = COUNTS.without.iter().map(Timed::n).sum();
    tracing::debug!(
        at,
        loaded_with_blob = loaded,
        made_without = made,
        no_entry = COUNTS.absent.load(Relaxed),
        damaged = COUNTS.damaged.load(Relaxed),
        refused = %refused,
        written = COUNTS.written.load(Relaxed),
        written_mb = format_args!("{:.1}", COUNTS.written_bytes.load(Relaxed) as f64 / 1e6),
        write_failed = COUNTS.write_failed.load(Relaxed),
        no_blob_from_host = COUNTS.blob_failed.load(Relaxed),
        queue_now = COUNTS.queue.load(Relaxed),
        queue_peak = COUNTS.queue_peak.load(Relaxed),
        queue_peak_mb = format_args!("{:.1}", COUNTS.queue_bytes_peak.load(Relaxed) as f64 / 1e6),
        not_kept_no_room = COUNTS.no_room.load(Relaxed),
        waits_for_room = %COUNTS.room_wait.text(),
        writes = %COUNTS.write.text(),
        get_cached_blob = %COUNTS.get_blob.text(),
        reads = %COUNTS.read.text(),
        create_with_blob = %by_kind(&COUNTS.with_blob),
        create_without = %by_kind(&COUNTS.without),
        blob_mb = %blob_mb,
        "pipeline blobs since the start: pipelines created with their blob and made without one (no entry \
         on disk, a damaged entry, or a blob the host refused, by result code), entries written by the writer \
         thread and their MB, its queue now and at most (entries and MB), blobs not kept for want of room in it, \
         and the times: waits for room, writes, GetCachedBlob, reads, creation with a blob and without by kind, \
         and the MB of the blobs created with by kind"
    );
}

/// The diagnostics report's line (`copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    say("the diagnostics report");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_uses_metadata_and_load_validates_payload() -> std::io::Result<()> {
        let root = std::env::temp_dir().join(format!("larp-blob-scan-{}", std::process::id()));
        std::fs::create_dir(&root)?;
        let name = "01000000000000000000000000000000";
        let key = parse_hex(name).unwrap();
        let path = path_of(&root, name);
        let other = "02000000000000000000000000000000";
        let other_key = parse_hex(other).unwrap();
        let other_path = path_of(&root, other);
        std::fs::create_dir(path.parent().unwrap())?;
        std::fs::create_dir(other_path.parent().unwrap())?;
        std::fs::write(&path, [0u8; HEADER + 1])?;
        std::fs::write(&other_path, [0u8; HEADER])?;
        let index = DiskIndex::scan(&root);
        assert!(index.contains(&key));
        assert!(!index.contains(&other_key));
        assert!(validated_payload(&std::fs::read(&path)?).is_none());

        index.remove(&key);
        write(&root, &index, name, b"repaired", true);
        assert!(index.contains(&key));
        let mut bytes = std::fs::read(&path)?;
        assert_eq!(validated_payload(&bytes), Some(b"repaired".as_slice()));
        bytes[HEADER] ^= 1;
        assert!(validated_payload(&bytes).is_none());

        std::fs::remove_file(&path)?;
        std::fs::remove_dir(path.parent().unwrap())?;
        write(&root, &index, name, b"recreated directory", false);
        assert_eq!(
            validated_payload(&std::fs::read(&path)?),
            Some(b"recreated directory".as_slice())
        );
        std::fs::remove_file(&path)?;
        std::fs::remove_file(&other_path)?;
        std::fs::remove_dir(path.parent().unwrap())?;
        std::fs::remove_dir(other_path.parent().unwrap())?;
        std::fs::remove_dir(root)
    }

    #[test]
    fn flush_waits_for_writes_on_every_shard() -> std::io::Result<()> {
        let root = std::env::temp_dir().join(format!("larp-blob-writers-{}", std::process::id()));
        std::fs::create_dir(&root)?;
        use_pipeline_cache(root.clone());
        let dir = entries().expect("pipeline cache has an entries directory");
        assert!(dir.starts_with(&root));

        let keys: Vec<_> = (0..32).map(|i| format!("{i:032x}")).collect();
        for name in &keys {
            queue(name, Arc::from(name.as_bytes()), false);
        }
        let last = &keys[0];
        queue(last, Arc::from(b"replacement".as_slice()), true);
        end();

        assert_eq!(COUNTS.queue.load(Acquire), 0);
        for name in &keys {
            let path = path_of(dir, name);
            let bytes = std::fs::read(&path)?;
            let expected = if name == last {
                b"replacement".as_slice()
            } else {
                name.as_bytes()
            };
            assert_eq!(validated_payload(&bytes), Some(expected));
            assert!(on_disk(name));
            std::fs::remove_file(path)?;
        }
        std::fs::remove_dir(dir.join("00"))?;
        std::fs::remove_dir(dir)?;
        std::fs::remove_dir(root)
    }

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    /// Whether `f`, run on a thread of its own, returns within `within`.
    fn returns_within<T: Send + 'static>(
        f: impl FnOnce() -> T + Send + 'static,
        within: Duration,
    ) -> (std::sync::mpsc::Receiver<T>, bool) {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(f());
        });
        match rx.recv_timeout(within) {
            Ok(v) => {
                let (tx, rx) = std::sync::mpsc::channel();
                let _ = tx.send(v);
                (rx, true)
            }
            Err(_) => (rx, false),
        }
    }

    #[test]
    fn producers_wait_for_room_and_go_on_when_writers_drain() {
        let gate = Arc::new(ByteGate::new());
        assert!(gate.acquire(60, 100, Duration::from_secs(5)));
        let waiting = Arc::clone(&gate);
        let (rx, returned) =
            returns_within(move || waiting.acquire(60, 100, Duration::from_secs(10)), Duration::from_millis(200));
        assert!(!returned, "a producer over the cap must wait for room");
        assert_eq!(gate.queued(), 60);
        gate.release(60);
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(true), "room made, the producer goes on");
        assert_eq!(gate.queued(), 60);
        gate.release(60);
        assert_eq!(gate.queued(), 0);
    }

    #[test]
    fn a_blob_over_the_cap_goes_alone_and_a_wait_is_bounded() {
        let gate = ByteGate::new();
        // Larger than the cap, into an empty queue: never a deadlock.
        assert!(gate.acquire(500, 100, Duration::from_millis(50)));
        // Nothing else fits beside it; the wait ends and the blob is not kept.
        let began = Instant::now();
        assert!(!gate.acquire(1, 100, Duration::from_millis(50)));
        assert!(began.elapsed() < Duration::from_secs(5));
        assert_eq!(gate.queued(), 500, "a blob refused room is not counted");
        gate.release(500);
        assert!(gate.acquire(1, 100, Duration::from_millis(50)));
    }

    #[test]
    fn only_pipeline_workers_wait_for_room() {
        // A title thread (any thread not marked) never waits.
        assert_eq!(room_patience(), Duration::ZERO);
        let gate = ByteGate::new();
        assert!(gate.acquire(90, 100, room_patience()));
        let began = Instant::now();
        assert!(!gate.acquire(20, 100, room_patience()));
        assert!(began.elapsed() < Duration::from_secs(1));
        // A pipeline worker does, up to its patience.
        let worker = std::thread::spawn(|| {
            waits_for_room();
            room_patience()
        });
        assert_eq!(worker.join().unwrap(), ROOM_PATIENCE);
        assert_eq!(room_patience(), Duration::ZERO, "marked on the worker's thread only");
    }

    #[test]
    fn queue_cap_tightens_as_commit_headroom_drops() {
        assert_eq!(queue_cap(None), QUEUE_CAP);
        assert_eq!(queue_cap(Some(64 * GIB)), QUEUE_CAP);
        assert_eq!(queue_cap(Some(GIB)), GIB / 8);
        assert_eq!(queue_cap(Some(0)), QUEUE_FLOOR);
        let mut last = 0;
        for headroom in (0..=8 * GIB).step_by(64 * MIB as usize) {
            let cap = queue_cap(Some(headroom));
            assert!(cap >= last && (QUEUE_FLOOR..=QUEUE_CAP).contains(&cap));
            last = cap;
        }
    }

    #[test]
    fn the_list_is_saved_ahead_of_a_backlog_of_entries_and_once() {
        let (tx, rx) = std::sync::mpsc::channel();
        for i in 0..1000 {
            tx.send(Job::Entry { name: format!("{i:032x}"), blob: Arc::from(b"x".as_slice()), replace: false })
                .unwrap();
        }
        let created = std::sync::atomic::AtomicBool::new(false);
        // `save_soon` after the backlog: the flag, and a token to wake an idle writer.
        created.store(true, Relaxed);
        tx.send(Job::Created).unwrap();
        drop(tx);
        let order = std::cell::RefCell::new(Vec::new());
        run_writer(rx, &created, |name, _, _| order.borrow_mut().push(name), || order.borrow_mut().push("save".into()));
        let order = order.into_inner();
        let saves: Vec<_> = order.iter().enumerate().filter(|(_, n)| *n == "save").map(|(i, _)| i).collect();
        assert_eq!(saves, [0], "saved once, before the entries queued ahead of it");
        assert_eq!(order.len(), 1001);
    }

    #[test]
    fn writers_drain_producers_under_the_cap_and_stop_at_shutdown() {
        let gate = Arc::new(ByteGate::new());
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let peak = Arc::new(AtomicU64::new(0));
        let writer = {
            let (gate, peak) = (Arc::clone(&gate), Arc::clone(&peak));
            std::thread::spawn(move || {
                let created = std::sync::atomic::AtomicBool::new(false);
                run_writer(
                    rx,
                    &created,
                    |_, blob, _| {
                        peak.fetch_max(gate.queued(), Relaxed);
                        std::thread::sleep(Duration::from_micros(200));
                        gate.release(blob.len() as u64);
                    },
                    || {},
                );
            })
        };
        let producers: Vec<_> = (0..8)
            .map(|p| {
                let (gate, tx) = (Arc::clone(&gate), tx.clone());
                std::thread::spawn(move || {
                    for i in 0..50 {
                        let blob: Arc<[u8]> = Arc::from(vec![0u8; 1024]);
                        assert!(gate.acquire(1024, 8 * 1024, Duration::from_secs(30)));
                        tx.send(Job::Entry { name: format!("{p}-{i}"), blob, replace: false }).unwrap();
                    }
                })
            })
            .collect();
        for p in producers {
            p.join().unwrap();
        }
        drop(tx);
        let (_, stopped) = returns_within(move || writer.join().is_ok(), Duration::from_secs(30));
        assert!(stopped, "the writer stops once its senders are gone");
        assert_eq!(gate.queued(), 0);
        assert!(peak.load(Relaxed) <= 8 * 1024, "never more queued than the cap");
    }

    #[test]
    fn the_archive_round_trips_and_reads_legacy_loose_blobs() -> std::io::Result<()> {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("larp-blob-pack-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let pack = Pack::open(&root).expect("the archive opens");
        let packed = "00112233445566778899aabbccddeeff";
        let packed_blob = b"packed blob payload that must round trip through blobs.pack and its index";
        assert!(matches!(pack.store(packed, packed_blob, false), Ok(PackStore::Stored)));
        assert!(pack.contains(&parse_hex(packed).unwrap()));
        match read_entry(Some(&pack), Some(&root), packed) {
            Found::Blob(blob) => assert_eq!(&blob[..], packed_blob),
            _ => panic!("the packed blob was not read"),
        }
        // A later record of the key wins (the host refused the first blob).
        let replaced_blob = b"replacement payload after the host refused the first blob";
        assert!(matches!(pack.store(packed, replaced_blob, true), Ok(PackStore::Stored)));
        match read_entry(Some(&pack), Some(&root), packed) {
            Found::Blob(blob) => assert_eq!(&blob[..], replaced_blob),
            _ => panic!("the replacement blob was not read"),
        }
        // A loose blob from a run before the archive still reads.
        let loose = "fedcba9876543210fedcba9876543210";
        let loose_blob = b"legacy loose blob kept from a run before the archive";
        let index = DiskIndex::scan(&root);
        write(&root, &index, loose, loose_blob, false);
        match read_entry(Some(&pack), Some(&root), loose) {
            Found::Blob(blob) => assert_eq!(&blob[..], loose_blob),
            _ => panic!("the legacy loose blob was not read"),
        }
        let invalid = "fedcba9876543210fedcba9876543211";
        std::fs::write(path_of(&root, invalid), vec![0; HEADER + 10])?;
        let scan = DiskIndex::scan(&root);
        assert_eq!(pack.import_loose(&root, &scan)?, 1);
        assert_eq!(pack.import_loose(&root, &scan)?, 0);
        assert!(path_of(&root, loose).exists());
        assert!(matches!(read_entry(Some(&pack), None, loose), Found::Blob(b) if &*b == loose_blob));
        #[cfg(windows)]
        assert!(pack.prefetch());
        // A torn index tail (a kill mid-append) is cut off and the whole
        // entries still read.
        drop(pack);
        {
            let mut idx = std::fs::OpenOptions::new().append(true).open(root.join(PACK_IDX_FILE))?;
            idx.write_all(&[0xaa; 11])?;
        }
        let reopened = Pack::open(&root).expect("the archive reopens");
        match read_entry(Some(&reopened), Some(&root), packed) {
            Found::Blob(blob) => assert_eq!(&blob[..], replaced_blob),
            _ => panic!("the packed blob was not read after a torn index tail"),
        }
        drop(reopened);
        std::fs::remove_dir_all(&root)?;
        Ok(())
    }
}
