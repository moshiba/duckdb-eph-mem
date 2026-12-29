//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/storage/buffer/ephmem_block_cache.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/storage/storage_info.hpp"

namespace duckdb {

//! EphMemBlockCache keeps the database blocks that the buffer pool evicts in ephemeral memory: spare memory of
//! other VMs, lent through libephmem, that can be taken back at any time without notice.
//!
//! A cached block is a copy of what the database file holds, so a block that was taken back is read from the file
//! like any other block that is not cached. A block is in the buffer pool or in the cache, not in both: loading
//! it moves it out of the cache, and evicting it copies it in. When the cache is full, the block that has been in
//! it the longest makes room. Only blocks of databases that are opened read-only are cached, because nothing
//! invalidates a cached block when the file changes.
//!
//! Blocks that are loaded by a prefetch (see storage_block_prefetch, off by default for local files) are read from
//! the file without asking the cache, so the cache does little for a database that is prefetched.
//!
//! There is one cache per process. It exists if DuckDB was built with EPHMEM_DIR set to the directory of libephmem,
//! and the environment variable DUCKDB_EPHMEM_CACHE gives the amount of ephemeral memory to ask for, e.g. "4GB". If
//! DUCKDB_EPHMEM_STATS names a file, the counters of the cache are appended to it when the process exits.
//!
//! All functions are thread-safe.
class EphMemBlockCache {
public:
	//! Returns an id for a database file whose blocks are to be cached, or zero if there is no cache. Ids are not
	//! reused.
	static idx_t RegisterFile();
	//! Removes the blocks of a file from the cache.
	static void UnregisterFile(idx_t file_id);
	//! Copies a block that is being evicted into the cache. Does nothing if the cache already has the block, has no
	//! memory, or cannot hold blocks of this size.
	static void Put(idx_t file_id, block_id_t block_id, const_data_ptr_t data, idx_t size);
	//! Moves a block from the cache to data. Returns false if the cache does not have the block, or its memory
	//! was taken back; data then holds garbage. The cache does not verify the checksum of the block.
	static bool Take(idx_t file_id, block_id_t block_id, data_ptr_t data, idx_t size);
	//! Counts the last block that Take returned to this thread as a miss, because its checksum was wrong.
	static void CountChecksumFailure();
};

} // namespace duckdb
