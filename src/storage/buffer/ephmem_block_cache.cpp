#include "duckdb/storage/buffer/ephmem_block_cache.hpp"

#ifdef DUCKDB_EPHMEM

#include "duckdb/common/atomic.hpp"
#include "duckdb/common/deque.hpp"
#include "duckdb/common/list.hpp"
#include "duckdb/common/mutex.hpp"
#include "duckdb/common/unordered_map.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/main/config.hpp"
#include "libephmem.h"

#include <cstdio>
#include <cstdlib>

namespace duckdb {

namespace {

//! Every cached block gets its own piece of ephemeral memory of this size, the largest size a block can have.
constexpr idx_t SLOT_SIZE = DEFAULT_BLOCK_ALLOC_SIZE;
//! Slots are allocated this many at a time. libephmem backs one allocation with one file, which it keeps open, and
//! gives up the whole file when any of its memory is taken back. Fewer slots per file lose less, but need more
//! open files.
constexpr idx_t SLOTS_PER_FILE = 256;
//! The size of the pages that ephemeral memory is mapped with.
constexpr idx_t EPHMEM_PAGE_SIZE = 4096;

//! Writes to every page of a slot. Run by libephmem_attempt, which survives the memory being taken back meanwhile.
void TouchSlot(void *memory, size_t size, void *) {
	auto pages = static_cast<volatile char *>(memory);
	for (size_t offset = 0; offset < size; offset += EPHMEM_PAGE_SIZE) {
		pages[offset] = 0;
	}
}

struct BlockKey {
	idx_t file_id;
	block_id_t block_id;

	bool operator==(const BlockKey &other) const {
		return file_id == other.file_id && block_id == other.block_id;
	}
};

struct BlockKeyHash {
	size_t operator()(const BlockKey &key) const {
		return std::hash<uint64_t>()((key.file_id << 48) ^ static_cast<uint64_t>(key.block_id));
	}
};

struct CachedBlock {
	BlockKey key;
	libephmem_handle *slot;
	idx_t size;
};

class Cache {
public:
	//! Asks libephmem for the memory of requested_slots slots. The slots arrive later, in OnGrant, or never.
	explicit Cache(idx_t requested_slots);

public:
	idx_t RegisterFile();
	void UnregisterFile(idx_t file_id);
	void Put(idx_t file_id, block_id_t block_id, const_data_ptr_t data, idx_t size);
	bool Take(idx_t file_id, block_id_t block_id, data_ptr_t data, idx_t size);
	void CountChecksumFailure();
	//! Appends the counters to the file as one line of JSON.
	void WriteStats(FILE *file) const;

private:
	//! Called by libephmem, on a thread of its own, when it was granted size bytes of ephemeral memory.
	static void OnGrant(void *cache, size_t size);
	//! Makes slots of the granted memory. Takes as long as touching all of it does (seconds per GiB), and libephmem
	//! delivers the next grant only when this has returned.
	void AddSlots(idx_t granted_size);
	//! Gives up a slot whose memory was taken back.
	void DropSlot(libephmem_handle *slot);

private:
	const idx_t requested_slots;
	atomic<idx_t> last_file_id;
	//! The number of slots the cache can use: free, holding a block, or being copied to or from. Changed under the
	//! lock.
	atomic<idx_t> slot_count;
	//! Guards free_slots, blocks and index. Not held while a block is copied: the slot being copied to or from is
	//! in none of the three.
	mutex lock;
	//! Used in turn, so that slots whose memory was taken back while they were free are found and given up.
	deque<libephmem_handle *> free_slots;
	//! The cached blocks, the one that has been cached the longest first.
	list<CachedBlock> blocks;
	unordered_map<BlockKey, list<CachedBlock>::iterator, BlockKeyHash> index;

	atomic<idx_t> granted_slots;
	atomic<idx_t> revoked_slots;
	atomic<idx_t> puts;
	//! The puts that used the slot of an older block.
	atomic<idx_t> replaced;
	atomic<idx_t> hits;
	atomic<idx_t> misses;
	//! The misses whose block was in the cache, but did not match its checksum.
	atomic<idx_t> checksum_failures;
};

Cache::Cache(idx_t requested_slots_p)
    : requested_slots(requested_slots_p), last_file_id(0), slot_count(0), granted_slots(0), revoked_slots(0), puts(0),
      replaced(0), hits(0), misses(0), checksum_failures(0) {
	libephmem_register_callback(OnGrant, this);
	// This fails if ephemerald is not running. The cache then stays empty.
	libephmem_request(requested_slots * SLOT_SIZE);
}

idx_t Cache::RegisterFile() {
	return ++last_file_id;
}

void Cache::UnregisterFile(idx_t file_id) {
	lock_guard<mutex> guard(lock);
	for (auto block = blocks.begin(); block != blocks.end();) {
		if (block->key.file_id != file_id) {
			++block;
			continue;
		}
		free_slots.push_back(block->slot);
		index.erase(block->key);
		block = blocks.erase(block);
	}
}

void Cache::Put(idx_t file_id, block_id_t block_id, const_data_ptr_t data, idx_t size) {
	if (size > SLOT_SIZE) {
		return;
	}
	const BlockKey key {file_id, block_id};
	// Every failed attempt gives up a slot, so this ends.
	while (slot_count > 0) {
		libephmem_handle *slot;
		bool replaces_block = false;
		{
			lock_guard<mutex> guard(lock);
			if (index.find(key) != index.end()) {
				// The block was loaded without Take, by a prefetch, and is still cached.
				return;
			}
			if (!free_slots.empty()) {
				slot = free_slots.front();
				free_slots.pop_front();
			} else if (!blocks.empty()) {
				slot = blocks.front().slot;
				index.erase(blocks.front().key);
				blocks.pop_front();
				replaces_block = true;
			} else {
				return;
			}
		}
		if (libephmem_put(data, slot, 0, size) != 0) {
			DropSlot(slot);
			continue;
		}
		lock_guard<mutex> guard(lock);
		if (index.find(key) != index.end()) {
			// Another thread cached the block meanwhile, through another handle of the same block.
			free_slots.push_back(slot);
			return;
		}
		blocks.push_back({key, slot, size});
		index[key] = std::prev(blocks.end());
		puts++;
		if (replaces_block) {
			replaced++;
		}
		return;
	}
}

bool Cache::Take(idx_t file_id, block_id_t block_id, data_ptr_t data, idx_t size) {
	if (slot_count == 0) {
		misses++;
		return false;
	}
	CachedBlock block;
	{
		lock_guard<mutex> guard(lock);
		auto entry = index.find({file_id, block_id});
		if (entry == index.end()) {
			misses++;
			return false;
		}
		block = *entry->second;
		blocks.erase(entry->second);
		index.erase(entry);
	}
	D_ASSERT(block.size == size);
	if (libephmem_get(block.slot, data, 0, size) != 0) {
		DropSlot(block.slot);
		misses++;
		return false;
	}
	lock_guard<mutex> guard(lock);
	free_slots.push_back(block.slot);
	hits++;
	return true;
}

void Cache::CountChecksumFailure() {
	// Take counted the block as a hit.
	hits--;
	misses++;
	checksum_failures++;
}

void Cache::WriteStats(FILE *file) const {
	fprintf(file,
	        "{\"requested_slots\": %llu, \"slot_size\": %llu, \"granted_slots\": %llu, \"revoked_slots\": %llu, "
	        "\"puts\": %llu, \"replaced\": %llu, \"hits\": %llu, \"misses\": %llu, \"checksum_failures\": %llu}\n",
	        static_cast<unsigned long long>(requested_slots), static_cast<unsigned long long>(SLOT_SIZE),
	        static_cast<unsigned long long>(granted_slots.load()),
	        static_cast<unsigned long long>(revoked_slots.load()), static_cast<unsigned long long>(puts.load()),
	        static_cast<unsigned long long>(replaced.load()), static_cast<unsigned long long>(hits.load()),
	        static_cast<unsigned long long>(misses.load()), static_cast<unsigned long long>(checksum_failures.load()));
}

void Cache::OnGrant(void *cache, size_t size) {
	static_cast<Cache *>(cache)->AddSlots(size);
}

void Cache::AddSlots(idx_t granted_size) {
	// All of a grant is used, whatever slot_count says: memory that replaces revoked memory can be granted before
	// the revoked slots have been found and given up.
	vector<libephmem_handle *> slots(SLOTS_PER_FILE);
	for (idx_t slots_left = granted_size / SLOT_SIZE; slots_left > 0;) {
		auto count = MinValue<idx_t>(SLOTS_PER_FILE, slots_left);
		auto allocated = libephmem_alloc_multi(SLOT_SIZE, count, slots.data());
		if (allocated <= 0) {
			break;
		}
		auto slots_made = NumericCast<idx_t>(allocated);
		slots_left -= slots_made;

		// The first use of a page of ephemeral memory takes a page fault. Take the faults here, one file of slots
		// at a time, before the slots can be used, so that the threads that run queries do not take them.
		bool revoked = false;
		for (idx_t i = 0; i < slots_made && !revoked; i++) {
			revoked = libephmem_attempt(slots[i], TouchSlot, nullptr) != 0;
		}
		granted_slots += slots_made;
		if (revoked) {
			// libephmem has given up the whole file.
			for (idx_t i = 0; i < slots_made; i++) {
				libephmem_free(slots[i]);
			}
			revoked_slots += slots_made;
			continue;
		}

		lock_guard<mutex> guard(lock);
		free_slots.insert(free_slots.end(), slots.begin(), slots.begin() + NumericCast<int64_t>(slots_made));
		slot_count += slots_made;
	}
}

void Cache::DropSlot(libephmem_handle *slot) {
	libephmem_free(slot);
	lock_guard<mutex> guard(lock);
	slot_count--;
	revoked_slots++;
}

//! The cache of this process, or nullptr if DUCKDB_EPHMEM_CACHE is not set.
Cache *cache_of_process;

void WriteStatsAtExit() {
	auto path = std::getenv("DUCKDB_EPHMEM_STATS");
	auto file = path ? fopen(path, "a") : nullptr;
	if (!file) {
		return;
	}
	cache_of_process->WriteStats(file);
	fclose(file);
}

Cache *CreateCache() {
	auto size = std::getenv("DUCKDB_EPHMEM_CACHE");
	if (!size) {
		return nullptr;
	}
	auto requested_slots = DBConfig::ParseMemoryLimit(size).GetIndex() / SLOT_SIZE;
	// Never deleted: libephmem's thread and the buffer pool may still use the cache while the process exits.
	cache_of_process = new Cache(requested_slots);
	atexit(WriteStatsAtExit);
	return cache_of_process;
}

//! Returns the cache of this process, creating it on the first call, or nullptr if there is none.
Cache *GetCache() {
	static Cache *cache = CreateCache();
	return cache;
}

} // namespace

idx_t EphMemBlockCache::RegisterFile() {
	auto cache = GetCache();
	return cache ? cache->RegisterFile() : 0;
}

void EphMemBlockCache::UnregisterFile(idx_t file_id) {
	GetCache()->UnregisterFile(file_id);
}

void EphMemBlockCache::Put(idx_t file_id, block_id_t block_id, const_data_ptr_t data, idx_t size) {
	GetCache()->Put(file_id, block_id, data, size);
}

bool EphMemBlockCache::Take(idx_t file_id, block_id_t block_id, data_ptr_t data, idx_t size) {
	return GetCache()->Take(file_id, block_id, data, size);
}

void EphMemBlockCache::CountChecksumFailure() {
	GetCache()->CountChecksumFailure();
}

} // namespace duckdb

#else

namespace duckdb {

idx_t EphMemBlockCache::RegisterFile() {
	return 0;
}

void EphMemBlockCache::UnregisterFile(idx_t file_id) {
}

void EphMemBlockCache::Put(idx_t file_id, block_id_t block_id, const_data_ptr_t data, idx_t size) {
}

bool EphMemBlockCache::Take(idx_t file_id, block_id_t block_id, data_ptr_t data, idx_t size) {
	return false;
}

void EphMemBlockCache::CountChecksumFailure() {
}

} // namespace duckdb

#endif
