# Operating Systems Virtual Memory
Virtual memory maps process virtual addresses to physical RAM frames via page tables.
The Translation Lookaside Buffer (TLB) caches recent virtual-to-physical translations.
Page faults occur when an accessed page is not resident in physical memory.
Least Recently Used (LRU) replacement evicts cold pages when frames are exhausted.
