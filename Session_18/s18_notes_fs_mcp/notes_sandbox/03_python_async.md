# Python Asyncio Concurrency
Asyncio enables cooperative multitasking on a single thread using an event loop.
Coroutines defined with async def yield control whenever they await non-blocking I/O.
Using asyncio.gather runs multiple I/O-bound tasks concurrently without thread locks.
CPU-heavy tasks should still be offloaded to ProcessPoolExecutor to avoid blocking the loop.
