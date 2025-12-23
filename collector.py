import asyncio
import aiohttp
import time
import psutil
import json
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from dataclasses import dataclass
import threading
import multiprocessing as mp
import statistics


# simulation to the api calls
def fetch_device_data(device_id, location):
    time.sleep(0.01)  # simulates network delay
    return {
        "device_id": device_id,
        "location": location,
        "metrics": {"cpu": 45.5, "memory": 78.2},
        "timestamp": time.time()
    }


async def fetch_device_data_async(session, device_id, location):
    await asyncio.sleep(0.01)
    return {
        "device_id": device_id,
        "location": location,
        "metrics": {"cpu": 45.5, "memory": 78.2},
        "timestamp": time.time()
    }


def process_to_timeseries(data):
    # simulates  JSON conversion
    result = []
    for _ in range(1000):
        result.append(sum([i ** 2 for i in range(100)]))

    return {
        "device": data["device_id"],
        "metric": f"cpu{{location=\"{data['location']}\"}} {data['metrics']['cpu']}"
    }


@dataclass
class Metrics:
    name: str
    total_time: float
    throughput: float
    avg_cpu: float
    peak_cpu: float
    avg_mem: float
    peak_mem: float
    avg_latency: float
    p95_latency: float


class Monitor:
    def __init__(self):
        self.cpu_samples = []
        self.mem_samples = []
        self.latencies = []
        self.running = False
        self.thread = None
        self.proc = psutil.Process()

    def start(self):
        self.running = True
        self.cpu_samples = []
        self.mem_samples = []
        self.thread = threading.Thread(target=self._collect, daemon=True)
        self.thread.start()

    def _collect(self):
        while self.running:
            self.cpu_samples.append(self.proc.cpu_percent())
            self.mem_samples.append(self.proc.memory_info().rss / 1024 / 1024)
            time.sleep(0.1)

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()

        return {
            "avg_cpu": statistics.mean(self.cpu_samples) if self.cpu_samples else 0,
            "peak_cpu": max(self.cpu_samples) if self.cpu_samples else 0,
            "avg_mem": statistics.mean(self.mem_samples) if self.mem_samples else 0,
            "peak_mem": max(self.mem_samples) if self.mem_samples else 0,
        }

    def record_latency(self, t):
        self.latencies.append(t)

    def get_latency_stats(self):
        if not self.latencies:
            return {"avg": 0, "p95": 0}

        sorted_lat = sorted(self.latencies)
        return {
            "avg": statistics.mean(sorted_lat),
            "p95": sorted_lat[int(len(sorted_lat) * 0.95)],
        }


async def test_single_thread(devices, monitor):
    async def handle_device(session, dev_id, loc):
        start = time.time()
        data = await fetch_device_data_async(session, dev_id, loc)
        result = process_to_timeseries(data)  # blocks event loop!
        monitor.record_latency(time.time() - start)
        return result

    async with aiohttp.ClientSession() as session:
        tasks = [handle_device(session, d, l) for d, l in devices]
        await asyncio.gather(*tasks)


# 2. Threading
def test_threading(devices, monitor, num_threads=50):
    def handle_device(dev_id, loc):
        start = time.time()
        data = fetch_device_data(dev_id, loc)
        result = process_to_timeseries(data)
        monitor.record_latency(time.time() - start)
        return result

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(handle_device, d, l) for d, l in devices]
        return [f.result() for f in futures]


# 3. Multiprocessing
def handle_device_mp(device_data):
    dev_id, loc = device_data
    start = time.time()
    data = fetch_device_data(dev_id, loc)
    result = process_to_timeseries(data)
    return result, time.time() - start


def test_multiprocessing(devices, monitor, num_procs=4):
    with ProcessPoolExecutor(max_workers=num_procs) as executor:
        results = list(executor.map(handle_device_mp, devices))

    for _, lat in results:
        monitor.record_latency(lat)

    return [r[0] for r in results]


# 4. Hybrid - asyncio + multiprocessing
async def test_hybrid(devices, monitor, num_procs=4):
    pool = ProcessPoolExecutor(max_workers=num_procs)
    sem = asyncio.Semaphore(100)

    async def handle_device(session, dev_id, loc):
        start = time.time()
        async with sem:
            data = await fetch_device_data_async(session, dev_id, loc)
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(pool, process_to_timeseries, data)
        monitor.record_latency(time.time() - start)
        return result

    async with aiohttp.ClientSession() as session:
        tasks = [handle_device(session, d, l) for d, l in devices]
        results = await asyncio.gather(*tasks)

    pool.shutdown(wait=True)
    return results

def run_test(name, func, devices, **kwargs):
    print(f"\nTesting: {name}")
    print(f"Devices: {len(devices)}")

    mon = Monitor()
    mon.start()
    start = time.time()

    if asyncio.iscoroutinefunction(func):
        asyncio.run(func(devices, mon, **kwargs))
    else:
        func(devices, mon, **kwargs)

    elapsed = time.time() - start
    sys_metrics = mon.stop()
    lat_stats = mon.get_latency_stats()

    m = Metrics(
        name=name,
        total_time=elapsed,
        throughput=len(devices) / elapsed,
        avg_cpu=sys_metrics["avg_cpu"],
        peak_cpu=sys_metrics["peak_cpu"],
        avg_mem=sys_metrics["avg_mem"],
        peak_mem=sys_metrics["peak_mem"],
        avg_latency=lat_stats["avg"],
        p95_latency=lat_stats["p95"]
    )

    print(f"  Time: {m.total_time:.2f}s")
    print(f"  Throughput: {m.throughput:.1f} dev/s")
    print(f"  CPU: {m.avg_cpu:.1f}% avg, {m.peak_cpu:.1f}% peak")
    print(f"  Memory: {m.peak_mem:.1f}MB peak")

    return m


def main():
    num_devices = 7000
    locations = ["US", "AUS", "EU", "ASIA"]
    devices = [(f"device_{i}", locations[i % len(locations)]) for i in range(num_devices)]

    total_cores = mp.cpu_count()
    print(f"\nBenchmarking {num_devices} devices")
    print(f"System has {total_cores} cores (using 4 cores for tests)\n")

    tests = [
        ("single thread", test_single_thread, {}),
        ("Threading ", test_threading, {"num_threads": 50}),
        ("Multiprocessing [4 cores]", test_multiprocessing, {"num_procs": 4}),
        ("Hybrid [4 cores]", test_hybrid, {"num_procs": 4}),
    ]

    results = []
    for name, func, kwargs in tests:
        try:
            m = run_test(name, func, devices, **kwargs)
            results.append(m)
            time.sleep(1)
        except Exception as e:
            print(f"  Error: {e}")

    # print comparison
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"{'Method':<20} {'Time(s)':<12} {'Dev/s':<12} {'CPU%':<12} {'Mem(MB)':<12}")
    print("-" * 70)

    for m in sorted(results, key=lambda x: x.total_time):
        print(f"{m.name:<20} {m.total_time:<12.2f} {m.throughput:<12.1f} "
              f"{m.avg_cpu:<12.1f} {m.peak_mem:<12.1f}")

    print("=" * 70)

    fastest = min(results, key=lambda x: x.total_time)
    print(f"\nFastest: {fastest.name} ({fastest.total_time:.2f}s)")
    print(f"\n* Threading uses 1 core for CPU work due to Python's GIL")
    print(f"  (50 threads help with I/O but can't parallelize CPU work)")

    # save results
    output = {
        "num_devices": num_devices,
        "cpu_cores": mp.cpu_count(),
        "results": [
            {
                "method": m.name,
                "time": m.total_time,
                "throughput": m.throughput,
                "cpu_avg": m.avg_cpu,
                "mem_peak": m.peak_mem,
                "latency_avg_ms": m.avg_latency * 1000,
                "latency_p95_ms": m.p95_latency * 1000
            }
            for m in results
        ]
    }

    with open("results.json", "w") as f:
        json.dump(output, f, indent=2)

    print("Results saved to results.json")


if __name__ == "__main__":
    main()