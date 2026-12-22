#pragma once

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>

#include "local_guide.hpp"
#include "single_agent_replanner.hpp"

struct GroupReplanContext {
  std::unique_ptr<CollisionTable> local_ct;
  std::unique_ptr<SingleAgentReplanner> replanner;
};

// Empty immutable collision base for independent grouped refinements.
struct IndependentGroupCollisionBase {
  CollisionTable collision_table;
  CollisionTableSnapshot snapshot;
  std::vector<Path> paths;
  std::vector<bool> active;

  explicit IndependentGroupCollisionBase(const Instance* ins);
};

struct GroupWorkerPool {
  explicit GroupWorkerPool(std::size_t worker_count);
  ~GroupWorkerPool();
  void run(std::size_t count, std::function<void(std::size_t)> round_task);

private:
  std::mutex mutex;
  std::condition_variable work_available;
  std::condition_variable round_finished;
  std::vector<std::thread> workers;
  std::function<void(std::size_t)> task;
  std::size_t task_count = 0;
  std::size_t next_task = 0;
  std::size_t remaining_tasks = 0;
  std::size_t generation = 0;
  bool stopping = false;
  std::exception_ptr failure;

  void workerLoop();
};
