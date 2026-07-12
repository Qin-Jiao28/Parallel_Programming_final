#include "PCFG_unified.h"
#include <chrono>
#include <fstream>
#include <sstream>
#include "md5.h"
#include <iomanip>
using namespace std;
using namespace chrono;

// ===================== MD5 正确性测试 =====================

static bool RunMD5Test() {
    cout << "Testing MD5Hash correctness..." << endl;
    string test_pws[8] = {"123456", "password", "12345678", "qwerty",
                          "123456789", "12345", "1234", "111111"};
    string test_hashes[8] = {
        "e10adc3949ba59abbe56e057f20f883e", "5f4dcc3b5aa765d61d8327deb882cf99",
        "25d55ad283aa400af464c76d713c07ad", "d8578edf8458ce06fbc5bb76a58c5ca4",
        "25f9e794323b453885f5181f1b624d0b", "827ccb0eea8a706c4c34a16891f84e7b",
        "81dc9bdb52d04dc20036dbd8313ed055", "96e79218965eb72c92a549dd5a330112"
    };
    for (int i = 0; i < 8; i++) {
        bit32 state[4];
        MD5Hash(test_pws[i], state);
        stringstream ss;
        for (int i1 = 0; i1 < 4; i1 += 1)
            ss << setw(8) << setfill('0') << hex << state[i1];
        if (ss.str() != test_hashes[i]) {
            cout << "MD5Hash test failed for " << test_pws[i] << "!" << endl;
            cout << "Expected: " << test_hashes[i] << "\nGot:      " << ss.str() << endl;
            return false;
        }
    }
    cout << "MD5Hash test passed!" << endl;
    return true;
}

// ===================== 主猜测循环（非 MPI 模式） =====================

#ifndef USE_MPI

static void SingleProcessMain() {
    double time_hash = 0;
    double time_guess = 0;
    double time_train = 0;

    PriorityQueue q;
    auto start_train = system_clock::now();
    q.m.train("/guessdata/Rockyou-singleLined-full.txt");
    q.m.order();
    auto end_train = system_clock::now();
    auto duration_train = duration_cast<microseconds>(end_train - start_train);
    time_train = double(duration_train.count()) * microseconds::period::num / microseconds::period::den;

    q.init();
    cout << "here" << endl;
    auto start = system_clock::now();

#if defined(USE_PIPELINE)

    // 双缓冲流水线：生成与哈希同时进行
    // 使用两个缓冲区交替，生成线程填满一个后与哈希线程交换
    vector<string> bufs[2];
    int active_buf = 0;     // 生成线程当前写入的缓冲区
    volatile int hash_buf = -1;  // 哈希线程正在处理的缓冲区 (-1 = 空闲)
    int total_generated = 0;
    int total_hashed = 0;
    int curr_num_buf = 0;
    long long last_report = 0;
    bool done = false;

    auto hash_func = [&](int buf_idx) {
        auto sh = system_clock::now();
        for (int i = 0; i + 3 < (int)bufs[buf_idx].size(); i += 4)
        {
            string inputs[4] = { bufs[buf_idx][i], bufs[buf_idx][i+1], bufs[buf_idx][i+2], bufs[buf_idx][i+3] };
            bit32 states[4][4];
            MD5Hash_SIMD(inputs, states);
        }
        auto eh = system_clock::now();
        auto dur = duration_cast<microseconds>(eh - sh);
        time_hash += double(dur.count()) * microseconds::period::num / microseconds::period::den;
        total_hashed += (int)bufs[buf_idx].size();
        bufs[buf_idx].clear();
        bufs[buf_idx].shrink_to_fit();
        hash_buf = -1; // 标记空闲
    };

    while (true)
    {
        // 检查是否完成
        bool empty_flag;
#ifdef USE_OPENMP
        empty_flag = q.Empty();
#elif defined(USE_HEAP)
        empty_flag = q.heap.empty();
#else
        empty_flag = q.priority.empty();
#endif
        if (empty_flag && bufs[0].empty() && bufs[1].empty()) break;

        // 生成阶段：尽量填满当前缓冲区
        while (!empty_flag && (int)bufs[active_buf].size() < 100000)
        {
            q.PopNext();
            total_generated = q.total_guesses + total_hashed;
            curr_num_buf = (int)q.guesses.size();

            // 累计到缓冲区中
            bufs[active_buf].insert(
                bufs[active_buf].end(),
                q.guesses.begin(),
                q.guesses.end()
            );
            q.guesses.clear();
            q.total_guesses = 0;

            // 达到总上限
            if (total_generated + total_hashed > 10000000)
            {
                done = true;
                break;
            }

            // 打印进度
            if (total_generated + total_hashed - last_report >= 100000)
            {
                cout << "Guesses generated: " << total_generated + total_hashed << endl;
                last_report = total_generated + total_hashed;
            }

#ifdef USE_OPENMP
            empty_flag = q.Empty();
#elif defined(USE_HEAP)
            empty_flag = q.heap.empty();
#else
            empty_flag = q.priority.empty();
#endif
        }

        // 如果当前缓冲区有数据且哈希线程空闲，触发哈希
        if (!bufs[active_buf].empty() && hash_buf == -1)
        {
            hash_buf = active_buf;
            // 切换到另一个缓冲区
            active_buf = 1 - active_buf;

            // 同步哈希（在当前线程执行，因为我们已经用了 OpenMP 的并行 for）
            // 实际多线程场景应该用 std::thread，这里简化为同步调用
            hash_func(hash_buf);
        }

        if (done && bufs[active_buf].empty()) break;

        // 如果没有数据可生成但缓冲区有内容，等待哈希完成
        if (empty_flag && !bufs[0].empty()) { hash_func(0); }
        if (empty_flag && !bufs[1].empty()) { hash_func(1); }
    }

    // 处理尾部未哈希的数据
    for (int b = 0; b < 2; b++)
        if (!bufs[b].empty()) hash_func(b);

    time_guess = double(duration_cast<microseconds>(system_clock::now() - start).count())
                    * microseconds::period::num / microseconds::period::den;

#else
    // 原版串行交替模式
    int curr_num = 0;
    int history = 0;

    while (true)
    {
        bool empty_flag;
#ifdef USE_OPENMP
        empty_flag = q.Empty();
#elif defined(USE_HEAP)
        empty_flag = q.heap.empty();
#else
        empty_flag = q.priority.empty();
#endif
        if (empty_flag) break;

        q.PopNext();
        q.total_guesses = (int)q.guesses.size();

        if (q.total_guesses - curr_num >= 100000)
        {
            cout << "Guesses generated: " << history + q.total_guesses << endl;
            curr_num = q.total_guesses;

            if (history + q.total_guesses > 10000000)
            {
                auto end = system_clock::now();
                auto duration = duration_cast<microseconds>(end - start);
                time_guess = double(duration.count()) * microseconds::period::num / microseconds::period::den;
                break;
            }
        }

        if (curr_num > 1000000)
        {
            auto start_hash = system_clock::now();
            for (int i = 0; i + 3 < (int)q.guesses.size(); i += 4)
            {
                string inputs[4] = { q.guesses[i], q.guesses[i+1], q.guesses[i+2], q.guesses[i+3] };
                bit32 states[4][4];
                MD5Hash_SIMD(inputs, states);
            }
            auto end_hash = system_clock::now();
            auto duration = duration_cast<microseconds>(end_hash - start_hash);
            time_hash += double(duration.count()) * microseconds::period::num / microseconds::period::den;

            history += curr_num;
            curr_num = 0;
            q.guesses.clear();
        }
    }
#endif

    // 输出（两种模式共用，确保只输出一次）
    static bool printed = false;
    if (!printed) {
        printed = true;
        cout << "Guess time:" << time_guess - time_hash << "seconds" << endl;
        cout << "Hash time:" << time_hash << "seconds" << endl;
        cout << "Train time:" << time_train << "seconds" << endl;
    }
}

// ===================== MPI 模式 =====================

#else

static void MasterLoop(PriorityQueue &q) {
    cout << "here" << endl;
    auto start = system_clock::now();
    int active_workers = q.mpi_size - 1;
    long long global_guesses_dispatched = 0;
    int packet[2000];
    long long last_report = 0;

    while (active_workers > 0)
    {
        int worker_rank;
        MPI_Recv(&worker_rank, 1, MPI_INT, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        if (q.priority.empty() || global_guesses_dispatched > 10000000)
        {
            packet[0] = -1;
            MPI_Send(packet, 1, MPI_INT, worker_rank, 1, MPI_COMM_WORLD);
            active_workers--;
        }
        else
        {
            int batch_size = 0;
            int idx = 1;
            while (batch_size < 50 && !q.priority.empty() && global_guesses_dispatched <= 10000000)
            {
                PT pt = q.priority.front();
                packet[idx++] = pt.template_id;
                packet[idx++] = (int)pt.curr_indices.size();
                for (size_t i = 0; i < pt.curr_indices.size(); ++i)
                    packet[idx++] = pt.curr_indices[i];

                global_guesses_dispatched += pt.max_indices.back();
                batch_size++;

                // 每 10 万条打印一次进度
                if (global_guesses_dispatched - last_report >= 100000)
                {
                    cout << "Guesses generated: " << global_guesses_dispatched << endl;
                    last_report = global_guesses_dispatched;
                }

                vector<PT> new_pts = q.priority.front().NewPTs();
                for (PT n_pt : new_pts)
                {
                    q.CalProb(n_pt);
                    for (auto iter = q.priority.begin(); iter != q.priority.end(); iter++)
                    {
                        if (iter != q.priority.end() - 1 && iter != q.priority.begin())
                        {
                            if (n_pt.prob <= iter->prob && n_pt.prob > (iter + 1)->prob)
                            {
                                q.priority.emplace(iter + 1, n_pt);
                                break;
                            }
                        }
                        if (iter == q.priority.end() - 1)
                        {
                            q.priority.emplace_back(n_pt);
                            break;
                        }
                        if (iter == q.priority.begin() && iter->prob < n_pt.prob)
                        {
                            q.priority.emplace(iter, n_pt);
                            break;
                        }
                    }
                }
                q.priority.erase(q.priority.begin());
            }
            packet[0] = batch_size;
            MPI_Send(packet, idx, MPI_INT, worker_rank, 1, MPI_COMM_WORLD);
        }
    }

    auto end = system_clock::now();
    auto duration = duration_cast<microseconds>(end - start);
    double time_guess = double(duration.count()) * microseconds::period::num / microseconds::period::den;

    // MPI_Reduce: sbuf 和 rbuf 必须指向不同地址！
    double time_hash_local = 0;
    int cracked_local = 0;
    double max_hash = 0;
    int sum_cracked = 0;
    MPI_Reduce(&time_hash_local, &max_hash, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&cracked_local, &sum_cracked, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    cout << "Guess time:" << time_guess - max_hash << "seconds" << endl;
    cout << "Hash time:" << max_hash << "seconds" << endl;
}

static void WorkerLoop(PriorityQueue &q) {
    double local_time_hash = 0;
    int packet[2000];
    int local_cracked = 0;

    while (true)
    {
        int my_rank = q.mpi_rank;
        MPI_Send(&my_rank, 1, MPI_INT, 0, 0, MPI_COMM_WORLD);
        MPI_Recv(packet, 2000, MPI_INT, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        int batch_size = packet[0];
        if (batch_size == -1) break;

        int idx = 1;
        for (int b = 0; b < batch_size; ++b)
        {
            int template_id = packet[idx++];
            int num_indices = packet[idx++];
            PT pt = q.pt_templates[template_id];
            pt.curr_indices.clear();
            for (int i = 0; i < num_indices; ++i)
                pt.curr_indices.push_back(packet[idx++]);
            q.Generate(pt);
        }

        if ((int)q.guesses.size() >= 1000000)
        {
            auto start_hash = system_clock::now();
            for (size_t i = 0; i + 3 < q.guesses.size(); i += 4)
            {
                string inputs[4] = { q.guesses[i], q.guesses[i+1], q.guesses[i+2], q.guesses[i+3] };
                bit32 states[4][4];
                MD5Hash_SIMD(inputs, states);
            }
            auto end_hash = system_clock::now();
            auto duration = duration_cast<microseconds>(end_hash - start_hash);
            local_time_hash += double(duration.count()) * microseconds::period::num / microseconds::period::den;
            q.guesses.clear();
        }
    }

    if (!q.guesses.empty())
    {
        auto start_hash = system_clock::now();
        for (size_t i = 0; i + 3 < q.guesses.size(); i += 4)
        {
            string inputs[4] = { q.guesses[i], q.guesses[i+1], q.guesses[i+2], q.guesses[i+3] };
            bit32 states[4][4];
            MD5Hash_SIMD(inputs, states);
        }
        auto end_hash = system_clock::now();
        auto duration = duration_cast<microseconds>(end_hash - start_hash);
        local_time_hash += double(duration.count()) * microseconds::period::num / microseconds::period::den;
        q.guesses.clear();
    }

    double local_hash = local_time_hash;
    MPI_Reduce(&local_time_hash, &local_hash, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    int local_cracked_sum = local_cracked;
    MPI_Reduce(&local_cracked, &local_cracked_sum, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
}

#endif // USE_MPI

// ===================== main() =====================

int main(int argc, char* argv[])
{
#ifdef USE_MPI
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif

    // MD5 正确性测试（非 MPI 模式或 MPI rank 0）
#if !defined(USE_MPI)
    if (!RunMD5Test()) return 1;
#else
    if (rank == 0) {
        if (!RunMD5Test()) {
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }
    }
#endif

#ifdef USE_MPI
    double time_train = 0;
    PriorityQueue q;
    q.mpi_rank = rank;
    q.mpi_size = size;

    auto start_train = system_clock::now();
    q.m.train("/guessdata/Rockyou-singleLined-full.txt", rank);
    q.m.order(rank);
    auto end_train = system_clock::now();
    auto duration_train = duration_cast<microseconds>(end_train - start_train);
    time_train = double(duration_train.count()) * microseconds::period::num / microseconds::period::den;

    q.init();

    if (rank == 0) {
        MasterLoop(q);
        cout << "Train time:" << time_train << "seconds" << endl;
    } else {
        WorkerLoop(q);
    }

    MPI_Finalize();
#else
    SingleProcessMain();
#endif

    return 0;
}
