#include "PCFG_unified.h"

// ===================== 公共函数（所有版本相同） =====================

void PriorityQueue::CalProb(PT &pt)
{
    pt.prob = pt.preterm_prob;
    int index = 0;
    for (int idx : pt.curr_indices)
    {
        if (pt.content[index].type == 1)
        {
            pt.prob *= m.letters[m.FindLetter(pt.content[index])].ordered_freqs[idx];
            pt.prob /= m.letters[m.FindLetter(pt.content[index])].total_freq;
        }
        if (pt.content[index].type == 2)
        {
            pt.prob *= m.digits[m.FindDigit(pt.content[index])].ordered_freqs[idx];
            pt.prob /= m.digits[m.FindDigit(pt.content[index])].total_freq;
        }
        if (pt.content[index].type == 3)
        {
            pt.prob *= m.symbols[m.FindSymbol(pt.content[index])].ordered_freqs[idx];
            pt.prob /= m.symbols[m.FindSymbol(pt.content[index])].total_freq;
        }
        index += 1;
    }
}

vector<PT> PT::NewPTs()
{
    vector<PT> res;
    if (content.size() == 1) return res;
    int init_pivot = pivot;
    for (int i = pivot; i < (int)curr_indices.size() - 1; i += 1)
    {
        curr_indices[i] += 1;
        if (curr_indices[i] < max_indices[i])
        {
            pivot = i;
            res.emplace_back(*this);
        }
        curr_indices[i] -= 1;
    }
    pivot = init_pivot;
    return res;
}

// ===================== init() =====================

void PriorityQueue::init()
{
#if defined(USE_OPENMP) && !defined(USE_MPI)
    priority_queues = new deque<PT>[num_queues];
    queue_locks = new omp_lock_t[num_queues];
    for (int i = 0; i < num_queues; i++)
        omp_init_lock(&queue_locks[i]);
#endif
#ifdef USE_MPI
    int idx = 0;
#endif
    for (PT pt : m.ordered_pts)
    {
#ifdef USE_MPI
        pt.template_id = idx++;
#endif
        for (segment seg : pt.content)
        {
            if (seg.type == 1)
                pt.max_indices.emplace_back(m.letters[m.FindLetter(seg)].ordered_values.size());
            if (seg.type == 2)
                pt.max_indices.emplace_back(m.digits[m.FindDigit(seg)].ordered_values.size());
            if (seg.type == 3)
                pt.max_indices.emplace_back(m.symbols[m.FindSymbol(seg)].ordered_values.size());
        }
        pt.preterm_prob = float(m.preterm_freq[m.FindPT(pt)]) / m.total_preterm;
        CalProb(pt);
#if defined(USE_MPI)
        pt_templates.emplace_back(pt);
        priority.emplace_back(pt);
#elif defined(USE_OPENMP) && !defined(USE_MPI)
        int qid = rand() % num_queues;
        priority_queues[qid].emplace_back(pt);
#elif defined(USE_HEAP)
        priority.emplace_back(pt);
        heap.push(pt);
#else
        priority.emplace_back(pt);
#endif
    }
}

// ===================== PopNext() =====================

void PriorityQueue::PopNext()
{
#if defined(USE_OPENMP) && !defined(USE_MPI)
    int q1 = rand() % num_queues;
    int q2 = rand() % num_queues;
    while (q2 == q1) q2 = rand() % num_queues;
    omp_set_lock(&queue_locks[q1]);
    omp_set_lock(&queue_locks[q2]);
    if (priority_queues[q1].empty() && priority_queues[q2].empty())
    {
        omp_unset_lock(&queue_locks[q1]);
        omp_unset_lock(&queue_locks[q2]);
        return;
    }
    int selected;
    if (priority_queues[q1].empty()) selected = q2;
    else if (priority_queues[q2].empty()) selected = q1;
    else selected = (priority_queues[q1][0].prob > priority_queues[q2][0].prob) ? q1 : q2;
    PT pt = priority_queues[selected].front();
    priority_queues[selected].pop_front();
    omp_unset_lock(&queue_locks[q1]);
    omp_unset_lock(&queue_locks[q2]);
    Generate(pt);
    vector<PT> new_pts = pt.NewPTs();
    for (PT new_pt : new_pts)
    {
        CalProb(new_pt);
        int target = rand() % num_queues;
        omp_set_lock(&queue_locks[target]);
        priority_queues[target].emplace_back(new_pt);
        omp_unset_lock(&queue_locks[target]);
    }
#elif defined(USE_HEAP)
    // 二叉堆版本：取顶 O(1)，插入 O(log n)
    if (heap.empty()) return;
    PT pt = heap.top();
    heap.pop();
    Generate(pt);
    vector<PT> new_pts = pt.NewPTs();
    for (PT new_pt : new_pts)
    {
        CalProb(new_pt);
        heap.push(new_pt);
    }
#else
    // 原始串行/MPI 版本：O(n) 线性插入
    Generate(priority.front());
    vector<PT> new_pts = priority.front().NewPTs();
    for (PT pt : new_pts)
    {
        CalProb(pt);
        for (auto iter = priority.begin(); iter != priority.end(); iter++)
        {
            if (iter != priority.end() - 1 && iter != priority.begin())
            {
                if (pt.prob <= iter->prob && pt.prob > (iter + 1)->prob)
                {
                    priority.emplace(iter + 1, pt);
                    break;
                }
            }
            if (iter == priority.end() - 1)
            {
                priority.emplace_back(pt);
                break;
            }
            if (iter == priority.begin() && iter->prob < pt.prob)
            {
                priority.emplace(iter, pt);
                break;
            }
        }
    }
    priority.erase(priority.begin());
#endif
}

// ===================== Pthread 支持 =====================

#if defined(USE_PTHREAD)
struct ThreadData
{
    segment *a;
    string prefix;
    int start;
    int end;
    vector<string> *output;
};

static void* GenerateThread(void *arg)
{
    ThreadData *data = (ThreadData*)arg;
    vector<string> &out = *(data->output);
    for (int i = data->start; i < data->end; i++)
        out.emplace_back(data->prefix + data->a->ordered_values[i]);
    return NULL;
}
#endif

// ===================== Generate() =====================

// 获取 segment 在模型中的指针
static segment* GetSegPtr(model &m, segment s) {
    if (s.type == 1) return &m.letters[m.FindLetter(s)];
    if (s.type == 2) return &m.digits[m.FindDigit(s)];
    if (s.type == 3) return &m.symbols[m.FindSymbol(s)];
    return nullptr;
}

void PriorityQueue::Generate(PT pt)
{
    CalProb(pt);

    // ---- 单 segment：直接遍历取值 ----
    if (pt.content.size() == 1)
    {
        segment *a = GetSegPtr(m, pt.content[0]);
        if (!a) return;
        int N = pt.max_indices[0];
#if defined(USE_CUDA)
        for (int i = 0; i < N; i += 1) {
            guesses.emplace_back(a->ordered_values[i]);
            total_guesses += 1;
        }
#elif defined(USE_OPENMP)
        #pragma omp parallel
        {
            vector<string> local_guesses;
            #pragma omp for nowait
            for (int i = 0; i < N; i += 1)
                local_guesses.emplace_back(a->ordered_values[i]);
            #pragma omp critical
            {
                guesses.insert(guesses.end(), local_guesses.begin(), local_guesses.end());
                total_guesses += local_guesses.size();
            }
        }
#elif defined(USE_PTHREAD)
        if (N < 2000) {
            for (int i = 0; i < N; i += 1) {
                guesses.emplace_back(a->ordered_values[i]);
                total_guesses += 1;
            }
            return;
        }
        {
            int num_threads = 4;
            pthread_t threads[num_threads];
            vector<vector<string>> local(num_threads);
            int chunk = N / num_threads;
            ThreadData data[num_threads];
            for (int t = 0; t < num_threads; t++) {
                local[t].reserve(chunk + 1);
                int start = t * chunk;
                int end = (t == num_threads - 1) ? N : start + chunk;
                data[t] = {a, "", start, end, &local[t]};
                pthread_create(&threads[t], NULL, GenerateThread, &data[t]);
            }
            for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);
            for (int t = 0; t < num_threads; t++) {
                guesses.insert(guesses.end(), local[t].begin(), local[t].end());
                total_guesses += local[t].size();
            }
        }
#else
        for (int i = 0; i < N; i += 1) {
            guesses.emplace_back(a->ordered_values[i]);
            total_guesses += 1;
        }
#endif
        return;
    }

    // ---- 多 segment：构建前缀 ----
    string prefix;
    int seg_idx = 0;
    for (int idx : pt.curr_indices)
    {
        segment cur = pt.content[seg_idx];
        segment *s = GetSegPtr(m, cur);
        if (s) prefix += s->ordered_values[idx];
        seg_idx += 1;
        if (seg_idx == (int)pt.content.size() - 1)
            break;
    }

    segment *a = GetSegPtr(m, pt.content[pt.content.size() - 1]);
    if (!a) return;
    int N = pt.max_indices[pt.content.size() - 1];

#if defined(USE_CUDA)
    for (int i = 0; i < N; i += 1) {
        guesses.emplace_back(prefix + a->ordered_values[i]);
        total_guesses += 1;
    }
#elif defined(USE_OPENMP)
    #pragma omp parallel
    {
        vector<string> local_guesses;
        #pragma omp for nowait
        for (int i = 0; i < N; i += 1)
            local_guesses.emplace_back(prefix + a->ordered_values[i]);
        #pragma omp critical
        {
            guesses.insert(guesses.end(), local_guesses.begin(), local_guesses.end());
            total_guesses += local_guesses.size();
        }
    }
#elif defined(USE_PTHREAD)
    if (N < 2000) {
        for (int i = 0; i < N; i += 1) {
            guesses.emplace_back(prefix + a->ordered_values[i]);
            total_guesses += 1;
        }
        return;
    }
    {
        int num_threads = 4;
        pthread_t threads[num_threads];
        vector<vector<string>> local(num_threads);
        int chunk = N / num_threads;
        ThreadData data[num_threads];
        for (int t = 0; t < num_threads; t++) {
            local[t].reserve(chunk + 1);
            int start = t * chunk;
            int end = (t == num_threads - 1) ? N : start + chunk;
            data[t] = {a, prefix, start, end, &local[t]};
            pthread_create(&threads[t], NULL, GenerateThread, &data[t]);
        }
        for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);
        for (int t = 0; t < num_threads; t++) {
            guesses.insert(guesses.end(), local[t].begin(), local[t].end());
            total_guesses += local[t].size();
        }
    }
#else
    for (int i = 0; i < N; i += 1) {
        guesses.emplace_back(prefix + a->ordered_values[i]);
        total_guesses += 1;
    }
#endif
}

#if defined(USE_OPENMP) && !defined(USE_MPI)
bool PriorityQueue::Empty()
{
    for (int i = 0; i < num_queues; i++)
        if (!priority_queues[i].empty()) return false;
    return true;
}
#endif
