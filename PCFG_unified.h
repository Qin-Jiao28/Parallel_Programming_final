#ifndef PCFG_UNIFIED_H
#define PCFG_UNIFIED_H

#include <string>
#include <iostream>
#include <unordered_map>
#include <queue>
#include <deque>
#include <vector>
#include <cstdlib>
using namespace std;

#ifdef USE_OPENMP
#include <omp.h>
#endif

#ifdef USE_MPI
#include <mpi.h>
#endif

class segment
{
public:
    int type; // 0: unset, 1: letter, 2: digit, 3: symbol
    int length;

    segment(int type, int length)
    {
        this->type = type;
        this->length = length;
    };

    void PrintSeg();

    vector<string> ordered_values;
    vector<int> ordered_freqs;
    int total_freq = 0;

    unordered_map<string, int> values;
    unordered_map<int, int> freqs;

    void insert(string value);
    void order();
    void PrintValues();
};

class PT
{
public:
    vector<segment> content;
    int pivot = 0;

    void insert(segment seg);
    void PrintPT();
    vector<PT> NewPTs();
    string Key();  // 用于哈希查找的 key，如 "L6D3S1"

    vector<int> curr_indices;
    vector<int> max_indices;

    float preterm_prob;
    float prob;

#ifdef USE_MPI
    int template_id = -1;
#endif
};

class model
{
public:
    int preterm_id = -1;
    int letters_id = -1;
    int digits_id = -1;
    int symbols_id = -1;

    int GetNextPretermID()
    {
        preterm_id++;
        return preterm_id;
    };
    int GetNextLettersID()
    {
        letters_id++;
        return letters_id;
    };
    int GetNextDigitsID()
    {
        digits_id++;
        return digits_id;
    };
    int GetNextSymbolsID()
    {
        symbols_id++;
        return symbols_id;
    };

    int total_preterm = 0;
    vector<PT> preterminals;
    int FindPT(PT pt);

    vector<segment> letters;
    vector<segment> digits;
    vector<segment> symbols;

    int FindLetter(segment seg);
    int FindDigit(segment seg);
    int FindSymbol(segment seg);

    unordered_map<int, int> preterm_freq;
    unordered_map<int, int> letters_freq;
    unordered_map<int, int> digits_freq;
    unordered_map<int, int> symbols_freq;

    // FindPT 哈希优化：PT key → id 映射
    unordered_map<string, int> pt_key_map;

    vector<PT> ordered_pts;

#ifdef USE_MPI
    void train(string train_path, int rank);
    void order(int rank);
#else
    void train(string train_path);
    void order();
#endif

    void store(string store_path);
    void load(string load_path);
    void parse(string pw);
    void print();
};

class PriorityQueue
{
public:
    model m;

#ifdef USE_MPI
    int mpi_rank = 0;
    int mpi_size = 1;
    vector<PT> pt_templates;
#endif

#if defined(USE_OPENMP) && !defined(USE_MPI)
    deque<PT> *priority_queues;
    omp_lock_t *queue_locks;
    int num_queues = 8;
#elif defined(USE_HEAP)
    struct PTCompare {
        bool operator()(const PT& a, const PT& b) {
            return a.prob < b.prob; // max-heap: highest prob at top
        }
    };
    priority_queue<PT, vector<PT>, PTCompare> heap;
    vector<PT> priority;  // 仍保留用于 MPI pt_templates 等
#else
    vector<PT> priority;
#endif

    int total_guesses = 0;
    vector<string> guesses;

    void CalProb(PT &pt);
    void init();
    void Generate(PT pt);
    void PopNext();

#if defined(USE_OPENMP) && !defined(USE_MPI)
    bool Empty();
#endif
};

#endif
