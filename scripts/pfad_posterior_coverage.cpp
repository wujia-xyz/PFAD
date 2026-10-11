// Exact lazy greedy for monotone coverage under per-sweep quotas.
// Input: ultrasound-only sparse facility -> voxel graph and frozen scores.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

template<class T> std::vector<T> read_binary(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open " + path);
    const auto bytes = f.tellg();
    if (bytes < 0 || bytes % sizeof(T)) throw std::runtime_error("Invalid binary shape: " + path);
    std::vector<T> data(static_cast<size_t>(bytes) / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(data.data()), bytes);
    if (!f) throw std::runtime_error("Cannot read " + path);
    return data;
}

struct Entry { double upper; uint32_t facility; };
struct Order {
    bool operator()(const Entry& a, const Entry& b) const {
        return a.upper == b.upper ? a.facility > b.facility : a.upper < b.upper;
    }
};

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("Usage: engine graph_directory jobs_file");
        const std::string root = argv[1];
        auto pointer = read_binary<uint64_t>(root + "/pointer.bin");
        auto column = read_binary<uint32_t>(root + "/column.bin");
        auto distance = read_binary<float>(root + "/distance.bin");
        auto voxel = read_binary<uint32_t>(root + "/voxel.bin");
        auto record = read_binary<uint32_t>(root + "/record.bin");
        const size_t n = record.size();
        if (!n || pointer.size() != n + 1 || voxel.size() != n || column.size() != distance.size() || pointer.back() != column.size())
            throw std::runtime_error("Incomplete graph buffers");
        const size_t nv = *std::max_element(voxel.begin(), voxel.end()) + size_t(1);
        const size_t nr = *std::max_element(record.begin(), record.end()) + size_t(1);
        std::vector<uint64_t> available(nr, 0), voxel_count(nv, 0);
        for (size_t i=0; i<n; ++i) { ++available[record[i]]; ++voxel_count[voxel[i]]; }
        if (std::any_of(column.begin(), column.end(), [nv](uint32_t j){return j>=nv;}))
            throw std::runtime_error("Graph demand index is out of range");
        std::ifstream jobs(argv[2]);
        if (!jobs) throw std::runtime_error("Cannot read jobs file");
        std::string score_path, budget_path, mode, output;
        double radius, confidence;
        while (jobs >> score_path >> budget_path >> radius >> confidence >> mode >> output) {
            auto q = read_binary<double>(score_path);
            auto budget = read_binary<uint64_t>(budget_path);
            if (q.size()!=n || budget.size()!=nr || radius<=0 || confidence<0 || (mode!="posterior" && mode!="uniform"))
                throw std::runtime_error("Invalid objective dimensions or parameters");
            for (size_t r=0; r<nr; ++r) if (budget[r] > available[r]) throw std::runtime_error("Quota exceeds available points");
            for (double x:q) if (!std::isfinite(x) || x<0 || x>1) throw std::runtime_error("Score is outside [0,1]");
            const uint64_t total = std::accumulate(budget.begin(), budget.end(), uint64_t(0));
            if (!total) throw std::runtime_error("Empty support budget");
            std::vector<double> demand(nv,0), covered(nv,0);
            if (mode=="uniform") std::fill(demand.begin(), demand.end(), 1.0/nv);
            else {
                for (size_t i=0;i<n;++i) demand[voxel[i]] += q[i];
                for (size_t j=0;j<nv;++j) demand[j] /= voxel_count[j]*double(nv);
            }
            const double unary = confidence/total;
            auto marginal = [&](uint32_t i) {
                double gain = unary*q[i];
                for (uint64_t e=pointer[i]; e<pointer[i+1]; ++e) {
                    const double k = std::max(0.0, 1.0-distance[e]/radius);
                    gain += demand[column[e]]*std::max(0.0, k-covered[column[e]]);
                }
                return gain;
            };
            std::priority_queue<Entry,std::vector<Entry>,Order> heap;
            for (uint32_t i=0;i<n;++i) if (budget[record[i]]) heap.push({marginal(i),i});
            std::vector<uint64_t> used(nr,0);
            std::vector<uint8_t> keep(n,0);
            uint64_t selected=0, recalculated=0;
            double gain_sum=0;
            while (selected<total && !heap.empty()) {
                const Entry top=heap.top(); heap.pop();
                const uint32_t i=top.facility;
                if (used[record[i]]>=budget[record[i]]) continue;
                const double gain=marginal(i); ++recalculated;
                if (!std::isfinite(gain)) throw std::runtime_error("Nonfinite coverage marginal");
                if (!heap.empty() && gain+1e-14<heap.top().upper) {heap.push({gain,i});continue;}
                keep[i]=1; ++used[record[i]]; ++selected; gain_sum+=gain;
                for (uint64_t e=pointer[i]; e<pointer[i+1]; ++e)
                    covered[column[e]]=std::max(covered[column[e]],std::max(0.0,1.0-distance[e]/radius));
            }
            if (selected!=total || used!=budget) throw std::runtime_error("Greedy did not fill the prescribed quotas");
            std::ofstream f(output,std::ios::binary);
            f.write(reinterpret_cast<const char*>(keep.data()),keep.size());
            if (!f) throw std::runtime_error("Cannot write support mask");
            std::cout << output << " retained=" << selected << " utility=" << gain_sum << " marginal_queries=" << recalculated << '\n';
        }
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
    return 0;
}
