// Exact finite-state filter for the stochastic grid. C++17. No sampled transitions.
// Each state stores the anchor and heading of each body. Geometry stays fixed.
#include <algorithm>
#include <array>
#include <cassert>
#include <memory>
#include <stdexcept>
#include <cmath>
#include <cstdint>
#include <vector>
using U = uint64_t;

using Vec = std::vector<double>;
using States = std::vector<int>;
constexpr int S = 65536, H = 10, SZ = H * 64 * 5;
constexpr int directions[4][3] = {{0, 2, 3}, {1, 3, 2}, {2, 1, 0}, {3, 0, 1}};
constexpr int delta[4] = {-8, 8, -1, 1};
constexpr double probs[4] = {.7, .1, .1, .1};

U bit(int a) { return U(1) << a; }
double shape_prob(int d) { return d < 0 ? 1. : (d == 0 ? .5 : .25); }
struct Move {
    int direct, reflected;
};
struct Body {
    U mask[64]{};
    Move plan[256][4]{};
    States pos;
    int heads;
    Body(int d, U wall) : heads(d < 0 ? 1 : 4) {
        if (d < 0) {
            pos.push_back(0);
            return;
        }
        for (int a = 0; a + d < 64; a++) {
            if (d == 1 && a % 8 == 7)
                continue;
            U m = bit(a) | bit(a + d);
            if (!(m & wall)) {
                mask[a] = m;
                pos.push_back(a);
            }
        }
        for (int a : pos) {
            auto valid = [&](int dh) {
                int t = a + delta[dh];
                return t >= 0 && t < 64 && std::abs(t % 8 - a % 8) <= 1 && mask[t] != 0;
            };
            for (int h = 0; h < 4; h++) {
                int z = 4 * a + h;
                for (int u = 0; u < 3; u++) {
                    int dir = directions[h][u], rev = dir ^ 1;
                    int r = 4 * (valid(rev) ? a + delta[rev] : a) + rev;
                    plan[z][u] = {valid(dir) ? 4 * (a + delta[dir]) + dir : r, r};
                }
                plan[z][3] = {z, z};
            }
        }
    }
};
// For rigid translations a traversed edge is swapped exactly when the two
// displacements are opposite and one destination hits the other's old cell.
inline bool conflict(const Body &a, const Body &b, int i, int j, int x, int y) {
    int p = x >> 2, q = y >> 2;
    return (a.mask[p] & b.mask[q]) || (p != i && (p - i) == (j - q) && (a.mask[p] & b.mask[j]));
}
inline int step(const Body &a, const Body &b, int x, int y, int u, int v) {
    const auto &m = a.plan[x][u], &n = b.plan[y][v];
    int i = x >> 2, j = y >> 2, l = m.direct, r = n.direct;
    if (conflict(a, b, i, j, l, r)) {
        l = m.reflected;
        r = n.reflected;
        if (conflict(a, b, i, j, l, r)) {
            l = 4 * i + (l & 3);
            r = 4 * j + (r & 3);
        }
    }
    return (l << 8) + r;
}
struct Table {
    Body a, b;
    int epoch = 0;
    int width;
    double w[16]{};
    std::vector<std::array<uint16_t, 16>> rows;
    std::vector<U> mask;
    States valid;
    Vec prior;
    Table(int d, int e, U wall)
        : a(d, wall), b(e, wall), width(e < 0 ? 4 : 16), rows(e < 0 ? 256 : S), mask(S), prior(S) {
        for (int k = 0; k < width; k++)
            w[k] = width == 4 ? probs[k] : probs[k >> 2] * probs[k & 3];
    }
    void build(double shape) {
        double sum = 0.;
        for (int i : a.pos) {
            int allowed = 0;
            for (int j : b.pos)
                allowed += !(a.mask[i] & b.mask[j]);
            assert(allowed > 0);
            double mass = shape / (a.pos.size() * allowed * 4 * b.heads);
            for (int j : b.pos)
                if (!(a.mask[i] & b.mask[j])) {
                    for (int x = 4 * i; x < 4 * i + 4; x++)
                        for (int y = 4 * j; y < 4 * j + b.heads; y++) {
                            int s = x * 256 + y;
                            valid.push_back(s);
                            mask[s] = a.mask[i] | b.mask[j];
                            prior[s] = mass;
                            sum += mass;
                            if (width == 4) {
                                for (int u = 0; u < 4; u++)
                                    rows[x][u] = 256 * a.plan[x][u].direct;
                            } else {
                                for (int k = 0; k < 16; k++)
                                    rows[s][k] = step(a, b, x, y, k >> 2, k & 3);
                            }
                        }
                }
        }
        assert(std::abs(sum - shape) < 1e-10);
        for (int s : valid)
            for (int k = 0; k < width; k++)
                assert(mask[rows[width == 4 ? s >> 8 : s][k]] != 0);
    }
    void forward_prior(Vec &tmp) {
        for (int s : valid) {
            double v = prior[s];
            const auto &row = rows[width == 4 ? s >> 8 : s];
            for (int k = 0; k < width; k++)
                tmp[row[k]] += v * w[k];
            prior[s] = 0;
        }
        prior.swap(tmp);
    }
    // Propagate unobserved time from spawn. Never carry previous posterior data.
    void fast_forward(int time, Vec &tmp) {
        if (time < epoch) throw std::logic_error("time reversed");
        while (epoch < time) {
            forward_prior(tmp);
            epoch++;
        }
    }
    // Actual translation into a destination cell, including each end of a bar.
    static inline void add(double *flow, const Body &body, int src, int dst, double prob) {
        int m = (src >> 2) == (dst >> 2) ? 4 : (dst & 3);
        U cells = body.mask[dst >> 2];
        while (cells) {
            int c = __builtin_ctzll(cells);
            cells &= cells-1;
            flow[5*c+m] += prob;
        }
    }
    // Five occupancy masks only; sum directional flow before merging states.
    double filter(const U *obs, Vec &p, Vec &q, States &active, States &next,
                  double *flow) const {
        active.clear();
        next.clear();
        for (int s : valid) {
            if (prior[s] > 0. && mask[s] == obs[0]) {
                p[s] = prior[s];
                active.push_back(s);
            }
        }
        double evidence = 0.;
        for (int t = 0; t < 4+H && !active.empty(); t++) {
            for (int s : active) {
                double val = p[s];
                p[s] = 0.;
                if (t == 4) evidence += val;
                const auto &row = rows[width == 4 ? s >> 8 : s];
                for (int k = 0; k < width; k++) {
                    int dest = row[k];
                    if (t < 4 && mask[dest] != obs[t+1]) continue;
                    double mass = val * w[k];
                    if (t >= 4) {
                        double *f = flow + (t-4)*320;
                        add(f, a, s>>8, dest>>8, mass);
                        if (width == 16) add(f, b, s&255, dest&255, mass);
                    }
                    if (t+1 < 4+H) {
                        if (!q[dest]) next.push_back(dest);
                        q[dest] += mass;
                    }
                }
            }
            active.swap(next);
            next.clear();
            p.swap(q);
        }
        return evidence;
    }
};
struct Map {
    std::unique_ptr<Table> tables[12];
    U wall;
    Vec tmp, p, q;
    States active, next;
    explicit Map(U w) : wall(w), tmp(S), p(S), q(S) {}
    // Test for a possible tiling without consulting a hidden state.
    static bool covers(U occ, int d, int e) {
        if (__builtin_popcountll(occ) != 1+(d>0)+(e>=0)+(e>0)) return false;
        for (U m = occ; m; m &= m-1) {
            int c = __builtin_ctzll(m);
            if (c+d >= 64 || (d==1 && c%8==7) || !(occ & bit(c+d))) continue;
            U rest = occ & ~(bit(c)|bit(c+d));
            if (e <= 0) return true;
            int k = __builtin_ctzll(rest);
            if (k+e < 64 && !(e==1 && k%8==7) && (rest & bit(k+e))) return true;
        }
        return false;
    }
    void forecast(int time, const U *obs, double *out) {
        double norm = 0.;
        int id = -1;
        for (int d : {0,1,8}) for (int e : {-1,0,1,8}) {
            id++;
            if (!covers(obs[0],d,e) || !covers(obs[4],d,e)) continue;
            auto &tab = tables[id];
            if (!tab) {
                tab = std::make_unique<Table>(d,e,wall);
                tab->build(.5 * shape_prob(d) * shape_prob(e));
            }
            tab->fast_forward(time, tmp);
            norm += tab->filter(obs, p, q, active, next, out);
        }
        if (!(norm > 0.)) throw std::logic_error("impossible observations");
        for (int k=0; k<SZ; k++) out[k] /= norm;
    }
};
using Cache = std::vector<std::unique_ptr<Map>>;
extern "C" void *allocate_cache(int n) {
    try { return new Cache(n); } catch (...) { return nullptr; }
}
extern "C" void free_cache(Cache *cache) { delete cache; }
// Same map IDs in one worker; inputs are sorted by map by the Python wrapper.
extern "C" int predict(Cache *cache, int jobs, int time, int threads, const int *start,
                        const int *ids, const U *walls, const U *obs, double *out) {
    int bad = 0;
    #pragma omp parallel for schedule(dynamic) num_threads(threads) reduction(+:bad)
    for (int k = 0; k < jobs; k++) {
        try {
            int begin = start[k];
            auto &map = cache->at(ids[begin]);
            if (!map) map = std::make_unique<Map>(walls[begin]);
            for (int r=begin; r<start[k+1]; r++) {
                if (walls[r]!=map->wall) throw std::logic_error("wall");
                map->forecast(time, obs+5*r, out+SZ*r);
            }
        } catch (...) { bad++; }
    }
    return bad;
}
