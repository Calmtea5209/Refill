// zcat edges.txt.gz | parse out.bin   -> uint32 pairs (src,dst)
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
int main(int c, char **v) {
    FILE *o = fopen(v[1], "wb");
    std::vector<char> b(1 << 26);
    std::vector<uint32_t> out;
    out.reserve(1 << 24);
    uint64_t cur = 0;
    bool in = false, com = false;
    uint64_t cnt = 0;
    uint32_t mx = 0;
    size_t r;
    while ((r = fread(b.data(), 1, b.size(), stdin)))
        for (size_t i = 0; i < r; i++) {
            char ch = b[i];
            if (com) {
                if (ch == '\n')
                    com = false;
                continue;
            }
            if (ch == '#') {
                com = true;
                continue;
            }
            if (ch >= '0' && ch <= '9') {
                cur = cur * 10 + (ch - '0');
                in = true;
            } else if (in) {
                out.push_back((uint32_t)cur);
                mx = std::max(mx, (uint32_t)cur);
                cur = 0;
                in = false;
                cnt++;
                if (out.size() == (1 << 24)) {
                    fwrite(out.data(), 4, out.size(), o);
                    out.clear();
                }
            }
        }
    if (in) {
        out.push_back((uint32_t)cur);
        cnt++;
        mx = std::max(mx, (uint32_t)cur);
    }
    fwrite(out.data(), 4, out.size(), o);
    fclose(o);
    printf("ints %lu edges %lu maxid %u\n", cnt, cnt / 2, mx);
}
